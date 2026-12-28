# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DFlash 2 draft model for Muse Glimmer 1.5 speculative decoding.

A few blocks that predict a block of tokens in one forward, attending bidirectionally
over the target model's hidden states (as K/V) and the block itself. The module
layout and order of operations match vLLM's ``DFlash2Qwen3ForCausalLM``
(``vllm/model_executor/models/qwen3_dflash2.py``), and
``dflash2_state_dict_from_hf`` loads the released
``meta-models/Muse-Glimmer-1.5-30B-assistant`` checkpoint.

Shape suffixes:
  T  target (context) tokens
  Q  draft query tokens: blocks of ``block_size``, an anchor then mask tokens
  N  draft blocks
  B  predicted positions per block, ``block_size - 1``
  D  hidden dim (the target's)
  H  query heads, G KV heads, K head dim
  X  flattened heads of a projection output
  C  conv groups, J channels per group, S conv taps
  U  the two convs of a ``GroupedConv``: before and after its sublayer
  R  candidate selector rank
  P  top-k candidates per predicted position
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from torchtitan.distributed.local_compile import compile
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common.attention import InnerAttention
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import CosSinRoPE, tie_rope_caches


def _grouped_block_conv(
    x_QD: torch.Tensor,
    delta_QSC: torch.Tensor,
    base_SD: torch.Tensor,
    *,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Causal depthwise conv over the positions of each contiguous ``block_size`` block.

    Output position ``i`` of a block mixes inputs ``i - s`` of the same block for taps
    ``s < S``. The kernel of each output position is ``base`` plus a per-group offset
    ``delta`` predicted from that position's input.
    """
    num_groups = x_QD.shape[-1] // group_size
    num_taps = base_SD.shape[0]
    x_QCJ = x_QD.unflatten(-1, (num_groups, group_size))
    coeff_QSCJ = base_SD.view(
        1, num_taps, num_groups, group_size
    ) + delta_QSC.unsqueeze(-1)
    block_pos_Q = torch.arange(x_QD.shape[0], device=x_QD.device) % block_size
    out_QCJ = coeff_QSCJ[:, 0] * x_QCJ
    for tap in range(1, num_taps):
        shifted_QCJ = F.pad(x_QCJ[:-tap], [0, 0, 0, 0, tap, 0])
        out_QCJ = out_QCJ + coeff_QSCJ[:, tap] * shifted_QCJ * (
            block_pos_Q >= tap
        ).view(-1, 1, 1)
    return out_QCJ.flatten(-2)


class GroupedConv(Module):
    """The two input-dependent block convs around one sublayer (attention or FFN).

    ``prepare`` predicts both convs' kernel offsets from the sublayer input and
    applies the first conv; ``finish`` applies the second conv to the sublayer
    output.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_taps: int
        group_size: int

        def __post_init__(self) -> None:
            if self.dim % self.group_size:
                raise ValueError(
                    f"group_size={self.group_size} must divide dim={self.dim}."
                )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.num_taps = config.num_taps
        self.group_size = config.group_size
        self.num_groups = config.dim // config.group_size
        self.base_kernel = nn.Parameter(torch.empty(2, config.num_taps, config.dim))
        self.kernel_projection = Linear.Config(
            in_features=config.dim, out_features=2 * config.num_taps * self.num_groups
        ).build()

    def prepare(
        self, x_QD: torch.Tensor, *, block_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta_QUSC = self.kernel_projection(x_QD).view(
            x_QD.shape[0], 2, self.num_taps, self.num_groups
        )
        out_QD = _grouped_block_conv(
            x_QD,
            delta_QUSC[:, 0],
            self.base_kernel[0],
            block_size=block_size,
            group_size=self.group_size,
        )
        return out_QD, delta_QUSC[:, 1]

    def finish(
        self, x_QD: torch.Tensor, delta_QSC: torch.Tensor, *, block_size: int
    ) -> torch.Tensor:
        return _grouped_block_conv(
            x_QD,
            delta_QSC,
            self.base_kernel[1],
            block_size=block_size,
            group_size=self.group_size,
        )


class DFlash2Attention(Module):
    """GQA attention of the draft queries over a paged KV cache.

    The cache holds the context K/V, which ``project_kv`` computes from the target's
    hidden states (skipping ``attention_norm``) with only the K/V rows of ``wqkv``,
    and the block's own K/V, which the inner attention writes during ``forward``.
    Not ``GQAttention``: it would also project queries for the context tokens.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        n_heads: int
        n_kv_heads: int
        head_dim: int
        norm_eps: float
        rope: CosSinRoPE.Config
        inner_attention: InnerAttention.Config

        def __post_init__(self) -> None:
            if self.n_heads % self.n_kv_heads:
                raise ValueError(
                    f"n_kv_heads={self.n_kv_heads} must divide n_heads={self.n_heads}."
                )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.scale = config.head_dim**-0.5

        def linear(in_features: int, out_features: int) -> Linear:
            return Linear.Config(
                in_features=in_features, out_features=out_features
            ).build()

        self.q_dim = config.n_heads * config.head_dim
        self.kv_dim = config.n_kv_heads * config.head_dim
        self.wqkv = linear(config.dim, self.q_dim + 2 * self.kv_dim)
        self.wo = linear(config.n_heads * config.head_dim, config.dim)
        norm = RMSNorm.Config(normalized_shape=config.head_dim, eps=config.norm_eps)
        self.q_norm = norm.build()
        self.k_norm = norm.build()
        self.rope = config.rope.build()
        self.inner_attention = config.inner_attention.build()

    def project_kv(
        self, x_TD: torch.Tensor, positions_T: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return RoPE'd, normed keys ``[T, G, K]`` and values ``[T, G, K]``."""
        kv_TX = F.linear(x_TD, self.wqkv.weight[self.q_dim :])
        return self._keys_values(kv_TX, positions_T)

    def _keys_values(
        self, kv_TX: torch.Tensor, positions_T: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_TX, v_TX = kv_TX.split(self.kv_dim, dim=-1)
        k_TGK = self.k_norm(k_TX.unflatten(-1, (self.n_kv_heads, -1)))
        k_TGK = self.rope(k_TGK, None, positions_T)
        return k_TGK, v_TX.unflatten(-1, (self.n_kv_heads, -1))

    def forward(self, x_QD: torch.Tensor, positions_Q: torch.Tensor) -> torch.Tensor:
        q_QX, kv_QX = self.wqkv(x_QD).split([self.q_dim, 2 * self.kv_dim], dim=-1)
        q_QHK = self.q_norm(q_QX.unflatten(-1, (self.n_heads, -1)))
        q_QHK = self.rope(q_QHK, None, positions_Q)
        k_QGK, v_QGK = self._keys_values(kv_QX, positions_Q)
        out_QHK = self.inner_attention(
            q_QHK,
            k_QGK,
            v_QGK,
            scale=self.scale,
            enable_gqa=self.n_heads != self.n_kv_heads,
        )
        return self.wo(out_QHK.flatten(-2))


class DFlash2Block(Module):
    """Pre-norm block with a grouped conv around attention and around the FFN."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        attention: DFlash2Attention.Config
        feed_forward: DenseFeedForward.Config
        attention_norm: RMSNorm.Config
        ffn_norm: RMSNorm.Config
        attention_conv: GroupedConv.Config
        ffn_conv: GroupedConv.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.attention_conv = config.attention_conv.build()
        self.ffn_conv = config.ffn_conv.build()

    def forward(
        self, x_QD: torch.Tensor, positions_Q: torch.Tensor, *, block_size: int
    ) -> torch.Tensor:
        h_QD, delta_QSC = self.attention_conv.prepare(
            self.attention_norm(x_QD), block_size=block_size
        )
        h_QD = self.attention(h_QD, positions_Q)
        x_QD = x_QD + self.attention_conv.finish(h_QD, delta_QSC, block_size=block_size)
        h_QD, delta_QSC = self.ffn_conv.prepare(
            self.ffn_norm(x_QD), block_size=block_size
        )
        h_QD = self.feed_forward(h_QD)
        return x_QD + self.ffn_conv.finish(h_QD, delta_QSC, block_size=block_size)


class CandidateSelector(Module):
    """Low-rank pairwise scores between the top-k candidates of adjacent positions.

    vLLM's speculator walks each block left to right, choosing every position from
    its candidates' scores given the candidate chosen before it (the anchor for the
    first predicted position).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        vocab_size: int
        rank: int
        top_k: int

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.top_k = config.top_k
        self.predecessor_codebook = nn.Parameter(
            torch.empty(config.vocab_size, config.rank)
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(config.vocab_size, config.rank)
        )
        self.hidden_projection = Linear.Config(
            in_features=config.dim, out_features=config.rank
        ).build()

    def forward(
        self,
        candidate_ids_NBP: torch.Tensor,
        unary_logits_NBP: torch.Tensor,
        hidden_NBD: torch.Tensor,
        anchor_ids_N: torch.Tensor,
    ) -> torch.Tensor:
        """Edge scores ``[N, B, P, P]``:
        ``unary[n, b, c] + <pred[prev_p] * hidden[n, b], succ[cand_c]>``."""
        anchor_ids_N = anchor_ids_N.clamp(0, self.predecessor_codebook.shape[0] - 1)
        predecessor_ids_NBP = torch.cat(
            [
                anchor_ids_N[:, None, None].expand(-1, 1, self.top_k),
                candidate_ids_NBP[:, :-1],
            ],
            dim=1,
        )
        predecessors_NBPR = self.predecessor_codebook[predecessor_ids_NBP]
        successors_NBPR = self.successor_codebook[candidate_ids_NBP]
        hidden_NBR = self.hidden_projection(hidden_NBD)
        return unary_logits_NBP[:, :, None] + torch.einsum(
            "nbpr,nbcr->nbpc",
            predecessors_NBPR.float() * hidden_NBR[:, :, None].float(),
            successors_NBPR.float(),
        )


class DFlash2Draft(Module):
    """The DFlash 2 draft head. The token embedding and LM head are the target's."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        block_size: int
        """Query tokens per block: the anchor plus ``block_size - 1`` mask tokens, each
        predicting the token at its own position."""
        layers: list[DFlash2Block.Config]
        fc: Linear.Config
        hidden_norm: RMSNorm.Config
        norm: RMSNorm.Config
        candidate_selector: CandidateSelector.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.block_size = config.block_size
        self.fc = config.fc.build()
        self.hidden_norm = config.hidden_norm.build()
        self.layers = ModuleList(layer.build() for layer in config.layers)
        self.norm = config.norm.build()
        self.candidate_selector = config.candidate_selector.build()
        tie_rope_caches(self)

    def forward(self, h_QD: torch.Tensor, positions_Q: torch.Tensor) -> torch.Tensor:
        """Hidden states before the LM head, ``[Q, D]``."""
        return _compiled_draft_forward(self, h_QD, positions_Q)

    def _forward(self, h_QD: torch.Tensor, positions_Q: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            h_QD = layer(h_QD, positions_Q, block_size=self.block_size)
        return self.norm(h_QD)

    def context_kv(
        self, context_TD: torch.Tensor, positions_T: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Each layer's keys and values ``[T, G, K]`` for the context tokens, from
        ``fc`` of the target's hidden states."""
        context_TD = self.hidden_norm(context_TD)
        return [
            layer.attention.project_kv(context_TD, positions_T) for layer in self.layers
        ]


_compiled_draft_forward = compile(DFlash2Draft._forward, fullgraph=True)

_SUPPORTED_DFLASH_VALUES = {
    "use_swa": (False,),
    "swa_window_size": (None,),
    "input_embedding_scale": (1.0,),
    "output_multiplier": (1.0,),
    "final_logit_softcapping": (None, 0),
    "attention_value_scale": (None,),
    "sample_from_anchor": (None, False),
}


def dflash2_draft_config_from_hf(
    hf_config,
    *,
    block_size: int,
    inner_attention: Callable[[int | None], InnerAttention.Config],
    max_context_length: int,
) -> DFlash2Draft.Config:
    """The ``DFlash2Draft.Config`` of a ``DFlash2DraftModel`` checkpoint config, drafting
    blocks of ``block_size`` slots.

    Supports the architecture of the released Muse Glimmer 1.5 draft: bidirectional
    attention, each layer full or sliding per ``layer_types``, SwiGLU, default
    neox RoPE, no logit scaling. ``inner_attention(window)`` builds a layer's inner
    attention, ``window=None`` meaning full attention.
    """
    dflash = hf_config.dflash_config
    if getattr(hf_config, "is_causal", None) is not False or dflash.get("causal"):
        raise ValueError("Only bidirectional (is_causal=False) drafts are supported.")
    if unsupported := {
        key: dflash[key]
        for key, supported in _SUPPORTED_DFLASH_VALUES.items()
        if key in dflash and dflash[key] not in supported
    }:
        raise ValueError(f"Unsupported dflash_config values: {unsupported}.")
    if getattr(hf_config, "sample_from_anchor", None):
        raise ValueError("Drafts with sample_from_anchor are unsupported.")
    if hf_config.hidden_act != "silu":
        raise ValueError(f"Unsupported hidden_act {hf_config.hidden_act!r}.")
    if getattr(hf_config, "attention_bias", False):
        raise ValueError("Drafts with attention biases are unsupported.")
    rope = hf_config.rope_parameters
    if (
        rope.get("rope_type", "default") != "default"
        or set(rope) - {"rope_theta", "rope_type"}
        or not getattr(hf_config, "is_neox_style", True)
    ):
        raise ValueError(f"Unsupported RoPE {rope}.")
    layer_types = getattr(hf_config, "layer_types", None)
    if layer_types is None:
        raise ValueError("The draft config must set layer_types.")
    windows = {"full_attention": None, "sliding_attention": hf_config.sliding_window}
    if unknown := set(layer_types) - set(windows):
        raise ValueError(f"Unsupported layer_types {sorted(unknown)}.")
    if "sliding_attention" in layer_types and hf_config.sliding_window is None:
        raise ValueError("Sliding-attention layers need a sliding_window.")

    dim = hf_config.hidden_size
    head_dim = hf_config.head_dim

    def norm(size: int) -> RMSNorm.Config:
        return RMSNorm.Config(normalized_shape=size, eps=hf_config.rms_norm_eps)

    conv = GroupedConv.Config(
        dim=dim,
        num_taps=dflash["conv_kernel_size"],
        group_size=dflash["conv_group_size"],
    )
    layers = [
        DFlash2Block.Config(
            attention=DFlash2Attention.Config(
                dim=dim,
                n_heads=hf_config.num_attention_heads,
                n_kv_heads=hf_config.num_key_value_heads,
                head_dim=head_dim,
                norm_eps=hf_config.rms_norm_eps,
                rope=CosSinRoPE.Config(
                    dim=head_dim,
                    max_context_length=max_context_length,
                    theta=rope["rope_theta"],
                ),
                inner_attention=inner_attention(windows[layer_type]),
            ),
            feed_forward=DenseFeedForward.Config(
                w13=Linear.Config(
                    in_features=dim,
                    out_features=hf_config.intermediate_size,
                    num_linears=2,
                ),
                w2=Linear.Config(
                    in_features=hf_config.intermediate_size, out_features=dim
                ),
            ),
            attention_norm=norm(dim),
            ffn_norm=norm(dim),
            attention_conv=conv,
            ffn_conv=conv,
        )
        for layer_type in layer_types
    ]
    return DFlash2Draft.Config(
        block_size=block_size,
        layers=layers,
        fc=Linear.Config(
            in_features=dim * len(dflash["target_layer_ids"]), out_features=dim
        ),
        hidden_norm=norm(dim),
        norm=norm(dim),
        candidate_selector=CandidateSelector.Config(
            dim=dim,
            vocab_size=hf_config.vocab_size,
            rank=dflash["selector_rank"],
            top_k=dflash["selector_top_k"],
        ),
    )


_FROM_HF = {
    "self_attn.o_proj.": "attention.wo.",
    "self_attn.q_norm.": "attention.q_norm.",
    "self_attn.k_norm.": "attention.k_norm.",
    "mlp.down_proj.": "feed_forward.w2.",
    "input_layernorm.": "attention_norm.",
    "post_attention_layernorm.": "ffn_norm.",
    "mlp_conv.": "ffn_conv.",
}
_GATE_UP = re.compile(r"layers\.(\d+)\.mlp\.(gate|up)_proj\.weight")
_QKV = re.compile(r"layers\.(\d+)\.self_attn\.([qkv])_proj\.weight")


def dflash2_state_dict_from_hf(
    hf_state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Rename a ``DFlash2DraftModel`` HF checkpoint to ``DFlash2Draft`` FQNs.

    Names without an entry in ``_FROM_HF`` are the same in both; gate and up
    projections stack into ``feed_forward.w13``, and q, k and v projections
    concatenate into ``attention.wqkv``.
    """
    state_dict: dict[str, torch.Tensor] = {}
    gate_up: dict[str, dict[str, torch.Tensor]] = {}
    qkv: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in hf_state_dict.items():
        if match := _GATE_UP.fullmatch(key):
            gate_up.setdefault(match[1], {})[match[2]] = tensor
            continue
        if match := _QKV.fullmatch(key):
            qkv.setdefault(match[1], {})[match[2]] = tensor
            continue
        for hf_name, name in _FROM_HF.items():
            if hf_name in key:
                key = key.replace(hf_name, name)
                break
        state_dict[key] = tensor
    for layer_id, halves in gate_up.items():
        state_dict[f"layers.{layer_id}.feed_forward.w13.weight"] = torch.stack(
            [halves["gate"], halves["up"]]
        )
    for layer_id, parts in qkv.items():
        state_dict[f"layers.{layer_id}.attention.wqkv.weight"] = torch.cat(
            [parts["q"], parts["k"], parts["v"]]
        )
    return state_dict
