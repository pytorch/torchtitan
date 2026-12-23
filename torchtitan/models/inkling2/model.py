# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import reduce
from typing import Any, Self

import torch
import torch_remat as remat
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import local_compile, LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common.attention import AttentionMetadataMap
from torchtitan.models.common.attn_gym import causal_conv1d, require_attn_gym
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE, register_moe_load_balancing_hook
from torchtitan.models.common.nn_modules import RMSNorm
from .attention import (
    Inkling2Attention,
    Inkling2ShortConvolution,
    short_conv_offsets,
    uses_attn_gym_short_conv,
)
from .state_dict_adapter import Inkling2StateDictAdapter

# T = tokens, D = hidden width, B = residual blocks, Q = learned queries,
# G = message gate rank, V = output vocabulary.


def _normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


@local_compile(
    "inkling2_glue",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=32,
)
def _rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    return (weight * _normalize(x, eps)).to(out_dtype)


class Inkling2RMSNorm(RMSNorm):
    """Accept FP32 block-mix inputs with BF16 weights, as HF does."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(
        self, input: torch.Tensor, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        assert self.eps is not None
        return _rms_norm(input, self.weight, self.eps, out_dtype or input.dtype)


class Inkling2LMHead(Linear):
    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        softcap: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.softcap = config.softcap

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Chunked loss calls this module directly; it must see the same logits.
        logits_TV = super().forward(input).float()
        return self.softcap * torch.tanh(logits_TV / self.softcap)


def _mix(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    blocks: tuple[torch.Tensor, ...],
    eps: float,
) -> torch.Tensor:
    """Mix block snapshots and the current partial block at each token.

    blocks are normalized FP32 [T, D] snapshots; partial_TD is normalized here.
    """
    query_QD = query.reshape(-1, partial_TD.size(-1))
    partial_TD = partial_TD.float()
    # Scoring and summing snapshots one by one with pointwise ops and reductions
    # lets Inductor fuse the mix into a few kernels that read each snapshot in
    # place, without a [T, B+1, D] stack or per-snapshot matmul launches. The
    # partial's RMS scales its score, so one kernel computes every reduction.
    rms_T1 = torch.rsqrt(partial_TD.square().mean(dim=-1, keepdim=True) + eps)
    states = [*blocks, partial_TD]
    scores = [(s_TD.unsqueeze(1) * query_QD).sum(-1) for s_TD in states]
    scores[-1] = scores[-1] * rms_T1
    scores = [score_TQ * query_QD.size(-1) ** -0.5 for score_TQ in scores]
    # Softmax over the short list of states. Inductor splits torch.softmax and its
    # non-finite checks into several kernels.
    max_TQ = reduce(torch.maximum, scores).detach()
    weights = [(score_TQ - max_TQ).exp() for score_TQ in scores]
    total_TQ = sum(weights[1:], weights[0])
    weights[-1] = weights[-1] * rms_T1
    out_TQD = (weights[0] / total_TQ).unsqueeze(-1) * states[0].unsqueeze(1)
    for weight_TQ, s_TD in zip(weights[1:], states[1:], strict=True):
        out_TQD = out_TQD + (weight_TQ / total_TQ).unsqueeze(-1) * s_TD.unsqueeze(1)
    return out_TQD


# Guards specialize on len(blocks), the partial's dtype, the query's rank and
# grad mode: Small's schedule compiles 26 graphs for training and 24 more for
# no-grad evaluation (default limit 8).
@local_compile(
    "inkling2_block_mix",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=64,
)
def _mix_blocks(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    *blocks: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return _mix(query, partial_TD, blocks, eps)


@local_compile(
    "inkling2_block_mix",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=64,
)
def _mix_and_norm(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    norm_weights: list[torch.Tensor],
    *blocks: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """``_mix``, then each stream's RMSNorm."""
    mixed_TQD = _mix(query, partial_TD, blocks, eps)
    return [
        (weight_D * _normalize(mixed_TD, eps)).to(dtype)
        for weight_D, mixed_TD in zip(norm_weights, mixed_TQD.unbind(1), strict=True)
    ]


def _gate_inputs(
    mixed_TQD: torch.Tensor, messages_TSD: torch.Tensor, eps: float, dtype: torch.dtype
) -> list[torch.Tensor]:
    """Each stream's message-gate input; streams may share one mixed state."""
    mixed_TSD = _normalize(mixed_TQD, eps).expand_as(messages_TSD)
    inputs_TSE = torch.cat((mixed_TSD, _normalize(messages_TSD, eps)), -1).to(dtype)
    return list(inputs_TSE.unbind(1))


@local_compile(
    "inkling2_block_mix",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=64,
)
def _mix_and_gate_inputs(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    messages_TSD: torch.Tensor,
    *blocks: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """``_mix`` and the message-gate input of every stream it feeds."""
    mixed_TQD = _mix(query, partial_TD, blocks, eps)
    return mixed_TQD, _gate_inputs(mixed_TQD, messages_TSD, eps, dtype)


@local_compile(
    "inkling2_block_mix",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=64,
)
def _gate_and_norm(
    mixed_TQD: torch.Tensor,
    messages_TSD: torch.Tensor,
    gates: list[tuple[torch.Tensor, torch.Tensor]],
    norm_weights: list[torch.Tensor],
    *,
    eps: float,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Blend each stream's message into its mixed state, then its RMSNorm."""
    outputs = []
    for s, ((forget_TD, gain_TD), weight_D) in enumerate(
        zip(gates, norm_weights, strict=True)
    ):
        mixed_TD = mixed_TQD[:, min(s, mixed_TQD.size(1) - 1)]
        gated_TD = (1 - forget_TD.tanh()) * mixed_TD + gain_TD.tanh() * messages_TSD[
            :, s
        ]
        outputs.append((weight_D * _normalize(gated_TD, eps)).to(dtype))
    return outputs


def _add_attention_output(
    x_TD: torch.Tensor,
    attn_TD: torch.Tensor,
    blocks: tuple[torch.Tensor, ...],
    eps: float,
    is_boundary: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """The partial block after attention, and the snapshots it is mixed with."""
    if is_boundary:
        # Reusing the FP32 snapshot also accumulates its mix gradients in FP32.
        return attn_TD.float(), (*blocks, _normalize(x_TD, eps))
    return attn_TD.float() + x_TD.float(), blocks


@local_compile(
    "inkling2_block_mix",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=64,
)
def _mlp_mix_and_norm(
    query_D: torch.Tensor,
    x_TD: torch.Tensor,
    attn_TD: torch.Tensor,
    norm_weight_D: torch.Tensor,
    *blocks: torch.Tensor,
    eps: float,
    is_boundary: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the partial block, its last snapshot and the MoE input."""
    partial_TD, blocks = _add_attention_output(x_TD, attn_TD, blocks, eps, is_boundary)
    mixed_TD = _mix(query_D, partial_TD, blocks, eps)[:, 0]
    mlp_TD = (norm_weight_D * _normalize(mixed_TD, eps)).to(x_TD.dtype)
    return partial_TD, blocks[-1], mlp_TD


@local_compile(
    "inkling2_block_mix",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=64,
)
def _mlp_mix_and_gate_inputs(
    query_D: torch.Tensor,
    x_TD: torch.Tensor,
    attn_TD: torch.Tensor,
    message_T1D: torch.Tensor,
    *blocks: torch.Tensor,
    eps: float,
    is_boundary: bool,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Return the partial block, its last snapshot, the mix and its gate input."""
    partial_TD, blocks = _add_attention_output(x_TD, attn_TD, blocks, eps, is_boundary)
    mixed_T1D = _mix(query_D, partial_TD, blocks, eps)
    inputs = _gate_inputs(mixed_T1D, message_T1D, eps, dtype)
    return partial_TD, blocks[-1], mixed_T1D, inputs


@local_compile(
    "inkling2_glue",
    is_batch_invariant=True,
    is_bitwise=False,
    dynamic=True,
    recompile_limit=32,
)
def _add_mlp_output(partial_TD: torch.Tensor, mlp_TD: torch.Tensor) -> torch.Tensor:
    return (partial_TD + mlp_TD.float()).to(mlp_TD.dtype)


class Inkling2MessageGate(Module):
    """Gains that blend a previous-pass message into a recurrent layer's input."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        down_proj: Linear.Config
        forget_gate_proj: Linear.Config
        message_gate_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.down_proj = config.down_proj.build()
        self.forget_gate_proj = config.forget_gate_proj.build().float()
        self.message_gate_proj = config.message_gate_proj.build().float()

    def forward(self, gate_input_TE: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the forget and message gains, before their tanh."""
        gate_TG = self.down_proj(gate_input_TE)
        remat.recompute_needs_tensor(gate_TG)
        with torch.autocast(gate_input_TE.device.type, enabled=False):
            gate_TG = gate_TG.float()
            forget_TD = self.forget_gate_proj(gate_TG)
            gain_TD = self.message_gate_proj(gate_TG)
        remat.recompute_needs_tensor(forget_TD, gain_TD)
        return forget_TD, gain_TD


class Inkling2Block(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: Inkling2Attention.Config  # pyrefly: ignore[bad-override]
        attention_norm: Inkling2RMSNorm.Config  # pyrefly: ignore[bad-override]
        ffn_norm: Inkling2RMSNorm.Config  # pyrefly: ignore[bad-override]
        feed_forward: MoE.Config  # pyrefly: ignore[bad-override]
        attention_short_conv: Inkling2ShortConvolution.Config
        ffn_short_conv: Inkling2ShortConvolution.Config
        layer_idx: int
        block_size: int
        conv_kernel_size: int
        message_gate: Inkling2MessageGate.Config | None = None

        def __post_init__(self) -> None:
            if self.block_size < 1 or self.conv_kernel_size < 1:
                raise ValueError("block_size and conv_kernel_size must be positive")

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_short_conv = config.attention_short_conv.build()
        self.ffn_short_conv = config.ffn_short_conv.build()
        self.message_gates = (
            ModuleDict(
                {
                    stream: config.message_gate.build()
                    for stream in ("q", "k", "v", "mlp")
                }
            )
            if config.message_gate is not None
            else None
        )
        self.is_boundary = config.layer_idx % config.block_size == 0
        self.eps = config.attention_norm.eps
        dim = config.attention_norm.normalized_shape
        full = config.attention.inner_attention.is_full_attention
        self.k_norm = config.attention_norm.build() if full else None
        self.v_norm = config.attention_norm.build() if full else None
        self.attn_query = (
            nn.Parameter(torch.empty((3, dim) if full else (dim,), dtype=torch.float32))
            if config.layer_idx > 0
            else None
        )
        self.mlp_query = nn.Parameter(torch.empty(dim, dtype=torch.float32))
        self.attention_conv = nn.Parameter(
            torch.empty(dim, 1, config.conv_kernel_size, dtype=torch.float32)
        )
        self.ffn_conv = nn.Parameter(torch.empty_like(self.attention_conv))

    def forward(
        self,
        x_TD: torch.Tensor,
        *blocks: torch.Tensor,
        positions_T: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        attention_metadata: AttentionMetadataMap | None,
        loop_pass: int,
        messages_TQD: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Return the layer output followed by the block snapshots.

        Snapshots pass in and out as flat tensors: torch_remat rejects nested
        outputs, and only positional tensors reach saved-tensor hooks such as
        block-input offload. ``loop_pass`` counts this layer's earlier visits in
        the same forward (always 0 outside Mini's recurrent core).
        """
        norms = [self.attention_norm]
        if self.k_norm is not None:
            assert self.v_norm is not None
            norms += [self.k_norm, self.v_norm]
        norm_weights = [norm.weight for norm in norms]
        if messages_TQD is not None:
            assert self.attn_query is not None and self.message_gates is not None
            gates = [self.message_gates[stream] for stream in ("q", "k", "v")]
            mixed_TQD, gate_inputs = _mix_and_gate_inputs(
                self.attn_query,
                x_TD,
                messages_TQD[:, :3],
                *blocks,
                eps=self.eps,
                dtype=gates[0].down_proj.weight.dtype,
            )
            streams = _gate_and_norm(
                mixed_TQD,
                messages_TQD[:, :3],
                [gate(gate_input) for gate, gate_input in zip(gates, gate_inputs)],
                norm_weights if len(norms) == 3 else norm_weights * 3,
                eps=self.eps,
                dtype=x_TD.dtype,
            )
        elif self.attn_query is not None:
            streams = _mix_and_norm(
                self.attn_query,
                x_TD,
                norm_weights,
                *blocks,
                eps=self.eps,
                dtype=x_TD.dtype,
            )
        else:
            streams = [norm(x_TD) for norm in norms]
        q_TD, k_TD, v_TD = streams if len(streams) == 3 else streams * 3
        attention_mask = (
            None
            if attention_metadata is None
            else attention_metadata[type(self.attention.inner_attention)]
        )
        conv_kwargs = {"cu_seqlens": cu_seqlens, "loop_pass": loop_pass}
        attn_TD = self.attention(
            q_TD,
            k_TD,
            v_TD,
            positions_T,
            attention_mask,
            conv_cu_seqlens=cu_seqlens,
            loop_pass=loop_pass,
        )
        attn_TD = self.attention_short_conv(
            attn_TD, self.attention_conv, positions_T, **conv_kwargs
        )
        if messages_TQD is not None:
            assert self.message_gates is not None
            gate = self.message_gates["mlp"]
            partial_TD, snapshot_TD, mixed_T1D, gate_inputs = _mlp_mix_and_gate_inputs(
                self.mlp_query,
                x_TD,
                attn_TD,
                messages_TQD[:, 3:],
                *blocks,
                eps=self.eps,
                is_boundary=self.is_boundary,
                dtype=gate.down_proj.weight.dtype,
            )
            (mlp_TD,) = _gate_and_norm(
                mixed_T1D,
                messages_TQD[:, 3:],
                [gate(gate_inputs[0])],
                [self.ffn_norm.weight],
                eps=self.eps,
                dtype=x_TD.dtype,
            )
        else:
            partial_TD, snapshot_TD, mlp_TD = _mlp_mix_and_norm(
                self.mlp_query,
                x_TD,
                attn_TD,
                self.ffn_norm.weight,
                *blocks,
                eps=self.eps,
                is_boundary=self.is_boundary,
            )
        if self.is_boundary:
            blocks = (*blocks, snapshot_TD)
        mlp_TD = self.feed_forward(
            mlp_TD,
            padding_mask_T=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
        )
        mlp_TD = self.ffn_short_conv(mlp_TD, self.ffn_conv, positions_T, **conv_kwargs)
        return _add_mlp_output(partial_TD, mlp_TD), *blocks


class Inkling2(Decoder):
    """Native Inkling 2 Small text decoder."""

    state_dict_adapter_cls = Inkling2StateDictAdapter

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        **kwargs: Any,
    ) -> Self:
        if (
            parallelism.tensor_parallel_degree != 1
            or parallelism.context_parallel_degree != 1
        ):
            raise ValueError(
                "Inkling 2 does not support tensor or context parallelism."
            )
        if uses_attn_gym_short_conv(parallelism_context.world_mesh.device_type):
            require_attn_gym(causal_conv1d)
        return super().parallelize(
            parallelism_context=parallelism_context, parallelism=parallelism, **kwargs
        )

    def pipeline(self, **kwargs: Any):
        raise ValueError("Inkling 2 does not support pipeline parallelism.")

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        layers: list[Inkling2Block.Config]  # pyrefly: ignore[bad-override]
        embed_norm: Inkling2RMSNorm.Config
        lm_head: Inkling2LMHead.Config  # pyrefly: ignore[bad-override]
        preserve_dtype_params: tuple[str, ...] = ("final_query",)
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=[
                    "loss",
                    "fused_binary_activation",
                    "inkling2_block_mix",
                    "inkling2_glue",
                    "moe_route_scores",
                ]
            )
        )

    def __init__(self, config: Config):
        super().__init__(config)
        self.embed_norm = config.embed_norm.build()
        self.eps = config.embed_norm.eps
        self.final_query = nn.Parameter(torch.empty(config.dim, dtype=torch.float32))

    def _run_layers(
        self,
        h_TD: torch.Tensor,
        positions_T: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
        denominator: torch.Tensor | None,
        attention_metadata: AttentionMetadataMap | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        blocks: list[torch.Tensor] = []
        for layer in self.layers.values():
            h_TD, *blocks = layer(
                h_TD,
                *blocks,
                positions_T=positions_T,
                cu_seqlens=cu_seqlens,
                attention_metadata=attention_metadata,
                loop_pass=0,
                padding_mask=padding_mask,
                aux_loss_denominator=denominator,
            )
        return h_TD, blocks

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if positions is None:
            raise ValueError(
                "Inkling 2 requires positions within each packed document."
            )
        # Shared by every layer visit. The RL generator passes no attention metadata:
        # its convolutions read their request boundaries from vLLM.
        cu_seqlens = (
            None
            if attention_metadata is None
            else short_conv_offsets(
                positions, padding_mask, self.config.max_context_length
            )
        )
        h_TD = self.embed_norm(h)
        h_TD, blocks = self._run_layers(
            h_TD,
            positions,
            cu_seqlens,
            padding_mask,
            None if aux_loss_denominators is None else aux_loss_denominators[0],
            attention_metadata,
        )
        final_TD = _mix_blocks(
            self.final_query,
            h_TD,
            *blocks,
            eps=self.eps,
        )[:, 0]
        final_TD = self._pre_lm_head_norm_and_gather(final_TD).to(h_TD.dtype)
        return final_TD if self._skip_lm_head else self.lm_head(final_TD)

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)


@dataclass(kw_only=True, frozen=True)
class Inkling2Loop:
    """Visit the same layers in [start, end) on each pass."""

    start: int
    end: int
    passes: int


class Inkling2Mini(Inkling2):
    """Recurrent Inkling 2 Mini with tied middle blocks, not copied decoder layers."""

    @dataclass(kw_only=True, slots=True)
    class Config(Inkling2.Config):
        loop: Inkling2Loop
        preserve_dtype_params: tuple[str, ...] = ("final_query", "message_query")

        def __post_init__(self) -> None:
            Inkling2.Config.__post_init__(self)
            loop = self.loop
            if not 0 < loop.start < loop.end <= len(self.layers) or loop.passes < 2:
                raise ValueError(
                    "Inkling 2 Mini needs a nonempty recurrent core and at least two passes"
                )
            for i, layer in enumerate(self.layers):
                if (layer.message_gate is not None) != (loop.start <= i < loop.end):
                    raise ValueError(
                        "Only layers in the recurrent core require message gates"
                    )
            block_size = self.layers[loop.start].block_size
            if loop.start % block_size or loop.end % block_size:
                raise ValueError(
                    "The recurrent core must start and end on residual block boundaries"
                )

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            assert isinstance(model, Inkling2Mini)
            first_pass = Inkling2.Config.build_flops_estimator(
                self,
                model,
                seq_len=seq_len,
                excluded_submodules=excluded_submodules,
            )
            loop = self.loop
            repeated = 0
            # The base estimate counts every gate once. Gates are used on all
            # passes except the first; all remaining core weights run every pass.
            gate_flops = (
                0 if model in excluded_submodules else 6 * model.message_query.numel()
            )
            for i in range(loop.start, loop.end):
                block = model.layers[str(i)]
                assert (
                    isinstance(block, Inkling2Block) and block.message_gates is not None
                )
                repeated += active_parameter_flops_per_token(
                    block,
                    excluded_submodules=(*excluded_submodules, block.message_gates),
                )
                gate_flops += active_parameter_flops_per_token(
                    block.message_gates, excluded_submodules=excluded_submodules
                )
            extra = repeated * (loop.passes - 1) + gate_flops * (loop.passes - 2)
            core_attentions = [c.attention for c in self.layers[loop.start : loop.end]]

            def estimate(batch: Mapping[str, Any]) -> int:
                positions_T = batch["positions"][~batch["padding_mask"]]
                attention = sum(config.flops(positions_T) for config in core_attentions)
                return (
                    first_pass(batch)
                    + extra * positions_T.numel()
                    + (loop.passes - 1) * attention
                )

            return estimate

    def __init__(self, config: Config):
        super().__init__(config)
        self.loop = config.loop
        self.message_query = nn.Parameter(
            torch.empty(
                self.loop.end - self.loop.start, 4, config.dim, dtype=torch.float32
            )
        )

    def _run_layers(
        self,
        h_TD: torch.Tensor,
        positions_T: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
        denominator: torch.Tensor | None,
        attention_metadata: AttentionMetadataMap | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        loop = self.loop
        kwargs = {
            "cu_seqlens": cu_seqlens,
            "padding_mask": padding_mask,
            "aux_loss_denominator": denominator,
            "attention_metadata": attention_metadata,
        }
        blocks: list[torch.Tensor] = []
        for i in range(loop.start):
            h_TD, *blocks = self.layers[str(i)](
                h_TD, *blocks, positions_T=positions_T, loop_pass=0, **kwargs
            )
        prelude_TD, prelude_blocks = h_TD, blocks
        for loop_pass in range(loop.passes):
            # The first block appended in the core is the shared prelude, not
            # a message. Only completed core blocks and its final partial recur.
            message_blocks = blocks[len(prelude_blocks) + 1 :]
            message_partial_TD = h_TD
            h_TD, blocks = prelude_TD, prelude_blocks
            for i in range(loop.start, loop.end):
                messages_TQD = (
                    _mix_blocks(
                        self.message_query[i - loop.start],
                        message_partial_TD,
                        *message_blocks,
                        eps=self.eps,
                    )
                    if loop_pass
                    else None
                )
                h_TD, *blocks = self.layers[str(i)](
                    h_TD,
                    *blocks,
                    positions_T=positions_T,
                    loop_pass=loop_pass,
                    messages_TQD=messages_TQD,
                    **kwargs,
                )
        for i in range(loop.end, len(self.layers)):
            h_TD, *blocks = self.layers[str(i)](
                h_TD, *blocks, positions_T=positions_T, loop_pass=0, **kwargs
            )
        return h_TD, blocks
