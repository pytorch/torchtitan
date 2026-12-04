# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

import spmd_types as spmd
import torch
import torch_remat as remat
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext

from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common.attention import (
    AttentionMetadataMap,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.attn_gym import causal_conv1d, require_attn_gym
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE, register_moe_load_balancing_hook
from torchtitan.models.common.nn_modules import RMSNorm

from .attention import (
    InklingAttention,
    InklingInnerAttention,
    short_convolution,
    uses_cuda_short_conv,
)
from .state_dict_adapter import InklingStateDictAdapter

# T = tokens, D = hidden width, B = residual blocks, Q = learned queries,
# K = convolution taps, G = message gate rank, V = output vocabulary.


def _normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class InklingRMSNorm(RMSNorm):
    """Apply the learned scale before rounding back to the activation dtype."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        assert self.eps is not None
        return (self.weight * _normalize(input, self.eps)).to(input.dtype)


class InklingLMHead(Linear):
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


# Each data rank mixes its own tokens with the same learned queries.
@spmd.local_map(
    in_types=({"dp": spmd.R}, {"dp": spmd.S(0)}, {"dp": spmd.S(0)}, None),
    out_types={"dp": spmd.S(0)},
)
def _mix_blocks(
    query: torch.Tensor, blocks_TBD: torch.Tensor, partial_TD: torch.Tensor, eps: float
) -> torch.Tensor:
    """Attend over normalized completed blocks and the partial block at each token."""
    with torch.autocast(partial_TD.device.type, enabled=False):
        states_TBD = _normalize(
            torch.cat((blocks_TBD, partial_TD.unsqueeze(1)), 1), eps
        )
        query_QD = query.reshape(-1, partial_TD.size(-1))
        scores_TQB = (query_QD @ states_TBD.transpose(1, 2)) * query_QD.size(-1) ** -0.5
        return scores_TQB.softmax(-1) @ states_TBD


class InklingMessageGate(Module):
    """Mix one previous-pass message into a recurrent layer's input."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        down_proj: Linear.Config
        forget_gate_proj: Linear.Config
        message_gate_proj: Linear.Config
        eps: float = 1e-6

    def __init__(self, config: Config):
        super().__init__()
        self.down_proj = config.down_proj.build()
        self.forget_gate_proj = config.forget_gate_proj.build().float()
        self.message_gate_proj = config.message_gate_proj.build().float()
        self.eps = config.eps

    def forward(self, x_TD: torch.Tensor, message_TD: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat(
            (_normalize(x_TD, self.eps), _normalize(message_TD, self.eps)), -1
        )
        gate_TG = self.down_proj(inputs.to(self.down_proj.weight.dtype))
        remat.recompute_needs_tensor(gate_TG)
        with torch.autocast(x_TD.device.type, enabled=False):
            gate_TG = gate_TG.float()
            forget_TD = self.forget_gate_proj(gate_TG)
            gain_TD = self.message_gate_proj(gate_TG)
            remat.recompute_needs_tensor(forget_TD, gain_TD)
            return (
                1 - forget_TD.tanh()
            ) * x_TD.float() + gain_TD.tanh() * message_TD.float()


class InklingBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: InklingAttention.Config  # pyrefly: ignore[bad-override]
        attention_norm: InklingRMSNorm.Config  # pyrefly: ignore[bad-override]
        ffn_norm: InklingRMSNorm.Config  # pyrefly: ignore[bad-override]
        feed_forward: MoE.Config  # pyrefly: ignore[bad-override]
        layer_idx: int
        block_size: int
        conv_kernel: int
        message_gate: InklingMessageGate.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.feed_forward = config.feed_forward.build()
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
            torch.empty(dim, 1, config.conv_kernel, dtype=torch.float32)
        )
        self.ffn_conv = nn.Parameter(torch.empty_like(self.attention_conv))

    def forward(
        self,
        x_TD: torch.Tensor,
        blocks_TBD: torch.Tensor,
        positions_T: torch.Tensor,
        *,
        messages_TQD: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_TD = k_TD = v_TD = x_TD
        if self.attn_query is not None:
            sources_TQD = _mix_blocks(self.attn_query, blocks_TBD, x_TD, self.eps)
            if self.k_norm is None:
                q_TD = k_TD = v_TD = sources_TQD[:, 0]
            else:
                q_TD, k_TD, v_TD = sources_TQD.unbind(1)

        if messages_TQD is not None:
            assert self.message_gates is not None
            q_TD = self.message_gates["q"](q_TD, messages_TQD[:, 0])
            k_TD = self.message_gates["k"](k_TD, messages_TQD[:, 1])
            v_TD = self.message_gates["v"](v_TD, messages_TQD[:, 2])
        q_TD = self.attention_norm(q_TD).to(x_TD.dtype)
        if self.k_norm is not None:
            assert self.v_norm is not None
            k_TD = self.k_norm(k_TD).to(x_TD.dtype)
            v_TD = self.v_norm(v_TD).to(x_TD.dtype)
        elif messages_TQD is not None:
            k_TD = self.attention_norm(k_TD).to(x_TD.dtype)
            v_TD = self.attention_norm(v_TD).to(x_TD.dtype)
        else:
            k_TD = v_TD = q_TD
        attn_TD = self.attention(q_TD, k_TD, v_TD, positions_T, cu_seqlens=cu_seqlens)
        partial_TD = short_convolution(
            attn_TD, self.attention_conv, positions_T, cu_seqlens=cu_seqlens
        ).float()
        if self.is_boundary:
            blocks_TBD = torch.cat((blocks_TBD, x_TD.unsqueeze(1)), 1)
        else:
            partial_TD = partial_TD + x_TD.float()
        mlp_TD = _mix_blocks(self.mlp_query, blocks_TBD, partial_TD, self.eps)[:, 0]
        if messages_TQD is not None:
            assert self.message_gates is not None
            mlp_TD = self.message_gates["mlp"](mlp_TD, messages_TQD[:, 3])
        mlp_TD = self.feed_forward(
            self.ffn_norm(mlp_TD).to(x_TD.dtype),
            padding_mask_T=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
        )
        mlp_TD = short_convolution(
            mlp_TD, self.ffn_conv, positions_T, cu_seqlens=cu_seqlens
        )
        return (partial_TD + mlp_TD.float()).to(x_TD.dtype), blocks_TBD


class InklingModel(Decoder):
    """Native Inkling 2 Small text decoder."""

    state_dict_adapter_cls = InklingStateDictAdapter

    @staticmethod
    def validate_parallelism(parallelism: ParallelismConfig) -> None:
        if (
            parallelism.tensor_parallel_degree != 1
            or parallelism.context_parallel_degree != 1
            or parallelism.pipeline_parallel_degree != 1
        ):
            raise ValueError("Inkling supports FSDP and EP, not TP, CP or PP.")

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        **kwargs: Any,
    ) -> Self:
        self.validate_parallelism(parallelism)
        if uses_cuda_short_conv(parallelism_context.world_mesh.device_type):
            require_attn_gym(causal_conv1d)
        return super().parallelize(
            parallelism_context=parallelism_context, parallelism=parallelism, **kwargs
        )

    def pipeline(self, **kwargs: Any):
        raise ValueError("Inkling pipeline parallelism is not implemented.")

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        layers: list[InklingBlock.Config]  # pyrefly: ignore[bad-override]
        embed_norm: InklingRMSNorm.Config
        lm_head: InklingLMHead.Config  # pyrefly: ignore[bad-override]

    def __init__(self, config: Config):
        super().__init__(config)
        self.embed_norm = config.embed_norm.build()
        self.eps = config.embed_norm.eps
        self.final_query = nn.Parameter(torch.empty(config.dim, dtype=torch.float32))

    def _run_layers(
        self,
        h_TD: torch.Tensor,
        blocks_TBD: torch.Tensor,
        positions_T: torch.Tensor,
        padding_mask: torch.Tensor | None,
        denominator: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for layer in self.layers.values():
            h_TD, blocks_TBD = layer(
                h_TD,
                blocks_TBD,
                positions_T,
                cu_seqlens=cu_seqlens,
                padding_mask=padding_mask,
                aux_loss_denominator=denominator,
            )
        return h_TD, blocks_TBD

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_TD = self.embed_norm(h)
        positions_T = (
            torch.arange(h_TD.size(0), device=h_TD.device)
            if positions is None
            else positions
        )
        # The Trainer prepares these packed offsets once per microbatch. Direct
        # model calls must honor the same document boundaries on every visit.
        metadata = (attention_metadata or {}).get(InklingInnerAttention)
        if metadata is None:
            metadata = InklingInnerAttention.Config.build_attention_metadata(
                positions_T,
                padding_mask=padding_mask,
                max_num_documents=1 if positions is None else None,
                max_context_length=self.config.max_context_length,
            )
        assert metadata is None or isinstance(metadata, VarlenAttentionMetadata)
        blocks_TBD = h_TD.unsqueeze(1)[:, :0]
        h_TD, blocks_TBD = self._run_layers(
            h_TD,
            blocks_TBD,
            positions_T,
            padding_mask,
            None if aux_loss_denominators is None else aux_loss_denominators[0],
            metadata.cu_seq_q if metadata is not None else None,
        )
        final_TD = _mix_blocks(self.final_query, blocks_TBD, h_TD, self.eps)[:, 0]
        final_TD = self._pre_lm_head_norm_and_gather(final_TD).to(h_TD.dtype)
        return final_TD if self._skip_lm_head else self.lm_head(final_TD)

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)


@dataclass(kw_only=True, frozen=True)
class InklingLoop:
    """Visit the same layers in [start, end) on each pass."""

    start: int
    end: int
    passes: int


class InklingMiniModel(InklingModel):
    """Recurrent Inkling 2 Mini with tied middle blocks, not copied decoder layers."""

    @dataclass(kw_only=True, slots=True)
    class Config(InklingModel.Config):
        loop: InklingLoop

        def __post_init__(self) -> None:
            InklingModel.Config.__post_init__(self)
            loop = self.loop
            if not 0 < loop.start < loop.end <= len(self.layers) or loop.passes < 2:
                raise ValueError(
                    "Inkling Mini needs a nonempty recurrent core and at least two passes"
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
            assert isinstance(model, InklingMiniModel)
            first_pass = InklingModel.Config.build_flops_estimator(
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
                    isinstance(block, InklingBlock) and block.message_gates is not None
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
        blocks_TBD: torch.Tensor,
        positions_T: torch.Tensor,
        padding_mask: torch.Tensor | None,
        denominator: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loop = self.loop
        kwargs = {
            "padding_mask": padding_mask,
            "aux_loss_denominator": denominator,
            "cu_seqlens": cu_seqlens,
        }
        for i in range(loop.start):
            h_TD, blocks_TBD = self.layers[str(i)](
                h_TD, blocks_TBD, positions_T, **kwargs
            )
        prelude_TD, prelude_TBD = h_TD, blocks_TBD
        for step in range(loop.passes):
            # The first block appended in the core is the shared prelude, not
            # a message. Only completed core blocks and its final partial recur.
            previous_TBD = blocks_TBD[:, prelude_TBD.size(1) + 1 :]
            previous_TD = h_TD
            h_TD, blocks_TBD = prelude_TD, prelude_TBD
            for i in range(loop.start, loop.end):
                messages_TQD = (
                    _mix_blocks(
                        self.message_query[i - loop.start],
                        previous_TBD,
                        previous_TD,
                        self.eps,
                    )
                    if step
                    else None
                )
                h_TD, blocks_TBD = self.layers[str(i)](
                    h_TD, blocks_TBD, positions_T, messages_TQD=messages_TQD, **kwargs
                )
        for i in range(loop.end, len(self.layers)):
            h_TD, blocks_TBD = self.layers[str(i)](
                h_TD, blocks_TBD, positions_T, **kwargs
            )
        return h_TD, blocks_TBD
