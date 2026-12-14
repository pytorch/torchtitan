# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field
from typing import Any, Self

import torch
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import local_compile, LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import (
    AttentionMetadataMap,
    FlexAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE, register_moe_load_balancing_hook
from torchtitan.models.common.nn_modules import RMSNorm
from .attention import Inkling2Attention, short_convolution
from .state_dict_adapter import Inkling2StateDictAdapter

# T = tokens, D = hidden width, B = residual blocks, Q = learned queries,
# V = output vocabulary.


def _normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class Inkling2RMSNorm(RMSNorm):
    """Accept FP32 block-mix inputs with BF16 weights, as HF does."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        assert self.eps is not None
        return (self.weight * _normalize(input, self.eps)).to(input.dtype)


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


# Guards specialize on len(blocks), the partial's dtype, the query's rank and
# grad mode: Small's schedule compiles 26 graphs for training and 24 more for
# no-grad evaluation (default limit 8).
@local_compile(
    "inkling2_block_mix", batch_invariant=True, dynamic=True, recompile_limit=64
)
def _mix_blocks(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    *blocks: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Mix block snapshots and the current partial block at each token.

    blocks are normalized FP32 [T, D] snapshots; partial_TD is normalized here.
    """
    with torch.autocast(partial_TD.device.type, enabled=False):
        query_QD = query.reshape(-1, partial_TD.size(-1))
        states = [*blocks, _normalize(partial_TD, eps)]
        # Scoring and summing snapshots one by one with pointwise ops and
        # reductions lets Inductor fuse the mix into a few kernels that read
        # each snapshot in place, without a [T, B+1, D] stack or per-snapshot
        # matmul launches.
        scores_TQB = torch.stack(
            [(s_TD.unsqueeze(1) * query_QD).sum(-1) for s_TD in states], -1
        )
        probs_TQB = (scores_TQB * query_QD.size(-1) ** -0.5).softmax(-1)
        out_TQD = probs_TQB[..., 0, None] * states[0].unsqueeze(1)
        for b, s_TD in enumerate(states[1:], 1):
            out_TQD = out_TQD + probs_TQB[..., b, None] * s_TD.unsqueeze(1)
        return out_TQD


class Inkling2Block(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: Inkling2Attention.Config  # pyrefly: ignore[bad-override]
        attention_norm: Inkling2RMSNorm.Config  # pyrefly: ignore[bad-override]
        ffn_norm: Inkling2RMSNorm.Config  # pyrefly: ignore[bad-override]
        feed_forward: MoE.Config  # pyrefly: ignore[bad-override]
        layer_idx: int
        block_size: int
        conv_kernel_size: int

        def __post_init__(self) -> None:
            if self.block_size < 1 or self.conv_kernel_size < 1:
                raise ValueError("block_size and conv_kernel_size must be positive")

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.feed_forward = config.feed_forward.build()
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
        attention_metadata: AttentionMetadataMap,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Return the layer output followed by the block snapshots.

        Snapshots pass in and out as flat tensors: torch_remat rejects nested
        outputs, and only positional tensors reach saved-tensor hooks such as
        block-input offload.
        """
        q_TD = k_TD = v_TD = x_TD
        if self.attn_query is not None:
            sources_TQD = _mix_blocks(
                self.attn_query,
                x_TD,
                *blocks,
                eps=self.eps,
            )
            if self.k_norm is None:
                q_TD = k_TD = v_TD = sources_TQD[:, 0]
            else:
                q_TD, k_TD, v_TD = sources_TQD.unbind(1)

        q_TD = self.attention_norm(q_TD).to(x_TD.dtype)
        if self.k_norm is None:
            k_TD = v_TD = q_TD
        else:
            assert self.v_norm is not None
            k_TD = self.k_norm(k_TD).to(x_TD.dtype)
            v_TD = self.v_norm(v_TD).to(x_TD.dtype)
        attention_mask = attention_metadata[type(self.attention.inner_attention)]
        assert isinstance(attention_mask, FlexAttentionMetadata)
        attn_TD = self.attention(q_TD, k_TD, v_TD, positions_T, attention_mask)
        partial_TD = short_convolution(
            attn_TD, self.attention_conv, positions_T
        ).float()
        if self.is_boundary:
            # Reusing the FP32 snapshot also accumulates its mix gradients in FP32.
            blocks = (*blocks, _normalize(x_TD, self.eps))
        else:
            partial_TD = partial_TD + x_TD.float()
        mlp_TD = _mix_blocks(
            self.mlp_query,
            partial_TD,
            *blocks,
            eps=self.eps,
        )[:, 0]
        mlp_TD = self.feed_forward(
            self.ffn_norm(mlp_TD).to(x_TD.dtype),
            padding_mask_T=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
        )
        mlp_TD = short_convolution(mlp_TD, self.ffn_conv, positions_T)
        return (partial_TD + mlp_TD.float()).to(x_TD.dtype), *blocks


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
                regions=["loss", "fused_binary_activation", "inkling2_block_mix"]
            )
        )

    def __init__(self, config: Config):
        super().__init__(config)
        self.embed_norm = config.embed_norm.build()
        self.eps = config.embed_norm.eps
        self.final_query = nn.Parameter(torch.empty(config.dim, dtype=torch.float32))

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
        if attention_metadata is None:
            raise ValueError("Inkling 2 requires packed-document attention metadata.")
        h_TD = self.embed_norm(h)
        blocks: list[torch.Tensor] = []
        denominator = (
            None if aux_loss_denominators is None else aux_loss_denominators[0]
        )
        for layer in self.layers.values():
            h_TD, *blocks = layer(
                h_TD,
                *blocks,
                positions_T=positions,
                attention_metadata=attention_metadata,
                padding_mask=padding_mask,
                aux_loss_denominator=denominator,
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
        super()._register_optimizer_hooks(optimizers, model_parts, parallelism_context)
        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)
