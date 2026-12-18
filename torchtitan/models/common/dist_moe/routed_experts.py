# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan module boundary for Dist-MoE routed experts.

Shape suffixes use ``T`` for local input tokens, ``K`` for selected experts,
``E`` for local experts, ``F`` for expert intermediate dimension, and ``D``
for model dimension.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.module import Module

from torchtitan.models.common.linear import GroupedLinear
from torchtitan.quantization._fsdp_tensor import (
    _ShardedFSDPTensor,
    _UnshardedFSDPTensor,
)

from . import _dist_moe as dist_moe
from .runtime import DistMoeRuntime


# Parameters each Dist-MoE activation requires; every other one must be None.
_ACTIVATION_PARAMETERS: dict[str, frozenset[str]] = {
    "swiglu": frozenset(),
    "swiglu_clamped": frozenset({"swiglu_alpha", "swiglu_limit"}),
    "situ_glu": frozenset({"situ_glu_gate_beta", "situ_glu_up_beta"}),
}


@local_compile(
    "dist_moe_padded_route_mask",
    is_batch_invariant=True,
    is_bitwise=True,
    options={"combo_kernels": True},
)
def _mask_padded_routes(
    topk_expert_ids_TK: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    padding_mask_T: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    padding_mask_TK = padding_mask_T.unsqueeze(-1)
    return (
        topk_expert_ids_TK.masked_fill(padding_mask_TK, -1),
        topk_scores_TK.masked_fill(padding_mask_TK, 0.0),
    )


class DistMoeRoutedExperts(Module):
    """BF16 routed experts executed by the standalone Dist-MoE backend.

    W13 and W2 remain ordinary TorchTitan modules so parameter, FSDP,
    optimizer, and checkpoint ownership does not change. Their module
    ``forward`` methods are not called: Dist-MoE consumes the weights directly
    and owns dispatch, the configured gated activation, expert GEMMs, and
    combine.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        """Configure BF16-specific Dist-MoE execution.

        Args:
            w13: Grouped gate/up projection with stored shape ``(E, 2, F, D)``.
            w2: Grouped down projection with stored shape ``(E, D, F)``.
            top_k: Number of experts selected for each local input token.
            output_postprocess: Optional module that Dist-MoE calls on each
                route's expert output, before score weighting and top-k
                reduction.
            inplace_wgrad_accum: Whether Dist-MoE writes W13/W2 gradients
                directly into existing standard ``parameter.grad`` buffers.
                This is enabled by default and remains visible to graph tracing.
            bf16_grouped_gemm_preset: Optional expert override for the annex's
                BF16 FPROP/DGRAD grouped-GEMM schedule. ``None`` selects the
                shape-aware production defaults.
            activation: Expert activation implemented by the Dist-MoE kernels.
            swiglu_alpha: Sigmoid multiplier when ``activation`` is clamped
                SwiGLU; otherwise ``None``.
            swiglu_limit: Gate and up-projection bound when ``activation`` is
                clamped SwiGLU; otherwise ``None``.
            situ_glu_gate_beta: Tanh bound for the gate input when
                ``activation`` is SiTU-GLU; otherwise ``None``.
            situ_glu_up_beta: Tanh bound for the up input when ``activation``
                is SiTU-GLU; otherwise ``None``.
        """

        w13: GroupedLinear.Config
        w2: GroupedLinear.Config
        top_k: int
        output_postprocess: Module.Config | None = None
        inplace_wgrad_accum: bool = True
        bf16_grouped_gemm_preset: dist_moe.Bf16GroupedGemmPreset | None = None
        activation: Literal["swiglu", "swiglu_clamped", "situ_glu"] = "swiglu"
        swiglu_alpha: float | None = None
        swiglu_limit: float | None = None
        situ_glu_gate_beta: float | None = None
        situ_glu_up_beta: float | None = None

        def __post_init__(self) -> None:
            """Validate expert dimensions consumed by the annex kernels."""
            if self.w13.group_size != self.w2.group_size:
                raise ValueError("w13 and w2 must contain the same number of experts")
            if self.w13.in_features != self.w2.out_features:
                raise ValueError("w13 input and w2 output dimensions must match")
            if self.w13.num_linears != 2:
                raise ValueError("w13 output must contain gate and up projections")
            if self.w13.out_features != self.w2.in_features:
                raise ValueError("w13 output and w2 input dimensions must match")
            if self.w2.num_linears != 1:
                raise ValueError("w2 must contain one down projection")
            if self.top_k <= 0:
                raise ValueError("top_k must be positive")
            required = _ACTIVATION_PARAMETERS.get(self.activation)
            if required is None:
                raise ValueError(f"unsupported Dist-MoE activation {self.activation!r}")
            given = {
                name
                for name in frozenset().union(*_ACTIVATION_PARAMETERS.values())
                if getattr(self, name) is not None
            }
            if given != required:
                raise ValueError(
                    f"activation={self.activation!r} requires exactly "
                    f"{sorted(required)}; got {sorted(given)}"
                )

    def __init__(self, config: Config):
        Module.__init__(self)
        self.w13 = config.w13.build()
        self.w2 = config.w2.build()
        self.output_postprocess = (
            config.output_postprocess.build()
            if config.output_postprocess is not None
            else None
        )
        self.hidden_dim = config.w13.in_features
        self.intermediate_dim = config.w2.in_features
        self.num_experts = config.w13.group_size
        self.top_k = config.top_k
        self.inplace_wgrad_accum = config.inplace_wgrad_accum
        self.bf16_grouped_gemm_preset = config.bf16_grouped_gemm_preset
        self.block_scaled_config: dist_moe.BlockScaledConfig | None = None
        self.activation = config.activation
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        self.situ_glu_gate_beta = config.situ_glu_gate_beta
        self.situ_glu_up_beta = config.situ_glu_up_beta
        self._runtime: DistMoeRuntime | None = None

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        """Leave communication and activation storage to the shared runtime."""
        del buffer_device

    def _wrap_expert_weights(
        self,
        w13_factory: Callable[[torch.Tensor], _ShardedFSDPTensor],
        w2_factory: Callable[[torch.Tensor], _ShardedFSDPTensor],
    ) -> None:
        """Wrap ``w13`` and ``w2`` in FSDP extension tensors, preserving SPMD types."""
        for proj, factory in ((self.w13, w13_factory), (self.w2, w2_factory)):
            if isinstance(proj.weight, _ShardedFSDPTensor):
                continue
            weight = proj.weight
            wrapped = torch.nn.Parameter(
                factory(weight.data),
                requires_grad=weight.requires_grad,
            )
            spmd.assert_type_like(wrapped, weight)
            proj.weight = wrapped

    def _weight_operands(
        self,
    ) -> tuple[
        torch.Tensor | dist_moe.PreparedWeight | dist_moe.PreparedBf16Weight,
        torch.Tensor | dist_moe.PreparedWeight | dist_moe.PreparedBf16Weight,
    ]:
        """Return W13 and W2 operands for the annex invocation."""
        w13_E2FD = self.w13.weight
        w2_EDF = self.w2.weight
        w13_EFD = w13_E2FD.flatten(1, 2)
        return w13_EFD, w2_EDF

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run distributed dispatch, expert computation, and combine.

        Args:
            x_TD: Local input tokens with model dimension ``D``.
            topk_scores_TK: Selected routing weights for ``K`` experts.
            topk_expert_ids_TK: Selected global expert IDs.
            routing_map_TE: Unused; Dist-MoE dispatches from ``topk_expert_ids_TK``.
            padding_mask_T: Optional bool ``(T,)``, true for rows the caller
                padded. Their routes get expert ID ``-1`` and score ``0``, which
                Dist-MoE never dispatches, and their output rows are zero.

        Returns:
            Combined local expert output with shape ``(T, D)``.
        """
        del routing_map_TE
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("Dist-MoE context is not initialized")
        if padding_mask_T is not None:
            topk_expert_ids_TK, topk_scores_TK = _mask_padded_routes(
                topk_expert_ids_TK, topk_scores_TK, padding_mask_T
            )
        # Every EP rank must pass the annex the same row count, and local batches
        # can differ across ranks. Pad to the call's count with rows routed to
        # expert -1, then slice the output.
        num_tokens = x_TD.shape[0]
        num_call_tokens = runtime.num_local_input_tokens_for_call(num_tokens)
        num_padded_tokens = num_call_tokens - num_tokens
        if num_padded_tokens < 0:
            raise ValueError(
                f"{num_tokens} local tokens exceed the Dist-MoE call's {num_call_tokens}"
            )
        if num_padded_tokens > 0:
            # Dist-MoE requires score 0 on -1 routes. The zero input rows are
            # never dispatched.
            x_TD = F.pad(x_TD, (0, 0, 0, num_padded_tokens))
            topk_scores_TK = F.pad(topk_scores_TK, (0, 0, 0, num_padded_tokens))
            topk_expert_ids_TK = F.pad(
                topk_expert_ids_TK, (0, 0, 0, num_padded_tokens), value=-1
            )
        w13_operand, w2_operand = self._weight_operands()
        execution_options = dist_moe.ExecutionOptions(
            inplace_wgrad_accum=self.inplace_wgrad_accum,
            experts_output_postprocess=self.output_postprocess,
            # -1 routes come from the padding mask (rows inside the call) and
            # from the pad above (rows appended up to the call size). A Python
            # callback otherwise reads unspecified storage in those rows, and
            # their stale values can reach its gradients.
            zero_out_padded_callback_inputs=(
                self.output_postprocess is not None
                and (padding_mask_T is not None or num_padded_tokens > 0)
            ),
        )
        out_TD = remat.region(
            dist_moe.routed_experts,
            self.remat_region_name("dist_moe"),
            recompute=False,
        )(
            x_TD.contiguous(),
            topk_expert_ids_TK.contiguous(),
            topk_scores_TK.contiguous(),
            w13_operand,
            w2_operand,
            runtime.context,
            options=execution_options,
        )
        remat.recompute_needs_tensor(out_TD)
        return out_TD[:num_tokens] if num_padded_tokens > 0 else out_TD


_BF16_BLOCK_MAJOR_K_MULTIPLE = 64


@dataclass(frozen=True, slots=True)
class _DistMoeBf16Operands:
    """Prepared BF16 block-major weight buffer owned by one FSDP unshard lifetime."""

    block_major_data: torch.Tensor

    def prepared(self, *, interleaved_fc13: bool) -> dist_moe.PreparedBf16Weight:
        """Build a ``PreparedBf16Weight`` handle over ``block_major_data``."""
        # TODO: switch to a public PreparedBf16Weight constructor once
        # meta-pytorch/dist_moe exposes one.
        return dist_moe.PreparedBf16Weight._create(
            block_major_data=self.block_major_data,
            interleaved_fc13=interleaved_fc13,
        )


def _prepare_bf16_weight(
    logical_tensor: torch.Tensor,
    *,
    fuse_swiglu: bool,
    out: _DistMoeBf16Operands | None = None,
) -> _DistMoeBf16Operands:
    """Pack a row-major BF16 expert weight into block-major layout, refilling ``out`` in place."""
    row_major_EOI = (
        logical_tensor.flatten(1, 2) if logical_tensor.ndim == 4 else logical_tensor
    )
    if out is None:
        prepared = dist_moe.prepare_bf16_block_major_weight(
            row_major_EOI.contiguous(), fuse_swiglu=fuse_swiglu
        )
        return _DistMoeBf16Operands(prepared.block_major_data)
    dist_moe.prepare_bf16_block_major_weight(
        row_major_EOI.contiguous(),
        fuse_swiglu=fuse_swiglu,
        out=out.prepared(interleaved_fc13=fuse_swiglu),
    )
    return out


class _DistMoeBf16ShardedTensor(_ShardedFSDPTensor):
    """FSDP extension tensor preparing BF16 expert weights in block-major layout on unshard."""

    fuse_swiglu: bool

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        fuse_swiglu: bool = False,
        **logical_metadata,
    ) -> None:
        super().__init__(tensor, **logical_metadata)
        self.fuse_swiglu = fuse_swiglu

    def __tensor_flatten__(self) -> tuple[list[str], tuple[Any, ...]]:
        return ["_tensor"], (self.dtype, self.fuse_swiglu)

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, metadata, outer_size, outer_stride):
        del outer_size, outer_stride
        _, fuse_swiglu = metadata
        return cls(inner_tensors["_tensor"], fuse_swiglu=fuse_swiglu)

    def _rewrap(self, tensor: torch.Tensor) -> "_DistMoeBf16ShardedTensor":
        return _DistMoeBf16ShardedTensor(tensor, fuse_swiglu=self.fuse_swiglu)

    def _build_operands(
        self,
        logical_tensor: torch.Tensor,
        out: _DistMoeBf16Operands | None = None,
    ) -> _DistMoeBf16Operands:
        return _prepare_bf16_weight(
            logical_tensor, fuse_swiglu=self.fuse_swiglu, out=out
        )


class BlockMajorBf16DistMoeRoutedExperts(DistMoeRoutedExperts):
    """Inference-only BF16 Dist-MoE experts keeping block-major weights across FSDP unshards."""

    @dataclass(kw_only=True, slots=True)
    class Config(DistMoeRoutedExperts.Config):
        def __post_init__(self) -> None:
            DistMoeRoutedExperts.Config.__post_init__(self)
            if (
                self.w13.in_features % _BF16_BLOCK_MAJOR_K_MULTIPLE != 0
                or self.w2.in_features % _BF16_BLOCK_MAJOR_K_MULTIPLE != 0
            ):
                raise ValueError(
                    "BlockMajorBf16DistMoeRoutedExperts requires hidden_dim and "
                    f"intermediate_dim to be multiples of {_BF16_BLOCK_MAJOR_K_MULTIPLE}"
                )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._fuse_swiglu = dist_moe.should_fuse_bf16_swiglu(
            self.hidden_dim, config.activation
        )
        self._wrap_expert_weights(
            lambda t: _DistMoeBf16ShardedTensor(t, fuse_swiglu=self._fuse_swiglu),
            lambda t: _DistMoeBf16ShardedTensor(t, fuse_swiglu=False),
        )

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        super()._parallelize(parallelism_context)
        self._wrap_expert_weights(
            lambda t: _DistMoeBf16ShardedTensor(t, fuse_swiglu=self._fuse_swiglu),
            lambda t: _DistMoeBf16ShardedTensor(t, fuse_swiglu=False),
        )

    def _weight_operands(
        self,
    ) -> tuple[dist_moe.PreparedBf16Weight, dist_moe.PreparedBf16Weight]:
        w13_E2FD = self.w13.weight
        w2_EDF = self.w2.weight
        if not (
            isinstance(w13_E2FD, _UnshardedFSDPTensor)
            and isinstance(w2_EDF, _UnshardedFSDPTensor)
        ):
            raise RuntimeError(
                "BlockMajorBf16DistMoeRoutedExperts requires FSDP-unsharded weights "
                "(prepared during FSDP all-gather)."
            )
        return (
            w13_E2FD.operands.prepared(interleaved_fc13=self._fuse_swiglu),
            w2_EDF.operands.prepared(interleaved_fc13=False),
        )
