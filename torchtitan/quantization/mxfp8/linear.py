# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 linear training with FSDP-managed 32x32 weight caches.

Tensor shape suffixes:
    M: flattened token rows
    N: output features
    K: input features
"""

import math
from dataclasses import dataclass
from typing import Literal

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from torchao.prototype.moe_training.kernels.mxfp8.quant import (
    # TODO: use a public TorchAO availability check once one exists.
    _mxfp8_cutedsl_kernels_available,
    mxfp8_quantize_2d_1x32_32x1_cutedsl,
    mxfp8_quantize_2d_1x32_cutedsl,
    mxfp8_quantize_2d_32x1_cutedsl,
)
from torchao.prototype.mx_formats.kernels import (
    mxfp8_quantize_cuda,
    triton_mx_block_rearrange,
)

from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    running_grad,
    uses_inplace_wgrad_accum,
)

from .._fsdp_tensor import _UnshardedFSDPTensor
from .tensor import (
    _LinearShardedTensorWithMXFP8Compute,
    _MXFP8_BLOCK_SIZE,
    _quantize_mxfp8_weight,
)


__all__ = [
    "InputActivationFormatForBackward",
    "MXFP8Linear",
]

# Activation and gradient quantization takes a scaling mode; the 32x32 weight
# cast hardcodes RCEIL. Pin the two to match, so both operands of a GEMM round
# their E8M0 scales the same way. This is TorchAO's current default too, but
# relying on that would let a default change silently desync them.
_MXFP8_SCALING_MODE = "rceil"
# The CuTeDSL casts write blocked scales directly but need both matrix axes to
# be multiples of the 128-row scale tile.
_CUTEDSL_ALIGNMENT = 128


InputActivationFormatForBackward = Literal["bf16", "mxfp8"]
_INPUT_ACTIVATION_FORMATS_FOR_BACKWARD = ("bf16", "mxfp8")


def _pad_rows(x_MK: torch.Tensor) -> tuple[torch.Tensor, int]:
    num_rows = x_MK.shape[0]
    num_padded_rows = (
        (num_rows + _MXFP8_BLOCK_SIZE - 1) // _MXFP8_BLOCK_SIZE
    ) * _MXFP8_BLOCK_SIZE
    if num_padded_rows == num_rows:
        return x_MK, num_rows
    return F.pad(x_MK, (0, 0, 0, num_padded_rows - num_rows)), num_rows


def _quantize_activation(
    x_MK: torch.Tensor, *, rowwise: bool, colwise: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize an activation or output gradient into MXFP8 GEMM operands.

    On SM10x, matrices whose axes are both multiples of 128 use TorchAO's CuTeDSL casts,
    which write blocked scales directly; when both operands are requested, one
    fused kernel reads the input once. Other shapes, e.g. a 64-row microbatch
    or DeepSeek-V3's 576-wide KV-A output gradient, use the CUDA cast plus a
    separate scale rearrangement, which pads only the scales to 128 rows. The
    choice is per operand, so one linear's forward and backward can differ.

    Args:
        x_MK: Contiguous 2D BF16 matrix whose row count is a multiple of 32.
        rowwise: Produce the rowwise FPROP/DGRAD operand.
        colwise: Produce the columnwise WGRAD operand.

    Returns:
        Rowwise qdata ``(M, K)`` row-major, columnwise qdata ``(M, K)``
        column-major, and their 1D blocked E8M0 scales. Unrequested outputs
        are empty tensors.
    """
    # TorchAO enables its CuTeDSL casts only on SM10x with their runtime
    # installed; other GPUs (e.g. SM120) use the CUDA cast for every operand.
    if not _mxfp8_cutedsl_kernels_available or any(
        size % _CUTEDSL_ALIGNMENT for size in x_MK.shape
    ):
        row_MK, col_MK, row_scale, col_scale = mxfp8_quantize_cuda(
            x_MK, rowwise=rowwise, colwise=colwise, scaling_mode=_MXFP8_SCALING_MODE
        )
        if rowwise:
            row_scale = triton_mx_block_rearrange(row_scale)
        if colwise:
            col_scale = triton_mx_block_rearrange(col_scale)
        return row_MK, col_MK, row_scale.flatten(), col_scale.flatten()
    if rowwise and colwise:
        row_MK, row_scale, col_KM, col_scale = mxfp8_quantize_2d_1x32_32x1_cutedsl(
            x_MK, scaling_mode=_MXFP8_SCALING_MODE
        )
        # The fused kernel stores the columnwise operand row-major as (K, M);
        # its transpose is the column-major (M, K) layout the other casts return.
        return row_MK, col_KM.t(), row_scale.flatten(), col_scale.flatten()
    empty_qdata = x_MK.new_empty(0, dtype=torch.float8_e4m3fn)
    empty_scale = x_MK.new_empty(0, dtype=torch.float8_e8m0fnu)
    if rowwise:
        row_MK, row_scale = mxfp8_quantize_2d_1x32_cutedsl(
            x_MK, scaling_mode=_MXFP8_SCALING_MODE
        )
        return row_MK, empty_qdata, row_scale.flatten(), empty_scale
    col_MK, col_scale = mxfp8_quantize_2d_32x1_cutedsl(
        x_MK, scaling_mode=_MXFP8_SCALING_MODE
    )
    return empty_qdata, col_MK, empty_scale, col_scale.flatten()


# Adapted from torchao.prototype.moe_training.mxfp8_linear.mx_mm. This variant
# lives in TorchTitan so its autograd state and weight cache can integrate with
# FSDP and other parallelisms.
@torch._dynamo.allow_in_graph
class _MXFP8LinearFunction(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_qdata_fprop_KN: torch.Tensor,
        weight_scale_fprop_swizzled: torch.Tensor,
        weight_qdata_dgrad_NK: torch.Tensor,
        weight_scale_dgrad_swizzled: torch.Tensor,
        bias_N: torch.Tensor | None,
        input_activation_format_for_backward: InputActivationFormatForBackward,
        inplace_wgrad_accum: bool,
    ) -> torch.Tensor:
        # ``weight`` is the module parameter itself, ``[N, K]`` or stacked
        # ``[num_linears, N, K]``, rather than a flattened view of it. WGRAD is
        # returned in its shape so the gradient reaches AccumulateGrad directly:
        # a view's backward would cast it to the view's dtype, ignoring the
        # parameter's grad_dtype. The quantized operands are already flattened.
        # FPROP always consumes rowwise MXFP8. WGRAD can either retain the
        # original BF16 input and quantize it columnwise in backward, or retain
        # a columnwise MXFP8 operands produced in forward. The former is
        # memory-safe when another operation already keeps BF16 x alive; the
        # latter reduces storage for a single-consumer input at the cost of an
        # extra cached operands when BF16 x is retained elsewhere. Under
        # full activation checkpointing, the selected state is created by
        # recompute.
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise ValueError(
                "MXFP8Linear requires BF16 activations and weights; "
                f"got activation dtype {x.dtype} and weight dtype {weight.dtype}."
            )
        if bias_N is not None and bias_N.dtype != torch.bfloat16:
            raise ValueError(
                f"MXFP8Linear requires a BF16 bias; got bias dtype {bias_N.dtype}."
            )
        local_in_features = weight.shape[-1]
        local_out_features = math.prod(weight.shape[:-1])
        if x.shape[-1] != local_in_features:
            raise ValueError(
                "MXFP8Linear activation and weight contraction dimensions must "
                f"match; got {x.shape[-1]} and {local_in_features}."
            )
        for name, value in (
            ("local in_features", local_in_features),
            ("local out_features", local_out_features),
        ):
            if value % _MXFP8_BLOCK_SIZE:
                raise ValueError(
                    f"MXFP8Linear requires {name} divisible by "
                    f"{_MXFP8_BLOCK_SIZE}; got {value}."
                )

        input_shape = x.shape
        x_MK, num_rows = _pad_rows(x.reshape(-1, input_shape[-1]).contiguous())
        requires_wgrad = ctx.needs_input_grad[1]
        quantize_wgrad_input_in_forward = (
            requires_wgrad and input_activation_format_for_backward == "mxfp8"
        )

        # The save format controls both computation and saved state. BF16 mode
        # requests only the rowwise FPROP operand here; backward produces the
        # columnwise WGRAD operand from the saved BF16 input.
        x_qdata_row_MK, x_qdata_col_MK, x_scale_row, x_scale_col = _quantize_activation(
            x_MK,
            rowwise=True,
            colwise=quantize_wgrad_input_in_forward,
        )

        # The 32x32 weight quantizer returns both qdata/scale pairs ready for
        # this exact BlockWise1x32 and SWIZZLE_32_4_4 B-operand contract.
        output_MN = F.scaled_mm(
            x_qdata_row_MK,
            weight_qdata_fprop_KN,
            scale_a=x_scale_row,
            scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=weight_scale_fprop_swizzled,
            scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            bias=bias_N,
            output_dtype=torch.bfloat16,
        )

        # Save exactly one input-activation operands for WGRAD. BF16 mode
        # keeps the original tensor and builds the columnwise operand in
        # backward. MXFP8 mode keeps the columnwise qdata and scales produced
        # above. FPROP and DGRAD share the same weight qdata allocation.
        # An unsharded tensor's storage is FSDP's to free at reshard and refill
        # before backward, so save the wrapper and read the operands off it
        # then. Anything else carries no operands to refill, so save them.
        has_unsharded_tensor = isinstance(weight, _UnshardedFSDPTensor)
        saved_weight_tensors = (
            (weight,)
            if has_unsharded_tensor
            else (weight_qdata_dgrad_NK, weight_scale_dgrad_swizzled)
        )
        if requires_wgrad and input_activation_format_for_backward == "bf16":
            ctx.save_for_backward(x, *saved_weight_tensors)
        else:
            ctx.save_for_backward(x_qdata_col_MK, x_scale_col, *saved_weight_tensors)
        ctx.has_unsharded_tensor = has_unsharded_tensor
        ctx.input_shape = input_shape
        ctx.num_rows = num_rows
        ctx.requires_dgrad = ctx.needs_input_grad[0]
        ctx.requires_wgrad = requires_wgrad
        ctx.input_activation_format_for_backward = input_activation_format_for_backward
        ctx.has_bias = bias_N is not None
        # The WGRAD GEMM yields a 2D [num_linears * N, K], but the returned
        # gradient must match the parameter, which is [num_linears, N, K] for a
        # stacked weight. Backward may hold only the flattened quantized
        # operands, so record the shape.
        ctx.weight_shape = weight.shape
        # Produce WGRAD directly in the parameter's gradient dtype so
        # AccumulateGrad needs no cast. FSDP sets the unsharded parameter's
        # grad_dtype to the reduce dtype, but clears it to None from
        # pre-backward until post-backward to defer the upcast to its
        # reduce-scatter copy-in. An activation checkpoint recompute runs this
        # forward in that window, so fall back to the compute dtype.
        ctx.wgrad_dtype = weight.grad_dtype or weight.dtype
        # Kept on ctx rather than saved: backward needs this exact parameter
        # object, and saved-tensor hooks may unpack a different one. A leaf
        # parameter does not reference its graph, so this forms no cycle.
        ctx.weight_param = weight if inplace_wgrad_accum else None

        return output_MN[:num_rows].reshape(*input_shape[:-1], local_out_features)

    @staticmethod
    @once_differentiable
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad_output: torch.Tensor):
        # WGRAD consumes either the saved columnwise activation pair or a pair
        # rebuilt from the saved BF16 input. DGRAD consumes the weight pair.
        x_hp = None
        x_qdata_col_MK = None
        x_scale_col = None
        saved_tensors = ctx.saved_tensors
        if ctx.requires_wgrad and ctx.input_activation_format_for_backward == "bf16":
            x_hp = saved_tensors[0]
            saved_weight_tensors = saved_tensors[1:]
        else:
            x_qdata_col_MK, x_scale_col = saved_tensors[:2]
            saved_weight_tensors = saved_tensors[2:]

        if ctx.has_unsharded_tensor:
            (weight,) = saved_weight_tensors
            if not isinstance(weight, _UnshardedFSDPTensor):
                raise RuntimeError("FSDP restored an incompatible MXFP8 weight")
            operands = weight.operands
            weight_qdata_dgrad_NK = operands.weight_qdata_dgrad_NK
            weight_scale_dgrad_swizzled = operands.weight_scale_dgrad_swizzled
        else:
            weight_qdata_dgrad_NK, weight_scale_dgrad_swizzled = saved_weight_tensors

        grad_output_MN = grad_output.contiguous().reshape(-1, grad_output.shape[-1])
        grad_bias_N = grad_output_MN.sum(dim=0) if ctx.has_bias else None

        grad_input = None
        grad_weight = None
        if ctx.requires_dgrad or ctx.requires_wgrad:
            padded_grad_output_MN, _ = _pad_rows(grad_output_MN)
            (
                grad_output_row_MN,
                grad_output_col_MN,
                grad_output_row_scales,
                grad_output_col_scales,
            ) = _quantize_activation(
                padded_grad_output_MN,
                rowwise=ctx.requires_dgrad,
                colwise=ctx.requires_wgrad,
            )

            if ctx.requires_dgrad:
                grad_input_MK = F.scaled_mm(
                    grad_output_row_MN,
                    weight_qdata_dgrad_NK,
                    scale_a=grad_output_row_scales,
                    scale_recipe_a=F.ScalingType.BlockWise1x32,
                    scale_b=weight_scale_dgrad_swizzled,
                    scale_recipe_b=F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                )
                grad_input = grad_input_MK[: ctx.num_rows].reshape(ctx.input_shape)

            if ctx.requires_wgrad:
                if ctx.input_activation_format_for_backward == "bf16":
                    assert x_hp is not None
                    x_MK, _ = _pad_rows(
                        x_hp.reshape(-1, ctx.input_shape[-1]).contiguous()
                    )
                    _, x_qdata_col_MK, _, x_scale_col = _quantize_activation(
                        x_MK,
                        rowwise=False,
                        colwise=True,
                    )

                assert x_qdata_col_MK is not None
                assert x_scale_col is not None
                wgrad_scale_kwargs = dict(
                    scale_a=grad_output_col_scales,
                    scale_recipe_a=F.ScalingType.BlockWise1x32,
                    scale_b=x_scale_col,
                    scale_recipe_b=F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                )
                weight_param = ctx.weight_param
                grad = running_grad(weight_param)
                if weight_param is None or grad is None:
                    # First contribution since the gradient was last consumed,
                    # or inplace_wgrad_accum is off. Nothing to accumulate into.
                    grad_weight_NK = F.scaled_mm(
                        grad_output_col_MN.t(),
                        x_qdata_col_MK,
                        output_dtype=ctx.wgrad_dtype,
                        **wgrad_scale_kwargs,
                    )
                    grad_weight = grad_weight_NK.view(ctx.weight_shape)
                else:
                    # A later microbatch, e.g. under PP with gradient sync
                    # disabled. Fold this contribution into the running
                    # gradient, in its grad_dtype, in the GEMM epilogue instead
                    # of a separate AccumulateGrad add. Then hand the same
                    # buffer back and clear the parameter, so AccumulateGrad
                    # reattaches it instead of adding it to itself. While
                    # grad_dtype differs from FSDP's reduce dtype, FSDP moves
                    # the gradient into its own accumulator after every
                    # microbatch, so running_grad returns None here.
                    F.scaled_addmm_(
                        grad.view(-1, grad.shape[-1]),
                        grad_output_col_MN.t(),
                        x_qdata_col_MK,
                        **wgrad_scale_kwargs,
                    )
                    weight_param.grad = None
                    grad_weight = grad

        return (
            grad_input,
            grad_weight,
            None,
            None,
            None,
            None,
            grad_bias_N,
            None,
            None,
        )


# Marks the function local-only so SPMD type checking can propagate through
# an autograd function it cannot see into.
# TODO(anijain2305, pianpwk): drop this once register_local_autograd_function
# is removed tree-wide. nvfp4 and qwen3_5's gdn still rely on the same
# registration, so it has to go everywhere at once.
spmd.register_local_autograd_function(_MXFP8LinearFunction)


class MXFP8Linear(Linear):
    """Linear using 1D activations and cached 32x32 weight quantization."""

    WEIGHT_BLOCK_SIZE = _MXFP8_BLOCK_SIZE

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        """Drop-in replacement for ``Linear.Config``."""

        input_activation_format_for_backward: InputActivationFormatForBackward = "bf16"
        """Format used to save the input activation needed by WGRAD.

        ``"bf16"`` saves the original input and quantizes it columnwise during
        backward. ``"mxfp8"`` produces the columnwise operands during
        forward and saves its qdata and scales for backward.
        """

        def __post_init__(self) -> None:
            if (
                self.input_activation_format_for_backward
                not in _INPUT_ACTIVATION_FORMATS_FOR_BACKWARD
            ):
                raise ValueError(
                    "MXFP8 input_activation_format_for_backward must be one of "
                    f"{_INPUT_ACTIVATION_FORMATS_FOR_BACKWARD}; got "
                    f"{self.input_activation_format_for_backward!r}."
                )
            for name in ("in_features", "out_features"):
                value = getattr(self, name)
                if value % _MXFP8_BLOCK_SIZE:
                    raise ValueError(
                        f"MXFP8 requires {name} divisible by {_MXFP8_BLOCK_SIZE}; "
                        f"got {name}={value}."
                    )

    def __init__(self, config: Config):
        super().__init__(config)
        self.input_activation_format_for_backward = (
            config.input_activation_format_for_backward
        )
        # Install the unsharded-tensor wrapper up front so no caller has to
        # remember to do it. The wrapper is inert until a data parallel
        # implementation drives its unshard lifecycle: until then it just holds
        # the BF16 weight, and forward rejects it.
        self.weight = nn.Parameter(
            _LinearShardedTensorWithMXFP8Compute(self.weight.data),
            requires_grad=self.weight.requires_grad,
        )

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        # spmd_types returns a plain tensor when TP shards the weight. Restore
        # the FSDP extension wrapper before fully_shard() consumes it.
        super()._parallelize(parallelism_context)
        if isinstance(self.weight, _LinearShardedTensorWithMXFP8Compute):
            return
        distributed_weight = self.weight
        wrapped_weight = nn.Parameter(
            _LinearShardedTensorWithMXFP8Compute(distributed_weight.data),
            requires_grad=distributed_weight.requires_grad,
        )
        spmd.assert_type_like(wrapped_weight, distributed_weight)
        self.weight = wrapped_weight

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # ``weight`` is the parameter itself rather than a flattened view, so a
        # stacked parameter's gradient reaches AccumulateGrad without a view's
        # backward casting it. Always a plain tensor: spmd_types carries TP and
        # EP as annotations instead of wrapping the weight as a model-parallel
        # DTensor.
        physical_weight = weight
        local_out_features = physical_weight.shape[-2]
        if local_out_features % _MXFP8_BLOCK_SIZE:
            raise ValueError(
                "MXFP8 requires local out_features divisible by "
                f"{_MXFP8_BLOCK_SIZE}; got {local_out_features}. Adjust the "
                "Linear out_features or TP degree so quantization blocks do "
                "not span projection boundaries."
            )
        # __init__ installs a _LinearShardedTensorWithMXFP8Compute, but that is
        # not what forward usually sees. Under FSDP the post-all-gather hook has
        # already replaced it for this unshard lifetime with the storage-free
        # _UnshardedFSDPTensor holding the quantized operands, so the weight
        # arrives here already quantized and the type identifies which state we
        # are in.
        if isinstance(physical_weight, _UnshardedFSDPTensor):
            # Read operands from the physical wrapper. Dynamo can source the
            # module parameter, but not a temporary tensor-subclass view of it.
            operands = physical_weight.operands
        else:
            # No data parallel implementation owns this weight's lifecycle, so
            # it still holds high-precision storage and the operands are built
            # per invocation. Eager FSDP2 always installs an unsharded tensor, but
            # GraphTrainer under the spmd_types backend does not: its runtime
            # hands forward a plain annotated local tensor, so the wrapper
            # SimpleFSDP's parametrization built never reaches here. Quantize
            # the storage rather than the wrapper, which the kernels cannot
            # consume; the parameter itself stays wrapped so autograd returns
            # the gradient to it.
            with torch.no_grad():
                high_precision_weight = (
                    physical_weight._tensor
                    if isinstance(physical_weight, _LinearShardedTensorWithMXFP8Compute)
                    else physical_weight
                )
                operands = _quantize_mxfp8_weight(high_precision_weight.flatten(0, -2))
            # Nothing caches this across calls, so a frozen weight is
            # requantized on every forward. Training pays that anyway, since
            # the weight changes each optimizer step; inference does not.
            # TODO(anijain2305): key the operands on the parameter's
            # version counter so a frozen weight is quantized once.
        # TODO(graph_trainer): add a GraphTrainer graph pass that rewrites the
        # WGRAD scaled_mm plus gradient accumulation into scaled_addmm_.
        output = _MXFP8LinearFunction.apply(
            input,
            physical_weight,
            operands.weight_qdata_fprop_KN,
            operands.weight_scale_fprop_swizzled,
            operands.weight_qdata_dgrad_NK,
            operands.weight_scale_dgrad_swizzled,
            None if bias is None else bias.flatten(),
            self.input_activation_format_for_backward,
            uses_inplace_wgrad_accum(self.inplace_wgrad_accum, physical_weight, self),
        )
        return output
