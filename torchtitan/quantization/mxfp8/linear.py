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
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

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
    _MXFP8LinearOperands,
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


def _check_mxfp8_linear_inputs(
    x: torch.Tensor, weight: torch.Tensor, bias_N: torch.Tensor | None
) -> int:
    """Validate dtypes and block alignment; returns the local out_features."""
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
    return local_out_features


def _mxfp8_weight_operands(physical_weight: torch.Tensor) -> _MXFP8LinearOperands:
    """The quantized FPROP and DGRAD operands of a linear weight.

    __init__ installs a _LinearShardedTensorWithMXFP8Compute, but that is not
    what forward usually sees. Under FSDP the post-all-gather hook has already
    replaced it for this unshard lifetime with the storage-free
    _UnshardedFSDPTensor holding the quantized operands, so the weight arrives
    already quantized and the type identifies which state we are in.
    """
    if isinstance(physical_weight, _UnshardedFSDPTensor):
        # Read operands from the physical wrapper. Dynamo can source the
        # module parameter, but not a temporary tensor-subclass view of it.
        return physical_weight.operands
    # No data parallel implementation owns this weight's lifecycle, so it still
    # holds high-precision storage and the operands are built per invocation.
    # Eager FSDP2 always installs an unsharded tensor, but GraphTrainer under
    # the spmd_types backend does not: its runtime hands forward a plain
    # annotated local tensor, so the wrapper SimpleFSDP's parametrization built
    # never reaches here. Quantize the storage rather than the wrapper, which
    # the kernels cannot consume; the parameter itself stays wrapped so autograd
    # returns the gradient to it.
    # Nothing caches this across calls, so a frozen weight is requantized on
    # every forward. Training pays that anyway, since the weight changes each
    # optimizer step; inference does not.
    # TODO(anijain2305): key the operands on the parameter's version counter
    # so a frozen weight is quantized once.
    with torch.no_grad():
        high_precision_weight = (
            physical_weight._tensor
            if isinstance(physical_weight, _LinearShardedTensorWithMXFP8Compute)
            else physical_weight
        )
        return _quantize_mxfp8_weight(high_precision_weight.flatten(0, -2))


def _mxfp8_weight_operand_tensors(
    physical_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(qdata_fprop_KN, scale_fprop, qdata_dgrad_NK, scale_dgrad)`` for one weight.

    Shared by ``_linear`` and the collective matmuls. The FPROP qdata is a
    transposed view, taken without type checking: a global-mode transpose needs
    the sharded dim of an operand the quantization kernel left untyped.
    """
    local_out_features = physical_weight.shape[-2]
    if local_out_features % _MXFP8_BLOCK_SIZE:
        raise ValueError(
            "MXFP8 requires local out_features divisible by "
            f"{_MXFP8_BLOCK_SIZE}; got {local_out_features}. Adjust the "
            "Linear out_features or TP degree so quantization blocks do "
            "not span projection boundaries."
        )
    operands = _mxfp8_weight_operands(physical_weight)
    with spmd.no_typecheck():
        qdata_fprop_KN = operands.weight_qdata_fprop_KN
    return (
        qdata_fprop_KN,
        operands.weight_scale_fprop_swizzled,
        operands.weight_qdata_dgrad_NK,
        operands.weight_scale_dgrad_swizzled,
    )


def _save_dgrad_weight_operands(
    weight: torch.Tensor,
    weight_qdata_dgrad_NK: torch.Tensor,
    weight_scale_dgrad_swizzled: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """The tensors to save for DGRAD; see `_restore_dgrad_weight_operands`.

    An unsharded tensor's storage is FSDP's to free at reshard and refill before
    backward, so save the wrapper and read the operands off it then. Anything
    else carries no operands to refill, so save them.
    """
    if isinstance(weight, _UnshardedFSDPTensor):
        return (weight,)
    return (weight_qdata_dgrad_NK, weight_scale_dgrad_swizzled)


def _restore_dgrad_weight_operands(
    saved: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(saved) == 1:
        (weight,) = saved
        if not isinstance(weight, _UnshardedFSDPTensor):
            raise RuntimeError("FSDP restored an incompatible MXFP8 weight")
        operands = weight.operands
        return operands.weight_qdata_dgrad_NK, operands.weight_scale_dgrad_swizzled
    weight_qdata_dgrad_NK, weight_scale_dgrad_swizzled = saved
    return weight_qdata_dgrad_NK, weight_scale_dgrad_swizzled


def _mxfp8_wgrad(
    ctx,
    grad_output_col_MN: torch.Tensor,
    grad_output_col_scales_swizzled: torch.Tensor,
    x_qdata_col_MK: torch.Tensor,
    x_scale_col_swizzled: torch.Tensor,
) -> torch.Tensor:
    """WGRAD from columnwise operands, accumulated in place when enabled.

    Reads ``weight_param``, ``wgrad_dtype`` and ``weight_shape`` off ``ctx``.
    """
    wgrad_scale_kwargs = dict(
        scale_a=grad_output_col_scales_swizzled,
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_b=x_scale_col_swizzled,
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
    )
    weight_param = ctx.weight_param
    grad = running_grad(weight_param)
    if weight_param is None or grad is None:
        # First contribution since the gradient was last consumed, or
        # inplace_wgrad_accum is off. Nothing to accumulate into.
        grad_weight_NK = F.scaled_mm(
            grad_output_col_MN.t(),
            x_qdata_col_MK,
            output_dtype=ctx.wgrad_dtype,
            **wgrad_scale_kwargs,
        )
        return grad_weight_NK.view(ctx.weight_shape)
    # A later microbatch, e.g. under PP with gradient sync disabled. Fold this
    # contribution into the running gradient, in its grad_dtype, in the GEMM
    # epilogue instead of a separate AccumulateGrad add. Then hand the same
    # buffer back and clear the parameter, so AccumulateGrad reattaches it
    # instead of adding it to itself. While grad_dtype differs from FSDP's
    # reduce dtype, FSDP moves the gradient into its own accumulator after
    # every microbatch, so running_grad returns None here.
    F.scaled_addmm_(
        grad.view(-1, grad.shape[-1]),
        grad_output_col_MN.t(),
        x_qdata_col_MK,
        **wgrad_scale_kwargs,
    )
    weight_param.grad = None
    return grad


# Adapted from torchao.prototype.moe_training.mxfp8_linear.mx_mm. This variant
# lives in TorchTitan so its autograd state and weight cache can integrate with
# FSDP and other parallelisms.
@torch._dynamo.allow_in_graph
@spmd.register_autograd_function
class _MXFP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def spmd_typecheck(
        *,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_qdata_fprop_KN: torch.Tensor,
        weight_scale_fprop_swizzled: torch.Tensor,
        weight_qdata_dgrad_NK: torch.Tensor,
        weight_scale_dgrad_swizzled: torch.Tensor,
        bias_N: torch.Tensor | None,
    ) -> torch.Tensor | spmd.rules.NdimWithSpmdType:
        """Typed as ``Linear``'s ``F.linear(x, weight.flatten(0, -2), bias_N)``.

        The quantized operands are this rank's quantization of ``weight``, so
        ``weight`` carries their type; their kernel outputs carry none.
        """
        spmd.rules.ignore(
            weight_qdata_fprop_KN,
            weight_scale_fprop_swizzled,
            weight_qdata_dgrad_NK,
            weight_scale_dgrad_swizzled,
        )
        stack = "_" if weight.dim() == 3 else ""
        output = spmd.rules.einsum(f"...k,{stack}nk->...n", x, weight, linear_in=(0, 1))
        if bias_N is None:
            return output
        return spmd.rules.einsum("...n,n->...n", output, bias_N, linear_in=((0, 1),))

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
        local_out_features = _check_mxfp8_linear_inputs(x, weight, bias_N)

        input_shape = x.shape
        x_MK, num_rows = _pad_rows(x.reshape(-1, input_shape[-1]).contiguous())
        requires_wgrad = ctx.needs_input_grad[1]
        quantize_wgrad_input_in_forward = (
            requires_wgrad and input_activation_format_for_backward == "mxfp8"
        )

        # The save format controls both computation and saved state. BF16 mode
        # requests only the rowwise FPROP operand here; backward produces the
        # columnwise WGRAD operand from the saved BF16 input.
        # TODO(anijain2305): torchao's mxfp8_quantize_2d_{1x32,32x1}_cutedsl
        # fuse the cast and the scale swizzle into one kernel, replacing this
        # call plus the triton_mx_block_rearrange below. Measured 2.4-3.2x
        # faster than the pair on a GB200, bitwise identical on both outputs.
        # Three things to settle before switching:
        #   - They require the token count to be a multiple of 128, where this
        #     path needs only 32. The 32 is the MX scaling granularity, and the
        #     128 is the tcgen05 scale-tile height that scaled_mm wants either
        #     way -- splitting the two kernels is what lets
        #     triton_mx_block_rearrange pad the *scales* up to 128 rows and
        #     leave the token count alone. Fusing pushes that padding onto the
        #     activations, so a 64-token microbatch would run the quantizer and
        #     the GEMM over 128 rows. The speedup above was measured on shapes
        #     that already divide 128 and should not be assumed to hold once
        #     small token counts pay for the extra rows.
        #   - They need nvidia-cutlass-dsl and apache-tvm-ffi, which torchao
        #     does not depend on: MXFP8 dense linears work without them today,
        #     and switching would make them mandatory for every MXFP8 user.
        #   - The usable cutlass-dsl range is narrow. torchao's README asks for
        #     4.5.2; 4.6.0 changed the nvvm.cvt_packfloat* builders and breaks
        #     torchao's CuTeDSL kernels outright.
        # Their availability check also raises from inside the kernel, so a
        # missing package would surface on the first forward. Gate it in
        # MXFP8LinearTransform.transform instead, beside the torchao check.
        x_qdata_row_MK, x_qdata_col_MK, x_scale_row, x_scale_col = mxfp8_quantize_cuda(
            x_MK,
            rowwise=True,
            colwise=quantize_wgrad_input_in_forward,
            scaling_mode=_MXFP8_SCALING_MODE,
        )
        x_scale_row = triton_mx_block_rearrange(x_scale_row)
        if quantize_wgrad_input_in_forward:
            x_scale_col = triton_mx_block_rearrange(x_scale_col)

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
        saved_weight_tensors = _save_dgrad_weight_operands(
            weight, weight_qdata_dgrad_NK, weight_scale_dgrad_swizzled
        )
        if requires_wgrad and input_activation_format_for_backward == "bf16":
            ctx.save_for_backward(x, *saved_weight_tensors)
        else:
            ctx.save_for_backward(x_qdata_col_MK, x_scale_col, *saved_weight_tensors)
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

        (
            weight_qdata_dgrad_NK,
            weight_scale_dgrad_swizzled,
        ) = _restore_dgrad_weight_operands(saved_weight_tensors)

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
            ) = mxfp8_quantize_cuda(
                padded_grad_output_MN,
                rowwise=ctx.requires_dgrad,
                colwise=ctx.requires_wgrad,
                scaling_mode=_MXFP8_SCALING_MODE,
            )

            if ctx.requires_dgrad:
                grad_output_row_scales = triton_mx_block_rearrange(
                    grad_output_row_scales
                )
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
                    _, x_qdata_col_MK, _, x_scale_col = mxfp8_quantize_cuda(
                        x_MK,
                        rowwise=False,
                        colwise=True,
                        scaling_mode=_MXFP8_SCALING_MODE,
                    )
                    x_scale_col = triton_mx_block_rearrange(x_scale_col)

                assert x_qdata_col_MK is not None
                assert x_scale_col is not None
                grad_output_col_scales = triton_mx_block_rearrange(
                    grad_output_col_scales
                )
                grad_weight = _mxfp8_wgrad(
                    ctx,
                    grad_output_col_MN,
                    grad_output_col_scales,
                    x_qdata_col_MK,
                    x_scale_col,
                )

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


# TP + SP collective matmuls: MXFP8 counterparts of
# ``models/common/linear/collective_matmul.py``.
#
# Under TP + sequence parallelism an MXFP8 projection runs its collective inside
# the projection, like a BF16 one: the column-parallel function saves only this
# rank's sequence shard of its input, and both overlap the collective with the
# GEMM. With PyTorch symmetric memory they use the fused MXFP8 ops
# (``fused_all_gather_scaled_matmul`` / ``fused_scaled_matmul_reduce_scatter``);
# otherwise plain collectives and ``scaled_mm``.
#
# Collectives move MXFP8 data, not BF16: each rank quantizes its shard and the
# qdata and scales are gathered. Rowwise blocks span 32 columns of one row, and
# columnwise blocks 32 rows of one column, so with each rank's rows a multiple of
# 32 (128 here, which the fused ops need) no block straddles two ranks and
# gathering quantized shards equals quantizing the gathered tensor. The plain
# kernels therefore compute what the separate BF16 collective + ``MXFP8Linear``
# does, at half the bytes (a row-parallel bias gradient sums in a different
# order).
#
# Shape suffixes: M = sequence rows (all gathered), K = input features,
# N = output features (flattened if stacked), R = TP ranks.

_MX = F.ScalingType.BlockWise1x32
_SWIZZLE = F.SwizzleType.SWIZZLE_32_4_4
# The fused MXFP8 ops gather or slice the swizzled scales per rank, so each
# rank's rows must fill whole 128-row scale tiles.
_ROW_ALIGNMENT = 128


def _check_rows(num_rows_per_rank: int) -> None:
    if num_rows_per_rank % _ROW_ALIGNMENT:
        raise ValueError(
            "MXFP8 projections under TP with sequence parallelism need each "
            f"rank's token rows to be a multiple of {_ROW_ALIGNMENT}; got "
            f"{num_rows_per_rank}. Adjust the tokens per microbatch."
        )


def _scaled_mm(
    a_qdata: torch.Tensor,
    b_qdata: torch.Tensor,
    a_scale_swizzled: torch.Tensor,
    b_scale_swizzled: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return F.scaled_mm(
        a_qdata,
        b_qdata,
        scale_a=a_scale_swizzled,
        scale_recipe_a=_MX,
        scale_b=b_scale_swizzled,
        scale_recipe_b=_MX,
        swizzle_a=_SWIZZLE,
        swizzle_b=_SWIZZLE,
        bias=bias,
        output_dtype=torch.bfloat16,
    )


def _all_gather_bytes(
    x: torch.Tensor, group: dist.ProcessGroup, *, async_op: bool = False
) -> torch.Tensor:
    """All-gather along dim 0 as bytes (the collectives have no fp8 dtypes)."""
    return spmd.all_gather(
        x.contiguous().view(torch.uint8),
        group,
        src=spmd.S(0),
        dst=spmd.R,
        async_op=async_op,
    )


def _all_gather_rowwise(
    qdata_MK: torch.Tensor, scale: torch.Tensor, group: dist.ProcessGroup
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather rowwise ``[M / R, K]`` qdata and unswizzled scales along M;
    returns the gathered qdata and swizzled scales."""
    qdata_dtype, scale_dtype = qdata_MK.dtype, scale.dtype
    qdata = _all_gather_bytes(qdata_MK, group).view(qdata_dtype)
    scale = _all_gather_bytes(scale, group).view(scale_dtype)
    return qdata, triton_mx_block_rearrange(scale)


class _ColwiseAllGather:
    """All-gather a columnwise-quantized ``[M / R, K]`` operand along M.

    Columnwise qdata is stored K-major, ``[M / R, K]`` with strides
    ``(1, M / R)``, and its unswizzled scales likewise as ``[K, M / 32 / R]``
    with strides ``(1, K)``. Transposed, both are contiguous with M leading
    (scales) or trailing (qdata): the scales concatenate along M directly, the
    qdata along its trailing dim, which needs one permute after the gather. The
    scales are gathered unswizzled, since a swizzled scale pads each shard to
    128-row tiles along K, and swizzled once afterwards. Started on
    construction; ``wait`` returns the gathered operands.
    """

    def __init__(
        self, qdata: torch.Tensor, scale: torch.Tensor, group: dist.ProcessGroup
    ) -> None:
        self.num_ranks = group.size()
        self.qdata_dtype, self.scale_dtype = qdata.dtype, scale.dtype
        self.qdata_KM = _all_gather_bytes(qdata.t(), group, async_op=True)
        self.scale_MK = _all_gather_bytes(scale.t(), group, async_op=True)

    def wait(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Gathered ``[M, K]`` K-major qdata and swizzled scales."""
        K = self.qdata_KM.shape[0] // self.num_ranks
        rows = self.qdata_KM.shape[1]
        qdata_KM = (
            self.qdata_KM.view(self.num_ranks, K, rows)
            .permute(1, 0, 2)
            .reshape(K, self.num_ranks * rows)
        )
        scale = self.scale_MK.view(self.scale_dtype).t()
        return qdata_KM.view(self.qdata_dtype).t(), triton_mx_block_rearrange(scale)


def _quantize_colwise(x_MK: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Columnwise qdata and unswizzled scales."""
    _, qdata, _, scale = mxfp8_quantize_cuda(
        x_MK, rowwise=False, colwise=True, scaling_mode=_MXFP8_SCALING_MODE
    )
    return qdata, scale


def _save_common(
    ctx,
    group: dist.ProcessGroup,
    use_symm_mem: bool,
    weight: torch.Tensor,
    inplace_wgrad_accum: bool,
    bias: torch.Tensor | None,
    x_shape: torch.Size,
) -> None:
    ctx.group = group
    ctx.use_symm_mem = use_symm_mem
    ctx.weight_shape = weight.shape
    # See _MXFP8LinearFunction.forward for why these are read here.
    ctx.wgrad_dtype = weight.grad_dtype or weight.dtype
    ctx.weight_param = weight if inplace_wgrad_accum else None
    ctx.bias_shape = None if bias is None else bias.shape
    ctx.x_shape = x_shape


@torch._dynamo.allow_in_graph
class MXFP8AllGatherMatmul(torch.autograd.Function):
    """All-gather a sequence-sharded input over TP, then an MXFP8 projection.

        forward  y_MN     = all_gather(x_shard) @ w_NK.T
                 x quantized rowwise per rank, then a fused all-gather +
                 scaled matmul (or a gather + ``scaled_mm``)
        dgrad    dx_shard = reduce_scatter(dy_MN @ w_NK)
                 a fused scaled matmul + reduce-scatter
        wgrad    dw_NK    = dy_MN.T @ all_gather(x_shard)
                 x quantized columnwise per rank and gathered as MXFP8
                 (_ColwiseAllGather), started before DGRAD so the two overlap

    Saves only this rank's sequence shard: BF16, or its columnwise MXFP8
    operands with ``input_activation_format_for_backward="mxfp8"``.
    """

    @staticmethod
    def spmd_typecheck(
        *,
        x_shard_MK: torch.Tensor,
        group: dist.ProcessGroup,
        weight_qdata_fprop_KN: torch.Tensor,
        weight_scale_fprop_swizzled: torch.Tensor,
        weight_qdata_dgrad_NK: torch.Tensor,
        weight_scale_dgrad_swizzled: torch.Tensor,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor | spmd.rules.NdimWithSpmdType]:
        # Quantized from ``weight``, which carries their type.
        spmd.rules.ignore(
            weight_qdata_fprop_KN,
            weight_scale_fprop_swizzled,
            weight_qdata_dgrad_NK,
            weight_scale_dgrad_swizzled,
        )
        x_MK = spmd.rules.all_gather(x_shard_MK, group, src=spmd.S(0), dst=spmd.R)
        stack = "_" if weight.dim() == 3 else ""
        y = spmd.rules.einsum(f"...k,{stack}nk->...n", x_MK, weight, linear_in=(0, 1))
        if bias is not None:
            stack = "_" if bias.dim() == 2 else ""
            y = spmd.rules.einsum(f"...n,{stack}n->...n", y, bias, linear_in=((0, 1),))
        return (y,)

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_shard_MK: torch.Tensor,
        group: dist.ProcessGroup,
        use_symm_mem: bool,
        inplace_wgrad_accum: bool,
        input_activation_format_for_backward: InputActivationFormatForBackward,
        weight_qdata_fprop_KN: torch.Tensor,
        weight_scale_fprop_swizzled: torch.Tensor,
        weight_qdata_dgrad_NK: torch.Tensor,
        weight_scale_dgrad_swizzled: torch.Tensor,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        x_2d = x_shard_MK.flatten(0, -2).contiguous()
        bias_N = None if bias is None else bias.flatten()
        _check_mxfp8_linear_inputs(x_2d, weight, bias_N)
        _check_rows(x_2d.shape[0])
        save_mxfp8 = input_activation_format_for_backward == "mxfp8"
        x_row, x_col, x_row_scale, x_col_scale = mxfp8_quantize_cuda(
            x_2d, rowwise=True, colwise=save_mxfp8, scaling_mode=_MXFP8_SCALING_MODE
        )
        if use_symm_mem:
            _, (y_MN,) = torch.ops.symm_mem.fused_all_gather_scaled_matmul(
                x_row,
                [weight_qdata_fprop_KN],
                triton_mx_block_rearrange(x_row_scale),
                _MX.value,
                _SWIZZLE.value,
                [weight_scale_fprop_swizzled],
                _MX.value,
                _SWIZZLE.value,
                0,
                group.group_name,
                [bias_N],
                [torch.bfloat16],
                [False],
            )
        else:
            x_row_MK, x_row_scale = _all_gather_rowwise(x_row, x_row_scale, group)
            y_MN = _scaled_mm(
                x_row_MK,
                weight_qdata_fprop_KN,
                x_row_scale,
                weight_scale_fprop_swizzled,
                bias_N,
            )

        saved_input = (x_col, x_col_scale) if save_mxfp8 else (x_2d,)
        ctx.num_saved_input = len(saved_input)
        ctx.save_for_backward(
            *saved_input,
            *_save_dgrad_weight_operands(
                weight,
                weight_qdata_dgrad_NK,
                weight_scale_dgrad_swizzled,
            ),
        )
        _save_common(
            ctx,
            group,
            use_symm_mem,
            weight,
            inplace_wgrad_accum,
            bias,
            x_shard_MK.shape,
        )
        num_rows = x_shard_MK.shape[0] * group.size()
        return (y_MN.view(num_rows, *x_shard_MK.shape[1:-1], -1),)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor):  # pyrefly: ignore[bad-override]
        saved = ctx.saved_tensors
        saved_input = saved[: ctx.num_saved_input]
        (
            weight_qdata_dgrad_NK,
            weight_scale_dgrad_swizzled,
        ) = _restore_dgrad_weight_operands(saved[ctx.num_saved_input :])
        needs_wgrad = ctx.needs_input_grad[-1]
        # Start gathering x for WGRAD; DGRAD does not need it, so they overlap.
        x_gather = None
        if needs_wgrad:
            if len(saved_input) == 1:
                x_col, x_col_scale = _quantize_colwise(saved_input[0])
            else:
                x_col, x_col_scale = saved_input
            x_gather = _ColwiseAllGather(x_col, x_col_scale, ctx.group)

        grad_MN = grad_y.flatten(0, -2).contiguous()
        dy_row, dy_col, dy_row_scale, dy_col_scale = mxfp8_quantize_cuda(
            grad_MN,
            rowwise=ctx.needs_input_grad[0],
            colwise=needs_wgrad,
            scaling_mode=_MXFP8_SCALING_MODE,
        )
        grad_x = None
        if ctx.needs_input_grad[0]:
            dy_row_scale = triton_mx_block_rearrange(dy_row_scale)
            if ctx.use_symm_mem:
                grad_x = torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
                    dy_row,
                    weight_qdata_dgrad_NK,
                    dy_row_scale,
                    _MX.value,
                    _SWIZZLE.value,
                    weight_scale_dgrad_swizzled,
                    _MX.value,
                    _SWIZZLE.value,
                    "sum",
                    0,
                    0,
                    ctx.group.group_name,
                    [grad_MN.shape[0], ctx.x_shape[-1]],
                )
            else:
                grad_x = spmd.reduce_scatter(
                    _scaled_mm(
                        dy_row,
                        weight_qdata_dgrad_NK,
                        dy_row_scale,
                        weight_scale_dgrad_swizzled,
                    ),
                    ctx.group,
                    src=spmd.P,
                    dst=spmd.S(0),
                )
            grad_x = grad_x.view(ctx.x_shape)

        grad_weight = None
        if x_gather is not None:
            x_col, x_col_scale = x_gather.wait()
            grad_weight = _mxfp8_wgrad(
                ctx, dy_col, triton_mx_block_rearrange(dy_col_scale), x_col, x_col_scale
            )
        grad_bias = None
        if ctx.bias_shape is not None and ctx.needs_input_grad[9]:
            grad_bias = grad_MN.sum(0).view(ctx.bias_shape)
        return (grad_x, *[None] * 8, grad_bias, grad_weight)


@torch._dynamo.allow_in_graph
class MXFP8MatmulReduceScatter(torch.autograd.Function):
    """An MXFP8 row-parallel projection, then reduce-scatter over the sequence.

        forward  y_shard  = reduce_scatter(x_MK @ w_NK.T)
                 a fused scaled matmul + reduce-scatter (or ``scaled_mm`` and a
                 reduce-scatter)
        dgrad    dx_MK    = all_gather(dy_shard) @ w_NK
                 dy quantized rowwise per rank, then a fused all-gather +
                 scaled matmul (or a gather + ``scaled_mm``)
        wgrad    dw_NK    = all_gather(dy_shard).T @ x_MK
                 dy quantized columnwise per rank and gathered as MXFP8, a
                 second gather (DGRAD's is rowwise), started before DGRAD

    WGRAD contracts over this rank's full M, so x needs no gather.
    """

    @staticmethod
    def spmd_typecheck(
        *,
        x_MK: torch.Tensor,
        group: dist.ProcessGroup,
        weight_qdata_fprop_KN: torch.Tensor,
        weight_scale_fprop_swizzled: torch.Tensor,
        weight_qdata_dgrad_NK: torch.Tensor,
        weight_scale_dgrad_swizzled: torch.Tensor,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> torch.Tensor | spmd.rules.NdimWithSpmdType:
        # Quantized from ``weight``, which carries their type.
        spmd.rules.ignore(
            weight_qdata_fprop_KN,
            weight_scale_fprop_swizzled,
            weight_qdata_dgrad_NK,
            weight_scale_dgrad_swizzled,
        )
        stack = "_" if weight.dim() == 3 else ""
        y = spmd.rules.einsum(f"...k,{stack}nk->...n", x_MK, weight, linear_in=(0, 1))
        y = spmd.rules.reduce_scatter(y, group, src=spmd.P, dst=spmd.S(0))
        if bias is not None:
            # Added once, after the reduction.
            y = spmd.rules.einsum(f"...n,{stack}n->...n", y, bias, linear_in=((0, 1),))
        return y

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_MK: torch.Tensor,
        group: dist.ProcessGroup,
        use_symm_mem: bool,
        inplace_wgrad_accum: bool,
        input_activation_format_for_backward: InputActivationFormatForBackward,
        weight_qdata_fprop_KN: torch.Tensor,
        weight_scale_fprop_swizzled: torch.Tensor,
        weight_qdata_dgrad_NK: torch.Tensor,
        weight_scale_dgrad_swizzled: torch.Tensor,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        x_2d = x_MK.flatten(0, -2).contiguous()
        bias_N = None if bias is None else bias.flatten()
        local_out_features = _check_mxfp8_linear_inputs(x_2d, weight, bias_N)
        _check_rows(x_2d.shape[0] // group.size())
        save_mxfp8 = input_activation_format_for_backward == "mxfp8"
        x_row, x_col, x_row_scale, x_col_scale = mxfp8_quantize_cuda(
            x_2d, rowwise=True, colwise=save_mxfp8, scaling_mode=_MXFP8_SCALING_MODE
        )
        x_row_scale = triton_mx_block_rearrange(x_row_scale)
        if use_symm_mem:
            y_shard_MN = torch.ops.symm_mem.fused_scaled_matmul_reduce_scatter(
                x_row,
                weight_qdata_fprop_KN,
                x_row_scale,
                _MX.value,
                _SWIZZLE.value,
                weight_scale_fprop_swizzled,
                _MX.value,
                _SWIZZLE.value,
                "sum",
                0,
                0,
                group.group_name,
                [x_2d.shape[0], local_out_features],
            )
            if bias_N is not None:
                y_shard_MN = y_shard_MN + bias_N
        else:
            # Rank 0 adds the bias to its partial output, so the reduction adds
            # it exactly once, as the separate collective does.
            bias_partial = None
            if bias_N is not None:
                bias_partial = spmd.convert(
                    bias_N, group, src=spmd.I, dst=spmd.P, expert_mode=True
                )
            y_shard_MN = spmd.reduce_scatter(
                _scaled_mm(
                    x_row,
                    weight_qdata_fprop_KN,
                    x_row_scale,
                    weight_scale_fprop_swizzled,
                    bias_partial,
                ),
                group,
                src=spmd.P,
                dst=spmd.S(0),
            )

        if save_mxfp8:
            saved_input = (x_col, triton_mx_block_rearrange(x_col_scale))
        else:
            saved_input = (x_2d,)
        ctx.num_saved_input = len(saved_input)
        ctx.save_for_backward(
            *saved_input,
            *_save_dgrad_weight_operands(
                weight,
                weight_qdata_dgrad_NK,
                weight_scale_dgrad_swizzled,
            ),
        )
        _save_common(
            ctx, group, use_symm_mem, weight, inplace_wgrad_accum, bias, x_MK.shape
        )
        leading_shape = (x_MK.shape[0] // group.size(), *x_MK.shape[1:-1])
        return y_shard_MN.view(*leading_shape, -1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor):  # pyrefly: ignore[bad-override]
        saved = ctx.saved_tensors
        saved_input = saved[: ctx.num_saved_input]
        (
            weight_qdata_dgrad_NK,
            weight_scale_dgrad_swizzled,
        ) = _restore_dgrad_weight_operands(saved[ctx.num_saved_input :])
        needs_wgrad = ctx.needs_input_grad[-1]
        group = ctx.group
        grad_shard_MN = grad_y.flatten(0, -2).contiguous()
        dy_row, dy_col, dy_row_scale, dy_col_scale = mxfp8_quantize_cuda(
            grad_shard_MN,
            rowwise=ctx.needs_input_grad[0],
            colwise=needs_wgrad,
            scaling_mode=_MXFP8_SCALING_MODE,
        )
        # Start gathering dy for WGRAD; DGRAD gathers its own rowwise copy.
        dy_gather = (
            _ColwiseAllGather(dy_col, dy_col_scale, group) if needs_wgrad else None
        )

        grad_x = None
        if ctx.needs_input_grad[0]:
            if ctx.use_symm_mem:
                _, (grad_x,) = torch.ops.symm_mem.fused_all_gather_scaled_matmul(
                    dy_row,
                    [weight_qdata_dgrad_NK],
                    triton_mx_block_rearrange(dy_row_scale),
                    _MX.value,
                    _SWIZZLE.value,
                    [weight_scale_dgrad_swizzled],
                    _MX.value,
                    _SWIZZLE.value,
                    0,
                    group.group_name,
                    [None],
                    [torch.bfloat16],
                    [False],
                )
            else:
                dy_row_MN, dy_row_scale = _all_gather_rowwise(
                    dy_row, dy_row_scale, group
                )
                grad_x = _scaled_mm(
                    dy_row_MN,
                    weight_qdata_dgrad_NK,
                    dy_row_scale,
                    weight_scale_dgrad_swizzled,
                )
            grad_x = grad_x.view(ctx.x_shape)

        grad_weight = None
        if dy_gather is not None:
            if len(saved_input) == 1:
                x_col, x_col_scale = _quantize_colwise(saved_input[0])
                x_col_scale = triton_mx_block_rearrange(x_col_scale)
            else:
                x_col, x_col_scale = saved_input
            dy_col_MN, dy_col_scale = dy_gather.wait()
            grad_weight = _mxfp8_wgrad(ctx, dy_col_MN, dy_col_scale, x_col, x_col_scale)

        grad_bias = None
        if ctx.bias_shape is not None and ctx.needs_input_grad[9]:
            # The bias is invariant over TP: its gradient sums every rank's rows.
            grad_bias = spmd.all_reduce(
                grad_shard_MN.sum(0), group, src=spmd.P, dst=spmd.R
            ).view(ctx.bias_shape)
        return (grad_x, *[None] * 8, grad_bias, grad_weight)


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

    def _all_gather_linear(
        self,
        input: torch.Tensor,
        group: dist.ProcessGroup,
        use_symm_mem: bool,
        inplace_wgrad_accum: tuple[bool, ...],
        bias: torch.Tensor | None,
        *weights: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # One weight: _collective_matmul_group keeps several quantized
        # projections on the separate collective.
        (weight,) = weights
        return MXFP8AllGatherMatmul.apply(
            input,
            group,
            use_symm_mem,
            inplace_wgrad_accum[0],
            self.input_activation_format_for_backward,
            *_mxfp8_weight_operand_tensors(weight),
            bias,
            weight,
        )

    def _linear_reduce_scatter(
        self,
        input: torch.Tensor,
        group: dist.ProcessGroup,
        use_symm_mem: bool,
        inplace_wgrad_accum: bool,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        return MXFP8MatmulReduceScatter.apply(
            input,
            group,
            use_symm_mem,
            inplace_wgrad_accum,
            self.input_activation_format_for_backward,
            *_mxfp8_weight_operand_tensors(weight),
            bias,
            weight,
        )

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
        # TODO(graph_trainer): add a GraphTrainer graph pass that rewrites the
        # WGRAD scaled_mm plus gradient accumulation into scaled_addmm_.
        output = _MXFP8LinearFunction.apply(
            input,
            physical_weight,
            *_mxfp8_weight_operand_tensors(physical_weight),
            None if bias is None else bias.flatten(),
            self.input_activation_format_for_backward,
            uses_inplace_wgrad_accum(self.inplace_wgrad_accum, physical_weight, self),
        )
        return output
