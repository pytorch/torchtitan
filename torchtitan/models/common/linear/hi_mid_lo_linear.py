# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``HiMidLoLinear``: a ``Linear`` with an fp32 output and close to fp32 gradients."""

from dataclasses import dataclass
from typing import Literal

import spmd_types as spmd
import torch
from torch.autograd.function import once_differentiable

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    running_grad,
    uses_inplace_wgrad_accum,
)

# Shape suffix legend for HiMidLoLinear:
#   T = num tokens, D = model dimension, O = output features, P = grad_output pieces (2 or 3)


class HiMidLoLinear(Linear):
    """``Linear`` with an fp32 output and close to fp32 gradients, at close to bf16 speed. Useful
    for layers that need higher precision, e.g. an LM head or a MoE router gate.

    Forward: bf16 input and weight, a bf16 GEMM that accumulates in fp32, fp32 output.
    Backward: approximates an fp32 backward with bf16 GEMMs, and returns grad_weight in fp32.

    An fp32 input is cast to bf16 inside the op and takes the same bf16 GEMMs; its grad_input
    is returned in fp32, not rounded to bf16. Use it when the gradient flowing back into the
    input must keep fp32 precision, e.g. an fp32 hidden state before an LM head.

    Requires a CUDA input, a bf16 weight (e.g. FSDP mixed precision with a bf16
    ``param_dtype``) and a bf16 or fp32 input, outside batch-invariant mode; anything else
    raises. For fp32 matmuls (CPU, fp32 weights, batch-invariant mode) use
    ``FullPrecisionLinear``.

    Accuracy and timings: https://github.com/pytorch/torchtitan/pull/4923
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        backward_mode: Literal["hi_mid", "hi_mid_lo"] = "hi_mid"
        """How many bf16 pieces the fp32 grad_output is split into for the backward GEMMs.
        "hi_mid_lo" is exact, but slower (1.1-1.5x backward), and the gain may be too small to
        notice. It matters most for small out_features, e.g. a router, not an LM head: the GEMM's
        own rounding grows with out_features and hides the gain."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_pieces = {"hi_mid": 2, "hi_mid_lo": 3}[config.backward_mode]

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # torch.mm takes 2D inputs, so flatten the input: [B, S, D] -> [B * S, D]. The Function
        # takes the parameter itself and flattens a stacked [num_linears, O, D] weight inside, so
        # its gradient reaches weight.grad in the parameter's shape and dtype. Only the LM-head
        # layout adds into weight.grad in place (see _wide_backward).
        output = _HiMidLoLinearFunction.apply(
            input.reshape(-1, input.shape[-1]),
            weight,
            self.num_pieces,
            uses_inplace_wgrad_accum(self.inplace_wgrad_accum, weight, self),
        )
        output = output.reshape(*input.shape[:-1], -1)
        return output if bias is None else output + bias.flatten().float()


@spmd.register_local_autograd_function
class _HiMidLoLinearFunction(torch.autograd.Function):
    """``output = input @ weight.T`` in fp32, with bf16 GEMMs. See ``HiMidLoLinear``."""

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        input_TD: torch.Tensor,
        weight: torch.Tensor,
        num_pieces: int,
        inplace_wgrad_accum: bool,
    ) -> torch.Tensor:
        """``output = input @ weight.T``: a bf16 GEMM that accumulates in fp32 and returns fp32.

        ``torch.mm(..., out_dtype=torch.float32)`` has no autograd formula ("derivative for
        aten::mm is not implemented"), hence this Function:

            input (bf16, or fp32 cast to bf16) --+
                                                 +--> bf16 GEMM, fp32 accumulate --> output (fp32)
            weight (bf16) -----------------------+

        The product of two bf16 numbers is exact in fp32, so upcasting input and weight first
        would add no precision, only an fp32 copy of the weight. Accumulating in fp32 is enough.
        The cast of an fp32 input happens here, not before the op, so autograd records the fp32
        input and passes the backward's fp32 grad_input through unrounded.
        """
        weight_OD = weight.flatten(0, -2)
        reason = None
        # aten::mm.dtype (bf16 inputs, fp32 output) is only implemented for CUDA/ROCm.
        if not input_TD.is_cuda:
            reason = f"its input is on {input_TD.device.type}, not CUDA"
        elif weight_OD.dtype != torch.bfloat16:
            reason = (
                f"its weight is {weight_OD.dtype}, not bf16 (set a bf16 param_dtype in "
                "mixed precision)"
            )
        elif input_TD.dtype not in (torch.bfloat16, torch.float32):
            reason = f"its input is {input_TD.dtype}, not bf16 or fp32"
        # TODO: cuBLAS's out_dtype GEMM isn't batch-invariant. A bf16-input, fp32-output matmul
        # in batch_invariant_ops would let batch-invariant mode use HiMidLoLinear too.
        elif is_in_batch_invariant_mode():
            reason = "batch-invariant mode is on"
        if reason is not None:
            raise ValueError(
                f"HiMidLoLinear runs bf16 GEMMs, but {reason}. Use FullPrecisionLinear for "
                "fp32 matmuls."
            )
        ctx.weight_shape = weight.shape
        # The dtype grad_input is returned in: autograd casts a gradient to its input's dtype.
        ctx.input_dtype = input_TD.dtype
        ctx.num_pieces = num_pieces
        # No-op for a bf16 input. The bf16 copy is what the GEMMs read, here and in backward.
        input_TD = input_TD.to(torch.bfloat16)
        ctx.save_for_backward(input_TD, weight_OD)
        # Kept on ctx rather than saved: backward needs this exact parameter object to read and
        # clear its .grad, and saved-tensor hooks may unpack a different one. A leaf parameter
        # does not reference its graph, so this forms no cycle.
        ctx.weight_param = weight if inplace_wgrad_accum else None
        return torch.mm(input_TD, weight_OD.T, out_dtype=torch.float32)

    @staticmethod
    # Some methods may need the gradient of a gradient. This backward calls torch.mm(out_dtype=),
    # which has no derivative formula, so it can only be differentiated once.
    @once_differentiable
    def backward(ctx, grad_output_TO: torch.Tensor):  # pyrefly: ignore[bad-override]
        """``grad_input = grad_output @ weight``, ``grad_weight = grad_output.T @ input``.

        Close to an fp32 backward, at a fraction of its cost (table below).

        The problem: we have 3 tensors,
            weight:       bf16
            input:        bf16
            grad_output:  fp32, because the output was fp32

        We want, accumulated in fp32:
            grad_input  = grad_output @ weight     rounded once to the input's dtype (an fp32
                                                   input gets it unrounded)
            grad_weight = grad_output.T @ input    returned in fp32

        How can we do it fast, with close to fp32 precision?

        Option 1: round grad_output to bf16, then bf16 GEMMs. GPUs run those on tensor cores, ~25x
        faster than fp32 matmuls on GB300. Fast, but loses precision: grad_output keeps only 8 of
        its 24 significant bits.

        Option 2: upcast weight and input, then do all matmuls in fp32. Precise, but slow (table
        below).

        Option 3 (this function): split grad_output into 3 (or 2) bf16 pieces that sum to it.
        weight and input already are bf16, so only grad_output needs splitting.

            fp32:  sign | exponent (8 bits) | mantissa (23 bits)   1 + 23 = 24 significant bits
            bf16:  sign | exponent (8 bits) | mantissa  (7 bits)   1 +  7 =  8 significant bits

        bf16 keeps 8 of fp32's 24 significant bits but has the same exponent, so each piece keeps
        its own scale, and 3 pieces hold an fp32 exactly (``_split_into_bf16_pieces``):

            3 pieces, exact:  0.1 = 0.100097656 - 0.000097752 + 0.000000097  (hi + mid + lo)
            2 pieces:         0.1 ~ 0.100097656 - 0.000097752                (hi + mid, off by 1e-7)

        Substituting grad_output = hi + mid + lo turns each fp32 GEMM into bf16 GEMMs:

            grad_input  = grad_output @ weight
                        = (hi + mid + lo) @ weight
                        = hi @ weight + mid @ weight + lo @ weight      3 bf16 GEMMs (2 without lo)

            grad_weight = grad_output.T @ input
                        = hi.T @ input + mid.T @ input + lo.T @ input   3 bf16 GEMMs (2 without lo)

        2 or 3 pieces: the GEMM rounds as it accumulates, losing precision, and more so for
        longer sums. So the third piece helps less the longer the sum: a little for a router's
        128 experts, nothing for a 152k vocab. It also makes the backward up to ~1.5x slower.

        Relative error vs fp64, and backward time as a multiple of a bf16 Linear's (GB300):

                                    relative error             backward time
                                    grad_input  grad_weight    eager   compiled
            LM head (Qwen3-8B, 2048 tokens; bf16 backward: 2.8 ms)
              bf16 grad_output      1.5e-3      1.3e-3          1.0x    1.0x
              2 pieces              2.1e-4      8.4e-6          2.4x    2.5x
              3 pieces              2.1e-4      8.6e-6          3.6x    3.8x
              fp32 matmul (IEEE)    7.9e-5      2.3e-6         26.2x   27.4x
            router (2048 -> 128; errors on 16k tokens, times on 64k; bf16 backward: 0.24 ms)
              bf16 grad_output      1.7e-3      1.2e-3          1.0x    1.0x
              2 pieces              2.4e-6      2.9e-6          2.2x    1.6x
              3 pieces              3.5e-7      2.1e-6          2.8x    1.7x
              fp32 matmul (IEEE)    5.1e-8      2.9e-7          5.1x    4.5x

        Stacking: every piece multiplies the same weight (for grad_input) or input (for
        grad_weight). Concatenating the pieces runs one GEMM per gradient instead of one per
        piece (1.4x faster for the LM head's grad_weight), but the GEMM then needs the shared
        operand repeated once per piece: a copy, which costs memory and time. We concatenate
        along the dim that makes that copy small.
        With 2 pieces (hi, mid: [T, O]; x = input: [T, D]; W = weight: [O, D]):

            LM head (T = 2048 tokens, O = 152k vocab, D = 4096): concatenate along tokens
                grad_input  = cat([hi, mid], dim=0) @ W              [2T, D]: add its two halves
                grad_weight = cat([hi, mid], dim=0).T @ cat([x, x])  copies x: 32 MiB
                (concatenating along O would copy W instead: 2.3 GiB)
            router (T = 64k tokens, O = 128 experts, D = 2048): concatenate along out_features
                grad_input  = cat([hi, mid], dim=1) @ cat([W, W])    copies W: 1 MiB
                (concatenating along T would copy x instead: 512 MiB)
                grad_weight = hi.T @ x + mid.T @ x                   one small GEMM per piece
        """
        input_TD, weight_OD = ctx.saved_tensors
        needs_grad_input, needs_grad_weight, _, _ = ctx.needs_input_grad
        # .float() is a no-op unless autocast made the output bf16.
        grad_output_TO = grad_output_TO.float()
        num_tokens, out_features = grad_output_TO.shape

        # For speed, stack the pieces along the smaller dim (see "Stacking").
        if out_features > num_tokens:
            grad_input_TD, grad_weight_OD = _wide_backward(
                grad_output_TO,
                input_TD,
                weight_OD,
                num_pieces=ctx.num_pieces,
                input_dtype=ctx.input_dtype,
                needs_grad_input=needs_grad_input,
                needs_grad_weight=needs_grad_weight,
                weight_param=ctx.weight_param,
            )
        else:
            grad_input_TD, grad_weight_OD = _narrow_backward(
                grad_output_TO,
                input_TD,
                weight_OD,
                num_pieces=ctx.num_pieces,
                input_dtype=ctx.input_dtype,
                needs_grad_input=needs_grad_input,
                needs_grad_weight=needs_grad_weight,
            )

        # Return grad_weight in the parameter's shape: a view's backward would round the fp32
        # values to bf16 (https://github.com/pytorch/pytorch/issues/189633). The in-place path
        # already returns the parameter's running gradient.
        # TODO: autograd still rounds grad_weight to bf16 (.grad stays fp32) when this Function
        # runs inside a torch.compile region: https://github.com/pytorch/pytorch/pull/197381
        if grad_weight_OD is not None and grad_weight_OD.shape != ctx.weight_shape:
            grad_weight_OD = grad_weight_OD.view(ctx.weight_shape)
        return grad_input_TD, grad_weight_OD, None, None


def _wide_backward(
    grad_output_TO: torch.Tensor,
    input_TD: torch.Tensor,
    weight_OD: torch.Tensor,
    *,
    num_pieces: int,
    input_dtype: torch.dtype,
    needs_grad_input: bool,
    needs_grad_weight: bool,
    weight_param: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """More outputs than tokens (e.g. an LM head): stack the pieces along tokens and copy the
    input (see "Stacking" in ``backward``).

    ``input_dtype`` is the dtype of the op's input, which grad_input is returned in;
    ``input_TD`` is its bf16 copy. ``weight_param`` is the parameter whose running gradient
    grad_weight is added into in place, or None when ``inplace_wgrad_accum`` is off."""
    num_tokens = grad_output_TO.shape[0]
    grad_input_TD = grad_weight_OD = None

    # ==== Split grad_output into P bf16 pieces, stacked along tokens: [P * T, O] ====
    stacked_PTO = _split_into_bf16_pieces(grad_output_TO, num_pieces, dim=0)

    # ==== grad_input: one GEMM over the stack, then sum the per-piece results ====
    if needs_grad_input:
        # TODO: sum out_features in 8192-wide chunks with addmm(out=). Even fp32 accumulation
        # rounds at every add, and over a 152k vocab the errors grow: chunking cuts grad_input
        # error 2.1e-4 -> 1.2e-5 (bf16 values equal to the exact gradient's: 96.2% -> 99.6%) for
        # +3% backward time (GB300). Inductor can't lower addmm(out_dtype=) yet
        # (https://github.com/pytorch/pytorch/pull/190936), so wrap it in a custom op.
        # Better still: a fused kernel that splits grad_output in registers and adds each
        # partial sum in fp32 outside the tensor core, as vLLM does for a router:
        # https://github.com/vllm-project/vllm/pull/55899.
        grad_input_PTD = torch.mm(stacked_PTO, weight_OD, out_dtype=torch.float32)
        grad_input_PTD = grad_input_PTD.unflatten(0, (num_pieces, num_tokens))
        grad_input_TD = grad_input_PTD.sum(dim=0).to(input_dtype)

    # ==== grad_weight: one GEMM of the stack against P copies of the input ====
    if needs_grad_weight:
        # Copying x beats one GEMM per piece + add: 1.4x at 2048 tokens, 1.02-1.17x at 8k-32k
        # (Qwen3-8B head, GB300).
        stacked_input_PTD = torch.cat([input_TD] * num_pieces)
        grad = running_grad(weight_param)
        if weight_param is None or grad is None:
            grad_weight_OD = torch.mm(
                stacked_PTO.T, stacked_input_PTD, out_dtype=torch.float32
            )
        else:
            # A later ChunkedLossWrapper chunk or microbatch: add into the running gradient, in
            # its dtype (fp32 under an FSDP fp32 reduce dtype, bf16 without FSDP), in the GEMM
            # epilogue instead of AccumulateGrad's separate add, which also needs a full-size fp32
            # temporary (2.3 GiB per Qwen3-8B chunk).
            # TODO: eager only. graph_trainer's compiled pass
            # (https://github.com/pytorch/torchtitan/pull/4768) only adds a bf16 GEMM into a
            # bf16 .grad. fp32 into fp32 would also need Inductor to compile addmm(out_dtype=).
            grad_OD = grad.view(-1, grad.shape[-1])
            torch.addmm(
                grad_OD,
                stacked_PTO.T,
                stacked_input_PTD,
                out_dtype=grad_OD.dtype,
                out=grad_OD,
            )
            # Return the same buffer, in the parameter's shape, and clear the parameter, so
            # AccumulateGrad reattaches it instead of adding it to itself.
            weight_param.grad = None
            grad_weight_OD = grad
    return grad_input_TD, grad_weight_OD


def _narrow_backward(
    grad_output_TO: torch.Tensor,
    input_TD: torch.Tensor,
    weight_OD: torch.Tensor,
    *,
    num_pieces: int,
    input_dtype: torch.dtype,
    needs_grad_input: bool,
    needs_grad_weight: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """More tokens than outputs (e.g. a router): stack the pieces along out_features and copy
    the weight (see "Stacking" in ``backward``). ``input_dtype`` is the dtype of the op's
    input, which grad_input is returned in; ``input_TD`` is its bf16 copy."""
    out_features = grad_output_TO.shape[1]
    grad_input_TD = grad_weight_OD = None

    # ==== Split grad_output into P bf16 pieces, stacked along out_features: [T, P * O] ====
    stacked_TPO = _split_into_bf16_pieces(grad_output_TO, num_pieces, dim=1)

    # ==== grad_input: one GEMM of the stack against P copies of the weight ====
    if needs_grad_input:
        # The GEMM sums the pieces in its fp32 accumulator and rounds once on output. A bf16
        # input wants that single rounding to bf16; an fp32 input keeps the fp32 sum, at twice
        # the output bytes, so only then.
        stacked_weight_POD = torch.cat([weight_OD] * num_pieces)
        if input_dtype == torch.float32:
            grad_input_TD = torch.mm(
                stacked_TPO, stacked_weight_POD, out_dtype=torch.float32
            )
        else:
            grad_input_TD = torch.mm(stacked_TPO, stacked_weight_POD)

    # ==== grad_weight: one small GEMM per piece, added in fp32 ====
    # Unlike _wide_backward, this never adds into the running weight.grad in place. The gradient
    # is small ([num_experts, D] for a router, ~1 MiB), so fusing saves only a tiny temporary and
    # add. Adding each piece into the running gradient would also round once per piece at the
    # running gradient's scale, losing part of mid's and lo's correction, where summing the
    # pieces first rounds there once. Keeping one rounding needs a single GEMM over stacked
    # pieces, which copies the input once per piece (512 MiB at 64k tokens).
    if needs_grad_weight:
        pieces_TO = stacked_TPO.split(out_features, dim=1)  # views, no copy
        grad_weight_OD = torch.mm(pieces_TO[0].T, input_TD, out_dtype=torch.float32)
        for piece_TO in pieces_TO[1:]:
            grad_weight_OD += torch.mm(piece_TO.T, input_TD, out_dtype=torch.float32)
    return grad_input_TD, grad_weight_OD


# dynamic=True compiles one graph per (num_pieces, dim, cols % 16 == 0) regardless
# of token count (plus 0- and 1-token shapes), keeping fullgraph=True within Dynamo's limit.
@local_compile("fp32_to_bf16_split", batch_invariant=True, dynamic=True)
def _split_into_bf16_pieces(
    tensor: torch.Tensor, num_pieces: int, dim: int
) -> torch.Tensor:
    """Split an fp32 tensor into bf16 pieces that sum back to it, [hi, mid] or [hi, mid, lo], and
    concatenate them along ``dim``.

    Args:
        tensor: 2D fp32 tensor to split, [rows, cols].
        num_pieces: 2 stops after the second piece: about 16 of the 24 significant bits, off
            by 1e-7 below. 3 keeps all: exact (for |x| >= 2^-110).
        dim: 0 stacks the P pieces along rows, [P * rows, cols]; 1 along columns, [rows, P * cols].

    Example, x = 0.1:
        hi  = nearest bf16 to x            =  0.100097656   (a bit too big)
        mid = nearest bf16 to x - hi       = -0.000097752   (negative: corrects hi)
        lo  = x - hi - mid                 =  0.000000097

    These are cuBLAS BF16x9's a0, a1, a2 without its scales (x = a0 + 2^-8 a1 + 2^-16 a2): with
    each piece rounded to the nearest bf16, ties to even, hi = a0, mid = 2^-8 a1 and lo = 2^-16 a2
    bit for bit for |x| >= 2^-110. Rounding instead of truncating takes LM-head grad_weight error
    from 1.6e-5 to 8.4e-6 (GB300).
    """
    # Adds a Dynamo guard on cols % 16 == 0: with dynamic=True, Inductor emits vectorized
    # stores only behind that guard (~1.45x faster than scalar stores).
    # TODO: remove once pytorch/pytorch#203678 lands.
    if tensor.shape[-1] % 16 == 0:
        pass

    hi = tensor.to(torch.bfloat16)
    rest = tensor - _upcast_to_fp32_by_shift(hi)
    if num_pieces == 2:
        return torch.cat([hi, rest.to(torch.bfloat16)], dim=dim)
    mid = rest.to(torch.bfloat16)
    lo = (rest - _upcast_to_fp32_by_shift(mid)).to(torch.bfloat16)
    return torch.cat([hi, mid, lo], dim=dim)


def _upcast_to_fp32_by_shift(tensor_bf16: torch.Tensor) -> torch.Tensor:
    """bf16 -> fp32 by shifting the bits. Inductor drops a ``.to(bf16).float()`` round trip, and
    every piece after the first would be 0 (https://github.com/pytorch/pytorch/pull/180575)."""
    return (tensor_bf16.view(torch.int16).to(torch.int32) << 16).view(torch.float32)


__all__ = ["HiMidLoLinear"]
