# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import math
import os
from collections.abc import Callable

import torch

logger = logging.getLogger(__name__)


_batch_invariant_enabled: bool = False
_batch_invariant_extra_lib: torch.library.Library | None = None


def is_in_batch_invariant_mode() -> bool:
    """Return whether batch-invariant mode is active."""
    return _batch_invariant_enabled


def _sum_dim_batch_invariant(
    input: torch.Tensor,
    dim: list[int] | None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Implement ``sum.dim_IntList`` using fixed-schedule reductions."""
    from batch_invariant_ops import mean_dim

    dims = tuple(range(input.ndim)) if not dim else tuple(dim)
    dims = tuple(axis if axis >= 0 else axis + input.ndim for axis in dims)
    if len(set(dims)) != len(dims) or any(
        axis < 0 or axis >= input.ndim for axis in dims
    ):
        raise IndexError(f"invalid reduction axes {dim} for a {input.ndim}D tensor")

    output_dtype = dtype or (
        input.dtype if input.is_floating_point() or input.is_complex() else torch.int64
    )
    num_reduced_elements = math.prod(input.shape[axis] for axis in dims)
    if num_reduced_elements == 0:
        output_shape = list(input.shape)
        for axis in sorted(dims, reverse=True):
            if keepdim:
                output_shape[axis] = 1
            else:
                output_shape.pop(axis)
        return torch.zeros(output_shape, dtype=output_dtype, device=input.device)

    accumulation_dtype = torch.int64 if output_dtype == torch.bool else output_dtype
    result = (
        input if input.dtype == accumulation_dtype else input.to(accumulation_dtype)
    )
    if result.dtype in {torch.float16, torch.bfloat16, torch.float32}:
        for axis in sorted(dims, reverse=not keepdim):
            result = mean_dim(result, axis, keepdim=keepdim)
        return result * num_reduced_elements

    # Integer, boolean, complex, and float64 reductions do not need the
    # low-precision Triton kernel. A prefix scan fixes their reduction order.
    for axis in sorted(dims, reverse=not keepdim):
        result = torch.cumsum(result, dim=axis, dtype=output_dtype).select(axis, -1)
        if keepdim:
            result = result.unsqueeze(axis)
    return result.to(output_dtype)


def _is_in_backward() -> bool:
    """Return whether autograd is computing gradients, as opposed to a forward.

    Checkpointing replays a forward inside the autograd engine, and that replay must
    keep the forward's kernels, so being inside the engine is not enough:

                                   in engine   saved-tensor hooks   grad mode
        forward                    no          any                  any
        gradient computation       yes         no                   off
        non-reentrant replay       yes         yes                  on, or off in a
                                                                    Function.forward
        forward under enable_grad  yes         no                   on

    ``torch_remat`` and non-reentrant ``torch.utils.checkpoint`` collect what a replay
    saves through saved-tensor hooks. Grad mode alone would miss a replayed
    ``autograd.Function`` such as ``Linear``'s, whose ``forward`` runs with it off. For
    the same reason an ``autograd.Function`` replayed by reentrant checkpointing, which
    torchtitan does not use, is not recognized. A backward run inside a caller's own
    saved-tensor hooks counts as a forward, which is slower but still correct.
    """
    # TODO: both torch._C queries are private; switch to public ones once PyTorch
    # has them.
    return (
        torch._C._current_graph_task_id() != -1
        # pyrefly: ignore [implicit-import]
        and torch._C._autograd._top_saved_tensors_default_hooks(True) is None
        and not torch.is_grad_enabled()
    )


def _native_in_backward(
    native_kernel: torch._C._SafeKernelFunction,
    batch_invariant_kernel: torch._C._SafeKernelFunction,
) -> Callable[..., torch.Tensor]:
    """Use ``native_kernel`` for gradients and ``batch_invariant_kernel`` otherwise.

    fp32 GEMMs, such as the fp32 LM head's, stay on ``batch_invariant_kernel`` in the
    backward too. It runs them in TF32, which batch-invariant mode turns off for the
    native kernels; without it they are slower for Qwen3-8B's LM head.
    """

    def kernel(
        dispatch_keys: torch._C.DispatchKeySet,
        *args: torch.Tensor,
        **kwargs: float,
    ) -> torch.Tensor:
        use_native = args[0].dtype != torch.float32 and _is_in_backward()
        selected = native_kernel if use_native else batch_invariant_kernel
        return selected.call_boxed(dispatch_keys, *args, **kwargs)

    return kernel


def set_batch_invariance(enable: bool, *, forward_only: bool = False) -> None:
    """Enable batch-invariant mode for reproducible RL training.

    Delegates ATen operator overrides to the ``batch_invariant_ops`` package
    and extends them to ``sum.dim_IntList`` and ``bmm``, producing
    bit-identical results for the same input regardless of batch composition.

    On top of that, this function applies torchtitan-specific settings:
    - NCCL env vars for deterministic inter-GPU collectives
    - Disables reduced-precision reductions and TF32

    With ``forward_only``, bf16 ``mm`` and ``addmm`` in the backward run on the native
    kernels. Only the forward's logprobs are compared with the generator's, so
    gradients must be deterministic but need not be batch-invariant.

    Note: callers must set ``debug.deterministic=True`` separately.
    """
    global _batch_invariant_enabled, _batch_invariant_extra_lib
    if not enable or _batch_invariant_enabled:
        return

    # Register batch-invariant ATen overrides via upstream package
    # https://github.com/thinking-machines-lab/batch_invariant_ops
    from batch_invariant_ops import enable_batch_invariant_mode as _upstream_enable
    from vllm.model_executor.determinism.batch_invariant import (  # pyrefly: ignore[missing-import]
        bmm_batch_invariant,
    )

    accelerator = torch.accelerator.current_accelerator()
    if accelerator is None:
        raise RuntimeError("batch-invariant mode requires an accelerator")
    dispatch_key = accelerator.type.upper()
    # Read the native kernels before the upstream overrides shadow them.
    native_kernels = {
        op: torch.library.get_kernel(op, dispatch_key)
        for op in ("aten::mm", "aten::addmm")
    }
    _upstream_enable()
    # batch_invariant_ops does not yet override sum or bmm. Compose sum from
    # its fixed-schedule mean and reuse vLLM's fixed-schedule bmm kernel.
    _batch_invariant_extra_lib = torch.library.Library("aten", "IMPL")
    _batch_invariant_extra_lib.impl(
        "aten::sum.dim_IntList",
        _sum_dim_batch_invariant,
        dispatch_key,
        allow_override=True,
    )
    _batch_invariant_extra_lib.impl(
        "aten::bmm",
        bmm_batch_invariant,
        dispatch_key,
        allow_override=True,
    )
    if forward_only:
        for op, native_kernel in native_kernels.items():
            _batch_invariant_extra_lib.impl(
                op,
                _native_in_backward(
                    native_kernel, torch.library.get_kernel(op, dispatch_key)
                ),
                dispatch_key,
                allow_override=True,
                with_keyset=True,
            )

    # Make the TP all-reduce, the only reducing collective in a batch-invariant
    # forward, sum each element in the same cross-rank order for any message
    # size. Must be set BEFORE dist.init_process_group.
    # Tree sums every element along one fixed tree; ring's order depends on how
    # the message is chunked. Pinning the all-reduce to tree also excludes
    # NVLS and CollNet.
    os.environ["NCCL_ALGO"] = "allreduce:tree"
    # NCCL alternates channels between two inter-node trees, so with several
    # channels the tree an element takes depends on the message size. One
    # channel keeps a single tree.
    os.environ["NCCL_MAX_NCHANNELS"] = "1"

    # Disable reduced-precision reductions: these allow cuBLAS to use
    # lower-precision accumulation that can round differently depending
    # on batch size / tile decomposition.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    # Disable TF32 for exact fp32 accumulation
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    _batch_invariant_enabled = True

    logger.info(
        "Batch-invariant mode enabled: mm, addmm, bmm, sum.dim_IntList, "
        "_log_softmax, mean.dim overridden with fixed-schedule kernels; "
        "reduced-precision reductions and TF32 disabled"
    )
