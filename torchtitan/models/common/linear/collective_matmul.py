# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sequence-parallel TP projections with the collective inside the matmul.

Under sequence parallelism a column-parallel projection all-gathers its
sequence-sharded input before the matmul, and a row-parallel projection
reduce-scatters its partial output after it. These autograd functions own both
the collective and the matmul, which buys two things over a separate collective
followed by ``F.linear``:

- Memory: the column-parallel function saves only the local sequence shard of
  its input and all-gathers it again in backward, overlapped with the input
  gradient. A separate gather would make the matmul save the full gathered
  input, ``R`` times larger, whatever the activation remat policy.
- Overlap: with PyTorch symmetric memory, the collective and the matmul run as
  one micro-pipelined kernel (``torch.ops.symm_mem.fused_all_gather_matmul`` /
  ``fused_matmul_reduce_scatter``), hiding the communication behind compute.
  Without it (another accelerator, a fake process group) the same functions run
  a plain collective and matmul.

Shape suffixes: M = sequence rows (all gathered), K = input features,
N = output features of one flattened projection, R = TP ranks.
"""

from __future__ import annotations

import logging
import weakref

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from torchtitan.models.common.linear.inplace_wgrad_accum import linear_weight_grad


logger = logging.getLogger(__name__)

# TP group -> whether its ranks run the fused symmetric-memory kernels. Keyed
# weakly by the group rather than its name: a destroyed and recreated group can
# reuse the name.
_USES_SYMM_MEM: weakref.WeakKeyDictionary[
    dist.ProcessGroup, bool
] = weakref.WeakKeyDictionary()


def uses_symm_mem(group: dist.ProcessGroup) -> bool:
    """Whether the fused symmetric-memory kernels run on this TP group.

    Traced programs (torch.compile, GraphTrainer) get the plain functional
    collectives, which their own passes bucket, reorder, or fuse.
    """
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return False
    if group not in _USES_SYMM_MEM:
        _USES_SYMM_MEM[group] = _group_can_use_symm_mem(group)
    return _USES_SYMM_MEM[group]


# The agreement is a kernel choice, not model data, so it carries no SPMD type.
@spmd.no_typecheck()
def _group_can_use_symm_mem(group: dist.ProcessGroup) -> bool:
    """Check once, collectively over ``group``, that its ranks map each other's memory.

    ``is_symm_mem_enabled_for_group`` only reports that the accelerator has a
    symmetric-memory backend. Ranks without peer access (PCIe-only GPUs, a TP
    group across nodes outside one NVLink domain) fail when the fused kernels
    set up their workspace, so set it up here and agree across the group: the
    group uses the fused kernels only if every rank succeeded.

    TODO: if only some ranks fail, the others wait in the rendezvous barrier
    and never reach the agreement below. Remove this check once
    ``is_symm_mem_enabled_for_group`` checks peer access itself (upstream
    issue to be filed).
    """
    # Importing it registers torch.ops.symm_mem.
    import torch.distributed._symmetric_memory as symm_mem

    group_name = group.group_name
    # Same answer on every rank, so no agreement is needed. The fake process
    # group has no peers to map memory from.
    if dist.get_backend(group) == "fake" or not symm_mem.is_symm_mem_enabled_for_group(
        group_name
    ):
        return False
    try:
        # The workspace the fused kernels use; they grow it as needed.
        symm_mem.get_symm_mem_workspace(group_name, min_size=1)
        mapped = True
    except RuntimeError as error:
        logger.warning(
            "TP group %s: symmetric-memory setup failed on this rank: %s",
            group_name,
            error,
        )
        mapped = False
    all_mapped = torch.tensor(
        [int(mapped)], device=torch.accelerator.current_accelerator()
    )
    dist.all_reduce(all_mapped, op=dist.ReduceOp.MIN, group=group)
    # One-time host sync, before any accelerator graph capture (warmup steps
    # run eagerly).
    use_fused = bool(all_mapped.item())
    logger.info(
        "TP group %s: %s",
        group_name,
        "fused symmetric-memory collective matmuls"
        if use_fused
        else "plain collectives (not every rank can map its peers' memory)",
    )
    return use_fused


class AllGatherMatmul(torch.autograd.Function):
    """All-gather a sequence-sharded input once and apply projections to it.

    Over ``R`` ranks, with each weight stored as ``[N_i, K]`` (possibly stacked
    as ``[S, N_i / S, K]``) and sharded over its output features or replicated
    over TP (the local math is the same):

        x_shard_MK  [M / R, K]   this rank's slice of the sequence

        forward     y_i        = all_gather(x_shard_MK) @ w_i.T     [M, N_i]
        dgrad       dx_shard   = reduce_scatter(sum_i dy_i @ w_i)  [M / R, K]
        wgrad       dw_i       = dy_i.T @ all_gather(x_shard_MK)    [N_i, K]

    Forward saves ``x_shard_MK``, not the gathered input. Backward starts its
    all-gather before the input gradient so the two overlap. ``bias``, if
    given, belongs to the single projection. ``x_shard_MK`` may have extra
    leading dims after the sequence dim; they are flattened into ``M``.
    """

    @staticmethod
    def spmd_typecheck(
        *,
        x_shard_MK: torch.Tensor,
        group: dist.ProcessGroup,
        bias: torch.Tensor | None,
        weights: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor | spmd.rules.NdimWithSpmdType, ...]:
        x_MK = spmd.rules.all_gather(x_shard_MK, group, src=spmd.S(0), dst=spmd.R)
        outputs = []
        for weight in weights:
            stack = "_" if weight.dim() == 3 else ""
            outputs.append(
                spmd.rules.einsum(
                    f"...k,{stack}nk->...n", x_MK, weight, linear_in=(0, 1)
                )
            )
        if bias is not None:
            stack = "_" if bias.dim() == 2 else ""
            outputs[0] = spmd.rules.einsum(
                f"...n,{stack}n->...n", outputs[0], bias, linear_in=((0, 1),)
            )
        return tuple(outputs)

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_shard_MK: torch.Tensor,
        group: dist.ProcessGroup,
        use_symm_mem: bool,
        inplace_wgrad_accum: tuple[bool, ...],
        bias: torch.Tensor | None,
        *weights: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        assert bias is None or len(weights) == 1
        leading_shape = (x_shard_MK.shape[0] * group.size(), *x_shard_MK.shape[1:-1])
        x_shard_2d = x_shard_MK.flatten(0, -2).contiguous()
        weights_NK = [weight.flatten(0, -2) for weight in weights]
        bias_N = None if bias is None else bias.flatten()
        if use_symm_mem:
            _, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
                x_shard_2d,
                [weight_NK.t() for weight_NK in weights_NK],
                0,
                group.group_name,
            )
            if bias_N is not None:
                outputs[0] = outputs[0] + bias_N
        else:
            x_MK = spmd.all_gather(x_shard_2d, group, src=spmd.S(0), dst=spmd.R)
            outputs = [
                F.linear(x_MK, weight_NK, bias_N if i == 0 else None)
                for i, weight_NK in enumerate(weights_NK)
            ]
        ctx.save_for_backward(x_shard_2d, *weights_NK)
        ctx.weight_shapes = [weight.shape for weight in weights]
        # Kept on ctx rather than saved, and only with in-place WGRAD: it reads
        # and clears this exact parameter's .grad (see linear_weight_grad).
        ctx.accumulate_into = [
            weight if inplace else None
            for weight, inplace in zip(weights, inplace_wgrad_accum, strict=True)
        ]
        ctx.group = group
        ctx.use_symm_mem = use_symm_mem
        ctx.x_shape = x_shard_MK.shape
        ctx.bias_shape = None if bias is None else bias.shape
        return tuple(output.view(*leading_shape, -1) for output in outputs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grad_ys: torch.Tensor):  # pyrefly: ignore[bad-override]
        x_shard_MK, *weights_NK = ctx.saved_tensors
        group = ctx.group
        # Autograd materializes a zero gradient for an output that does not
        # reach the loss, so every grad_y is a tensor.
        grads_MN = [grad_y.flatten(0, -2) for grad_y in grad_ys]
        needs_wgrad = ctx.needs_input_grad[5:]
        # Start re-gathering the input for the weight gradients; it overlaps
        # the input gradient below, and the first weight gradient waits on it.
        x_MK = (
            spmd.all_gather(x_shard_MK, group, src=spmd.S(0), dst=spmd.R, async_op=True)
            if any(needs_wgrad)
            else None
        )

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_MN = grads_MN[0] if len(grads_MN) == 1 else torch.cat(grads_MN, dim=1)
            weight_NK = (
                weights_NK[0] if len(weights_NK) == 1 else torch.cat(weights_NK, dim=0)
            )
            if ctx.use_symm_mem:
                grad_x = torch.ops.symm_mem.fused_matmul_reduce_scatter(
                    grad_MN.contiguous(), weight_NK, "sum", 0, group.group_name
                )
            else:
                grad_x = spmd.reduce_scatter(
                    grad_MN.mm(weight_NK), group, src=spmd.P, dst=spmd.S(0)
                )
            grad_x = grad_x.view(ctx.x_shape)

        grad_weights = [None] * len(ctx.weight_shapes)
        if x_MK is not None:
            grad_weights = [
                linear_weight_grad(grad_MN, x_MK, shape, into) if needed else None
                for grad_MN, shape, into, needed in zip(
                    grads_MN,
                    ctx.weight_shapes,
                    ctx.accumulate_into,
                    needs_wgrad,
                    strict=True,
                )
            ]
        grad_bias = None
        if ctx.bias_shape is not None and ctx.needs_input_grad[4]:
            grad_bias = grads_MN[0].sum(0).view(ctx.bias_shape)
        return grad_x, None, None, None, grad_bias, *grad_weights


class MatmulReduceScatter(torch.autograd.Function):
    """Apply a row-parallel projection, then reduce-scatter over the sequence.

    Over ``R`` ranks:

        x_MK       [M, K / R]   full sequence, features sharded
        w_NK       [N, K / R]   weight sharded over its input features
        y_shard_MN [M / R, N]   sequence sharded again, features complete

        forward    y_shard_MN = reduce_scatter(x_MK @ w_NK.T) + bias
        dgrad      dx_MK      = all_gather(dy_shard_MN) @ w_NK
        wgrad      dw_NK      = all_gather(dy_shard_MN).T @ x_MK
        dbias      [N]        = all_gather(dy_shard_MN).sum(0)
    """

    @staticmethod
    def spmd_typecheck(
        *,
        x_MK: torch.Tensor,
        group: dist.ProcessGroup,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> torch.Tensor | spmd.rules.NdimWithSpmdType:
        stack = "_" if weight.dim() == 3 else ""
        y = spmd.rules.einsum(f"...k,{stack}nk->...n", x_MK, weight, linear_in=(0, 1))
        if bias is not None:
            # The bias is added once to the pending sum: Invariant -> Partial.
            bias_partial = spmd.rules.convert(bias, group, src=spmd.I, dst=spmd.P)
            y = spmd.rules.einsum(
                f"...n,{stack}n->...n", y, bias_partial, linear_in=((0, 1),)
            )
        return spmd.rules.reduce_scatter(y, group, src=spmd.P, dst=spmd.S(0))

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_MK: torch.Tensor,
        group: dist.ProcessGroup,
        use_symm_mem: bool,
        inplace_wgrad_accum: bool,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        x_2d = x_MK.flatten(0, -2).contiguous()
        weight_NK = weight.flatten(0, -2)
        bias_N = None if bias is None else bias.flatten()
        if use_symm_mem:
            y_shard_MN = torch.ops.symm_mem.fused_matmul_reduce_scatter(
                x_2d, weight_NK.t(), "sum", 0, group.group_name
            )
            if bias_N is not None:
                y_shard_MN = y_shard_MN + bias_N
        else:
            # Invariant -> Partial keeps the bias on one rank and zeros it on
            # the others, so the reduction adds it exactly once.
            bias_partial = None
            if bias_N is not None:
                bias_partial = spmd.convert(
                    bias_N, group, src=spmd.I, dst=spmd.P, expert_mode=True
                )
            y_shard_MN = spmd.reduce_scatter(
                F.linear(x_2d, weight_NK, bias_partial),
                group,
                src=spmd.P,
                dst=spmd.S(0),
            )
        ctx.save_for_backward(x_2d, weight_NK)
        ctx.weight_shape = weight.shape
        ctx.accumulate_into = weight if inplace_wgrad_accum else None
        ctx.group = group
        ctx.use_symm_mem = use_symm_mem
        ctx.x_shape = x_MK.shape
        ctx.bias_shape = None if bias is None else bias.shape
        leading_shape = (x_MK.shape[0] // group.size(), *x_MK.shape[1:-1])
        return y_shard_MN.view(*leading_shape, -1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_y: torch.Tensor):  # pyrefly: ignore[bad-override]
        x_MK, weight_NK = ctx.saved_tensors
        group = ctx.group
        grad_shard_MN = grad_y.flatten(0, -2).contiguous()
        grad_x = None
        if ctx.use_symm_mem:
            grad_MN, (grad_x,) = torch.ops.symm_mem.fused_all_gather_matmul(
                grad_shard_MN, [weight_NK], 0, group.group_name
            )
        else:
            grad_MN = spmd.all_gather(grad_shard_MN, group, src=spmd.S(0), dst=spmd.R)
            if ctx.needs_input_grad[0]:
                grad_x = grad_MN.mm(weight_NK)
        if grad_x is not None:
            grad_x = grad_x.view(ctx.x_shape)
        grad_weight = None
        if ctx.needs_input_grad[5]:
            grad_weight = linear_weight_grad(
                grad_MN, x_MK, ctx.weight_shape, ctx.accumulate_into
            )
        grad_bias = None
        if ctx.bias_shape is not None and ctx.needs_input_grad[4]:
            grad_bias = grad_MN.sum(0).view(ctx.bias_shape)
        return grad_x, None, None, None, grad_bias, grad_weight


__all__ = ["AllGatherMatmul", "MatmulReduceScatter", "uses_symm_mem"]
