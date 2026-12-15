# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Async tensor-parallel projection modules and their functional kernels."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch_remat as remat

from torchtitan.distributed.spmd_types import current_spmd_mesh, spmd_dense_sp_enabled
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    reject_inplace_wgrad_accum,
)
from torchtitan.models.common.linear.linear import (
    ColumnParallelLinear,
    maybe_gather_tp_input,
    RowParallelLinear,
    SharedInputLinear,
)


logger = logging.getLogger(__name__)


_WARNED_NO_TP = False


def ensure_symm_mem_ops():
    """Import the symmetric-memory module and return it.

    ``torch.ops.symm_mem.*`` is registered as a side effect of this import, so
    anything reaching for those ops has to do it first.
    """
    import torch.distributed._symmetric_memory as symm_mem

    return symm_mem


class AsyncAllGatherLinear(torch.autograd.Function):
    """All-gather the sequence shard once, then apply one or more linears to it.

    Over ``R`` ranks, with ``M`` rows of sequence-major tokens:

        x_shard_m  [M / R, K]   this rank's slice of the sequence
        w_shard_n  [N / R, K]   weight sharded over its output features
        y_shard_n  [M, N / R]   full sequence, features still sharded
        x_shard_k  [M, K / R]   full sequence, features sharded; the slice of the
                                gathered x that forward saves for wgrad

        forward    y_shard_n  = all_gather(x_shard_m) [M, K] @ w_shard_n.T
        dgrad      dx_shard_m = reduce_scatter(dy_shard_n @ w_shard_n)
                                the dual of the forward gather
        wgrad      dw_shard_n = (all_gather(x_shard_k.T) [K, M] @ dy_shard_n).T
                                see below
        dbias         [N / R]  = dy_shard_n.sum(0), already complete because
                                dy_shard_n holds the full sequence

    With several weights ``w_i`` (projections sharing one input, see
    ``gather_and_project``), forward runs one gather for all of them, dgrad is
    one ``reduce_scatter(cat_i(dy_i) @ cat_i(w_i))``, and wgrad gathers
    ``x_shard_k`` once for every ``dy_i``. A weight may also be replicated over
    TP (e.g. a low-rank down projection); the local math is the same. ``bias``
    is only supported with a single weight.

    Saving the gathered ``x`` for wgrad would cost ``R`` times the activation
    memory, so forward saves ``x_shard_k`` instead -- the same number of elements
    the input already had -- and backward re-gathers it along K.

    Why backward transposes it first. wgrad needs ``x`` gathered along K, i.e.
    ``[K, M]`` from a local ``[M, K / R]``. ``fused_all_gather_matmul`` can only
    gather dim 0 of its input (``gather_dim=0`` is the sole case with a fused
    schedule; see ``_fused_all_gather_matmul_impl``, which moves any other
    gather_dim to the front and flattens, i.e. copies). In ``x_shard_k`` the
    sharded axis K is dim 1, so gathering it directly would take that copy path.
    Transposing to ``[K / R, M]`` puts K on dim 0, so the same gather runs on the
    fused path with no pre-copy -- and ``[K, M]`` is the orientation wgrad wants
    anyway.
    """

    @staticmethod
    def spmd_typecheck(
        *,
        x_shard_m: torch.Tensor,
        bias_shard_n: torch.Tensor | None,
        group: dist.ProcessGroup,
        w_shard_ns: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor | spmd.rules.NdimWithSpmdType, ...]:
        """SPMD type: all_gather(x) @ w_i.T (+ bias) for each weight."""
        x_full = spmd.rules.all_gather(x_shard_m, group, src=spmd.S(0), dst=spmd.R)
        outputs = [
            spmd.rules.einsum("...k,nk->...n", x_full, w, linear_in=(0, 1))
            for w in w_shard_ns
        ]
        if bias_shard_n is not None:
            outputs[0] = spmd.rules.einsum(
                "...n,n->...n", outputs[0], bias_shard_n, linear_in=((0, 1),)
            )
        return tuple(outputs)

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_shard_m: torch.Tensor,
        bias_shard_n: torch.Tensor | None,
        group: dist.ProcessGroup,
        group_name: str,
        *w_shard_ns: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        assert bias_shard_n is None or len(w_shard_ns) == 1
        ensure_symm_mem_ops()
        if not x_shard_m.is_contiguous():
            x_shard_m = x_shard_m.contiguous()

        x_full, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            x_shard_m,
            [w_shard_n.T for w_shard_n in w_shard_ns],
            0,
            group_name,
        )
        if bias_shard_n is not None:
            outputs[0] = outputs[0] + bias_shard_n

        rank = group.rank()
        world_size = group.size()
        # Keep only a K-shard of the gathered x for wgrad: same memory as the
        # input, and backward all-gathers it back along K.
        x_shard_k = torch.chunk(x_full, world_size, dim=1)[rank].contiguous()

        ctx.save_for_backward(x_shard_k, *w_shard_ns)
        ctx.group_name = group_name
        ctx.has_bias = bias_shard_n is not None
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_y_shard_ns: torch.Tensor):
        x_shard_k, *w_shard_ns = ctx.saved_tensors
        # Autograd materializes a zero gradient for an output that does not
        # reach the loss, so every grad_y is a tensor.
        grad_ys = [grad_y.contiguous() for grad_y in grad_y_shard_ns]

        # One reduce-scatter for the input gradient of every projection.
        grad_y_cat = grad_ys[0] if len(grad_ys) == 1 else torch.cat(grad_ys, dim=1)
        w_cat = w_shard_ns[0] if len(w_shard_ns) == 1 else torch.cat(w_shard_ns)
        grad_x_shard_m = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            grad_y_cat,
            w_cat,
            "sum",
            0,
            ctx.group_name,
        )

        # Gather X_k.T along K once for every weight gradient. Keep return_A
        # enabled: disabling it may select a schedule that reserves the full
        # gathered buffer and uses substantially more symmetric memory for
        # this shape.
        _, grad_w_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            x_shard_k.T.contiguous(),
            grad_ys,
            0,
            ctx.group_name,
        )
        grad_ws = [grad_w.T.contiguous() for grad_w in grad_w_outputs]
        grad_bias = grad_ys[0].sum(dim=0) if ctx.has_bias else None
        return grad_x_shard_m, grad_bias, None, None, *grad_ws


class AsyncLinearReduceScatter(torch.autograd.Function):
    """Apply a row-parallel linear, then reduce-scatter over the sequence.

    Over ``R`` ranks:

        x_shard_k  [M, K / R]   full sequence, features sharded
        w_shard_k  [N, K / R]   weight sharded over its input features
        y_shard_m  [M / R, N]   sequence sharded again, features complete

        forward    y_shard_m  = reduce_scatter(x_shard_k @ w_shard_k.T)
        dgrad      dx_shard_k = all_gather(dy_shard_m) @ w_shard_k
        wgrad      dw_shard_k = all_gather(dy_shard_m).T @ x_shard_k
        dbias         [N]      = all_reduce(dy_shard_m.sum(0))
    """

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor,
        *,
        x_shard_k: torch.Tensor,
        w_shard_k: torch.Tensor,
        bias: torch.Tensor | None,
        group: dist.ProcessGroup,
    ) -> None:
        """SPMD type: x S(1)@TP, w S(1)@TP, bias I@TP -> y S(0)@TP."""
        spmd.assert_type(x_shard_k, {group: spmd.S(1)})
        # Torch stores weight as [N, K], so row-parallel input-feature sharding
        # is dimension 1 of the stored weight.
        spmd.assert_type(w_shard_k, {group: spmd.S(1)})
        if bias is not None:
            spmd.assert_type(bias, {group: spmd.I})
        spmd.assert_local_type_like(
            result,
            x_shard_k,
            {group: spmd.S(0)},  # pyrefly: ignore [bad-argument-type]
        )

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x_shard_k: torch.Tensor,
        w_shard_k: torch.Tensor,
        bias: torch.Tensor | None,
        group: dist.ProcessGroup,
        group_name: str,
    ) -> torch.Tensor:
        ensure_symm_mem_ops()
        if not x_shard_k.is_contiguous():
            x_shard_k = x_shard_k.contiguous()

        y_shard_m = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x_shard_k,
            w_shard_k.T,
            "sum",
            0,
            group_name,
        )
        if bias is not None:
            y_shard_m = y_shard_m + bias

        ctx.save_for_backward(x_shard_k, w_shard_k)
        ctx.group = group
        ctx.group_name = group_name
        ctx.has_bias = bias is not None
        return y_shard_m

    @staticmethod
    def backward(ctx, grad_y_shard_m: torch.Tensor):  # pyrefly: ignore[bad-override]
        x_shard_k, w_shard_k = ctx.saved_tensors
        if not grad_y_shard_m.is_contiguous():
            grad_y_shard_m = grad_y_shard_m.contiguous()

        grad_y, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            grad_y_shard_m,
            [w_shard_k],
            0,
            ctx.group_name,
        )
        grad_x_shard_k = outputs[0]

        # Wgrad sums over all token dimensions, so fold any leading batch
        # dimensions before the matrix multiplication.
        grad_y_2d = grad_y.flatten(0, -2)
        x_2d = x_shard_k.flatten(0, -2)
        grad_w_shard_k = torch.mm(grad_y_2d.T, x_2d, out_dtype=torch.float32)
        if grad_w_shard_k.dtype != w_shard_k.dtype:
            grad_w_shard_k = grad_w_shard_k.to(dtype=w_shard_k.dtype)

        grad_bias = None
        if ctx.has_bias:
            reduce_dims = tuple(range(grad_y_shard_m.ndim - 1))
            grad_bias = grad_y_shard_m.sum(dim=reduce_dims)
            dist.all_reduce(grad_bias, group=ctx.group)

        return grad_x_shard_k, grad_w_shard_k, grad_bias, None, None


def _warn_once_no_tp_overlap() -> None:
    """Warn when async TP was selected but no multi-rank TP group is active."""
    global _WARNED_NO_TP
    if not _WARNED_NO_TP:
        _WARNED_NO_TP = True
        logger.warning(
            "Async tensor parallelism was selected but tensor parallelism is not "
            "active; running the synchronous linear implementation."
        )


def _tp_group_from_context() -> dist.ProcessGroup | None:
    """The TP process group from the current spmd_types mesh context, or None.

    Resolved per forward rather than captured at parallelize time. The mesh
    context is entered around each training forward/backward, so it is
    unavailable during ``__init__`` and ``parallelize`` -- and reading it here
    means these modules need no ``parallelize`` override and hold no group state.

    None means "run the stock projection": either no mesh context or TP is degree
    1, in which case there is no collective to fuse.
    """
    mesh = current_spmd_mesh()
    if mesh is None or "tp" not in (mesh.mesh_dim_names or ()):
        return None
    tp_group = mesh.get_group("tp")
    return tp_group if tp_group.size() > 1 else None


class AsyncColumnParallelLinear(ColumnParallelLinear):
    """Overlap an input all-gather with a column-parallel GEMM."""

    @dataclass(kw_only=True, slots=True)
    class Config(ColumnParallelLinear.Config):
        inplace_wgrad_accum: bool = False

        def __post_init__(self) -> None:
            reject_inplace_wgrad_accum(
                self, "the fused all-gather matmul computes its own WGRAD"
            )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if type(self) is not AsyncColumnParallelLinear:
            raise RuntimeError(
                "AsyncColumnParallelLinear does not support converted linear modules"
            )
        tp_group = _tp_group_from_context()
        if tp_group is None:
            _warn_once_no_tp_overlap()
            return super().forward(input)
        if not spmd_dense_sp_enabled():
            # Without sequence parallelism (e.g. inside a vision encoder, see
            # disable_dense_sp) there is no sequence collective to overlap.
            return super().forward(input)

        weight, bias = self.weight, self.bias
        weight_NK, bias_N = self._flatten_weight_and_bias(weight, bias)
        # The fused all-gather matmul already saves only a sequence shard of the
        # gathered input, so it is one region under the linear policy.
        (output,) = remat.region(
            AsyncAllGatherLinear.apply,
            self.remat_region_name("linear"),
            recompute=self.remat_should_recompute("linear"),
        )(
            input,
            bias_N,
            tp_group,
            tp_group.group_name,
            weight_NK,
        )
        return self._unflatten_output(output, weight)


class AsyncRowParallelLinear(RowParallelLinear):
    """Overlap a row-parallel GEMM with its output reduce-scatter."""

    @dataclass(kw_only=True, slots=True)
    class Config(RowParallelLinear.Config):
        inplace_wgrad_accum: bool = False

        def __post_init__(self) -> None:
            reject_inplace_wgrad_accum(
                self, "the fused matmul reduce-scatter computes its own WGRAD"
            )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if type(self) is not AsyncRowParallelLinear:
            raise RuntimeError(
                "AsyncRowParallelLinear does not support converted linear modules"
            )
        tp_group = _tp_group_from_context()
        if tp_group is None:
            _warn_once_no_tp_overlap()
            return super().forward(input)
        if not spmd_dense_sp_enabled():
            # Without sequence parallelism (e.g. inside a vision encoder, see
            # disable_dense_sp) there is no sequence collective to overlap.
            return super().forward(input)

        weight, bias = self.weight, self.bias
        weight_NK, bias_N = self._flatten_weight_and_bias(weight, bias)
        # The fused matmul reduce-scatter is one region under the linear policy.
        output = remat.region(
            AsyncLinearReduceScatter.apply,
            self.remat_region_name("linear"),
            recompute=self.remat_should_recompute("linear"),
        )(
            input,
            weight_NK,
            bias_N,
            tp_group,
            tp_group.group_name,
        )
        return self._unflatten_output(output, weight)


class AsyncSharedInputLinear(SharedInputLinear):
    """``SharedInputLinear`` under async TP: ``gather_and_project`` runs the
    owner's projections as one ``AsyncAllGatherLinear``. Called directly, it
    is a plain ``Linear`` on an already gathered input."""

    @dataclass(kw_only=True, slots=True)
    class Config(SharedInputLinear.Config):
        inplace_wgrad_accum: bool = False

        def __post_init__(self) -> None:
            reject_inplace_wgrad_accum(
                self, "the fused all-gather matmul computes its own WGRAD"
            )


def gather_and_project(
    x: torch.Tensor,
    *,
    owner: Module,
    projections: Sequence[SharedInputLinear],
) -> tuple[torch.Tensor, ...]:
    """Gather a TP input once and apply the ``SharedInputLinear`` projections
    that share it (KDA, GDN, MLA, ...).

    Under async TP with sequence parallelism, where every projection is an
    ``AsyncSharedInputLinear``, this is one ``AsyncAllGatherLinear`` for all of
    them, the remat region ``<owner fqn>.input_projections``. Otherwise it is
    ``maybe_gather_tp_input`` (region ``<owner fqn>.tp_gather``) followed by
    each projection's own ``<projection fqn>.linear`` region.
    """
    for projection in projections:
        if not isinstance(projection, SharedInputLinear):
            raise ValueError(
                f"gather_and_project({type(owner).__qualname__}) got a "
                f"{type(projection).__qualname__}; build projections that share "
                "a gathered input with SharedInputLinear.Config."
            )
    fused = [type(projection) is AsyncSharedInputLinear for projection in projections]
    if not any(fused):
        x = maybe_gather_tp_input(owner, x)
        return tuple(projection(x) for projection in projections)
    if not all(fused):
        raise ValueError(
            f"gather_and_project({type(owner).__qualname__}) got "
            f"{[type(p).__qualname__ for p in projections]}: async TP converts "
            "only exact SharedInputLinear, so a subclass among them keeps the "
            "others from sharing one fused gather."
        )

    tp_group = _tp_group_from_context()
    if tp_group is None:
        return tuple(projection(x) for projection in projections)
    if not spmd_dense_sp_enabled():
        # No sequence collective to overlap (e.g. inside a vision encoder, see
        # disable_dense_sp); the input still converts to Replicate, whose
        # backward all-reduces.
        x = maybe_gather_tp_input(owner, x)
        return tuple(projection(x) for projection in projections)

    # Read each parameter once: a data parallel parametrization (SimpleFSDP)
    # all-gathers on every read.
    params = [(projection.weight, projection.bias) for projection in projections]
    if len(params) > 1 and any(bias is not None for _, bias in params):
        raise ValueError(
            "gather_and_project supports a bias on a single projection only."
        )
    # A local the closure captures, so the type checker keeps it non-None.
    group = tp_group

    def project(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        flat = [
            projection._flatten_weight_and_bias(weight, bias)
            for projection, (weight, bias) in zip(projections, params, strict=True)
        ]
        return AsyncAllGatherLinear.apply(
            x,
            flat[0][1],
            group,
            group.group_name,
            *(weight_NK for weight_NK, _ in flat),
        )

    outputs = remat.region(
        project,
        owner.remat_region_name("input_projections"),
        recompute=owner.remat_should_recompute("input_projections"),
    )(x)
    return tuple(
        projection._unflatten_output(output, weight)
        for projection, output, (weight, _) in zip(
            projections, outputs, params, strict=True
        )
    )


__all__ = [
    "AsyncAllGatherLinear",
    "AsyncColumnParallelLinear",
    "AsyncLinearReduceScatter",
    "AsyncRowParallelLinear",
    "AsyncSharedInputLinear",
    "gather_and_project",
]
