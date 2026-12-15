# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Differentiable heterogeneous-boundary activation layout redistribution glue.

Purpose and Design Rationale
----------------------------
Automatically bridges adjacent execution units whose ``EdgeLayoutSpec`` specifies
distinct producer and consumer layouts (`src_layout != dst_layout`), such as a
`TensorParallel + SequenceParallel` Attention layer (`ShardSeq`) feeding a dense
`Replicated` layer or an `EpRouted` MoE block (`ShardSeq <-> Replicated`,
`ShardHidden <-> Replicated`, `ShardSeq <-> ShardHidden`).

Every transition is implemented as a strict ``torch.autograd.Function`` whose backward
executes the exact mathematical adjoint (`AllGather <-> ReduceScatter`, `Split <->
AllGather`, `AllToAll <-> AllToAll`), guaranteeing zero gradient discrepancy across
heterogeneous layer boundaries.

Academic Background and Formal Definitions
------------------------------------------
- **Adjoint Collective Duality**:
  - Forward `AllGather(dim)` <-> Backward `ReduceScatter(SUM, dim)`.
  - Forward `LocalSlice(dim)` <-> Backward `AllGather(dim)` (zero-padded or summed across shards).
  - Forward `AllToAll(scatter_d, gather_d)` <-> Backward `AllToAll(gather_d, scatter_d)`.

Public API Overview
-------------------
- ``all_gather_along_dim(tensor, dim, group)``: Differentiable AllGather (ReduceScatter bwd).
- ``slice_along_dim(tensor, dim, group)``: Differentiable local shard slice (AllGather bwd).
- ``build_edge_redistributor(src_layout, dst_layout, group)``: Construct a callable
  mapping a tensor from `src_layout` to `dst_layout` over `group`.

Example
-------
>>> from torchtitan.distributed.execution_plan.parallel.redistribute import (
...     build_edge_redistributor,
... )
>>> fn = build_edge_redistributor("Replicated", "Replicated", group=None)
>>> fn("x")
'x'

References
----------
- Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
  Deep Learning," OSDI 2022.
- Xu et al., "GSPMD: General and Scalable Parallelization for ML Computation Graphs,"
  arXiv:2105.04663, 2021.
"""

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.distributed.execution_plan.parallel.tp_cp import ulysses_all_to_all


class _DiffAllGather(torch.autograd.Function):
    """Forward AllGather along `dim`; backward ReduceScatter (SUM) along `dim`."""

    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        dim: int,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.dim = dim
        ctx.group = group
        world = dist.get_world_size(group=group)
        gathered = [torch.empty_like(tensor.contiguous()) for _ in range(world)]
        dist.all_gather(gathered, tensor.contiguous(), group=group)
        return torch.cat(gathered, dim=dim)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        world = dist.get_world_size(group=ctx.group)
        chunks = [c.contiguous() for c in torch.chunk(grad_out, world, dim=ctx.dim)]
        grad_in = torch.empty_like(chunks[0])
        dist.reduce_scatter(grad_in, chunks, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad_in, None, None


class _DiffSlice(torch.autograd.Function):
    """Forward local shard slice `S_r` along `dim`; backward exact adjoint `S_r^T` (zero-pad)."""

    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        dim: int,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ndim = tensor.ndim
        norm_dim = dim if dim >= 0 else ndim + dim
        world = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        ctx.dim = norm_dim
        ctx.full_shape = tuple(tensor.shape)
        ctx.world = world
        ctx.rank = rank
        return torch.chunk(tensor, world, dim=norm_dim)[rank].contiguous()

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        grad_in = torch.zeros(ctx.full_shape, dtype=grad_out.dtype, device=grad_out.device)
        chunk = grad_out.shape[ctx.dim]
        grad_in.narrow(ctx.dim, ctx.rank * chunk, chunk).copy_(grad_out)
        return grad_in, None, None


def all_gather_along_dim(
    tensor: torch.Tensor,
    *,
    dim: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Gather sharded `tensor` along `dim` with exact ReduceScatter backward."""
    return _DiffAllGather.apply(tensor, dim, group)


def slice_along_dim(
    tensor: torch.Tensor,
    *,
    dim: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Slice replicated `tensor` along `dim` with exact AllGather backward."""
    return _DiffSlice.apply(tensor, dim, group)


def build_edge_redistributor(
    src_layout: str,
    dst_layout: str,
    group: dist.ProcessGroup | None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a differentiable redistribution function converting `src_layout -> dst_layout`."""
    if src_layout == dst_layout or group is None:
        return lambda t: t

    if src_layout == "ShardSeq" and dst_layout == "Replicated":
        return lambda t: all_gather_along_dim(t, dim=1, group=group)
    if src_layout == "Replicated" and dst_layout == "ShardSeq":
        return lambda t: slice_along_dim(t, dim=1, group=group)
    if src_layout == "ShardHidden" and dst_layout == "Replicated":
        return lambda t: all_gather_along_dim(t, dim=-1, group=group)
    if src_layout == "Replicated" and dst_layout == "ShardHidden":
        return lambda t: slice_along_dim(t, dim=-1, group=group)
    if src_layout == "ShardSeq" and dst_layout == "ShardHidden":
        return lambda t: ulysses_all_to_all(t, scatter_dim=-1, gather_dim=1, cp_group=group)
    if src_layout == "ShardHidden" and dst_layout == "ShardSeq":
        return lambda t: ulysses_all_to_all(t, scatter_dim=1, gather_dim=-1, cp_group=group)
    if src_layout == "ShardBatch" and dst_layout == "Replicated":
        return lambda t: all_gather_along_dim(t, dim=0, group=group)
    if src_layout == "Replicated" and dst_layout == "ShardBatch":
        return lambda t: slice_along_dim(t, dim=0, group=group)
    if src_layout == "EpRouted" and dst_layout == "Replicated":
        return lambda t: t
    if src_layout == "Replicated" and dst_layout == "EpRouted":
        return lambda t: t

    raise ValueError(
        f"Unsupported heterogeneous layout transition {src_layout!r} -> {dst_layout!r}."
    )
