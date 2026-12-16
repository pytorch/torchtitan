# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Differentiable activation layout redistribution primitives (`AllGather`, `Slice`, `AllToAll`).

Purpose and Design Rationale
----------------------------
Provides pure-PyTorch differentiable collective redistribution primitives bridging
heterogeneous execution-unit boundaries (`EdgeLayoutSpec`: `src_layout != dst_layout`)
such as `ShardSeq <-> Replicated`, `ShardHidden <-> Replicated`, and
`ShardSeq <-> ShardHidden`.

Kept as a leaf runtime module depending solely on `torch` and `torch.distributed` so
both `runtime/materialize.py` and `parallel/` adapters consume it cleanly without
circular package imports.

Academic Background and Formal Definitions
------------------------------------------
- **Adjoint Collective Duality**:
  - Forward `AllGather(dim)` <-> Backward `ReduceScatter(SUM, dim)`.
  - Forward `LocalSlice(dim)` <-> Backward zero-padded adjoint `S_r^T`.
  - Forward `AllToAll(scatter_d, gather_d)` <-> Backward `AllToAll(gather_d, scatter_d)`.

Public API Overview
-------------------
- ``ulysses_all_to_all(tensor, scatter_dim, gather_dim, cp_group)``: Differentiable
  All-to-All switching `gather_dim` and `scatter_dim`.
- ``all_gather_along_dim(tensor, dim, group)``: Differentiable AllGather (ReduceScatter bwd).
- ``slice_along_dim(tensor, dim, group)``: Differentiable local shard slice.
- ``build_edge_redistributor(src_layout, dst_layout, group)``: Construct a callable
  mapping a tensor from `src_layout` to `dst_layout` over `group`.

References
----------
- Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
  Deep Learning," OSDI 2022.
- Xu et al., "GSPMD: General and Scalable Parallelization for ML Computation Graphs,"
  arXiv:2105.04663, 2021.
- Jacobs et al., "DeepSpeed Ulysses: System Optimizations for Enabling Training of
  Extreme Long Sequence Transformer Models," arXiv:2309.14509, 2023.
"""

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist


class _UlyssesAllToAll(torch.autograd.Function):
    """Differentiable DeepSpeed-Ulysses All-to-All switching `scatter_dim` and `gather_dim`."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        scatter_dim: int,
        gather_dim: int,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        ctx.group = group
        world = dist.get_world_size(group=group)
        chunks = [c.contiguous() for c in torch.chunk(inp, world, dim=scatter_dim)]
        recv = [torch.empty_like(chunks[0]) for _ in range(world)]
        dist.all_to_all(recv, chunks, group=group)
        return torch.cat(recv, dim=gather_dim)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        world = dist.get_world_size(group=ctx.group)
        chunks = [c.contiguous() for c in torch.chunk(grad_out, world, dim=ctx.gather_dim)]
        recv = [torch.empty_like(chunks[0]) for _ in range(world)]
        dist.all_to_all(recv, chunks, group=ctx.group)
        return torch.cat(recv, dim=ctx.scatter_dim), None, None, None


def ulysses_all_to_all(
    tensor: torch.Tensor,
    *,
    scatter_dim: int,
    gather_dim: int,
    cp_group: dist.ProcessGroup,
) -> torch.Tensor:
    """Switch sharding axis from `gather_dim` to `scatter_dim` via differentiable All-to-All."""
    return _UlyssesAllToAll.apply(tensor, scatter_dim, gather_dim, cp_group)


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
    """Slice replicated `tensor` along `dim` with exact zero-padded adjoint backward."""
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
