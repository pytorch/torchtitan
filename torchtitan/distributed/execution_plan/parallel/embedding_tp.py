# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""General Row-Sharded Sparse / Large Embedding Table Parallelism (Engram / N-gram / DLRM).

Purpose and Design Rationale
----------------------------
Large sparse lookup tables (such as 20B+ N-gram / Engram tables or multi-billion-row
embedding tables) cannot be AllGathered under ZeRO-3 without catastrophic HBM and
interconnect overhead. This module provides a general, Open-Closed ``ParallelAdapter``
and static-shape PyTorch custom operators for owner-routed row-sharded lookup tables:

1. **Row-Sharded Ownership (Zero AllGather)**: Shards ``[num_rows, dim]`` evenly across
   the table-parallel group so each rank stores only ``ceil(num_rows / P)`` rows along
   with its local optimizer states.
2. **Unique-ID Deduplication Before All-to-All**: Deduplicates repeated token/n-gram IDs
   on each rank via ``torch.unique(..., return_inverse=True)`` before exchanging queries
   across ranks, cutting Zipfian n-gram All-to-All bandwidth by 2x-4x and reducing
   backward scatter atomic contention.
3. **Static-Shape Custom Ops for AOTAutograd**: Exposes
   ``torchtitan_ep::sparse_table_lookup`` with ``register_fake`` and
   ``register_autograd`` so ``FakeTensorMode`` and ``aot_export_joint_simple`` trace
   arbitrary Engram / N-gram models without graph breaks or data-dependent shape errors.
4. **Logical FQN Preservation**: Wraps or shards the module in place while keeping the
   ``weight`` ``nn.Parameter`` attribute intact for optimizer registration and DCP.

Public API Overview
-------------------
- ``SparseTableContext`` / ``SparseTableRegistry`` / ``get_sparse_table_registry``
- ``row_shard_range(num_rows, world_size, rank)``
- ``ShardedSparseTable``: Drop-in row-sharded wrapper for ``nn.Embedding`` or custom
  2D lookup tables (e.g. ``NgramTable`` / ``EngramTable``).
- ``EmbeddingTableParallelAdapter``: Open-Closed ``ParallelAdapter`` automatically
  row-sharding any ``ComponentRole.SPARSE_TABLE`` module.
"""

from dataclasses import dataclass
import threading
from typing import Any
import weakref

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.annotations import (
    ComponentRole,
    build_default_component_registry,
)
from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
from torchtitan.distributed.execution_plan.runtime.materialize import (
    DeviceMeshCache,
    has_meta_tensors,
)


def row_shard_range(num_rows: int, world_size: int, rank: int) -> tuple[int, int]:
    """Return ``(start, end)`` row interval owned by ``rank`` under ceil chunking."""
    if world_size <= 1:
        return 0, int(num_rows)
    chunk = (int(num_rows) + int(world_size) - 1) // int(world_size)
    start = min(int(rank) * chunk, int(num_rows))
    end = min((int(rank) + 1) * chunk, int(num_rows))
    return start, end


@dataclass(frozen=True, slots=True)
class SparseTableContext:
    """Immutable metadata binding a custom-op context ID to its distributed table group."""

    ctx_id: int
    total_rows: int
    embedding_dim: int
    table_group: dist.ProcessGroup | None
    dedup_ids: bool = True
    padding_idx: int | None = None
    grad_scale: float = 1.0


class SparseTableRegistry:
    """Thread-safe registry mapping ``ctx_id`` to ``SparseTableContext``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._contexts: dict[int, SparseTableContext] = {}
        self._saved_stacks: dict[int, list[dict[str, Any]]] = {}

    def push_saved(self, ctx_id: int, saved: dict[str, Any]) -> None:
        with self._lock:
            self._saved_stacks.setdefault(int(ctx_id), []).append(saved)

    def pop_saved(self, ctx_id: int) -> dict[str, Any] | None:
        with self._lock:
            stk = self._saved_stacks.get(int(ctx_id))
            if stk:
                return stk.pop()
            return None

    def register(
        self,
        *,
        owner: Any,
        total_rows: int,
        embedding_dim: int,
        table_group: dist.ProcessGroup | None,
        dedup_ids: bool = True,
        padding_idx: int | None = None,
        grad_scale: float = 1.0,
    ) -> int:
        with self._lock:
            cid = self._next_id
            self._next_id += 1
            self._contexts[cid] = SparseTableContext(
                ctx_id=cid,
                total_rows=int(total_rows),
                embedding_dim=int(embedding_dim),
                table_group=table_group,
                dedup_ids=bool(dedup_ids),
                padding_idx=padding_idx,
                grad_scale=float(grad_scale),
            )

        def _cleanup(ctx_id: int = cid) -> None:
            with self._lock:
                self._contexts.pop(ctx_id, None)
                self._saved_stacks.pop(ctx_id, None)

        weakref.finalize(owner, _cleanup)
        return cid

    def get(self, ctx_id: int) -> SparseTableContext:
        ctx = self._contexts.get(ctx_id)
        if ctx is None:
            raise KeyError(f"Unknown sparse table ctx_id={ctx_id}.")
        return ctx


_SPARSE_TABLE_REGISTRY = SparseTableRegistry()


def get_sparse_table_registry() -> SparseTableRegistry:
    """Return the process-global ``SparseTableRegistry``."""
    return _SPARSE_TABLE_REGISTRY


def _owner_routed_lookup_fwd(
    weight: torch.Tensor,
    ids: torch.Tensor,
    ctx: SparseTableContext,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, Any]]:
    orig_shape = ids.shape
    flat_ids = ids.reshape(-1).long()
    group = ctx.table_group
    world_size = dist.get_world_size(group=group) if group is not None else 1

    if world_size <= 1 or group is None:
        out = weight.index_select(0, flat_ids).to(dtype=out_dtype)
        if ctx.padding_idx is not None:
            out = out.masked_fill((flat_ids == ctx.padding_idx).unsqueeze(-1), 0)
        return out.reshape(*orig_shape, weight.shape[1]), {
            "distributed": False,
            "flat_ids": flat_ids,
        }

    rank = dist.get_rank(group=group)
    start, _ = row_shard_range(ctx.total_rows, world_size, rank)
    chunk = (ctx.total_rows + world_size - 1) // world_size

    if ctx.dedup_ids and flat_ids.numel() > 0:
        query_ids, inv_unique = torch.unique(flat_ids, sorted=False, return_inverse=True)
    else:
        query_ids = flat_ids
        inv_unique = None

    owners = torch.div(query_ids, chunk, rounding_mode="floor").clamp(0, world_size - 1)
    order = torch.argsort(owners, stable=True)
    sorted_ids = query_ids.index_select(0, order).contiguous()

    send_counts = torch.bincount(owners, minlength=world_size)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    counts_cpu = torch.stack((send_counts, recv_counts)).cpu().tolist()
    send_splits: list[int] = [int(v) for v in counts_cpu[0]]
    recv_splits: list[int] = [int(v) for v in counts_cpu[1]]

    recv_ids = sorted_ids.new_empty(sum(recv_splits))
    dist.all_to_all_single(recv_ids, sorted_ids, recv_splits, send_splits, group=group)

    local_ids = (recv_ids - start).clamp(0, max(0, weight.shape[0] - 1))
    served = weight.index_select(0, local_ids).to(dtype=out_dtype).contiguous()
    returned = served.new_empty((sorted_ids.numel(), weight.shape[1]))
    dist.all_to_all_single(returned, served, send_splits, recv_splits, group=group)

    unsorted = torch.empty_like(returned)
    unsorted.index_copy_(0, order, returned)

    if inv_unique is not None:
        out_flat = unsorted.index_select(0, inv_unique)
    else:
        out_flat = unsorted

    if ctx.padding_idx is not None:
        out_flat = out_flat.masked_fill((flat_ids == ctx.padding_idx).unsqueeze(-1), 0)

    saved = {
        "distributed": True,
        "order": order,
        "local_ids": local_ids,
        "inv_unique": inv_unique,
        "num_unique": int(query_ids.numel()),
        "send_splits": send_splits,
        "recv_splits": recv_splits,
        "group": group,
        "grad_scale": float(ctx.grad_scale),
    }
    return out_flat.reshape(*orig_shape, weight.shape[1]), saved


def _owner_routed_lookup_bwd(
    grad_out: torch.Tensor,
    weight_shape: tuple[int, int],
    weight_dtype: torch.dtype,
    saved: dict[str, Any],
    padding_idx: int | None,
) -> torch.Tensor:
    dim = int(weight_shape[1])
    grad_flat = grad_out.reshape(-1, dim)
    if not saved["distributed"]:
        flat_ids = saved["flat_ids"]
        grad_w = torch.zeros(weight_shape, dtype=weight_dtype, device=grad_flat.device)
        if flat_ids.numel() > 0:
            grad_w.index_add_(0, flat_ids, grad_flat.to(dtype=weight_dtype))
        if padding_idx is not None and 0 <= padding_idx < weight_shape[0]:
            grad_w[padding_idx].zero_()
        return grad_w

    inv_unique = saved["inv_unique"]
    if inv_unique is not None:
        num_unique = int(saved["num_unique"])
        grad_unique = torch.zeros(
            (num_unique, dim),
            dtype=grad_flat.dtype,
            device=grad_flat.device,
        )
        if grad_flat.numel() > 0:
            grad_unique.index_add_(0, inv_unique, grad_flat)
    else:
        grad_unique = grad_flat

    order = saved["order"]
    ordered_grad = grad_unique.index_select(0, order).contiguous()
    local_ids = saved["local_ids"]
    recv_grad = ordered_grad.new_empty((local_ids.numel(), dim))
    dist.all_to_all_single(
        recv_grad,
        ordered_grad,
        saved["recv_splits"],
        saved["send_splits"],
        group=saved["group"],
    )

    grad_w = torch.zeros(weight_shape, dtype=weight_dtype, device=grad_flat.device)
    if local_ids.numel() > 0:
        grad_w.index_add_(0, local_ids, recv_grad.to(dtype=weight_dtype))
    grad_scale = float(saved.get("grad_scale", 1.0))
    if grad_scale != 1.0:
        grad_w.mul_(grad_scale)
    return grad_w


class _SparseTableLookupFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        weight: torch.Tensor,
        ids: torch.Tensor,
        ctx_id: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        table_ctx = _SPARSE_TABLE_REGISTRY.get(ctx_id)
        out, saved = _owner_routed_lookup_fwd(weight, ids, table_ctx, out_dtype)
        ctx.weight_shape = (int(weight.shape[0]), int(weight.shape[1]))
        ctx.weight_dtype = weight.dtype
        ctx.padding_idx = table_ctx.padding_idx
        ctx.saved_meta = saved
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        grad_w = _owner_routed_lookup_bwd(
            grad_out,
            ctx.weight_shape,
            ctx.weight_dtype,
            ctx.saved_meta,
            ctx.padding_idx,
        )
        return grad_w, None, None, None


@torch.library.custom_op("torchtitan_ep::sparse_table_lookup", mutates_args=())
def _sparse_table_lookup_op(
    weight: torch.Tensor,
    ids: torch.Tensor,
    ctx_id: int,
    out_dtype_code: int,
) -> torch.Tensor:
    table_ctx = _SPARSE_TABLE_REGISTRY.get(int(ctx_id))
    out_dtype = (
        torch.bfloat16
        if out_dtype_code == 1
        else (torch.float16 if out_dtype_code == 2 else torch.float32)
    )
    out, saved = _owner_routed_lookup_fwd(weight, ids, table_ctx, out_dtype)
    if weight.requires_grad and not weight.is_meta:
        _SPARSE_TABLE_REGISTRY.push_saved(int(ctx_id), saved)
    return out


@_sparse_table_lookup_op.register_fake
def _sparse_table_lookup_fake(
    weight: torch.Tensor,
    ids: torch.Tensor,
    ctx_id: int,
    out_dtype_code: int,
) -> torch.Tensor:
    del ctx_id
    out_dtype = (
        torch.bfloat16
        if out_dtype_code == 1
        else (torch.float16 if out_dtype_code == 2 else torch.float32)
    )
    return weight.new_empty((*ids.shape, int(weight.shape[1])), dtype=out_dtype)


@torch.library.custom_op("torchtitan_ep::sparse_table_lookup_bwd", mutates_args=())
def _sparse_table_lookup_bwd_op(
    grad_out: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    ctx_id: int,
) -> torch.Tensor:
    table_ctx = _SPARSE_TABLE_REGISTRY.get(int(ctx_id))
    saved = _SPARSE_TABLE_REGISTRY.pop_saved(int(ctx_id))
    if saved is None:
        _, saved = _owner_routed_lookup_fwd(weight, ids, table_ctx, grad_out.dtype)
    return _owner_routed_lookup_bwd(
        grad_out,
        (int(weight.shape[0]), int(weight.shape[1])),
        weight.dtype,
        saved,
        table_ctx.padding_idx,
    )


@_sparse_table_lookup_bwd_op.register_fake
def _sparse_table_lookup_bwd_fake(
    grad_out: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    ctx_id: int,
) -> torch.Tensor:
    del grad_out, ids, ctx_id
    return torch.empty_like(weight)


def _sparse_table_setup_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: torch.Tensor,
) -> None:
    del output
    weight, ids, ctx_id, _ = inputs
    ctx.save_for_backward(weight, ids)
    ctx.ctx_id = int(ctx_id)


def _sparse_table_autograd_backward(
    ctx: Any,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, None, None, None]:
    weight, ids = ctx.saved_tensors
    grad_w = torch.ops.torchtitan_ep.sparse_table_lookup_bwd(
        grad_out,
        weight,
        ids,
        int(ctx.ctx_id),
    )
    return grad_w, None, None, None


_sparse_table_lookup_op.register_autograd(
    _sparse_table_autograd_backward,
    setup_context=_sparse_table_setup_context,
)


def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    return 0


class ShardedSparseTable(nn.Module):
    """Row-sharded sparse lookup table with unique-ID deduplication and owner-routed All-to-All.

    Preserves the ``weight`` ``nn.Parameter`` attribute so optimizer registration and DCP
    checkpoints work seamlessly without FSDP/ZeRO AllGather.
    """

    _ep_sparse_table_sharded: bool = True

    def __init__(
        self,
        total_rows: int,
        embedding_dim: int,
        *,
        table_group: dist.ProcessGroup | None,
        local_weight: nn.Parameter,
        dedup_ids: bool = True,
        padding_idx: int | None = None,
        grad_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.total_rows = int(total_rows)
        self.num_embeddings = int(total_rows)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.dedup_ids = bool(dedup_ids)
        self.grad_scale = float(grad_scale)
        self.weight = local_weight
        self._table_group = table_group
        self._ctx_id = _SPARSE_TABLE_REGISTRY.register(
            owner=self,
            total_rows=self.total_rows,
            embedding_dim=self.embedding_dim,
            table_group=table_group,
            dedup_ids=self.dedup_ids,
            padding_idx=padding_idx,
            grad_scale=self.grad_scale,
        )

    @classmethod
    def from_module(
        cls,
        orig: nn.Module,
        *,
        table_group: dist.ProcessGroup | None,
        device: torch.device,
        dedup_ids: bool = True,
        seed: int = 1234,
        init_std: float = 0.02,
        grad_scale: float = 1.0,
    ) -> "ShardedSparseTable":
        orig_w = getattr(orig, "weight")
        total_rows = int(orig_w.shape[0])
        embedding_dim = int(orig_w.shape[1])
        dtype = orig_w.dtype
        requires_grad = bool(orig_w.requires_grad)
        padding_idx = getattr(orig, "padding_idx", None)

        world_size = dist.get_world_size(group=table_group) if table_group is not None else 1
        rank = dist.get_rank(group=table_group) if table_group is not None else 0
        start, end = row_shard_range(total_rows, world_size, rank)
        local_rows = max(0, end - start)

        if has_meta_tensors(orig) or orig_w.is_meta:
            buf = torch.empty((local_rows, embedding_dim), dtype=dtype, device=device)
            gen = torch.Generator(device=device if device.type == "cuda" else "cpu")
            gen.manual_seed(int(seed) + int(rank))
            with torch.no_grad():
                buf.normal_(mean=0.0, std=float(init_std), generator=gen)
            local_param = nn.Parameter(buf, requires_grad=requires_grad)
        else:
            local_slice = orig_w.detach()[start:end].to(device=device, dtype=dtype).contiguous()
            local_param = nn.Parameter(local_slice, requires_grad=requires_grad)

        return cls(
            total_rows=total_rows,
            embedding_dim=embedding_dim,
            table_group=table_group,
            local_weight=local_param,
            dedup_ids=dedup_ids,
            padding_idx=padding_idx,
            grad_scale=grad_scale,
        )

    def forward(
        self,
        ids: torch.Tensor,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        out_dtype = dtype if dtype is not None else self.weight.dtype
        if (
            self.weight.is_meta
            or ids.is_meta
            or torch.compiler.is_compiling()
            or not torch.is_grad_enabled()
        ):
            return torch.ops.torchtitan_ep.sparse_table_lookup(
                self.weight,
                ids,
                self._ctx_id,
                _dtype_to_code(out_dtype),
            )
        return _SparseTableLookupFn.apply(self.weight, ids, self._ctx_id, out_dtype)


class EmbeddingTableParallelAdapter:
    """Open-Closed ``ParallelAdapter`` row-sharding giant ``SPARSE_TABLE`` modules."""

    name: str = "embedding_table_parallel"

    def __init__(
        self,
        *,
        min_table_params: int = 1_000_000_000,
        dedup_ids: bool = True,
    ) -> None:
        self.min_table_params = int(min_table_params)
        self.dedup_ids = bool(dedup_ids)
        self._comp_registry = build_default_component_registry()

    def can_handle(self, parallel: BlockParallelSpec) -> bool:
        return parallel.total_group_size() > 1

    def _is_sparse_table_module(self, fqn: str, mod: nn.Module) -> bool:
        if isinstance(mod, ShardedSparseTable):
            return False
        spec = self._comp_registry.resolve(fqn, mod)
        if spec is not None and spec.role == ComponentRole.SPARSE_TABLE:
            return True
        weight = getattr(mod, "weight", None)
        if (
            isinstance(weight, nn.Parameter)
            and weight.ndim == 2
            and int(weight.numel()) >= self.min_table_params
            and (isinstance(mod, nn.Embedding) or hasattr(mod, "total_rows"))
        ):
            return True
        return False

    def apply(
        self,
        *,
        fqn: str,
        module: nn.Module,
        devices: list[int],
        parallel: BlockParallelSpec,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
    ) -> None:
        del parallel
        if len(devices) <= 1:
            return

        targets: list[tuple[str, nn.Module]] = []
        for sub_name, sub_mod in module.named_modules():
            full_fqn = f"{fqn}.{sub_name}" if sub_name else fqn
            if self._is_sparse_table_module(full_fqn, sub_mod):
                targets.append((sub_name, sub_mod))

        if not targets:
            return

        # Collective ProcessGroup creation must run on ALL world ranks in canonical order
        # even when this sparse table sits on a subset pipeline stage.
        table_group = mesh_cache.get_group(list(devices))
        if local_rank not in devices:
            return

        grad_scale = 1.0 / float(max(1, len(devices)))
        for sub_name, sub_mod in targets:
            sharded = ShardedSparseTable.from_module(
                sub_mod,
                table_group=table_group,
                device=device,
                dedup_ids=self.dedup_ids,
                grad_scale=grad_scale,
            )
            if not sub_name:
                # Top-level module itself is the sparse table: replace parameter and forward.
                module.weight = sharded.weight
                module._ep_sharded_delegate = sharded
                module._ep_sparse_table_sharded = True
                module.forward = sharded.forward  # type: ignore[method-assign]
            else:
                parts = sub_name.split(".")
                parent = module
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], sharded)
