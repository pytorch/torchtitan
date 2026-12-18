# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Static-shape PyTorch custom operators for compiler-overlapped Expert Parallelism.

Purpose and Design Rationale
----------------------------
Exposes asynchronous Expert Parallelism (EP) dispatch and combine as a pair of
static-shape ``torch.library.custom_op`` primitives in both forward and backward:

- Forward:
  1. ``torchtitan_ep::dispatch_start(x, topk_indices, topk_weights, ctx_id) -> slot_token``
     Launches token routing permutation, metadata exchange, and non-blocking NVLink
     ``all_to_all_single`` payload dispatch on the dedicated EP comm stream, returning a
     1-element CPU ``int64`` slot token (zero GPU sync, static shape ``(1,)``).
  2. ``torchtitan_ep::experts_and_combine(slot_token, x, topk_indices, topk_weights,
     gate_up_proj, down_proj, ctx_id) -> combined``
     Awaits the dispatch event, executes fused ``torch._grouped_mm`` local experts, and
     combines outputs back to the static shape of ``x``.
- Backward (registered via ``register_autograd``):
  3. ``torchtitan_ep::combine_bwd_start(grad_out, slot_token, topk_weights, ctx_id) -> bwd_token``
     Computes ``grad_topk_weights`` and launches non-blocking inverse-combine
     ``all_to_all_single`` on the dedicated EP comm stream.
  4. ``torchtitan_ep::experts_bwd_finish(bwd_token, grad_out, x, topk_indices, topk_weights,
     gate_up_proj, down_proj, ctx_id) -> (grad_x, grad_topk_weights, grad_gate_up, grad_down)``
     Awaits inverse-combine, runs exact local grouped-GEMM autograd backward, executes
     inverse-dispatch ``all_to_all_single``, and releases all saved slot state immediately.

Because every operator has purely static FakeTensor output shapes, ``torch.compile``
and ``aot_export_joint_simple`` trace entire MoE decoder layers without graph breaks or
data-dependent shape failures, allowing the general FX reordering pass
(``compiler/ep_overlap_pass.py``) to hoist ``dispatch_start`` / ``combine_bwd_start``
across any independent sibling compute branch (e.g., parallel dense MLPs or shared
experts) in both forward and backward.

Public API Overview
-------------------
- ``EpOpContext``: Immutable binding associating an integer ``ctx_id`` with a sharded
  expert module's EP group, expert count, and activation function.
- ``EpAsyncContextRegistry``: Thread-safe registry mapping ``ctx_id`` to ``EpOpContext``
  and managing per-invocation forward/backward overlap slots.
- ``get_ep_op_registry``: Return the process-global ``EpAsyncContextRegistry``.
- ``register_ep_op_context``: Register a sharded expert module and return its ``ctx_id``.
- ``invoke_ep_experts_custom_op``: Execute the static-shape ``dispatch_start`` +
  ``experts_and_combine`` pair for a ``ShardedGrouped3dExperts`` module.
"""

from collections.abc import Callable
from dataclasses import dataclass
import threading
from typing import Any
import weakref

import torch
import torch.distributed as dist
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.compiler.fused_moe_ops import (
    compute_ep_block_permute_table,
    fused_combine_bwd_prep,
    fused_dispatch_gather_and_inv_order,
    fused_ep_block_permute,
    fused_gated_act_bwd_with_act,
    fused_gated_act_fwd,
    fused_gather_sum_bwd,
    fused_gather_weighted_combine_fwd,
)
from torchtitan.distributed.execution_plan.compiler.kernel_backends import (
    dispatch_fp8_grouped_linear,
)
from torchtitan.distributed.execution_plan.parallel.ep_nccl import (
    _enqueue_a2a_on_comm_stream,
    _get_ep_comm_stream,
    _get_pinned_split_buf,
)


_SM90_CAP_CACHE: dict[int, bool] = {}


def _is_sm90_or_newer(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = int(device.index if device.index is not None else torch.cuda.current_device())
    cached = _SM90_CAP_CACHE.get(idx)
    if cached is not None:
        return cached
    major, _ = torch.cuda.get_device_capability(idx)
    res = major >= 9
    _SM90_CAP_CACHE[idx] = res
    return res


def _grouped_linear_op(
    x: torch.Tensor,
    weight_3d: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    offs: torch.Tensor | None = None,
    use_fp8: bool = False,
    fp8_blockwise: bool = False,
) -> torch.Tensor:
    """Execute 3D grouped GEMM via Hopper FP8 ``dispatch_fp8_grouped_linear`` or BF16 ``_grouped_mm``."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight_3d.shape[1]))
    if use_fp8 and x.is_cuda and x.dtype == torch.bfloat16 and weight_3d.dtype == torch.bfloat16:
        eff_offs = offs if offs is not None else torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        fp8_out = dispatch_fp8_grouped_linear(
            x,
            weight_3d,
            eff_offs,
            blockwise=fp8_blockwise,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        if fp8_out is not None:
            return fp8_out
    grouped_mm = getattr(torch, "_grouped_mm", None)
    if (
        grouped_mm is not None
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight_3d.dtype == x.dtype
    ):
        if offs is None:
            offs = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        return grouped_mm(x, weight_3d.transpose(-1, -2), offs=offs)

    counts = tokens_per_expert.tolist()
    out_chunks: list[torch.Tensor] = []
    offset = 0
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        seg = x[offset : offset + cnt]
        out_chunks.append(F.linear(seg, weight_3d[e_idx]))
        offset += cnt
    return torch.cat(out_chunks, dim=0)


def _grouped_linear_bwd_input(
    grad_out: torch.Tensor,
    weight_3d: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    offs: torch.Tensor | None = None,
    use_fp8: bool = False,
    fp8_blockwise: bool = False,
) -> torch.Tensor:
    """Exact input gradient ``grad_x`` for ``_grouped_linear_op`` (FP8 or BF16)."""
    if grad_out.shape[0] == 0:
        return grad_out.new_zeros((0, weight_3d.shape[2]))
    if (
        use_fp8
        and grad_out.is_cuda
        and grad_out.dtype == torch.bfloat16
        and weight_3d.dtype == torch.bfloat16
    ):
        eff_offs = offs if offs is not None else torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        fp8_out = dispatch_fp8_grouped_linear(
            grad_out,
            weight_3d,
            eff_offs,
            blockwise=fp8_blockwise,
            transpose_weight=True,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        if fp8_out is not None:
            return fp8_out
    grouped_mm = getattr(torch, "_grouped_mm", None)
    if (
        grouped_mm is not None
        and grad_out.is_cuda
        and grad_out.dtype in (torch.bfloat16, torch.float16)
        and weight_3d.dtype == grad_out.dtype
    ):
        if offs is None:
            offs = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        return grouped_mm(grad_out, weight_3d, offs=offs)

    counts = tokens_per_expert.tolist()
    grad_x = torch.empty(
        (grad_out.shape[0], weight_3d.shape[2]),
        dtype=grad_out.dtype,
        device=grad_out.device,
    )
    offset = 0
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        dy_seg = grad_out[offset : offset + cnt]
        grad_x[offset : offset + cnt] = dy_seg @ weight_3d[e_idx]
        offset += cnt
    return grad_x


def _grouped_linear_bwd_weight(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight_3d: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact weight gradient ``grad_weight_3d`` for ``_grouped_linear_op``."""
    if x.shape[0] == 0:
        return torch.zeros_like(weight_3d)
    grouped_mm = getattr(torch, "_grouped_mm", None)
    if (
        grouped_mm is not None
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight_3d.dtype == x.dtype
    ):
        if offs is None:
            offs = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        return grouped_mm(grad_out.transpose(0, 1), x, offs=offs)

    counts = tokens_per_expert.tolist()
    grad_w = torch.zeros_like(weight_3d)
    offset = 0
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        dy_seg = grad_out[offset : offset + cnt]
        x_seg = x[offset : offset + cnt]
        grad_w[e_idx] = dy_seg.transpose(0, 1) @ x_seg
        offset += cnt
    return grad_w


def _sort_received_tokens(
    recv_payload: torch.Tensor,
    recv_counts_per_rank: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorder received ``(rank, local_expert)`` blocks into ``(local_expert, rank)`` order."""
    src_starts, dst_starts, flat_counts, tokens_per_local, offs_i32 = compute_ep_block_permute_table(
        recv_counts_per_rank,
        return_offs=True,
    )
    routed_tokens = fused_ep_block_permute(recv_payload, src_starts, dst_starts, flat_counts)
    return routed_tokens, tokens_per_local, src_starts, dst_starts, flat_counts, offs_i32


@dataclass(frozen=True, slots=True)
class EpOpContext:
    """Immutable metadata describing one EP-sharded or local expert module for custom-op dispatch."""

    ctx_id: int
    num_experts: int
    ep_group: dist.ProcessGroup | None
    ep_meta_group: dist.ProcessGroup | None
    act_fn: Callable[[torch.Tensor], torch.Tensor]
    local_experts: int = 0
    use_fp8: bool = False
    fp8_blockwise: bool = False


@dataclass(slots=True)
class _FwdDispatchSlot:
    """In-flight async forward dispatch state connecting ``dispatch_start`` to ``experts_and_combine``."""

    num_tokens: int
    ep_size: int
    experts_per_rank: int
    send_order: torch.Tensor
    inv_order_2d: torch.Tensor
    sorted_token_ids: torch.Tensor
    sorted_weights: torch.Tensor
    in_splits: list[int]
    out_splits: list[int]
    total_recv: int
    recv_counts_per_rank: torch.Tensor
    recv_payload: torch.Tensor
    disp_done_ev: torch.cuda.Event | None


@dataclass(slots=True)
class _BwdSavedSlot:
    """Saved forward routing state and minimal expert activations for backward overlap."""

    num_tokens: int
    ep_size: int
    send_order: torch.Tensor
    inv_order_2d: torch.Tensor
    sorted_token_ids: torch.Tensor
    sorted_weights: torch.Tensor
    in_splits: list[int]
    out_splits: list[int]
    src_starts: torch.Tensor | None
    dst_starts: torch.Tensor | None
    flat_counts: torch.Tensor | None
    returned_unweighted: torch.Tensor
    routed_tokens: torch.Tensor
    gate_up: torch.Tensor
    tokens_per_local: torch.Tensor
    offs: torch.Tensor | None


@dataclass(slots=True)
class _BwdCombineSlot:
    """In-flight async inverse-combine state connecting ``combine_bwd_start`` to ``experts_bwd_finish``."""

    saved: _BwdSavedSlot
    grad_topk_weights: torch.Tensor
    grad_unsorted: torch.Tensor
    comb_bwd_done_ev: torch.cuda.Event | None


class EpAsyncContextRegistry:
    """Thread-safe registry for static-shape EP custom operators and in-flight async slots."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_ctx_id = 1
        self._next_slot_id = 1
        self._contexts: dict[int, EpOpContext] = {}
        self._fwd_slots: dict[int, _FwdDispatchSlot] = {}
        self._bwd_saved: dict[int, _BwdSavedSlot] = {}
        self._bwd_pending: dict[int, _BwdCombineSlot] = {}

    def register_context(
        self,
        *,
        owner: Any,
        num_experts: int,
        ep_group: dist.ProcessGroup | None,
        ep_meta_group: dist.ProcessGroup | None = None,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        local_experts: int = 0,
        use_fp8: bool = False,
        fp8_blockwise: bool = False,
    ) -> int:
        """Register ``owner`` and automatically reclaim its ``ctx_id`` when garbage-collected."""
        with self._lock:
            ctx_id = self._next_ctx_id
            self._next_ctx_id += 1
            self._contexts[ctx_id] = EpOpContext(
                ctx_id=ctx_id,
                num_experts=int(num_experts),
                ep_group=ep_group,
                ep_meta_group=ep_meta_group if ep_meta_group is not None else ep_group,
                act_fn=act_fn,
                local_experts=int(local_experts),
                use_fp8=bool(use_fp8),
                fp8_blockwise=bool(fp8_blockwise),
            )

        def _cleanup(cid: int = ctx_id) -> None:
            with self._lock:
                self._contexts.pop(cid, None)

        weakref.finalize(owner, _cleanup)
        return ctx_id

    def set_context_fp8(
        self,
        ctx_id: int,
        enabled: bool,
        *,
        blockwise: bool = False,
    ) -> None:
        """Update opt-in FP8 execution flags on an already-registered EP context."""
        with self._lock:
            old = self._contexts.get(ctx_id)
            if old is None:
                return
            self._contexts[ctx_id] = EpOpContext(
                ctx_id=old.ctx_id,
                num_experts=old.num_experts,
                ep_group=old.ep_group,
                ep_meta_group=old.ep_meta_group,
                act_fn=old.act_fn,
                local_experts=old.local_experts,
                use_fp8=bool(enabled),
                fp8_blockwise=bool(blockwise),
            )

    def get_context(self, ctx_id: int) -> EpOpContext:
        ctx = self._contexts.get(ctx_id)
        if ctx is None:
            raise KeyError(f"Unknown EP custom-op ctx_id={ctx_id}.")
        return ctx

    def alloc_slot_id(self) -> int:
        with self._lock:
            sid = self._next_slot_id
            self._next_slot_id += 1
            return sid

    def put_fwd(self, slot_id: int, slot: _FwdDispatchSlot) -> None:
        self._fwd_slots[slot_id] = slot

    def pop_fwd(self, slot_id: int) -> _FwdDispatchSlot:
        return self._fwd_slots.pop(slot_id)

    def put_bwd_saved(self, slot_id: int, slot: _BwdSavedSlot) -> None:
        self._bwd_saved[slot_id] = slot

    def get_bwd_saved(self, slot_id: int) -> _BwdSavedSlot:
        return self._bwd_saved[slot_id]

    def pop_bwd_saved(self, slot_id: int) -> _BwdSavedSlot:
        return self._bwd_saved.pop(slot_id)

    def discard_bwd_saved(self, slot_id: int) -> None:
        self._bwd_saved.pop(slot_id, None)

    def put_bwd_pending(self, slot_id: int, slot: _BwdCombineSlot) -> None:
        self._bwd_pending[slot_id] = slot

    def pop_bwd_pending(self, slot_id: int) -> _BwdCombineSlot:
        return self._bwd_pending.pop(slot_id)

    def pending_counts(self) -> tuple[int, int, int]:
        """Return ``(fwd_pending, bwd_saved, bwd_pending)`` slot counts for leak diagnostics."""
        return len(self._fwd_slots), len(self._bwd_saved), len(self._bwd_pending)


_EP_OP_REGISTRY = EpAsyncContextRegistry()


def get_ep_op_registry() -> EpAsyncContextRegistry:
    """Return the process-global ``EpAsyncContextRegistry``."""
    return _EP_OP_REGISTRY


def register_ep_op_context(
    *,
    owner: Any,
    num_experts: int,
    ep_group: dist.ProcessGroup | None,
    ep_meta_group: dist.ProcessGroup | None = None,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    local_experts: int = 0,
    use_fp8: bool = False,
    fp8_blockwise: bool = False,
) -> int:
    """Register an EP-sharded or local 3D expert module with the global custom-op registry."""
    return _EP_OP_REGISTRY.register_context(
        owner=owner,
        num_experts=num_experts,
        ep_group=ep_group,
        ep_meta_group=ep_meta_group,
        act_fn=act_fn,
        local_experts=local_experts,
        use_fp8=use_fp8,
        fp8_blockwise=fp8_blockwise,
    )


@torch.library.custom_op("torchtitan_ep::dispatch_start", mutates_args=())
def _ep_dispatch_start(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    ctx_id_buf: torch.Tensor,
) -> torch.Tensor:
    """Launch async EP token dispatch on the dedicated comm stream and return a CPU slot token."""
    ctx_id = int(ctx_id_buf[0].item())
    ctx = _EP_OP_REGISTRY.get_context(ctx_id)
    ep_group = ctx.ep_group
    ep_size = dist.get_world_size(group=ep_group) if ep_group is not None else 1
    num_experts = ctx.num_experts
    experts_per_rank = (
        ctx.local_experts if ctx.local_experts > 0 else (num_experts // ep_size)
    )
    num_tokens, hidden_dim = hidden_states.shape
    top_k = int(topk_indices.shape[1])

    if ep_size == 1 and experts_per_rank < num_experts:
        flat_experts = torch.remainder(topk_indices, experts_per_rank).reshape(-1)
        counts_per_expert = torch.bincount(flat_experts, minlength=experts_per_rank)
    else:
        flat_experts = topk_indices.reshape(-1)
        counts_per_expert = torch.bincount(flat_experts, minlength=num_experts)
    send_counts_per_rank = counts_per_expert.view(ep_size, experts_per_rank)
    recv_counts_per_rank = torch.empty_like(send_counts_per_rank)

    if hidden_states.is_cuda and ep_size > 1:
        comm_stream = _get_ep_comm_stream(hidden_states.device)
        cur_stream = torch.cuda.current_stream(hidden_states.device)
        counts_ready_ev = cur_stream.record_event()
        dev_idx = int(
            hidden_states.device.index
            if hidden_states.device.index is not None
            else torch.cuda.current_device()
        )
        splits_cpu_buf = _get_pinned_split_buf(dev_idx, 2 * ep_size)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(counts_ready_ev)
            # Execute the tiny ~1 KiB routing-count exchange on its dedicated `ep_meta`
            # communicator immediately after `bincount` so it overlaps with `argsort`,
            # inverse-permutation construction, and token/weight gathering on `cur_stream`,
            # and is never head-of-line blocked behind ZeRO-3 collectives on `default`.
            dist.all_to_all_single(
                recv_counts_per_rank,
                send_counts_per_rank,
                group=ctx.ep_meta_group,
            )
            both_splits_gpu = torch.cat(
                (send_counts_per_rank.sum(dim=1), recv_counts_per_rank.sum(dim=1))
            )
            splits_cpu_buf.copy_(both_splits_gpu, non_blocking=True)
            splits_done_ev = comm_stream.record_event()
        send_counts_per_rank.record_stream(comm_stream)
        recv_counts_per_rank.record_stream(comm_stream)
        both_splits_gpu.record_stream(comm_stream)

        # Overlap radix sort and single-kernel fused gather + inv_order on compute stream
        # with the in-flight metadata AllToAll + pinned D2H split transfer.
        send_order = torch.argsort(flat_experts.to(dtype=torch.int32), stable=False)
        inv_order_2d, sorted_token_ids, sorted_weights, send_payload = (
            fused_dispatch_gather_and_inv_order(
                hidden_states, topk_weights, send_order, top_k
            )
        )

        splits_done_ev.synchronize()
        both_splits = splits_cpu_buf.tolist()
        cur_stream.wait_event(splits_done_ev)
        in_splits = both_splits[:ep_size]
        out_splits = both_splits[ep_size:]
        total_recv = sum(out_splits)

        recv_payload, disp_done_ev = _enqueue_a2a_on_comm_stream(
            send_payload,
            out_splits,
            in_splits,
            ep_group,
            comm_stream,
        )
    else:
        send_order = torch.argsort(flat_experts.to(dtype=torch.int32), stable=False)
        inv_order_2d, sorted_token_ids, sorted_weights, send_payload = (
            fused_dispatch_gather_and_inv_order(
                hidden_states, topk_weights, send_order, top_k
            )
        )
        if ep_size > 1:
            dist.all_to_all_single(
                recv_counts_per_rank, send_counts_per_rank, group=ctx.ep_meta_group
            )
            in_splits = send_counts_per_rank.sum(dim=1).tolist()
            out_splits = recv_counts_per_rank.sum(dim=1).tolist()
            total_recv = sum(out_splits)
            recv_payload = torch.empty(
                (total_recv, hidden_dim),
                dtype=send_payload.dtype,
                device=send_payload.device,
            )
            dist.all_to_all_single(
                recv_payload,
                send_payload,
                output_split_sizes=out_splits,
                input_split_sizes=in_splits,
                group=ep_group,
            )
        else:
            recv_counts_per_rank.copy_(send_counts_per_rank)
            in_splits = [int(send_payload.shape[0])]
            out_splits = [int(send_payload.shape[0])]
            total_recv = int(send_payload.shape[0])
            recv_payload = send_payload
        disp_done_ev = None

    slot_id = _EP_OP_REGISTRY.alloc_slot_id()
    _EP_OP_REGISTRY.put_fwd(
        slot_id,
        _FwdDispatchSlot(
            num_tokens=num_tokens,
            ep_size=ep_size,
            experts_per_rank=experts_per_rank,
            send_order=send_order,
            inv_order_2d=inv_order_2d,
            sorted_token_ids=sorted_token_ids,
            sorted_weights=sorted_weights,
            in_splits=in_splits,
            out_splits=out_splits,
            total_recv=total_recv,
            recv_counts_per_rank=recv_counts_per_rank,
            recv_payload=recv_payload,
            disp_done_ev=disp_done_ev,
        ),
    )
    slot_token = torch.tensor([slot_id], dtype=torch.int64, device="cpu")
    weakref.finalize(slot_token, _EP_OP_REGISTRY.discard_bwd_saved, slot_id)
    return slot_token


@_ep_dispatch_start.register_fake
def _ep_dispatch_start_fake(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    ctx_id_buf: torch.Tensor,
) -> torch.Tensor:
    del hidden_states, topk_indices, topk_weights, ctx_id_buf
    return torch.empty((1,), dtype=torch.int64, device="cpu")


@torch.library.custom_op("torchtitan_ep::experts_and_combine", mutates_args=())
def _ep_experts_and_combine(
    slot_token: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    ctx_id_buf: torch.Tensor,
    save_for_backward: bool,
) -> torch.Tensor:
    """Await async dispatch, execute local 3D grouped-GEMM experts, and run EP combine."""
    del topk_indices
    ctx_id = int(ctx_id_buf[0].item())
    ctx = _EP_OP_REGISTRY.get_context(ctx_id)
    slot_id = int(slot_token[0].item())
    fwd = _EP_OP_REGISTRY.pop_fwd(slot_id)

    if fwd.disp_done_ev is not None:
        torch.cuda.current_stream(hidden_states.device).wait_event(fwd.disp_done_ev)

    if fwd.ep_size == 1:
        routed_tokens = fwd.recv_payload
        tokens_per_local = fwd.recv_counts_per_rank.reshape(-1)
        src_starts = None
        dst_starts = None
        flat_counts = None
        offs = (
            torch.cumsum(tokens_per_local, dim=0, dtype=torch.int32)
            if (routed_tokens.is_cuda and routed_tokens.dtype in (torch.bfloat16, torch.float16))
            else None
        )
    else:
        routed_tokens, tokens_per_local, src_starts, dst_starts, flat_counts, offs_i32 = (
            _sort_received_tokens(fwd.recv_payload, fwd.recv_counts_per_rank)
        )
        offs = (
            offs_i32
            if (routed_tokens.is_cuda and routed_tokens.dtype in (torch.bfloat16, torch.float16))
            else None
        )
    gate_up = _grouped_linear_op(
        routed_tokens,
        gate_up_proj,
        tokens_per_local,
        offs=offs,
        use_fp8=ctx.use_fp8,
        fp8_blockwise=ctx.fp8_blockwise,
    )
    act = fused_gated_act_fwd(gate_up, ctx.act_fn)
    expert_out = _grouped_linear_op(
        act,
        down_proj,
        tokens_per_local,
        offs=offs,
        use_fp8=ctx.use_fp8,
        fp8_blockwise=ctx.fp8_blockwise,
    )

    if src_starts is not None and dst_starts is not None and flat_counts is not None:
        unsorted = fused_ep_block_permute(expert_out, dst_starts, src_starts, flat_counts)
    else:
        unsorted = expert_out
    if fwd.ep_size > 1:
        unsorted_c = unsorted.contiguous()
        returned = torch.empty(
            (sum(fwd.in_splits), unsorted_c.shape[-1]),
            dtype=unsorted_c.dtype,
            device=unsorted_c.device,
        )
        dist.all_to_all_single(
            returned,
            unsorted_c,
            output_split_sizes=fwd.in_splits,
            input_split_sizes=fwd.out_splits,
            group=ctx.ep_group,
        )
    else:
        returned = unsorted

    combined = fused_gather_weighted_combine_fwd(
        returned,
        fwd.inv_order_2d,
        topk_weights,
    )

    if save_for_backward:
        _EP_OP_REGISTRY.put_bwd_saved(
            slot_id,
            _BwdSavedSlot(
                num_tokens=fwd.num_tokens,
                ep_size=fwd.ep_size,
                send_order=fwd.send_order,
                inv_order_2d=fwd.inv_order_2d,
                sorted_token_ids=fwd.sorted_token_ids,
                sorted_weights=fwd.sorted_weights.detach(),
                in_splits=fwd.in_splits,
                out_splits=fwd.out_splits,
                src_starts=src_starts,
                dst_starts=dst_starts,
                flat_counts=flat_counts,
                returned_unweighted=returned.detach(),
                routed_tokens=routed_tokens.detach(),
                gate_up=gate_up.detach(),
                tokens_per_local=tokens_per_local,
                offs=offs,
            ),
        )
    return combined


@_ep_experts_and_combine.register_fake
def _ep_experts_and_combine_fake(
    slot_token: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    ctx_id_buf: torch.Tensor,
    save_for_backward: bool,
) -> torch.Tensor:
    del slot_token, topk_indices, topk_weights, gate_up_proj, down_proj, ctx_id_buf, save_for_backward
    return torch.empty_like(hidden_states)


@torch.library.custom_op("torchtitan_ep::combine_bwd_start", mutates_args=())
def _ep_combine_bwd_start(
    grad_out: torch.Tensor,
    slot_token: torch.Tensor,
    topk_weights: torch.Tensor,
    ctx_id_buf: torch.Tensor,
) -> torch.Tensor:
    """Compute ``grad_topk_weights`` and launch async inverse-combine ``AllToAll``."""
    ctx_id = int(ctx_id_buf[0].item())
    ctx = _EP_OP_REGISTRY.get_context(ctx_id)
    slot_id = int(slot_token[0].item())
    # Non-destructive lookup so split `B_x` (`retain_graph=True`) followed by `B_w`
    # (`retain_graph=False`) can both access the saved dispatch metadata; deterministic
    # release happens immediately via `slot_token`'s `weakref.finalize` once the autograd
    # graph drops `saved_tensors`.
    saved = _EP_OP_REGISTRY.get_bwd_saved(slot_id)

    grad_returned, grad_flat_w = fused_combine_bwd_prep(
        grad_out,
        saved.sorted_token_ids,
        saved.sorted_weights,
        saved.returned_unweighted,
        topk_weights.dtype,
        send_order=saved.send_order,
    )
    grad_topk_weights = grad_flat_w.view_as(topk_weights)

    if grad_returned.is_cuda and saved.ep_size > 1:
        comm_stream = _get_ep_comm_stream(grad_returned.device)
        grad_unsorted, comb_bwd_done_ev = _enqueue_a2a_on_comm_stream(
            grad_returned,
            saved.out_splits,
            saved.in_splits,
            ctx.ep_group,
            comm_stream,
        )
    elif saved.ep_size > 1:
        grad_ret_c = grad_returned.contiguous()
        grad_unsorted = torch.empty(
            (sum(saved.out_splits), grad_ret_c.shape[-1]),
            dtype=grad_ret_c.dtype,
            device=grad_ret_c.device,
        )
        dist.all_to_all_single(
            grad_unsorted,
            grad_ret_c,
            output_split_sizes=saved.out_splits,
            input_split_sizes=saved.in_splits,
            group=ctx.ep_group,
        )
        comb_bwd_done_ev = None
    else:
        grad_unsorted = grad_returned
        comb_bwd_done_ev = None

    bwd_slot_id = _EP_OP_REGISTRY.alloc_slot_id()
    _EP_OP_REGISTRY.put_bwd_pending(
        bwd_slot_id,
        _BwdCombineSlot(
            saved=saved,
            grad_topk_weights=grad_topk_weights,
            grad_unsorted=grad_unsorted,
            comb_bwd_done_ev=comb_bwd_done_ev,
        ),
    )
    return torch.tensor([bwd_slot_id], dtype=torch.int64, device="cpu")


@_ep_combine_bwd_start.register_fake
def _ep_combine_bwd_start_fake(
    grad_out: torch.Tensor,
    slot_token: torch.Tensor,
    topk_weights: torch.Tensor,
    ctx_id_buf: torch.Tensor,
) -> torch.Tensor:
    del grad_out, slot_token, topk_weights, ctx_id_buf
    return torch.empty((1,), dtype=torch.int64, device="cpu")


@torch.library.custom_op("torchtitan_ep::experts_bwd_finish", mutates_args=())
def _ep_experts_bwd_finish(
    bwd_token: torch.Tensor,
    grad_out: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    ctx_id_buf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Await inverse-combine, run local grouped-GEMM backward, and execute inverse-dispatch."""
    del grad_out, topk_indices, topk_weights
    ctx_id = int(ctx_id_buf[0].item())
    ctx = _EP_OP_REGISTRY.get_context(ctx_id)
    bwd_slot_id = int(bwd_token[0].item())
    pending = _EP_OP_REGISTRY.pop_bwd_pending(bwd_slot_id)
    saved = pending.saved

    if pending.comb_bwd_done_ev is not None:
        torch.cuda.current_stream(hidden_states.device).wait_event(pending.comb_bwd_done_ev)

    if (
        saved.src_starts is not None
        and saved.dst_starts is not None
        and saved.flat_counts is not None
    ):
        grad_expert_out = fused_ep_block_permute(
            pending.grad_unsorted,
            saved.src_starts,
            saved.dst_starts,
            saved.flat_counts,
        )
    else:
        grad_expert_out = pending.grad_unsorted

    has_tokens = saved.routed_tokens.shape[0] > 0
    if has_tokens:
        grad_act = _grouped_linear_bwd_input(
            grad_expert_out,
            down_proj,
            saved.tokens_per_local,
            offs=saved.offs,
            use_fp8=ctx.use_fp8,
            fp8_blockwise=ctx.fp8_blockwise,
        )
        grad_gate_up, act = fused_gated_act_bwd_with_act(
            saved.gate_up,
            grad_act,
            ctx.act_fn,
        )
        del grad_act
        grad_routed = _grouped_linear_bwd_input(
            grad_gate_up,
            gate_up_proj,
            saved.tokens_per_local,
            offs=saved.offs,
            use_fp8=ctx.use_fp8,
            fp8_blockwise=ctx.fp8_blockwise,
        )
    else:
        grad_gate_up = None
        act = None
        grad_routed = torch.zeros_like(saved.routed_tokens)

    if (
        saved.src_starts is not None
        and saved.dst_starts is not None
        and saved.flat_counts is not None
    ):
        grad_recv = fused_ep_block_permute(
            grad_routed,
            saved.dst_starts,
            saved.src_starts,
            saved.flat_counts,
        )
    else:
        grad_recv = grad_routed
    del grad_routed

    # Launch inverse-dispatch AllToAll asynchronously on the EP comm stream so
    # it overlaps with both local weight-gradient grouped GEMMs (dW_gate_up and
    # dW_down) on the compute stream for every MoE architecture, independent of
    # whether the layer has a shared expert or parallel dense branch.
    inv_disp_done_ev: torch.cuda.Event | None = None
    if grad_recv.is_cuda and saved.ep_size > 1:
        comm_stream = _get_ep_comm_stream(grad_recv.device)
        grad_send_payload, inv_disp_done_ev = _enqueue_a2a_on_comm_stream(
            grad_recv,
            saved.in_splits,
            saved.out_splits,
            ctx.ep_group,
            comm_stream,
        )
    elif saved.ep_size > 1:
        grad_recv_c = grad_recv.contiguous()
        grad_send_payload = torch.empty(
            (sum(saved.in_splits), grad_recv_c.shape[-1]),
            dtype=grad_recv_c.dtype,
            device=grad_recv_c.device,
        )
        dist.all_to_all_single(
            grad_send_payload,
            grad_recv_c,
            output_split_sizes=saved.in_splits,
            input_split_sizes=saved.out_splits,
            group=ctx.ep_group,
        )
    else:
        grad_send_payload = grad_recv

    if has_tokens:
        assert grad_gate_up is not None and act is not None
        grad_gu = _grouped_linear_bwd_weight(
            grad_gate_up,
            saved.routed_tokens,
            gate_up_proj,
            saved.tokens_per_local,
            offs=saved.offs,
        )
        del grad_gate_up
        grad_dn = _grouped_linear_bwd_weight(
            grad_expert_out,
            act,
            down_proj,
            saved.tokens_per_local,
            offs=saved.offs,
        )
        del act
    else:
        grad_gu = torch.zeros_like(gate_up_proj)
        grad_dn = torch.zeros_like(down_proj)

    if inv_disp_done_ev is not None:
        torch.cuda.current_stream(hidden_states.device).wait_event(inv_disp_done_ev)

    grad_x = fused_gather_sum_bwd(grad_send_payload, saved.inv_order_2d)
    return grad_x, pending.grad_topk_weights, grad_gu, grad_dn


@_ep_experts_bwd_finish.register_fake
def _ep_experts_bwd_finish_fake(
    bwd_token: torch.Tensor,
    grad_out: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    ctx_id_buf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del bwd_token, grad_out, topk_indices, ctx_id_buf
    return (
        torch.empty_like(hidden_states),
        torch.empty_like(topk_weights),
        torch.empty_like(gate_up_proj),
        torch.empty_like(down_proj),
    )


def _setup_ep_experts_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    del output
    (
        slot_token,
        hidden_states,
        topk_indices,
        topk_weights,
        gate_up_proj,
        down_proj,
        ctx_id_buf,
        _save_for_backward,
    ) = inputs
    ctx.save_for_backward(
        slot_token,
        hidden_states,
        topk_indices,
        topk_weights,
        gate_up_proj,
        down_proj,
        ctx_id_buf,
    )


def _ep_experts_autograd_backward(
    ctx: Any,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor | None, ...]:
    (
        slot_token,
        hidden_states,
        topk_indices,
        topk_weights,
        gate_up_proj,
        down_proj,
        ctx_id_buf,
    ) = ctx.saved_tensors
    bwd_token = torch.ops.torchtitan_ep.combine_bwd_start(
        grad_out,
        slot_token,
        topk_weights,
        ctx_id_buf,
    )
    grad_x, grad_tw, grad_gu, grad_dn = torch.ops.torchtitan_ep.experts_bwd_finish(
        bwd_token,
        grad_out,
        hidden_states,
        topk_indices,
        topk_weights,
        gate_up_proj,
        down_proj,
        ctx_id_buf,
    )
    return (
        None,
        grad_x if ctx.needs_input_grad[1] else None,
        None,
        grad_tw if ctx.needs_input_grad[3] else None,
        grad_gu if ctx.needs_input_grad[4] else None,
        grad_dn if ctx.needs_input_grad[5] else None,
        None,
        None,
    )


_ep_experts_and_combine.register_autograd(
    _ep_experts_autograd_backward,
    setup_context=_setup_ep_experts_context,
)


def invoke_ep_experts_custom_op(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    ctx_id_buf: torch.Tensor,
) -> torch.Tensor:
    """Invoke the static-shape ``dispatch_start`` -> ``experts_and_combine`` EP pair."""
    orig_shape = hidden_states.shape
    h_2d = hidden_states if hidden_states.ndim == 2 else hidden_states.reshape(-1, orig_shape[-1])
    save_for_backward = bool(
        torch.is_grad_enabled()
        and (
            h_2d.requires_grad
            or topk_weights.requires_grad
            or gate_up_proj.requires_grad
            or down_proj.requires_grad
        )
    )
    slot_token = torch.ops.torchtitan_ep.dispatch_start(
        h_2d,
        topk_indices,
        topk_weights,
        ctx_id_buf,
    )
    out_2d = torch.ops.torchtitan_ep.experts_and_combine(
        slot_token,
        h_2d,
        topk_indices,
        topk_weights,
        gate_up_proj,
        down_proj,
        ctx_id_buf,
        save_for_backward,
    )
    return out_2d if hidden_states.ndim == 2 else out_2d.reshape(orig_shape)
