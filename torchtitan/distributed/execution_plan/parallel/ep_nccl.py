# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Vectorized PyTorch NCCL All-to-All Expert Parallelism communication backend.

Purpose and Design Rationale
----------------------------
Implements ``ExpertCommBackend`` using native PyTorch ``dist.all_to_all_single`` with
exact custom autograd backward (dispatch backward is an inverse all-to-all combine;
combine backward is an all-to-all dispatch) and zero Python token-by-token loops:
- Sorts and permutes routed tokens into expert-major contiguous order using pure GPU
  tensor indexing (`argsort` / `index_select`).
- Exchanges per-rank token split counts once via `all_to_all_single` on `int64` counts,
  then performs a single vectorized `all_to_all_single` over the full routed token payload.
- Re-sorts received tokens into local-expert-major order ready for 3D `torch._grouped_mm`.

Academic Background and Formal Definitions
------------------------------------------
- **Differentiable Sparse All-to-All (GShard / Tutel / MegaBlocks)**: Given routed token
  activations `X in R^{N x D}` and top-`k` expert assignments `E in {0, ..., G-1}^{N x k}`
  partitioned across `P_ep` ranks (`G / P_ep` local experts per rank), forward dispatch
  applies permutation `Pi_send` followed by variable-split `AllToAll(s_out, s_in)` and
  local sort `Pi_local`; backward applies the exact transpose `(Pi_local^T, AllToAll(s_in,
  s_out), Pi_send^T)`.

Public API Overview
-------------------
- ``NcclDispatchState``: Saved permutation indices, routing weights, and split lists
  connecting ``dispatch(...)`` to ``combine(...)``.
- ``NcclAllToAllBackend``: Native PyTorch vectorized NCCL All-to-All backend.
  - ``dispatch(hidden_states, topk_indices, topk_weights, num_experts, ep_group)``
  - ``combine(expert_outputs, state)``

Example
-------
>>> from torchtitan.distributed.execution_plan.parallel.ep_nccl import NcclAllToAllBackend
>>> backend = NcclAllToAllBackend()
>>> backend.name
'nccl_all_to_all'

References
----------
- Lepikhin et al., "GShard: Scaling Giant Models with Conditional Computation and
  Automatic Sharding," ICLR 2021.
- Gale et al., "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts," MLSys 2023.
"""

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.distributed as dist

from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    register_unified_pool_stream,
)

_EP_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}
_LOCAL_ID_GRID_CACHE: dict[tuple[int, int, str, int | None], torch.Tensor] = {}
_FLAT_TOK_ID_CACHE: dict[tuple[int, int, str, int | None], torch.Tensor] = {}
_PINNED_SPLIT_BUF_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_EP_PIPE_DECISION_CACHE: dict[tuple[int, int, int, int, int, int, str], bool] = {}
_EP_SHARED_OVERLAP_CACHE: dict[tuple[int, int, int, int, int, int, str], bool] = {}


def _weighted_scatter_combine_eager(
    returned: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    weighted = returned * sorted_weights.to(dtype=returned.dtype).unsqueeze(-1)
    out = returned.new_zeros((num_tokens, returned.shape[-1]))
    out.index_add_(0, sorted_token_ids, weighted)
    return out


def _get_local_id_grid(
    experts_per_rank: int, ep_size: int, device: torch.device
) -> torch.Tensor:
    key = (experts_per_rank, ep_size, device.type, device.index)
    cached = _LOCAL_ID_GRID_CACHE.get(key)
    if cached is None:
        cached = torch.arange(
            experts_per_rank, dtype=torch.int32, device=device
        ).repeat(ep_size)
        _LOCAL_ID_GRID_CACHE[key] = cached
    return cached


def _get_flat_token_ids(num_tokens: int, top_k: int, device: torch.device) -> torch.Tensor:
    key = (num_tokens, top_k, device.type, device.index)
    cached = _FLAT_TOK_ID_CACHE.get(key)
    if cached is None:
        cached = (
            torch.arange(num_tokens, dtype=torch.long, device=device)
            .unsqueeze(1)
            .expand(num_tokens, top_k)
            .reshape(-1)
            .contiguous()
        )
        _FLAT_TOK_ID_CACHE[key] = cached
    return cached


def _get_ep_comm_stream(device: torch.device) -> torch.cuda.Stream:
    """Return a persistent per-device CUDA stream dedicated to EP AllToAll overlap."""
    idx = int(device.index if device.index is not None else torch.cuda.current_device())
    stream = _EP_COMM_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        register_unified_pool_stream(device, stream)
        _EP_COMM_STREAMS[idx] = stream
    return stream


def _get_pinned_split_buf(dev_idx: int, length: int) -> torch.Tensor:
    key = (dev_idx, length)
    buf = _PINNED_SPLIT_BUF_CACHE.get(key)
    if buf is None:
        buf = torch.empty(length, dtype=torch.int64, pin_memory=True)
        _PINNED_SPLIT_BUF_CACHE[key] = buf
    return buf


@dataclass(slots=True)
class _AsyncAllToAllBox:
    """Shared async stream synchronization handle linking an AllToAll launch/wait pair."""

    out_splits: list[int]
    in_splits: list[int]
    group: dist.ProcessGroup
    comm_stream: torch.cuda.Stream
    fwd_done: torch.cuda.Event | None = None
    bwd_done: torch.cuda.Event | None = None
    bwd_grad_in: torch.Tensor | None = None


def _enqueue_a2a_on_comm_stream(
    inp: torch.Tensor,
    out_splits: list[int],
    in_splits: list[int],
    group: dist.ProcessGroup,
    comm_stream: torch.cuda.Stream,
) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Enqueue variable-split `all_to_all_single` on `comm_stream` after current-stream work."""
    inp_c = inp.contiguous()
    total_out = sum(out_splits)
    out = torch.empty((total_out, inp_c.shape[-1]), dtype=inp_c.dtype, device=inp_c.device)
    cur_stream = torch.cuda.current_stream(inp_c.device)
    ready_ev = cur_stream.record_event()
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(ready_ev)
        dist.all_to_all_single(
            out,
            inp_c,
            output_split_sizes=out_splits,
            input_split_sizes=in_splits,
            group=group,
        )
        done_ev = comm_stream.record_event()
    inp_c.record_stream(comm_stream)
    out.record_stream(comm_stream)
    return out, done_ev


class _AsyncAllToAllLaunch(torch.autograd.Function):
    """Forward: enqueue AllToAll on `comm_stream`. Backward: wait on inverse AllToAll."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        box: _AsyncAllToAllBox,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, done_ev = _enqueue_a2a_on_comm_stream(
            inp, box.out_splits, box.in_splits, box.group, box.comm_stream
        )
        box.fwd_done = done_ev
        ctx.box = box
        # Emit a 0-byte control token so downstream wait nodes can impose deterministic
        # backward collective ordering without copying any tensor data.
        return out, inp.new_empty(0)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
        _grad_ctrl: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        box: _AsyncAllToAllBox = ctx.box
        if box.bwd_done is not None:
            torch.cuda.current_stream(grad_out.device).wait_event(box.bwd_done)
            box.bwd_done = None
        grad_in = box.bwd_grad_in
        box.bwd_grad_in = None
        assert grad_in is not None
        return grad_in, None


class _AsyncAllToAllWait(torch.autograd.Function):
    """Forward: wait for launched AllToAll. Backward: enqueue inverse AllToAll on `comm_stream`."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        box: _AsyncAllToAllBox,
        ctrl_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if box.fwd_done is not None:
            torch.cuda.current_stream(inp.device).wait_event(box.fwd_done)
            box.fwd_done = None
        ctx.box = box
        ctx.has_ctrl = ctrl_in is not None
        return inp.view_as(inp)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, None, torch.Tensor | None]:
        box: _AsyncAllToAllBox = ctx.box
        grad_in, done_ev = _enqueue_a2a_on_comm_stream(
            grad_out, box.in_splits, box.out_splits, box.group, box.comm_stream
        )
        box.bwd_done = done_ev
        box.bwd_grad_in = grad_in
        grad_ctrl = grad_out.new_empty(0) if ctx.has_ctrl else None
        # Pass `grad_out` (same shape as `inp`) through the wait->launch edge; `_AsyncAllToAllLaunch`
        # awaits `box.bwd_done` and returns `box.bwd_grad_in` with the exact pre-AllToAll shape.
        return grad_out, None, grad_ctrl


class _AsyncAllToAllWaitPair(torch.autograd.Function):
    """Atomic 2-chunk combine wait ensuring lockstep backward enqueue order (`c1` then `c0`)."""

    @staticmethod
    def forward(
        ctx: Any,
        inp0: torch.Tensor,
        inp1: torch.Tensor,
        box0: _AsyncAllToAllBox,
        box1: _AsyncAllToAllBox,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur = torch.cuda.current_stream(inp0.device)
        if box0.fwd_done is not None:
            cur.wait_event(box0.fwd_done)
            box0.fwd_done = None
        if box1.fwd_done is not None:
            cur.wait_event(box1.fwd_done)
            box1.fwd_done = None
        ctx.box0 = box0
        ctx.box1 = box1
        return inp0.view_as(inp0), inp1.view_as(inp1)

    @staticmethod
    def backward(
        ctx: Any,
        grad0: torch.Tensor,
        grad1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        box0: _AsyncAllToAllBox = ctx.box0
        box1: _AsyncAllToAllBox = ctx.box1
        # Enqueue chunk-1 backward combine FIRST, then chunk-0 immediately behind it on
        # `comm_stream` so all EP ranks enter NCCL in identical order while chunk-1 expert
        # backward overlaps with chunk-0 combine backward.
        grad_in1, done1 = _enqueue_a2a_on_comm_stream(
            grad1, box1.in_splits, box1.out_splits, box1.group, box1.comm_stream
        )
        box1.bwd_done = done1
        box1.bwd_grad_in = grad_in1
        grad_in0, done0 = _enqueue_a2a_on_comm_stream(
            grad0, box0.in_splits, box0.out_splits, box0.group, box0.comm_stream
        )
        box0.bwd_done = done0
        box0.bwd_grad_in = grad_in0
        return grad0, grad1, None, None


class _DifferentiableAllToAll(torch.autograd.Function):
    """Exact differentiable variable-split `dist.all_to_all_single` primitive."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        out_splits: list[int],
        in_splits: list[int],
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.out_splits = out_splits
        ctx.in_splits = in_splits
        ctx.group = group
        total_out = sum(out_splits)
        out = torch.empty(
            (total_out, inp.shape[-1]),
            dtype=inp.dtype,
            device=inp.device,
        )
        dist.all_to_all_single(
            out,
            inp.contiguous(),
            output_split_sizes=out_splits,
            input_split_sizes=in_splits,
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        total_in = sum(ctx.in_splits)
        grad_in = torch.empty(
            (total_in, grad_out.shape[-1]),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )
        dist.all_to_all_single(
            grad_in,
            grad_out.contiguous(),
            output_split_sizes=ctx.in_splits,
            input_split_sizes=ctx.out_splits,
            group=ctx.group,
        )
        return grad_in, None, None, None


@dataclass(slots=True)
class NcclDispatchState:
    """Saved routing metadata bridging `NcclAllToAllBackend.dispatch` and `combine`."""

    ep_group: dist.ProcessGroup
    num_tokens: int
    top_k: int
    sorted_token_ids: torch.Tensor
    sorted_weights: torch.Tensor
    local_sort_order: torch.Tensor
    in_splits: list[int]
    out_splits: list[int]


class NcclAllToAllBackend:
    """Vectorized PyTorch `dist.all_to_all_single` Expert Parallelism backend."""

    name: str = "nccl_all_to_all"

    @torch.compiler.disable
    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        num_experts: int,
        ep_group: dist.ProcessGroup,
    ) -> tuple[torch.Tensor, torch.Tensor, NcclDispatchState]:
        """Dispatch routed tokens across `ep_group` sorted by local expert index.

        Returns `(routed_tokens, tokens_per_local_expert, state)`.
        """
        if hidden_states.ndim != 2:
            raise ValueError(
                f"NcclAllToAllBackend.dispatch expects 2D [N, D] hidden_states, got {tuple(hidden_states.shape)}."
            )
        ep_size = dist.get_world_size(group=ep_group)
        if num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})."
            )
        experts_per_rank = num_experts // ep_size
        num_tokens, _ = hidden_states.shape
        top_k = topk_indices.shape[1]

        # Flatten [N, top_k] routing assignments into [N * top_k].
        # Compute per-expert counts and launch the metadata AllToAll asynchronously FIRST
        # so the heavy token `argsort` + `index_select` permutation overlaps completely with
        # the inter-rank count exchange before the single batched split-size D2H readback.
        flat_experts = topk_indices.reshape(-1)
        counts_per_expert = torch.bincount(flat_experts, minlength=num_experts)
        send_counts_per_rank = counts_per_expert.view(ep_size, experts_per_rank)
        recv_counts_per_rank = torch.empty_like(send_counts_per_rank)
        is_cuda = hidden_states.is_cuda
        splits_done_ev: torch.cuda.Event | None = None
        splits_cpu_buf: torch.Tensor | None = None
        if is_cuda:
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
                dist.all_to_all_single(
                    recv_counts_per_rank,
                    send_counts_per_rank,
                    group=ep_group,
                )
                both_splits_gpu = torch.cat(
                    (send_counts_per_rank.sum(dim=1), recv_counts_per_rank.sum(dim=1))
                )
                splits_cpu_buf.copy_(both_splits_gpu, non_blocking=True)
                splits_done_ev = comm_stream.record_event()
            send_counts_per_rank.record_stream(comm_stream)
            recv_counts_per_rank.record_stream(comm_stream)
            both_splits_gpu.record_stream(comm_stream)
            counts_work = None
        else:
            counts_work = dist.all_to_all_single(
                recv_counts_per_rank,
                send_counts_per_rank,
                group=ep_group,
                async_op=True,
            )

        flat_token_ids = _get_flat_token_ids(num_tokens, top_k, hidden_states.device)
        # Unstable 32-bit radix sort is ~3-4x faster on CUDA than 64-bit stable sort; exact
        # token positions are restored by `sorted_token_ids` + `index_add_` in `combine`.
        send_order = torch.argsort(flat_experts.to(dtype=torch.int32), stable=False)
        sorted_token_ids = flat_token_ids.index_select(0, send_order)
        sorted_weights = topk_weights.reshape(-1).index_select(0, send_order)
        send_payload = hidden_states.index_select(0, sorted_token_ids)

        if is_cuda:
            assert splits_done_ev is not None and splits_cpu_buf is not None
            # Wait ONLY for the side-stream metadata exchange + pinned D2H copy (overlapped
            # with `argsort` + `index_select`) without draining `compute_stream`.
            splits_done_ev.synchronize()
            both_splits = splits_cpu_buf.tolist()
            torch.cuda.current_stream(hidden_states.device).wait_event(splits_done_ev)
        else:
            assert counts_work is not None
            counts_work.wait()
            both_splits = torch.cat(
                (send_counts_per_rank.sum(dim=1), recv_counts_per_rank.sum(dim=1))
            ).tolist()
        in_splits = both_splits[:ep_size]
        out_splits = both_splits[ep_size:]
        total_recv = sum(out_splits)

        # Exchange token payloads via differentiable variable-split All-to-All.
        recv_payload = _DifferentiableAllToAll.apply(
            send_payload,
            out_splits,
            in_splits,
            ep_group,
        )

        # Re-order received tokens from (src_rank, local_expert) into local-expert-major order
        # in one sync-free kernel using cached int32 expert IDs and known `total_recv`.
        routed_tokens, tokens_per_local_expert, local_sort_order = (
            self._sort_received_for_experts(
                recv_payload,
                recv_counts_per_rank,
                total_recv,
                ep_size,
                experts_per_rank,
            )
        )

        state = NcclDispatchState(
            ep_group=ep_group,
            num_tokens=num_tokens,
            top_k=top_k,
            sorted_token_ids=sorted_token_ids,
            sorted_weights=sorted_weights,
            local_sort_order=local_sort_order,
            in_splits=in_splits,
            out_splits=out_splits,
        )
        return routed_tokens, tokens_per_local_expert, state

    @torch.compiler.disable
    def combine(
        self,
        expert_outputs: torch.Tensor,
        state: NcclDispatchState,
    ) -> torch.Tensor:
        """Scatter-combine expert outputs back to original token positions weighted by `topk_weights`."""
        # Invert local expert sort -> rank-major order with one coalesced `index_copy_`.
        unsorted_recv = self._unsort_local_experts(expert_outputs, state.local_sort_order)

        # Inverse All-to-All back to originating ranks.
        returned = _DifferentiableAllToAll.apply(
            unsorted_recv,
            state.in_splits,
            state.out_splits,
            state.ep_group,
        )

        # Weighted scatter-add directly into `[num_tokens, D]` without materializing `[N, K, D]`.
        return self._finalize_chunk_combine(
            returned,
            state.sorted_token_ids,
            state.sorted_weights,
            state.num_tokens,
        )

    @staticmethod
    def _sort_received_for_experts(
        recv_payload: torch.Tensor,
        recv_counts_per_rank: torch.Tensor,
        total_recv: int,
        ep_size: int,
        experts_per_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if total_recv > 0:
            local_id_grid = _get_local_id_grid(
                experts_per_rank, ep_size, recv_payload.device
            )
            recv_local_experts = torch.repeat_interleave(
                local_id_grid,
                recv_counts_per_rank.reshape(-1),
                output_size=total_recv,
            )
            local_sort_order = torch.argsort(recv_local_experts, stable=False)
            routed_tokens = recv_payload.index_select(0, local_sort_order)
        else:
            local_sort_order = torch.empty(0, dtype=torch.long, device=recv_payload.device)
            routed_tokens = recv_payload
        tokens_per_local = recv_counts_per_rank.sum(dim=0).to(dtype=torch.int64)
        return routed_tokens, tokens_per_local, local_sort_order

    @staticmethod
    def _unsort_local_experts(
        expert_outputs: torch.Tensor,
        local_sort_order: torch.Tensor,
    ) -> torch.Tensor:
        if local_sort_order.numel() == 0:
            return expert_outputs
        unsorted = torch.empty_like(expert_outputs)
        unsorted.index_copy_(0, local_sort_order, expert_outputs)
        return unsorted

    @staticmethod
    def _finalize_chunk_combine(
        returned: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        sorted_weights: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor:
        return _weighted_scatter_combine_eager(
            returned, sorted_token_ids, sorted_weights, num_tokens
        )

    def _run_single_chunk(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        num_experts: int,
        ep_group: dist.ProcessGroup,
        expert_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        parallel_branch_fn: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not hidden_states.is_cuda or parallel_branch_fn is None:
            branch_out = parallel_branch_fn() if parallel_branch_fn is not None else None
            routed_x, tokens_per_local, state = self.dispatch(
                hidden_states,
                topk_indices,
                topk_weights,
                num_experts=num_experts,
                ep_group=ep_group,
            )
            expert_out = expert_fn(routed_x, tokens_per_local)
            combined = self.combine(expert_out, state)
            if branch_out is not None:
                return combined, branch_out
            return combined

        ep_size = dist.get_world_size(group=ep_group)
        experts_per_rank = num_experts // ep_size
        num_tokens, _ = hidden_states.shape
        top_k = topk_indices.shape[1]

        flat_experts = topk_indices.reshape(-1)
        counts_per_expert = torch.bincount(flat_experts, minlength=num_experts)
        send_counts_per_rank = counts_per_expert.view(ep_size, experts_per_rank)
        recv_counts_per_rank = torch.empty_like(send_counts_per_rank)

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
            dist.all_to_all_single(
                recv_counts_per_rank,
                send_counts_per_rank,
                group=ep_group,
            )
            both_splits_gpu = torch.cat(
                (send_counts_per_rank.sum(dim=1), recv_counts_per_rank.sum(dim=1))
            )
            splits_cpu_buf.copy_(both_splits_gpu, non_blocking=True)
            splits_done_ev = comm_stream.record_event()
        send_counts_per_rank.record_stream(comm_stream)
        recv_counts_per_rank.record_stream(comm_stream)
        both_splits_gpu.record_stream(comm_stream)

        # Overlap token sort/gather on `compute_stream` with the async metadata AllToAll.
        flat_token_ids = _get_flat_token_ids(num_tokens, top_k, hidden_states.device)
        send_order = torch.argsort(flat_experts.to(dtype=torch.int32), stable=False)
        sorted_token_ids = flat_token_ids.index_select(0, send_order)
        sorted_weights = topk_weights.reshape(-1).index_select(0, send_order)
        send_payload = hidden_states.index_select(0, sorted_token_ids)

        splits_done_ev.synchronize()
        both_splits = splits_cpu_buf.tolist()
        cur_stream.wait_event(splits_done_ev)
        in_splits = both_splits[:ep_size]
        out_splits = both_splits[ep_size:]
        total_recv = sum(out_splits)

        # Launch payload dispatch on dedicated `comm_stream`, then immediately execute any
        # data-independent parallel branch (e.g. shared experts) on `compute_stream` so the
        # entire NVLink dispatch transfer overlaps with dense compute in both fwd and bwd.
        box_disp = _AsyncAllToAllBox(out_splits, in_splits, ep_group, comm_stream)
        recv_raw, _ = _AsyncAllToAllLaunch.apply(send_payload, box_disp)
        branch_out = parallel_branch_fn() if parallel_branch_fn is not None else None
        recv_payload = _AsyncAllToAllWait.apply(recv_raw, box_disp, None)

        routed_tokens, tokens_per_local, local_sort_order = (
            self._sort_received_for_experts(
                recv_payload,
                recv_counts_per_rank,
                total_recv,
                ep_size,
                experts_per_rank,
            )
        )
        expert_out = expert_fn(routed_tokens, tokens_per_local)
        unsorted = self._unsort_local_experts(expert_out, local_sort_order)

        # In 1-chunk mode nothing overlaps with combine, so invoke `_DifferentiableAllToAll`
        # directly on the current stream without an unnecessary cross-stream event hop.
        returned = _DifferentiableAllToAll.apply(
            unsorted,
            in_splits,
            out_splits,
            ep_group,
        )
        combined = self._finalize_chunk_combine(
            returned, sorted_token_ids, sorted_weights, num_tokens
        )
        if branch_out is not None:
            return combined, branch_out
        return combined

    def _run_two_chunk(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        num_experts: int,
        ep_size: int,
        ep_group: dist.ProcessGroup,
        expert_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        parallel_branch_fn: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        num_tokens = int(hidden_states.shape[0])
        top_k = int(topk_indices.shape[1])
        experts_per_rank = num_experts // ep_size
        t0 = num_tokens // 2
        t1 = num_tokens - t0

        h0, h1 = hidden_states[:t0], hidden_states[t0:]
        idx0, idx1 = topk_indices[:t0], topk_indices[t0:]
        w0, w1 = topk_weights[:t0], topk_weights[t0:]

        # Single batched metadata AllToAll for both chunks (1 tiny D2H sync total per layer),
        # overlapped on `comm_stream` with token sorting and gathering for both chunks on
        # `compute_stream` so `.tolist()` never drains the compute stream.
        flat_e0 = idx0.reshape(-1)
        flat_e1 = idx1.reshape(-1)
        sc0 = torch.bincount(flat_e0, minlength=num_experts).view(ep_size, experts_per_rank)
        sc1 = torch.bincount(flat_e1, minlength=num_experts).view(ep_size, experts_per_rank)
        send_counts_both = torch.cat((sc0, sc1), dim=1).contiguous()
        recv_counts_both = torch.empty_like(send_counts_both)
        comm_stream = _get_ep_comm_stream(hidden_states.device)
        cur_stream = torch.cuda.current_stream(hidden_states.device)
        counts_ready_ev = cur_stream.record_event()
        dev_idx = int(
            hidden_states.device.index
            if hidden_states.device.index is not None
            else torch.cuda.current_device()
        )
        splits_cpu_buf = _get_pinned_split_buf(dev_idx, 4 * ep_size)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(counts_ready_ev)
            dist.all_to_all_single(
                recv_counts_both,
                send_counts_both,
                group=ep_group,
            )
            rc0 = recv_counts_both[:, :experts_per_rank].contiguous()
            rc1 = recv_counts_both[:, experts_per_rank:].contiguous()
            all_splits_gpu = torch.cat(
                (sc0.sum(dim=1), rc0.sum(dim=1), sc1.sum(dim=1), rc1.sum(dim=1))
            )
            splits_cpu_buf.copy_(all_splits_gpu, non_blocking=True)
            splits_done_ev = comm_stream.record_event()
        send_counts_both.record_stream(comm_stream)
        recv_counts_both.record_stream(comm_stream)
        sc0.record_stream(comm_stream)
        sc1.record_stream(comm_stream)
        rc0.record_stream(comm_stream)
        rc1.record_stream(comm_stream)
        all_splits_gpu.record_stream(comm_stream)

        tok_ids0 = _get_flat_token_ids(t0, top_k, hidden_states.device)
        send_order0 = torch.argsort(flat_e0.to(dtype=torch.int32), stable=False)
        sorted_tok0 = tok_ids0.index_select(0, send_order0)
        sorted_w0 = w0.reshape(-1).index_select(0, send_order0)
        send_payload0 = h0.index_select(0, sorted_tok0)

        tok_ids1 = _get_flat_token_ids(t1, top_k, hidden_states.device)
        send_order1 = torch.argsort(flat_e1.to(dtype=torch.int32), stable=False)
        sorted_tok1 = tok_ids1.index_select(0, send_order1)
        sorted_w1 = w1.reshape(-1).index_select(0, send_order1)
        send_payload1 = h1.index_select(0, sorted_tok1)

        splits_done_ev.synchronize()
        all_splits = splits_cpu_buf.tolist()
        cur_stream.wait_event(splits_done_ev)
        in0 = all_splits[0:ep_size]
        out0 = all_splits[ep_size : 2 * ep_size]
        in1 = all_splits[2 * ep_size : 3 * ep_size]
        out1 = all_splits[3 * ep_size : 4 * ep_size]
        tot_recv0 = sum(out0)
        tot_recv1 = sum(out1)

        # 1. Enqueue dispatch(c0) and dispatch(c1) back-to-back on `comm_stream`, then run
        #    any data-independent parallel branch (shared experts) on `compute_stream` while
        #    both dispatches transfer concurrently over NVLink.
        box_d0 = _AsyncAllToAllBox(out0, in0, ep_group, comm_stream)
        box_d1 = _AsyncAllToAllBox(out1, in1, ep_group, comm_stream)
        recv0_raw, _ = _AsyncAllToAllLaunch.apply(send_payload0, box_d0)
        recv1_raw, ctrl_d1 = _AsyncAllToAllLaunch.apply(send_payload1, box_d1)
        branch_out = parallel_branch_fn() if parallel_branch_fn is not None else None

        # 2. Wait dispatch(c0), run expert(c0) while dispatch(c1) transfers on `comm_stream`.
        recv0 = _AsyncAllToAllWait.apply(recv0_raw, box_d0, ctrl_d1)
        routed0, tpe0, local_order0 = self._sort_received_for_experts(
            recv0, rc0, tot_recv0, ep_size, experts_per_rank
        )
        exp_out0 = expert_fn(routed0, tpe0)
        unsorted0 = self._unsort_local_experts(exp_out0, local_order0)

        # 3. Enqueue combine(c0) on `comm_stream`, then run expert(c1) overlapped with combine(c0).
        box_c0 = _AsyncAllToAllBox(in0, out0, ep_group, comm_stream)
        comb0_raw, ctrl_c0 = _AsyncAllToAllLaunch.apply(unsorted0, box_c0)
        recv1 = _AsyncAllToAllWait.apply(recv1_raw, box_d1, ctrl_c0)
        routed1, tpe1, local_order1 = self._sort_received_for_experts(
            recv1, rc1, tot_recv1, ep_size, experts_per_rank
        )
        exp_out1 = expert_fn(routed1, tpe1)
        unsorted1 = self._unsort_local_experts(exp_out1, local_order1)

        # 4. Enqueue combine(c1) and atomically await both combines.
        box_c1 = _AsyncAllToAllBox(in1, out1, ep_group, comm_stream)
        comb1_raw, _ = _AsyncAllToAllLaunch.apply(unsorted1, box_c1)
        ret0, ret1 = _AsyncAllToAllWaitPair.apply(comb0_raw, comb1_raw, box_c0, box_c1)

        out_y0 = self._finalize_chunk_combine(ret0, sorted_tok0, sorted_w0, t0)
        out_y1 = self._finalize_chunk_combine(ret1, sorted_tok1, sorted_w1, t1)
        combined = torch.cat((out_y0, out_y1), dim=0)
        if branch_out is not None:
            return combined, branch_out
        return combined

    def _should_use_two_chunk(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        num_experts: int,
        ep_size: int,
        ep_group: dist.ProcessGroup,
        expert_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> bool:
        """Empirical lockstep 1-chunk vs 2-chunk calibrator cached per `(shape, fabric)` key."""
        num_tokens = int(hidden_states.shape[0])
        hidden_dim = int(hidden_states.shape[-1])
        top_k = int(topk_indices.shape[1])
        owner = getattr(expert_fn, "__self__", None)
        ffn_dim = 0
        if owner is not None:
            if hasattr(owner, "hidden_dim"):
                ffn_dim = int(owner.hidden_dim)
            elif hasattr(owner, "down_proj") and isinstance(owner.down_proj, torch.Tensor):
                ffn_dim = int(owner.down_proj.shape[-1])
        key = (
            num_tokens,
            hidden_dim,
            ffn_dim,
            num_experts,
            top_k,
            ep_size,
            str(hidden_states.dtype),
        )
        cached = _EP_PIPE_DECISION_CACHE.get(key)
        if cached is not None:
            return cached
        if torch.cuda.is_current_stream_capturing():
            return False

        h_det = hidden_states.detach()
        idx_det = topk_indices.detach()
        w_det = topk_weights.detach()
        dev = hidden_states.device
        g_probe = torch.ones_like(h_det)

        def _measure_fwd_bwd(two_chunk: bool) -> float:
            def _step() -> None:
                h_in = h_det.detach().requires_grad_(True)
                y = (
                    self._run_two_chunk(
                        h_in,
                        idx_det,
                        w_det,
                        num_experts=num_experts,
                        ep_size=ep_size,
                        ep_group=ep_group,
                        expert_fn=expert_fn,
                    )
                    if two_chunk
                    else self._run_single_chunk(
                        h_in,
                        idx_det,
                        w_det,
                        num_experts=num_experts,
                        ep_group=ep_group,
                        expert_fn=expert_fn,
                    )
                )
                assert isinstance(y, torch.Tensor)
                torch.autograd.grad(y, (h_in,), grad_outputs=(g_probe,))

            _step()
            _step()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(4):
                _step()
            ev1.record()
            torch.cuda.synchronize(dev)
            return float(ev0.elapsed_time(ev1))

        t_single = _measure_fwd_bwd(False)
        t_two = _measure_fwd_bwd(True)
        # Lockstep decision across all EP ranks requiring a clear >=8% full fwd+bwd gain.
        vote = torch.tensor([t_single, t_two], dtype=torch.float64, device=dev)
        dist.all_reduce(vote, op=dist.ReduceOp.SUM, group=ep_group)
        use_two = bool(float(vote[1].item()) < float(vote[0].item()) * 0.92)
        _EP_PIPE_DECISION_CACHE[key] = use_two
        return use_two

    @torch.compiler.disable
    def run_pipelined(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        num_experts: int,
        ep_group: dist.ProcessGroup,
        expert_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        parallel_branch_fn: Callable[[], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Execute empirically calibrated 1-chunk or 2-chunk dual-stream EP dispatch/compute/combine.

        When 2-chunk pipelining empirically outperforms 1-chunk on the live hardware and token
        shape, splits tokens into two halves and overlaps `dispatch(c1)` with `expert_fn(c0)` and
        `combine(c0)` with `expert_fn(c1)` on a dedicated per-device CUDA comm stream in forward,
        and symmetrically overlaps `bwd_combine(c0)` with `bwd_expert(c1)` and `bwd_dispatch(c1)`
        with `bwd_expert(c0)` in backward while preserving strict lockstep collective order across
        all EP ranks (`disp0 -> disp1 -> comb0 -> comb1` in forward; `comb1 -> comb0 -> disp1 ->
        disp0` in backward). When ``parallel_branch_fn`` is provided (e.g. a sibling shared-expert
        MLP), executes it on the compute stream overlapped with the async metadata exchange.
        """
        ep_size = dist.get_world_size(group=ep_group)
        num_tokens = int(hidden_states.shape[0])
        if (
            not hidden_states.is_cuda
            or ep_size <= 1
            or num_tokens < 2
            or num_experts % ep_size != 0
        ):
            return self._run_single_chunk(
                hidden_states,
                topk_indices,
                topk_weights,
                num_experts=num_experts,
                ep_group=ep_group,
                expert_fn=expert_fn,
                parallel_branch_fn=parallel_branch_fn,
            )

        # When a sibling parallel compute branch (e.g. shared experts) is available,
        # empirically compare async dispatch||shared overlap against sequential execution
        # in lockstep across all EP ranks (avoiding regressions when dense ZeRO-3 AllGather
        # already saturates the shared NVLink communicator).
        if parallel_branch_fn is not None:
            key = (
                num_tokens,
                int(hidden_states.shape[-1]),
                int(topk_indices.shape[1]),
                num_experts,
                ep_size,
                1,
                str(hidden_states.dtype),
            )
            use_overlap = _EP_SHARED_OVERLAP_CACHE.get(key)
            if use_overlap is None and not torch.cuda.is_current_stream_capturing():
                h_det = hidden_states.detach()
                idx_det = topk_indices.detach()
                w_det = topk_weights.detach()
                dev = hidden_states.device
                with torch.no_grad():
                    def _time_mode(overlap: bool) -> float:
                        if overlap:
                            fn = lambda: self._run_single_chunk(
                                h_det,
                                idx_det,
                                w_det,
                                num_experts=num_experts,
                                ep_group=ep_group,
                                expert_fn=expert_fn,
                                parallel_branch_fn=parallel_branch_fn,
                            )
                        else:
                            def fn() -> Any:
                                b_out = parallel_branch_fn()
                                r_out = self._run_single_chunk(
                                    h_det,
                                    idx_det,
                                    w_det,
                                    num_experts=num_experts,
                                    ep_group=ep_group,
                                    expert_fn=expert_fn,
                                    parallel_branch_fn=None,
                                )
                                return r_out, b_out

                        _ = fn()
                        torch.cuda.synchronize(dev)
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        for _ in range(3):
                            _ = fn()
                        ev1.record()
                        torch.cuda.synchronize(dev)
                        return float(ev0.elapsed_time(ev1))

                    t_seq = _time_mode(False)
                    t_ovl = _time_mode(True)
                    vote = torch.tensor([t_seq, t_ovl], dtype=torch.float64, device=dev)
                    dist.all_reduce(vote, op=dist.ReduceOp.SUM, group=ep_group)
                    use_overlap = bool(float(vote[1].item()) < float(vote[0].item()) * 0.99)
                _EP_SHARED_OVERLAP_CACHE[key] = use_overlap
            if use_overlap:
                return self._run_single_chunk(
                    hidden_states,
                    topk_indices,
                    topk_weights,
                    num_experts=num_experts,
                    ep_group=ep_group,
                    expert_fn=expert_fn,
                    parallel_branch_fn=parallel_branch_fn,
                )
            branch_out = parallel_branch_fn()
            routed_out = self._run_single_chunk(
                hidden_states,
                topk_indices,
                topk_weights,
                num_experts=num_experts,
                ep_group=ep_group,
                expert_fn=expert_fn,
                parallel_branch_fn=None,
            )
            return routed_out, branch_out

        if not self._should_use_two_chunk(
            hidden_states,
            topk_indices,
            topk_weights,
            num_experts=num_experts,
            ep_size=ep_size,
            ep_group=ep_group,
            expert_fn=expert_fn,
        ):
            return self._run_single_chunk(
                hidden_states,
                topk_indices,
                topk_weights,
                num_experts=num_experts,
                ep_group=ep_group,
                expert_fn=expert_fn,
                parallel_branch_fn=parallel_branch_fn,
            )

        return self._run_two_chunk(
            hidden_states,
            topk_indices,
            topk_weights,
            num_experts=num_experts,
            ep_size=ep_size,
            ep_group=ep_group,
            expert_fn=expert_fn,
            parallel_branch_fn=parallel_branch_fn,
        )
