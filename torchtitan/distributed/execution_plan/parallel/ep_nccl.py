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
from typing import Any

import torch
import torch.distributed as dist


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
    send_order: torch.Tensor
    local_sort_order: torch.Tensor
    in_splits: list[int]
    out_splits: list[int]
    topk_weights: torch.Tensor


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

        # Flatten [N, top_k] routing assignments into [N * top_k] and sort by global expert ID.
        flat_experts = topk_indices.reshape(-1)
        flat_token_ids = (
            torch.arange(num_tokens, device=hidden_states.device)
            .unsqueeze(1)
            .expand(num_tokens, top_k)
            .reshape(-1)
        )
        send_order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts.index_select(0, send_order)
        sorted_token_ids = flat_token_ids.index_select(0, send_order)
        send_payload = hidden_states.index_select(0, sorted_token_ids)

        # Count tokens per global expert -> per destination rank.
        counts_per_expert = torch.bincount(sorted_experts, minlength=num_experts)
        send_counts_per_rank = counts_per_expert.view(ep_size, experts_per_rank)
        recv_counts_per_rank = torch.empty_like(send_counts_per_rank)
        dist.all_to_all_single(recv_counts_per_rank, send_counts_per_rank, group=ep_group)

        in_splits = send_counts_per_rank.sum(dim=1).tolist()
        out_splits = recv_counts_per_rank.sum(dim=1).tolist()

        # Exchange token payloads via differentiable variable-split All-to-All.
        recv_payload = _DifferentiableAllToAll.apply(
            send_payload,
            out_splits,
            in_splits,
            ep_group,
        )

        # Re-order received tokens from (src_rank, local_expert) into local-expert-major order.
        recv_local_expert_ids_parts: list[torch.Tensor] = []
        local_id_grid = torch.arange(experts_per_rank, device=hidden_states.device)
        for src_r in range(ep_size):
            r_counts = recv_counts_per_rank[src_r]
            recv_local_expert_ids_parts.append(
                torch.repeat_interleave(local_id_grid, r_counts)
            )
        recv_local_experts = (
            torch.cat(recv_local_expert_ids_parts, dim=0)
            if recv_local_expert_ids_parts
            else torch.empty(0, dtype=torch.long, device=hidden_states.device)
        )
        local_sort_order = torch.argsort(recv_local_experts, stable=True)
        routed_tokens = recv_payload.index_select(0, local_sort_order)
        tokens_per_local_expert = recv_counts_per_rank.sum(dim=0).to(dtype=torch.int64)

        state = NcclDispatchState(
            ep_group=ep_group,
            num_tokens=num_tokens,
            top_k=top_k,
            send_order=send_order,
            local_sort_order=local_sort_order,
            in_splits=in_splits,
            out_splits=out_splits,
            topk_weights=topk_weights,
        )
        return routed_tokens, tokens_per_local_expert, state

    @torch.compiler.disable
    def combine(
        self,
        expert_outputs: torch.Tensor,
        state: NcclDispatchState,
    ) -> torch.Tensor:
        """Scatter-combine expert outputs back to original token positions weighted by `topk_weights`."""
        # Invert local expert sort -> rank-major order.
        inv_local = torch.empty_like(state.local_sort_order)
        inv_local.scatter_(
            0,
            state.local_sort_order,
            torch.arange(state.local_sort_order.numel(), device=expert_outputs.device),
        )
        unsorted_recv = expert_outputs.index_select(0, inv_local)

        # Inverse All-to-All back to originating ranks.
        returned = _DifferentiableAllToAll.apply(
            unsorted_recv,
            state.in_splits,
            state.out_splits,
            state.ep_group,
        )

        # Invert send sort back to [N, top_k, D] and apply router gating weights.
        inv_send = torch.empty_like(state.send_order)
        inv_send.scatter_(
            0,
            state.send_order,
            torch.arange(state.send_order.numel(), device=returned.device),
        )
        restored = returned.index_select(0, inv_send).view(
            state.num_tokens,
            state.top_k,
            returned.shape[-1],
        )
        weights = state.topk_weights.to(dtype=restored.dtype).unsqueeze(-1)
        return (restored * weights).sum(dim=1)
