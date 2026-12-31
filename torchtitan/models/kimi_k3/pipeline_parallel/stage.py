# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pipeline stage carrying the block attention residual across hops.

Suffixes: T tokens, N blocks, D model dim.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any, cast

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.pipelining import PipelineStage, PipelineStageInfo
from torch.distributed.pipelining._utils import flatten_args
from torch.utils.hooks import RemovableHandle

from .cache import PPRankLocalCache
from .layout import BlockLayoutTables


def _assemble_stack(
    hidden_TD: torch.Tensor,
    delta_TND: torch.Tensor,
    delta_blocks: list[int],
    store_blocks: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, list[int]]:
    """The block stack as a fresh autograd leaf, with each column's block index."""
    if delta_TND.shape[1] != len(delta_blocks):
        raise ValueError(
            f"received {delta_TND.shape[1]} block(s) but the routing expects "
            f"{delta_blocks}"
        )
    order = sorted(set(delta_blocks) | set(store_blocks))
    pieces = [
        store_blocks[b] if b in store_blocks else delta_TND[:, delta_blocks.index(b)]
        for b in order
    ]
    if pieces:
        stack_TND = torch.stack(pieces, dim=1)
    else:
        stack_TND = hidden_TD.new_zeros(hidden_TD.shape[0], 0, hidden_TD.shape[-1])
    return stack_TND.detach().requires_grad_(True), order


def _pack_outgoing_delta(
    stack_out_TND: torch.Tensor,
    order_out: list[int],
    out_blocks: list[int],
) -> torch.Tensor:
    """The blocks the next hop carries, copied out of the model's stack."""
    if stack_out_TND.shape[1] != len(order_out):
        raise ValueError(
            f"the model returned {stack_out_TND.shape[1]} block(s); the routing "
            f"expects {len(order_out)} ({order_out})"
        )
    pieces = [stack_out_TND[:, order_out.index(b)] for b in out_blocks]
    if pieces:
        return torch.stack(pieces, dim=1)
    num_tokens, _, dim = stack_out_TND.shape
    return stack_out_TND.new_zeros(num_tokens, 0, dim)


def _split_stack_grad(
    grad_stack_TND: torch.Tensor | None,
    order: list[int],
    delta_blocks: list[int],
    like_TD: torch.Tensor,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Split a stack gradient into the received columns, in wire order, and the stored blocks' deposits."""
    num_tokens, dim = like_TD.shape[0], like_TD.shape[-1]
    grad_delta = like_TD.new_zeros(num_tokens, len(delta_blocks), dim)
    deposits: dict[int, torch.Tensor] = {}
    if grad_stack_TND is None:
        return grad_delta, deposits
    for col, b in enumerate(order):
        if b in delta_blocks:
            grad_delta[:, delta_blocks.index(b)] = grad_stack_TND[:, col]
        else:
            deposits[b] = grad_stack_TND[:, col]
    return grad_delta, deposits


class AttnResPipelineStage(PipelineStage):
    """``PipelineStage`` whose hops carry the block residual's delta."""

    def __init__(
        self,
        submodule: torch.nn.Module,
        stage_index: int,
        num_stages: int,
        device: torch.device,
        *,
        input_args: tuple[torch.Tensor, ...],
        output_args: tuple[torch.Tensor, ...],
        **kwargs: Any,
    ) -> None:
        # Static metadata is required: dynamic metadata inference would run the
        # stage outside its block routing and its forward context.
        super().__init__(
            submodule,
            stage_index,
            num_stages,
            device,
            input_args=input_args,
            output_args=output_args,
            **kwargs,
        )
        self._layout: BlockLayoutTables | None = None
        self._store: PPRankLocalCache | None = None
        # per micro-batch: the stack's block order and the blocks the delta carried in
        self._order: dict[int, list[int]] = {}
        self._delta_in: dict[int, list[int]] = {}
        # OrderedDict, not dict: RemovableHandle holds a weak reference to it.
        self._forward_context_factories: OrderedDict[
            int, Callable[[PipelineStageInfo], AbstractContextManager[None]]
        ] = OrderedDict()

    def register_forward_context(
        self,
        context_factory: Callable[[PipelineStageInfo], AbstractContextManager[None]],
    ) -> RemovableHandle:
        """Wrap each forward of this stage in ``context_factory(info)``.

        Same contract as ``PipelineStage.register_forward_context``, including one
        context at a time. PyTorch enters the context in the ``forward_one_chunk``
        this class replaces, so the stage keeps and enters it itself.
        """
        if self._forward_context_factories:
            raise RuntimeError(
                f"stage {self.stage_index}: a forward context is already registered"
            )
        handle = RemovableHandle(self._forward_context_factories)
        self._forward_context_factories[handle.id] = context_factory
        return handle

    def set_routing(self, layout: BlockLayoutTables, store: PPRankLocalCache) -> None:
        self._layout = layout
        self._store = store

    def layout(self) -> BlockLayoutTables:
        if self._layout is None:
            raise RuntimeError(
                f"stage {self.stage_index}: set_routing() must run first"
            )
        return self._layout

    def store(self) -> PPRankLocalCache:
        if self._store is None:
            raise RuntimeError(
                f"stage {self.stage_index}: set_routing() must run first"
            )
        return self._store

    def _is_first_on_rank(self) -> bool:
        layout = self.layout()
        mine = [s for s, r in layout.stage_to_rank.items() if r == self.group_rank]
        return self.stage_index == min(mine)

    def _is_last_on_rank(self) -> bool:
        layout = self.layout()
        mine = [s for s, r in layout.stage_to_rank.items() if r == self.group_rank]
        return self.stage_index == max(mine)

    def _assemble(
        self, mb: int, hidden_TD: torch.Tensor, delta_TND: torch.Tensor
    ) -> torch.Tensor:
        layout, store = self.layout(), self.store()
        delta_blocks = layout.delta_to_send(self.stage_index - 1)
        expected = layout.cache_at_entry(self.stage_index)
        held = store.blocks(mb)
        if set(held) != set(expected):
            raise RuntimeError(
                f"stage {self.stage_index} micro-batch {mb}: the store holds "
                f"blocks {sorted(held)} but the routing expects {sorted(expected)}"
            )
        stack_TND, order = _assemble_stack(hidden_TD, delta_TND, delta_blocks, held)
        if layout.cache:
            # Keep what arrived for the rank's later stages.
            for i, b in enumerate(delta_blocks):
                store.put(mb, b, delta_TND[:, i].detach())
        self._order[mb] = order
        self._delta_in[mb] = delta_blocks
        return stack_TND

    def _commit_and_route(
        self, mb: int, stack_out_TND: torch.Tensor, order_in: list[int]
    ) -> torch.Tensor:
        layout, store = self.layout(), self.store()
        my_commits = layout.commits_at(self.stage_index)
        order_out = order_in + my_commits
        if layout.cache:
            for i, b in enumerate(my_commits):
                store.put(mb, b, stack_out_TND[:, len(order_in) + i].detach())
        return _pack_outgoing_delta(
            stack_out_TND, order_out, layout.delta_to_send(self.stage_index)
        )

    def forward_one_chunk(
        self,
        fwd_chunk_id: int,
        args: tuple[Any, ...],
        kwargs: dict[str, Any] | None = None,
        save_forward_output: bool = True,
    ):
        store = self.store()
        if self.is_first:
            composite_args: tuple[Any, ...] = args
            order_in: list[int] = []
        else:
            hidden_TD, delta_TND = self._retrieve_recv_activations(fwd_chunk_id)
            stack_TND = self._assemble(fwd_chunk_id, hidden_TD, delta_TND)
            composite_args = (hidden_TD, stack_TND)
            order_in = self._order[fwd_chunk_id]
        composite_kwargs = kwargs or {}

        # Required by PyTorch's deferred FSDP gradient-reduction API (#4661).
        if isinstance(self.submod, FSDPModule) and self.has_backward:
            self.submod.set_manual_backward_finalization(True)

        context_factory = next(iter(self._forward_context_factories.values()), None)
        with (
            nullcontext()
            if context_factory is None
            else context_factory(
                PipelineStageInfo(
                    stage_index=self.stage_index, microbatch_index=fwd_chunk_id
                )
            )
        ):
            output = self.forward_maybe_with_nosync(*composite_args, **composite_kwargs)

        if self.is_last:
            output_tuple = (
                (output,) if isinstance(output, torch.Tensor) else tuple(output)
            )
            if save_forward_output:
                self.output_chunks.append(output)
        else:
            hidden_out_TD, stack_out_TND = output
            payload_TND = self._commit_and_route(fwd_chunk_id, stack_out_TND, order_in)
            output_tuple = (hidden_out_TD, payload_TND)

        # flatten_args returns a list with detach=False; lists keep the checker on that overload.
        flatten_input_tensors: list[torch.Tensor] = list(
            flatten_args(composite_args)
        ) + list(flatten_args(composite_kwargs))
        # PyTorch owns this private bookkeeping; installed type information may lag.
        stage_base = cast(Any, self)
        stage_base._forward_chunk_states[
            fwd_chunk_id
        ] = stage_base._make_forward_chunk_state(output_tuple, flatten_input_tensors)

        if self._is_last_on_rank():
            store.release(fwd_chunk_id)
        return output

    def _retrieve_recv_grads(self, bwd_chunk_id: int):
        grads = super()._retrieve_recv_grads(bwd_chunk_id)
        if self.is_last:
            return grads
        layout = self.layout()
        grad_hidden, grad_delta = grads
        mine = set(layout.commits_at(self.stage_index))
        out_blocks = layout.delta_to_send(self.stage_index)
        committed = [j for j, b in enumerate(out_blocks) if b in mine]
        if not committed:
            return (grad_hidden, grad_delta)
        if grad_delta is None:
            raise RuntimeError(
                f"stage {self.stage_index} micro-batch {bwd_chunk_id}: no gradient "
                f"arrived for the payload carrying its own blocks "
                f"{[out_blocks[j] for j in committed]}"
            )
        grad_delta = grad_delta.clone()
        for j in committed:
            self._collect_into(grad_delta[:, j], bwd_chunk_id, out_blocks[j])
        return (grad_hidden, grad_delta)

    def _collect_into(self, grad_col_TD: torch.Tensor, mb: int, b: int) -> None:
        # Collect block b's deposits, one per later stage on this rank holding b;
        # each such stage needs a stack gradient: a layer, the aggregation or a sent delta.
        layout, store = self.layout(), self.store()
        deposit, count = store.collect(mb, b)
        expected = layout.deposits_expected(b, self.stage_index)
        if count != expected:
            raise RuntimeError(
                f"stage {self.stage_index} micro-batch {mb} block {b}: "
                f"{count} gradient deposit(s) but {expected} expected; a "
                "later stage on this rank did not run its backward"
            )
        if deposit is not None:
            grad_col_TD.add_(deposit)

    def backward_one_chunk(
        self,
        bwd_chunk_id: int,
        loss=None,
        full_backward: bool = True,
        last_backward=False,
    ):
        super().backward_one_chunk(
            bwd_chunk_id,
            loss=loss,
            full_backward=full_backward,
            last_backward=last_backward,
        )
        if not self.has_backward:
            # Forward-only pass (schedule.eval): no backward ran; drop the forward's bookkeeping.
            cast(Any, self)._forward_chunk_states.pop(bwd_chunk_id, None)
            self._order.pop(bwd_chunk_id, None)
            self._delta_in.pop(bwd_chunk_id, None)
            return
        if self.is_first:
            return
        grad_hidden, grad_stack = self.bwd_cache[bwd_chunk_id]
        self.bwd_cache[bwd_chunk_id] = self._route_input_grads(
            bwd_chunk_id, grad_hidden, grad_stack
        )

    def _route_input_grads(
        self,
        mb: int,
        grad_hidden_TD: torch.Tensor | None,
        grad_stack_TND: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The input gradients to send back: the received columns of the stack
        gradient, plus the deposits for them; the stored blocks' columns are
        deposited for the stages that brought them onto this rank."""
        store = self.store()
        order = self._order.pop(mb)
        delta_blocks = self._delta_in.pop(mb)
        like = grad_hidden_TD if grad_hidden_TD is not None else grad_stack_TND
        if like is None:
            raise RuntimeError(
                f"stage {self.stage_index}: backward produced no gradient for "
                "either input"
            )
        grad_delta, deposits = _split_stack_grad(
            grad_stack_TND, order, delta_blocks, like
        )
        for b, grad_TD in deposits.items():
            store.deposit(mb, b, grad_TD)
        for j, b in enumerate(delta_blocks):
            self._collect_into(grad_delta[:, j], mb, b)
        # Whether the previous stage expects a delta gradient comes from the receive metadata:
        # the assembled stack is a detached leaf, so autograd cannot tell.
        inputs_meta = self._stage_meta.inputs
        if (
            inputs_meta is None
            or len(inputs_meta) != 2
            or inputs_meta[1] is None
            or len(inputs_meta[1].shape) != 3
        ):
            raise RuntimeError(
                f"stage {self.stage_index}: the receive metadata should describe "
                f"(hidden, delta) with a [T, N, D] delta; got {inputs_meta}"
            )
        delta_needs_grad = inputs_meta[1].requires_grad
        if self._is_first_on_rank() and store.has_deposits(mb):
            raise RuntimeError(
                f"stage {self.stage_index} micro-batch {mb}: gradient "
                "deposits left uncollected after the rank's last backward"
            )
        return (
            grad_hidden_TD.contiguous() if grad_hidden_TD is not None else None,
            grad_delta if delta_needs_grad else None,
        )
