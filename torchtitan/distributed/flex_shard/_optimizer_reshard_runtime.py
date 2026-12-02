# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pipelined packed all-to-all redistribution execution.

The packed redistribution and asynchronous compute overlap are informed by
Canzona and its FSDP implementation:

- Canzona: https://arxiv.org/abs/2602.06079
- FSDP-Canzona: https://github.com/liangyuwang/FSDP-Canzona
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from types import ModuleType
from typing import Any, Generic, TypeAlias

import torch
from torch import Tensor

from ._optimizer_reshard_schedule import (
    _BucketPlan,
    _ItemT,
    _LocalBucketPlan,
    _PackedAllToAllSchedule,
    _RedistributionBucketPlan,
    _TensorRegion,
)


__all__: list[str] = []


_NUM_PIPELINE_SLOTS = 2


_BufferKey: TypeAlias = tuple[torch.device, torch.dtype]


@dataclass(slots=True)
class _BufferRequirements:
    storage_exchange_numel: int | None = None
    compute_exchange_numel: int | None = None
    compute_scratch_numel: int | None = None
    storage_scratch_numel: int | None = None

    def include_communication(
        self,
        *,
        storage_exchange_numel: int,
        compute_exchange_numel: int,
    ) -> None:
        self.storage_exchange_numel = max(
            self.storage_exchange_numel or 0,
            storage_exchange_numel,
        )
        self.compute_exchange_numel = max(
            self.compute_exchange_numel or 0,
            compute_exchange_numel,
        )

    def include_compute_scratch(self, numel: int) -> None:
        self.compute_scratch_numel = max(self.compute_scratch_numel or 0, numel)

    def include_storage_scratch(self, numel: int) -> None:
        self.storage_scratch_numel = max(self.storage_scratch_numel or 0, numel)


@dataclass(slots=True)
class _ReservedBuffers:
    storage_exchange: Tensor | None = None
    compute_exchange: Tensor | None = None
    # These remain separate because transfer-stream preparation/finalization
    # can overlap caller-stream compute within the same pipeline slot.
    compute_scratch: Tensor | None = None
    storage_scratch: Tensor | None = None


def _reserve_tensor(
    tensor: Tensor | None,
    *,
    numel: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Prepare a tensor's fixed capacity without retaining backing storage."""
    if tensor is None or tensor.numel() < numel:
        tensor = torch.empty(numel, dtype=dtype, device=device)
    if (storage := tensor.untyped_storage()).nbytes():
        storage.resize_(0)
    return tensor


def _reserved_view(tensor: Tensor | None, numel: int) -> Tensor:
    assert tensor is not None and tensor.numel() >= numel
    return tensor[:numel]


def _execute_packed_all_to_all(
    schedule: _PackedAllToAllSchedule,
    *,
    output: Tensor,
    input: Tensor,
) -> None:
    if not schedule.has_remote_transfers:
        output[: schedule.output_buffer_numel].copy_(
            input[: schedule.input_buffer_numel]
        )
        return
    torch.distributed.all_to_all_single(
        output[: schedule.output_buffer_numel],
        input[: schedule.input_buffer_numel],
        output_split_sizes=schedule.output_split_sizes,
        input_split_sizes=schedule.input_split_sizes,
        group=schedule.process_group,
    )


@dataclass(slots=True)
class _BufferSlot:
    buffers: dict[_BufferKey, _ReservedBuffers] = field(default_factory=dict)
    _tensors: tuple[Tensor, ...] = ()

    def reserve(
        self,
        requirements: dict[_BufferKey, _BufferRequirements],
    ) -> None:
        # Prepare capacities once; storage is grown on each run's caller stream.
        for (device, dtype), required in requirements.items():
            reserved = self.buffers.setdefault((device, dtype), _ReservedBuffers())
            if required.storage_exchange_numel is not None:
                reserved.storage_exchange = _reserve_tensor(
                    reserved.storage_exchange,
                    numel=required.storage_exchange_numel,
                    dtype=dtype,
                    device=device,
                )
            if required.compute_exchange_numel is not None:
                reserved.compute_exchange = _reserve_tensor(
                    reserved.compute_exchange,
                    numel=required.compute_exchange_numel,
                    dtype=dtype,
                    device=device,
                )
            if required.storage_scratch_numel is not None:
                reserved.storage_scratch = _reserve_tensor(
                    reserved.storage_scratch,
                    numel=required.storage_scratch_numel,
                    dtype=dtype,
                    device=device,
                )
            if required.compute_scratch_numel is not None:
                reserved.compute_scratch = _reserve_tensor(
                    reserved.compute_scratch,
                    numel=required.compute_scratch_numel,
                    dtype=dtype,
                    device=device,
                )
        self._tensors = tuple(
            tensor
            for reserved in self.buffers.values()
            for tensor in (
                reserved.storage_exchange,
                reserved.compute_exchange,
                reserved.compute_scratch,
                reserved.storage_scratch,
            )
            if tensor is not None
        )

    def allocate(self) -> None:
        """Regrow cached tensors on the current caller stream before use."""
        for tensor in self._tensors:
            size = tensor.numel() * tensor.element_size()
            if (storage := tensor.untyped_storage()).nbytes() != size:
                storage.resize_(size)

    def release(self) -> None:
        """Free accelerator storage, retaining host storage and tensor metadata."""
        for tensor in self._tensors:
            if (
                tensor.device.type != "cpu"
                and (storage := tensor.untyped_storage()).nbytes()
            ):
                storage.resize_(0)

    def communication_buffers(
        self, plan: _RedistributionBucketPlan[Any]
    ) -> tuple[Tensor, Tensor]:
        to_compute = plan.storage_to_compute_schedule
        to_storage = plan.compute_to_storage_schedule
        reserved = self.buffers[(plan.device, plan.compute_dtype)]
        return (
            _reserved_view(
                reserved.storage_exchange,
                max(
                    to_compute.input_buffer_numel,
                    to_storage.output_buffer_numel,
                ),
            ),
            _reserved_view(
                reserved.compute_exchange,
                max(
                    to_compute.output_buffer_numel,
                    plan.compute_to_storage_offset + to_storage.input_buffer_numel,
                ),
            ),
        )

    def compute_buffer(
        self,
        shape: torch.Size | tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        reserved = self.buffers[(device, dtype)]
        return _reserved_view(reserved.compute_scratch, math.prod(shape)).view(shape)

    def storage_partition_buffer(
        self,
        shape: torch.Size | tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        reserved = self.buffers[(device, dtype)]
        return _reserved_view(reserved.storage_scratch, math.prod(shape)).view(shape)


@dataclass(slots=True)
class _PipelineSlot:
    """Buffer ownership and reusable cross-stream handoff events."""

    buffers: _BufferSlot
    # Transfer producer -> compute consumer.
    compute_input_ready: torch.Event
    # Compute consumer -> transfer return/reuse.
    compute_done: torch.Event
    # Transfer finalization -> subsequent caller work.
    done: torch.Event


@dataclass(slots=True)
class _BucketWork(Generic[_ItemT]):
    plan: _RedistributionBucketPlan[_ItemT]
    slot: _PipelineSlot
    storage_buffer: Tensor
    compute_fragment_buffer: Tensor
    compute_future: Future[None] | None = None


@dataclass(slots=True)
class _CommunicationContext:
    device_handle: ModuleType
    transfer_stream: torch.Stream
    slots: tuple[_PipelineSlot, ...]

    @classmethod
    def create(
        cls,
        device: torch.device,
    ) -> _CommunicationContext:
        device_handle = torch.get_device_module(device)
        with device_handle.stream(device_handle.current_stream(device)):
            transfer_stream = device_handle.Stream(priority=0)

        def create_slot() -> _PipelineSlot:
            return _PipelineSlot(
                buffers=_BufferSlot(),
                compute_input_ready=device_handle.Event(),
                compute_done=device_handle.Event(),
                done=device_handle.Event(),
            )

        return cls(
            device_handle=device_handle,
            transfer_stream=transfer_stream,
            slots=tuple(create_slot() for _ in range(_NUM_PIPELINE_SLOTS)),
        )


def _include_compute_scratch_requirement(
    requirements: dict[_BufferKey, _BufferRequirements],
    item: _ItemT,
    local_tensor_spec: Callable[[_ItemT], tuple[torch.Size, torch.dtype, torch.device]],
) -> None:
    shape, dtype, device = local_tensor_spec(item)
    requirements.setdefault(
        (device, dtype), _BufferRequirements()
    ).include_compute_scratch(math.prod(shape))


class _BucketedRedistributionRuntime(Generic[_ItemT]):
    """Execute bucket plans with a rolling communication prefetch window.

    ``reserve_buffers`` prepares fixed-capacity tensors after planning or a
    replan. ``run`` allocates their backing storage on the caller stream, and
    ``release_buffers`` frees accelerator storage after transfer completion is
    ordered back to that caller; host storage stays allocated between updates.
    Tensor metadata and cross-stream events stay alive. One slot holds the
    current bucket and the other prefetches the next redistributed bucket.

    ``prepare`` writes an optimizer input into runtime-owned scratch, ``compute``
    updates its runtime-owned input in place, and ``finalize`` consumes a
    runtime-owned result before reuse. Callbacks run under the stream selected
    by the runtime and must not retain tensors, synchronize, or call
    ``Tensor.record_stream()``. The exception: a callback may synchronize when
    the compute buffers live on the host, because the runtime's CPU streams are
    no-ops and the gloo collectives already block the host.
    Local-only buckets stop lookahead. Their compute is submitted before
    preparing a later redistributed bucket; CPU offload uses one compute worker
    so the caller can overlap that computation with blocking Gloo collectives.

    Any exception is fatal: parameters or optimizer state may already be
    updated and communication may be in flight, so callers must not reuse this
    runtime or optimizer.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        offload_device: torch.device | None = None,
    ) -> None:
        # pyrefly: ignore [read-only]
        self._device = device
        self._context: _CommunicationContext | None = None
        self._local_slot = _BufferSlot()
        self._prefetcher = (
            _NsOffloadPrefetcher(offload_device) if offload_device is not None else None
        )

    def reserve_buffers(
        self,
        plans: Sequence[_BucketPlan[_ItemT]],
        *,
        local_tensor_spec: Callable[
            [_ItemT], tuple[torch.Size, torch.dtype, torch.device]
        ],
    ) -> None:
        """Prepare tensor capacities and events once per plan, without storage."""
        context = self._context
        created_context = False
        if context is None and any(
            isinstance(plan, _RedistributionBucketPlan) for plan in plans
        ):
            context = _CommunicationContext.create(self._device)
            created_context = True

        device_handle = (
            context.device_handle
            if context is not None
            else torch.get_device_module(self._device)
        )
        compute_stream = device_handle.current_stream(self._device)
        local_requirements: dict[_BufferKey, _BufferRequirements] = {}
        slot_requirements = tuple({} for _ in context.slots) if context else ()
        redistributed_index = 0
        for plan in plans:
            if isinstance(plan, _LocalBucketPlan):
                if self._prefetcher is None:
                    for item in plan.items:
                        _include_compute_scratch_requirement(
                            local_requirements,
                            item,
                            local_tensor_spec,
                        )
                continue

            assert context is not None
            requirements = slot_requirements[
                redistributed_index % len(slot_requirements)
            ]
            redistributed_index += 1
            to_compute = plan.storage_to_compute_schedule
            to_storage = plan.compute_to_storage_schedule
            wire_requirements = requirements.setdefault(
                (plan.device, plan.compute_dtype), _BufferRequirements()
            )
            storage_requirements = requirements.setdefault(
                (plan.device, plan.dtype), _BufferRequirements()
            )
            wire_requirements.include_communication(
                storage_exchange_numel=max(
                    to_compute.input_buffer_numel,
                    to_storage.output_buffer_numel,
                ),
                compute_exchange_numel=max(
                    to_compute.output_buffer_numel,
                    plan.compute_to_storage_offset + to_storage.input_buffer_numel,
                ),
            )
            participant = plan.group.local_participant
            for redistribution_plan in plan.redistribution_plans:
                storage_partition = redistribution_plan.storage_partition(participant)
                storage_requirements.include_storage_scratch(
                    math.prod(storage_partition.tensor_shape)
                )
                compute_partition = redistribution_plan.compute_partition(participant)
                if self._prefetcher is None and (
                    compute_numel := math.prod(compute_partition.tensor_shape)
                ):
                    wire_requirements.include_compute_scratch(compute_numel)
            if self._prefetcher is None:
                for item in plan.unredistributed_items:
                    _include_compute_scratch_requirement(
                        requirements,
                        item,
                        local_tensor_spec,
                    )

        self._local_slot.reserve(local_requirements)
        if context is not None:
            for slot, requirements in zip(
                context.slots, slot_requirements, strict=True
            ):
                slot.buffers.reserve(requirements)
            if created_context:
                for slot in context.slots:
                    slot.compute_input_ready.record(context.transfer_stream)
                    slot.compute_done.record(compute_stream)
                    slot.done.record(context.transfer_stream)
            self._context = context

    def release_buffers(self) -> None:
        """Release accelerator storage after run() orders transfer completion.

        Freed blocks can serve later eager allocations on their caller stream.
        This does not make them available to a separate CUDA-graph pool.
        Host storage, tensor metadata, communication resources, and plans remain owned.
        """
        self._local_slot.release()
        if self._prefetcher is not None:
            self._prefetcher.release()
        if self._context is not None:
            for slot in self._context.slots:
                slot.buffers.release()

    def run(
        self,
        plans: Sequence[_BucketPlan[_ItemT]],
        *,
        local_tensor_spec: Callable[
            [_ItemT], tuple[torch.Size, torch.dtype, torch.device]
        ],
        prepare: Callable[[_ItemT, Tensor], None],
        compute: Callable[[_ItemT, Tensor], None],
        finalize: Callable[[_ItemT, Tensor], None],
    ) -> None:
        context = self._context
        handle = (
            context.device_handle
            if context is not None
            else torch.get_device_module(self._device)
        )
        caller = handle.current_stream(self._device)
        self._local_slot.allocate()
        if context is not None:
            for slot in context.slots:
                slot.buffers.allocate()

        transfer_stream: torch.Stream | None = None
        completed = False
        previous: _BucketWork[_ItemT] | None = None
        prefetched: deque[_BucketWork[_ItemT]] = deque()
        next_plan_to_prefetch = 0
        redistributed_index = 0
        worker = (
            ThreadPoolExecutor(max_workers=1) if self._prefetcher is not None else None
        )
        local_futures: list[Future[None]] = []
        compute_bucket = (
            self._compute_bucket
            if worker is None
            else partial(worker.submit, self._compute_bucket)
        )
        compute_local = (
            self._compute_without_redistribution
            if worker is None
            else partial(worker.submit, self._compute_without_redistribution)
        )

        def prefetch_next(slot: _PipelineSlot) -> _BucketWork[_ItemT] | None:
            nonlocal next_plan_to_prefetch
            if next_plan_to_prefetch >= len(plans):
                return None
            next_plan = plans[next_plan_to_prefetch]
            if isinstance(next_plan, _LocalBucketPlan):
                return None
            next_plan_to_prefetch += 1
            assert context is not None and transfer_stream is not None
            return self._enqueue_storage_to_compute(
                next_plan,
                slot,
                context,
                prepare=prepare,
            )

        try:
            for plan_index, plan in enumerate(plans):
                if isinstance(plan, _LocalBucketPlan):
                    assert not prefetched
                    with handle.stream(caller):
                        local_future = compute_local(
                            plan.items,
                            self._local_slot,
                            local_tensor_spec=local_tensor_spec,
                            prepare=prepare,
                            compute=compute,
                            finalize=finalize,
                            prefetcher=self._prefetcher,
                        )
                    if local_future is not None:
                        local_futures.append(local_future)
                    next_plan_to_prefetch = plan_index + 1
                    continue

                assert context is not None
                if transfer_stream is None:
                    context.transfer_stream.wait_stream(caller)
                    transfer_stream = context.transfer_stream
                previous_work = previous
                pending_return = previous_work
                if prefetched:
                    assert previous_work is not None
                    work = prefetched.popleft()
                    assert work.plan is plan
                else:
                    slot = context.slots[redistributed_index % len(context.slots)]
                    if previous_work is not None and slot is previous_work.slot:
                        self._enqueue_compute_to_storage(
                            previous_work, context, finalize=finalize
                        )
                        pending_return = None
                    work = self._enqueue_storage_to_compute(
                        plan, slot, context, prepare=prepare
                    )
                    next_plan_to_prefetch = plan_index + 1

                if worker is None and pending_return is not None:
                    self._enqueue_compute_to_storage(
                        pending_return, context, finalize=finalize
                    )
                work.compute_future = compute_bucket(
                    work,
                    work.slot,
                    caller,
                    context,
                    local_tensor_spec=local_tensor_spec,
                    prepare=prepare,
                    compute=compute,
                    finalize=finalize,
                )
                if worker is not None and pending_return is not None:
                    self._enqueue_compute_to_storage(
                        pending_return, context, finalize=finalize
                    )
                if previous_work is not None:
                    self._release(previous_work, caller)
                previous = work
                redistributed_index += 1

                while len(prefetched) < len(context.slots) - 1:
                    slot = context.slots[
                        (redistributed_index + len(prefetched)) % len(context.slots)
                    ]
                    if future_work := prefetch_next(slot):
                        prefetched.append(future_work)
                    else:
                        break

            assert not prefetched
            if previous is not None:
                assert context is not None
                self._enqueue_compute_to_storage(previous, context, finalize=finalize)
                self._release(previous, caller)
            completed = True
        finally:
            if not completed and transfer_stream is not None:
                # This fatal-only cleanup intentionally has no isolated mock-stream
                # test to keep the unit-test footprint minimal. An exception makes
                # the optimizer and training job unrecoverable.
                # Preserve allocator lifetime ordering for work already queued
                # on either stream without suppressing the active exception.
                transfer_stream.wait_stream(caller)
                caller.wait_stream(transfer_stream)
            if worker is not None:
                try:
                    for future in local_futures:
                        future.result()
                finally:
                    worker.shutdown(wait=True)

    @staticmethod
    def _enqueue_storage_to_compute(
        plan: _RedistributionBucketPlan[_ItemT],
        slot: _PipelineSlot,
        context: _CommunicationContext,
        *,
        prepare: Callable[[_ItemT, Tensor], None],
    ) -> _BucketWork[_ItemT]:
        handle = context.device_handle
        transfer = context.transfer_stream
        with handle.stream(transfer):
            (
                storage_buffer,
                compute_fragment_buffer,
            ) = slot.buffers.communication_buffers(plan)
            work = _BucketWork(plan, slot, storage_buffer, compute_fragment_buffer)
            _prepare_redistributed(
                plan,
                slot.buffers,
                storage_buffer,
                prepare=prepare,
            )
            _execute_packed_all_to_all(
                plan.storage_to_compute_schedule,
                output=compute_fragment_buffer,
                input=storage_buffer,
            )
            slot.compute_input_ready.record(transfer)
        return work

    @torch.no_grad()
    def _compute_bucket(
        self,
        work: _BucketWork[_ItemT],
        slot: _PipelineSlot,
        caller_stream: torch.Stream,
        context: _CommunicationContext,
        *,
        local_tensor_spec: Callable[
            [_ItemT], tuple[torch.Size, torch.dtype, torch.device]
        ],
        prepare: Callable[[_ItemT, Tensor], None],
        compute: Callable[[_ItemT, Tensor], None],
        finalize: Callable[[_ItemT, Tensor], None],
    ) -> None:
        handle = context.device_handle
        with handle.stream(caller_stream):
            _BucketedRedistributionRuntime._compute_without_redistribution(
                work.plan.unredistributed_items,
                slot.buffers,
                local_tensor_spec=local_tensor_spec,
                prepare=prepare,
                compute=compute,
                finalize=finalize,
                prefetcher=self._prefetcher,
            )
            caller_stream.wait_event(slot.compute_input_ready)
            _compute_redistributed(
                work,
                slot.buffers,
                compute=compute,
                prefetcher=self._prefetcher,
            )
            slot.compute_done.record(caller_stream)

    @staticmethod
    def _enqueue_compute_to_storage(
        work: _BucketWork[_ItemT],
        context: _CommunicationContext,
        *,
        finalize: Callable[[_ItemT, Tensor], None],
    ) -> None:
        if work.compute_future is not None:
            work.compute_future.result()
        handle = context.device_handle
        transfer = context.transfer_stream
        with handle.stream(transfer):
            transfer.wait_event(work.slot.compute_done)
            _execute_packed_all_to_all(
                work.plan.compute_to_storage_schedule,
                output=work.storage_buffer,
                input=work.compute_fragment_buffer[
                    work.plan.compute_to_storage_offset :
                ],
            )
            _finalize_redistributed(work, work.slot.buffers, finalize=finalize)
            work.slot.done.record(transfer)

    @staticmethod
    def _release(work: _BucketWork[_ItemT], caller_stream: torch.Stream) -> None:
        caller_stream.wait_event(work.slot.done)

    @staticmethod
    @torch.no_grad()
    def _compute_without_redistribution(
        items: Sequence[_ItemT],
        slot: _BufferSlot,
        *,
        local_tensor_spec: Callable[
            [_ItemT], tuple[torch.Size, torch.dtype, torch.device]
        ],
        prepare: Callable[[_ItemT, Tensor], None],
        compute: Callable[[_ItemT, Tensor], None],
        finalize: Callable[[_ItemT, Tensor], None],
        prefetcher: _NsOffloadPrefetcher | None = None,
    ) -> None:
        if prefetcher is not None:
            prefetcher.run(
                [
                    _OffloadJob(
                        *local_tensor_spec(item)[:2],
                        partial(prepare, item),
                        partial(compute, item),
                        partial(finalize, item),
                    )
                    for item in items
                ]
            )
            return
        for item in items:
            shape, dtype, device = local_tensor_spec(item)
            prepared = slot.compute_buffer(shape, dtype=dtype, device=device)
            prepare(item, prepared)
            compute(item, prepared)
            finalize(item, prepared)


def _prepare_redistributed(
    plan: _RedistributionBucketPlan[_ItemT],
    slot: _BufferSlot,
    storage_buffer: Tensor,
    *,
    prepare: Callable[[_ItemT, Tensor], None],
) -> None:
    schedule = plan.storage_to_compute_schedule
    participant = plan.group.local_participant
    for index, (item, redistribution_plan) in enumerate(
        zip(
            plan.redistributed_items,
            plan.redistribution_plans,
            strict=True,
        )
    ):
        partition = redistribution_plan.storage_partition(participant)
        prepared = slot.storage_partition_buffer(
            partition.tensor_shape,
            dtype=plan.dtype,
            device=plan.device,
        )
        prepare(item, prepared)
        spans = schedule.input_spans_by_parameter[index]
        packed_views = tuple(
            storage_buffer[span.buffer_offset : span.buffer_offset + span.numel]
            for span in spans
        )
        prepared_views = tuple(
            _tensor_region_view(prepared, span.region).reshape(-1) for span in spans
        )
        _batched_copy_(packed_views, prepared_views)


def _compute_redistributed(
    work: _BucketWork[_ItemT],
    slot: _BufferSlot,
    *,
    compute: Callable[[_ItemT, Tensor], None],
    prefetcher: _NsOffloadPrefetcher | None = None,
) -> None:
    if prefetcher is not None:
        _offload_redistributed(work, compute=compute, prefetcher=prefetcher)
        return
    plan = work.plan
    participant = plan.group.local_participant
    to_compute = plan.storage_to_compute_schedule
    to_storage = plan.compute_to_storage_schedule
    returned_fragment_buffer = work.compute_fragment_buffer[
        plan.compute_to_storage_offset :
    ]
    for index, (item, redistribution_plan) in enumerate(
        zip(
            plan.redistributed_items,
            plan.redistribution_plans,
            strict=True,
        )
    ):
        partition = redistribution_plan.compute_partition(participant)
        if not math.prod(partition.tensor_shape):
            continue
        received_spans = to_compute.output_spans_by_parameter[index]
        compute_tensor = slot.compute_buffer(
            partition.tensor_shape,
            dtype=plan.compute_dtype,
            device=plan.device,
        )
        compute_views = tuple(
            _tensor_region_view(compute_tensor, span.region) for span in received_spans
        )
        received_views = tuple(
            work.compute_fragment_buffer[
                span.buffer_offset : span.buffer_offset + span.numel
            ].view(span.region.shape)
            for span in received_spans
        )
        _batched_copy_(compute_views, received_views)

        compute(item, compute_tensor)

        output_spans = to_storage.input_spans_by_parameter[index]
        packed_views = tuple(
            returned_fragment_buffer[
                span.buffer_offset : span.buffer_offset + span.numel
            ]
            for span in output_spans
        )
        compute_output_views = tuple(
            _tensor_region_view(compute_tensor, span.region).reshape(-1)
            for span in output_spans
        )
        _batched_copy_(packed_views, compute_output_views)


def _offload_redistributed(
    work: _BucketWork[_ItemT],
    *,
    compute: Callable[[_ItemT, Tensor], None],
    prefetcher: _NsOffloadPrefetcher,
) -> None:
    plan = work.plan
    participant = plan.group.local_participant
    to_compute = plan.storage_to_compute_schedule
    to_storage = plan.compute_to_storage_schedule
    returned_fragment_buffer = work.compute_fragment_buffer[
        plan.compute_to_storage_offset :
    ]
    jobs = []
    for index, (item, redistribution_plan) in enumerate(
        zip(
            plan.redistributed_items,
            plan.redistribution_plans,
            strict=True,
        )
    ):
        partition = redistribution_plan.compute_partition(participant)
        if not math.prod(partition.tensor_shape):
            continue
        received_spans = to_compute.output_spans_by_parameter[index]
        received_views = tuple(
            work.compute_fragment_buffer[
                span.buffer_offset : span.buffer_offset + span.numel
            ].view(span.region.shape)
            for span in received_spans
        )
        output_spans = to_storage.input_spans_by_parameter[index]
        packed_views = tuple(
            returned_fragment_buffer[
                span.buffer_offset : span.buffer_offset + span.numel
            ]
            for span in output_spans
        )

        def unpack(target, spans=received_spans, sources=received_views):
            _batched_copy_(
                tuple(_tensor_region_view(target, span.region) for span in spans),
                sources,
            )

        def pack(source, spans=output_spans, destinations=packed_views):
            _batched_copy_(
                destinations,
                tuple(
                    _tensor_region_view(source, span.region).reshape(-1)
                    for span in spans
                ),
            )

        jobs.append(
            _OffloadJob(
                partition.tensor_shape,
                plan.compute_dtype,
                unpack,
                partial(compute, item),
                pack,
            )
        )

    prefetcher.run(jobs)


def _finalize_redistributed(
    work: _BucketWork[_ItemT],
    slot: _BufferSlot,
    *,
    finalize: Callable[[_ItemT, Tensor], None],
) -> None:
    plan = work.plan
    participant = plan.group.local_participant
    schedule = work.plan.compute_to_storage_schedule
    for index, (item, redistribution_plan) in enumerate(
        zip(
            plan.redistributed_items,
            plan.redistribution_plans,
            strict=True,
        )
    ):
        partition = redistribution_plan.storage_partition(participant)
        update = slot.storage_partition_buffer(
            partition.tensor_shape,
            dtype=plan.dtype,
            device=plan.device,
        )
        spans = schedule.output_spans_by_parameter[index]
        update_views = tuple(_tensor_region_view(update, span.region) for span in spans)
        packed_views = tuple(
            work.storage_buffer[
                span.buffer_offset : span.buffer_offset + span.numel
            ].view(span.region.shape)
            for span in spans
        )
        _batched_copy_(update_views, packed_views)
        finalize(item, update)


def _batched_copy_(
    destinations: tuple[Tensor, ...],
    sources: tuple[Tensor, ...],
) -> None:
    """Copy aligned region views with a single foreach launch."""
    if len(destinations) != len(sources):
        raise ValueError("destinations and sources must have equal length")
    if not destinations:
        return
    if len(destinations) == 1:
        destinations[0].copy_(sources[0])
        return
    torch._foreach_copy_(destinations, sources)


def _tensor_region_view(tensor: Tensor, region: _TensorRegion) -> Tensor:
    view = tensor[
        tuple(
            slice(offset, offset + size)
            for offset, size in zip(region.offsets, region.shape, strict=True)
        )
    ]
    return view


@dataclass
class _OffloadJob:
    shape: torch.Size | tuple[int, ...]
    dtype: torch.dtype
    prepare: Callable[[Tensor], None]
    compute: Callable[[Tensor], None]
    finalize: Callable[[Tensor], None]


@dataclass
class _StagingSlot:
    ready: Any
    computed: Any
    done: Any
    buffers: dict[torch.dtype, tuple[Tensor, Tensor]] = field(default_factory=dict)
    device_buffer: Tensor | None = None


class _NsOffloadPrefetcher:
    """Use two staging slots; consume each result before its slot is reused."""

    _device: torch.device

    def __init__(self, device: torch.device) -> None:
        # pyrefly: ignore [read-only]
        self._device = device
        self.handle = torch.get_device_module(device)
        with self.handle.device(device):
            self.h2d = self.handle.Stream()
            self.compute = self.handle.current_stream(device)
            self.d2h = self.handle.Stream()
            self.slots = tuple(
                _StagingSlot(
                    self.handle.Event(), self.handle.Event(), self.handle.Event()
                )
                for _ in range(2)
            )

    @torch.no_grad()
    def run(self, jobs: Sequence[_OffloadJob]) -> None:
        if not jobs:
            return
        pending = deque()

        @torch.no_grad()
        def stage(index: int) -> tuple[_StagingSlot, Tensor, Tensor]:
            job = jobs[index]
            slot = self.slots[index % 2]
            with self.handle.device(self._device):
                if index >= 2:
                    slot.done.synchronize()
                size = math.prod(job.shape)
                buffers = slot.buffers.get(job.dtype)
                if buffers is None or buffers[0].numel() < size:
                    buffers = (
                        torch.empty(size, dtype=job.dtype, pin_memory=True),
                        torch.empty(size, dtype=job.dtype, pin_memory=True),
                    )
                    slot.buffers[job.dtype] = buffers
                device = slot.device_buffer
                if (
                    device is None
                    or device.dtype != job.dtype
                    or device.numel() < size
                ):
                    with self.handle.stream(self.compute):
                        device = torch.empty(
                            size, dtype=job.dtype, device=self._device
                        )
                    slot.device_buffer = device
                    # Reused compute-stream storage must be idle before H2D writes.
                    self.h2d.wait_stream(self.compute)
                source, output = (b[:size].view(job.shape) for b in buffers)
                device = device[:size].view(job.shape)
                job.prepare(source)
                with self.handle.stream(self.h2d):
                    device.copy_(source, non_blocking=True)
                    slot.ready.record(self.h2d)
                return slot, output, device

        def finish() -> None:
            job, slot, output = pending.popleft()
            slot.done.synchronize()
            job.finalize(output)

        # The executor is drained before buffers or callback captures can die.
        with self.handle.device(self._device), ThreadPoolExecutor(
            max_workers=1
        ) as worker:
            self.h2d.wait_stream(self.handle.current_stream(self._device))
            future = worker.submit(stage, 0)
            try:
                for index, job in enumerate(jobs):
                    assert future is not None
                    slot, output, device = future.result()
                    future = (
                        worker.submit(stage, index + 1)
                        if index + 1 < len(jobs)
                        else None
                    )
                    with self.handle.stream(self.compute):
                        self.compute.wait_event(slot.ready)
                        job.compute(device)
                        slot.computed.record(self.compute)
                    with self.handle.stream(self.d2h):
                        self.d2h.wait_event(slot.computed)
                        output.copy_(device, non_blocking=True)
                        slot.done.record(self.d2h)
                    pending.append((job, slot, output))
                    if len(pending) == 2:
                        finish()
                while pending:
                    finish()
            finally:
                try:
                    if future is not None:
                        future.result()
                finally:
                    # Also cover an exception between H2D and recording done.
                    self.h2d.synchronize()
                    self.compute.synchronize()
                    self.d2h.synchronize()

    def release(self) -> None:
        """Keep pinned host capacity, releasing accelerator storage after step."""
        for slot in self.slots:
            slot.device_buffer = None
