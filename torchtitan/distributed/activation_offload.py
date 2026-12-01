# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Eager CPU offloading of the activations remat retains for backward.

The storage backend of ``ActivationStorageManager`` (activation_storage.py):
the manager picks which storages to offload and calls this backend to move
them. Each call of a transformer block is one offload group.

- Forward: ``store`` queues a D2H copy on the offload stream. The GPU copy is
  freed at the end of the next block's forward, once the compute stream waits
  on the copy, so the copy overlaps that block's compute.
- Backward: a pre-hook on the autograd node of block ``i + 1``'s output queues
  group ``i``'s H2D reload on the reload stream, one block ahead. ``load``
  makes the compute stream wait on it.

GPU memory is allocated and freed on the compute stream, with explicit event
waits across streams (no ``record_stream``), as in FSDP2. Pinned host buffers
come from a pool reused in stream order (see _PinnedBufferPool), which keeps
the code CUDA-graph capturable. Groups live on the autograd graph, not on the
module, so several microbatches can be in flight (gradient accumulation,
pipeline parallelism). See torchtitan/distributed/ACTIVATION_OFFLOAD.md for the
design.
"""

import collections
import enum
import functools
import logging
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any, TYPE_CHECKING

import torch
import torch.nn as nn
import torch_remat as remat
from torch.distributed.fsdp import FSDPModule
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_flatten

from torchtitan.models.base.module import Module

if TYPE_CHECKING:
    from torchtitan.distributed.activation_remat import BlockRematPolicy


logger = logging.getLogger(__name__)


@dataclass
class OffloadStats:
    """Byte counts for one forward of one model part."""

    offloaded_bytes: int = 0
    # Offloaded but still referenced elsewhere when its GPU copy was dropped,
    # so the transfer freed no GPU memory; by block FQN and kind.
    still_resident_bytes: dict[str, int] = field(default_factory=dict)
    # Offloaded bytes by save region, or "block input".
    offloaded_bytes_by_region: dict[str, int] = field(default_factory=dict)


class _State(enum.Enum):
    # Original GPU tensor held; D2H copy queued.
    OFFLOADING = enum.auto()
    # GPU copy freed; only the pinned CPU copy remains.
    OFFLOADED = enum.auto()
    # H2D copy queued into a fresh GPU tensor, held until autograd frees the
    # payload. The CPU never learns when the copy completes; unpack makes the
    # compute stream wait on the reload event instead.
    RELOADING = enum.auto()


@dataclass(eq=False)
class _OffloadedStorage:
    """One offloaded storage: the state that ties the offload hooks
    together.

    The pack hook, the free point, the reload trigger and the unpack hook are
    separate callbacks, run by autograd and module hooks at different times,
    and none of them calls another; this object is how they hand off. Who
    holds it, and what each hook does to it, for group i (block i's call):

        autograd's saved variable:          group i (_OffloadGroup):
        _StoredView (dtype, size,           storages
        stride, storage_offset)                       |
                   | .storage                         |
                   v                                  v
        +-----------------------------------------------------+
        | _OffloadedStorage                                   |
        | state, device_tensor, host_buffer, reload_event     |
        +-----------------------------------------------------+
           |   |   |   |
           |   |   |   +-- fwd i: store -> OFFLOADING
           |   |   |       creates it holding the GPU storage, queues the
           |   |   |       D2H copy on the offload stream; the manager
           |   |   |       returns a _StoredView pointing to it
           |   |   |
           |   |   +------ end of fwd i+1: _free_gpu_copies -> OFFLOADED
           |   |           once the compute stream waits on the group's
           |   |           copy_done_event, drops device_tensor
           |   |
           |   +---------- before bwd i+1: reload trigger -> _reload
           |               -> RELOADING: allocates a new device_tensor,
           |               queues the H2D copy on the reload stream and
           |               records reload_event; the host buffer goes back
           |               to the pool
           |
           +-------------- bwd i: load, from the manager's unpack
                           the compute stream waits on reload_event, then
                           the manager rebuilds the tensor as a view of
                           device_tensor

    Several saves of the same storage, whole or partial views with any shape,
    stride or dtype, share one transfer of the whole storage; each save's
    ``_StoredView`` points here.

    Autograd frees it, and with it the reloaded GPU copy, when it frees the
    last saved variable viewing it.
    """

    # A flat uint8 tensor over the whole storage: the original storage while
    # OFFLOADING, None once OFFLOADED, and the reloaded copy once RELOADING.
    device_tensor: torch.Tensor | None
    # A view of a pinned host buffer (flat uint8) holding the storage's bytes.
    # Returned to the pool, and set to None, once the reload is queued.
    host_buffer: torch.Tensor | None
    # Why remat retained the tensor that first packed this storage.
    kind: remat.SavedTensorKind
    state: _State = _State.OFFLOADING
    # Recorded on the reload stream right after this storage's H2D copy. It
    # syncs the reload with its consumers on the GPU: load makes the compute
    # stream wait on it before backward reads the tensor, and the next D2H copy
    # into the same pinned buffer waits on it before overwriting the buffer.
    reload_event: torch.Event | None = None


@dataclass(eq=False)
class _OffloadGroup:
    """The storages offloaded by one call of one transformer block."""

    module_fqn: str
    storages: list[_OffloadedStorage] = field(default_factory=list)
    # Recorded on the offload stream when the block's forward returns, after
    # every D2H copy of this group was queued, and only those before it.
    copy_done_event: torch.Event | None = None


class _PinnedBufferPool:
    """Pinned host buffers owned by one offloader, reused in GPU stream order.

    How the caching host allocator recycles pinned memory, in eager mode:
    pinned memory belongs to the CPU, not to a CUDA stream. Each copy to or
    from it (``non_blocking``, H2D or D2H) tells the allocator, once queued,
    which stream used the block. When the tensor dies, ``free`` records an
    event on every stream that used the block and parks the block. A later
    request of a similar size finds the parked block and queries its events:
    once all have completed, no stream needs the block any more and it is
    handed out again. For an offloader running SPMD gradient accumulation,
    one set of buffers would serve every microbatch: freeing microbatch 1's
    buffers after its reload records events on the offload and reload
    streams, and those events have completed by the time microbatch 2 asks
    for buffers.

    Why that breaks under CUDA graph capture: querying an event is illegal
    while capturing (nothing runs yet, and the captured copies run again at
    every replay). So ``free`` during capture records no events; it gives the
    block to the captured graph for good, and nobody can reuse it, not even
    later in the same capture. With N microbatches in one graph, the graph
    holds N copies of the buffers where eager mode holds one. torchtitan
    captures the whole training step, so this would multiply pinned memory
    by the number of microbatches.

    What the pool does instead: it takes over the allocator's job. It
    acquires and releases buffers itself and orders reuse with an event
    dependency instead of a poll. ``release`` stores a buffer with the event
    of the reload (H2D copy) that last read it; ``acquire`` makes the stream
    of the next offload (D2H copy) into it wait on that event. A wait on an
    event is legal during capture and becomes an edge of the graph, so every
    replay orders the next microbatch's offload after the previous
    microbatch's reload, and one set of buffers serves all microbatches, as
    in eager mode.

    The edge exists only if one graph contains both the reload that releases
    a buffer and the offload that reuses it, since a replay reuses the host
    addresses recorded at capture. Both torchtitan graph modes, a whole
    forward_backward step and one microbatch group (with PP, a whole schedule
    step), meet this. Separate forward and backward graphs with several
    microbatches in flight would not: the next microbatch's forward replay
    would overwrite buffers not yet reloaded (see ACTIVATION_OFFLOAD.md).

    Buffers are keyed by power-of-two capacity, and a request gets a view of
    its first ``nbytes``, so saved tensors whose size varies from step to
    step (e.g. expert inputs under EP) share buffers instead of growing the
    pool every step. The caching host allocator rounds pinned allocations up
    to a power of two by default, so this usually costs no extra memory.
    """

    # TODO: enforce the graph boundary invariant above. Count captures with
    # torch.cuda.graphs.register_graph_capture_start_hook, record at acquire
    # whether a capture is running and which one, and raise at release when a
    # buffer acquired during a capture is released outside it.
    def __init__(self) -> None:
        # capacity -> free buffers of that capacity, oldest release first:
        # (buffer, event of its last read, recorded during capture).
        self._free: dict[
            int, collections.deque[tuple[torch.Tensor, torch.Event, bool]]
        ] = {}

    def acquire(self, nbytes: int, copy_stream: torch.cuda.Stream) -> torch.Tensor:
        """Return an ``nbytes`` view of a buffer that ``copy_stream`` may write
        once it is current."""
        # The smallest power of two >= nbytes; requesting exactly that makes
        # the caching host allocator's own rounding a no-op.
        capacity = 1 << max(nbytes - 1, 0).bit_length()
        free = self._free.get(capacity)
        if not free:
            return torch.empty(capacity, dtype=torch.uint8, pin_memory=True)[:nbytes]
        # Any free buffer is correct (the copy waits on its last read); the
        # oldest release is the least likely to stall the copy stream.
        buffer, last_read, recorded_during_capture = free.popleft()
        # An event recorded in the other mode (eager vs capture) cannot be
        # waited on, and its read is ordered anyway: torch.cuda.graph
        # synchronizes before capture, and a replay runs on the compute
        # stream, which the copy stream waits on before each copy.
        if recorded_during_capture == torch.cuda.is_current_stream_capturing():
            copy_stream.wait_event(last_read)
        return buffer[:nbytes]

    def release(self, view: torch.Tensor, last_read: torch.Event) -> None:
        """Return the buffer behind a view from ``acquire``."""
        # acquire returns a slice of a whole buffer: its base, of the capacity.
        buffer = view._base
        assert buffer is not None
        self._free.setdefault(buffer.nbytes, collections.deque()).append(
            (buffer, last_read, torch.cuda.is_current_stream_capturing())
        )


class ActivationCpuOffload:
    """CPU offload of retained activations for the transformer blocks of one
    model part.

    Created by ``ActivationStorageManager``, which owns the saved-tensor hooks
    and asks this class three things: whether it offloads a save
    (``selects``), to offload a storage (``store``), and for a storage's bytes
    back (``load``). The timing is this class's own: its forward hooks on the
    model part and on every checkpointed block record each group's copy-done
    event, free the previous group and install its reload trigger.

    Groups chain in the order blocks run, not by FQN: each block's forward
    frees the previous block's group and installs its reload trigger. An
    encoder that runs before the decoder blocks therefore chains into them,
    and its last block is freed and reloaded around decoder block 0.
    """

    def __init__(self, model_part: nn.Module) -> None:
        # One stream per copy direction: one microbatch's offload and
        # another's reload can run at once (sharing host bandwidth, see
        # ACTIVATION_OFFLOAD.md), and a reload never queues behind an offload.
        self._offload_stream = torch.cuda.Stream()
        self._reload_stream = torch.cuda.Stream()
        self._host_buffers = _PinnedBufferPool()
        # FSDP2's all-gather copy-in stream, which reloads also wait on (see
        # _reload). Set at each model-part forward: fully_shard runs after
        # this class is created.
        self._fsdp_copy_in_stream: torch.Stream | None = None
        # The group whose block forward is running.
        self._current_group: _OffloadGroup | None = None
        # The previous group of this model-part forward, not freed yet: its
        # free point and reload trigger come at the end of the next group's
        # forward (or of the model part's).
        self._previous_group: _OffloadGroup | None = None
        # A reload trigger not registered yet: (block output, group to
        # reload). Registered one block later, so that when the last block's
        # output is also the model part's, the last group's trigger is
        # registered first and its reload, which backward needs first, is
        # queued first (hooks on one autograd node fire in registration order).
        self._pending_trigger: tuple[Any, _OffloadGroup] | None = None
        # Stats of the latest (or in-progress) forward of this model part.
        self.forward_stats = OffloadStats()
        self._logged_summary = False
        self._hooked_blocks = False
        model_part.register_forward_pre_hook(self._model_part_pre_forward)
        model_part.register_forward_hook(self._model_part_post_forward)

    def _hook_blocks(self, model_part: nn.Module) -> None:
        """Hook every block under ``model_part`` that apply checkpointed.

        Runs at the first forward, after fully_shard, so the post-hook is
        prepended to run before FSDP2's (which reshards).
        """
        for module in model_part.modules():
            if isinstance(module, Module) and module._remat_block_fqn:
                module.register_forward_pre_hook(
                    functools.partial(self._group_pre_forward, module._remat_block_fqn)
                )
                module.register_forward_hook(
                    self._group_post_forward, prepend=True, always_call=True
                )
        self._hooked_blocks = True

    # ------------------------------------------------------------ forward
    def _model_part_pre_forward(self, module: nn.Module, args: Any) -> None:
        """Model-part pre-forward hook: reset the per-forward state."""
        if not self._hooked_blocks:
            self._hook_blocks(module)
        self._previous_group = None
        self._pending_trigger = None
        self.forward_stats = OffloadStats()
        # FSDP2's root pre-forward, prepended, has already run its lazy init.
        self._fsdp_copy_in_stream = (
            module.get_all_gather_copy_in_stream()
            if isinstance(module, FSDPModule)
            else None
        )

    def _group_pre_forward(self, fqn: str, module: nn.Module, args: Any) -> None:
        """Block pre-forward hook: open the block's offload group."""
        # Under remat, the checkpoint's replay in backward calls the block's
        # forward again; that replay saves nothing to offload.
        if not torch.is_grad_enabled() or remat.is_recomputing():
            return
        assert (
            self._current_group is None
        ), f"transformer block {fqn} started inside {self._current_group.module_fqn}"
        self._current_group = _OffloadGroup(module_fqn=fqn)

    @staticmethod
    def selects(region: str, policy: "BlockRematPolicy") -> bool:
        """Whether ``policy`` offloads a save from ``region`` ("block input"
        for a checkpoint input)."""
        if region == "block input":
            return policy.offload_block_input
        return any(fnmatch(region, pattern) for pattern in policy.offload_regions)

    def store(
        self,
        storage: torch.UntypedStorage,
        kind: remat.SavedTensorKind,
        region: str,
    ) -> _OffloadedStorage:
        """Queue the D2H copy of ``storage``, first saved from ``region`` in
        the running block, and return its record."""
        group = self._current_group
        assert group is not None, "store called outside a hooked block's forward"
        device_tensor = torch.empty(0, dtype=torch.uint8, device=storage.device)
        device_tensor.set_(storage)
        host_buffer = self._host_buffers.acquire(storage.nbytes(), self._offload_stream)
        # Start the copy only after the compute stream has produced the tensor.
        self._offload_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._offload_stream):
            host_buffer.copy_(device_tensor, non_blocking=True)
        stats = self.forward_stats
        stats.offloaded_bytes += storage.nbytes()
        by_region = stats.offloaded_bytes_by_region
        by_region[region] = by_region.get(region, 0) + storage.nbytes()
        offloaded = _OffloadedStorage(
            device_tensor=device_tensor, host_buffer=host_buffer, kind=kind
        )
        group.storages.append(offloaded)
        return offloaded

    def _group_post_forward(self, module: nn.Module, args: Any, output: Any) -> None:
        """Block post-forward hook: record the group's copy-done event; free
        the previous group (its free point) and install the previous group's
        reload trigger on this block's output."""
        group = self._current_group
        # No group was opened: grad disabled, or remat's replay.
        if group is None:
            return
        self._current_group = None
        if group.storages:
            # Queued after this group's D2H copies, so the event completes
            # once they all finish. The free point makes the compute stream
            # wait on it before dropping the group's GPU copies.
            group.copy_done_event = self._offload_stream.record_event()
        previous, self._previous_group = self._previous_group, group
        if previous is not None:
            # Group i - 1's copies had group i's forward to finish.
            self._free_gpu_copies(previous)
            # Group i's output triggers the reload of group i - 1.
            self._register_pending_trigger()
            self._pending_trigger = (output, previous)

    def _model_part_post_forward(
        self, module: nn.Module, args: Any, output: Any
    ) -> None:
        """Model-part post-forward hook: free the last group and install its
        reload trigger on the model part's output; log the first forward's
        stats."""
        # The last group runs first in backward, so the model part's output
        # triggers its reload. Only the loss (or, on a non-last pipeline
        # stage, the gradient's arrival) separates this from its backward, so
        # the free and the reload barely overlap compute; a recipe can keep
        # the last block on GPU with a BlockRematOverride.
        last_group = self._previous_group
        if last_group is not None:
            self._previous_group = None
            self._free_gpu_copies(last_group)
            self._prefetch_on_grad(output, group_to_reload=last_group)
        self._register_pending_trigger()
        if not self._logged_summary and torch.is_grad_enabled():
            self._logged_summary = True
            self._log_first_forward_summary()

    def _log_first_forward_summary(self) -> None:
        stats = self.forward_stats
        logger.info(
            "Activation offloading, first forward of this model part: "
            "offloaded %.1f MiB %s",
            stats.offloaded_bytes / 2**20,
            {
                k: f"{v / 2**20:.1f} MiB"
                for k, v in stats.offloaded_bytes_by_region.items()
            },
        )
        if stats.still_resident_bytes:
            logger.warning(
                "Activation offloading copied %.1f MiB to CPU that stayed "
                "resident on GPU because another reference held its storage "
                "(e.g. a saved partial view kept on GPU). These copies cost "
                "bandwidth without saving memory: %s",
                sum(stats.still_resident_bytes.values()) / 2**20,
                {
                    k: f"{v / 2**20:.1f} MiB"
                    for k, v in stats.still_resident_bytes.items()
                },
            )

    def _register_pending_trigger(self) -> None:
        if self._pending_trigger is not None:
            output, group = self._pending_trigger
            self._pending_trigger = None
            self._prefetch_on_grad(output, group_to_reload=group)

    def _free_gpu_copies(self, group: _OffloadGroup) -> None:
        if not group.storages:
            return
        assert group.copy_done_event is not None
        # The compute stream owns the GPU memory: without this wait the
        # allocator could hand it to later compute while the copy reads it.
        # This group's event, not the whole offload stream, so later groups'
        # copies do not delay compute.
        torch.cuda.current_stream().wait_event(group.copy_done_event)
        for offloaded in group.storages:
            if offloaded.state is _State.OFFLOADING:
                assert offloaded.device_tensor is not None
                nbytes = offloaded.device_tensor.untyped_storage().nbytes()
                # device_tensor still has the storage's size at pack.
                if nbytes < offloaded.device_tensor.numel():
                    raise RuntimeError(
                        "Activation offloading: a storage saved in "
                        f"{group.module_fqn} ({offloaded.kind.name}) was freed "
                        "(resized) by something other than autograd before "
                        "its copy to CPU was known to finish, so the copy may "
                        "have read reused memory. Storages managed elsewhere, "
                        "e.g. FSDP2's unsharded parameter data, cannot be "
                        "offloaded."
                    )
                storage = StorageWeakRef(offloaded.device_tensor.untyped_storage())
                # The free: pack replaced each saved tensor with a
                # _StoredView, so this is the only reference to the GPU
                # storage, and dropping it returns the memory to the caching
                # allocator on the compute stream, unless something else
                # still holds the storage.
                offloaded.device_tensor = None
                offloaded.state = _State.OFFLOADED
                if not storage.expired():
                    resident = self.forward_stats.still_resident_bytes
                    source = f"{group.module_fqn} {offloaded.kind.name}"
                    resident[source] = resident.get(source, 0) + nbytes

    # ----------------------------------------------------------- backward
    def _prefetch_on_grad(self, output: Any, *, group_to_reload: _OffloadGroup) -> None:
        """Install a backward trigger: reload ``group_to_reload`` once
        ``output``'s gradient is ready.

        The hook is registered during forward and fires during backward. For
        group ``i``, ``output`` is its module's output ``out_i`` and
        ``group_to_reload`` is group ``i - 1``::

            forward (hook registered)          backward (hook fires)
            -------------------------          ---------------------
            module i-1 fwd: packs group i-1
            module i fwd -> out_i
              _prefetch_on_grad(out_i,         grad of out_i ready
                group_to_reload=group i-1) -->   hook: queue H2D of group i-1
                                                 on the reload stream
                                               module i bwd (recompute, grads)
                                                 overlaps the H2D copy
                                               module i-1 bwd: unpack waits on
                                                 group i-1's reload event

        The model part's output gets the trigger for the last group, since
        the last group runs first in backward. This is the same pre-backward
        point FSDP2 uses to prefetch parameters. Several outputs share one
        trigger, which fires once.

        Background: the autograd engine runs backward one node at a time (a
        ``grad_fn``, or ``AccumulateGrad`` for a leaf), and calls a node's
        hooks in a fixed order (``call_function`` in
        torch/csrc/autograd/engine.cpp)::

            gradients of the node's outputs arrive (summed)
            1. tensor pre-hooks    Tensor.register_hook on a tensor it produced
            2. retains_grad hooks  Tensor.retain_grad
            3. node pre-hooks      grad_fn.register_prehook
            4. the node itself     gradients with respect to its inputs
            5. node post-hooks     grad_fn.register_hook

        The order is by kind; hooks of one kind run in registration order.

        The trigger is a node pre-hook on ``out_i.grad_fn`` (step 3) so that
        it runs after FSDP2's pre-backward for block ``i``, a tensor hook on
        ``out_i`` (step 1), whichever was registered first. That hook
        unshards block ``i``: its copy-out on the compute stream starts with
        a small H2D copy of ``split_with_sizes_copy``'s metadata, and the
        reload, which waits on the compute stream (and on FSDP2's copy-in
        stream, see _reload), queues behind it. Queued first, the reload could hold that copy, and block ``i``'s backward,
        in the copy engine (H100, pytorch/torchtitan#467). A module backward
        pre-hook would also fire before FSDP2's, and it wraps the outputs in
        a custom autograd Function, so an in-place update of an output
        raises.
        """

        def hook(grad_outputs: tuple[torch.Tensor | None, ...]) -> None:
            self._reload_group(group_to_reload)

        # Like FSDP2, hook every output: the first gradient to arrive starts
        # the reload. Later firings do nothing (see _reload_group).
        for tensor in tree_flatten(output)[0]:
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                assert tensor.grad_fn is not None, (
                    "an offloaded block returned a leaf tensor, which has no "
                    "autograd node for the reload trigger"
                )
                # Not tensor.register_hook: a node pre-hook runs after FSDP2's
                # tensor hook on the same output (see the order above).
                tensor.grad_fn.register_prehook(hook)

    def _reload_group(self, group: _OffloadGroup) -> None:
        """Queue the H2D reload of every still-offloaded storage of ``group``.

        Idempotent, so triggers can race: the first reloads, later calls find
        the group empty.
        """
        # Pack order suits the replay, which reads the block input and then
        # the SAVE_OUTPUTs in that order. TODO: for offload_regions, queue
        # BACKWARD tensors last and in reverse, since only the gradient pass
        # after the replay reads them; matters only when reloads barely
        # finish in time.
        for offloaded in group.storages:
            if offloaded.state is _State.OFFLOADED:
                self._reload(offloaded)
        # Autograd keeps the trigger, and so this group, alive while the
        # graph is referenced (e.g. by a loss kept for logging). Dropping the
        # group's references leaves autograd's payloads as the only owners,
        # so each reloaded copy is freed with its saved tensor.
        group.storages.clear()

    def _reload(self, offloaded: _OffloadedStorage) -> None:
        host_buffer = offloaded.host_buffer
        assert host_buffer is not None
        # Allocated on the compute stream, so freed in its order. The reload
        # stream waits on the compute stream, which orders the copy after this
        # allocation and after FSDP2's copy-out (see _prefetch_on_grad).
        device_tensor = torch.empty_like(host_buffer, device="cuda")
        self._reload_stream.wait_stream(torch.cuda.current_stream())
        if self._fsdp_copy_in_stream is not None:
            # Parameters first: FSDP2's pre-backward queued the previous
            # block's copy-in (its H2D shard copies under CPU offload) just
            # before this trigger. Loaded first, their all-gather overlaps
            # this reload instead of following both. An idle-stream wait when
            # FSDP2 unshards on the current stream.
            self._reload_stream.wait_stream(self._fsdp_copy_in_stream)
        with torch.cuda.stream(self._reload_stream):
            device_tensor.copy_(host_buffer, non_blocking=True)
            offloaded.reload_event = self._reload_stream.record_event()
        # The next D2H copy into this buffer waits on the reload event.
        self._host_buffers.release(host_buffer, offloaded.reload_event)
        offloaded.host_buffer = None
        offloaded.device_tensor = device_tensor
        offloaded.state = _State.RELOADING

    def load(self, offloaded: _OffloadedStorage) -> torch.Tensor:
        """The whole storage on GPU, as a flat uint8 tensor, once the compute
        stream may read it."""
        if offloaded.state is _State.OFFLOADED:
            # The trigger on the next block's output (or the model part's)
            # fires when that output receives a gradient, before this block's
            # backward can start.
            raise RuntimeError(
                "Activation offloading: backward read an offloaded "
                f"{offloaded.kind.name} tensor that no reload trigger reloaded. "
                "The trigger fires when the next block's output receives a "
                "gradient; an output that gets no gradient leaves the previous "
                "block's activations on CPU."
            )
        if offloaded.state is _State.RELOADING:
            assert offloaded.reload_event is not None
            torch.cuda.current_stream().wait_event(offloaded.reload_event)
        # Otherwise still OFFLOADING: the GPU copy has not been freed yet.
        assert offloaded.device_tensor is not None
        return offloaded.device_tensor
