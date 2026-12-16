# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import weakref
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.optim import Optimizer

from torchtitan.distributed.fsdp_lifecycle import fsdp_units
from torchtitan.distributed.utils import as_dtensor_like, get_local_tensor

if TYPE_CHECKING:
    from .optimizer import Adam, AdamW


def _aligned(nbytes: int) -> int:
    """Round up to the caching allocator's 512-byte alignment.

    Each moment's slot view then starts where a separate allocation would, so
    the fused kernel keeps its vectorized loads.
    """
    return (nbytes + 511) // 512 * 512


@dataclass(kw_only=True, slots=True)
class _StagedMoment:
    """A moment kept in pinned host memory that the update stages on the device."""

    optimizer: Optimizer
    param: torch.Tensor
    key: str
    # The CUDA view of the pinned memory that the optimizer state keeps.
    state: torch.Tensor
    # The pinned CPU tensor (the local shard), which copy engines read and write.
    host: torch.Tensor
    # Where the update reads and writes the moment: a view of the unit's slot,
    # and that view wrapped like ``state``.
    slot_view: torch.Tensor
    staged_state: torch.Tensor


@dataclass(kw_only=True, slots=True)
class _Unit:
    """Parameters whose update one forward pre-hook waits for."""

    modules: list[nn.Module]
    params: list[nn.Parameter]
    # Units (this one included) whose parameters may be read when the forward
    # of ``modules`` starts: its own all-gather and its forward prefetches.
    waits_for: list[int] = field(default_factory=list)
    # Per optimizer, the unit's parameters in each param group.
    param_subsets: list[tuple[Optimizer, list[list[nn.Parameter]]]] = field(
        default_factory=list
    )
    # Recorded after the unit's update. On CUDA an external event, so a forward
    # captured in a CUDA graph waits for each replay's preceding update.
    # TODO: Use ``stream.wait_event`` once ``torch.Stream.wait_event`` stops
    # ignoring a ``torch.cuda.Event``; until then wait with ``event.wait(stream)``.
    # https://github.com/pytorch/pytorch/issues/207735
    event: torch.Event = field(default_factory=torch.Event)
    pending: bool = False
    # Gradients the update reads, kept alive until a stream that may reuse
    # their memory has waited for ``event``.
    grads: list[torch.Tensor] = field(default_factory=list)
    # Moments in pinned host memory, copied into slot ``slot`` before the
    # update and back after it.
    staged: list[_StagedMoment] = field(default_factory=list)
    slot: int = 0
    copied_in: torch.Event = field(default_factory=torch.Event)


def _units(model: nn.Module) -> list[_Unit]:
    """Split the model's parameters into units, in module registration order."""
    if isinstance(model, FSDPModule):
        return [
            _Unit(modules=modules, params=params, waits_for=[index, *prefetches])
            for index, (modules, params, prefetches) in enumerate(fsdp_units(model))
        ]
    if any(isinstance(m, FSDPModule) for m in model.modules()):
        # Their all-gathers would not wait for the update.
        raise ValueError(
            "overlap_update_with_forward requires fully_shard on the model root "
            "when a submodule uses FSDP."
        )
    # Without FSDP (one device): the model's own parameters, then each child,
    # or each entry of a ModuleDict / ModuleList child (a transformer block).
    modules: list[nn.Module] = [model]
    for child in model.children():
        if isinstance(child, (nn.ModuleDict, nn.ModuleList)):
            modules.extend(child.children())
        else:
            modules.append(child)
    owner: dict[nn.Parameter, int] = {}
    units: list[_Unit] = []
    for module in modules:
        params = list(module.parameters(recurse=module is not model))
        index = len(units)
        owned = [p for p in params if p not in owner]
        owner.update((p, index) for p in owned)
        # A tied parameter belongs to its first unit; later users wait for it.
        waits_for = sorted({index, *(owner[p] for p in params)})
        units.append(_Unit(modules=[module], params=owned, waits_for=waits_for))
    return units


class UpdateOverlap:
    """Run Adam/AdamW updates on a side stream, overlapping the next forward.

    ``issue`` launches the same optimizer steps ``OptimizersContainer.step``
    would, one unit at a time, and records an event per unit. A unit is an FSDP
    unit, or without FSDP a top-level child module. A forward pre-hook on each
    unit makes the current stream and FSDP's all-gather copy-in stream wait for
    the units its forward reads: itself and, under FSDP, the units it
    prefetches. So unit k's forward of the next step waits for unit k's update,
    not for the whole update. ``state_dict`` and ``load_state_dict`` of the
    model and the optimizers first block until the whole update is done.

    The units are updated in module registration order. The first step checks
    that the units' forwards first run in that order: a unit registered late
    but run early (e.g. a vision encoder registered after the decoder) would
    wait for most of the update.

    Only a unit's forward pre-hook waits for its update. Code that reads a
    unit's parameters before that hook runs, such as an explicit ``unshard()``,
    must first run the forward of another module of the same unit: the
    ``lm_head.unshard()`` in ``fsdp_partial_backwards`` (``ChunkedLossWrapper``)
    is safe because ``lm_head`` shares its FSDP unit with the final norm (or the
    embedding when weights are tied), whose forward runs first.

    Moments kept in pinned host memory are staged: a copy engine copies a
    unit's moments into one of two device slots, the update runs on them, and
    another copy engine writes them back, while the next unit's moments come in.
    Copy engines leave the SMs to the forward; the forward waits only for the
    update, not for the write-back.

    Each parameter goes through the same fused kernel with the same inputs, so
    parameters and optimizer state are bitwise identical to the default step.
    Gradient clipping still finishes before the update starts.

    Args:
        model: The model the optimizers update.
        optimizers: The Adam/AdamW optimizers.
        persistent_gradients: Whether gradients persist across steps, as with
            accelerator graphs per microbatch group, which zero them in place.
            Then the update stream zeroes each unit's gradients after its update
            reads them, and ``OptimizersContainer.zero_grad`` requires
            ``set_to_none=False`` and leaves them alone.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizers: list[Adam | AdamW],
        *,
        persistent_gradients: bool,
    ) -> None:
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is None:
            raise ValueError("overlap_update_with_forward requires an accelerator.")
        self.model = model
        self.units = _units(model)
        if isinstance(model, FSDPModule):
            lm_head = getattr(model, "lm_head", None)
            # fsdp_partial_backwards unshards lm_head without its forward
            # pre-hook (see the class docstring).
            assert lm_head is None or all(
                unit.modules != [lm_head] for unit in self.units
            ), "overlap_update_with_forward requires lm_head to share its FSDP unit."
        unit_of: dict[torch.Tensor, _Unit] = {
            param: unit for unit in self.units for param in unit.params
        }
        model_params = {param: name for name, param in model.named_parameters()}
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if param in unit_of:
                        continue
                    if param in model_params:
                        raise ValueError(
                            "overlap_update_with_forward requires every optimized "
                            "parameter to be managed by an FSDP unit, but "
                            f"{model_params[param]} is not: FSDP ignored_params are "
                            "not supported."
                        )
                    raise ValueError(
                        "overlap_update_with_forward requires every optimized "
                        "parameter to belong to the model."
                    )
            for unit in self.units:
                subsets = [
                    [p for p in group["params"] if unit_of[p] is unit]
                    for group in optimizer.param_groups
                ]
                if any(subsets):
                    unit.param_subsets.append((optimizer, subsets))
        device = torch.device(
            accelerator.type, torch.accelerator.current_device_index()
        )
        if device.type == "cuda":
            for unit in self.units:
                unit.event = torch.cuda.Event(external=True)
        self.stream = torch.Stream(device=device)
        # A wait on an event never recorded is a no-op that capture would not
        # turn into a node, so record each event once.
        for unit in self.units:
            unit.event.record(self.stream)
        self.last_event: torch.Event | None = None
        self.persistent_gradients = persistent_gradients
        # Units in the order their forward pre-hooks first run, until the first
        # update checks it.
        self._first_forward: list[int] | None = []
        self._init_staging(optimizers, unit_of, device)
        # The update's streams write parameters, moments and slots that the
        # caching allocator would hand out again once this object, the model
        # and the optimizers are freed. Wait for them first. Skipped at exit.
        weakref.finalize(self, torch.accelerator.synchronize, device).atexit = False
        for index, unit in enumerate(self.units):
            for module in unit.modules:
                # prepend=True runs this before FSDP's pre-forward hook, which
                # issues the unit's all-gather and its prefetches.
                module.register_forward_pre_hook(
                    functools.partial(self._wait_for_units, index, unit.waits_for),
                    prepend=True,
                )
        model.register_state_dict_pre_hook(lambda *args: self.wait())
        model.register_load_state_dict_pre_hook(lambda *args: self.wait())
        for optimizer in optimizers:
            optimizer.register_state_dict_pre_hook(lambda *args: self.wait())
            # prepend=True: wait before other hooks copy into the moments.
            optimizer.register_load_state_dict_pre_hook(
                lambda *args: self.wait(), prepend=True
            )

    def _init_staging(
        self,
        optimizers: list[Adam | AdamW],
        unit_of: dict[torch.Tensor, _Unit],
        device: torch.device,
    ) -> None:
        """Allocate two slots for the largest unit's pinned host moments."""
        pinned: dict[int, list[tuple[Optimizer, torch.Tensor, str, torch.Tensor]]] = {}
        for optimizer in optimizers:
            for param, moments in optimizer.cpu_moments.items():
                for key, cpu_moment in moments.items():
                    pinned.setdefault(id(unit_of[param]), []).append(
                        (optimizer, param, key, get_local_tensor(cpu_moment))
                    )
        staged_units = [unit for unit in self.units if id(unit) in pinned]
        slot_bytes = max(
            (
                sum(_aligned(host.nbytes) for *_, host in pinned[id(u)])
                for u in staged_units
            ),
            default=0,
        )
        self.slots = [
            torch.empty(slot_bytes, dtype=torch.uint8, device=device)
            for _ in range(2 if staged_units else 0)
        ]
        # Consecutive staged units alternate between the slots, so one unit's
        # moments come in while the previous unit's are written back.
        for index, unit in enumerate(staged_units):
            unit.slot = index % 2
            offset = 0
            for optimizer, param, key, host in pinned[id(unit)]:
                slot_view = (
                    self.slots[unit.slot][offset : offset + host.nbytes]
                    .view(host.dtype)
                    .view(host.shape)
                )
                offset += _aligned(host.nbytes)
                unit.staged.append(
                    _StagedMoment(
                        optimizer=optimizer,
                        param=param,
                        key=key,
                        state=optimizer.state[param][key],
                        host=host,
                        slot_view=slot_view,
                        staged_state=as_dtensor_like(param, slot_view),
                    )
                )
        self.copy_in_stream = torch.Stream(device=device)
        self.copy_out_stream = torch.Stream(device=device)
        # Recorded when a slot's last write-back is done and it may be refilled.
        self.slot_free = [torch.Event() for _ in self.slots]
        self.last_copy_out: torch.Event | None = None

    def _copy_in(self, unit: _Unit) -> None:
        """Copy the unit's pinned host moments into its slot, on a copy engine."""
        with self.copy_in_stream:
            self.copy_in_stream.wait_event(self.slot_free[unit.slot])
            for moment in unit.staged:
                moment.slot_view.copy_(moment.host, non_blocking=True)
            unit.copied_in.record(self.copy_in_stream)

    def _copy_out(self, unit: _Unit) -> None:
        """Write the unit's updated moments back to pinned host memory."""
        with self.copy_out_stream:
            unit.event.wait(self.copy_out_stream)
            for moment in unit.staged:
                moment.host.copy_(moment.slot_view, non_blocking=True)
            self.slot_free[unit.slot].record(self.copy_out_stream)
            self.last_copy_out = self.slot_free[unit.slot]

    def _check_forward_order(self, order: list[int]) -> None:
        """Raise if the first forward ran the units out of registration order."""
        for earlier, later in zip(order, order[1:]):
            if later < earlier:
                names = {m: name or "<root>" for name, m in self.model.named_modules()}

                def label(index: int) -> str:
                    return ", ".join(names[m] for m in self.units[index].modules)

                raise ValueError(
                    "overlap_update_with_forward updates the units in module "
                    f"registration order, but the forward ran {label(earlier)} "
                    f"before {label(later)}, which is registered before it."
                )

    def issue(self) -> None:
        """Launch every optimizer's step, one unit at a time, on the side stream."""
        if self._first_forward is not None:
            self._check_forward_order(self._first_forward)
            self._first_forward = None
        current = torch.accelerator.current_stream()
        for unit in self.units:
            if unit.pending:
                # No forward read this unit since the last update.
                unit.event.wait(current)
                unit.pending = False
                unit.grads = []
        self.stream.wait_stream(current)
        # A load copies into the pinned moments on the current stream.
        self.copy_in_stream.wait_stream(current)
        for unit in self.units:
            if unit.staged:
                self._copy_in(unit)
            with self.stream:
                if unit.staged:
                    self.stream.wait_event(unit.copied_in)
                for moment in unit.staged:
                    moment.optimizer.state[moment.param][
                        moment.key
                    ] = moment.staged_state
                try:
                    for optimizer, subsets in unit.param_subsets:
                        groups = optimizer.param_groups
                        all_params = [group["params"] for group in groups]
                        for group, subset in zip(groups, subsets, strict=True):
                            group["params"] = subset
                        try:
                            optimizer.step()
                        finally:
                            for group, params in zip(groups, all_params, strict=True):
                                group["params"] = params
                finally:
                    for moment in unit.staged:
                        moment.optimizer.state[moment.param][moment.key] = moment.state
                if self.persistent_gradients:
                    for param in unit.params:
                        if param.grad is not None:
                            param.grad.zero_()
                unit.event.record(self.stream)
                unit.pending = True
                # zero_grad(set_to_none=True) drops the gradients before the
                # update reads them.
                unit.grads = [p.grad for p in unit.params if p.grad is not None]
                self.last_event = unit.event
            if unit.staged:
                self._copy_out(unit)

    def wait(self) -> None:
        """Block until the whole update is done.

        Checkpointers may read parameters and moments on the host or on their
        own streams, so this waits on the host, not only in stream order.
        """
        if self.last_event is None:
            return
        self.last_event.synchronize()
        if self.last_copy_out is not None:
            self.last_copy_out.synchronize()
        for unit in self.units:
            unit.pending = False
            unit.grads = []
        self.last_event = None

    def _wait_for_units(
        self,
        index: int,
        waits_for: list[int],
        module: nn.Module,
        args: tuple[Any, ...],
    ) -> None:
        """Forward pre-hook: order the unit's reads after the updates they need."""
        # Recompute in backward runs a unit's forward again; only the first
        # run counts.
        if self._first_forward is not None and index not in self._first_forward:
            self._first_forward.append(index)
        # A captured forward is replayed every step, so it always waits; the
        # waits on external events become event-wait nodes of the graph.
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        pending = [
            self.units[i] for i in waits_for if capturing or self.units[i].pending
        ]
        if not pending:
            return
        # Under FSDP the copy-ins run on the copy-in stream, or on the current
        # stream for a size-1 mesh (e.g. experts when EP spans all ranks).
        streams = [torch.accelerator.current_stream()]
        # In capture, the copy-in stream joins the graph at the root's
        # pre-forward, which runs after this hook and waits for the current
        # stream: the root's copy-ins follow this wait through it.
        if isinstance(self.model, FSDPModule) and not (
            capturing and module is self.model
        ):
            streams.append(self.model.get_all_gather_copy_in_stream())
        for unit in pending:
            for stream in streams:
                unit.event.wait(stream)
            unit.pending = False
            # Both streams that allocate over gradients (the current stream,
            # and the reduce-scatter stream, which waits for it) now follow
            # the update, so their memory may be reused.
            unit.grads = []
