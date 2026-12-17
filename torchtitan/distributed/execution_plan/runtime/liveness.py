# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exact per-operation activation and gradient value liveness tracker.

Purpose and Design Rationale
----------------------------
Precomputes exact consumer reference counts for every transient activation and gradient
value key ``(value_id_or_grad_key, microbatch)`` on the local rank's compiled timeline.
After each timeline operation finishes, ``release_after_op(...)`` decrements consumer
counts and immediately drops dead tensors from the runtime value store so GPU memory
occupancy matches the compiler's exact liveness envelope.

Public API Overview
-------------------
- ``ValueLivenessPlan``: Frozen precomputed liveness tables for one rank's timeline.
- ``ValueLivenessTracker``: Builds a liveness plan and executes per-step reclamation.
  - ``build_plan(timeline, ...)``: Compute exact per-op consumption and zero-use tables.
  - ``reset()``: Restore live refcounts to initial values at the start of a step.
  - ``release_after_op(op_id, values_dict)``: Decrement counts and evict dead entries.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime.liveness import (
...     ValueLivenessTracker,
... )
>>> tracker = ValueLivenessTracker()
>>> tracker.reset()
>>> tracker.release_after_op(0, {})
0
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


ValueKey = tuple[int | str, int]


@dataclass(frozen=True, slots=True)
class ValueLivenessPlan:
    """Immutable per-op consumption, zero-use production, and initial refcount tables."""

    consumed_by_op: dict[int, tuple[ValueKey, ...]]
    zero_use_produced: dict[int, tuple[ValueKey, ...]]
    initial_refcount: dict[ValueKey, int]


def _default_infer_comm_microbatch(
    op_dict: dict[str, Any],
    timeline_by_op_id: Mapping[int, dict[str, Any]],
) -> int:
    """Infer microbatch index for a communication op by inspecting payload or dependency ancestors."""
    kind = op_dict.get("kind")
    if isinstance(kind, dict) and "Comm" in kind:
        raw_mb = kind["Comm"].get("microbatch")
        if raw_mb is not None and int(raw_mb) >= 0:
            return int(raw_mb)

    visited: set[int] = set()
    stack = [int(d) for d in op_dict.get("deps", ())]
    while stack:
        dep_id = stack.pop()
        if dep_id in visited:
            continue
        visited.add(dep_id)
        dep = timeline_by_op_id.get(dep_id)
        if dep is None:
            continue
        dep_kind = dep.get("kind")
        if isinstance(dep_kind, dict) and "ExecUnit" in dep_kind:
            return int(dep_kind["ExecUnit"]["microbatch"])
        stack.extend(int(d) for d in dep.get("deps", ()))
    return 0


class ValueLivenessTracker:
    """Tracks per-op value reference counts for immediate transient tensor reclamation."""

    def __init__(self, plan: ValueLivenessPlan | None = None) -> None:
        if plan is None:
            plan = ValueLivenessPlan(
                consumed_by_op={},
                zero_use_produced={},
                initial_refcount={},
            )
        self._plan = plan
        self._remaining_uses: dict[ValueKey, int] = dict(plan.initial_refcount)

    @property
    def plan(self) -> ValueLivenessPlan:
        """Return the currently bound immutable ``ValueLivenessPlan``."""
        return self._plan

    @property
    def consumed_by_op(self) -> dict[int, tuple[ValueKey, ...]]:
        """Return map of ``op_id`` to value keys consumed by that operation."""
        return self._plan.consumed_by_op

    @property
    def zero_use_produced(self) -> dict[int, tuple[ValueKey, ...]]:
        """Return map of ``op_id`` to produced value keys with zero local consumers."""
        return self._plan.zero_use_produced

    @property
    def initial_refcount(self) -> dict[ValueKey, int]:
        """Return initial per-step reference counts for all consumed keys."""
        return self._plan.initial_refcount

    @property
    def remaining_uses(self) -> dict[ValueKey, int]:
        """Return live remaining consumer counts for the active step."""
        return self._remaining_uses

    def build_plan(
        self,
        timeline: Sequence[dict[str, Any]],
        *,
        rank: int,
        unit_by_id: Mapping[int, Any],
        value_by_id: Mapping[int, Any],
        terminal_vids: Collection[int] = (),
        grad_name_to_out_vids: Mapping[str, Sequence[int]] | None = None,
        defer_bw: bool = False,
        is_fused_bw_unit: Callable[[Any], bool] | None = None,
        infer_comm_microbatch: Callable[[dict[str, Any]], int] | None = None,
    ) -> ValueLivenessPlan:
        """Precompute exact per-op value consumer counts for immediate tensor reclamation."""
        consumed_by_op: dict[int, tuple[ValueKey, ...]] = {}
        produced_by_op: dict[int, list[ValueKey]] = {}
        refcounts: dict[ValueKey, int] = {}
        terminal_set = frozenset(int(v) for v in terminal_vids)
        grad_map = grad_name_to_out_vids if grad_name_to_out_vids is not None else {}
        timeline_by_op_id = {int(op["op_id"]): op for op in timeline}

        for op in timeline:
            if rank not in [int(d) for d in op.get("devices", ())]:
                continue
            op_id = int(op["op_id"])
            kind_dict = op.get("kind")
            if not isinstance(kind_dict, dict):
                continue

            consumed: set[ValueKey] = set()
            produced: list[ValueKey] = []

            if "ExecUnit" in kind_dict:
                eu = kind_dict["ExecUnit"]
                uid = int(eu["unit_id"])
                mb = int(eu["microbatch"])
                unit = unit_by_id[uid]
                if unit.kind in ("Forward", "Glue"):
                    for vid in unit.inputs:
                        consumed.add((int(vid), mb))
                    for vid in unit.outputs:
                        v = int(vid)
                        produced.append((v, mb))
                        if v in terminal_set:
                            produced.append((f"grad_out_{v}", mb))
                elif unit.kind == "BackwardWeight" and (
                    is_fused_bw_unit(unit)
                    if is_fused_bw_unit is not None
                    else (not defer_bw)
                ):
                    # Fused into BackwardInput when separate BackwardWeight is disabled.
                    continue
                elif unit.kind in ("BackwardInput", "BackwardWeight", "BackwardCombined"):
                    paired_fwd = unit.paired_forward
                    if paired_fwd is not None:
                        fwd_unit = unit_by_id[paired_fwd]
                        for in_vid in unit.inputs:
                            consumed.add((int(in_vid), mb))
                        for out_vid in fwd_unit.outputs:
                            consumed.add((f"grad_out_{int(out_vid)}", mb))
                        if unit.kind in ("BackwardInput", "BackwardCombined"):
                            grad_vid_by_name = {
                                value_by_id[gvid].name: gvid for gvid in unit.outputs
                            }
                            for in_vid in fwd_unit.inputs:
                                in_spec = value_by_id[in_vid]
                                if in_spec.kind == "AuxInput":
                                    continue
                                gvid = grad_vid_by_name.get(f"grad_{in_spec.name}")
                                if gvid is not None:
                                    produced.append((int(gvid), mb))
                                    produced.append((f"grad_out_{int(in_vid)}", mb))
            elif "Comm" in kind_dict:
                comm = kind_dict["Comm"]
                ckind = comm.get("kind")
                raw_vid = comm.get("value_id")
                if raw_vid is not None:
                    vid = int(raw_vid)
                    mb = (
                        infer_comm_microbatch(op)
                        if infer_comm_microbatch is not None
                        else _default_infer_comm_microbatch(op, timeline_by_op_id)
                    )
                    if ckind == "P2pSendRecv":
                        src_devs = [int(d) for d in comm.get("src_devices", ())]
                        dst_devs = [int(d) for d in comm.get("dst_devices", ())]
                        if rank in src_devs:
                            consumed.add((vid, mb))
                        if rank in dst_devs:
                            produced.append((vid, mb))
                            v_spec = value_by_id[vid]
                            if v_spec.kind == "Grad":
                                for out_vid in grad_map.get(v_spec.name, ()):
                                    produced.append((f"grad_out_{int(out_vid)}", mb))
                    elif ckind == "Redistribute":
                        consumed.add((vid, mb))
                        produced.append((vid, mb))
                    elif ckind == "HostOffloadD2H":
                        consumed.add((vid, mb))
                    elif ckind == "PeerOffloadSend":
                        src_devs = [int(d) for d in comm.get("src_devices", ())]
                        if src_devs and rank == src_devs[0]:
                            consumed.add((vid, mb))

            if consumed:
                consumed_tuple = tuple(consumed)
                consumed_by_op[op_id] = consumed_tuple
                for key in consumed_tuple:
                    refcounts[key] = refcounts.get(key, 0) + 1
            if produced:
                produced_by_op[op_id] = produced

        zero_use_produced: dict[int, tuple[ValueKey, ...]] = {}
        for op_id, keys in produced_by_op.items():
            dead = tuple(dict.fromkeys(k for k in keys if refcounts.get(k, 0) == 0))
            if dead:
                zero_use_produced[op_id] = dead

        self._plan = ValueLivenessPlan(
            consumed_by_op=consumed_by_op,
            zero_use_produced=zero_use_produced,
            initial_refcount=refcounts,
        )
        self.reset()
        return self._plan

    def reset(self) -> None:
        """Reset live consumer reference counts for a new training step."""
        self._remaining_uses = dict(self._plan.initial_refcount)

    def release_after_op(
        self,
        op_id: int,
        values_dict: dict[ValueKey, Any],
    ) -> int:
        """Decrement refcounts for ``op_id`` and pop all dead entries from ``values_dict``."""
        released = 0
        for key in self._plan.consumed_by_op.get(op_id, ()):
            rem = self._remaining_uses.get(key, 0) - 1
            self._remaining_uses[key] = rem
            if rem <= 0 and key in values_dict:
                values_dict.pop(key, None)
                released += 1
        for key in self._plan.zero_use_produced.get(op_id, ()):
            if key in values_dict:
                values_dict.pop(key, None)
                released += 1
        return released
