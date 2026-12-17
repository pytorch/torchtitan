# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sole native binary execution runtime engine (`ep_plan_<hash>.so` facade).

Purpose and Design Rationale
----------------------------
Drives training execution strictly through the Rust-generated, C++20-compiled native
plan extension (`ep_plan_<hash>.so`) with zero Python fallback scheduler loop:
- Binds `ep_unified_pool.so` C scope hooks directly into the compiled plan binary so
  `ep_pool_enter_scope` / `ep_pool_exit_scope` execute natively in C++ on every op.
- Executes verified timelines (`Forward`, `Glue`, `BackwardInput`, `BackwardWeight`,
  `BackwardCombined`, directional P2P, FSDP2/HSDP/DDP collectives, `HostOffload`,
  `PeerOffload`, and `GlobalSyncBarrier`) with native segment `cudaGraphLaunch` replay.
- Implements the Step-1 unfused OOM verification gate (`probe_step_with_oom_gate`) using
  a 1-byte CPU Gloo `all_reduce(MAX)` barrier after every layer so any single-rank OOM
  raises ``ClusterOomError`` synchronously across all ranks with zero NCCL hang.
- Monitors runtime step latency against the compiler's predicted distribution via
  ``RuntimeDriftMonitor``.

Public API Overview
-------------------
- ``ClusterOomError``: Raised synchronously on all ranks when the OOM gate detects an OOM.
- ``StepResult``: Per-step loss, native host dispatch microseconds, GPU step time,
  dispatched op count, CUDA Graph replay count, and live unified pool statistics.
- ``RuntimeDriftMonitor``: Rolling EMA drift tracker comparing actual vs. predicted step times.
- ``ExecutionRuntime``: Sole native execution runtime facade.
  - ``from_compiled_plan(...)``: Compile `ep_plan_<hash>.so`, materialize, and bind pool.
  - ``probe_step_with_oom_gate(...)``: 1-step unfused OOM gate with CPU Gloo synchronization.
  - ``train_step(...)``: Execute one compiled training step via `plan_module.execute_step`.
  - ``close()``: Release CUDA graphs and unified GPU memory pool cleanly.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime.engine import RuntimeDriftMonitor
>>> mon = RuntimeDriftMonitor(expected_step_us=1000.0, drift_threshold=0.2)
>>> mon.observe(1050.0)
False
"""

import json
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

from torchtitan.distributed.execution_plan.capture import CapturedModelGraph
from torchtitan.distributed.execution_plan.compiler.aot_blocks import SplitBackwardContext
from torchtitan.distributed.execution_plan.compiler.native_build import (
    compile_and_load_plan_module,
)
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    MemoryPoolConfig,
)
from torchtitan.distributed.execution_plan.ir import ClusterTopology, TaskGraph
from torchtitan.distributed.execution_plan.runtime.materialize import (
    MaterializedPlan,
    ParallelAdapterRegistry,
    StateLayoutRegistry,
    materialize_plan,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import UnifiedPoolStats

_OPCODE_EXEC_UNIT = 0
_OPCODE_COMM_P2P = 1
_OPCODE_COMM_COLLECTIVE = 2
_OPCODE_COMM_HOST_OFFLOAD = 3
_OPCODE_COMM_PEER_OFFLOAD = 4
_OPCODE_GLOBAL_BARRIER = 5

_COMM_ALL_GATHER = 1
_COMM_REDUCE_SCATTER = 2
_COMM_ALL_REDUCE = 3
_COMM_REDISTRIBUTE = 5
_COMM_HOST_D2H = 6
_COMM_HOST_H2D = 7
_COMM_PEER_SEND = 8
_COMM_PEER_RELOAD = 9


def _fsdp_async_prefetch(fsdp_mod: Any, pass_type: str) -> None:
    """Launch FSDP2 AllGather asynchronously on FSDP2's high-priority `all_gather_stream`.

    Calling `FSDPModule.unshard(async_op=True)` directly routes the AllGather onto the
    caller's current compute stream in PyTorch FSDP2 (`get_all_gather_streams` only returns
    `all_gather_stream` when `async_op=False` under `TrainingState.FORWARD`/`PRE_BACKWARD`).
    Dispatching through `FSDPParamGroup._prefetch_unshard` uses FSDP2's native dedicated
    high-priority prefetch streams on accelerators for true 3-way AG/RS/compute overlap,
    and cleanly invokes `unshard(async_op=True)` on streamless backends (e.g. CPU Gloo).
    """
    get_state = getattr(fsdp_mod, "_get_fsdp_state", None)
    if get_state is not None:
        st = get_state()
        if st is not None:
            if hasattr(st, "_lazy_init"):
                st._lazy_init()
            groups = getattr(st, "_fsdp_param_groups", None)
            if groups:
                for pg in groups:
                    if hasattr(pg.comm_ctx, "all_gather_copy_in_stream"):
                        FSDPParamGroup._prefetch_unshard(pg, pass_type)
                    else:
                        pg.unshard(async_op=True)
                return
    if hasattr(fsdp_mod, "unshard"):
        fsdp_mod.unshard(async_op=True)


class ClusterOomError(RuntimeError):
    """Raised synchronously across all ranks when the Step-1 OOM gate detects an OOM."""

    def __init__(self, op_id: int, detail: str = "") -> None:
        super().__init__(f"Cluster-wide OOM detected at timeline op_id={op_id}: {detail}")
        self.op_id = op_id
        self.detail = detail


@dataclass(slots=True)
class StepResult:
    """Telemetry and loss returned by one compiled native training step."""

    loss: torch.Tensor
    host_dispatch_us: float
    step_time_us: float
    ops_dispatched: int
    cg_replays: int
    pool_stats: UnifiedPoolStats | None
    drifted: bool = False


class RuntimeDriftMonitor:
    """Rolling EMA tracker flagging sustained drift between predicted and measured step latency."""

    def __init__(
        self,
        *,
        expected_step_us: float,
        drift_threshold: float = 0.20,
        ema_alpha: float = 0.2,
        min_steps: int = 5,
    ) -> None:
        self.expected_step_us = max(1.0, float(expected_step_us))
        self.drift_threshold = float(drift_threshold)
        self.ema_alpha = float(ema_alpha)
        self.min_steps = int(min_steps)
        self.ema_us: float | None = None
        self.steps_observed: int = 0

    def observe(self, actual_step_us: float) -> bool:
        """Record `actual_step_us` and return True if sustained relative drift exceeds threshold."""
        self.steps_observed += 1
        if self.ema_us is None:
            self.ema_us = float(actual_step_us)
        else:
            self.ema_us = self.ema_alpha * float(actual_step_us) + (1.0 - self.ema_alpha) * self.ema_us
        if self.steps_observed < self.min_steps:
            return False
        rel_err = abs(self.ema_us - self.expected_step_us) / self.expected_step_us
        return rel_err > self.drift_threshold


class ExecutionRuntime:
    """Sole native binary execution runtime backed by Rust-generated `ep_plan_<hash>.so`."""

    def __init__(
        self,
        *,
        graph: TaskGraph,
        topology: ClusterTopology,
        compiled_plan_dict: dict[str, Any],
        plan_module: ModuleType,
        plan_so_path: Path,
        materialized: MaterializedPlan,
    ) -> None:
        self.graph = graph
        self.topology = topology
        self.compiled_plan_dict = compiled_plan_dict
        self.plan_module = plan_module
        self.plan_so_path = plan_so_path
        self.materialized = materialized
        self.rank = materialized.rank
        self.world_size = materialized.world_size
        self.device = materialized.device

        if materialized.unified_pool is not None:
            self.plan_module.bind_unified_pool(str(materialized.unified_pool.so_path))

        # Pre-index immutable timeline ops and TaskGraph metadata for O(1) lookup in dispatch.
        self._timeline_by_op_id: dict[int, dict[str, Any]] = {
            int(op["op_id"]): op for op in compiled_plan_dict["timeline"]
        }
        self._unit_by_id = {u.id: u for u in graph.units}
        self._value_by_id = {v.id: v for v in graph.values}
        self._fwd_step_by_id = {s.step_idx: s for s in materialized.captured.steps}
        self._terminal_vids = frozenset(materialized.captured.terminal_output_value_ids)
        self._aux_vids = list(materialized.captured.aux_input_value_ids)
        self._grad_name_to_out_vids: dict[str, list[int]] = {}
        for step in materialized.captured.steps:
            for out_vid in step.output_value_ids:
                gname = f"grad_{self._value_by_id[out_vid].name}"
                self._grad_name_to_out_vids.setdefault(gname, []).append(out_vid)
        unique_stage_groups = {
            tuple(int(d) for d in b["devices"])
            for b in compiled_plan_dict["plan"]["unit_bindings"]
        }
        has_pipeline_stages = len(unique_stage_groups) > 1
        self._defer_bw: bool = has_pipeline_stages and bool(
            compiled_plan_dict["plan"]["schedule"].get("defer_backward_weight", False)
        )
        self._prefetch_before_op: dict[int, list[tuple[int, str]]] = (
            self._build_prefetch_schedule(compiled_plan_dict["timeline"])
        )
        self._last_bwd_op_for_state: dict[int, int] = self._build_last_bwd_op_for_state(
            compiled_plan_dict["timeline"]
        )
        (
            self._op_consumed_keys,
            self._op_zero_use_produced_keys,
            self._initial_value_refcount,
        ) = self._build_value_liveness_plan(compiled_plan_dict["timeline"])
        self._remaining_uses: dict[tuple[int | str, int], int] = {}
        self._p2p_sent_vids: set[int] = set()
        for op in compiled_plan_dict["timeline"]:
            comm = op["kind"].get("Comm") if isinstance(op["kind"], dict) else None
            if comm is not None and comm.get("kind") == "P2pSendRecv":
                if self.rank in [int(d) for d in comm.get("src_devices", ())]:
                    vid = comm.get("value_id")
                    if vid is not None:
                        self._p2p_sent_vids.add(int(vid))

        expected_us = float(compiled_plan_dict["metrics"].get("expected_step_us", 1000.0))
        self.drift_monitor = RuntimeDriftMonitor(expected_step_us=expected_us)
        self.drifted: bool = False
        self._recent_step_times_us: list[float] = []

        # Lightweight CPU Gloo group for zero-hang 1-byte OOM synchronization.
        self._gloo_pg: dist.ProcessGroup | None = None
        if dist.is_initialized() and self.world_size > 1:
            self._gloo_pg = dist.new_group(backend="gloo")

        # Per-step transient activation / gradient / SplitBackwardContext maps.
        self._values: dict[tuple[int, int], torch.Tensor] = {}
        self._bwd_ctxs: dict[tuple[int, int], SplitBackwardContext] = {}
        self._terminal_losses: list[torch.Tensor] = []
        self._loss_fn: Callable[[tuple[torch.Tensor, ...], int], torch.Tensor] | None = None
        self._fused_bw_done: set[tuple[int, int]] = set()
        self._ddp_reduced_states: set[int] = set()
        self._pending_ddp_works: list[
            tuple[Any, torch.Tensor | None, list[torch.Tensor], float]
        ] = []
        self._pending_fsdp_finalize: dict[int, tuple[Any, ...]] = {}
        self._pending_p2p_sends: list[tuple[Any, torch.Tensor]] = []
        self._pending_p2p_recvs: dict[
            tuple[int | str, int],
            tuple[Any, torch.Tensor, torch.dtype, int, bool],
        ] = {}
        self._num_microbatches: int = max(1, int(graph.wave.num_microbatches))
        self._in_backward_lomo: bool = (
            bool(compiled_plan_dict["plan"]["schedule"].get("staggered_optimizer", False))
            and self._num_microbatches <= 1
        )
        self._in_backward_lr: float = 1e-4
        self._step_counter: int = 0
        self._active_p2p_channel: int = 0
        self._oom_gate_active: bool = False
        self._local_oom_seen: bool = False
        self._local_oom_op_id: int = -1
        self._local_oom_detail: str = ""

    @classmethod
    def from_compiled_plan(
        cls,
        *,
        captured: CapturedModelGraph,
        graph: TaskGraph,
        topology: ClusterTopology,
        compiled_plan_dict: dict[str, Any],
        device: torch.device,
        compile_policy: CompilePolicyConfig,
        memory_pool_cfg: MemoryPoolConfig,
        state_registry: StateLayoutRegistry | None = None,
        parallel_registry: ParallelAdapterRegistry | None = None,
    ) -> "ExecutionRuntime":
        """Compile `ep_plan_<hash>.so`, materialize distributed states, and bind unified pool."""
        compiled_json = json.dumps(compiled_plan_dict, separators=(",", ":"))
        plan_module, so_path, _ = compile_and_load_plan_module(
            graph=graph,
            topology=topology,
            compiled_plan_json=compiled_json,
            compile_policy=compile_policy,
        )
        materialized = materialize_plan(
            captured=captured,
            compiled_plan_dict=compiled_plan_dict,
            device=device,
            compile_policy=compile_policy,
            memory_pool_cfg=memory_pool_cfg,
            state_registry=state_registry,
            parallel_registry=parallel_registry,
        )
        return cls(
            graph=graph,
            topology=topology,
            compiled_plan_dict=compiled_plan_dict,
            plan_module=plan_module,
            plan_so_path=so_path,
            materialized=materialized,
        )

    def _gloo_check_oom(self, local_oom: bool, op_id: int, detail: str) -> None:
        if self._gloo_pg is None:
            if local_oom:
                raise ClusterOomError(op_id=op_id, detail=detail)
            return
        flag = torch.tensor([1 if local_oom else 0], dtype=torch.uint8, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self._gloo_pg)
        if int(flag.item()) != 0:
            raise ClusterOomError(op_id=op_id, detail=detail or "remote rank OOM")

    def _dtype_from_precision(self, dtype_name: str) -> torch.dtype:
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "int64": torch.int64,
            "long": torch.int64,
            "int32": torch.int32,
            "uint8": torch.uint8,
            "bool": torch.bool,
        }
        return mapping.get(dtype_name, torch.bfloat16)

    def _build_prefetch_schedule(
        self,
        timeline: list[dict[str, Any]],
    ) -> dict[int, list[tuple[int, str]]]:
        """Precompute lookahead `(state_id, pass_type)` prefetch triggers honoring `prefetch_distance`."""
        rank_ops: list[tuple[int, int | None, str]] = []
        for op in timeline:
            kind_dict = op.get("kind")
            if not isinstance(kind_dict, dict) or "ExecUnit" not in kind_dict:
                continue
            if self.rank not in [int(d) for d in op.get("devices", ())]:
                continue
            uid = int(kind_dict["ExecUnit"]["unit_id"])
            unit = self._unit_by_id[uid]
            if unit.kind == "BackwardWeight":
                st_h = (
                    self.materialized.state_handles.get(unit.state_id)
                    if unit.state_id is not None
                    else None
                )
                is_fsdp_wrapped = st_h is not None and (
                    st_h.fsdp_module is not None or bool(st_h.extra_fsdp_modules)
                )
                if (not self._defer_bw) or is_fsdp_wrapped:
                    continue
            rank_ops.append((int(op["op_id"]), unit.state_id, unit.kind))

        stateful_indices = [idx for idx, (_, sid, _) in enumerate(rank_ops) if sid is not None]
        schedule: dict[int, list[tuple[int, str]]] = {}
        last_use_pos: dict[int, int] = {}

        for pos_i, op_idx in enumerate(stateful_indices):
            _, sid, ukind = rank_ops[op_idx]
            if sid is None:
                continue
            handle = self.materialized.state_handles.get(sid)
            if (
                handle is not None
                and handle.is_local_rank_member
                and handle.residency.prefetch_distance >= 1
                and (
                    handle.fsdp_module is not None
                    or bool(handle.extra_fsdp_modules)
                    or sid in self.materialized.cpu_state_offload.slots
                )
            ):
                prev_pos = last_use_pos.get(sid)
                has_fsdp = handle.fsdp_module is not None or bool(handle.extra_fsdp_modules)
                already_unsharded = (
                    has_fsdp
                    and not handle.residency.reshard_after_forward
                    and prev_pos is not None
                )
                if not already_unsharded:
                    dist_k = max(1, int(handle.residency.prefetch_distance))
                    target_pos = max(0, pos_i - dist_k)
                    if prev_pos is not None:
                        target_pos = max(target_pos, prev_pos + 1)
                    if target_pos < pos_i:
                        trigger_op_id = rank_ops[stateful_indices[target_pos]][0]
                        pass_type = (
                            "backward"
                            if ukind in ("BackwardInput", "BackwardWeight", "BackwardCombined")
                            else "forward"
                        )
                        bucket = schedule.setdefault(trigger_op_id, [])
                        if all(existing_sid != sid for existing_sid, _ in bucket):
                            bucket.append((sid, pass_type))
            last_use_pos[sid] = pos_i

        return schedule

    def _build_last_bwd_op_for_state(
        self,
        timeline: list[dict[str, Any]],
    ) -> dict[int, int]:
        """Map each local `state_id` to the exact `op_id` of its final backward op in `timeline`."""
        last_op: dict[int, int] = {}
        for op in timeline:
            if self.rank not in [int(d) for d in op.get("devices", ())]:
                continue
            kind_dict = op.get("kind")
            if not isinstance(kind_dict, dict) or "ExecUnit" not in kind_dict:
                continue
            uid = int(kind_dict["ExecUnit"]["unit_id"])
            unit = self._unit_by_id[uid]
            sid = unit.state_id
            if sid is None or unit.kind not in ("BackwardInput", "BackwardWeight", "BackwardCombined"):
                continue
            st_handle = self.materialized.state_handles.get(sid)
            is_fsdp_wrapped = st_handle is not None and (
                st_handle.fsdp_module is not None or bool(st_handle.extra_fsdp_modules)
            )
            if unit.kind == "BackwardWeight" and ((not self._defer_bw) or is_fsdp_wrapped):
                continue
            last_op[sid] = int(op["op_id"])
        return last_op

    def _build_value_liveness_plan(
        self,
        timeline: list[dict[str, Any]],
    ) -> tuple[
        dict[int, tuple[tuple[int | str, int], ...]],
        dict[int, tuple[tuple[int | str, int], ...]],
        dict[tuple[int | str, int], int],
    ]:
        """Precompute exact per-op value consumer counts for immediate tensor reclamation."""
        consumed_by_op: dict[int, tuple[tuple[int | str, int], ...]] = {}
        produced_by_op: dict[int, list[tuple[int | str, int]]] = {}
        refcounts: dict[tuple[int | str, int], int] = {}
        num_mbs = max(1, int(self.graph.wave.num_microbatches))

        for op in timeline:
            if self.rank not in [int(d) for d in op.get("devices", ())]:
                continue
            op_id = int(op["op_id"])
            kind_dict = op.get("kind")
            if not isinstance(kind_dict, dict):
                continue

            consumed: set[tuple[int | str, int]] = set()
            produced: list[tuple[int | str, int]] = []

            if "ExecUnit" in kind_dict:
                eu = kind_dict["ExecUnit"]
                uid = int(eu["unit_id"])
                mb = int(eu["microbatch"])
                unit = self._unit_by_id[uid]
                if unit.kind in ("Forward", "Glue"):
                    for vid in unit.inputs:
                        consumed.add((int(vid), mb))
                    for vid in unit.outputs:
                        v = int(vid)
                        produced.append((v, mb))
                        if v in self._terminal_vids:
                            produced.append((f"grad_out_{v}", mb))
                elif unit.kind == "BackwardWeight" and (
                    (not self._defer_bw)
                    or (
                        unit.state_id is not None
                        and unit.state_id in self.materialized.state_handles
                        and (
                            self.materialized.state_handles[unit.state_id].fsdp_module is not None
                            or bool(
                                self.materialized.state_handles[unit.state_id].extra_fsdp_modules
                            )
                        )
                    )
                ):
                    # Fused into BackwardInput when defer_bw is disabled or FSDP2 wraps the block.
                    continue
                elif unit.kind in ("BackwardInput", "BackwardWeight", "BackwardCombined"):
                    paired_fwd = unit.paired_forward
                    if paired_fwd is not None:
                        fwd_unit = self._unit_by_id[paired_fwd]
                        for in_vid in unit.inputs:
                            consumed.add((int(in_vid), mb))
                        for out_vid in fwd_unit.outputs:
                            consumed.add((f"grad_out_{int(out_vid)}", mb))
                        if unit.kind in ("BackwardInput", "BackwardCombined"):
                            grad_vid_by_name = {
                                self._value_by_id[gvid].name: gvid for gvid in unit.outputs
                            }
                            for in_vid in fwd_unit.inputs:
                                in_spec = self._value_by_id[in_vid]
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
                    mb = self._infer_comm_microbatch(op)
                    if ckind == "P2pSendRecv":
                        src_devs = [int(d) for d in comm.get("src_devices", ())]
                        dst_devs = [int(d) for d in comm.get("dst_devices", ())]
                        if self.rank in src_devs:
                            consumed.add((vid, mb))
                        if self.rank in dst_devs:
                            produced.append((vid, mb))
                            v_spec = self._value_by_id[vid]
                            if v_spec.kind == "Grad":
                                for out_vid in self._grad_name_to_out_vids.get(v_spec.name, ()):
                                    produced.append((f"grad_out_{int(out_vid)}", mb))
                    elif ckind == "Redistribute":
                        consumed.add((vid, mb))
                        produced.append((vid, mb))
                    elif ckind == "HostOffloadD2H":
                        consumed.add((vid, mb))
                    elif ckind == "PeerOffloadSend":
                        src_devs = [int(d) for d in comm.get("src_devices", ())]
                        if src_devs and self.rank == src_devs[0]:
                            consumed.add((vid, mb))

            if consumed:
                consumed_tuple = tuple(consumed)
                consumed_by_op[op_id] = consumed_tuple
                for key in consumed_tuple:
                    refcounts[key] = refcounts.get(key, 0) + 1
            if produced:
                produced_by_op[op_id] = produced

        zero_use_produced: dict[int, tuple[tuple[int | str, int], ...]] = {}
        for op_id, keys in produced_by_op.items():
            dead = tuple(dict.fromkeys(k for k in keys if refcounts.get(k, 0) == 0))
            if dead:
                zero_use_produced[op_id] = dead

        return consumed_by_op, zero_use_produced, refcounts

    def _release_dead_values_after_op(self, op_id: int) -> None:
        for key in self._op_consumed_keys.get(op_id, ()):
            rem = self._remaining_uses.get(key, 0) - 1
            self._remaining_uses[key] = rem
            if rem <= 0:
                self._values.pop(key, None)
        for key in self._op_zero_use_produced_keys.get(op_id, ()):
            self._values.pop(key, None)

    def _trigger_lookahead_prefetch(self, op_id: int) -> None:
        for future_sid, pass_type in self._prefetch_before_op.get(op_id, ()):
            handle = self.materialized.state_handles.get(future_sid)
            if handle is None or not handle.is_local_rank_member:
                continue
            if handle.fsdp_module is not None or handle.extra_fsdp_modules:
                self._finalize_pending_fsdp_state(future_sid)
                if handle.fsdp_module is not None:
                    _fsdp_async_prefetch(handle.fsdp_module, pass_type)
                for extra_mod in handle.extra_fsdp_modules:
                    _fsdp_async_prefetch(extra_mod, pass_type)
            elif future_sid in self.materialized.cpu_state_offload.slots:
                self.materialized.cpu_state_offload.prefetch_to_gpu_async(future_sid)

    def _wait_p2p_key(self, key: tuple[int | str, int]) -> None:
        entry = self._pending_p2p_recvs.pop(key, None)
        if entry is None:
            return
        work, buf, dtype, value_id, is_grad = entry
        work.wait()
        tensor = buf.to(torch.bool) if dtype == torch.bool else buf
        mb = key[1]
        self._values[(value_id, mb)] = tensor
        self._pending_p2p_recvs.pop((value_id, mb), None)
        if is_grad:
            v_spec = self._value_by_id[value_id]
            for out_vid in self._grad_name_to_out_vids.get(v_spec.name, ()):
                gkey = (f"grad_out_{out_vid}", mb)
                self._values[gkey] = tensor
                self._pending_p2p_recvs.pop(gkey, None)

    def _sync_tied_state_params(self, state_id: int | None) -> None:
        if state_id is None:
            return
        st_handle = self.materialized.state_handles.get(state_id)
        if st_handle is None or not st_handle.tied_param_links:
            return
        if st_handle.fsdp_module is not None:
            needs_unshard = any(
                hasattr(canon_sub._parameters[canon_attr], "to_local")
                for _, _, canon_sub, canon_attr in st_handle.tied_param_links
                if canon_sub._parameters.get(canon_attr) is not None
            )
            if needs_unshard and hasattr(st_handle.fsdp_module, "unshard"):
                st_handle.fsdp_module.unshard()
        for other_sub, other_attr, canon_sub, canon_attr in st_handle.tied_param_links:
            other_sub._parameters[other_attr] = canon_sub._parameters[canon_attr]

    def _exec_unit(self, op_id: int, unit_id: int, mb: int, is_recompute: bool) -> None:
        self._trigger_lookahead_prefetch(op_id)
        unit = self._unit_by_id[unit_id]
        kind = unit.kind
        if kind in ("Forward", "Glue"):
            runner = self.materialized.unit_runners[unit_id]
            if unit.state_id is not None:
                self._finalize_pending_fsdp_state(unit.state_id)
                if unit.state_id in self.materialized.cpu_state_offload.slots:
                    self.materialized.cpu_state_offload.wait_gpu_ready(unit.state_id)
            self._sync_tied_state_params(unit.state_id)
            for vid in unit.inputs:
                self._wait_p2p_key((vid, mb))
            inputs = tuple(self._values[(vid, mb)] for vid in unit.inputs)
            outs, ctx = runner.run_forward(inputs, is_recompute=is_recompute)
            if unit.state_id is not None and unit.state_id in self.materialized.cpu_state_offload.slots:
                self.materialized.cpu_state_offload.release_gpu_weights(unit.state_id)
            self._bwd_ctxs[(unit_id, mb)] = ctx
            for vid, tensor in zip(unit.outputs, outs, strict=True):
                self._values[(vid, mb)] = tensor

            # Compute microbatch loss and seed output gradient immediately when a terminal value is produced.
            term_vids = [vid for vid in unit.outputs if vid in self._terminal_vids]
            if self._loss_fn is not None and term_vids:
                loss_inputs = tuple(
                    self._values[(vid, mb)].detach().requires_grad_(True)
                    for vid in term_vids
                )
                loss_val = self._loss_fn(loss_inputs, mb) / float(self._num_microbatches)
                self._terminal_losses.append(loss_val.detach())
                if loss_val.requires_grad:
                    grads = torch.autograd.grad(loss_val, loss_inputs, retain_graph=False)
                    for vid, g in zip(term_vids, grads, strict=True):
                        self._values[(f"grad_out_{vid}", mb)] = g
            return

        paired_fwd = unit.paired_forward
        if paired_fwd is None:
            raise RuntimeError(f"Backward unit {unit_id} missing paired_forward reference.")
        if kind == "BackwardWeight" and (paired_fwd, mb) in self._fused_bw_done:
            self._fused_bw_done.discard((paired_fwd, mb))
            return
        runner = self.materialized.unit_runners[paired_fwd]
        ctx = self._bwd_ctxs[(paired_fwd, mb)]
        fwd_unit = self._unit_by_id[paired_fwd]
        if unit.state_id is not None and unit.state_id in self.materialized.cpu_state_offload.slots:
            self.materialized.cpu_state_offload.wait_gpu_ready(unit.state_id)

        diff_vids = self.materialized.captured.differentiable_value_ids
        for out_vid in fwd_unit.outputs:
            self._wait_p2p_key((f"grad_out_{out_vid}", mb))
        for in_vid in unit.inputs:
            self._wait_p2p_key((in_vid, mb))
        grad_outputs: list[torch.Tensor | None] = []
        for out_vid in fwd_unit.outputs:
            if diff_vids and out_vid not in diff_vids:
                grad_outputs.append(None)
                continue
            g_key = (f"grad_out_{out_vid}", mb)
            if g_key in self._values:
                grad_outputs.append(self._values[g_key])
            else:
                out_name = self._value_by_id[out_vid].name
                matched: torch.Tensor | None = None
                for in_vid in unit.inputs:
                    if in_vid != out_vid and (in_vid, mb) in self._values:
                        v_spec = self._value_by_id[in_vid]
                        if v_spec.kind == "Grad" and v_spec.name == f"grad_{out_name}":
                            matched = self._values[(in_vid, mb)]
                            break
                if matched is None:
                    for in_vid in unit.inputs:
                        if in_vid != out_vid and (in_vid, mb) in self._values:
                            if self._value_by_id[in_vid].kind == "Grad":
                                matched = self._values[(in_vid, mb)]
                                break
                if matched is None:
                    raise KeyError(
                        f"Missing incoming gradient for unit {unit_id} (fwd {paired_fwd}, mb {mb})."
                    )
                grad_outputs.append(matched)
        go_tuple = tuple(grad_outputs)

        is_last_mb = (
            op_id == self._last_bwd_op_for_state[unit.state_id]
            if (unit.state_id is not None and unit.state_id in self._last_bwd_op_for_state)
            else mb == max(self._num_microbatches - 1, 0)
        )
        fsdp_mods_for_bwd: list[Any] = []
        fsdp_needs_finalize = False
        if unit.state_id is not None:
            st_handle = self.materialized.state_handles.get(unit.state_id)
            is_canonical_step = (
                st_handle is None
                or not st_handle.fqns
                or fwd_unit.fqn == st_handle.fqns[0]
            )
            if st_handle is not None and (
                st_handle.fsdp_module is not None or st_handle.extra_fsdp_modules
            ):
                if is_canonical_step:
                    if st_handle.fsdp_module is not None:
                        fsdp_mods_for_bwd.append(st_handle.fsdp_module)
                    fsdp_mods_for_bwd.extend(st_handle.extra_fsdp_modules)
                    sync_now = is_last_mb or (not st_handle.residency.defer_grad_sync)
                    reshard_bwd = (
                        is_last_mb
                        or (
                            bool(st_handle.residency.reshard_after_forward)
                            and len(st_handle.fqns) <= 1
                        )
                    )
                    fsdp_needs_finalize = sync_now
                    restore_reshard_fwd = (
                        runner.remat_mode == "full"
                        and bool(st_handle.residency.reshard_after_forward)
                        and len(st_handle.fqns) <= 1
                    )
                    for fmod in fsdp_mods_for_bwd:
                        if hasattr(fmod, "set_requires_gradient_sync"):
                            fmod.set_requires_gradient_sync(sync_now)
                        if restore_reshard_fwd and hasattr(fmod, "set_reshard_after_forward"):
                            # Prevent full-recompute forward inside backward from resharding
                            # prefetched parameters before `torch.autograd.grad` consumes them.
                            fmod.set_reshard_after_forward(False)
                        if hasattr(fmod, "set_reshard_after_backward"):
                            fmod.set_reshard_after_backward(reshard_bwd)
                        if hasattr(fmod, "set_is_last_backward"):
                            fmod.set_is_last_backward(False)
                else:
                    self._sync_tied_state_params(unit.state_id)
                    restore_reshard_fwd = False
            else:
                restore_reshard_fwd = False
        else:
            restore_reshard_fwd = False

        try:
            if kind == "BackwardInput":
                if (not self._defer_bw) or bool(fsdp_mods_for_bwd):
                    # Non-zero-bubble schedule or FSDP2-wrapped block (whose one-shot unshard/post-backward
                    # hooks require a single autograd pass): fuse B_x + B_w cleanly.
                    grad_inputs = runner.run_backward_combined(ctx, go_tuple)
                    self._store_grad_inputs(unit, fwd_unit, mb, grad_inputs)
                    self._bwd_ctxs.pop((paired_fwd, mb), None)
                    self._fused_bw_done.add((paired_fwd, mb))
                else:
                    grad_inputs = runner.run_backward_input(ctx, go_tuple)
                    self._store_grad_inputs(unit, fwd_unit, mb, grad_inputs)
                    # Save grad_outputs for deferred BackwardWeight execution.
                    for out_vid, g in zip(fwd_unit.outputs, go_tuple, strict=True):
                        self._values[(f"saved_go_{paired_fwd}_{out_vid}", mb)] = g
            elif kind == "BackwardWeight":
                saved_go = tuple(
                    self._values.pop((f"saved_go_{paired_fwd}_{out_vid}", mb), go_tuple[idx])
                    for idx, out_vid in enumerate(fwd_unit.outputs)
                )
                runner.run_backward_weight(ctx, saved_go)
                self._bwd_ctxs.pop((paired_fwd, mb), None)
            elif kind == "BackwardCombined":
                grad_inputs = runner.run_backward_combined(ctx, go_tuple)
                self._store_grad_inputs(unit, fwd_unit, mb, grad_inputs)
                self._bwd_ctxs.pop((paired_fwd, mb), None)
            else:
                raise ValueError(f"Unsupported ExecUnitKind {kind!r} for unit {unit_id}.")
        finally:
            if restore_reshard_fwd:
                for fmod in fsdp_mods_for_bwd:
                    if hasattr(fmod, "set_reshard_after_forward"):
                        fmod.set_reshard_after_forward(True)

        bwd_done = (
            kind in ("BackwardCombined", "BackwardWeight")
            or (
                kind == "BackwardInput"
                and ((not self._defer_bw) or bool(fsdp_mods_for_bwd))
            )
        )
        if bwd_done and fsdp_mods_for_bwd and fsdp_needs_finalize and unit.state_id is not None:
            # Defer `_root_post_backward_final_callback()` until this state is next entered
            # (on the following microbatch) or at end-of-step so ReduceScatter and AllGather
            # overlap uninterrupted across the entire backward pass without mid-backward stalls.
            self._pending_fsdp_finalize[unit.state_id] = tuple(fsdp_mods_for_bwd)
        if bwd_done and unit.state_id is not None:
            st_handle = self.materialized.state_handles.get(unit.state_id)
            if unit.state_id in self.materialized.cpu_state_offload.slots:
                offload_slot = self.materialized.cpu_state_offload.slots[unit.state_id]
                needs_outer_dp = (
                    st_handle is not None
                    and st_handle.dp_group is not None
                    and st_handle.dp_group is not offload_slot.shard_group
                )
                self.materialized.cpu_state_offload.offload_grads_and_release_gpu(
                    unit.state_id,
                    step_layer_now=is_last_mb and (not needs_outer_dp),
                )
            elif (
                st_handle is not None
                and st_handle.kind == "ddp"
                and st_handle.dp_group is not None
                and is_last_mb
            ):
                # Launch async DDP AllReduce the instant a state's final backward op completes
                # so gradient reduction overlaps fully with remaining layers' backward compute.
                self._launch_coalesced_ddp_allreduce(unit.state_id, st_handle)
            elif (
                self._in_backward_lomo
                and st_handle is not None
                and st_handle.kind == "single_resident"
            ):
                # LOMO fused in-backward layer-wise update (Lv et al., ACL 2024):
                # apply gradient immediately and free it so GPU gradient HBM stays O(1 layer).
                with torch.no_grad():
                    for p in st_handle.module.parameters():
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-self._in_backward_lr)
                            p.grad = None

    def _store_grad_inputs(
        self,
        bwd_unit: Any,
        fwd_unit: Any,
        mb: int,
        grad_inputs: tuple[torch.Tensor | None, ...],
    ) -> None:
        grad_vid_by_name = {self._value_by_id[gvid].name: gvid for gvid in bwd_unit.outputs}
        for in_vid, g in zip(fwd_unit.inputs, grad_inputs, strict=True):
            in_spec = self._value_by_id[in_vid]
            if in_spec.kind == "AuxInput" or g is None:
                continue
            grad_vid = grad_vid_by_name.get(f"grad_{in_spec.name}")
            if grad_vid is not None:
                self._values[(grad_vid, mb)] = g
                self._values[(f"grad_out_{in_vid}", mb)] = g

    def _exec_p2p(self, op_id: int, value_id: int, microbatch: int = -1) -> None:
        op_dict = self._timeline_by_op_id[op_id]
        comm_info = op_dict["kind"]["Comm"]
        src_devs = [int(d) for d in comm_info["src_devices"]]
        dst_devs = [int(d) for d in comm_info["dst_devices"]]
        mb = microbatch if microbatch >= 0 else self._infer_comm_microbatch(op_dict)
        n_lanes = max(len(src_devs), len(dst_devs))
        pairs = [
            (src_devs[i % len(src_devs)], dst_devs[i % len(dst_devs)])
            for i in range(n_lanes)
        ]
        v_spec = self._value_by_id[value_id]
        dtype = self._dtype_from_precision(v_spec.precision.dtype_name)

        wire_dtype = torch.uint8 if dtype == torch.bool else dtype
        for src_dev, dst_dev in pairs:
            if src_dev == dst_dev:
                continue
            pg = self.materialized.p2p_channels.group_for_direction(
                src_dev,
                dst_dev,
                channel_idx=self._active_p2p_channel,
            )
            if self.rank == src_dev:
                self._wait_p2p_key((value_id, mb))
                if (value_id, mb) in self._values:
                    tensor = self._values[(value_id, mb)].contiguous()
                elif v_spec.kind == "Grad":
                    # An unused cross-stage differentiable input (e.g. a shared KV cache entry
                    # forwarded through a layer that does not attend to that layer_type) has
                    # `None` autograd gradient, which contributes an exact zero gradient.
                    tensor = torch.zeros(v_spec.shape, dtype=dtype, device=self.device)
                else:
                    raise KeyError((value_id, mb))
                if dtype == torch.bool:
                    tensor = tensor.to(torch.uint8)
                work = dist.batch_isend_irecv(
                    [dist.P2POp(dist.isend, tensor, dst_dev, group=pg)]
                )[0]
                if self._pending_p2p_sends:
                    self._pending_p2p_sends = [
                        item for item in self._pending_p2p_sends if not item[0].is_completed()
                    ]
                self._pending_p2p_sends.append((work, tensor))
            elif self.rank == dst_dev:
                buf = torch.empty(v_spec.shape, dtype=wire_dtype, device=self.device)
                work = dist.batch_isend_irecv(
                    [dist.P2POp(dist.irecv, buf, src_dev, group=pg)]
                )[0]
                is_grad = v_spec.kind == "Grad"
                entry = (work, buf, dtype, value_id, is_grad)
                self._pending_p2p_recvs[(value_id, mb)] = entry
                if is_grad:
                    for out_vid in self._grad_name_to_out_vids.get(v_spec.name, ()):
                        self._pending_p2p_recvs[(f"grad_out_{out_vid}", mb)] = entry

    def _drain_one_ddp_work(self) -> None:
        work, flat, grads, scale = self._pending_ddp_works.pop(0)
        work.wait()
        if flat is None:
            if scale != 1.0:
                grads[0].mul_(scale)
        else:
            if scale != 1.0:
                flat.mul_(scale)
            unflat = list(_unflatten_dense_tensors(flat, grads))
            if len(grads) > 1:
                torch._foreach_copy_(grads, unflat)
            else:
                grads[0].copy_(unflat[0])

    def _launch_coalesced_ddp_allreduce(self, state_id: int, handle: Any) -> None:
        if state_id in self._ddp_reduced_states or handle.dp_group is None:
            return
        grads: list[torch.Tensor] = []
        for p in handle.module.parameters():
            if p.grad is not None:
                grads.append(p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad)
            elif handle.tied_param_links and p.requires_grad:
                # Cross-stage tied states may only receive local grads on a subset of
                # stages; materialize a zero tensor so all ranks in `dp_group` match.
                z = torch.zeros_like(p.to_local() if hasattr(p, "to_local") else p)
                p.grad = z
                grads.append(z)
        if not grads:
            self._ddp_reduced_states.add(state_id)
            return
        divisor = max(1, int(getattr(handle, "grad_sync_divisor", 1)))
        group_world = dist.get_world_size(handle.dp_group)
        op = dist.ReduceOp.AVG if divisor == group_world else dist.ReduceOp.SUM
        scale = 1.0 if divisor == group_world else (1.0 / float(divisor))

        # Reclaim already-completed DDP AllReduce flat buffers non-blockingly during backward
        # so unflatten copies overlap with compute and transient buffer HBM stays minimal.
        while self._pending_ddp_works and self._pending_ddp_works[0][0].is_completed():
            self._drain_one_ddp_work()

        # Reduce large contiguous gradient tensors (>= 16 MiB) in-place with zero extra
        # flatten-buffer HBM allocation or copy overhead, and coalesce all smaller tensors
        # per dtype into a single compact flat AllReduce bucket.
        small_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
        for g in grads:
            if g.is_contiguous() and g.nbytes >= 16 * 1024 * 1024:
                work = dist.all_reduce(g, op=op, group=handle.dp_group, async_op=True)
                self._pending_ddp_works.append((work, None, [g], scale))
            else:
                small_by_dtype.setdefault(g.dtype, []).append(g)
        for small_grads in small_by_dtype.values():
            flat = _flatten_dense_tensors(small_grads)
            work = dist.all_reduce(flat, op=op, group=handle.dp_group, async_op=True)
            self._pending_ddp_works.append((work, flat, small_grads, scale))
        self._ddp_reduced_states.add(state_id)

    def _exec_collective(
        self,
        op_id: int,
        comm_kind_id: int,
        value_id: int,
        state_id: int,
        microbatch: int = -1,
    ) -> None:
        if state_id >= 0 and state_id in self.materialized.state_handles:
            handle = self.materialized.state_handles[state_id]
            if not handle.is_local_rank_member:
                return
            if handle.fsdp_module is not None:
                if (
                    comm_kind_id == _COMM_ALL_GATHER
                    and handle.residency.prefetch_distance == 0
                ):
                    _fsdp_async_prefetch(handle.fsdp_module, "forward")
                    for extra_mod in handle.extra_fsdp_modules:
                        _fsdp_async_prefetch(extra_mod, "forward")
            elif handle.kind == "ddp" and comm_kind_id == _COMM_ALL_REDUCE:
                op_dict = self._timeline_by_op_id[op_id]
                mb = microbatch if microbatch >= 0 else self._infer_comm_microbatch(op_dict)
                if mb == max(self._num_microbatches - 1, 0):
                    self._launch_coalesced_ddp_allreduce(state_id, handle)
        if comm_kind_id == _COMM_REDISTRIBUTE and value_id >= 0:
            redist_fn = self.materialized.edge_redistributors.get(value_id)
            if redist_fn is not None:
                op_dict = self._timeline_by_op_id[op_id]
                mb = microbatch if microbatch >= 0 else self._infer_comm_microbatch(op_dict)
                self._wait_p2p_key((value_id, mb))
                if (value_id, mb) in self._values:
                    self._values[(value_id, mb)] = redist_fn(self._values[(value_id, mb)])

    def _exec_host_offload(
        self,
        op_id: int,
        comm_kind_id: int,
        value_id: int,
        microbatch: int = -1,
    ) -> None:
        if value_id < 0:
            return
        op_dict = self._timeline_by_op_id[op_id]
        mb = microbatch if microbatch >= 0 else self._infer_comm_microbatch(op_dict)
        key = (value_id, mb)
        if comm_kind_id == _COMM_HOST_D2H:
            self._wait_p2p_key(key)
            if key in self._values:
                tensor = self._values[key]
                self.materialized.host_offload_pool.offload_async(key, tensor)
                if value_id not in self._p2p_sent_vids:
                    self._values.pop(key, None)
        elif comm_kind_id == _COMM_HOST_H2D:
            if key not in self._values and self.materialized.host_offload_pool.has_key(key):
                self._values[key] = self.materialized.host_offload_pool.reload_async(
                    key,
                    device=self.device,
                )

    def _exec_peer_offload(
        self,
        op_id: int,
        comm_kind_id: int,
        value_id: int,
        microbatch: int = -1,
    ) -> None:
        op_dict = self._timeline_by_op_id[op_id]
        comm_info = op_dict["kind"]["Comm"]
        src_dev = int(comm_info["src_devices"][0])
        dst_dev = int(comm_info["dst_devices"][0])
        mb = microbatch if microbatch >= 0 else self._infer_comm_microbatch(op_dict)
        key = (value_id, mb)
        fwd_pg = self.materialized.p2p_channels.forward_pg
        bwd_pg = self.materialized.p2p_channels.backward_pg
        if fwd_pg is None or bwd_pg is None:
            return
        v_spec = self._value_by_id[value_id]
        dtype = self._dtype_from_precision(v_spec.precision.dtype_name)
        if comm_kind_id == _COMM_PEER_SEND:
            if self.rank == src_dev:
                self._wait_p2p_key(key)
                w = self.materialized.peer_offload_pool.offload_send(
                    self._values.pop(key),
                    src_rank=src_dev,
                    peer_rank=dst_dev,
                    forward_pg=fwd_pg,
                    backward_pg=bwd_pg,
                )
                w.wait()
            elif self.rank == dst_dev:
                w = self.materialized.peer_offload_pool.offload_recv_and_store(
                    key,
                    tuple(v_spec.shape),
                    dtype,
                    src_rank=src_dev,
                    local_rank=self.rank,
                    device=self.device,
                    forward_pg=fwd_pg,
                    backward_pg=bwd_pg,
                )
                w.wait()
        elif comm_kind_id == _COMM_PEER_RELOAD:
            if self.rank == src_dev:
                w = self.materialized.peer_offload_pool.reload_send_stored(
                    key,
                    local_rank=self.rank,
                    dst_rank=dst_dev,
                    forward_pg=fwd_pg,
                    backward_pg=bwd_pg,
                )
                w.wait()
            elif self.rank == dst_dev:
                buf, w = self.materialized.peer_offload_pool.reload_recv(
                    tuple(v_spec.shape),
                    dtype,
                    peer_rank=src_dev,
                    local_rank=self.rank,
                    device=self.device,
                    forward_pg=fwd_pg,
                    backward_pg=bwd_pg,
                )
                w.wait()
                self._values[key] = buf

    def _infer_comm_microbatch(self, op_dict: dict[str, Any]) -> int:
        visited: set[int] = set()
        stack = [int(d) for d in op_dict.get("deps", ())]
        while stack:
            dep_id = stack.pop()
            if dep_id in visited:
                continue
            visited.add(dep_id)
            dep = self._timeline_by_op_id.get(dep_id)
            if dep is None:
                continue
            if "ExecUnit" in dep["kind"]:
                return int(dep["kind"]["ExecUnit"]["microbatch"])
            stack.extend(int(d) for d in dep.get("deps", ()))
        return 0

    def _dispatch_op(
        self,
        op_id: int,
        opcode: int,
        unit_id: int,
        microbatch: int,
        value_id: int,
        state_id: int,
        is_recompute: int,
        comm_kind_id: int,
        engine_id: int,
    ) -> None:
        del engine_id
        local_oom = False
        oom_detail = ""
        try:
            if opcode == _OPCODE_EXEC_UNIT:
                self._exec_unit(op_id, unit_id, microbatch, bool(is_recompute))
            elif opcode == _OPCODE_COMM_P2P:
                self._exec_p2p(op_id, value_id, microbatch)
            elif opcode == _OPCODE_COMM_COLLECTIVE:
                self._exec_collective(op_id, comm_kind_id, value_id, state_id, microbatch)
            elif opcode == _OPCODE_COMM_HOST_OFFLOAD:
                self._exec_host_offload(op_id, comm_kind_id, value_id, microbatch)
            elif opcode == _OPCODE_COMM_PEER_OFFLOAD:
                self._exec_peer_offload(op_id, comm_kind_id, value_id, microbatch)
            elif opcode == _OPCODE_GLOBAL_BARRIER:
                if dist.is_initialized():
                    dist.barrier()
            else:
                raise ValueError(f"Unknown compiled opcode {opcode}.")
        except torch.OutOfMemoryError as exc:
            if not self._oom_gate_active:
                raise
            local_oom = True
            oom_detail = str(exc)
            self._local_oom_seen = True
            self._local_oom_op_id = op_id
            self._local_oom_detail = oom_detail

        if not local_oom:
            self._release_dead_values_after_op(op_id)

        if self._oom_gate_active and opcode == _OPCODE_EXEC_UNIT:
            op_dict = self._timeline_by_op_id.get(op_id)
            if op_dict is not None and len(op_dict.get("devices", ())) == self.world_size:
                self._gloo_check_oom(local_oom or self._local_oom_seen, op_id, oom_detail)

    def _seed_microbatches(self, microbatches: list[tuple[torch.Tensor, ...]]) -> None:
        self._values.clear()
        self._remaining_uses = dict(self._initial_value_refcount)
        self._bwd_ctxs.clear()
        self._terminal_losses.clear()
        self._fused_bw_done.clear()
        self._ddp_reduced_states.clear()
        self._pending_ddp_works.clear()
        self._pending_fsdp_finalize.clear()
        self._pending_p2p_sends.clear()
        self._pending_p2p_recvs.clear()
        self._num_microbatches = len(microbatches)
        for mb_idx, mb_inputs in enumerate(microbatches):
            if len(mb_inputs) != len(self._aux_vids):
                raise ValueError(
                    f"Microbatch {mb_idx} provided {len(mb_inputs)} inputs, "
                    f"expected {len(self._aux_vids)} matching AuxInput placeholders."
                )
            for vid, tensor in zip(self._aux_vids, mb_inputs, strict=True):
                self._values[(vid, mb_idx)] = tensor.to(device=self.device, non_blocking=True)

    def _finalize_pending_fsdp_state(self, state_id: int | None) -> None:
        if state_id is None:
            return
        mods = self._pending_fsdp_finalize.pop(state_id, None)
        if mods is not None:
            for fmod in mods:
                self._finalize_one_fsdp_module(fmod)

    def _finalize_one_fsdp_module(self, fsdp_mod: Any) -> None:
        if hasattr(fsdp_mod, "_get_fsdp_state"):
            fsdp_state = fsdp_mod._get_fsdp_state()
            fsdp_state._state_ctx.is_last_backward = True
            fsdp_state._root_post_backward_final_callback()

    def _finalize_step_gradients(self) -> None:
        # Drain in-flight non-blocking P2P transfers before clearing activation buffers.
        for work, _ in self._pending_p2p_sends:
            work.wait()
        self._pending_p2p_sends.clear()
        for pending_key in list(self._pending_p2p_recvs.keys()):
            self._wait_p2p_key(pending_key)

        # Drain remaining async FSDP2 ReduceScatter operations before optimizer.step().
        for mods in self._pending_fsdp_finalize.values():
            for fmod in mods:
                self._finalize_one_fsdp_module(fmod)
        self._pending_fsdp_finalize.clear()

        # Reduce remaining DDP gradients and coalesce minority-dtype replicated params (e.g. FP32
        # SSM/DeltaNet A_log/dt_bias excluded from BF16 FSDP2 param groups) across all layers
        # sharing the same `(group, dtype)` into a single async AllReduce per bucket.
        extra_rep_buckets: dict[
            tuple[int, torch.dtype], tuple[dist.ProcessGroup, list[torch.Tensor]]
        ] = {}
        for handle in self.materialized.state_handles.values():
            if not handle.is_local_rank_member:
                continue
            if handle.extra_replicated_params and handle.extra_replicated_group is not None:
                grp = handle.extra_replicated_group
                gid = id(grp)
                for p in handle.extra_replicated_params:
                    if p.grad is not None:
                        g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                        bucket = extra_rep_buckets.get((gid, g.dtype))
                        if bucket is None:
                            extra_rep_buckets[(gid, g.dtype)] = (grp, [g])
                        else:
                            bucket[1].append(g)
            if handle.kind == "ddp" and handle.dp_group is not None:
                self._launch_coalesced_ddp_allreduce(handle.state_id, handle)
            elif handle.kind == "cpu_offload":
                self.materialized.cpu_state_offload.offload_grads_and_release_gpu(handle.state_id)
                slot = self.materialized.cpu_state_offload.slots[handle.state_id]
                if handle.dp_group is not None and handle.dp_group is not slot.shard_group:
                    self.materialized.cpu_state_offload.wait_slot_host_done(handle.state_id)
                    self.materialized.cpu_state_offload._flush_pending_d2h(slot)
                    for cpu_p in slot.cpu_params:
                        if cpu_p.grad is not None:
                            g_dev = cpu_p.grad.to(device=self.device)
                            dist.all_reduce(g_dev, op=dist.ReduceOp.AVG, group=handle.dp_group)
                            cpu_p.grad.copy_(g_dev.cpu())

        for grp, grads in extra_rep_buckets.values():
            flat = _flatten_dense_tensors(grads)
            work = dist.all_reduce(
                flat,
                op=dist.ReduceOp.AVG,
                group=grp,
                async_op=True,
            )
            self._pending_ddp_works.append((work, flat, grads, 1.0))

        while self._pending_ddp_works:
            self._drain_one_ddp_work()

        # Re-bind tied parameter aliases back to their canonical post-reshard parameters
        # so weight tying (`embed_tokens.weight is lm_head.weight`) holds at rest too.
        for handle in self.materialized.state_handles.values():
            if handle.tied_param_links and handle.is_local_rank_member:
                for other_sub, other_attr, canon_sub, canon_attr in handle.tied_param_links:
                    other_sub._parameters[other_attr] = canon_sub._parameters[canon_attr]

    def probe_step_with_oom_gate(
        self,
        microbatches: list[tuple[torch.Tensor, ...]],
        loss_fn: Callable[[tuple[torch.Tensor, ...], int], torch.Tensor],
    ) -> StepResult:
        """Execute Step-1 unfused OOM verification with 1-byte CPU Gloo barriers."""
        self._oom_gate_active = True
        self._local_oom_seen = False
        self._local_oom_op_id = -1
        self._local_oom_detail = ""
        try:
            res = self.train_step(
                microbatches=microbatches,
                loss_fn=loss_fn,
                enable_cuda_graphs=False,
            )
            self._gloo_check_oom(
                self._local_oom_seen,
                self._local_oom_op_id,
                self._local_oom_detail,
            )
            return res
        finally:
            self._oom_gate_active = False

    def train_step(
        self,
        microbatches: list[tuple[torch.Tensor, ...]],
        loss_fn: Callable[[tuple[torch.Tensor, ...], int], torch.Tensor] | None,
        optimizer_step_fn: Callable[[], None] | None = None,
        *,
        enable_cuda_graphs: bool = True,
        in_backward_lr: float = 1e-4,
        sync_step_boundary: bool = True,
    ) -> StepResult:
        """Execute one compiled training step through the native `ep_plan_<hash>.so` binary.

        When `sync_step_boundary=False` (used with `staggered_optimizer=True` across consecutive
        steps), skips the end-of-step CUDA synchronize and global loss all-reduce so rank 0 can
        enqueue step `k + 1` on its CUDA stream while downstream ranks finish step `k`.
        """
        self._active_p2p_channel = self._step_counter & 1
        self._step_counter += 1
        self._in_backward_lr = float(in_backward_lr)
        self._seed_microbatches(microbatches)
        self._loss_fn = loss_fn

        pool = self.materialized.unified_pool
        stream_ptr = (
            int(torch.cuda.current_stream(self.device).cuda_stream)
            if self.device.type == "cuda"
            else 0
        )

        hooks_ctx = pool.scoped_autograd_hooks() if pool is not None else nullcontext()

        t0 = time.perf_counter()
        with hooks_ctx:
            host_dispatch_us, ops_dispatched, cg_replays = self.plan_module.execute_step(
                self.rank,
                stream_ptr,
                self._dispatch_op,
                bool(enable_cuda_graphs),
            )
            self._finalize_step_gradients()

        if optimizer_step_fn is not None:
            optimizer_step_fn()
        if self.materialized.cpu_state_offload.slots:
            self.materialized.cpu_state_offload.step_cpu_optimizers()

        if sync_step_boundary and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        step_time_us = (time.perf_counter() - t0) * 1e6
        if sync_step_boundary:
            self.drifted = self.drift_monitor.observe(step_time_us)
            self._recent_step_times_us.append(float(step_time_us))
            if len(self._recent_step_times_us) > 16:
                self._recent_step_times_us = self._recent_step_times_us[-16:]

        if self._terminal_losses:
            local_loss = torch.stack(self._terminal_losses).sum().to(dtype=torch.float32)
            has_loss = 1.0
        else:
            local_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            has_loss = 0.0
        if sync_step_boundary and dist.is_initialized() and dist.get_world_size() > 1:
            loss_vec = torch.stack([local_loss, torch.tensor(has_loss, dtype=torch.float32, device=self.device)])
            dist.all_reduce(loss_vec, op=dist.ReduceOp.SUM)
            loss = loss_vec[0] / loss_vec[1].clamp_min(1.0)
        else:
            loss = local_loss

        self._values.clear()
        self._remaining_uses = dict(self._initial_value_refcount)
        self._bwd_ctxs.clear()
        pool_stats = pool.stats() if pool is not None else None
        return StepResult(
            loss=loss,
            host_dispatch_us=float(host_dispatch_us),
            step_time_us=float(step_time_us),
            ops_dispatched=int(ops_dispatched),
            cg_replays=int(cg_replays),
            pool_stats=pool_stats,
            drifted=self.drifted,
        )

    def close(self) -> None:
        """Destroy captured CUDA Graphs, stop offload workers, and release the unified GPU pool."""
        self.plan_module.reset_cuda_graphs()
        self.materialized.cpu_state_offload.close()
        self.materialized.host_offload_pool.clear()
        if self.materialized.unified_pool is not None:
            self.materialized.unified_pool.close()
