# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sole native binary execution runtime engine (``ep_plan_<hash>.so`` facade).

Purpose and Design Rationale
----------------------------
Drives training execution strictly through the Rust-generated, C++20-compiled native
plan extension (``ep_plan_<hash>.so``) composed from clean single-responsibility OOP
subsystems:
- ``ShardedParameterEngine`` (``runtime/sharding.py``): Native timeline-driven parameter
  sharding (ZeRO-3, ZeRO-2 + ``no_sync``, 2D HSDP, 2D TP/EP, coalesced DDP) unlocking
  native Zero-Bubble ``F / B_x / B_w`` split execution on sharded states.
- ``P2pTransferManager`` (``runtime/p2p.py``): Directed dual-channel non-blocking P2P.
- ``ValueLivenessTracker`` (``runtime/liveness.py``): Exact per-op activation and
  gradient reference-count reclamation.
- ``RuntimeDriftMonitor`` (``runtime/drift.py``): Rolling EMA step-latency drift tracker.
- C++ AOT multi-stream binding: Registers compute, P2P, collective, and offload CUDA
  streams directly with ``ep_plan_<hash>.so`` and binds ``ep_unified_pool.so`` scope
  hooks + compile-time static memory offsets inside C++.

Public API Overview
-------------------
- ``ClusterOomError``: Raised synchronously on all ranks when the OOM gate detects an OOM.
- ``StepResult``: Per-step loss, native host dispatch microseconds, GPU step time,
  dispatched op count, CUDA Graph replay count, and live unified pool statistics.
- ``RuntimeDriftMonitor``: Re-exported rolling EMA drift tracker.
- ``ExecutionRuntime``: Sole native execution runtime facade.
  - ``from_compiled_plan(...)``: Compile ``ep_plan_<hash>.so``, materialize, and bind pool.
  - ``probe_step_with_oom_gate(...)``: 1-step unfused OOM gate with CPU Gloo synchronization.
  - ``train_step(...)``: Execute one compiled training step via ``plan_module.execute_step``.
  - ``close()``: Release CUDA graphs and unified GPU memory pool cleanly.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime.engine import RuntimeDriftMonitor
>>> mon = RuntimeDriftMonitor(expected_step_us=1000.0, drift_threshold=0.2)
>>> mon.observe(1050.0)
False
"""

import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan.capture import CapturedModelGraph
from torchtitan.distributed.execution_plan.compiler.aot_blocks import SplitBackwardContext
from torchtitan.distributed.execution_plan.compiler.kernel_registry import (
    ChunkedCrossEntropyLoss,
    chunked_linear_cross_entropy_backward,
    chunked_linear_cross_entropy_forward_loss,
    chunked_linear_cross_entropy_fwd_bwd,
)
from torchtitan.distributed.execution_plan.compiler.native_build import (
    compile_and_load_plan_module,
)
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    MemoryPoolConfig,
)
from torchtitan.distributed.execution_plan.ir import ClusterTopology, TaskGraph
from torchtitan.distributed.execution_plan.runtime.drift import RuntimeDriftMonitor
from torchtitan.distributed.execution_plan.runtime.liveness import ValueLivenessTracker
from torchtitan.distributed.execution_plan.runtime.materialize import (
    MaterializedPlan,
    ParallelAdapterRegistry,
    StateLayoutRegistry,
    materialize_plan,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import UnifiedPoolStats
from torchtitan.distributed.execution_plan.runtime.p2p import P2pTransferManager

_OPCODE_EXEC_UNIT = 0
_OPCODE_COMM_P2P = 1
_OPCODE_COMM_COLLECTIVE = 2
_OPCODE_COMM_HOST_OFFLOAD = 3
_OPCODE_COMM_PEER_OFFLOAD = 4
_OPCODE_GLOBAL_BARRIER = 5

_COMM_ALL_GATHER = 1
_COMM_REDISTRIBUTE = 5
_COMM_HOST_D2H = 6
_COMM_HOST_H2D = 7
_COMM_PEER_SEND = 8
_COMM_PEER_RELOAD = 9

# Canonical engine IDs matching Rust's C++ AOT codegen (`codegen/cpp_aot.rs`).
_ENGINE_COMPUTE = 0
_ENGINE_P2P_FWD = 1
_ENGINE_P2P_BWD = 2
_ENGINE_COLLECTIVE = 3
_ENGINE_HOST_D2H = 4
_ENGINE_HOST_H2D = 5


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


class ExecutionRuntime:
    """Sole native binary execution runtime backed by Rust-generated ``ep_plan_<hash>.so``."""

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
        self.sharding = materialized.sharding_engine
        self.p2p = P2pTransferManager(materialized.p2p_channels, device=self.device)

        if materialized.unified_pool is not None:
            self.plan_module.bind_unified_pool(
                str(materialized.unified_pool.so_path),
                int(self.rank),
                int(materialized.unified_pool.device_index),
            )
        self._register_aot_streams()

        # Pre-index immutable timeline ops and TaskGraph metadata for O(1) lookup in dispatch.
        timeline = compiled_plan_dict["timeline"]
        self._timeline_by_op_id: dict[int, dict[str, Any]] = {
            int(op["op_id"]): op for op in timeline
        }
        self._unit_by_id = {u.id: u for u in graph.units}
        self._value_by_id = {v.id: v for v in graph.values}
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
        self._defer_bw: bool = len(unique_stage_groups) > 1 and bool(
            compiled_plan_dict["plan"]["schedule"].get("defer_backward_weight", False)
        )
        self._prefetch_before_op: dict[int, list[int]] = self._build_prefetch_schedule(timeline)
        self._last_bwd_op_for_state: dict[int, int] = self._build_last_bwd_op_for_state(timeline)
        (
            self._keep_unsharded_after_fwd_op,
            self._immediate_fused_lm_head_fwd_ops,
        ) = self._build_fwd_bwd_fusion_maps(timeline)

        self.liveness = ValueLivenessTracker()
        self.liveness.build_plan(
            timeline,
            rank=self.rank,
            unit_by_id=self._unit_by_id,
            value_by_id=self._value_by_id,
            terminal_vids=self._terminal_vids,
            grad_name_to_out_vids=self._grad_name_to_out_vids,
            defer_bw=self._defer_bw,
            infer_comm_microbatch=self._infer_comm_microbatch,
        )

        self._p2p_sent_vids: set[int] = set()
        for op in timeline:
            comm = op["kind"].get("Comm") if isinstance(op["kind"], dict) else None
            if comm is not None and comm.get("kind") == "P2pSendRecv":
                if self.rank in [int(d) for d in comm.get("src_devices", ())]:
                    vid = comm.get("value_id")
                    if vid is not None:
                        self._p2p_sent_vids.add(int(vid))

        expected_us = float(compiled_plan_dict["metrics"].get("expected_step_us", 1000.0))
        self.drift_monitor = RuntimeDriftMonitor(expected_step_us=expected_us)
        self.drifted: bool = False

        # Lightweight CPU Gloo group for zero-hang 1-byte OOM synchronization.
        self._gloo_pg: dist.ProcessGroup | None = None
        if dist.is_initialized() and self.world_size > 1:
            self._gloo_pg = dist.new_group(backend="gloo")

        # Per-step transient activation / gradient / SplitBackwardContext maps.
        self._values: dict[tuple[int | str, int], torch.Tensor] = {}
        self._bwd_ctxs: dict[tuple[int, int], SplitBackwardContext] = {}
        self._fused_loss_ctxs: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, int]] = {}
        self._fused_loss_ready: dict[
            tuple[int, int],
            tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool],
        ] = {}
        self._fused_lm_head_loss: tuple[ChunkedCrossEntropyLoss, list[Any]] | None = None
        self._terminal_losses: list[torch.Tensor] = []
        self._loss_fn: Callable[[tuple[torch.Tensor, ...], int], torch.Tensor] | None = None
        self._fused_bw_done: set[tuple[int, int]] = set()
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

    @property
    def _recent_step_times_us(self) -> list[float]:
        """Return recent observed step latencies tracked by ``drift_monitor``."""
        return self.drift_monitor.recent_step_times_us

    def _register_aot_streams(self) -> None:
        """Bind CUDA engine streams into ``ep_plan_<hash>.so`` for native event chaining."""
        if self.device.type != "cuda" or not hasattr(self.plan_module, "register_engine_stream"):
            return
        reg = self.plan_module.register_engine_stream
        cur = torch.cuda.current_stream(self.device)
        reg(_ENGINE_COMPUTE, int(cur.cuda_stream))
        if self.materialized.p2p_channels.forward_stream is not None:
            reg(_ENGINE_P2P_FWD, int(self.materialized.p2p_channels.forward_stream.cuda_stream))
        if self.materialized.p2p_channels.backward_stream is not None:
            reg(_ENGINE_P2P_BWD, int(self.materialized.p2p_channels.backward_stream.cuda_stream))
        if self.sharding.stream_ctx.all_gather_stream is not None:
            reg(_ENGINE_COLLECTIVE, int(self.sharding.stream_ctx.all_gather_stream.cuda_stream))
        d2h_stream = getattr(self.materialized.host_offload_pool, "d2h_stream", None)
        if isinstance(d2h_stream, torch.cuda.Stream):
            reg(_ENGINE_HOST_D2H, int(d2h_stream.cuda_stream))
        h2d_stream = getattr(self.materialized.host_offload_pool, "h2d_stream", None)
        if isinstance(h2d_stream, torch.cuda.Stream):
            reg(_ENGINE_HOST_H2D, int(h2d_stream.cuda_stream))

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
        """Compile ``ep_plan_<hash>.so``, materialize distributed states, and bind unified pool."""
        plan_module, so_path, _ = compile_and_load_plan_module(
            graph=graph,
            topology=topology,
            compiled_plan=compiled_plan_dict,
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
    ) -> dict[int, list[int]]:
        """Precompute lookahead ``state_id`` prefetch triggers honoring ``prefetch_distance``."""
        rank_ops: list[tuple[int, int | None]] = []
        for op in timeline:
            kind_dict = op.get("kind")
            if not isinstance(kind_dict, dict) or "ExecUnit" not in kind_dict:
                continue
            if self.rank not in [int(d) for d in op.get("devices", ())]:
                continue
            uid = int(kind_dict["ExecUnit"]["unit_id"])
            unit = self._unit_by_id[uid]
            if unit.kind == "BackwardWeight" and not self._defer_bw:
                continue
            rank_ops.append((int(op["op_id"]), unit.state_id))

        stateful_indices = [idx for idx, (_, sid) in enumerate(rank_ops) if sid is not None]
        schedule: dict[int, list[int]] = {}
        last_use_pos: dict[int, int] = {}

        for pos_i, op_idx in enumerate(stateful_indices):
            _, sid = rank_ops[op_idx]
            if sid is None:
                continue
            handle = self.materialized.state_handles.get(sid)
            if (
                handle is not None
                and handle.is_local_rank_member
                and handle.residency.prefetch_distance >= 1
                and (
                    self.sharding.has_state(sid)
                    or sid in self.materialized.cpu_state_offload.slots
                )
            ):
                prev_pos = last_use_pos.get(sid)
                already_unsharded = (
                    self.sharding.has_state(sid)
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
                        bucket = schedule.setdefault(trigger_op_id, [])
                        if sid not in bucket:
                            bucket.append(sid)
            last_use_pos[sid] = pos_i

        return schedule

    def _build_last_bwd_op_for_state(
        self,
        timeline: list[dict[str, Any]],
    ) -> dict[int, int]:
        """Map each local ``state_id`` to the exact ``op_id`` of its final backward op."""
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
            if unit.kind == "BackwardWeight" and not self._defer_bw:
                continue
            last_op[sid] = int(op["op_id"])
        return last_op

    def _build_fwd_bwd_fusion_maps(
        self,
        timeline: list[dict[str, Any]],
    ) -> tuple[frozenset[int], dict[int, str]]:
        """Identify consecutive same-state forward ops and immediate LM-head fwd->bwd pairs.

        1. ``keep_unsharded``: every ``Forward`` op whose immediately next stateful op on
           ``self.rank`` uses the exact same ``state_id``. Keeping that state unsharded
           across the boundary eliminates a redundant synchronous ``AllGather`` (or PCIe
           H2D reload) with zero peak-HBM increase.
        2. ``immediate_lm_head``: every terminal ``Forward`` op immediately followed on
           ``self.rank`` by its paired ``BackwardCombined`` or ``BackwardInput`` for the
           same ``(unit_id, microbatch)``, enabling single-pass ``ChunkedCrossEntropyLoss``
           with zero forward matmul recomputation.
        """
        exec_ops: list[tuple[int, Any, int]] = []
        for op in timeline:
            if self.rank not in [int(d) for d in op.get("devices", ())]:
                continue
            kind_dict = op.get("kind")
            if not isinstance(kind_dict, dict) or "ExecUnit" not in kind_dict:
                continue
            exec_info = kind_dict["ExecUnit"]
            unit = self._unit_by_id[int(exec_info["unit_id"])]
            if unit.kind == "BackwardWeight" and not self._defer_bw:
                continue
            exec_ops.append((int(op["op_id"]), unit, int(exec_info["microbatch"])))

        keep_unsharded: set[int] = set()
        stateful_ops = [(oid, u) for oid, u, _ in exec_ops if u.state_id is not None]
        for idx in range(len(stateful_ops) - 1):
            cur_oid, cur_u = stateful_ops[idx]
            _, nxt_u = stateful_ops[idx + 1]
            if cur_u.kind in ("Forward", "Glue") and cur_u.state_id == nxt_u.state_id:
                keep_unsharded.add(cur_oid)

        immediate_lm_head: dict[int, str] = {}
        for idx in range(len(exec_ops) - 1):
            cur_oid, cur_u, cur_mb = exec_ops[idx]
            _, nxt_u, nxt_mb = exec_ops[idx + 1]
            if (
                cur_u.kind == "Forward"
                and cur_mb == nxt_mb
                and nxt_u.kind in ("BackwardCombined", "BackwardInput")
                and nxt_u.paired_forward == cur_u.id
                and len(cur_u.outputs) == 1
                and cur_u.outputs[0] in self._terminal_vids
            ):
                immediate_lm_head[cur_oid] = nxt_u.kind

        return frozenset(keep_unsharded), immediate_lm_head

    def _trigger_lookahead_prefetch(self, op_id: int) -> None:
        for future_sid in self._prefetch_before_op.get(op_id, ()):
            handle = self.materialized.state_handles.get(future_sid)
            if handle is None or not handle.is_local_rank_member:
                continue
            if self.sharding.has_state(future_sid):
                self.sharding.prefetch_state(future_sid)
            elif future_sid in self.materialized.cpu_state_offload.slots:
                self.materialized.cpu_state_offload.prefetch_to_gpu_async(future_sid)

    def _is_fused_lm_head_unit(self, unit: Any, runner: Any) -> bool:
        return (
            self._fused_lm_head_loss is not None
            and isinstance(runner.module, nn.Linear)
            and len(unit.inputs) == 1
            and len(unit.outputs) == 1
            and unit.outputs[0] in self._terminal_vids
        )

    @staticmethod
    def _accumulate_param_grad(param: nn.Parameter, grad: torch.Tensor | None) -> None:
        if grad is None:
            return
        if param.grad is None:
            g_det = grad.detach()
            param.grad = g_det if g_det.is_contiguous() else g_det.contiguous()
        else:
            param.grad.add_(grad)

    def _exec_unit(self, op_id: int, unit_id: int, mb: int, is_recompute: bool) -> None:
        self._trigger_lookahead_prefetch(op_id)
        unit = self._unit_by_id[unit_id]
        kind = unit.kind
        sid = unit.state_id

        if kind in ("Forward", "Glue"):
            runner = self.materialized.unit_runners[unit_id]
            if sid is not None:
                if self.sharding.has_state(sid):
                    self.sharding.ensure_state_unsharded(sid)
                elif sid in self.materialized.cpu_state_offload.slots:
                    self.materialized.cpu_state_offload.wait_gpu_ready(sid)

            for vid in unit.inputs:
                self.p2p.wait_key((vid, mb), self._values)
            inputs = tuple(self._values[(vid, mb)] for vid in unit.inputs)

            if self._is_fused_lm_head_unit(unit, runner):
                assert self._fused_lm_head_loss is not None
                loss_cfg, targets_list = self._fused_lm_head_loss
                tgt_raw = targets_list[mb]
                if isinstance(tgt_raw, torch.Tensor):
                    tgt = tgt_raw.to(device=self.device, non_blocking=True)
                    hidden_in = inputs[0]
                    lin = runner.module
                    assert isinstance(lin, nn.Linear)
                    imm_bwd_kind = self._immediate_fused_lm_head_fwd_ops.get(op_id)
                    if imm_bwd_kind is not None:
                        need_w = imm_bwd_kind == "BackwardCombined" or (
                            imm_bwd_kind == "BackwardInput" and not self._defer_bw
                        )
                        grad_scale = torch.tensor(
                            1.0 / float(self._num_microbatches),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        with torch.no_grad():
                            loss_val, valid_count, grad_h, grad_w, grad_b = (
                                chunked_linear_cross_entropy_fwd_bwd(
                                    hidden_in,
                                    lin.weight,
                                    tgt,
                                    grad_scale,
                                    bias=lin.bias,
                                    chunk_size=loss_cfg.chunk_size,
                                    ignore_index=loss_cfg.ignore_index,
                                    need_grad_h=True,
                                    need_grad_w=bool(need_w and lin.weight.requires_grad),
                                    need_grad_b=bool(
                                        need_w
                                        and lin.bias is not None
                                        and lin.bias.requires_grad
                                    ),
                                )
                            )
                        self._terminal_losses.append(
                            (loss_val / float(self._num_microbatches)).detach()
                        )
                        self._fused_loss_ready[(unit_id, mb)] = (
                            grad_h,
                            grad_w,
                            grad_b,
                            need_w,
                        )
                        if not need_w:
                            self._fused_loss_ctxs[(unit_id, mb)] = (
                                hidden_in.detach(),
                                tgt,
                                valid_count,
                            )
                    else:
                        with torch.no_grad():
                            loss_val, valid_count = chunked_linear_cross_entropy_forward_loss(
                                hidden_in,
                                lin.weight,
                                tgt,
                                bias=lin.bias,
                                chunk_size=loss_cfg.chunk_size,
                                ignore_index=loss_cfg.ignore_index,
                            )
                        self._terminal_losses.append(
                            (loss_val / float(self._num_microbatches)).detach()
                        )
                        self._fused_loss_ctxs[(unit_id, mb)] = (
                            hidden_in.detach(),
                            tgt,
                            valid_count,
                        )
                    if sid is not None and op_id not in self._keep_unsharded_after_fwd_op:
                        if self.sharding.has_state(sid):
                            self.sharding.after_forward(sid)
                        elif sid in self.materialized.cpu_state_offload.slots:
                            self.materialized.cpu_state_offload.release_gpu_weights(sid)
                    return

            outs, ctx = runner.run_forward(inputs, is_recompute=is_recompute)

            if sid is not None and op_id not in self._keep_unsharded_after_fwd_op:
                if self.sharding.has_state(sid):
                    self.sharding.after_forward(sid)
                elif sid in self.materialized.cpu_state_offload.slots:
                    self.materialized.cpu_state_offload.release_gpu_weights(sid)

            self._bwd_ctxs[(unit_id, mb)] = ctx
            for vid, tensor in zip(unit.outputs, outs, strict=True):
                self._values[(vid, mb)] = tensor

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
        fwd_unit = self._unit_by_id[paired_fwd]
        if sid is not None:
            if self.sharding.has_state(sid):
                self.sharding.ensure_state_unsharded(sid)
            elif sid in self.materialized.cpu_state_offload.slots:
                self.materialized.cpu_state_offload.wait_gpu_ready(sid)

        is_last_mb = (
            op_id == self._last_bwd_op_for_state[sid]
            if (sid is not None and sid in self._last_bwd_op_for_state)
            else mb == max(self._num_microbatches - 1, 0)
        )

        if (paired_fwd, mb) in self._fused_loss_ready:
            grad_h, grad_w, grad_b, computed_w = self._fused_loss_ready.pop((paired_fwd, mb))
            lin = runner.module
            assert isinstance(lin, nn.Linear)
            if computed_w:
                self._accumulate_param_grad(lin.weight, grad_w)
                if lin.bias is not None:
                    self._accumulate_param_grad(lin.bias, grad_b)
                if kind == "BackwardInput":
                    self._fused_bw_done.add((paired_fwd, mb))
            self._store_grad_inputs(unit, fwd_unit, mb, (grad_h,))
        elif (paired_fwd, mb) in self._fused_loss_ctxs:
            assert self._fused_lm_head_loss is not None
            loss_cfg, _ = self._fused_lm_head_loss
            hidden_in, tgt, valid_count = self._fused_loss_ctxs[(paired_fwd, mb)]
            lin = runner.module
            assert isinstance(lin, nn.Linear)
            grad_scale = torch.tensor(
                1.0 / float(self._num_microbatches), dtype=torch.float32, device=self.device
            )
            if kind == "BackwardInput" and self._defer_bw:
                grad_h, _, _ = chunked_linear_cross_entropy_backward(
                    hidden_in,
                    lin.weight,
                    tgt,
                    grad_scale,
                    bias=lin.bias,
                    chunk_size=loss_cfg.chunk_size,
                    ignore_index=loss_cfg.ignore_index,
                    valid_count=valid_count,
                    need_grad_h=True,
                    need_grad_w=False,
                    need_grad_b=False,
                )
                self._store_grad_inputs(unit, fwd_unit, mb, (grad_h,))
            elif kind == "BackwardWeight":
                _, grad_w, grad_b = chunked_linear_cross_entropy_backward(
                    hidden_in,
                    lin.weight,
                    tgt,
                    grad_scale,
                    bias=lin.bias,
                    chunk_size=loss_cfg.chunk_size,
                    ignore_index=loss_cfg.ignore_index,
                    valid_count=valid_count,
                    need_grad_h=False,
                    need_grad_w=bool(lin.weight.requires_grad),
                    need_grad_b=bool(lin.bias is not None and lin.bias.requires_grad),
                )
                self._accumulate_param_grad(lin.weight, grad_w)
                if lin.bias is not None:
                    self._accumulate_param_grad(lin.bias, grad_b)
                self._fused_loss_ctxs.pop((paired_fwd, mb), None)
            else:
                grad_h, grad_w, grad_b = chunked_linear_cross_entropy_backward(
                    hidden_in,
                    lin.weight,
                    tgt,
                    grad_scale,
                    bias=lin.bias,
                    chunk_size=loss_cfg.chunk_size,
                    ignore_index=loss_cfg.ignore_index,
                    valid_count=valid_count,
                    need_grad_h=True,
                    need_grad_w=bool(lin.weight.requires_grad),
                    need_grad_b=bool(lin.bias is not None and lin.bias.requires_grad),
                )
                self._accumulate_param_grad(lin.weight, grad_w)
                if lin.bias is not None:
                    self._accumulate_param_grad(lin.bias, grad_b)
                self._store_grad_inputs(unit, fwd_unit, mb, (grad_h,))
                self._fused_loss_ctxs.pop((paired_fwd, mb), None)
                if kind == "BackwardInput":
                    self._fused_bw_done.add((paired_fwd, mb))
        else:
            ctx = self._bwd_ctxs[(paired_fwd, mb)]
            go_tuple = self._collect_grad_outputs(unit_id, unit, fwd_unit, mb)
            if kind == "BackwardInput":
                if not self._defer_bw:
                    grad_inputs = runner.run_backward_combined(ctx, go_tuple)
                    self._store_grad_inputs(unit, fwd_unit, mb, grad_inputs)
                    self._bwd_ctxs.pop((paired_fwd, mb), None)
                    self._fused_bw_done.add((paired_fwd, mb))
                else:
                    grad_inputs = runner.run_backward_input(ctx, go_tuple)
                    self._store_grad_inputs(unit, fwd_unit, mb, grad_inputs)
                    for out_vid, g in zip(fwd_unit.outputs, go_tuple, strict=True):
                        if g is not None:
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

        bwd_done = kind in ("BackwardCombined", "BackwardWeight") or (
            kind == "BackwardInput" and not self._defer_bw
        )
        if bwd_done and sid is not None:
            st_handle = self.materialized.state_handles.get(sid)
            if self.sharding.has_state(sid):
                self.sharding.after_backward(sid, is_last_mb=is_last_mb)
            elif sid in self.materialized.cpu_state_offload.slots:
                offload_slot = self.materialized.cpu_state_offload.slots[sid]
                needs_outer_dp = (
                    st_handle is not None
                    and st_handle.dp_group is not None
                    and st_handle.dp_group is not offload_slot.shard_group
                )
                self.materialized.cpu_state_offload.offload_grads_and_release_gpu(
                    sid,
                    step_layer_now=is_last_mb and (not needs_outer_dp),
                )
            elif (
                self._in_backward_lomo
                and st_handle is not None
                and st_handle.kind == "single_resident"
            ):
                with torch.no_grad():
                    for p in st_handle.module.parameters():
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-self._in_backward_lr)
                            p.grad = None

    def _collect_grad_outputs(
        self,
        unit_id: int,
        unit: Any,
        fwd_unit: Any,
        mb: int,
    ) -> tuple[torch.Tensor | None, ...]:
        diff_vids = self.materialized.captured.differentiable_value_ids
        for out_vid in fwd_unit.outputs:
            self.p2p.wait_key((f"grad_out_{out_vid}", mb), self._values)
        for in_vid in unit.inputs:
            self.p2p.wait_key((in_vid, mb), self._values)

        grad_outputs: list[torch.Tensor | None] = []
        for out_vid in fwd_unit.outputs:
            if diff_vids and out_vid not in diff_vids:
                grad_outputs.append(None)
                continue
            out_spec = self._value_by_id[out_vid]
            out_name = out_spec.name
            out_shape = tuple(int(s) for s in out_spec.shape)

            # Sum all explicit incoming consumer Grad edges for `out_vid` (exact fan-out AD
            # across both local consumers and cross-stage P2P branches).
            matched: torch.Tensor | None = None
            for in_vid in unit.inputs:
                if in_vid != out_vid and (in_vid, mb) in self._values:
                    v_spec = self._value_by_id[in_vid]
                    if v_spec.kind == "Grad" and v_spec.name == f"grad_{out_name}":
                        g_val = self._values[(in_vid, mb)]
                        matched = g_val if matched is None else (matched + g_val)

            if matched is None:
                g_key = (f"grad_out_{out_vid}", mb)
                if g_key in self._values:
                    matched = self._values[g_key]

            if matched is None:
                # Shape-checked fallback for single-output / synthetic renamed grad edges;
                # never substitute a gradient tensor whose shape belongs to another output.
                for in_vid in unit.inputs:
                    if in_vid != out_vid and (in_vid, mb) in self._values:
                        v_spec = self._value_by_id[in_vid]
                        if v_spec.kind == "Grad":
                            cand = self._values[(in_vid, mb)]
                            if not out_shape or tuple(int(s) for s in cand.shape) == out_shape:
                                matched = cand
                                break

            if matched is None and len(fwd_unit.outputs) == 1:
                raise KeyError(
                    f"Missing incoming gradient for unit {unit_id} (fwd {fwd_unit.id}, mb {mb})."
                )
            grad_outputs.append(matched)
        return tuple(grad_outputs)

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
                g_key = (f"grad_out_{in_vid}", mb)
                prev = self._values.get(g_key)
                self._values[g_key] = g if prev is None else (prev + g)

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

        for src_dev, dst_dev in pairs:
            if src_dev == dst_dev:
                continue
            if self.rank == src_dev:
                self.p2p.wait_key((value_id, mb), self._values)
                if (value_id, mb) in self._values:
                    tensor = self._values[(value_id, mb)]
                elif v_spec.kind == "Grad":
                    tensor = torch.zeros(v_spec.shape, dtype=dtype, device=self.device)
                else:
                    raise KeyError((value_id, mb))
                self.p2p.send_tensor(
                    tensor,
                    src_rank=src_dev,
                    dst_rank=dst_dev,
                    channel_idx=self._active_p2p_channel,
                )
            elif self.rank == dst_dev:
                alias_keys: list[tuple[int | str, int]] = []
                if v_spec.kind == "Grad":
                    for out_vid in self._grad_name_to_out_vids.get(v_spec.name, ()):
                        alias_keys.append((f"grad_out_{out_vid}", mb))
                self.p2p.recv_tensor(
                    key=(value_id, mb),
                    shape=tuple(v_spec.shape),
                    dtype=dtype,
                    src_rank=src_dev,
                    dst_rank=dst_dev,
                    alias_keys=alias_keys,
                    channel_idx=self._active_p2p_channel,
                )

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
            if (
                handle.is_local_rank_member
                and self.sharding.has_state(state_id)
                and comm_kind_id == _COMM_ALL_GATHER
                and handle.residency.prefetch_distance == 0
            ):
                self.sharding.prefetch_state(state_id)
        if comm_kind_id == _COMM_REDISTRIBUTE and value_id >= 0:
            redist_fn = self.materialized.edge_redistributors.get(value_id)
            if redist_fn is not None:
                op_dict = self._timeline_by_op_id[op_id]
                mb = microbatch if microbatch >= 0 else self._infer_comm_microbatch(op_dict)
                self.p2p.wait_key((value_id, mb), self._values)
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
            self.p2p.wait_key(key, self._values)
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
                self.p2p.wait_key(key, self._values)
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
            self.liveness.release_after_op(op_id, self._values)

        if self._oom_gate_active and opcode == _OPCODE_EXEC_UNIT:
            op_dict = self._timeline_by_op_id.get(op_id)
            if op_dict is not None and len(op_dict.get("devices", ())) == self.world_size:
                self._gloo_check_oom(local_oom or self._local_oom_seen, op_id, oom_detail)

    def _seed_microbatches(self, microbatches: list[tuple[torch.Tensor, ...]]) -> None:
        self._values.clear()
        self.liveness.reset()
        self.p2p.reset()
        self._bwd_ctxs.clear()
        self._fused_loss_ctxs.clear()
        self._fused_loss_ready.clear()
        self._terminal_losses.clear()
        self._fused_bw_done.clear()
        self._num_microbatches = len(microbatches)
        for mb_idx, mb_inputs in enumerate(microbatches):
            if len(mb_inputs) != len(self._aux_vids):
                raise ValueError(
                    f"Microbatch {mb_idx} provided {len(mb_inputs)} inputs, "
                    f"expected {len(self._aux_vids)} matching AuxInput placeholders."
                )
            for vid, tensor in zip(self._aux_vids, mb_inputs, strict=True):
                self._values[(vid, mb_idx)] = tensor.to(device=self.device, non_blocking=True)

    def _finalize_step_gradients(self) -> None:
        self.p2p.drain_all(self._values)
        self.sharding.finalize_step()

        for handle in self.materialized.state_handles.values():
            if not handle.is_local_rank_member:
                continue
            if handle.kind == "cpu_offload":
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
        fused_lm_head_loss: tuple[ChunkedCrossEntropyLoss, list[Any]] | None = None,
    ) -> StepResult:
        """Execute one compiled training step through the native ``ep_plan_<hash>.so`` binary."""
        self._active_p2p_channel = self._step_counter & 1
        self._step_counter += 1
        self._in_backward_lr = float(in_backward_lr)
        self._seed_microbatches(microbatches)
        self._loss_fn = loss_fn
        self._fused_lm_head_loss = fused_lm_head_loss

        pool = self.materialized.unified_pool
        stream_ptr = (
            int(torch.cuda.current_stream(self.device).cuda_stream)
            if self.device.type == "cuda"
            else 0
        )

        hooks_ctx = pool.scoped_step() if pool is not None else nullcontext()

        t0 = time.perf_counter()
        with hooks_ctx:
            self.sharding.begin_step()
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

        if self._terminal_losses:
            local_loss = torch.stack(self._terminal_losses).sum().to(dtype=torch.float32)
            has_loss = 1.0
        else:
            local_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            has_loss = 0.0
        if sync_step_boundary and dist.is_initialized() and dist.get_world_size() > 1:
            loss_vec = torch.stack(
                [local_loss, torch.tensor(has_loss, dtype=torch.float32, device=self.device)]
            )
            dist.all_reduce(loss_vec, op=dist.ReduceOp.SUM)
            loss = loss_vec[0] / loss_vec[1].clamp_min(1.0)
        else:
            loss = local_loss

        self._values.clear()
        self.liveness.reset()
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
