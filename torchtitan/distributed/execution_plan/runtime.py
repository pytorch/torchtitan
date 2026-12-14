# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-host-sync compiled ExecutionRuntime executing a Rust-solved CompiledExecutionPlan.

Each ExecUnit executes on detached boundary tensors so every local autograd graph is
strictly isolated, supporting arbitrary DAGs (skip connections, looped weights, tied
embeddings), split BackwardInput / BackwardWeight scheduling, selective recomputation,
PipeOffload-compliant Host Offload, and bounded 256 MiB bucketed gradient synchronization.
"""

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint

from torchtitan.distributed.execution_plan.capture import CapturedModelGraph
from torchtitan.distributed.execution_plan.ir import TaskGraph
from torchtitan.distributed.execution_plan.profiler import FineGrainedTraceRecorder
from torchtitan.distributed.execution_plan.transport import HybridTransport


def _first_tensor(obj: Any) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, torch.Tensor):
                return item
    raise ValueError("Expected at least one torch.Tensor from module output.")


def _accumulate_grad(target: torch.Tensor | None, incoming: torch.Tensor) -> torch.Tensor:
    if target is None:
        return incoming
    return target + incoming


def prune_model_for_plan(
    model: nn.Module,
    captured: CapturedModelGraph,
    task_graph: TaskGraph,
    compiled_plan: dict[str, Any],
    rank: int,
) -> nn.Module:
    """Replace atomic modules unused on `rank` with empty placeholders while keeping canonical FQNs."""
    unit_devices: list[list[int]] = compiled_plan["plan"]["unit_devices"]
    active_fqns: set[str] = set()
    for u in task_graph.units:
        if u.kind == "Forward" and rank in unit_devices[u.id]:
            active_fqns.add(captured.steps[u.layer_id].fqn)

    for fqn in captured.fqn_to_module:
        if fqn in active_fqns:
            continue
        parts = fqn.split(".")
        parent: nn.Module = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Identity())
    return model


def materialize_plan_model(
    model: nn.Module,
    captured: CapturedModelGraph,
    task_graph: TaskGraph,
    compiled_plan: dict[str, Any],
    *,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[nn.Module, list[str], set[int]]:
    """Prune unused modules and apply PyTorch FSDP2 sharding for world-spanning ShardedFsdp states."""
    prune_model_for_plan(model, captured, task_graph, compiled_plan, rank)

    candidate_fqns: list[str] = []
    for sh in compiled_plan["plan"]["state_homes"]:
        if sh["layout"] == "ShardedFsdp" and len(sh["devices"]) == world_size:
            candidate_fqns.append(captured.state_id_to_fqn[sh["state_id"]])

    fqn_to_mod = dict(model.named_modules())
    # Detect tied parameters shared across two distinct candidate FSDP roots so separate
    # `fully_shard` calls never collide on the same parameter tensor.
    param_to_fqns: dict[int, list[str]] = {}
    for fqn in candidate_fqns:
        mod = fqn_to_mod.get(fqn)
        if mod is None:
            continue
        for p in mod.parameters():
            if p.requires_grad:
                param_to_fqns.setdefault(id(p), []).append(fqn)
    tied_fqns: set[str] = {
        fqn for fqns in param_to_fqns.values() if len(fqns) > 1 for fqn in fqns
    }
    fsdp_fqns = [fqn for fqn in candidate_fqns if fqn not in tied_fqns]

    fsdp_param_ids: set[int] = set()
    if fsdp_fqns and world_size > 1:
        mesh = init_device_mesh(device.type, (world_size,))
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        for fqn in fsdp_fqns:
            mod = fqn_to_mod.get(fqn)
            if mod is not None and any(p.requires_grad for p in mod.parameters()):
                mod.to(dtype=torch.float32)
                fully_shard(mod, mesh=mesh, mp_policy=mp_policy)
                for p in mod.parameters():
                    fsdp_param_ids.add(id(p))

    return model, fsdp_fqns, fsdp_param_ids


class ExecutionRuntime:
    """Executes a compiled `CompiledExecutionPlan` across distributed ranks with zero host sync."""

    def __init__(
        self,
        *,
        model: nn.Module,
        captured: CapturedModelGraph,
        task_graph: TaskGraph,
        compiled_plan: dict[str, Any],
        transport: HybridTransport,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
        device: torch.device,
        rank: int,
    ) -> None:
        self.model = model
        self.captured = captured
        self.task_graph = task_graph
        self.compiled_plan = compiled_plan
        self.plan_state = compiled_plan["plan"]
        self.timeline: list[dict[str, Any]] = compiled_plan["timeline"]
        self.transport = transport
        self.loss_fn = loss_fn
        self.device = device
        self.rank = rank

        self.fqn_to_module: dict[str, nn.Module] = dict(model.named_modules())
        self._unit_by_id = {u.id: u for u in task_graph.units}
        self._value_by_id = {v.id: v for v in task_graph.values}

        self._local_ops: list[dict[str, Any]] = [
            op for op in self.timeline if rank in op["devices"]
        ]
        self._local_ops.sort(key=lambda op: (op["start_us"], op["op_id"]))

        self._last_bwd_op_for_state: dict[int, int] = {}
        for idx, op in enumerate(self._local_ops):
            kind = op["kind"]
            if "ExecUnit" not in kind:
                continue
            uid = kind["ExecUnit"]["unit_id"]
            unit = self._unit_by_id[uid]
            if unit.kind in ("BackwardInput", "BackwardWeight", "BackwardCombined") and unit.state_id is not None:
                self._last_bwd_op_for_state[unit.state_id] = idx

        self._value_last_use: dict[int, int] = {}
        for idx, op in enumerate(self._local_ops):
            kind = op["kind"]
            if "ExecUnit" in kind:
                uid = kind["ExecUnit"]["unit_id"]
                unit = self._unit_by_id[uid]
                for vid in unit.inputs:
                    self._value_last_use[vid] = idx
            elif "Comm" in kind:
                vid = kind["Comm"]["value_id"]
                if vid is not None:
                    self._value_last_use[vid] = idx

        self._op_pred_us: list[float] = [
            max(0.1, float(op["end_us"]) - float(op["start_us"])) for op in self._local_ops
        ]

        # Identify every physical StateId whose backward units span >1 GPU rank so all
        # participating ranks synchronize gradients via bounded 256 MiB bucketed AllReduce.
        state_bwd_ranks: dict[int, set[int]] = {}
        state_bwd_counts: dict[int, dict[int, int]] = {}
        unit_devices: list[list[int]] = self.plan_state["unit_devices"]
        for u in task_graph.units:
            if u.kind in ("BackwardInput", "BackwardWeight", "BackwardCombined") and u.state_id is not None:
                ranks_for_u = unit_devices[u.id]
                state_bwd_ranks.setdefault(u.state_id, set()).update(ranks_for_u)
                counts = state_bwd_counts.setdefault(u.state_id, {})
                for r in ranks_for_u:
                    counts[r] = counts.get(r, 0) + 1
        self._shared_grad_state_ids: list[int] = sorted(
            sid for sid, ranks in state_bwd_ranks.items() if len(ranks) > 1
        )
        # FSDP2 modules whose backward counts match across every participating rank can sync
        # per-microbatch (overlapping ReduceScatter with backward and cutting grad HBM by 1/P).
        self._fsdp_sync_every_bwd: set[int] = {
            sid
            for sid, counts in state_bwd_counts.items()
            if len(set(counts.values())) == 1
        }
        self._state_modules: dict[int, nn.Module] = {}
        for sid, fqn in enumerate(captured.state_id_to_fqn):
            if fqn in self.fqn_to_module:
                self._state_modules[sid] = self.fqn_to_module[fqn]

        # Precompute next local Forward/Backward modules for explicit async FSDP2 unshard prefetch
        # and next local backward paired forward ID for 1-layer-ahead HostOffload H2D prefetch.
        self._next_bwd_pf: dict[int, int] = {}
        self._next_fwd_fsdp: dict[int, FSDPModule] = {}
        self._next_bwd_fsdp: dict[int, FSDPModule] = {}
        next_pf: int | None = None
        next_fwd_mod: FSDPModule | None = None
        next_bwd_mod: FSDPModule | None = None
        for idx in range(len(self._local_ops) - 1, -1, -1):
            op = self._local_ops[idx]
            kind = op["kind"]
            if "ExecUnit" in kind and not kind["ExecUnit"]["is_recompute"]:
                u = self._unit_by_id[kind["ExecUnit"]["unit_id"]]
                if u.kind == "Forward":
                    mod = self._module_for_unit(u.id)
                    if next_fwd_mod is not None and next_fwd_mod is not mod:
                        self._next_fwd_fsdp[idx] = next_fwd_mod
                    next_fwd_mod = mod if isinstance(mod, FSDPModule) else None
                elif u.kind in ("BackwardInput", "BackwardCombined") and u.paired_forward is not None:
                    mod = self._module_for_unit(u.id)
                    if next_pf is not None:
                        self._next_bwd_pf[idx] = next_pf
                    next_pf = u.paired_forward
                    if next_bwd_mod is not None and next_bwd_mod is not mod:
                        self._next_bwd_fsdp[idx] = next_bwd_mod
                    next_bwd_mod = mod if isinstance(mod, FSDPModule) else None

        # Detect contiguous single-rank local Forward chains so PyTorch's C++ autograd engine
        # executes intra-stage backward in one fused pass (enabling full FSDP2 ReduceScatter
        # overlap and eliminating per-layer post-backward callback barriers) while preserving
        # exact per-layer Keep / Recompute / HostOffload policies and cross-rank P2P cuts.
        p2p_vids: set[int] = set()
        for op in self.timeline:
            if "Comm" in op["kind"]:
                vid = op["kind"]["Comm"]["value_id"]
                if vid is not None:
                    p2p_vids.add(vid)
        local_bwd_pos: dict[int, int] = {}
        for idx, op in enumerate(self._local_ops):
            kind = op["kind"]
            if "ExecUnit" in kind and not kind["ExecUnit"]["is_recompute"]:
                u = self._unit_by_id[kind["ExecUnit"]["unit_id"]]
                if u.kind in ("BackwardInput", "BackwardCombined") and u.paired_forward is not None:
                    local_bwd_pos[u.paired_forward] = idx

        self._attached_fwd_pred: dict[int, int] = {}
        fwd_succ: dict[int, int] = {}
        for op in self._local_ops:
            kind = op["kind"]
            if "ExecUnit" not in kind or kind["ExecUnit"]["is_recompute"]:
                continue
            u = self._unit_by_id[kind["ExecUnit"]["unit_id"]]
            if u.kind != "Forward" or len(u.inputs) != 1:
                continue
            vid = u.inputs[0]
            if vid in p2p_vids:
                continue
            val = self._value_by_id[vid]
            if val.kind != "Transient" or val.producer is None:
                continue
            pred_uid = val.producer
            pred = self._unit_by_id[pred_uid]
            if pred.kind != "Forward" or pred.microbatch != u.microbatch:
                continue
            if unit_devices[pred_uid] != [self.rank] or unit_devices[u.id] != [self.rank]:
                continue
            fwd_consumers = [c for c in val.consumers if self._unit_by_id[c].kind == "Forward"]
            if len(fwd_consumers) != 1:
                continue
            if pred_uid not in local_bwd_pos or u.id not in local_bwd_pos:
                continue
            if local_bwd_pos[u.id] >= local_bwd_pos[pred_uid]:
                continue
            mod_p = self._module_for_unit(pred_uid)
            mod_u = self._module_for_unit(u.id)
            if (hasattr(mod_p, "backward_input") and hasattr(mod_p, "backward_weight")) or (
                hasattr(mod_u, "backward_input") and hasattr(mod_u, "backward_weight")
            ):
                continue
            self._attached_fwd_pred[u.id] = pred_uid
            fwd_succ[pred_uid] = u.id

        # Map each fused chain's backward head (terminal forward uid) -> chain entry uid,
        # and mark non-head chain members whose backward runs inside the head's C++ pass.
        self._fused_bwd_head_to_entry: dict[int, int] = {}
        self._fused_bwd_skip: set[int] = set()
        self._fused_interior_fwd: set[int] = set()
        for uid in list(self._attached_fwd_pred.keys()):
            if uid in fwd_succ:
                self._fused_interior_fwd.add(uid)
                continue
            # `uid` is the terminal Forward of a chain of length >= 2.
            cur = uid
            while cur in self._attached_fwd_pred:
                prev = self._attached_fwd_pred[cur]
                self._fused_bwd_skip.add(prev)
                cur = prev
            self._fused_bwd_head_to_entry[uid] = cur

        # Track per-step output tensor shapes for P2P recv buffer allocation.
        self._step_shape: dict[int, tuple[tuple[int, ...], torch.dtype]] = {}
        for s_idx, step in enumerate(captured.steps):
            if step.input_shapes and step.input_dtypes:
                self._step_shape[s_idx] = (step.input_shapes[0], step.input_dtypes[0])

    def _module_for_unit(self, unit_id: int) -> nn.Module:
        unit = self._unit_by_id[unit_id]
        step = self.captured.steps[unit.layer_id]
        return self.fqn_to_module[step.fqn]

    def _run_forward_unit(
        self,
        unit_id: int,
        inp_tensors: list[torch.Tensor],
        policy: Any,
        enable_grad: bool,
        *,
        detach_inputs: bool = True,
    ) -> tuple[list[torch.Tensor], torch.Tensor, list[list[Any]] | None]:
        mod = self._module_for_unit(unit_id)
        if not enable_grad:
            with torch.no_grad():
                out = _first_tensor(mod(*inp_tensors))
            return inp_tensors, out, None

        # Detach inputs at ExecUnit cut boundaries; keep attached inside fused local chains.
        if detach_inputs:
            run_inps: list[torch.Tensor] = [
                t.detach().requires_grad_(True) if t.is_floating_point() else t
                for t in inp_tensors
            ]
        else:
            run_inps = inp_tensors

        if policy == "Recompute":
            out = _first_tensor(checkpoint(mod, *run_inps, use_reentrant=False))
            return run_inps, out, None

        if isinstance(policy, dict) and "PeerOffload" in policy:
            raise NotImplementedError(
                "PeerOffload execution policy is not supported by this runtime build."
            )

        if isinstance(policy, dict) and "HostOffload" in policy:
            param_ptrs: set[int] = set()
            for p in mod.parameters():
                local_p = p.to_local() if hasattr(p, "to_local") else p
                if local_p.is_cuda:
                    param_ptrs.add(local_p.untyped_storage().data_ptr())
            # Each mutable slot holds [handle, prefetched_or_none] so backward can prefetch H2D.
            offload_slots: list[list[Any]] = []

            def pack_hook(t: torch.Tensor) -> Any:
                if (
                    not t.is_cuda
                    or isinstance(t, nn.Parameter)
                    or (t.requires_grad and t.grad_fn is None and t.ndim <= 2)
                    or t.numel() * t.element_size() < 65536
                    or t.untyped_storage().data_ptr() in param_ptrs
                ):
                    return ("inline", t)
                slot: list[Any] = [self.transport.host_pool.offload_tensor(t), None]
                offload_slots.append(slot)
                return ("host", slot)

            def unpack_hook(packed: Any) -> torch.Tensor:
                tag, payload = packed
                if tag == "inline":
                    return payload
                handle, prefetched = payload
                if prefetched is not None:
                    payload[1] = None
                    return self.transport.host_pool.finish_reload(prefetched)
                return self.transport.host_pool.reload_tensor(handle)

            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
                out = _first_tensor(mod(*run_inps))
            return run_inps, out, offload_slots

        out = _first_tensor(mod(*run_inps))
        return run_inps, out, None

    def _prefetch_offloaded(self, slots: list[list[Any]] | None) -> None:
        if not slots:
            return
        for slot in slots:
            if slot[1] is None:
                slot[1] = self.transport.host_pool.start_reload(slot[0])

    def _sync_shared_grads(self) -> None:
        """Synchronize gradients for all non-FSDP states spanning multiple GPU ranks."""
        if not self._shared_grad_state_ids:
            return
        sync_params: list[torch.nn.Parameter] = []
        seen_ids: set[int] = set()
        for sid in self._shared_grad_state_ids:
            mod = self._state_modules.get(sid)
            if mod is None or isinstance(mod, FSDPModule):
                continue
            for p in mod.parameters():
                if p.requires_grad and id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    sync_params.append(p)
        if sync_params:
            self.transport.grad_sync.sync_parameters(sync_params)

    def _run_local_op(
        self,
        idx: int,
        op: dict[str, Any],
        *,
        microbatch_inputs: list[torch.Tensor],
        microbatch_targets: list[torch.Tensor] | None,
        live_values: dict[int, torch.Tensor],
        fwd_io_cache: dict[
            int, tuple[list[torch.Tensor], torch.Tensor | None, Any, list[list[Any]] | None]
        ],
        chain_offload_slots: dict[int, list[list[Any]]],
        bw_pending: dict[int, tuple[torch.Tensor, torch.Tensor]],
        pending_sends: list[dist.Work],
        losses: list[torch.Tensor],
        recorder: FineGrainedTraceRecorder | None,
        enable_grad: bool,
    ) -> None:
        """Execute one scheduled local Comm or ExecUnit operation."""
        kind = op["kind"]
        pred_us = self._op_pred_us[idx]
        engine = op["engine"]

        if "Comm" in kind:
            comm = kind["Comm"]
            ckind = comm["kind"]
            vid = comm["value_id"]
            if ckind == "P2pSendRecv" and vid is not None:
                span_ev = recorder.begin_span() if recorder is not None else None
                src, dst = comm["src_devices"][0], comm["dst_devices"][0]
                if self.rank == src and vid in live_values:
                    pending_sends.append(self.transport.isend(live_values[vid], dst=dst, tag=vid))
                elif self.rank == dst:
                    prod_uid = self._value_by_id[vid].producer
                    assert prod_uid is not None
                    prod_unit = self._unit_by_id[prod_uid]
                    shp, dt = self._step_shape.get(
                        prod_unit.layer_id,
                        (tuple(microbatch_inputs[0].shape), microbatch_inputs[0].dtype),
                    )
                    buf, work = self.transport.irecv(shp, dt, src=src, tag=vid)
                    self.transport.wait_recv(work)
                    live_values[vid] = buf
                if recorder is not None:
                    recorder.end_span(
                        span_ev,
                        unit_id=None,
                        comm_kind=ckind,
                        engine=engine,
                        predicted_us=pred_us,
                        concurrent_engines=[],
                    )
            return

        eu = kind["ExecUnit"]
        if eu["is_recompute"]:
            return
        uid = eu["unit_id"]
        unit = self._unit_by_id[uid]
        if not enable_grad and unit.kind != "Forward":
            return

        span_ev = recorder.begin_span() if recorder is not None else None

        if unit.kind == "Forward":
            next_fsdp = self._next_fwd_fsdp.get(idx)
            if next_fsdp is not None:
                next_fsdp.unshard(async_op=True)
            inp_list = (
                [microbatch_inputs[unit.microbatch]]
                if not unit.inputs
                else [live_values[vid] for vid in unit.inputs]
            )
            ctx_policy: Any = "Keep"
            for ovid in unit.outputs:
                if self._value_by_id[ovid].kind == "AutogradCtx":
                    ctx_policy = self.plan_state["value_policies"][ovid]
                    break

            attached_pred = self._attached_fwd_pred.get(uid)
            detached_inps, out_t, offload_slots = self._run_forward_unit(
                uid,
                inp_list,
                ctx_policy,
                enable_grad,
                detach_inputs=(attached_pred is None),
            )

            # Inside a fused C++ backward chain, trigger 1-layer-ahead async H2D offload
            # reload and async FSDP2 unshard as C++ autograd enters this layer's backward.
            if enable_grad and attached_pred is not None and out_t.requires_grad:
                prev_slots = chain_offload_slots.pop(attached_pred, None)
                prev_mod = self._module_for_unit(attached_pred)
                prev_fsdp = (
                    prev_mod
                    if isinstance(prev_mod, FSDPModule)
                    and prev_mod is not self._module_for_unit(uid)
                    else None
                )
                if prev_slots or prev_fsdp is not None:

                    def _bwd_prefetch_hook(
                        grad: torch.Tensor,
                        _slots: list[list[Any]] | None = prev_slots,
                        _fsdp: FSDPModule | None = prev_fsdp,
                    ) -> torch.Tensor:
                        if _slots:
                            self._prefetch_offloaded(_slots)
                        if _fsdp is not None:
                            _fsdp.unshard(async_op=True)
                        return grad

                    out_t.register_hook(_bwd_prefetch_hook)
            if enable_grad and offload_slots:
                chain_offload_slots[uid] = offload_slots

            is_terminal = unit.layer_id == self.task_graph.num_layers - 1
            if is_terminal and self.loss_fn is not None and microbatch_targets is not None:
                out_store = self.loss_fn(out_t, microbatch_targets[unit.microbatch])
                losses.append(out_store.detach())
            else:
                out_store = out_t

            if enable_grad:
                if uid in self._fused_interior_fwd:
                    pass
                elif uid in self._fused_bwd_skip:
                    fwd_io_cache[uid] = (detached_inps, None, ctx_policy, None)
                else:
                    fwd_io_cache[uid] = (detached_inps, out_store, ctx_policy, offload_slots)
            for ovid in unit.outputs:
                if self._value_by_id[ovid].kind == "Transient" and ovid in self._value_last_use:
                    live_values[ovid] = out_store

        elif unit.kind in ("BackwardInput", "BackwardCombined") and enable_grad:
            pf = unit.paired_forward
            assert pf is not None
            if pf in self._fused_bwd_skip:
                entry_rec = fwd_io_cache.pop(pf, None)
                if entry_rec is not None:
                    entry_inps = [t for t in entry_rec[0] if t.requires_grad]
                    out_vids = [
                        ovid
                        for ovid in unit.outputs
                        if self._value_by_id[ovid].kind == "Transient"
                        and not self._value_by_id[ovid].reducible
                    ]
                    for ovid, inp_t in zip(out_vids, entry_inps):
                        if inp_t.grad is not None:
                            live_values[ovid] = inp_t.grad
                            inp_t.grad = None
            else:
                detached_inps, out_t, ctx_policy, offload_slots = fwd_io_cache.pop(pf)
                assert out_t is not None

                self._prefetch_offloaded(offload_slots)
                if pf not in self._fused_bwd_head_to_entry:
                    next_pf = self._next_bwd_pf.get(idx)
                    if next_pf is not None and next_pf in fwd_io_cache:
                        self._prefetch_offloaded(fwd_io_cache[next_pf][3])
                    next_fsdp_bwd = self._next_bwd_fsdp.get(idx)
                    if next_fsdp_bwd is not None:
                        next_fsdp_bwd.unshard(async_op=True)

                grad_out: torch.Tensor | None = None
                for vid in unit.inputs:
                    if self._value_by_id[vid].kind == "Transient" and vid in live_values:
                        grad_out = _accumulate_grad(grad_out, live_values[vid])
                if grad_out is None:
                    grad_out = torch.ones_like(out_t)

                mod = self._module_for_unit(uid)
                if unit.state_id is not None and self._last_bwd_op_for_state.get(unit.state_id) == idx:
                    if isinstance(mod, FSDPModule):
                        mod.set_requires_gradient_sync(True)

                float_inps = [t for t in detached_inps if t.requires_grad]
                params = [p for p in mod.parameters() if p.requires_grad]
                has_custom_bw = hasattr(mod, "backward_input") and hasattr(mod, "backward_weight")
                run_combined = (
                    unit.kind == "BackwardCombined"
                    or ctx_policy == "Recompute"
                    or isinstance(mod, FSDPModule)
                    or pf in self._fused_bwd_head_to_entry
                    or not has_custom_bw
                )
                if run_combined:
                    if out_t.requires_grad:
                        torch.autograd.backward(out_t, grad_tensors=grad_out)
                        if pf not in self._fused_bwd_head_to_entry:
                            out_vids = [
                                ovid
                                for ovid in unit.outputs
                                if self._value_by_id[ovid].kind == "Transient"
                                and not self._value_by_id[ovid].reducible
                            ]
                            for ovid, inp_t in zip(out_vids, float_inps):
                                if inp_t.grad is not None:
                                    live_values[ovid] = inp_t.grad
                                    inp_t.grad = None
                else:
                    if float_inps:
                        in_grads = torch.autograd.grad(
                            out_t,
                            float_inps,
                            grad_outputs=grad_out,
                            retain_graph=bool(params),
                            allow_unused=True,
                        )
                        out_vids = [
                            ovid
                            for ovid in unit.outputs
                            if self._value_by_id[ovid].kind == "Transient"
                        ]
                        for ovid, gx in zip(out_vids, in_grads):
                            if gx is not None:
                                live_values[ovid] = gx
                    if params:
                        bw_pending[pf] = (out_t, grad_out)

        elif unit.kind == "BackwardWeight" and enable_grad:
            pf = unit.paired_forward
            assert pf is not None
            pending = bw_pending.pop(pf, None)
            if pending is not None:
                out_t, grad_out = pending
                mod = self._module_for_unit(uid)
                if unit.state_id is not None and self._last_bwd_op_for_state.get(unit.state_id) == idx:
                    if isinstance(mod, FSDPModule):
                        mod.set_requires_gradient_sync(True)
                params = [p for p in mod.parameters() if p.requires_grad]
                if params:
                    p_grads = torch.autograd.grad(
                        out_t,
                        params,
                        grad_outputs=grad_out,
                        retain_graph=False,
                        allow_unused=True,
                    )
                    for p, gp in zip(params, p_grads):
                        if gp is not None:
                            if p.grad is None:
                                p.grad = gp
                            else:
                                p.grad.add_(gp)

        if recorder is not None:
            recorder.end_span(
                span_ev,
                unit_id=uid,
                comm_kind=None,
                engine=engine,
                predicted_us=pred_us,
                concurrent_engines=[],
            )

        for vid in unit.inputs:
            if self._value_last_use.get(vid) == idx:
                live_values.pop(vid, None)

    def step(
        self,
        microbatch_inputs: list[torch.Tensor],
        microbatch_targets: list[torch.Tensor] | None = None,
        *,
        recorder: FineGrainedTraceRecorder | None = None,
        enable_grad: bool = True,
    ) -> list[torch.Tensor]:
        """Execute one full training (or eval when enable_grad=False) step with zero host sync."""
        if len(microbatch_inputs) != self.task_graph.num_microbatches:
            raise ValueError(
                f"Expected {self.task_graph.num_microbatches} microbatches, got {len(microbatch_inputs)}."
            )

        step_ev = recorder.begin_step() if recorder is not None else None
        for sid, mod in self._state_modules.items():
            if isinstance(mod, FSDPModule):
                mod.set_requires_gradient_sync(sid in self._fsdp_sync_every_bwd)

        live_values: dict[int, torch.Tensor] = {}
        fwd_io_cache: dict[
            int, tuple[list[torch.Tensor], torch.Tensor | None, Any, list[list[Any]] | None]
        ] = {}
        chain_offload_slots: dict[int, list[list[Any]]] = {}
        bw_pending: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        pending_sends: list[dist.Work] = []
        losses: list[torch.Tensor] = []

        for idx, op in enumerate(self._local_ops):
            self._run_local_op(
                idx,
                op,
                microbatch_inputs=microbatch_inputs,
                microbatch_targets=microbatch_targets,
                live_values=live_values,
                fwd_io_cache=fwd_io_cache,
                chain_offload_slots=chain_offload_slots,
                bw_pending=bw_pending,
                pending_sends=pending_sends,
                losses=losses,
                recorder=recorder,
                enable_grad=enable_grad,
            )

        for w in pending_sends:
            w.wait()
        if enable_grad:
            self._sync_shared_grads()
        if recorder is not None:
            recorder.end_step(step_ev)
        return losses

    def eval(
        self,
        microbatch_inputs: list[torch.Tensor],
        microbatch_targets: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """Execute forward-only evaluation pass with zero gradient allocations."""
        return self.step(
            microbatch_inputs,
            microbatch_targets,
            recorder=None,
            enable_grad=False,
        )

    def probe_step_with_oom_gate(
        self,
        microbatch_inputs: list[torch.Tensor],
        microbatch_targets: list[torch.Tensor] | None = None,
        *,
        gloo_group: dist.ProcessGroup | None = None,
        post_step_fn: Callable[[], None] | None = None,
    ) -> list[int]:
        """Run one startup OOM-gate step with per-unit CPU Gloo consensus to prevent NCCL deadlock.

        Detects both hard `torch.OutOfMemoryError` and CUDA caching-allocator thrashing
        (`num_alloc_retries > 0`) on any rank, propagating the flag over a 1-byte CPU Gloo
        MAX reduction before any rank enters the next NCCL collective.
        """
        world_size = dist.get_world_size(gloo_group) if dist.is_initialized() else 1
        gate_indices: set[int] = set()
        for idx, op in enumerate(self._local_ops):
            kind = op["kind"]
            if "ExecUnit" not in kind or kind["ExecUnit"]["is_recompute"]:
                continue
            u = self._unit_by_id[kind["ExecUnit"]["unit_id"]]
            if u.kind == "Forward" or (
                u.kind in ("BackwardInput", "BackwardCombined")
                and u.paired_forward is not None
                and u.paired_forward not in self._fused_bwd_skip
            ):
                gate_indices.add(idx)

        max_checks = len(gate_indices)
        if dist.is_initialized() and world_size > 1:
            counts_box: list[int | None] = [None] * world_size
            dist.all_gather_object(counts_box, max_checks, group=gloo_group)
            max_checks = max(int(c) for c in counts_box if c is not None)

        def _check_any_oom(flag: bool) -> bool:
            if not dist.is_initialized() or world_size <= 1:
                return flag
            t = torch.tensor([1 if flag else 0], dtype=torch.int32)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=gloo_group)
            return bool(t.item() != 0)

        for sid, mod in self._state_modules.items():
            if isinstance(mod, FSDPModule):
                mod.set_requires_gradient_sync(sid in self._fsdp_sync_every_bwd)

        if self.device.type == "cuda":
            torch.cuda.reset_accumulated_memory_stats(self.device)

        live_values: dict[int, torch.Tensor] = {}
        fwd_io_cache: dict[
            int, tuple[list[torch.Tensor], torch.Tensor | None, Any, list[list[Any]] | None]
        ] = {}
        chain_offload_slots: dict[int, list[list[Any]]] = {}
        bw_pending: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        pending_sends: list[dist.Work] = []
        losses: list[torch.Tensor] = []

        local_oom = False
        checks_done = 0
        aborted = False

        for idx, op in enumerate(self._local_ops):
            try:
                self._run_local_op(
                    idx,
                    op,
                    microbatch_inputs=microbatch_inputs,
                    microbatch_targets=microbatch_targets,
                    live_values=live_values,
                    fwd_io_cache=fwd_io_cache,
                    chain_offload_slots=chain_offload_slots,
                    bw_pending=bw_pending,
                    pending_sends=pending_sends,
                    losses=losses,
                    recorder=None,
                    enable_grad=True,
                )
            except torch.OutOfMemoryError:
                local_oom = True

            if idx in gate_indices:
                if (
                    not local_oom
                    and self.device.type == "cuda"
                    and torch.cuda.memory_stats(self.device).get("num_alloc_retries", 0) > 0
                ):
                    local_oom = True
                checks_done += 1
                if _check_any_oom(local_oom):
                    aborted = True
                    break

        while not aborted and checks_done < max_checks:
            checks_done += 1
            if _check_any_oom(local_oom):
                aborted = True
                break

        if not aborted:
            try:
                for w in pending_sends:
                    w.wait()
                self._sync_shared_grads()
                if post_step_fn is not None:
                    post_step_fn()
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                    if torch.cuda.memory_stats(self.device).get("num_alloc_retries", 0) > 0:
                        local_oom = True
            except torch.OutOfMemoryError:
                local_oom = True

        live_values.clear()
        fwd_io_cache.clear()
        chain_offload_slots.clear()
        bw_pending.clear()

        if dist.is_initialized() and world_size > 1:
            oom_box: list[bool | None] = [None] * world_size
            dist.all_gather_object(oom_box, local_oom, group=gloo_group)
            return [r for r, flag in enumerate(oom_box) if flag]
        return [0] if local_oom else []

    def close(self) -> None:
        self.transport.close()
