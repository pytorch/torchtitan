# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Open-Closed plan materializer, DeviceMesh cache, and directional dual-channel P2P.

Purpose and Design Rationale
----------------------------
Translates a verified ``CompiledPlan`` and ``CapturedModelGraph`` into live PyTorch
distributed primitives on each rank through two open-closed registries:
- ``StateLayoutRegistry``: materializes orthogonal cross-step persistent state residency
  (`Pi`: `SingleResident`, `DDP`, `FSDP2` ZeRO-3, `ZeRO-2`, `2D/3D HSDP`, `CpuOffload`).
- ``ParallelAdapterRegistry``: applies intra-block multi-dimensional parallelism (`P`:
  local, and extensible without modifying this file for TP/SP/Async-TP, CP, and MoE EP).

All distributed process groups and ``DeviceMesh`` instances are created in canonical
global order across ranks via ``DeviceMeshCache`` so disjoint pipeline subsets never
deadlock during communicator initialization. Point-to-point communication uses strictly
separated directional process groups (`src < dst` forward channel vs. `src > dst`
backward channel) matching Rust's formal two-level deadlock verifier.

Public API Overview
-------------------
- ``MaterializedStateHandle``: Live handle wrapping a materialized state's module,
  residency metadata, FSDP2/DDP hooks, and CPU offload flag.
- ``StateLayoutHandler`` / ``StateLayoutRegistry``: Open-closed state layout extension API.
- ``ParallelAdapter`` / ``ParallelAdapterRegistry``: Open-closed intra-block parallel API.
- ``DeviceMeshCache``: Deduplicated global-order `DeviceMesh` and `ProcessGroup` builder.
- ``DirectionalP2pChannels``: Dedicated `src < dst` and `src > dst` P2P communicators + streams.
- ``MaterializedPlan``: Complete materialized runtime bundle bound to one rank.
- ``materialize_plan(...)``: Materialize a `CompiledPlan` onto the local rank.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime.materialize import (
...     build_default_state_registry, build_default_parallel_registry,
... )
>>> len(build_default_state_registry().handlers) >= 4
True
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from torchtitan.distributed.execution_plan.capture import CapturedModelGraph
from torchtitan.distributed.execution_plan.compiler.aot_blocks import (
    AotBlockCompiler,
    SplitBlockRunner,
)
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    MemoryPoolConfig,
)
from torchtitan.distributed.execution_plan.ir import BlockParallelSpec, StateResidency
from torchtitan.distributed.execution_plan.meta_init import (
    has_meta_tensors,
    materialize_meta_module_,
)
from torchtitan.distributed.execution_plan.runtime.cpu_state_offload import (
    CpuStateOffloadManager,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import UnifiedMemoryPool
from torchtitan.distributed.execution_plan.runtime.offload import (
    PeerOffloadPool,
    PinnedHostOffloadPool,
)


@dataclass(slots=True)
class MaterializedStateHandle:
    """Live runtime handle for one materialized persistent state (`StateId`)."""

    state_id: int
    fqns: list[str]
    module: nn.Module
    residency: StateResidency
    kind: str
    is_local_rank_member: bool
    dp_group: dist.ProcessGroup | None = None
    fsdp_module: nn.Module | None = None


class DeviceMeshCache:
    """Deduplicated canonical-order ProcessGroup and DeviceMesh registry."""

    def __init__(self, *, device_type: str = "cuda") -> None:
        self.device_type = device_type
        self._groups: dict[tuple[int, ...], dist.ProcessGroup] = {}
        self._meshes_1d: dict[tuple[int, ...], DeviceMesh] = {}
        self._meshes_2d: dict[tuple[tuple[int, ...], int, int, tuple[str, str]], DeviceMesh] = {}

    def get_group(self, ranks: list[int]) -> dist.ProcessGroup | None:
        """Create or retrieve a ProcessGroup for `ranks` (must be called collectively by all ranks)."""
        if not dist.is_initialized():
            return None
        key = tuple(ranks)
        if key not in self._groups:
            if len(key) == dist.get_world_size() and key == tuple(range(len(key))):
                self._groups[key] = dist.group.WORLD
            else:
                self._groups[key] = dist.new_group(ranks=list(key))
        return self._groups[key]

    def get_mesh_1d(self, ranks: list[int], dim_name: str = "dp_shard") -> DeviceMesh:
        """Create or retrieve a 1D `DeviceMesh` over `ranks`."""
        key = tuple(ranks)
        if key not in self._meshes_1d:
            self._meshes_1d[key] = DeviceMesh(
                self.device_type,
                mesh=list(key),
                mesh_dim_names=(dim_name,),
            )
        return self._meshes_1d[key]

    def get_mesh_2d(
        self,
        ranks: list[int],
        dp_replicate: int,
        dp_shard: int,
        dim_names: tuple[str, str] = ("dp_replicate", "dp_shard"),
    ) -> DeviceMesh:
        """Create or retrieve a 2D `DeviceMesh` shaped `(dp_replicate, dp_shard)` over `ranks`."""
        key = (tuple(ranks), dp_replicate, dp_shard, dim_names)
        if key not in self._meshes_2d:
            grid = [
                list(ranks[r * dp_shard : (r + 1) * dp_shard])
                for r in range(dp_replicate)
            ]
            self._meshes_2d[key] = DeviceMesh(
                self.device_type,
                mesh=grid,
                mesh_dim_names=dim_names,
            )
        return self._meshes_2d[key]


class DirectionalP2pChannels:
    """Parity-indexed directional (`src < dst` / `src > dst`) P2P process groups and streams.

    Allocates `num_channels` independent directional communicator pairs (default 2: even/odd
    step parity) so adjacent training steps under staggered optimizer execution never contend
    on a shared NCCL communicator stream.
    """

    def __init__(self, *, device: torch.device, num_channels: int = 2) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.num_channels = max(1, int(num_channels))
        self.forward_pgs: list[dist.ProcessGroup] = []
        self.backward_pgs: list[dist.ProcessGroup] = []
        self.forward_streams: list[torch.cuda.Stream] = (
            [torch.cuda.Stream(device=device) for _ in range(self.num_channels)]
            if self.is_cuda
            else []
        )
        self.backward_streams: list[torch.cuda.Stream] = (
            [torch.cuda.Stream(device=device) for _ in range(self.num_channels)]
            if self.is_cuda
            else []
        )

        if dist.is_initialized() and dist.get_world_size() > 1:
            world_ranks = list(range(dist.get_world_size()))
            warm = torch.zeros(1, dtype=torch.int32, device=device) if self.is_cuda else None
            for _ in range(self.num_channels):
                fpg = dist.new_group(ranks=world_ranks)
                bpg = dist.new_group(ranks=world_ranks)
                self.forward_pgs.append(fpg)
                self.backward_pgs.append(bpg)
                if warm is not None:
                    # Eagerly initialize each directional NCCL communicator so batched P2P ops
                    # never trigger lazy 2-rank communicator creation deadlocks on step 0.
                    dist.all_reduce(warm, group=fpg)
                    dist.all_reduce(warm, group=bpg)

        self.forward_pg: dist.ProcessGroup | None = self.forward_pgs[0] if self.forward_pgs else None
        self.backward_pg: dist.ProcessGroup | None = (
            self.backward_pgs[0] if self.backward_pgs else None
        )
        self.forward_stream: torch.cuda.Stream | None = (
            self.forward_streams[0] if self.forward_streams else None
        )
        self.backward_stream: torch.cuda.Stream | None = (
            self.backward_streams[0] if self.backward_streams else None
        )

    def group_for_direction(
        self,
        src_rank: int,
        dst_rank: int,
        *,
        channel_idx: int = 0,
    ) -> dist.ProcessGroup:
        """Return the direction- and parity-matched P2P process group (`forward` iff `src < dst`)."""
        if not self.forward_pgs or not self.backward_pgs:
            raise RuntimeError("DirectionalP2pChannels requires an initialized multi-rank process group.")
        if src_rank == dst_rank:
            raise ValueError(f"P2P transfer requires src_rank != dst_rank, got {src_rank}.")
        slot = int(channel_idx) % self.num_channels
        return self.forward_pgs[slot] if src_rank < dst_rank else self.backward_pgs[slot]

    def stream_for_direction(
        self,
        src_rank: int,
        dst_rank: int,
        *,
        channel_idx: int = 0,
    ) -> torch.cuda.Stream | None:
        """Return the direction- and parity-matched P2P CUDA stream (`forward` iff `src < dst`)."""
        if not self.is_cuda:
            return None
        slot = int(channel_idx) % self.num_channels
        return self.forward_streams[slot] if src_rank < dst_rank else self.backward_streams[slot]


class StateLayoutHandler(Protocol):
    """Open-Closed protocol for materializing one persistent state residency policy."""

    name: str

    def can_handle(self, residency: StateResidency) -> bool:
        """Return True if this handler owns materialization for `residency`."""
        ...

    def materialize(
        self,
        *,
        state_id: int,
        fqns: list[str],
        module: nn.Module,
        residency: StateResidency,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
        cpu_offload_mgr: CpuStateOffloadManager,
    ) -> MaterializedStateHandle:
        """Materialize `module` according to `residency` on `local_rank`."""
        ...


class StateLayoutRegistry:
    """Ordered registry of `StateLayoutHandler` plugins."""

    def __init__(self) -> None:
        self.handlers: list[StateLayoutHandler] = []

    def register(self, handler: StateLayoutHandler) -> None:
        """Register a `StateLayoutHandler` plugin."""
        self.handlers.append(handler)

    def resolve(self, residency: StateResidency) -> StateLayoutHandler:
        """Return the first handler matching `residency`, raising if none matches."""
        for handler in self.handlers:
            if handler.can_handle(residency):
                return handler
        raise ValueError(f"No registered StateLayoutHandler matches residency {residency}.")


class _CpuOffloadStateHandler:
    name = "cpu_offload"

    def can_handle(self, residency: StateResidency) -> bool:
        return bool(residency.cpu_offload)

    def materialize(
        self,
        *,
        state_id: int,
        fqns: list[str],
        module: nn.Module,
        residency: StateResidency,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
        cpu_offload_mgr: CpuStateOffloadManager,
    ) -> MaterializedStateHandle:
        is_member = local_rank in residency.devices
        dp_group = mesh_cache.get_group(residency.devices) if len(residency.devices) > 1 else None
        if is_member:
            if has_meta_tensors(module):
                materialize_meta_module_(module, torch.device("cpu"), seed=42 + state_id)
            cpu_offload_mgr.register_state(state_id, module)
        return MaterializedStateHandle(
            state_id=state_id,
            fqns=fqns,
            module=module,
            residency=residency,
            kind="cpu_offload",
            is_local_rank_member=is_member,
            dp_group=dp_group,
        )


class _Fsdp2AndHsdpStateHandler:
    name = "fsdp2_hsdp"

    def can_handle(self, residency: StateResidency) -> bool:
        return (
            not residency.cpu_offload
            and residency.shard_group_size > 1
            and len(residency.devices) > 1
            and "dp_shard" in residency.shard_axes
        )

    def materialize(
        self,
        *,
        state_id: int,
        fqns: list[str],
        module: nn.Module,
        residency: StateResidency,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
        cpu_offload_mgr: CpuStateOffloadManager,
    ) -> MaterializedStateHandle:
        del cpu_offload_mgr
        is_member = local_rank in residency.devices
        shard_size = max(1, int(residency.shard_group_size))
        total_devs = len(residency.devices)
        is_tp_2d = "tp" in residency.shard_axes and total_devs > shard_size and total_devs % shard_size == 0
        is_hsdp = not is_tp_2d and total_devs > shard_size and total_devs % shard_size == 0

        if is_tp_2d:
            tp_size = total_devs // shard_size
            parent_mesh = mesh_cache.get_mesh_2d(
                residency.devices,
                shard_size,
                tp_size,
                dim_names=("dp_shard", "tp"),
            )
            mesh = parent_mesh["dp_shard"]
            kind = "fsdp2_tp_2d"
        elif is_hsdp:
            dp_rep = total_devs // shard_size
            mesh = mesh_cache.get_mesh_2d(residency.devices, dp_rep, shard_size)
            kind = "hsdp_2d"
        else:
            mesh = mesh_cache.get_mesh_1d(residency.devices, "dp_shard")
            kind = "fsdp2_zero3" if residency.reshard_after_forward else "fsdp2_zero2"

        fsdp_mod: nn.Module | None = None
        if is_member:
            if has_meta_tensors(module):
                materialize_meta_module_(module, device, seed=42 + state_id)
            else:
                module.to(device=device)
            fully_shard(
                module,
                mesh=mesh,
                reshard_after_forward=bool(residency.reshard_after_forward),
            )
            fsdp_mod = module

        return MaterializedStateHandle(
            state_id=state_id,
            fqns=fqns,
            module=module,
            residency=residency,
            kind=kind,
            is_local_rank_member=is_member,
            fsdp_module=fsdp_mod,
        )


class _DdpStateHandler:
    name = "ddp"

    def can_handle(self, residency: StateResidency) -> bool:
        return (
            not residency.cpu_offload
            and residency.shard_group_size <= 1
            and len(residency.devices) > 1
        )

    def materialize(
        self,
        *,
        state_id: int,
        fqns: list[str],
        module: nn.Module,
        residency: StateResidency,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
        cpu_offload_mgr: CpuStateOffloadManager,
    ) -> MaterializedStateHandle:
        del cpu_offload_mgr
        is_member = local_rank in residency.devices
        dp_group = mesh_cache.get_group(residency.devices)
        if is_member:
            if has_meta_tensors(module):
                materialize_meta_module_(module, device, seed=42 + state_id)
            else:
                module.to(device=device)
        return MaterializedStateHandle(
            state_id=state_id,
            fqns=fqns,
            module=module,
            residency=residency,
            kind="ddp",
            is_local_rank_member=is_member,
            dp_group=dp_group,
        )


class _SingleResidentStateHandler:
    name = "single_resident"

    def can_handle(self, residency: StateResidency) -> bool:
        return not residency.cpu_offload and len(residency.devices) == 1

    def materialize(
        self,
        *,
        state_id: int,
        fqns: list[str],
        module: nn.Module,
        residency: StateResidency,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
        cpu_offload_mgr: CpuStateOffloadManager,
    ) -> MaterializedStateHandle:
        del mesh_cache, cpu_offload_mgr
        is_member = local_rank in residency.devices
        if is_member:
            if has_meta_tensors(module):
                materialize_meta_module_(module, device, seed=42 + state_id)
            else:
                module.to(device=device)
        return MaterializedStateHandle(
            state_id=state_id,
            fqns=fqns,
            module=module,
            residency=residency,
            kind="single_resident",
            is_local_rank_member=is_member,
        )


class ParallelAdapter(Protocol):
    """Open-Closed protocol for intra-block multi-dimensional parallelism plugins."""

    name: str

    def can_handle(self, parallel: BlockParallelSpec) -> bool:
        """Return True if this adapter should run for `parallel`."""
        ...

    def apply(
        self,
        *,
        fqn: str,
        module: nn.Module,
        devices: list[int],
        parallel: BlockParallelSpec,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
    ) -> None:
        """Transform `module` in-place to execute under `parallel`."""
        ...


class ParallelAdapterRegistry:
    """Registry of intra-block `ParallelAdapter` plugins (TP/SP/Async-TP, CP, MoE EP)."""

    def __init__(self) -> None:
        self.adapters: list[ParallelAdapter] = []

    def register(self, adapter: ParallelAdapter) -> None:
        """Register an intra-block `ParallelAdapter` plugin."""
        self.adapters.append(adapter)

    def apply_all(
        self,
        *,
        fqn: str,
        module: nn.Module,
        devices: list[int],
        parallel: BlockParallelSpec,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
    ) -> None:
        """Apply every registered adapter matching `parallel`, rejecting unhandled degrees."""
        needs_intra = parallel.tp > 1 or parallel.sp > 1 or parallel.cp > 1 or parallel.ep > 1
        applied = 0
        for adapter in self.adapters:
            if adapter.can_handle(parallel):
                adapter.apply(
                    fqn=fqn,
                    module=module,
                    devices=devices,
                    parallel=parallel,
                    local_rank=local_rank,
                    device=device,
                    mesh_cache=mesh_cache,
                )
                applied += 1
        if needs_intra and applied == 0:
            raise RuntimeError(
                f"Unit {fqn!r} requires intra-block parallelism {parallel}, "
                "but no matching ParallelAdapter is registered."
            )


def build_default_state_registry() -> StateLayoutRegistry:
    """Return a `StateLayoutRegistry` pre-populated with CpuOffload, FSDP2/HSDP, DDP, and SingleResident."""
    reg = StateLayoutRegistry()
    reg.register(_CpuOffloadStateHandler())
    reg.register(_Fsdp2AndHsdpStateHandler())
    reg.register(_DdpStateHandler())
    reg.register(_SingleResidentStateHandler())
    return reg


def build_default_parallel_registry() -> ParallelAdapterRegistry:
    """Return an empty `ParallelAdapterRegistry` ready for TP/CP/EP plugin registration."""
    return ParallelAdapterRegistry()


@dataclass(slots=True)
class MaterializedPlan:
    """Live per-rank materialized modules, runners, communicators, and unified pool."""

    rank: int
    world_size: int
    device: torch.device
    captured: CapturedModelGraph
    plan_dict: dict[str, Any]
    unit_runners: dict[int, SplitBlockRunner]
    state_handles: dict[int, MaterializedStateHandle]
    p2p_channels: DirectionalP2pChannels
    host_offload_pool: PinnedHostOffloadPool
    peer_offload_pool: PeerOffloadPool
    cpu_state_offload: CpuStateOffloadManager
    unified_pool: UnifiedMemoryPool | None
    mesh_cache: DeviceMeshCache
    edge_redistributors: dict[int, Callable[[torch.Tensor], torch.Tensor]] = field(
        default_factory=dict
    )

    def local_trainable_parameters(self) -> list[nn.Parameter]:
        """Return deduplicated trainable parameters resident on this rank (excluding CPU-offloaded)."""
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for handle in self.state_handles.values():
            if not handle.is_local_rank_member or handle.kind == "cpu_offload":
                continue
            for p in handle.module.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params


def _remat_mode_for_unit(
    unit_idx: int,
    step_outputs: list[int],
    value_lifecycles: list[Any],
) -> str:
    for vid in step_outputs:
        if vid < len(value_lifecycles):
            lc = value_lifecycles[vid]
            if lc == "Recompute":
                return "full"
            if isinstance(lc, dict):
                if "SelectiveRemat" in lc:
                    return str(lc["SelectiveRemat"].get("mode", "full"))
                if "BubbleRemat" in lc:
                    return str(lc["BubbleRemat"].get("mode", "full"))
    return "none"


def _sac_policy_fn(mode: str) -> Callable[[Any, Any, Any, Any], CheckpointPolicy]:
    def _policy(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> CheckpointPolicy:
        del ctx, args, kwargs
        op_name = str(op)
        is_attn = "scaled_dot_product" in op_name or "flash_attention" in op_name
        is_mm = "mm" in op_name or "addmm" in op_name or "bmm" in op_name
        if mode == "attn_only":
            return CheckpointPolicy.MUST_RECOMPUTE if is_attn else CheckpointPolicy.MUST_SAVE
        if mode == "ffn_only":
            return (
                CheckpointPolicy.MUST_RECOMPUTE
                if (is_mm and not is_attn)
                else CheckpointPolicy.MUST_SAVE
            )
        return CheckpointPolicy.PREFER_RECOMPUTE

    return _policy


def materialize_plan(
    *,
    captured: CapturedModelGraph,
    compiled_plan_dict: dict[str, Any],
    device: torch.device,
    compile_policy: CompilePolicyConfig,
    memory_pool_cfg: MemoryPoolConfig,
    state_registry: StateLayoutRegistry | None = None,
    parallel_registry: ParallelAdapterRegistry | None = None,
    enable_unified_pool: bool = True,
) -> MaterializedPlan:
    """Materialize a verified `CompiledPlan` onto the local rank using open-closed registries."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    s_reg = state_registry or build_default_state_registry()
    p_reg = parallel_registry or build_default_parallel_registry()
    mesh_cache = DeviceMeshCache(device_type=device.type)
    p2p_channels = DirectionalP2pChannels(device=device)
    cpu_offload_mgr = CpuStateOffloadManager(device=device)
    host_offload_pool = PinnedHostOffloadPool(
        budget_bytes=int(memory_pool_cfg.host_offload_budget_gb * (1024**3)),
        device=device,
    )
    peer_offload_pool = PeerOffloadPool()

    plan_state = compiled_plan_dict["plan"]
    unit_bindings = plan_state["unit_bindings"]
    state_residencies = plan_state["state_residencies"]
    value_lifecycles = plan_state["value_lifecycles"]

    # 1. Apply intra-block ParallelAdapters before state sharding (canonical TP/EP -> FSDP2 order).
    applied_fqns: set[str] = set()
    for step in captured.steps:
        if step.fqn in applied_fqns:
            continue
        binding = unit_bindings[step.step_idx]
        p_raw = binding["parallel"]
        parallel = BlockParallelSpec(
            dp_shard=int(p_raw["dp_shard"]),
            dp_replicate=int(p_raw["dp_replicate"]),
            tp=int(p_raw["tp"]),
            sp=int(p_raw["sp"]),
            cp=int(p_raw["cp"]),
            ep=int(p_raw["ep"]),
        )
        p_reg.apply_all(
            fqn=step.fqn,
            module=step.module,
            devices=[int(d) for d in binding["devices"]],
            parallel=parallel,
            local_rank=rank,
            device=device,
            mesh_cache=mesh_cache,
        )
        applied_fqns.add(step.fqn)

    # 2. Materialize cross-step persistent StateResidencies in canonical StateId order.
    # For FSDP2/HSDP + Selective Activation Checkpointing (SAC), wrap SAC *inside*
    # fully_shard so FSDP2's AllGather stays outside the checkpointed region.
    sac_wrapped_states: set[int] = set()
    state_handles: dict[int, MaterializedStateHandle] = {}
    for sid, res_raw in enumerate(state_residencies):
        residency = StateResidency(
            state_id=int(res_raw["state_id"]),
            devices=[int(d) for d in res_raw["devices"]],
            shard_axes=[str(a) for a in res_raw["shard_axes"]],
            shard_group_size=int(res_raw["shard_group_size"]),
            reshard_after_forward=bool(res_raw["reshard_after_forward"]),
            cpu_offload=bool(res_raw["cpu_offload"]),
            defer_grad_sync=bool(res_raw.get("defer_grad_sync", False)),
            prefetch_distance=int(res_raw.get("prefetch_distance", 1)),
        )
        fqns = captured.state_id_to_fqns[sid]
        canonical_mod = captured.fqn_to_module[fqns[0]]
        step_match = next((st for st in captured.steps if st.state_id == sid), None)
        if step_match is not None:
            b_par = unit_bindings[step_match.step_idx].get("parallel", {})
            if int(b_par.get("tp", 1)) > 1 and "tp" not in residency.shard_axes:
                residency.shard_axes = [*residency.shard_axes, "tp"]
        is_fsdp_sharded = (
            not residency.cpu_offload
            and residency.shard_group_size > 1
            and len(residency.devices) > 1
            and "dp_shard" in residency.shard_axes
        )
        if is_fsdp_sharded and step_match is not None:
            # Check whether this state's forward step requests selective remat.
            rm = _remat_mode_for_unit(
                step_match.step_idx,
                step_match.output_value_ids,
                value_lifecycles,
            )
            if rm in ("attn_only", "ffn_only"):
                policy_fn = _sac_policy_fn(rm)
                canonical_mod = checkpoint_wrapper(
                    canonical_mod,
                    preserve_rng_state=False,
                    context_fn=lambda p=policy_fn: create_selective_checkpoint_contexts(
                        p,
                        allow_cache_entry_mutation=True,
                    ),
                )
                captured.fqn_to_module[fqns[0]] = canonical_mod
                step_match.module = canonical_mod
                sac_wrapped_states.add(sid)

        handler = s_reg.resolve(residency)
        state_handles[sid] = handler.materialize(
            state_id=sid,
            fqns=fqns,
            module=canonical_mod,
            residency=residency,
            local_rank=rank,
            device=device,
            mesh_cache=mesh_cache,
            cpu_offload_mgr=cpu_offload_mgr,
        )

    # 3. Compile blocks and construct operator-agnostic F/Bx/Bw SplitBlockRunners.
    block_compiler = AotBlockCompiler(compile_policy)
    unique_stage_groups = {
        tuple(int(d) for d in b["devices"]) for b in unit_bindings
    }
    defer_bw_plan = (
        len(unique_stage_groups) > 1
        and bool(compiled_plan_dict["plan"]["schedule"].get("defer_backward_weight", False))
    )
    unit_runners: dict[int, SplitBlockRunner] = {}
    for step in captured.steps:
        binding = unit_bindings[step.step_idx]
        devices = [int(d) for d in binding["devices"]]
        if rank not in devices:
            continue
        compile_mode = str(binding.get("compile_mode", "ExplicitPythonOp"))
        remat_mode = (
            "none"
            if (step.state_id is not None and step.state_id in sac_wrapped_states)
            else _remat_mode_for_unit(
                step.step_idx,
                step.output_value_ids,
                value_lifecycles,
            )
        )
        # Keep non-state modules (e.g. rotary_emb, glue) materialized on local device.
        if step.state_id is None:
            if has_meta_tensors(step.module):
                materialize_meta_module_(step.module, device, seed=42 + step.step_idx)
            else:
                step.module.to(device=device)
        compiled_fn = block_compiler.compile_block(
            step.fqn,
            step.module,
            compile_mode,
            non_exportable=step.non_exportable or step.is_glue,
        )
        diff_mask = (
            tuple(vid in captured.differentiable_value_ids for vid in step.input_value_ids)
            if captured.differentiable_value_ids
            else None
        )
        unit_runners[step.step_idx] = SplitBlockRunner(
            step.module,
            remat_mode=remat_mode,
            compiled_callable=compiled_fn,
            call_adapter=step.call_adapter,
            diff_input_mask=diff_mask,
            defer_linear_bw=defer_bw_plan,
        )

    # 4. Initialize the unified lifetime-scoped GPU memory pool on CUDA devices.
    # Persistent parameter states materialized above already reside in PyTorch's default allocator
    # outside `pool.use_pool()`, so size the unified slab for the remaining dynamic lifetime
    # envelope (activations, workspaces, and temporary buffers) clamped strictly within live
    # free GPU HBM (leaving headroom for NCCL communicators and optimizer state allocation).
    unified_pool: UnifiedMemoryPool | None = None
    if enable_unified_pool and device.type == "cuda":
        pool_per_dev = compiled_plan_dict.get("unified_pool_bytes_per_device", [])
        planned_bytes = int(pool_per_dev[rank]) if rank < len(pool_per_dev) else 0
        breakdown_list = compiled_plan_dict.get("metrics", {}).get("per_device_peak_breakdown", [])
        static_already_alloc = (
            int(breakdown_list[rank].get("static_state_bytes", 0))
            if rank < len(breakdown_list) and isinstance(breakdown_list[rank], dict)
            else 0
        )
        dynamic_planned = max(0, planned_bytes - static_already_alloc)
        min_slab = 64 * 1024 * 1024
        desired_slab = max(min_slab, int(dynamic_planned * 1.15) + 32 * 1024 * 1024)
        free_bytes, _ = torch.cuda.mem_get_info(device)
        # Reserve headroom for optimizer states (AdamW m/v), NCCL buffers, and cuBLAS workspaces.
        max_safe_slab = max(min_slab, int(free_bytes * 0.70))
        slab_bytes = min(desired_slab, max_safe_slab)
        planned_reserve = min(dynamic_planned, slab_bytes)
        unified_pool = UnifiedMemoryPool(
            device=device,
            slab_bytes=slab_bytes,
            planned_reserve_bytes=planned_reserve,
            cache_dir=compile_policy.artifact_cache_dir,
            cxx_compiler=compile_policy.cxx_compiler,
        )

    return MaterializedPlan(
        rank=rank,
        world_size=world_size,
        device=device,
        captured=captured,
        plan_dict=compiled_plan_dict,
        unit_runners=unit_runners,
        state_handles=state_handles,
        p2p_channels=p2p_channels,
        host_offload_pool=host_offload_pool,
        peer_offload_pool=peer_offload_pool,
        cpu_state_offload=cpu_offload_mgr,
        unified_pool=unified_pool,
        mesh_cache=mesh_cache,
    )
