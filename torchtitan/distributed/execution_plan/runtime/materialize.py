# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Open-Closed plan materializer, DeviceMesh cache, and native sharding wiring.

Purpose and Design Rationale
----------------------------
Translates a verified ``CompiledPlan`` and ``CapturedModelGraph`` into live PyTorch
distributed primitives on each rank through two open-closed registries:
- ``StateLayoutRegistry``: materializes orthogonal cross-step persistent state residency
  (``Pi``: ``CpuOffload``, native timeline-driven ``ZeRO-3 / ZeRO-2 / 2D HSDP / 2D TP /
  2D EP``, native coalesced ``DDP``, and ``SingleResident``) backed by
  ``ShardedParameterEngine``.
- ``ParallelAdapterRegistry``: applies intra-block multi-dimensional parallelism (``P``:
  local, and extensible without modifying this file for TP/SP/Async-TP, CP, and MoE EP).

All distributed process groups and ``DeviceMesh`` instances are created in canonical
global order across ranks via ``DeviceMeshCache`` so disjoint pipeline subsets never
deadlock during communicator initialization. Compile-time 2D strip-packing
``memory_offsets`` are bound directly into the process-global ``UnifiedMemoryPool``.

Public API Overview
-------------------
- ``MaterializedStateHandle``: Live handle wrapping a materialized state's module,
  residency metadata, sharding flag, and tied-parameter links.
- ``StateLayoutHandler`` / ``StateLayoutRegistry``: Open-closed state layout extension API.
- ``ParallelAdapter`` / ``ParallelAdapterRegistry``: Open-closed intra-block parallel API.
- ``DeviceMeshCache``: Deduplicated global-order ``DeviceMesh`` and ``ProcessGroup`` builder.
- ``DirectionalP2pChannels``: Re-exported directed pairwise and directional P2P channels.
- ``MaterializedPlan``: Complete materialized runtime bundle bound to one rank.
- ``materialize_plan(...)``: Materialize a ``CompiledPlan`` onto the local rank.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime.materialize import (
...     build_default_state_registry, build_default_parallel_registry,
... )
>>> len(build_default_state_registry().handlers) == 4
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
from torchtitan.distributed.execution_plan.runtime.p2p import DirectionalP2pChannels
from torchtitan.distributed.execution_plan.runtime.redistribute import (
    build_edge_redistributor,
)
from torchtitan.distributed.execution_plan.runtime.sharding import (
    ParameterShardGroup,
    ShardedParameterEngine,
)


@dataclass(slots=True)
class MaterializedStateHandle:
    """Live runtime handle for one materialized persistent state (``StateId``)."""

    state_id: int
    fqns: list[str]
    module: nn.Module
    residency: StateResidency
    kind: str
    is_local_rank_member: bool
    dp_group: dist.ProcessGroup | None = None
    uses_sharding_engine: bool = False
    tied_param_links: tuple[tuple[nn.Module, str, nn.Module, str], ...] = ()
    grad_sync_divisor: int = 1


def _resolve_param_owner(root: nn.Module, rel_param_name: str) -> tuple[nn.Module, str]:
    """Return ``(owner_submodule, attr_name)`` for a dotted ``named_parameters()`` key."""
    cur = getattr(root, "_checkpoint_wrapped_module", root)
    if "." not in rel_param_name:
        return cur, rel_param_name
    sub_path, attr = rel_param_name.rsplit(".", 1)
    return cur.get_submodule(sub_path), attr


def _materialize_module_to_device(
    module: nn.Module,
    device: torch.device,
    *,
    seed: int,
) -> None:
    if has_meta_tensors(module):
        materialize_meta_module_(module, device, seed=seed)
    else:
        module.to(device=device)


class DeviceMeshCache:
    """Deduplicated canonical-order ProcessGroup and DeviceMesh registry."""

    def __init__(self, *, device_type: str = "cuda") -> None:
        self.device_type = device_type
        self._groups: dict[tuple[str, tuple[int, ...]], dist.ProcessGroup] = {}
        self._meshes_1d: dict[tuple[int, ...], DeviceMesh] = {}
        self._meshes_2d: dict[tuple[tuple[int, ...], int, int, tuple[str, str]], DeviceMesh] = {}

    def get_group(
        self,
        ranks: list[int],
        *,
        channel: str = "default",
    ) -> dist.ProcessGroup | None:
        """Create or retrieve a ProcessGroup for ``(channel, ranks)`` collectively across all ranks.

        On CUDA/NCCL, distinct logical channels (e.g. ``"sharding_ag"``, ``"sharding_rs"``,
        ``"sharding_ar"``, ``"ep"``) allocate independent NCCL communicators so cross-stream
        collectives overlap on NVLink/RDMA without serializing on a single ``ncclComm_t``.
        """
        if not dist.is_initialized():
            return None
        eff_channel = channel if self.device_type == "cuda" else "default"
        rank_key = tuple(ranks)
        key = (eff_channel, rank_key)
        if key not in self._groups:
            if (
                eff_channel == "default"
                and len(rank_key) == dist.get_world_size()
                and rank_key == tuple(range(len(rank_key)))
            ):
                self._groups[key] = dist.group.WORLD
            else:
                self._groups[key] = dist.new_group(ranks=list(rank_key))
        return self._groups[key]

    def get_mesh_1d(self, ranks: list[int], dim_name: str = "dp_shard") -> DeviceMesh:
        """Create or retrieve a 1D ``DeviceMesh`` over ``ranks``."""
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
        """Create or retrieve a 2D ``DeviceMesh`` shaped ``(dp_replicate, dp_shard)`` over ``ranks``."""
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


class StateLayoutHandler(Protocol):
    """Open-Closed protocol for materializing one persistent state residency policy."""

    name: str

    def can_handle(self, residency: StateResidency) -> bool:
        """Return True if this handler owns materialization for ``residency``."""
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
        sharding_engine: ShardedParameterEngine,
        grad_sync_divisor: int,
    ) -> MaterializedStateHandle:
        """Materialize ``module`` according to ``residency`` on ``local_rank``."""
        ...


class StateLayoutRegistry:
    """Ordered registry of ``StateLayoutHandler`` plugins."""

    def __init__(self) -> None:
        self.handlers: list[StateLayoutHandler] = []

    def register(self, handler: StateLayoutHandler) -> None:
        """Register a ``StateLayoutHandler`` plugin."""
        self.handlers.append(handler)

    def resolve(self, residency: StateResidency) -> StateLayoutHandler:
        """Return the first handler matching ``residency``, raising if none matches."""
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
        sharding_engine: ShardedParameterEngine,
        grad_sync_divisor: int,
    ) -> MaterializedStateHandle:
        del sharding_engine
        is_member = local_rank in residency.devices
        dp_group: dist.ProcessGroup | None = None
        shard_group: dist.ProcessGroup | None = None
        shard_sz = max(1, int(residency.shard_group_size))
        is_sharded_dp = (
            shard_sz > 1
            and "dp_shard" in residency.shard_axes
            and len(residency.devices) >= shard_sz
            and len(residency.devices) % shard_sz == 0
        )
        if len(residency.devices) > 1:
            if "ep" in residency.shard_axes:
                if shard_sz > 1 and len(residency.devices) % shard_sz == 0:
                    ep_sz = len(residency.devices) // shard_sz
                    for ep_r in range(ep_sz):
                        sub = residency.devices[ep_r::ep_sz]
                        pg = mesh_cache.get_group(sub)
                        if local_rank in sub:
                            dp_group = pg
                            if is_sharded_dp:
                                shard_group = pg
            elif is_sharded_dp and shard_sz < len(residency.devices):
                for base in range(0, len(residency.devices), shard_sz):
                    sub = residency.devices[base : base + shard_sz]
                    pg = mesh_cache.get_group(sub)
                    if local_rank in sub:
                        shard_group = pg
                if "dp_replicate" in residency.shard_axes:
                    for off in range(shard_sz):
                        rep_sub = residency.devices[off::shard_sz]
                        pg = mesh_cache.get_group(rep_sub)
                        if local_rank in rep_sub:
                            dp_group = pg
            else:
                full_pg = mesh_cache.get_group(residency.devices)
                if is_sharded_dp:
                    shard_group = full_pg
                else:
                    dp_group = full_pg
        if is_member:
            cpu_offload_mgr.register_state(
                state_id,
                module,
                shard_group=shard_group,
                seed=42 + state_id,
            )
        return MaterializedStateHandle(
            state_id=state_id,
            fqns=fqns,
            module=module,
            residency=residency,
            kind="cpu_offload",
            is_local_rank_member=is_member,
            dp_group=dp_group,
            grad_sync_divisor=grad_sync_divisor,
        )


def _collect_ep_params(module: nn.Module) -> set[nn.Parameter]:
    """Return all expert-parallel parameters inside ``module``."""
    ep_params: set[nn.Parameter] = set()
    for sub in module.modules():
        if sub is not module and getattr(sub, "_ep_sharded_experts", False):
            for p in sub.parameters():
                ep_params.add(p)
    for p in getattr(module, "_ep_sharded_expert_params", ()):
        ep_params.add(p)
    return ep_params


def _collect_sparse_table_params(module: nn.Module) -> set[nn.Parameter]:
    """Return all owner-routed row-sharded sparse-table parameters inside ``module``."""
    table_params: set[nn.Parameter] = set()
    for sub in module.modules():
        if getattr(sub, "_ep_sparse_table_sharded", False):
            for p in sub.parameters(recurse=False):
                table_params.add(p)
    return table_params


class _NativeShardedStateHandler:
    """Materializes 1D ZeRO-2/3, 2D HSDP, 2D TP+DP, and 2D/pure EP via ``ShardedParameterEngine``."""

    name = "native_sharded"

    def can_handle(self, residency: StateResidency) -> bool:
        return (
            not residency.cpu_offload
            and len(residency.devices) > 1
            and ("dp_shard" in residency.shard_axes or "ep" in residency.shard_axes)
            and (residency.shard_group_size > 1 or "ep" in residency.shard_axes)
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
        sharding_engine: ShardedParameterEngine,
        grad_sync_divisor: int,
    ) -> MaterializedStateHandle:
        del cpu_offload_mgr
        is_member = local_rank in residency.devices
        shard_size = max(1, int(residency.shard_group_size))
        total_devs = len(residency.devices)
        is_ep = "ep" in residency.shard_axes and total_devs % shard_size == 0
        is_tp_2d = (
            not is_ep
            and "tp" in residency.shard_axes
            and total_devs > shard_size
            and total_devs % shard_size == 0
        )
        is_hsdp = (
            not is_ep
            and not is_tp_2d
            and total_devs > shard_size
            and total_devs % shard_size == 0
        )
        eff_reshard = False if len(fqns) > 1 else bool(residency.reshard_after_forward)
        defer_sync = bool(residency.defer_grad_sync)
        fqn_prefix = fqns[0] if fqns else f"state_{state_id}"

        if is_ep:
            ep_size = total_devs // shard_size
            # Intra-node collectives over the same NVLink switch share the default NCCL
            # communicator so AllGather, ReduceScatter, and EP AllToAll never thrash
            # NVLink lanes or compete for SMs across concurrent `ncclComm_t` instances.
            full_dp_ag = mesh_cache.get_group(residency.devices, channel="default")
            full_dp_rs = full_dp_ag
            local_ep_ag: dist.ProcessGroup | None = None
            local_ep_rs: dist.ProcessGroup | None = None
            if shard_size > 1:
                for ep_r in range(ep_size):
                    sub = residency.devices[ep_r::ep_size]
                    pg_sub = mesh_cache.get_group(sub, channel="default")
                    if local_rank in sub:
                        local_ep_ag = pg_sub
                        local_ep_rs = pg_sub
            kind = "native_ep_2d" if shard_size > 1 else "native_ep_dense"
            registered = False
            if is_member:
                _materialize_module_to_device(module, device, seed=42 + state_id)
                ep_params = _collect_ep_params(module)
                sparse_table_params = _collect_sparse_table_params(module)
                dense_scale = float(total_devs) / float(max(1, grad_sync_divisor))
                dense_groups = ParameterShardGroup.from_module(
                    state_id=state_id,
                    module=module,
                    device=device,
                    stream_ctx=sharding_engine.stream_ctx,
                    fqn_prefix=fqn_prefix,
                    exclude_params=ep_params | sparse_table_params,
                    shard_group=full_dp_ag,
                    ag_group=full_dp_ag,
                    rs_group=full_dp_rs,
                    reshard_after_forward=eff_reshard,
                    defer_grad_sync=defer_sync,
                    grad_scale=dense_scale,
                )
                expert_groups = (
                    ParameterShardGroup.from_module(
                        state_id=state_id,
                        module=module,
                        device=device,
                        stream_ctx=sharding_engine.stream_ctx,
                        fqn_prefix=fqn_prefix,
                        include_params=ep_params,
                        shard_group=local_ep_ag if shard_size > 1 else None,
                        ag_group=local_ep_ag if shard_size > 1 else None,
                        rs_group=local_ep_rs if shard_size > 1 else None,
                        reshard_after_forward=eff_reshard if shard_size > 1 else False,
                        defer_grad_sync=defer_sync if shard_size > 1 else False,
                        grad_scale=1.0,
                    )
                    if ep_params
                    else []
                )
                all_groups = [*dense_groups, *expert_groups]
                if all_groups:
                    sharding_engine.register_state_groups(state_id, all_groups)
                    registered = True
                if not dense_groups:
                    kind = "ep_sharded"
            return MaterializedStateHandle(
                state_id=state_id,
                fqns=fqns,
                module=module,
                residency=residency,
                kind=kind,
                is_local_rank_member=is_member,
                dp_group=full_dp_ag,
                uses_sharding_engine=registered,
                grad_sync_divisor=grad_sync_divisor,
            )

        ag_group: dist.ProcessGroup | None = None
        rs_group: dist.ProcessGroup | None = None
        dp_replicate_group: dist.ProcessGroup | None = None
        if is_tp_2d:
            tp_size = total_devs // shard_size
            for tp_r in range(tp_size):
                sub = residency.devices[tp_r::tp_size]
                pg_sub = mesh_cache.get_group(sub, channel="default")
                if local_rank in sub:
                    ag_group = pg_sub
                    rs_group = pg_sub
            kind = "native_tp_2d"
            grad_scale = 1.0
        elif is_hsdp:
            for base in range(0, total_devs, shard_size):
                sub = residency.devices[base : base + shard_size]
                pg_sub = mesh_cache.get_group(sub, channel="default")
                if local_rank in sub:
                    ag_group = pg_sub
                    rs_group = pg_sub
            for off in range(shard_size):
                rep_sub = residency.devices[off::shard_size]
                pg_ar = mesh_cache.get_group(rep_sub, channel="default")
                if local_rank in rep_sub:
                    dp_replicate_group = pg_ar
            kind = "native_hsdp_2d"
            grad_scale = float(total_devs) / float(max(1, grad_sync_divisor))
        else:
            ag_group = mesh_cache.get_group(residency.devices, channel="default")
            rs_group = ag_group
            kind = "native_zero3" if eff_reshard else "native_zero2"
            grad_scale = float(total_devs) / float(max(1, grad_sync_divisor))

        registered = False
        if is_member:
            _materialize_module_to_device(module, device, seed=42 + state_id)
            sparse_table_params = _collect_sparse_table_params(module)
            groups = ParameterShardGroup.from_module(
                state_id=state_id,
                module=module,
                device=device,
                stream_ctx=sharding_engine.stream_ctx,
                fqn_prefix=fqn_prefix,
                exclude_params=sparse_table_params or None,
                shard_group=ag_group,
                ag_group=ag_group,
                rs_group=rs_group,
                dp_replicate_group=dp_replicate_group,
                reshard_after_forward=eff_reshard,
                defer_grad_sync=defer_sync,
                grad_scale=grad_scale,
            )
            if groups:
                sharding_engine.register_state_groups(state_id, groups)
                registered = True

        return MaterializedStateHandle(
            state_id=state_id,
            fqns=fqns,
            module=module,
            residency=residency,
            kind=kind,
            is_local_rank_member=is_member,
            dp_group=dp_replicate_group or ag_group,
            uses_sharding_engine=registered,
            grad_sync_divisor=grad_sync_divisor,
        )


class _DdpStateHandler:
    """Materializes replicated DDP states via flat coalesced ``ParameterShardGroup`` buckets."""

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
        sharding_engine: ShardedParameterEngine,
        grad_sync_divisor: int,
    ) -> MaterializedStateHandle:
        del cpu_offload_mgr
        is_member = local_rank in residency.devices
        dp_group = mesh_cache.get_group(residency.devices, channel="default")
        fqn_prefix = fqns[0] if fqns else f"state_{state_id}"
        registered = False
        if is_member:
            _materialize_module_to_device(module, device, seed=42 + state_id)
            sparse_table_params = _collect_sparse_table_params(module)
            total_devs = len(residency.devices)
            grad_scale = float(total_devs) / float(max(1, grad_sync_divisor))
            groups = ParameterShardGroup.from_module(
                state_id=state_id,
                module=module,
                device=device,
                stream_ctx=sharding_engine.stream_ctx,
                fqn_prefix=fqn_prefix,
                exclude_params=sparse_table_params or None,
                shard_group=None,
                dp_replicate_group=dp_group,
                reshard_after_forward=False,
                defer_grad_sync=True,
                grad_scale=grad_scale,
            )
            if groups:
                sharding_engine.register_state_groups(state_id, groups)
                registered = True
        return MaterializedStateHandle(
            state_id=state_id,
            fqns=fqns,
            module=module,
            residency=residency,
            kind="ddp",
            is_local_rank_member=is_member,
            dp_group=dp_group,
            uses_sharding_engine=registered,
            grad_sync_divisor=grad_sync_divisor,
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
        sharding_engine: ShardedParameterEngine,
        grad_sync_divisor: int,
    ) -> MaterializedStateHandle:
        del mesh_cache, cpu_offload_mgr, sharding_engine
        is_member = local_rank in residency.devices
        if is_member:
            _materialize_module_to_device(module, device, seed=42 + state_id)
        return MaterializedStateHandle(
            state_id=state_id,
            fqns=fqns,
            module=module,
            residency=residency,
            kind="single_resident",
            is_local_rank_member=is_member,
            grad_sync_divisor=grad_sync_divisor,
        )


class ParallelAdapter(Protocol):
    """Open-Closed protocol for intra-block multi-dimensional parallelism plugins."""

    name: str

    def can_handle(self, parallel: BlockParallelSpec) -> bool:
        """Return True if this adapter should run for ``parallel``."""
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
        """Transform ``module`` in-place to execute under ``parallel``."""
        ...


class ParallelAdapterRegistry:
    """Registry of intra-block ``ParallelAdapter`` plugins (TP/SP/Async-TP, CP, MoE EP)."""

    def __init__(self) -> None:
        self.adapters: list[ParallelAdapter] = []

    def register(self, adapter: ParallelAdapter) -> None:
        """Register an intra-block ``ParallelAdapter`` plugin."""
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
        """Apply every registered adapter matching ``parallel``, rejecting unhandled degrees."""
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
    """Return a ``StateLayoutRegistry`` with CpuOffload, NativeSharded, DDP, and SingleResident."""
    reg = StateLayoutRegistry()
    reg.register(_CpuOffloadStateHandler())
    reg.register(_NativeShardedStateHandler())
    reg.register(_DdpStateHandler())
    reg.register(_SingleResidentStateHandler())
    return reg


def build_default_parallel_registry() -> ParallelAdapterRegistry:
    """Return an empty ``ParallelAdapterRegistry`` ready for TP/CP/EP plugin registration."""
    return ParallelAdapterRegistry()


@dataclass(slots=True)
class MaterializedPlan:
    """Live per-rank materialized modules, runners, sharding engine, communicators, and pool."""

    rank: int
    world_size: int
    device: torch.device
    captured: CapturedModelGraph
    plan_dict: dict[str, Any]
    unit_runners: dict[int, SplitBlockRunner]
    state_handles: dict[int, MaterializedStateHandle]
    sharding_engine: ShardedParameterEngine
    p2p_channels: DirectionalP2pChannels
    host_offload_pool: PinnedHostOffloadPool
    peer_offload_pool: PeerOffloadPool
    cpu_state_offload: CpuStateOffloadManager
    unified_pool: UnifiedMemoryPool | None
    mesh_cache: DeviceMeshCache
    edge_redistributors: dict[int, Callable[[torch.Tensor], torch.Tensor]] = field(
        default_factory=dict
    )
    cp_size: int = 1
    cp_group: dist.ProcessGroup | None = None
    cp_mode: str = "auto"

    def local_trainable_parameters(self) -> list[nn.Parameter]:
        """Return deduplicated GPU trainable parameters owned by this rank."""
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for sid, handle in sorted(self.state_handles.items()):
            if not handle.is_local_rank_member or handle.kind == "cpu_offload":
                continue
            if handle.uses_sharding_engine:
                for group in self.sharding_engine.groups_by_state.get(sid, ()):
                    p = group.local_shard
                    if p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
                # Also register owner-routed row-sharded sparse tables (e.g. Engram/N-gram)
                # that are intentionally excluded from ZeRO/FSDP AllGather sharding groups.
                for p in _collect_sparse_table_params(handle.module):
                    if p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
            else:
                for p in handle.module.parameters():
                    if p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
        return params


def _remat_mode_for_unit(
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
) -> MaterializedPlan:
    """Materialize a verified ``CompiledPlan`` onto the local rank using open-closed registries."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    directed_p2p_pairs = DirectionalP2pChannels.collect_directed_pairs(
        compiled_plan_dict.get("timeline", ())
    )

    s_reg = state_registry or build_default_state_registry()
    p_reg = parallel_registry or build_default_parallel_registry()
    mesh_cache = DeviceMeshCache(device_type=device.type)
    sharding_engine = ShardedParameterEngine(device=device)
    p2p_channels = DirectionalP2pChannels(
        device=device,
        directed_p2p_pairs=directed_p2p_pairs,
    )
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

    # 1. Apply intra-block ParallelAdapters before state sharding (canonical TP/EP -> sharding order).
    # Pre-resolve consistent model-wide CP layout (mode + orthogonal EP stride) so input
    # sequence sharding and every attention block agree 100% on token ordering.
    plan_cp_size = max(
        (int(unit_bindings[st.step_idx]["parallel"]["cp"]) for st in captured.steps),
        default=1,
    )
    plan_max_ep = max(
        (int(unit_bindings[st.step_idx]["parallel"]["ep"]) for st in captured.steps),
        default=1,
    )
    plan_cp_stride = 1
    if plan_cp_size > 1 and plan_max_ep > 1:
        if all(
            len(unit_bindings[st.step_idx]["devices"]) % (plan_cp_size * plan_max_ep) == 0
            for st in captured.steps
            if int(unit_bindings[st.step_idx]["parallel"]["cp"]) == plan_cp_size
        ):
            plan_cp_stride = plan_max_ep
    plan_cp_mode = "auto"
    if plan_cp_size > 1:
        cp_adapter = next(
            (a for a in p_reg.adapters if getattr(a, "name", "") == "context_parallel"),
            None,
        )
        if cp_adapter is not None and hasattr(cp_adapter, "resolve_mode"):
            plan_cp_mode = str(
                cp_adapter.resolve_mode(captured.fqn_to_module.values(), plan_cp_size)
            )
        elif cp_adapter is not None:
            plan_cp_mode = str(getattr(cp_adapter, "mode", "auto"))

    applied_fqns: set[str] = set()
    plan_cp_group: dist.ProcessGroup | None = None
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
        if parallel.cp > 1:
            setattr(step.module, "_ep_resolved_cp_mode", plan_cp_mode)
            setattr(step.module, "_ep_cp_stride", plan_cp_stride)
        p_reg.apply_all(
            fqn=step.fqn,
            module=step.module,
            devices=[int(d) for d in binding["devices"]],
            parallel=parallel,
            local_rank=rank,
            device=device,
            mesh_cache=mesh_cache,
        )
        if plan_cp_group is None and parallel.cp == plan_cp_size and plan_cp_size > 1:
            pg = getattr(step.module, "_ep_cp_group", None)
            if pg is not None:
                plan_cp_group = pg
        applied_fqns.add(step.fqn)

    # 2. Materialize cross-step persistent StateResidencies in canonical StateId order.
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
            if int(b_par.get("ep", 1)) > 1 and "ep" not in residency.shard_axes:
                residency.shard_axes = [*residency.shard_axes, "ep"]
        grad_sync_divisor = (
            max(1, len(unit_bindings[step_match.step_idx]["devices"]))
            if step_match is not None
            else max(1, len(residency.devices))
        )

        handler = s_reg.resolve(residency)
        handle = handler.materialize(
            state_id=sid,
            fqns=fqns,
            module=canonical_mod,
            residency=residency,
            local_rank=rank,
            device=device,
            mesh_cache=mesh_cache,
            cpu_offload_mgr=cpu_offload_mgr,
            sharding_engine=sharding_engine,
            grad_sync_divisor=grad_sync_divisor,
        )
        raw_tied_links = captured.state_tied_param_links.get(sid, ())
        if raw_tied_links and handle.is_local_rank_member:
            resolved_links: list[tuple[nn.Module, str, nn.Module, str]] = []
            for other_fqn, other_pname, canon_pname in raw_tied_links:
                other_mod = captured.fqn_to_module[other_fqn]
                other_sub, other_attr = _resolve_param_owner(other_mod, other_pname)
                canon_sub, canon_attr = _resolve_param_owner(canonical_mod, canon_pname)
                other_sub._parameters[other_attr] = canon_sub._parameters[canon_attr]
                resolved_links.append((other_sub, other_attr, canon_sub, canon_attr))
            handle.tied_param_links = tuple(resolved_links)
            for other_fqn in fqns[1:]:
                other_mod = captured.fqn_to_module[other_fqn]
                if has_meta_tensors(other_mod):
                    materialize_meta_module_(other_mod, device, seed=42 + sid)
        state_handles[sid] = handle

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
        remat_mode = _remat_mode_for_unit(step.output_value_ids, value_lifecycles)
        if step.state_id is None:
            _materialize_module_to_device(step.module, device, seed=42 + step.step_idx)
        is_non_exportable = block_compiler.is_non_exportable(
            step.fqn,
            non_exportable=step.non_exportable or step.is_glue,
        )
        use_aot_split_compile = defer_bw_plan and not is_non_exportable
        runner_module = step.module
        if (not use_aot_split_compile) and remat_mode in ("attn_only", "ffn_only"):
            policy_fn = _sac_policy_fn(remat_mode)
            runner_module = checkpoint_wrapper(
                step.module,
                preserve_rng_state=False,
                context_fn=lambda p=policy_fn: create_selective_checkpoint_contexts(
                    p,
                    allow_cache_entry_mutation=True,
                ),
            )
            remat_mode = "none"
        compiled_fn = (
            runner_module
            if use_aot_split_compile
            else block_compiler.compile_block(
                step.fqn,
                runner_module,
                compile_mode,
                non_exportable=is_non_exportable,
            )
        )
        diff_mask = (
            tuple(vid in captured.differentiable_value_ids for vid in step.input_value_ids)
            if captured.differentiable_value_ids
            else None
        )
        unit_runners[step.step_idx] = SplitBlockRunner(
            runner_module,
            remat_mode=remat_mode,
            compile_mode=compile_mode if not is_non_exportable else "ExplicitPythonOp",
            compiled_callable=compiled_fn,
            call_adapter=step.call_adapter,
            diff_input_mask=diff_mask,
            split_bw=defer_bw_plan,
            non_exportable=is_non_exportable,
        )

    # 3b. Wire heterogeneous-boundary activation edge redistributors from `edge_layouts`.
    edge_redistributors: dict[int, Callable[[torch.Tensor], torch.Tensor]] = {}
    edge_layouts = plan_state.get("edge_layouts", ())
    producer_by_vid: dict[int, int] = {}
    for step in captured.steps:
        for ovid in step.output_value_ids:
            producer_by_vid[int(ovid)] = step.step_idx
    for vid, el in enumerate(edge_layouts):
        src_l = str(el.get("src_layout", "Replicated"))
        dst_l = str(el.get("dst_layout", "Replicated"))
        if src_l == dst_l or {src_l, dst_l} == {"EpRouted", "Replicated"}:
            continue
        uid = producer_by_vid.get(vid, 0)
        binding = unit_bindings[uid] if uid < len(unit_bindings) else unit_bindings[0]
        devs = [int(d) for d in binding.get("devices", ())]
        b_par = binding.get("parallel", {})
        intra = max(int(b_par.get("tp", 1)), int(b_par.get("cp", 1)), 1)
        if len(devs) > 1 and intra > 1 and len(devs) % intra == 0:
            local_pg: dist.ProcessGroup | None = None
            for start in range(0, len(devs), intra):
                sub = devs[start : start + intra]
                pg = mesh_cache.get_group(sub)
                if rank in sub:
                    local_pg = pg
            if local_pg is not None:
                edge_redistributors[vid] = build_edge_redistributor(src_l, dst_l, local_pg)
        elif len(devs) > 1:
            pg = mesh_cache.get_group(devs)
            if rank in devs and pg is not None:
                edge_redistributors[vid] = build_edge_redistributor(src_l, dst_l, pg)

    # 4. Attach to the process-global single static GPU memory pool and bind Rust's
    # compile-time 2D strip-packing `memory_offsets` table directly into the slab.
    pool_per_dev = compiled_plan_dict.get("unified_pool_bytes_per_device", [])
    planned_bytes = int(pool_per_dev[rank]) if rank < len(pool_per_dev) else 0
    hbm_fraction = min(0.88, max(0.10, 1.0 - float(memory_pool_cfg.initial_fragmentation_margin)))
    unified_pool = UnifiedMemoryPool.for_device(
        device=device,
        planned_reserve_bytes=planned_bytes,
        hbm_fraction=hbm_fraction,
        cache_dir=compile_policy.artifact_cache_dir,
        cxx_compiler=compile_policy.cxx_compiler,
    )
    if unified_pool is not None and compiled_plan_dict.get("memory_offsets"):
        unified_pool.bind_static_offsets(compiled_plan_dict["memory_offsets"], rank=rank)

    return MaterializedPlan(
        rank=rank,
        world_size=world_size,
        device=device,
        captured=captured,
        plan_dict=compiled_plan_dict,
        unit_runners=unit_runners,
        state_handles=state_handles,
        sharding_engine=sharding_engine,
        p2p_channels=p2p_channels,
        host_offload_pool=host_offload_pool,
        peer_offload_pool=peer_offload_pool,
        cpu_state_offload=cpu_offload_mgr,
        unified_pool=unified_pool,
        mesh_cache=mesh_cache,
        edge_redistributors=edge_redistributors,
        cp_size=plan_cp_size,
        cp_group=plan_cp_group,
        cp_mode=plan_cp_mode,
    )
