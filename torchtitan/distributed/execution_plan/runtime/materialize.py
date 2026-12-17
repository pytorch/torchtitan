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
from torch.distributed.fsdp import FSDPModule, fully_shard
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
from torchtitan.distributed.execution_plan.runtime.redistribute import (
    build_edge_redistributor,
)
from torchtitan.distributed.execution_plan.runtime.cpu_state_offload import (
    CpuStateOffloadManager,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    UnifiedMemoryPool,
    register_unified_pool_stream,
)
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
    extra_fsdp_modules: tuple[nn.Module, ...] = ()
    extra_replicated_params: tuple[nn.Parameter, ...] = ()
    extra_replicated_group: dist.ProcessGroup | None = None
    tied_param_links: tuple[tuple[nn.Module, str, nn.Module, str], ...] = ()
    grad_sync_divisor: int = 1


def _resolve_param_owner(root: nn.Module, rel_param_name: str) -> tuple[nn.Module, str]:
    """Return `(owner_submodule, attr_name)` for a dotted `named_parameters()` key."""
    cur = getattr(root, "_checkpoint_wrapped_module", root)
    if "." not in rel_param_name:
        return cur, rel_param_name
    sub_path, attr = rel_param_name.rsplit(".", 1)
    return cur.get_submodule(sub_path), attr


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
    """Directed pairwise and parity-indexed (`src < dst` / `src > dst`) P2P channels.

    When a compiled timeline specifies active directed P2P pairs `{(src, dst)}`, creates
    dedicated 2-rank NCCL communicators per directed edge (up to `max_pair_groups_per_rank`)
    in deterministic global order across all ranks. Separating `(k -> k+1)`, `(k-1 -> k)`,
    `(k -> k-1)`, and `(k+1 -> k)` onto independent 2-rank communicators eliminates NCCL
    stream head-of-line serialization between left/right neighbors and forward/backward waves
    on 1F1B, ZB-H2, ZB-V, DualPipe-V, and multi-node pipelines. Any overflow pair or dynamic
    peer-offload op uses the parity-indexed directional world channels.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        num_channels: int = 2,
        directed_p2p_pairs: set[tuple[int, int]] | None = None,
        max_pair_groups_per_rank: int = 6,
    ) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.num_channels = max(1, int(num_channels))
        self.forward_pgs: list[dist.ProcessGroup] = []
        self.backward_pgs: list[dist.ProcessGroup] = []
        self.pair_pgs: dict[tuple[int, int], dist.ProcessGroup] = {}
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
        if self.is_cuda:
            for s in self.forward_streams:
                register_unified_pool_stream(device, s)
            for s in self.backward_streams:
                register_unified_pool_stream(device, s)

        if dist.is_initialized() and dist.get_world_size() > 1:
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            world_ranks = list(range(world_size))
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

            if directed_p2p_pairs:
                per_rank_count: dict[int, int] = {}
                for src, dst in sorted(directed_p2p_pairs):
                    if src == dst or not (0 <= src < world_size and 0 <= dst < world_size):
                        continue
                    if (
                        per_rank_count.get(src, 0) >= max_pair_groups_per_rank
                        or per_rank_count.get(dst, 0) >= max_pair_groups_per_rank
                    ):
                        continue
                    pair_ranks = sorted((src, dst))
                    pg = dist.new_group(ranks=pair_ranks)
                    per_rank_count[src] = per_rank_count.get(src, 0) + 1
                    per_rank_count[dst] = per_rank_count.get(dst, 0) + 1
                    if rank in pair_ranks:
                        if warm is not None:
                            dist.all_reduce(warm, group=pg)
                        self.pair_pgs[(src, dst)] = pg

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
        """Return the dedicated directed pairwise group if provisioned, else directional world group."""
        if src_rank == dst_rank:
            raise ValueError(f"P2P transfer requires src_rank != dst_rank, got {src_rank}.")
        pair_pg = self.pair_pgs.get((src_rank, dst_rank))
        if pair_pg is not None:
            return pair_pg
        if not self.forward_pgs or not self.backward_pgs:
            raise RuntimeError("DirectionalP2pChannels requires an initialized multi-rank process group.")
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
                # HSDP (`dp_replicate x dp_shard`) or 2D TP (`dp_shard x tp`): shard across inner
                # `dp_shard` subgroups, and only AllReduce outer replicas when `dp_replicate` is set.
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
        )


def _split_mixed_dtype_params(
    params: list[nn.Parameter],
) -> set[nn.Parameter]:
    """Return minority-dtype params when a module mixes dtypes (e.g., FP32 SSM A_log + BF16 GEMMs).

    PyTorch FSDP2 requires uniform original parameter dtype per FSDPParamGroup. Keeping tiny
    minority-dtype parameters (such as FP32 Gated DeltaNet / Mamba `A_log` / `dt_bias`) in
    `ignored_params` and reducing them via coalesced DP AllReduce preserves exact FP32 numerical
    stability while sharding all primary-dtype weights cleanly with FSDP2.
    """
    bytes_by_dtype: dict[torch.dtype, int] = {}
    for p in params:
        bytes_by_dtype[p.dtype] = bytes_by_dtype.get(p.dtype, 0) + p.numel() * p.element_size()
    if len(bytes_by_dtype) <= 1:
        return set()
    primary_dtype = max(bytes_by_dtype.items(), key=lambda kv: kv[1])[0]
    return {p for p in params if p.dtype != primary_dtype}


class _Fsdp2AndHsdpStateHandler:
    name = "fsdp2_hsdp"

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

        fsdp_mod: nn.Module | None = None
        extra_fsdp: list[nn.Module] = []
        extra_rep_params: list[nn.Parameter] = []
        extra_rep_group: dist.ProcessGroup | None = None
        if is_ep:
            ep_size = total_devs // shard_size
            full_mesh = mesh_cache.get_mesh_1d(residency.devices, "dp_shard")
            dp_ep_mesh = (
                mesh_cache.get_mesh_2d(
                    residency.devices,
                    shard_size,
                    ep_size,
                    dim_names=("dp_shard", "ep"),
                )
                if shard_size > 1
                else None
            )
            full_dp_group = mesh_cache.get_group(residency.devices)
            kind = "fsdp2_ep_2d" if shard_size > 1 else "ep_fsdp2_dense"
            if is_member:
                if has_meta_tensors(module):
                    materialize_meta_module_(module, device, seed=42 + state_id)
                else:
                    module.to(device=device)
                ep_submods = [
                    sub
                    for sub in module.modules()
                    if sub is not module and getattr(sub, "_ep_sharded_experts", False)
                ]
                ep_params: set[nn.Parameter] = {
                    p for sub in ep_submods for p in sub.parameters()
                }
                for p in getattr(module, "_ep_sharded_expert_params", ()):
                    ep_params.add(p)
                reshard = bool(residency.reshard_after_forward)
                if shard_size > 1 and dp_ep_mesh is not None:
                    dp_submesh = dp_ep_mesh["dp_shard"]
                    for sub in ep_submods:
                        if any(True for _ in sub.parameters()):
                            fully_shard(
                                sub,
                                mesh=dp_submesh,
                                reshard_after_forward=reshard,
                            )
                            extra_fsdp.append(sub)
                    if getattr(module, "_ep_sharded_experts", False) and not ep_submods:
                        # Standalone MoE module owning both router and 3D expert weights directly.
                        router_mod = getattr(module, "router", None)
                        if isinstance(router_mod, nn.Module) and any(
                            True for _ in router_mod.parameters()
                        ):
                            fully_shard(
                                router_mod,
                                mesh=full_mesh,
                                reshard_after_forward=reshard,
                            )
                            extra_fsdp.append(router_mod)
                        fully_shard(
                            module,
                            mesh=dp_submesh,
                            reshard_after_forward=reshard,
                        )
                        fsdp_mod = module
                    else:
                        dense_params = [p for p in module.parameters() if p not in ep_params]
                        minor = _split_mixed_dtype_params(dense_params)
                        if minor:
                            extra_rep_params.extend(minor)
                            extra_rep_group = full_dp_group
                        if dense_params:
                            fully_shard(
                                module,
                                mesh=full_mesh,
                                reshard_after_forward=reshard,
                                ignored_params=minor if minor else None,
                            )
                            fsdp_mod = module
                        elif extra_fsdp:
                            fsdp_mod = extra_fsdp.pop(0)
                else:
                    # Pure EP (`dp_for_moe == 1`): never reduce unique expert shards across EP;
                    # shard/reduce any remaining dense weights (attention, norms, router, shared
                    # experts) across all `residency.devices` via `ignored_params=ep_params`.
                    dense_params = [p for p in module.parameters() if p not in ep_params]
                    minor = _split_mixed_dtype_params(dense_params)
                    if minor:
                        extra_rep_params.extend(minor)
                        extra_rep_group = full_dp_group
                    if dense_params:
                        all_ignored = ep_params | minor
                        fully_shard(
                            module,
                            mesh=full_mesh,
                            reshard_after_forward=reshard,
                            ignored_params=all_ignored if all_ignored else None,
                        )
                        fsdp_mod = module
                    else:
                        kind = "ep_sharded"
            return MaterializedStateHandle(
                state_id=state_id,
                fqns=fqns,
                module=module,
                residency=residency,
                kind=kind,
                is_local_rank_member=is_member,
                fsdp_module=fsdp_mod,
                extra_fsdp_modules=tuple(extra_fsdp),
                extra_replicated_params=tuple(extra_rep_params),
                extra_replicated_group=extra_rep_group,
            )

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

        dp_all_group = mesh_cache.get_group(residency.devices)
        if is_member:
            if has_meta_tensors(module):
                materialize_meta_module_(module, device, seed=42 + state_id)
            else:
                module.to(device=device)
            all_params = list(module.parameters())
            minor = _split_mixed_dtype_params(all_params)
            if minor:
                extra_rep_params.extend(minor)
                extra_rep_group = dp_all_group
            # Weight-tied states (`len(fqns) > 1`, e.g. `embed_tokens` + `lm_head`) keep
            # unsharded storage live across forward so tied aliases share the live parameter
            # and accumulate gradients into the canonical module's single post-backward hook.
            eff_reshard = False if len(fqns) > 1 else bool(residency.reshard_after_forward)
            fully_shard(
                module,
                mesh=mesh,
                reshard_after_forward=eff_reshard,
                ignored_params=minor if minor else None,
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
            extra_replicated_params=tuple(extra_rep_params),
            extra_replicated_group=extra_rep_group,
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


def _unify_fsdp_comm_contexts(
    state_handles: dict[int, MaterializedStateHandle],
    device: torch.device,
) -> None:
    """Bind all local FSDP2 modules onto a single shared `FSDPCommContext`.

    Wrapping each block independently with `fully_shard` gives each block its own
    `_state_ctx` (required for per-op backward scheduling) while otherwise creating
    four distinct CUDA streams per block (`4 * L` streams). Sharing one `FSDPCommContext`
    across all local FSDP2 states keeps total comm streams O(1) (4 high-priority streams
    total), enables true cross-layer `all_gather_stream` / `reduce_scatter_stream`
    pipelining, and registers every FSDP2 comm stream once with the unified memory pool.
    """
    if device.type != "cuda":
        return
    fsdp_states: list[Any] = []
    seen_state_ids: set[int] = set()
    for handle in state_handles.values():
        if not handle.is_local_rank_member:
            continue
        mods: list[Any] = []
        if handle.fsdp_module is not None:
            mods.append(handle.fsdp_module)
        mods.extend(handle.extra_fsdp_modules)
        for mod in mods:
            get_state = getattr(mod, "_get_fsdp_state", None)
            if get_state is None:
                continue
            st = get_state()
            if st is None or id(st) in seen_state_ids:
                continue
            seen_state_ids.add(id(st))
            fsdp_states.append(st)
    if not fsdp_states:
        return

    first = fsdp_states[0]
    if hasattr(first, "_lazy_init"):
        first._lazy_init()
    shared_comm_ctx = getattr(first, "_comm_ctx", None)
    if shared_comm_ctx is None:
        return

    for attr in (
        "all_gather_copy_in_stream",
        "all_gather_stream",
        "reduce_scatter_stream",
        "all_reduce_stream",
    ):
        stream = getattr(shared_comm_ctx, attr, None)
        if isinstance(stream, torch.cuda.Stream):
            register_unified_pool_stream(device, stream)

    if len(fsdp_states) <= 1:
        return

    # Neutralize `lazy_init` on the already-initialized shared comm context while running
    # `_lazy_init()` on remaining states so zero duplicate CUDA streams are allocated.
    orig_lazy_init = shared_comm_ctx.lazy_init
    try:
        shared_comm_ctx.lazy_init = lambda _dev: None  # type: ignore[method-assign]
        for st in fsdp_states[1:]:
            st._comm_ctx = shared_comm_ctx
            if hasattr(st, "_lazy_init"):
                st._lazy_init()
            st._comm_ctx = shared_comm_ctx
            for pg in getattr(st, "_fsdp_param_groups", ()):
                pg.comm_ctx = shared_comm_ctx
    finally:
        shared_comm_ctx.lazy_init = orig_lazy_init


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
    """Materialize a verified `CompiledPlan` onto the local rank using open-closed registries."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    directed_p2p_pairs: set[tuple[int, int]] = set()
    for op in compiled_plan_dict.get("timeline", ()):
        kind = op.get("kind")
        if isinstance(kind, dict) and "Comm" in kind:
            comm = kind["Comm"]
            if comm.get("kind") == "P2pSendRecv":
                src_devs = [int(d) for d in comm.get("src_devices", ())]
                dst_devs = [int(d) for d in comm.get("dst_devices", ())]
                n_lanes = max(len(src_devs), len(dst_devs))
                for lane in range(n_lanes):
                    s = src_devs[lane % len(src_devs)]
                    d = dst_devs[lane % len(dst_devs)]
                    if s != d:
                        directed_p2p_pairs.add((s, d))

    s_reg = state_registry or build_default_state_registry()
    p_reg = parallel_registry or build_default_parallel_registry()
    mesh_cache = DeviceMeshCache(device_type=device.type)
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
            if int(b_par.get("ep", 1)) > 1 and "ep" not in residency.shard_axes:
                residency.shard_axes = [*residency.shard_axes, "ep"]
        is_fsdp_sharded = (
            not residency.cpu_offload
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
        handle = handler.materialize(
            state_id=sid,
            fqns=fqns,
            module=canonical_mod,
            residency=residency,
            local_rank=rank,
            device=device,
            mesh_cache=mesh_cache,
            cpu_offload_mgr=cpu_offload_mgr,
        )
        handle.grad_sync_divisor = (
            max(1, len(unit_bindings[step_match.step_idx]["devices"]))
            if step_match is not None
            else max(1, len(residency.devices))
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
        is_non_exportable = block_compiler.is_non_exportable(
            step.fqn,
            non_exportable=step.non_exportable or step.is_glue,
        )
        # When split F/Bx/Bw is active on an exportable local block, `SplitBlockRunner` compiles
        # `(G_F, G_{B_x}, G_{B_w})` directly via `AotJointSplitGraph` using `compile_mode`.
        use_aot_split_compile = (
            defer_bw_plan
            and not is_non_exportable
            and not isinstance(step.module, FSDPModule)
        )
        # Always apply Selective Activation Checkpointing (`checkpoint_wrapper`) *inside*
        # `torch.compile` rather than wrapping `activation_checkpoint` around an already-compiled
        # block (whose graph breaks otherwise collide with AOTAutograd view-meta recomputation).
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

    # 3c. Unify all local FSDP2 modules onto a single shared high-priority `FSDPCommContext`
    # (4 shared CUDA streams total instead of `4 * L`) and register them with the unified pool.
    _unify_fsdp_comm_contexts(state_handles, device)

    # 4. Attach to the process-global single static GPU memory pool (auto-installing when
    # CUDA has not yet initialized its default allocator, and never creating a second side-pool).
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
        edge_redistributors=edge_redistributors,
    )
