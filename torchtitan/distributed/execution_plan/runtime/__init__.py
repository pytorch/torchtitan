# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native binary runtime layer, sharding engine, unified pool, offload, and materializer.

Purpose and Design Rationale
----------------------------
Exposes the sole steady-state execution engine for TorchTitan's execution planner:
- ``ShardedParameterEngine``, ``ParameterShardGroup``, ``ShardingStreamContext``:
  Native timeline-driven parameter sharding replacing PyTorch FSDP2.
- ``DirectionalP2pChannels``, ``P2pTransferManager``: Directed pairwise and
  parity-indexed P2P transport.
- ``ValueLivenessTracker``, ``ValueLivenessPlan``: Exact per-op value refcount reclamation.
- ``RuntimeDriftMonitor``: Rolling EMA step-latency drift tracker.
- ``UnifiedMemoryPool``, ``UnifiedPoolStats``, ``install_global_unified_pool``,
  ``auto_install_unified_pool_if_ready``: Process-global single static GPU memory slab
  with compile-time static offset binding.
- ``PinnedHostOffloadPool`` & ``PeerOffloadPool``: Lossless async activation offload.
- ``CpuStateOffloadManager``: Async layer-wise CPU parameter/optimizer offload.
- ``materialize_plan``, ``StateLayoutRegistry``, ``ParallelAdapterRegistry``:
  Open-Closed plan materialization onto live PyTorch distributed groups.
- ``ExecutionRuntime``, ``ClusterOomError``, ``StepResult``: Sole native
  ``ep_plan_<hash>.so`` execution facade with Step-1 unfused OOM gate.

Public API Overview
-------------------
Re-exports all public symbols from ``sharding``, ``p2p``, ``liveness``, ``drift``,
``memory_pool``, ``offload``, ``cpu_state_offload``, ``materialize``, and ``engine``.

Example
-------
>>> from torchtitan.distributed.execution_plan.runtime import build_default_state_registry
>>> len(build_default_state_registry().handlers) == 4
True
"""

from torchtitan.distributed.execution_plan.runtime.cpu_state_offload import (
    CpuStateOffloadManager,
    OffloadedStateSlot,
)
from torchtitan.distributed.execution_plan.runtime.drift import RuntimeDriftMonitor
from torchtitan.distributed.execution_plan.runtime.engine import (
    ClusterOomError,
    ExecutionRuntime,
    StepResult,
)
from torchtitan.distributed.execution_plan.runtime.liveness import (
    ValueLivenessPlan,
    ValueLivenessTracker,
)
from torchtitan.distributed.execution_plan.runtime.materialize import (
    DeviceMeshCache,
    MaterializedPlan,
    MaterializedStateHandle,
    ParallelAdapter,
    ParallelAdapterRegistry,
    StateLayoutHandler,
    StateLayoutRegistry,
    build_default_parallel_registry,
    build_default_state_registry,
    materialize_plan,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    UnifiedMemoryPool,
    UnifiedPoolStats,
    auto_install_unified_pool_if_ready,
    install_global_unified_pool,
    is_global_unified_pool_installed,
)
from torchtitan.distributed.execution_plan.runtime.offload import (
    OffloadedHandle,
    PeerOffloadPool,
    PinnedHostOffloadPool,
)
from torchtitan.distributed.execution_plan.runtime.p2p import (
    DirectionalP2pChannels,
    P2pTransferManager,
)
from torchtitan.distributed.execution_plan.runtime.sharding import (
    ParamSliceMeta,
    ParameterShardGroup,
    ShardedParameterEngine,
    ShardingStreamContext,
)

__all__ = [
    "ClusterOomError",
    "CpuStateOffloadManager",
    "DeviceMeshCache",
    "DirectionalP2pChannels",
    "ExecutionRuntime",
    "MaterializedPlan",
    "MaterializedStateHandle",
    "OffloadedHandle",
    "OffloadedStateSlot",
    "P2pTransferManager",
    "ParamSliceMeta",
    "ParallelAdapter",
    "ParallelAdapterRegistry",
    "ParameterShardGroup",
    "PeerOffloadPool",
    "PinnedHostOffloadPool",
    "RuntimeDriftMonitor",
    "ShardedParameterEngine",
    "ShardingStreamContext",
    "StateLayoutHandler",
    "StateLayoutRegistry",
    "StepResult",
    "UnifiedMemoryPool",
    "UnifiedPoolStats",
    "ValueLivenessPlan",
    "ValueLivenessTracker",
    "auto_install_unified_pool_if_ready",
    "build_default_parallel_registry",
    "build_default_state_registry",
    "install_global_unified_pool",
    "is_global_unified_pool_installed",
    "materialize_plan",
]
