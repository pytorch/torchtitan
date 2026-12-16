# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native binary runtime layer, unified memory pool, offload pools, and materializer.

Purpose and Design Rationale
----------------------------
Exposes the sole steady-state execution engine for TorchTitan's execution planner:
- ``UnifiedMemoryPool``, ``UnifiedPoolStats``, ``install_global_unified_pool``:
  Process-global single static GPU memory slab via ``change_current_allocator``
  and ``saved_tensors_hooks``.
- ``PinnedHostOffloadPool`` & ``PeerOffloadPool``: Lossless async HostOffload and BPipe
  PeerOffload activation pools.
- ``CpuStateOffloadManager``: Async layer-wise CPU parameter/optimizer offload.
- ``materialize_plan``, ``StateLayoutRegistry``, ``ParallelAdapterRegistry``,
  ``DirectionalP2pChannels``: Open-Closed plan materialization onto live PyTorch meshes.
- ``ExecutionRuntime``, ``ClusterOomError``, ``StepResult``, ``RuntimeDriftMonitor``:
  Sole native `ep_plan_<hash>.so` execution facade with Step-1 unfused OOM gate.

Public API Overview
-------------------
Re-exports all public symbols from ``memory_pool``, ``offload``, ``cpu_state_offload``,
``materialize``, and ``engine``.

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
from torchtitan.distributed.execution_plan.runtime.engine import (
    ClusterOomError,
    ExecutionRuntime,
    RuntimeDriftMonitor,
    StepResult,
)
from torchtitan.distributed.execution_plan.runtime.materialize import (
    DeviceMeshCache,
    DirectionalP2pChannels,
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
    install_global_unified_pool,
    is_global_unified_pool_installed,
)
from torchtitan.distributed.execution_plan.runtime.offload import (
    OffloadedHandle,
    PeerOffloadPool,
    PinnedHostOffloadPool,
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
    "ParallelAdapter",
    "ParallelAdapterRegistry",
    "PeerOffloadPool",
    "PinnedHostOffloadPool",
    "RuntimeDriftMonitor",
    "StateLayoutHandler",
    "StateLayoutRegistry",
    "StepResult",
    "UnifiedMemoryPool",
    "UnifiedPoolStats",
    "build_default_parallel_registry",
    "build_default_state_registry",
    "install_global_unified_pool",
    "is_global_unified_pool_installed",
    "materialize_plan",
]
