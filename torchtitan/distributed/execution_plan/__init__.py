# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan Unified Stochastic Graph-to-Topology Execution Planner & Native Runtime.

Purpose and Design Rationale
----------------------------
Exposes the concise, user-facing API for automatic multi-dimensional execution planning,
Batch-Lazy GPU empirical probing, unified lifetime-scoped GPU memory pooling, native
C++20 `ep_plan_<hash>.so` execution with segment CUDA Graphs, transparent logical-FQN
DCP checkpointing, explicit opt-in selective FP8 low-precision, and timeline diagnostics.

Public API Overview
-------------------
- ``ExecutionPlannerConfig``, ``OracleConfig``, ``CompilePolicyConfig``,
  ``MemoryPoolConfig``, ``SearchConfig``
- ``ExecutionPlanner``, ``PlannedExecution``
- ``ExecutionPlanEngineBridge``, ``BatchAdapter``, ``auto_plan_and_compile``
- ``ExecutionPlanDcpAdapter``
- ``apply_selective_low_precision``, ``Fp8Linear``, ``LowPrecisionSpec``
- ``export_chrome_trace``, ``render_plan_report_html``
- ``load_rust_core``

Example
-------
>>> from torchtitan.distributed.execution_plan import (
...     ExecutionPlannerConfig,
...     auto_plan_and_compile,
... )
>>> ExecutionPlannerConfig().numeric_equiv
'StrictLossless'
"""

from torchtitan.distributed.execution_plan.capture import OptimizerSpec
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    ExecutionPlannerConfig,
    MemoryPoolConfig,
    OracleConfig,
    SearchConfig,
)
from torchtitan.distributed.execution_plan.dcp_adapter import ExecutionPlanDcpAdapter
from torchtitan.distributed.execution_plan.integration import (
    BatchAdapter,
    ExecutionPlanEngineBridge,
    auto_plan_and_compile,
)
from torchtitan.distributed.execution_plan.ir import load_rust_core
from torchtitan.distributed.execution_plan.planner import (
    ExecutionPlanner,
    PlannedExecution,
)
from torchtitan.distributed.execution_plan.precision import (
    Fp8Linear,
    LowPrecisionSpec,
    apply_selective_low_precision,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    UnifiedMemoryPool,
    UnifiedPoolStats,
    install_global_unified_pool,
    is_global_unified_pool_installed,
)
from torchtitan.distributed.execution_plan.visualize import (
    export_chrome_trace,
    render_plan_report_html,
)

__all__ = [
    "BatchAdapter",
    "CompilePolicyConfig",
    "ExecutionPlanDcpAdapter",
    "ExecutionPlanEngineBridge",
    "ExecutionPlanner",
    "ExecutionPlannerConfig",
    "Fp8Linear",
    "LowPrecisionSpec",
    "MemoryPoolConfig",
    "OptimizerSpec",
    "OracleConfig",
    "PlannedExecution",
    "SearchConfig",
    "UnifiedMemoryPool",
    "UnifiedPoolStats",
    "apply_selective_low_precision",
    "auto_plan_and_compile",
    "export_chrome_trace",
    "install_global_unified_pool",
    "is_global_unified_pool_installed",
    "load_rust_core",
    "render_plan_report_html",
]
