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

from torchtitan.distributed.execution_plan.annotations import (
    ComponentMatcher,
    ComponentMatcherRegistry,
    ComponentRole,
    ComponentSpec,
    annotate_model,
    build_default_component_registry,
    component,
    get_component_spec,
    mark_component,
)
from torchtitan.distributed.execution_plan.capture import OptimizerSpec
from torchtitan.distributed.execution_plan.compiler.ep_overlap_pass import (
    AsyncEpOverlapPass,
    OverlapPassStats,
    reorder_async_ep_overlap,
)
from torchtitan.distributed.execution_plan.compiler.hotspot_report import (
    HotspotEntry,
    OptimizationReport,
)
from torchtitan.distributed.execution_plan.compiler.kernel_backends import (
    CausalConv1dLibraryAdapter,
    DeepEpLibraryAdapter,
    DeepGemmAdapter,
    FlashAttentionAdapter,
    FlashLinearAttentionAdapter,
    KernelBackendHub,
    KernelBackendStatus,
    KernelLibraryAdapter,
    LigerKernelAdapter,
    QuackKernelAdapter,
    build_default_kernel_hub,
    get_default_kernel_hub,
)
from torchtitan.distributed.execution_plan.compiler.kernel_registry import (
    ChunkedCrossEntropyLoss,
    KernelBenchmarkResult,
    KernelOverride,
    KernelRegistry,
    fused_chunked_cross_entropy,
    get_default_kernel_registry,
    register_kernel,
)
from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    ExecutionPlannerConfig,
    LayerConstraint,
    MemoryPoolConfig,
    OracleConfig,
    PlanConstraints,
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
    PrecisionMode,
    PrecisionPolicy,
    PrecisionPolicyReport,
    PrecisionRule,
    apply_selective_low_precision,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    UnifiedMemoryPool,
    UnifiedPoolStats,
    auto_install_unified_pool_if_ready,
    install_global_unified_pool,
    is_global_unified_pool_installed,
)
from torchtitan.distributed.execution_plan.runtime.sharding import (
    ParameterShardGroup,
    ShardedParameterEngine,
)
from torchtitan.distributed.execution_plan.schema.codec import (
    ProtoCodec,
    load_proto_codec,
)
from torchtitan.distributed.execution_plan.visualize import (
    export_chrome_trace,
    render_plan_report_html,
)

# Zero-boilerplate single static GPU slab activation when imported before CUDA initialization.
auto_install_unified_pool_if_ready()

__all__ = [
    "AsyncEpOverlapPass",
    "BatchAdapter",
    "CausalConv1dLibraryAdapter",
    "ChunkedCrossEntropyLoss",
    "CompilePolicyConfig",
    "ComponentMatcher",
    "ComponentMatcherRegistry",
    "ComponentRole",
    "ComponentSpec",
    "DeepEpLibraryAdapter",
    "DeepGemmAdapter",
    "ExecutionPlanDcpAdapter",
    "ExecutionPlanEngineBridge",
    "ExecutionPlanner",
    "ExecutionPlannerConfig",
    "FlashAttentionAdapter",
    "FlashLinearAttentionAdapter",
    "Fp8Linear",
    "HotspotEntry",
    "KernelBackendHub",
    "KernelBackendStatus",
    "KernelBenchmarkResult",
    "KernelLibraryAdapter",
    "KernelOverride",
    "KernelRegistry",
    "LayerConstraint",
    "LigerKernelAdapter",
    "LowPrecisionSpec",
    "MemoryPoolConfig",
    "OptimizationReport",
    "OptimizerSpec",
    "OracleConfig",
    "OverlapPassStats",
    "ParameterShardGroup",
    "PlanConstraints",
    "PlannedExecution",
    "PrecisionMode",
    "PrecisionPolicy",
    "PrecisionPolicyReport",
    "PrecisionRule",
    "ProtoCodec",
    "QuackKernelAdapter",
    "SearchConfig",
    "ShardedParameterEngine",
    "UnifiedMemoryPool",
    "UnifiedPoolStats",
    "annotate_model",
    "apply_selective_low_precision",
    "auto_install_unified_pool_if_ready",
    "auto_plan_and_compile",
    "build_default_component_registry",
    "build_default_kernel_hub",
    "component",
    "export_chrome_trace",
    "fused_chunked_cross_entropy",
    "get_component_spec",
    "get_default_kernel_hub",
    "get_default_kernel_registry",
    "install_global_unified_pool",
    "is_global_unified_pool_installed",
    "load_proto_codec",
    "load_rust_core",
    "mark_component",
    "register_kernel",
    "render_plan_report_html",
    "reorder_async_ep_overlap",
]
