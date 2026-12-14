# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unified two-level execution planning, profiling, and runtime subsystem."""

from torchtitan.distributed.execution_plan.capture import (
    CapturedModelGraph,
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.config import (
    CalibrationConfig,
    ExecutionPlannerConfig,
    LifecycleConfig,
    SearchEngineConfig,
    TransportConfig,
)
from torchtitan.distributed.execution_plan.ir import (
    ClusterProbeFeedback,
    ContentionMatrix,
    DeviceSpec,
    DistributionSpec,
    ExecUnit,
    ExecUnitProfile,
    HardwareProfile,
    LinkProfile,
    MeshSpec,
    OpTraceSample,
    StateSpec,
    TaskGraph,
    ValueSpec,
    compute_fingerprint,
    list_registered_strategies,
    rust_calibrate,
    rust_evaluate_tier1,
    rust_evaluate_tier2,
    rust_optimize,
)
from torchtitan.distributed.execution_plan.planner import ExecutionPlanner
from torchtitan.distributed.execution_plan.profiler import (
    FineGrainedTraceRecorder,
    fingerprint_cluster_hardware,
    profile_archetypes,
)
from torchtitan.distributed.execution_plan.runtime import (
    ExecutionRuntime,
    materialize_plan_model,
    prune_model_for_plan,
)
from torchtitan.distributed.execution_plan.transport import (
    BucketedGradSync,
    HybridTransport,
    PinnedHostOffloadPool,
)

__all__ = [
    "BucketedGradSync",
    "CalibrationConfig",
    "CapturedModelGraph",
    "ClusterProbeFeedback",
    "ContentionMatrix",
    "DeviceSpec",
    "DistributionSpec",
    "ExecUnit",
    "ExecUnitProfile",
    "ExecutionPlanner",
    "ExecutionPlannerConfig",
    "ExecutionRuntime",
    "FineGrainedTraceRecorder",
    "HardwareProfile",
    "HybridTransport",
    "LifecycleConfig",
    "LinkProfile",
    "MeshSpec",
    "OpTraceSample",
    "PinnedHostOffloadPool",
    "SearchEngineConfig",
    "StateSpec",
    "TaskGraph",
    "TransportConfig",
    "ValueSpec",
    "build_task_graph",
    "capture_model_graph",
    "compute_fingerprint",
    "fingerprint_cluster_hardware",
    "list_registered_strategies",
    "materialize_plan_model",
    "profile_archetypes",
    "prune_model_for_plan",
    "rust_calibrate",
    "rust_evaluate_tier1",
    "rust_evaluate_tier2",
    "rust_optimize",
]
