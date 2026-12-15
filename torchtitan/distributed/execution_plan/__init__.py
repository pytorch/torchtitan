# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan unified stochastic graph-to-topology execution planner package.

Purpose and Design Rationale
----------------------------
Exposes the stable public configuration and IR contracts of ``execution_plan`` at package
import time without triggering heavy GPU initialization or optional side effects.

Public API Overview
-------------------
- Configuration schemas from ``config``: ``ExecutionPlannerConfig``, ``OracleConfig``,
  ``CompilePolicyConfig``, ``MemoryPoolConfig``, ``SearchConfig``.
- Core IR types from ``ir``: ``TaskGraph``, ``ClusterTopology``, ``PlanState``,
  ``BlockParallelSpec``, ``EmpiricalDistribution``, ``OracleTable``, ``load_rust_core``.

Example
-------
>>> from torchtitan.distributed.execution_plan import ExecutionPlannerConfig
>>> cfg = ExecutionPlannerConfig()
>>> cfg.numeric_equiv
'StrictLossless'
"""

from torchtitan.distributed.execution_plan.config import (
    CompilePolicyConfig,
    ExecutionPlannerConfig,
    MemoryPoolConfig,
    OracleConfig,
    SearchConfig,
)
from torchtitan.distributed.execution_plan.ir import (
    BlockParallelSpec,
    ClusterTopology,
    EmpiricalDistribution,
    OracleTable,
    PlanState,
    TaskGraph,
    load_rust_core,
)

__all__ = [
    "BlockParallelSpec",
    "ClusterTopology",
    "CompilePolicyConfig",
    "EmpiricalDistribution",
    "ExecutionPlannerConfig",
    "MemoryPoolConfig",
    "OracleConfig",
    "OracleTable",
    "PlanState",
    "SearchConfig",
    "TaskGraph",
    "load_rust_core",
]
