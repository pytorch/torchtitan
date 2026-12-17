# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Batch-Lazy MeasurementOracle package exporting probe contracts and core executors.

Purpose and Design Rationale
----------------------------
Exposes the unified optimization-time empirical measurement interface
(``MeasurementOracle``, ``ProbeContext``, ``ProbeExecutor``, ``ProbeRegistry``) and core
block/communication/overlap executors.

Public API Overview
-------------------
- ``MeasurementOracle`` (from ``core``)
- ``ProbeContext``, ``ProbeExecutor``, ``ProbeRegistry``, ``probe_key_variant`` (from ``probes``)
- ``BlockExecProbeExecutor`` (from ``block_probes``)
- ``CommTransferProbeExecutor``, ``BoundaryRedistProbeExecutor``,
  ``MemoryTransferProbeExecutor``, ``CoRunInterferenceProbeExecutor`` (from ``comm_overlap_probes``)

Example
-------
>>> from torchtitan.distributed.execution_plan.oracle import MeasurementOracle
>>> "BlockExec" in MeasurementOracle.default_registry().list_variants()
True
"""

from torchtitan.distributed.execution_plan.oracle.block_probes import BlockExecProbeExecutor
from torchtitan.distributed.execution_plan.oracle.comm_overlap_probes import (
    BoundaryRedistProbeExecutor,
    CommTransferProbeExecutor,
    CoRunInterferenceProbeExecutor,
    MemoryTransferProbeExecutor,
)
from torchtitan.distributed.execution_plan.oracle.core import MeasurementOracle
from torchtitan.distributed.execution_plan.oracle.empirical_selector import (
    CandidateBenchmarkResult,
    CoRunProbePlanner,
    EmpiricalPlanSelector,
)
from torchtitan.distributed.execution_plan.oracle.probes import (
    ProbeContext,
    ProbeExecutor,
    ProbeRegistry,
    probe_key_variant,
)

__all__ = [
    "BlockExecProbeExecutor",
    "BoundaryRedistProbeExecutor",
    "CandidateBenchmarkResult",
    "CoRunInterferenceProbeExecutor",
    "CoRunProbePlanner",
    "CommTransferProbeExecutor",
    "EmpiricalPlanSelector",
    "MeasurementOracle",
    "MemoryTransferProbeExecutor",
    "ProbeContext",
    "ProbeExecutor",
    "ProbeRegistry",
    "probe_key_variant",
]
