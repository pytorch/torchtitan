# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Open-Closed ProbeSpec contracts and ProbeExecutor registry for MeasurementOracle.

Purpose and Design Rationale
----------------------------
Every empirical measurement performed during compilation (block forward/backward/remat,
collective/P2P transfers, hetero-boundary redistribution, host/peer memory transfers,
GPU-timed overlap interference, and Tier-3 full-plan validation) is identified by a
canonical dict key matching ``rust/execution_plan_core/src/ir/probe.rs::ProbeKey`` and
executed through an open-closed ``ProbeExecutor`` plugin registered in ``ProbeRegistry``.
Adding new parallelism or precision probes requires zero edits to ``MeasurementOracle``.

Public API Overview
-------------------
- ``ProbeContext``: Shared immutable context passed to every ``ProbeExecutor`` (captured
  model graph, real activation snapshot store, device, process groups, oracle config).
- ``ProbeExecutor``: Abstract base class defining ``probe_variant() -> str`` and
  ``execute(key_payload, ctx) -> ProbeRecord``.
- ``ProbeRegistry``: Open-closed registry mapping ``ProbeKey`` variant names to
  ``ProbeExecutor`` instances.
  - ``register(executor)``: register an executor for its ``probe_variant()``.
  - ``get(variant)``: return executor or raise ``KeyError`` (no silent fallback).
  - ``list_variants()``: return sorted registered probe variant names.
- ``probe_key_variant(key)``: extract the Rust serde enum variant name and payload dict.

Example
-------
>>> from torchtitan.distributed.execution_plan.oracle.probes import probe_key_variant
>>> probe_key_variant({"BlockExec": {"archetype_id": 0}})
('BlockExec', {'archetype_id': 0})
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.distributed.execution_plan.activation_stream import ActivationSnapshotStore
from torchtitan.distributed.execution_plan.capture import CapturedModelGraph
from torchtitan.distributed.execution_plan.config import OracleConfig
from torchtitan.distributed.execution_plan.ir import ProbeRecord


def probe_key_variant(key: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Extract the single serde enum variant name and inner payload from a `ProbeKey` dict."""
    if len(key) != 1:
        raise ValueError(f"ProbeKey must have exactly one enum variant key, got {key!r}.")
    variant, payload = next(iter(key.items()))
    if not isinstance(payload, dict):
        raise ValueError(f"ProbeKey.{variant} payload must be a dict, got {type(payload)!r}.")
    return str(variant), payload


@dataclass(slots=True)
class ProbeContext:
    """Shared context supplied to every `ProbeExecutor` during Batch-Lazy measurement."""

    captured: CapturedModelGraph
    activations: ActivationSnapshotStore
    device: torch.device
    config: OracleConfig
    group: dist.ProcessGroup | None = None
    gloo_group: dist.ProcessGroup | None = None
    domain_groups: dict[tuple[int, int], dist.ProcessGroup] = field(default_factory=dict)
    fused_chunked_loss_archetype_id: int | None = None
    fused_chunked_loss_chunk_size: int = 1024


class ProbeExecutor(ABC):
    """Open-Closed plugin executing one `ProbeKey` variant on real hardware."""

    @property
    @abstractmethod
    def probe_variant(self) -> str:
        """Exact Rust `ProbeKey` serde variant name handled by this executor."""

    @abstractmethod
    def execute(
        self,
        key: dict[str, Any],
        payload: dict[str, Any],
        ctx: ProbeContext,
    ) -> ProbeRecord:
        """Run the empirical microbenchmark and return a complete `ProbeRecord`."""


class ProbeRegistry:
    """Open-Closed registry mapping `ProbeKey` variant names to `ProbeExecutor` plugins."""

    def __init__(self) -> None:
        self._executors: dict[str, ProbeExecutor] = {}

    def register(self, executor: ProbeExecutor) -> None:
        """Register `executor` under its declared `probe_variant`."""
        self._executors[executor.probe_variant] = executor

    def get(self, variant: str) -> ProbeExecutor:
        """Return executor for `variant`, raising `KeyError` if unregistered."""
        if variant not in self._executors:
            raise KeyError(
                f"No ProbeExecutor registered for ProbeKey variant {variant!r}. "
                f"Registered: {sorted(self._executors)}."
            )
        return self._executors[variant]

    def list_variants(self) -> list[str]:
        """Return sorted list of registered `ProbeKey` variants."""
        return sorted(self._executors)
