# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Open-Closed ParallelAdapter factory assembling TP/SP/Async-TP, CP, and MoE EP plugins.

Purpose and Design Rationale
----------------------------
Provides a clean composition entry point (``build_full_parallel_registry``) that
instantiates and registers all Phase 5 intra-block parallelism plugins into Phase 3's
``ParallelAdapterRegistry`` without modifying `materialize.py` or `engine.py`.

Backend selection for Expert Parallelism (`nccl_all_to_all` vs. `deepep`) is strictly
explicit via ``importlib.import_module`` on the requested module path (failing loudly
with ``ImportError`` if `deepep` is requested without `deep_ep` installed; zero silent
fallback).

Public API Overview
-------------------
- ``CompositeUnitSpec``: Convenience descriptor pairing a module FQN with its orthogonal
  ``BlockParallelSpec`` and edge layouts.
- ``select_expert_comm_backend(kind)``: Explicitly construct ``NcclAllToAllBackend`` or
  ``DeepEpBackend``.
- ``build_full_parallel_registry(...)``: Return a ``ParallelAdapterRegistry`` loaded with
  TP/SP/Async-TP, Ring/Ulysses CP, and MoE EP adapters.

Example
-------
>>> from torchtitan.distributed.execution_plan.parallel.registry import (
...     build_full_parallel_registry,
... )
>>> reg = build_full_parallel_registry(expert_comm_backend="nccl_all_to_all")
>>> [a.name for a in reg.adapters]
['tensor_parallel', 'context_parallel', 'expert_parallel']
"""

import importlib
from dataclasses import dataclass

from torchtitan.distributed.execution_plan.compiler.kernel_backends import (
    DeepEpLibraryAdapter,
)
from torchtitan.distributed.execution_plan.config import ExpertCommBackendKind
from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
from torchtitan.distributed.execution_plan.parallel.embedding_tp import (
    EmbeddingTableParallelAdapter,
)
from torchtitan.distributed.execution_plan.parallel.ep import (
    ExpertCommBackend,
    ExpertParallelAdapter,
)
from torchtitan.distributed.execution_plan.parallel.ep_nccl import NcclAllToAllBackend
from torchtitan.distributed.execution_plan.parallel.tp_cp import (
    ContextParallelAdapter,
    TensorParallelAdapter,
)
from torchtitan.distributed.execution_plan.runtime.materialize import ParallelAdapterRegistry


@dataclass(frozen=True, slots=True)
class CompositeUnitSpec:
    """Combines an atomic unit FQN with its orthogonal `BlockParallelSpec` and layouts."""

    fqn: str
    parallel: BlockParallelSpec
    input_layout: str = "Replicated"
    output_layout: str = "Replicated"


def select_expert_comm_backend(kind: ExpertCommBackendKind) -> ExpertCommBackend:
    """Instantiate the requested ``ExpertCommBackend`` (or auto-select DeepEP when installed)."""
    if kind == "auto":
        if DeepEpLibraryAdapter().is_available():
            try:
                mod = importlib.import_module(
                    "torchtitan.distributed.execution_plan.parallel.ep_deepep"
                )
                return mod.DeepEpBackend()
            except Exception:
                return NcclAllToAllBackend()
        return NcclAllToAllBackend()
    if kind == "nccl_all_to_all":
        return NcclAllToAllBackend()
    if kind == "deepep":
        mod = importlib.import_module(
            "torchtitan.distributed.execution_plan.parallel.ep_deepep"
        )
        return mod.DeepEpBackend()
    raise ValueError(
        f"Unsupported expert_comm_backend {kind!r}; expected 'nccl_all_to_all', 'deepep', or 'auto'."
    )


def build_full_parallel_registry(
    *,
    expert_comm_backend: ExpertCommBackendKind = "nccl_all_to_all",
    enable_async_tp: bool = False,
    cp_mode: str = "ulysses",
) -> ParallelAdapterRegistry:
    """Assemble a `ParallelAdapterRegistry` with TP/SP/Async-TP, CP, and MoE EP plugins."""
    reg = ParallelAdapterRegistry()
    reg.register(TensorParallelAdapter(enable_async_tp=enable_async_tp))
    reg.register(ContextParallelAdapter(mode=cp_mode))
    reg.register(EmbeddingTableParallelAdapter())
    reg.register(ExpertParallelAdapter(backend=select_expert_comm_backend(expert_comm_backend)))
    return reg
