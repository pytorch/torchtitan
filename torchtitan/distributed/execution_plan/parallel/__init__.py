# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-dimensional intra-block parallelism plugins (TP/SP/Async-TP, CP, MoE EP).

Purpose and Design Rationale
----------------------------
Exports all Phase 5 intra-block parallelism plugins that register cleanly into Phase 3's
``ParallelAdapterRegistry`` and ``MaterializedPlan.edge_redistributors`` without altering
Rust core, `materialize.py`, or `engine.py`.

Public API Overview
-------------------
- ``CompositeUnitSpec``, ``select_expert_comm_backend``, ``build_full_parallel_registry``
- ``TensorParallelAdapter``, ``ContextParallelAdapter``, ``ulysses_all_to_all``,
  ``ulysses_attention``, ``ring_attention_forward``
- ``ExpertCommBackend``, ``VectorizedGroupedMoE``, ``ExpertParallelAdapter``,
  ``NcclAllToAllBackend``
- ``all_gather_along_dim``, ``slice_along_dim``, ``build_edge_redistributor``

Example
-------
>>> from torchtitan.distributed.execution_plan.parallel import build_full_parallel_registry
>>> len(build_full_parallel_registry().adapters) == 3
True
"""

from torchtitan.distributed.execution_plan.parallel.embedding_tp import (
    EmbeddingTableParallelAdapter,
    ShardedSparseTable,
    row_shard_range,
)
from torchtitan.distributed.execution_plan.parallel.ep import (
    ExpertCommBackend,
    ExpertParallelAdapter,
    ShardedGrouped3dExperts,
    VectorizedGroupedMoE,
)
from torchtitan.distributed.execution_plan.parallel.ep_nccl import (
    NcclAllToAllBackend,
    NcclDispatchState,
)
from torchtitan.distributed.execution_plan.runtime.redistribute import (
    all_gather_along_dim,
    build_edge_redistributor,
    slice_along_dim,
)
from torchtitan.distributed.execution_plan.parallel.registry import (
    CompositeUnitSpec,
    build_full_parallel_registry,
    select_expert_comm_backend,
)
from torchtitan.distributed.execution_plan.parallel.tp_cp import (
    ContextParallelAdapter,
    TensorParallelAdapter,
    hybrid_2d_cp_attention,
    recurrent_linear_attention_cp_handoff,
    ring_attention_forward,
    ulysses_all_to_all,
    ulysses_attention,
    zigzag_shard_sequence,
    zigzag_unshard_sequence,
)

__all__ = [
    "CompositeUnitSpec",
    "ContextParallelAdapter",
    "EmbeddingTableParallelAdapter",
    "ExpertCommBackend",
    "ExpertParallelAdapter",
    "NcclAllToAllBackend",
    "NcclDispatchState",
    "ShardedGrouped3dExperts",
    "ShardedSparseTable",
    "TensorParallelAdapter",
    "VectorizedGroupedMoE",
    "all_gather_along_dim",
    "build_edge_redistributor",
    "build_full_parallel_registry",
    "hybrid_2d_cp_attention",
    "recurrent_linear_attention_cp_handoff",
    "ring_attention_forward",
    "row_shard_range",
    "select_expert_comm_backend",
    "slice_along_dim",
    "ulysses_all_to_all",
    "ulysses_attention",
    "zigzag_shard_sequence",
    "zigzag_unshard_sequence",
]
