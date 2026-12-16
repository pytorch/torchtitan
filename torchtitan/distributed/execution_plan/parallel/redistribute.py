# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public parallel-package export of differentiable edge layout redistributors.

Purpose and Design Rationale
----------------------------
Re-exports the leaf differentiable collective redistribution primitives from
``torchtitan.distributed.execution_plan.runtime.redistribute`` so callers importing
from ``execution_plan.parallel.redistribute`` receive the exact same functions with an
acyclic package dependency graph.

Public API Overview
-------------------
- ``ulysses_all_to_all(tensor, scatter_dim, gather_dim, cp_group)``
- ``all_gather_along_dim(tensor, dim, group)``
- ``slice_along_dim(tensor, dim, group)``
- ``build_edge_redistributor(src_layout, dst_layout, group)``
"""

from torchtitan.distributed.execution_plan.runtime.redistribute import (
    all_gather_along_dim,
    build_edge_redistributor,
    slice_along_dim,
    ulysses_all_to_all,
)

__all__ = [
    "all_gather_along_dim",
    "build_edge_redistributor",
    "slice_along_dim",
    "ulysses_all_to_all",
]
