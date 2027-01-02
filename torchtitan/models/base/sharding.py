# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sharding types for config-based parallelization.

``ShardingConfig`` is set on each ``Module.Config`` when the model config is
built for a parallelism, and read by ``Module._parallelize(parallelism_context)``. All placements use
``SpmdType`` so they are self-documenting and support multi-dimensional
meshes.
"""

from dataclasses import dataclass, field

import spmd_types as spmd
from spmd_types import SpmdType
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Partial, Placement, Replicate, Shard

from torchtitan.distributed.parallelism_context import MeshAxisName, unfold_dp_axis
from torchtitan.distributed.spmd_types import _per_axis_types, spmd_axes


__all__ = [
    "ShardingConfig",
    "resolve_placements",
    "state_shard_axis",
]


@dataclass(kw_only=True, slots=True)
class ShardingConfig:
    """Declarative sharding for a Module's states and activations.

    All placements use ``SpmdType`` keyed by mesh axis names. At
    ``_parallelize()`` time, parameters and buffers are locally sharded and
    annotated, and activation layouts are asserted at the module boundary.

    Completely dtype-agnostic at this moment -- quantization is
    orthogonal.

    ShardingConfig never inserts collectives. Activation layouts only declare
    what a tensor's SPMD type is at the boundary; any layout change is an
    explicit ``spmd.redistribute`` (or collective) in the module's forward.

    Attributes:
        state_shardings: Parameter/buffer SPMD layouts. Outer dict keys are
            state names.
            e.g. ``{"weight": {TP: Shard(0)}}`` for colwise.
        input_shardings: Input placements, keyed by ``forward()`` arg name.
            Asserted against each input's local SPMD type, and used as the
            local region's input types when ``local_spmd`` is set.
            e.g. ``{"x": {TP: Shard(1)}}``.
        output_shardings: SPMD type of the forward's output. When
            ``local_spmd`` is set, this declares the local region's output
            type. Accepts a single
            ``SpmdType`` (single-output case) or a tuple (multi-
            output case). ``None``
            means "infer from the output" or that there is no local region.
            e.g. ``{TP: Partial()}`` for the MoE wrapper.
        local_spmd: If true, wraps forward with ``spmd.local_map()`` using
            input types from ``input_shardings`` and output types from
            ``output_shardings``.
    """

    state_shardings: dict[str, SpmdType] = field(default_factory=dict)
    input_shardings: dict[str, SpmdType] | None = None
    output_shardings: SpmdType | tuple[SpmdType, ...] | None = None
    local_spmd: bool = False

    def to_dict(self) -> dict:
        """Serialize for JSON logging. Placements become repr strings."""
        return {"repr": repr(self)}


def resolve_placements(
    layout: SpmdType,
    mesh: DeviceMesh,
) -> tuple[Placement, ...]:
    """Resolve an SPMD type against a mesh in axis order.

    Every sharding_config must explicitly declare a placement for every mesh axis
    it will be applied against. Missing declarations raise ``ValueError``;
    extra declarations (axes not in the mesh) are ignored.

    ``Shard(d)`` or ``Partial`` on a size-1 mesh axis is normalized to
    ``Replicate()`` -- all three are operationally identical on a 1-rank axis
    (no data is split, and a sum over a single rank is the identity), but
    DTensor's op rules (placement-equality, view/reshape strict mode, ...)
    treat them as distinct and reject ``Shard``/``Partial`` in places where
    ``Replicate`` would work.
    """
    # TODO(fegin): remove the size-1 ``Shard(d)``/``Partial`` to ``Replicate()``
    # conversion once FlexShard replaces ``fully_shard``.
    assert mesh.mesh_dim_names is not None, "DeviceMesh must have named axes"
    concrete_axis_types = {}
    for axis_name, axis_type in _per_axis_types(layout).items():
        for concrete_axis_name in unfold_dp_axis(axis_name):
            concrete_axis_types[concrete_axis_name] = axis_type

    result = []
    for i, axis_name in enumerate(mesh.mesh_dim_names):
        key = MeshAxisName(axis_name)
        if key not in concrete_axis_types:
            raise ValueError(
                f"ShardingConfig does not declare a placement for mesh axis "
                f"{axis_name!r}. Declared: "
                f"{sorted(k.value for k in spmd_axes(layout))}; "
                f"required: {list(mesh.mesh_dim_names)}."
            )
        p = spmd.spmd_type_to_dtensor_placement(concrete_axis_types[key])
        if isinstance(p, (Shard, Partial)) and mesh.size(i) == 1:
            p = Replicate()
        result.append(p)
    return tuple(result)


def state_shard_axis(
    sharding_config: ShardingConfig | None, state: str, *, dim: int
) -> MeshAxisName | None:
    """Return the mesh axis that shards tensor dim ``dim`` of state ``state``,
    or ``None`` if no axis shards it or the state has no declared layout."""
    if sharding_config is None or state not in sharding_config.state_shardings:
        return None
    axis_types = _per_axis_types(sharding_config.state_shardings[state])
    return next(
        (
            axis
            for axis, axis_type in axis_types.items()
            if isinstance(axis_type, spmd.Shard) and axis_type.dim == dim
        ),
        None,
    )
