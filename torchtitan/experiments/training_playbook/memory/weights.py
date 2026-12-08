# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Weight footprint per GPU: persistent state + working set (playbook step 1).

Mesh model (one pipeline stage; without PP the stage is the whole cluster):

- The stage's ``stage_gpus = num_gpus / pp`` GPUs form a ``dp x cp x tp``
  mesh. TP splits each TP-sharded dense parameter ``tp`` ways; FSDP shards
  every dense parameter over the remaining ``stage_gpus / tp`` GPUs (CP folds
  into FSDP).
- EP is carved out of the same ``stage_gpus`` GPUs (TP ranks become EP
  ranks): EP splits the experts ``ep`` ways, and FSDP shards each EP rank's
  experts over ``stage_gpus / ep`` GPUs.
- FSDP shards dense parameters evenly (numel / degree). Expert parameters
  are sharded on the expert dim, padded to a multiple of the FSDP degree
  (14 experts over 8 GPUs hold 16).

Persistent state: master weights, gradients and optimizer state, sharded per
the ZeRO stage. Working set: what is kept unsharded to compute:

- ZeRO-1: the stage's compute weights and its gradients (in the reduce
  dtype), for the whole step;
- ZeRO-3 (FSDP): two FSDP units' compute weights and gradients in flight.
  An FSDP unit is one decoder layer; the parameters outside the decoder
  layers (embedding, final norm, LM head) are units of their own.
"""

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal

from torchtitan.experiments.training_playbook.memory.params import ParamRecord

ZeroStage = Literal[1, 3]


@dataclass(frozen=True, slots=True)
class MeshShape:
    """Parallelism degrees. ``ep`` and ``tp`` divide ``num_gpus / pp``."""

    num_gpus: int
    pp: int = 1
    tp: int = 1
    cp: int = 1
    ep: int = 1

    def __post_init__(self):
        if self.num_gpus % self.pp:
            raise ValueError(f"pp {self.pp} does not divide {self.num_gpus} GPUs")
        for name, deg in (
            ("tp", self.tp),
            ("ep", self.ep),
            ("cp * tp", self.cp * self.tp),
        ):
            if self.stage_gpus % deg:
                raise ValueError(
                    f"{name} {deg} does not divide the stage's {self.stage_gpus} GPUs"
                )

    @property
    def stage_gpus(self) -> int:
        return self.num_gpus // self.pp


@dataclass(frozen=True, slots=True)
class WeightFootprint:
    """Bytes per GPU."""

    master: float
    grads: float
    optimizer: float
    compute_weights: float
    grads_in_flight: float

    @property
    def persistent(self) -> float:
        return self.master + self.grads + self.optimizer

    @property
    def working(self) -> float:
        return self.compute_weights + self.grads_in_flight

    @property
    def total(self) -> float:
        return self.persistent + self.working


@dataclass(frozen=True, slots=True)
class Dtypes:
    """Bytes per element of the persistent state (``PrecisionConfig``)."""

    master: int  # PrecisionConfig.dtype
    reduce: int  # PrecisionConfig.reduce_dtype; unsharded gradients


def _local_shape(p: ParamRecord, mesh: MeshShape) -> list[int]:
    shape = list(p.shape)
    dim, deg = (0, mesh.ep) if p.is_expert else (p.tp_dim, mesh.tp)
    if dim is not None and deg > 1:
        if shape[dim] % deg:
            raise ValueError(f"{p.fqn}: dim {dim} of {p.shape} not divisible by {deg}")
        shape[dim] //= deg
    return shape


def _shard_numel(p: ParamRecord, mesh: MeshShape) -> float:
    """Elements of p's FSDP shard on one GPU, padding included."""
    shape = _local_shape(p, mesh)
    if not p.is_expert:
        return math.prod(shape) / (mesh.stage_gpus // mesh.tp)
    fsdp = mesh.stage_gpus // mesh.ep
    # As in torchtitan/distributed/fsdp.py: experts shard on dim 0 unless the
    # stage has more GPUs than experts; then FSDP shards each linear's output
    # features (``Shard(ndim - 2)``, ``linear_param_shard_placements``).
    dim = len(shape) - 2 if mesh.stage_gpus > p.shape[0] else 0
    padded = math.ceil(shape[dim] / fsdp)
    return padded * math.prod(shape) // shape[dim]


def local_numel(p: ParamRecord, mesh: MeshShape) -> int:
    """Elements of p held unsharded on one GPU (after TP / EP, before FSDP)."""
    return math.prod(_local_shape(p, mesh))


def weight_footprint(
    params: Sequence[ParamRecord],
    mesh: MeshShape,
    *,
    zero: ZeroStage,
    dtypes: Dtypes,
    units: Collection[int] | None = None,
) -> WeightFootprint:
    """Weight footprint per GPU of the GPUs holding ``units``.

    Args:
        params: The inventory.
        mesh: Parallelism degrees.
        zero: ZeRO stage. Under PP, TorchTitan's FSDP runs ZeRO-1.
        dtypes: Persistent-state dtypes.
        units: The FSDP units / pipeline positions the GPU holds (see
            ``ParamRecord.unit``); None means the whole model.
    """
    held = [p for p in params if units is None or p.unit in units]
    shard = sum(_shard_numel(p, mesh) for p in held)
    master = dtypes.master * shard
    optimizer = sum(p.optimizer_state_bytes * _shard_numel(p, mesh) for p in held)
    sharded_grads = dtypes.master * shard

    per_unit_w: dict[int, float] = {}
    per_unit_n: dict[int, int] = {}
    for p in held:
        u, n = p.unit, local_numel(p, mesh)
        per_unit_w[u] = per_unit_w.get(u, 0.0) + p.compute_bytes * n
        per_unit_n[u] = per_unit_n.get(u, 0) + n
    stage_w = sum(per_unit_w.values())
    stage_n = sum(per_unit_n.values())
    order = sorted(per_unit_w)

    def two_in_flight(per_unit: dict) -> float:
        if len(order) == 1:
            return per_unit[order[0]]
        return max(per_unit[a] + per_unit[b] for a, b in zip(order, order[1:]))

    if zero == 1:
        return WeightFootprint(master, 0.0, optimizer, stage_w, dtypes.reduce * stage_n)
    return WeightFootprint(
        master,
        sharded_grads,
        optimizer,
        two_in_flight(per_unit_w),
        dtypes.reduce * two_in_flight(per_unit_n),
    )


def virtual_stages(num_layers: int, pp: int, v: int) -> list[list[int]]:
    """Decoder layers of each of the ``pp * v`` virtual stages, the first
    ``num_layers % (pp * v)`` one layer longer; PP rank r runs virtual stages
    r, r + pp, ... (TorchTitan's default even split)."""
    base, extra = divmod(num_layers, pp * v)
    sizes = [base + (1 if i < extra else 0) for i in range(pp * v)]
    starts = [sum(sizes[:i]) for i in range(pp * v)]
    return [list(range(s, s + n)) for s, n in zip(starts, sizes)]


def pipeline_stages(num_layers: int, pp: int, v: int = 1) -> list[list[int]]:
    """Units each PP rank holds: its virtual stages' layers, with the
    embedding (unit -1) on the first virtual stage and the norm / LM head
    (unit ``num_layers``) on the last."""
    vstages = virtual_stages(num_layers, pp, v)
    vstages[0].insert(0, -1)
    vstages[-1].append(num_layers)
    q = pp * v
    return [[u for i in range(r, q, pp) for u in vstages[i]] for r in range(pp)]
