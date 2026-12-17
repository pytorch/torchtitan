# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-GPU static-key PlanCacheStore for sub-second compiled plan and native binary reuse.

Purpose and Design Rationale
----------------------------
Computes a content-addressed SHA-256 key strictly from zero-GPU-cost static structural
inputs immediately after meta graph capture (before running any GPU activation streaming,
oracle probing, or Rust search):
`(topology_hash, shape_bucket_key, world_size, static_hw_id, config_hash, precision_tag,
optimizer_spec_hash)`.

On a cache hit, the planner skips all profiling, search, and C++ compilation, directly
loading the verified ``CompiledPlan`` JSON and ``dlopen``-ing the cached native binary
``plan_<hash>.so`` in under a second. All writes are atomic (`mkstemp` + `fsync` +
`os.replace`) so concurrent ranks or crashes never leave partial cache files.

Public API Overview
-------------------
- ``PLAN_CACHE_SCHEMA_VERSION``: integer schema version embedded in every cache key.
- ``atomic_write_json(target, payload)``: crash-safe atomic JSON write helper.
- ``compute_topology_hash(task_graph)``: deterministic SHA-256 over ``TaskGraph`` structure.
- ``StaticPlanCacheKey``: immutable content address built before GPU probing.
  - ``from_static_inputs(...)``: construct from `TaskGraph`, `world_size`, `static_hw_id`,
    `config_dict`, and `optimizer_kind`.
  - ``digest()``: return 64-char hex SHA-256 fingerprint.
- ``PlanCacheStore``: on-disk cache storing compiled plan JSON and native `.so` paths.
  - ``load(key)``: return cached dict or ``None`` if absent or version-mismatched.
  - ``save(key, compiled_plan, native_so_path)``: atomically persist compiled plan & `.so` ref.

Example
-------
>>> from pathlib import Path
>>> from torchtitan.distributed.execution_plan.plan_cache import PlanCacheStore
>>> store = PlanCacheStore("/tmp/ep_plan_cache_example")
>>> isinstance(store.root, Path)
True
"""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from torchtitan.distributed.execution_plan.ir import TaskGraph

PLAN_CACHE_SCHEMA_VERSION = 2


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(target: Path, payload: Any) -> Path:
    """Atomically write canonical JSON to `target` via temp file, fsync, and `os.replace`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def compute_topology_hash(task_graph: TaskGraph) -> str:
    """Compute a deterministic SHA-256 over the parallelism-agnostic `TaskGraph` structure."""
    units_sig = [
        (
            u.id,
            u.archetype_id,
            u.fqn,
            u.kind,
            u.layer_id,
            u.loop_iter,
            u.state_id,
            u.paired_forward,
            u.inputs,
            u.outputs,
            u.precision.dtype_name,
            u.non_exportable,
        )
        for u in task_graph.units
    ]
    values_sig = [
        (v.id, v.kind, v.shape, v.dtype_bytes, v.nbytes, v.precision.dtype_name)
        for v in task_graph.values
    ]
    states_sig = [
        (
            s.id,
            s.name,
            s.param_bytes,
            s.grad_bytes,
            s.opt_bytes,
            s.optimizer_kind,
            s.can_shard,
            s.can_offload_cpu,
            s.expert_param_bytes,
        )
        for s in task_graph.states
    ]
    return _canonical_sha256(
        {
            "units": units_sig,
            "values": values_sig,
            "states": states_sig,
            "wave_m": task_graph.wave.num_microbatches,
            "numeric_equiv": task_graph.numeric_equiv,
        }
    )


@dataclass(frozen=True, slots=True)
class StaticPlanCacheKey:
    """Zero-GPU-cost structural cache key checked before any GPU profiling or search."""

    schema_version: int
    topology_hash: str
    shape_bucket_key: str
    world_size: int
    static_hw_id: str
    config_hash: str
    precision_tag: str
    optimizer_spec_hash: str

    @classmethod
    def from_static_inputs(
        cls,
        task_graph: TaskGraph,
        *,
        world_size: int,
        static_hw_id: str,
        config_dict: dict[str, Any],
        optimizer_kind: str,
    ) -> "StaticPlanCacheKey":
        """Build a `StaticPlanCacheKey` purely from meta-captured graph and static env info."""
        return cls(
            schema_version=PLAN_CACHE_SCHEMA_VERSION,
            topology_hash=compute_topology_hash(task_graph),
            shape_bucket_key=task_graph.shape_bucket_key,
            world_size=int(world_size),
            static_hw_id=static_hw_id,
            config_hash=_canonical_sha256(config_dict),
            precision_tag=task_graph.numeric_equiv,
            optimizer_spec_hash=_canonical_sha256({"optimizer_kind": optimizer_kind}),
        )

    def digest(self) -> str:
        """Return deterministic 64-character hex SHA-256 fingerprint."""
        return _canonical_sha256(asdict(self))


class PlanCacheStore:
    """Content-addressed persistent store for compiled execution plans and native `.so` refs."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)

    def path_for(self, key: StaticPlanCacheKey) -> Path:
        """Return the canonical JSON path for `key`."""
        return self.root / f"plan_{key.digest()}.json"

    def load(self, key: StaticPlanCacheKey) -> dict[str, Any] | None:
        """Load cached plan entry if present and matching `PLAN_CACHE_SCHEMA_VERSION`."""
        path = self.path_for(key)
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != PLAN_CACHE_SCHEMA_VERSION:
            return None
        if data.get("key_digest") != key.digest():
            return None
        native_so = data.get("native_so_path")
        if native_so is not None and not Path(native_so).is_file():
            return None
        return data

    def save(
        self,
        key: StaticPlanCacheKey,
        compiled_plan: dict[str, Any],
        *,
        native_so_path: str | None = None,
    ) -> Path:
        """Atomically persist `compiled_plan` and optional compiled native `.so` path."""
        payload = {
            "schema_version": PLAN_CACHE_SCHEMA_VERSION,
            "key_digest": key.digest(),
            "key": asdict(key),
            "compiled_plan": compiled_plan,
            "native_so_path": native_so_path,
        }
        return atomic_write_json(self.path_for(key), payload)
