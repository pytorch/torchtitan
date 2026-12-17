# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unified Batch-Lazy MeasurementOracle with persistent caching and OOM-safe lockstep barrier.

Purpose and Design Rationale
----------------------------
Serves as the single empirical measurement foundation queried by every optimizer stage.
Instead of profiling all combinations upfront or guessing scaling ratios analytically,
``MeasurementOracle`` measures ONLY the deduplicated missing ``ProbeKey``s requested by
Rust search (`batch_measure(missing_keys)`), persists every result in a content-addressed
on-disk cache keyed by ``(static_hw_id, probe_key_digest)``, and guards every distributed
probe behind an out-of-band 1-byte CPU Gloo all-reduce OOM barrier so a single-rank OOM
records ``ProbeStatus = "Oom"`` cleanly without stalling NCCL.

Academic Background and Formal Definitions
------------------------------------------
- **Batch-Lazy Active Probing**: Partitioning the search-probe boundary at Rayon wave
  boundaries eliminates lock contention while keeping GPU measurement count bounded by
  the small universe of unique `(archetype, parallel_spec, remat_mode)` and Tier-2
  critical-path overlap tuples.
- **Empirical Joint Bootstrap Trace**: Records complete per-step snapshots
  (`JointStepSnapshot`) containing real multi-rank step residuals and per-layer MoE
  routing skew histograms for distribution-free Tier-2 CRN bootstrap replay.

Public API Overview
-------------------
- ``MeasurementOracle``: Unified measurement oracle coordinating cache, OOM-safe
  lockstep probing, and ``OracleTable`` construction.
  - ``register_executor(executor)``: plug in custom ``ProbeExecutor`` implementations.
  - ``batch_measure(keys)``: lazily measure all uncached keys in rank lockstep.
  - ``record_joint_snapshot(step_index, residual_ratio, moe_skews)``: append empirical
    joint step observation for bootstrap replay.
  - ``to_oracle_table()``: export immutable ``OracleTable`` for Rust FFI.

Example
-------
>>> from torchtitan.distributed.execution_plan.oracle.core import MeasurementOracle
>>> isinstance(MeasurementOracle.default_registry().list_variants(), list)
True

References
----------
- Efron, "Bootstrap Methods: Another Look at the Jackknife," Annals of Statistics, 1979.
- Rockafellar and Uryasev, "Optimization of Conditional Value-at-Risk," Journal of Risk,
  2000.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.distributed.execution_plan.ir import (
    CoRunSlowdownRecord,
    EmpiricalDistribution,
    JointStepSnapshot,
    OracleTable,
    ProbeRecord,
)
from torchtitan.distributed.execution_plan.oracle.block_probes import BlockExecProbeExecutor
from torchtitan.distributed.execution_plan.oracle.comm_overlap_probes import (
    BoundaryRedistProbeExecutor,
    CommTransferProbeExecutor,
    CoRunInterferenceProbeExecutor,
    MemoryTransferProbeExecutor,
)
from torchtitan.distributed.execution_plan.oracle.probes import (
    ProbeContext,
    ProbeExecutor,
    ProbeRegistry,
    probe_key_variant,
)
from torchtitan.distributed.execution_plan.plan_cache import atomic_write_json


def _probe_digest(static_hw_id: str, key: dict[str, Any]) -> str:
    raw = json.dumps({"hw": static_hw_id, "key": key}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _gloo_any_failed(local_failed: bool, gloo_group: dist.ProcessGroup | None) -> bool:
    if gloo_group is None or not dist.is_initialized():
        return local_failed
    flag = torch.tensor([1 if local_failed else 0], dtype=torch.int8, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=gloo_group)
    return int(flag.item()) > 0


class MeasurementOracle:
    """Batch-Lazy empirical measurement oracle with persistent cache and OOM-safe lockstep."""

    def __init__(
        self,
        ctx: ProbeContext,
        *,
        static_hw_id: str,
        registry: ProbeRegistry | None = None,
    ) -> None:
        self.ctx = ctx
        self.static_hw_id = static_hw_id
        self.registry = registry if registry is not None else self.default_registry()
        self.cache_dir: Path | None = (
            Path(ctx.config.probe_cache_dir) if ctx.config.probe_cache_dir else None
        )
        self._records: dict[str, ProbeRecord] = {}
        self._slowdowns: dict[str, CoRunSlowdownRecord] = {}
        self._joint_snapshots: list[JointStepSnapshot] = []

        # Seed initial MoE routing skew snapshots captured during streaming activation pass.
        for step_idx, layer_skews in sorted(ctx.activations.moe_skew_ratios_by_step().items()):
            self._joint_snapshots.append(
                JointStepSnapshot(
                    step_index=step_idx,
                    step_residual_ratio=1.0,
                    moe_layer_skew_ratios=layer_skews,
                )
            )

    @staticmethod
    def default_registry() -> ProbeRegistry:
        """Build the default open-closed `ProbeRegistry` with core block/comm/overlap probes."""
        reg = ProbeRegistry()
        reg.register(BlockExecProbeExecutor())
        reg.register(CommTransferProbeExecutor())
        reg.register(BoundaryRedistProbeExecutor())
        reg.register(MemoryTransferProbeExecutor())
        reg.register(CoRunInterferenceProbeExecutor())
        return reg

    def register_executor(self, executor: ProbeExecutor) -> None:
        """Register an additional `ProbeExecutor` plugin into this oracle."""
        self.registry.register(executor)

    def _disk_path(self, digest: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"probe_{digest}.json"

    def _load_cached(self, digest: str) -> bool:
        if digest in self._records:
            return True
        path = self._disk_path(digest)
        if path is None or not path.is_file():
            return False
        raw = json.loads(path.read_text(encoding="utf-8"))
        lat = raw["record"]["latency"]
        rec = ProbeRecord(
            key=raw["record"]["key"],
            latency=EmpiricalDistribution(
                samples_us=list(lat["samples_us"]),
                mean_us=float(lat["mean_us"]),
                std_us=float(lat["std_us"]),
                p50_us=float(lat["p50_us"]),
                p95_us=float(lat["p95_us"]),
                cvar95_us=float(lat["cvar95_us"]),
            ),
            peak_mem_delta_bytes=int(raw["record"]["peak_mem_delta_bytes"]),
            steady_mem_delta_bytes=int(raw["record"]["steady_mem_delta_bytes"]),
            status=str(raw["record"]["status"]),
        )
        self._records[digest] = rec
        if raw.get("slowdown") is not None:
            sd = raw["slowdown"]
            self._slowdowns[digest] = CoRunSlowdownRecord(
                key=sd["key"],
                compute_slowdown=float(sd["compute_slowdown"]),
                comm_slowdown=float(sd["comm_slowdown"]),
            )
        return True

    def _save_cached(
        self,
        digest: str,
        record: ProbeRecord,
        slowdown: CoRunSlowdownRecord | None,
    ) -> None:
        path = self._disk_path(digest)
        if path is None:
            return
        payload = {
            "static_hw_id": self.static_hw_id,
            "record": asdict(record),
            "slowdown": asdict(slowdown) if slowdown is not None else None,
        }
        atomic_write_json(path, payload)

    def batch_measure(self, missing_keys: list[dict[str, Any]]) -> list[ProbeRecord]:
        """Lazily measure all uncached `ProbeKey`s in strict rank lockstep.

        Rank 0 is the sole reader and writer of the persistent probe cache on disk.
        Cache hits are broadcast once at the beginning of the batch so every rank
        executes the exact same sequence of uncached distributed probes without
        shared-filesystem visibility races.
        """
        if not missing_keys:
            return []

        digests = [_probe_digest(self.static_hw_id, key) for key in missing_keys]
        is_dist = dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if is_dist else 0
        ctrl_group = self.ctx.gloo_group if self.ctx.gloo_group is not None else self.ctx.group

        cached_hits: dict[int, tuple[ProbeRecord, CoRunSlowdownRecord | None]] = {}
        if rank == 0:
            for idx, digest in enumerate(digests):
                if self._load_cached(digest):
                    cached_hits[idx] = (self._records[digest], self._slowdowns.get(digest))

        if is_dist:
            payload_obj: list[Any] = [cached_hits if rank == 0 else None]
            dist.broadcast_object_list(payload_obj, src=0, group=ctrl_group)
            cached_hits = payload_obj[0]
            if rank != 0:
                for idx, (rec, sd) in cached_hits.items():
                    digest = digests[idx]
                    self._records[digest] = rec
                    if sd is not None:
                        self._slowdowns[digest] = sd

        results: list[ProbeRecord] = []
        for idx, (key, digest) in enumerate(zip(missing_keys, digests, strict=True)):
            if idx in cached_hits:
                results.append(self._records[digest])
                continue

            variant, payload = probe_key_variant(key)
            executor = self.registry.get(variant)
            is_local_only = isinstance(
                executor, (BlockExecProbeExecutor, MemoryTransferProbeExecutor)
            )

            if is_dist and is_local_only:
                # Single-GPU local probes (BlockExec / MemoryTransfer) execute solely on rank 0
                # to eliminate N-rank Inductor compilation contention on shared host CPUs and
                # broadcast the resulting ProbeRecord over the lightweight CPU control group.
                rec: ProbeRecord | None = None
                if rank == 0:
                    try:
                        rec = executor.execute(key, payload, self.ctx)
                    except torch.cuda.OutOfMemoryError:
                        if self.ctx.device.type == "cuda":
                            torch.cuda.empty_cache()
                        rec = ProbeRecord(
                            key=key,
                            latency=EmpiricalDistribution.from_samples([1e9]),
                            peak_mem_delta_bytes=0,
                            steady_mem_delta_bytes=0,
                            status="Oom",
                        )
                    self._save_cached(digest, rec, None)
                rec_obj: list[Any] = [rec if rank == 0 else None]
                dist.broadcast_object_list(rec_obj, src=0, group=ctrl_group)
                rec = rec_obj[0]
                assert rec is not None
                self._records[digest] = rec
                results.append(rec)
                continue

            local_oom = False
            rec = None
            slowdown: CoRunSlowdownRecord | None = None
            try:
                rec = executor.execute(key, payload, self.ctx)
                if isinstance(executor, CoRunInterferenceProbeExecutor):
                    comp_s, comm_s = executor.last_slowdown_pair
                    slowdown = CoRunSlowdownRecord(
                        key=key,
                        compute_slowdown=comp_s,
                        comm_slowdown=comm_s,
                    )
            except torch.cuda.OutOfMemoryError:
                local_oom = True
                if self.ctx.device.type == "cuda":
                    torch.cuda.empty_cache()

            any_oom = _gloo_any_failed(local_oom, self.ctx.gloo_group)
            if any_oom or rec is None:
                rec = ProbeRecord(
                    key=key,
                    latency=EmpiricalDistribution.from_samples([1e9]),
                    peak_mem_delta_bytes=0,
                    steady_mem_delta_bytes=0,
                    status="Oom",
                )
                slowdown = None

            self._records[digest] = rec
            if slowdown is not None:
                self._slowdowns[digest] = slowdown
            if rank == 0:
                self._save_cached(digest, rec, slowdown)
            results.append(rec)
        return results

    def record_joint_snapshot(
        self,
        step_index: int,
        step_residual_ratio: float,
        moe_layer_skew_ratios: dict[int, float] | None = None,
    ) -> None:
        """Append one coupled multi-rank step observation for Tier-2 bootstrap replay."""
        self._joint_snapshots.append(
            JointStepSnapshot(
                step_index=int(step_index),
                step_residual_ratio=float(step_residual_ratio),
                moe_layer_skew_ratios=dict(moe_layer_skew_ratios or {}),
            )
        )

    def to_oracle_table(self) -> OracleTable:
        """Export all cached empirical records, slowdowns, and joint snapshots as `OracleTable`."""
        return OracleTable(
            records=list(self._records.values()),
            joint_snapshots=list(self._joint_snapshots),
            overlap_slowdowns=list(self._slowdowns.values()),
        )
