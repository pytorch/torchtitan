# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""O(1)-layer streaming real activation capture and router histogram recorder.

Purpose and Design Rationale
----------------------------
Lazy single-block microbenchmarks must run on *real* intermediate activations (capturing
true activation sparsity, variable sequence layouts, and MoE token routing skew) rather
than synthetic random tensors. Naively running an unparallelized 70B+ model before
planning causes OOM.

This module implements **Layer-by-Layer Streaming Capture**:
1. Executes one captured block at a time on `device`, copying its full-width logical input
   tensors (`X_real`) and any MoE router expert dispatch counts to Host CPU memory before
   immediately releasing the block's GPU buffers. Peak GPU memory is strictly `O(1 layer)`.
2. Bounds host RAM usage (`max_host_bytes`) by retaining snapshots only for unique
   archetypes (plus early/middle/late representative layers for MoE archetypes).
3. Provides width-aware slicing (`slice_inputs_for_parallel`) so lazy probes for arbitrary
   `BlockParallelSpec(tp, sp, cp, ep)` slice real logical activations on demand without
   re-capturing the full model.

Public API Overview
-------------------
- ``ActivationSnapshot``: One step's real logical input tensors and MoE routing histogram
  for a specific `(archetype_id, layer_id)` stored in Host CPU RAM.
- ``ActivationSnapshotStore``: Bounded host-memory store of captured real activations.
  - ``record(snapshot)``: store snapshot if within host memory budget.
  - ``get_for_archetype(archetype_id, snapshot_idx)``: fetch cached real input tensors.
  - ``slice_inputs_for_parallel(archetype_id, parallel, device, rank_in_group)``: slice
    real logical activations along TP/SP/CP dims on `device`.
  - ``moe_skew_ratios_by_step()``: extract recorded per-step per-layer MoE routing skew
    ratios for empirical joint bootstrap replay.
- ``stream_capture_real_activations(...)``: run O(1)-layer streaming forward capture over
  `num_snapshots` real sample batches.

Example
-------
>>> import torch, torch.nn as nn
>>> from torchtitan.distributed.execution_plan.capture import capture_model_graph
>>> from torchtitan.distributed.execution_plan.activation_stream import (
...     stream_capture_real_activations,
... )
>>> model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
>>> x = torch.randn(2, 8)
>>> cap = capture_model_graph(model, (x,))
>>> store = stream_capture_real_activations(cap, [(x,)], device=torch.device("cpu"))
>>> len(store.get_for_archetype(0)) >= 1
True
"""

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from torchtitan.distributed.execution_plan.capture import CapturedModelGraph
from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
from torchtitan.distributed.execution_plan.meta_init import (
    dematerialize_to_meta_,
    has_meta_tensors,
    materialize_meta_module_,
)


@dataclass(slots=True)
class ActivationSnapshot:
    """Real logical input tensors and optional MoE router counts for one layer/step."""

    step_index: int
    archetype_id: int
    layer_id: int
    inputs_cpu: list[torch.Tensor]
    moe_expert_counts: list[int] | None = None

    def nbytes(self) -> int:
        """Total CPU memory occupied by stored input tensors."""
        return sum(int(t.numel()) * int(t.element_size()) for t in self.inputs_cpu)


def _select_representative_steps(captured: CapturedModelGraph) -> set[int]:
    """Select one representative step per dense archetype and up to 3 (early/mid/late) for MoE."""
    by_arch: dict[int, list[int]] = {}
    for step in captured.steps:
        by_arch.setdefault(step.archetype_id, []).append(step.step_idx)
    chosen: set[int] = set()
    for aid, step_indices in by_arch.items():
        if captured.archetypes[aid].is_moe and len(step_indices) >= 3:
            chosen.add(step_indices[0])
            chosen.add(step_indices[len(step_indices) // 2])
            chosen.add(step_indices[-1])
        else:
            chosen.add(step_indices[0])
    return chosen


def _extract_moe_counts(module: nn.Module) -> list[int] | None:
    counts = getattr(module, "_last_expert_token_counts", None)
    if counts is None:
        return None
    if isinstance(counts, torch.Tensor):
        return [int(x) for x in counts.detach().to("cpu").reshape(-1).tolist()]
    return [int(x) for x in counts]


@dataclass(frozen=True, slots=True)
class TensorShapeSpec:
    """Lightweight shape/dtype metadata enabling zero-OOM CP/SP-sliced synthesis at 256K-1M+."""

    shape: tuple[int, ...]
    dtype: torch.dtype


def _parse_dtype_name(dtype_str: str) -> torch.dtype:
    name = dtype_str.replace("torch.", "").strip().lower()
    mapping: dict[str, torch.dtype] = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "int64": torch.int64,
        "long": torch.int64,
        "int32": torch.int32,
        "int": torch.int32,
        "bool": torch.bool,
    }
    return mapping.get(name, torch.bfloat16)


def _populate_shape_specs_from_captured(
    store: "ActivationSnapshotStore",
    captured: CapturedModelGraph,
) -> None:
    """Register exact symbolic input shape specs for every archetype from captured ValueSpecs."""
    val_by_id = {int(v.id): v for v in captured.values}
    seen_arch: set[int] = set()
    for step in captured.steps:
        if step.archetype_id in seen_arch:
            continue
        specs: list[TensorShapeSpec] = []
        for vid in step.input_value_ids:
            vspec = val_by_id.get(int(vid))
            if vspec is not None and vspec.shape:
                dtype_name = (
                    str(vspec.precision.dtype_name)
                    if getattr(vspec, "precision", None) is not None
                    else str(getattr(vspec, "dtype", "bfloat16"))
                )
                specs.append(
                    TensorShapeSpec(
                        shape=tuple(int(d) for d in vspec.shape),
                        dtype=_parse_dtype_name(dtype_name),
                    )
                )
        if specs:
            store.record_shape_specs(step.archetype_id, specs)
            seen_arch.add(step.archetype_id)


def _has_large_sparse_table(mod: nn.Module, min_params: int = 1_000_000_000) -> bool:
    for p in mod.parameters(recurse=True):
        if p.ndim == 2 and int(p.numel()) >= min_params:
            return True
    return False


class ActivationSnapshotStore:
    """Bounded host-RAM repository of streaming-captured real logical activations."""

    def __init__(self, max_host_bytes: int = 2 * (1 << 30)) -> None:
        if max_host_bytes <= 0:
            raise ValueError("max_host_bytes must be > 0.")
        self.max_host_bytes = int(max_host_bytes)
        self._used_bytes = 0
        self._by_archetype: dict[int, list[ActivationSnapshot]] = {}
        self._shape_specs_by_archetype: dict[int, list[TensorShapeSpec]] = {}
        self._all_snapshots: list[ActivationSnapshot] = []

    def record_shape_specs(self, archetype_id: int, specs: list[TensorShapeSpec]) -> None:
        """Record zero-byte symbolic input specs for fallback CP/SP-sliced probing."""
        self._shape_specs_by_archetype[int(archetype_id)] = list(specs)

    @property
    def used_bytes(self) -> int:
        """Total bytes currently held in Host CPU RAM."""
        return self._used_bytes

    def record(self, snapshot: ActivationSnapshot) -> bool:
        """Store `snapshot` if within `max_host_bytes`; returns True if stored."""
        sz = snapshot.nbytes()
        if self._used_bytes + sz > self.max_host_bytes:
            return False
        self._used_bytes += sz
        self._by_archetype.setdefault(snapshot.archetype_id, []).append(snapshot)
        self._all_snapshots.append(snapshot)
        return True

    def get_for_archetype(
        self,
        archetype_id: int,
        snapshot_idx: int = 0,
    ) -> list[torch.Tensor]:
        """Return stored real logical CPU input tensors for `archetype_id`."""
        snaps = self._by_archetype.get(archetype_id)
        if not snaps:
            raise KeyError(
                f"No real activation snapshot captured for archetype_id={archetype_id}."
            )
        return snaps[snapshot_idx % len(snaps)].inputs_cpu

    def slice_inputs_for_parallel(
        self,
        archetype_id: int,
        parallel: BlockParallelSpec,
        device: torch.device,
        *,
        rank_in_group: int = 0,
        snapshot_idx: int = 0,
    ) -> list[torch.Tensor]:
        """Move and slice real logical activations onto `device` matching `parallel`."""
        seq_shard_factor = parallel.cp * parallel.sp
        snaps = self._by_archetype.get(archetype_id)
        if not snaps:
            specs = self._shape_specs_by_archetype.get(int(archetype_id))
            if not specs:
                raise KeyError(
                    f"No real activation snapshot captured for archetype_id={archetype_id}."
                )
            gen = torch.Generator(device=device if device.type == "cuda" else "cpu")
            gen.manual_seed(2026 + int(archetype_id))
            synth: list[torch.Tensor] = []
            for spec in specs:
                shape = list(spec.shape)
                if seq_shard_factor > 1:
                    if (
                        len(shape) == 4
                        and shape[2] == shape[3]
                        and shape[2] >= seq_shard_factor
                        and shape[2] % seq_shard_factor == 0
                    ):
                        shape[2] //= seq_shard_factor
                        shape[3] //= seq_shard_factor
                    elif (
                        len(shape) >= 2
                        and shape[1] >= seq_shard_factor
                        and shape[1] % seq_shard_factor == 0
                    ):
                        shape[1] //= seq_shard_factor
                if spec.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
                    synth.append(
                        torch.randint(
                            0, 1024, tuple(shape), dtype=spec.dtype, device=device, generator=gen
                        )
                    )
                elif spec.dtype == torch.bool:
                    synth.append(torch.ones(tuple(shape), dtype=torch.bool, device=device))
                else:
                    synth.append(
                        torch.randn(tuple(shape), dtype=spec.dtype, device=device, generator=gen)
                        * 0.02
                    )
            return synth

        raw_inputs = snaps[snapshot_idx % len(snaps)].inputs_cpu
        out: list[torch.Tensor] = []
        for t in raw_inputs:
            cur = t
            if seq_shard_factor > 1:
                if (
                    cur.ndim == 4
                    and cur.shape[2] == cur.shape[3]
                    and cur.shape[2] >= seq_shard_factor
                    and cur.shape[2] % seq_shard_factor == 0
                ):
                    chunk = cur.shape[2] // seq_shard_factor
                    start = (rank_in_group % seq_shard_factor) * chunk
                    cur = cur[:, :, start : start + chunk, start : start + chunk].contiguous()
                elif (
                    cur.ndim >= 2
                    and cur.shape[1] >= seq_shard_factor
                    and cur.shape[1] % seq_shard_factor == 0
                ):
                    chunk = cur.shape[1] // seq_shard_factor
                    start = (rank_in_group % seq_shard_factor) * chunk
                    cur = cur[:, start : start + chunk].contiguous()
            out.append(cur.to(device=device, non_blocking=False))
        return out

    def moe_skew_ratios_by_step(self) -> dict[int, dict[int, float]]:
        """Compute empirical `max_expert_tokens / mean_expert_tokens` per `(step, layer)`."""
        result: dict[int, dict[int, float]] = {}
        for snap in self._all_snapshots:
            if not snap.moe_expert_counts:
                continue
            total = sum(snap.moe_expert_counts)
            if total <= 0:
                continue
            mean = total / len(snap.moe_expert_counts)
            skew = max(snap.moe_expert_counts) / max(mean, 1e-6)
            result.setdefault(snap.step_index, {})[snap.layer_id] = float(skew)
        return result


def _flatten_tensors(raw: Any, out: list[torch.Tensor]) -> None:
    if isinstance(raw, torch.Tensor):
        out.append(raw)
    elif isinstance(raw, (tuple, list)):
        for item in raw:
            _flatten_tensors(item, out)
    elif isinstance(raw, dict):
        for item in raw.values():
            _flatten_tensors(item, out)


def stream_capture_real_activations(
    captured: CapturedModelGraph,
    sample_batches: list[tuple[Any, ...]],
    *,
    device: torch.device,
    max_host_bytes: int = 2 * (1 << 30),
) -> ActivationSnapshotStore:
    """Execute one layer at a time on `device` to capture real activations with O(1) GPU memory."""
    if not sample_batches:
        raise ValueError("stream_capture_real_activations requires at least one real batch.")

    store = ActivationSnapshotStore(max_host_bytes=max_host_bytes)
    _populate_shape_specs_from_captured(store, captured)
    rep_steps = _select_representative_steps(captured)

    # When sample inputs are on the meta device or a single full-sequence activation exceeds
    # 512 MiB (e.g. 256K-1M context) or any block owns a 1B+ sparse table, skip unsharded
    # single-GPU streaming capture and let `slice_inputs_for_parallel` synthesize exact
    # CP/SP-sliced probe inputs directly on `device` with O(S / CP) memory.
    has_meta_sample = any(
        isinstance(t, torch.Tensor) and t.is_meta
        for batch_args in sample_batches
        for t in batch_args
    )
    max_single_val = max((int(v.nbytes) for v in captured.values), default=0)
    has_giant_table = any(_has_large_sparse_table(st.module) for st in captured.steps)
    if has_meta_sample or max_single_val > 512 * (1 << 20) or has_giant_table:
        return store

    with torch.no_grad():
        for step_idx_batch, batch_args in enumerate(sample_batches):
            val_cpu: dict[int, torch.Tensor] = {}
            for vid, tensor in zip(captured.aux_input_value_ids, batch_args):
                if isinstance(tensor, torch.Tensor):
                    val_cpu[vid] = tensor.detach().to("cpu")

            for step in captured.steps:
                inputs_cpu = [val_cpu[vid] for vid in step.input_value_ids if vid in val_cpu]
                if step.step_idx in rep_steps and inputs_cpu:
                    store.record(
                        ActivationSnapshot(
                            step_index=step_idx_batch,
                            archetype_id=step.archetype_id,
                            layer_id=step.step_idx,
                            inputs_cpu=[t.clone() for t in inputs_cpu],
                            moe_expert_counts=None,
                        )
                    )

                mod = step.module
                was_meta = has_meta_tensors(mod)
                orig_dev = next(
                    (p.device for p in mod.parameters(recurse=True)),
                    next((b.device for b in mod.buffers(recurse=True)), torch.device("cpu")),
                )
                moved = False
                if was_meta:
                    materialize_meta_module_(mod, device, seed=42 + step.step_idx)
                elif orig_dev != device:
                    mod.to(device)
                    moved = True

                dev_inputs = tuple(t.to(device) for t in inputs_cpu)
                if step.call_adapter is not None:
                    out = step.call_adapter.invoke(mod, dev_inputs)
                else:
                    out = mod(*dev_inputs)
                moe_counts = _extract_moe_counts(mod)
                if moe_counts is not None and step.step_idx in rep_steps:
                    snaps = store._by_archetype.get(step.archetype_id, [])
                    if snaps:
                        snaps[-1].moe_expert_counts = moe_counts

                out_tensors: list[torch.Tensor] = []
                _flatten_tensors(out, out_tensors)
                for vid, o_t in zip(step.output_value_ids, out_tensors):
                    val_cpu[vid] = o_t.detach().to("cpu")

                del dev_inputs, out, out_tensors
                if was_meta:
                    dematerialize_to_meta_(mod)
                elif moved:
                    mod.to(orig_dev)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    return store
