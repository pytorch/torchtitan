# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fit the activations into what the weights leave (playbook step 2).

A config's peak per GPU for a remat setting is

    weight footprint + in-flight share x one microbatch's stash + extras

- the stash scales with the tokens per GPU (sequence x microbatch / CP / TP);
- the in-flight share is the layer-microbatches the busiest GPU holds, as a
  share of one microbatch through every layer: 1 without PP; on PP rank 0, the
  schedule's microbatches in flight x the layers of each chunk;
- extras are what a step holds beyond the weights and the stash (the
  recompute working set, the loss, allocator slack).

The fit tries the remat settings from cheapest to most memory saved and picks
the first that fits:

    none -> default (recompute the routed experts' w13) -> full remat
"""

from dataclasses import dataclass
from typing import Literal

from torchtitan.experiments.training_playbook.memory.weights import virtual_stages

# "default": TorchTitan's DefaultActivationRematConfig, which saves everything
# but the routed experts' w13 output and recomputes that in the backward.
Remat = Literal["none", "default", "full"]


def pp_inflight(pp: int, v: int, num_microbatches: int) -> int:
    """Chunk-microbatches PP rank 0 holds at its peak: ``pp`` with 1F1B
    (v = 1); with Interleaved 1F1B (PyTorch's ``_get_warmup_ops``),
    ``(v - 1) pp + 2 (pp - 1)`` warmup forward chunks plus the steady state's
    next forward."""
    if v == 1:
        return min(pp, num_microbatches)
    return min((v - 1) * pp + 2 * (pp - 1) + 1, num_microbatches * v)


def inflight_share(num_layers: int, pp: int, v: int, num_microbatches: int) -> float:
    """Layer-microbatches PP rank 0 holds at its peak, as a share of one
    microbatch through all ``num_layers`` layers (1.0 without PP)."""
    if pp == 1:
        return 1.0
    rank0 = virtual_stages(num_layers, pp, v)[0::pp]
    chunk_layers = sum(len(q) for q in rank0) / v
    return pp_inflight(pp, v, num_microbatches) * chunk_layers / num_layers


@dataclass(frozen=True, slots=True)
class FitResult:
    """The cheapest remat setting that fits, or None if none does."""

    remat: Remat | None
    peak: float | None  # bytes per GPU at that setting


def greedy_fit(peaks: dict[Remat, float], budget: float) -> FitResult:
    """Pick the first of none, default, full whose peak (bytes per GPU) fits
    ``budget``."""
    for remat in ("none", "default", "full"):
        if peaks[remat] <= budget:
            return FitResult(remat, peaks[remat])
    return FitResult(None, None)
