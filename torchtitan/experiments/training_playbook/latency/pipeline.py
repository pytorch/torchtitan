# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-agnostic pieces of the latency model: overlap of a collective with
compute, and an event simulation of the 1F1B / Interleaved 1F1B schedules."""

from collections.abc import Sequence

from torchtitan.experiments.training_playbook.latency.cluster import Slowdown


def overlap(
    comm: float, window: float, slowdown: Slowdown
) -> tuple[float, float, float]:
    """A collective of solo time ``comm`` overlapping compute of solo time
    ``window``: (exposed time, compute penalty, collective penalty).

    While they run together, the compute runs ``slowdown.compute`` x slower
    and the collective ``slowdown.comm`` x slower; whichever is left runs alone
    at full speed. Exposed is what would not fit even at full speed; the
    collective penalty is the extra exposed time its slowdown causes."""
    if comm <= 0:
        return 0.0, 0.0, 0.0
    comp_sd, comm_sd = slowdown.compute, slowdown.comm
    overlapped_compute = min(comm * comm_sd / comp_sd, window)
    compute_penalty = overlapped_compute * (comp_sd - 1)
    tail = max(0.0, comm - overlapped_compute * comp_sd / comm_sd)
    exposed = max(0.0, comm - window)
    return exposed, compute_penalty, tail - exposed


def simulate_pipeline(
    pp: int,
    v: int,
    num_microbatches: int,
    fwd: Sequence[float],
    bwd: Sequence[float],
    hop: Sequence[float],
) -> float:
    """Time of one step of 1F1B (v = 1) or Interleaved 1F1B on ``pp`` ranks,
    by event simulation in PyTorch's op order.

    Virtual stage q runs on rank q % pp; rank r runs (v - 1) pp + 2 (pp - 1 - r)
    warmup forwards when interleaved (pp - 1 - r otherwise), then alternates
    forward / backward. ``fwd[q]`` / ``bwd[q]``: one microbatch's forward /
    backward time on virtual stage q; ``hop[q]``: a hop across boundary
    q -> q + 1 (either direction). An op starts when its rank is free and its
    input has arrived."""
    P, M = pp, num_microbatches
    Q = P * v

    def nth(k, back):
        mb = (k // Q) * P + k % P if v > 1 else k
        c = (k // P) % v
        return mb, (v - 1 - c if back else c)

    order = []
    for r in range(P):
        n = M * v
        warm = min(n, (v - 1) * P + 2 * (P - 1 - r)) if v > 1 else min(n, P - 1 - r)
        ops = [(0,) + nth(k, False) for k in range(warm)]
        f, b = warm, 0
        while b < n:
            if f < n:
                ops.append((0,) + nth(f, False))
                f += 1
            ops.append((1,) + nth(b, True))
            b += 1
        order.append(ops)
    end: dict = {}
    free, idx = [0.0] * P, [0] * P
    remaining = P * M * v * 2
    while remaining:
        progressed = False
        for r in range(P):
            while idx[r] < len(order[r]):
                back, mb, c = order[r][idx[r]]
                q = c * P + r
                if not back:
                    dep, h = ((0, mb, q - 1), hop[q - 1]) if q > 0 else (None, 0.0)
                else:
                    dep, h = (
                        ((0, mb, q), 0.0) if q == Q - 1 else ((1, mb, q + 1), hop[q])
                    )
                if dep is not None and dep not in end:
                    break
                if dep is None:
                    ready = 0.0
                else:
                    ready = end[dep] + h
                start = max(free[r], ready)
                free[r] = end[(back, mb, q)] = start + (bwd[q] if back else fwd[q])
                idx[r] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise RuntimeError("pipeline schedule deadlock")
    return max(free)
