# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cluster description and collective times (playbook step 3).

A cluster file (``cluster/*.json``) holds what the latency model needs about
the hardware: GPU peaks and HBM, NVLink domain size, NVLink and NIC line
rates, measured efficiencies, NCCL's measured bus bandwidth curves and the
overlap slowdowns. ``cluster/gb300.json`` describes a 512-GPU GB300 NVL72 cluster.

Collective time = bytes each rank moves / bandwidth:

- NVLink: NCCL's measured bus bandwidth at the message size, from the curve
  of the smallest measured world >= the group (the largest if none);
- a ring across NVLink domains (FSDP spanning domains): the smaller of NVLink
  and the NICs the group has in each domain, ``k x ib_coll_eff x NIC`` with
  ``k`` GPUs of the group per domain (``ib_coll_eff_one_nic`` for k = 1);
- point-to-point across domains (PP hops): ``ib_p2p_eff x NIC``.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Op = Literal["allgather", "reducescatter", "alltoall", "sendrecv"]
Link = Literal["nvlink", "ib_ring", "ib"]

CLUSTERS = Path(__file__).resolve().parent.parent / "cluster"


def log_interp(points: list[tuple[float, float]], x: float) -> float:
    """Piecewise linear in log x through sorted points, clamped at the ends."""
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * math.log(x / x0) / math.log(x1 / x0)
    raise AssertionError("unreachable")


@dataclass(frozen=True, slots=True)
class Slowdown:
    """While a collective overlaps compute, the compute runs ``compute`` x
    slower and the collective ``comm`` x slower."""

    compute: float
    comm: float = 1.0


@dataclass(frozen=True)
class Cluster:
    name: str
    nvlink_domain: int
    hbm_bytes: float
    hbm_bw: float  # bytes / s
    peak_flops: dict[str, float]  # per compute precision
    nvlink_bw: float  # bytes / s per direction (peak; DistMoE's own loads / stores)
    nic_bw: float  # bytes / s per GPU per direction
    ib_p2p_eff: float
    ib_coll_eff: float
    ib_coll_eff_one_nic: float
    overlap_nvlink: Slowdown
    overlap_ib: Slowdown
    overlap_one_nic: Slowdown
    overlap_pp_hop: Slowdown
    curves: dict[
        str, dict[int, list[tuple[float, float]]]
    ]  # op -> world -> (bytes, bytes/s)

    @classmethod
    def load(cls, name_or_path: str) -> "Cluster":
        path = Path(name_or_path)
        if not path.suffix:
            path = CLUSTERS / f"{name_or_path}.json"
        d = json.loads(path.read_text())
        ov = d["overlap"]
        return cls(
            name=d["name"],
            nvlink_domain=d["nvlink_domain"],
            hbm_bytes=d["hbm_bytes"],
            hbm_bw=d["hbm_GBps"] * 1e9,
            peak_flops={k: v * 1e12 for k, v in d["peak_tflops"].items()},
            nvlink_bw=d["nvlink_GBps"] * 1e9,
            nic_bw=d["nic_GBps"] * 1e9,
            ib_p2p_eff=d["ib_p2p_eff"],
            ib_coll_eff=d["ib_coll_eff"],
            ib_coll_eff_one_nic=d["ib_coll_eff_one_nic"],
            overlap_nvlink=Slowdown(**ov["nvlink"]),
            overlap_ib=Slowdown(**ov["ib"]),
            overlap_one_nic=Slowdown(**ov["one_nic"]),
            overlap_pp_hop=Slowdown(**ov["pp_hop"]),
            curves={
                op: {
                    int(w): [(float(b), bw * 1e9) for b, bw in pts]
                    for w, pts in by_world.items()
                }
                for op, by_world in d["nccl_busbw_GBps"].items()
            },
        )

    def nvlink_busbw(self, op: Op, n: int, size: float) -> float:
        by_world = self.curves[op]
        w = min((w for w in by_world if w >= n), default=max(by_world))
        return log_interp(by_world[w], max(size, 1.0))

    def collective_time(
        self, op: Op, size: float, n: int, link: Link, *, domains: int = 1
    ) -> float:
        """Seconds of one collective.

        Args:
            op: The collective.
            size: The whole gathered / reduced tensor (all-gather,
                reduce-scatter), the per-rank buffer (all-to-all), or the
                message (send/recv). Each rank moves ``size (n - 1) / n``
                (``size`` for send/recv).
            n: Ranks in the group.
            link: ``nvlink`` (inside a domain), ``ib_ring`` (a ring spread
                over ``domains`` NVLink domains), ``ib`` (point-to-point
                across domains).
            domains: NVLink domains the group spans evenly (``ib_ring``).
        """
        if n <= 1 or size <= 0:
            return 0.0
        moved = size if op == "sendrecv" else size * (n - 1) / n
        nv = self.nvlink_busbw(op, min(n, self.nvlink_domain), size)
        if link == "ib_ring":
            nics = max(1, n // domains)
            eff = self.ib_coll_eff if nics > 1 else self.ib_coll_eff_one_nic
            return moved / min(nv, nics * self.nic_bw * eff)
        if link == "ib":
            eff = self.ib_p2p_eff if op == "sendrecv" else 1.0
            return moved / (self.nic_bw * eff)
        return moved / nv
