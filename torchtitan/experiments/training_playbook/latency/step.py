# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Step time per parallelism config (playbook step 3).

Per layer and microbatch on one GPU, forward and backward separately:

- compute: from the model's cost plug-in (``ModelCosts``): per-layer
  forward / backward times at the config's shapes, the memory-bound work,
  and what remat adds;
- communication, from generic formulas over the parameter inventory and the
  cluster file:
    FSDP: each layer's dense parameters (TP-sharded ones at 1 / tp) gathered
      in the param dtype and reduce-scattered in the reduce dtype over the
      stage's ``stage_gpus / tp`` GPUs; each EP rank's experts over
      ``stage_gpus / ep``; every microbatch under ZeRO-3, once per step under
      ZeRO-1 (PP);
    EP: the MoE kernel's dispatch + combine, ``local tokens x top-k x dispatch
      width x 2 B`` one way per pass, at NVLink's peak (over the NICs for the
      part of the EP group outside the NVLink domain);
    TP (sequence parallel): an all-gather and a reduce-scatter of
      ``tokens x dim x 2 B`` around attention and around the feed-forward;
    CP and PP hop payloads: model hooks;
- overlap: a collective and the compute it hides behind slow each other down
  (``pipeline.overlap``): FSDP behind the neighbouring layer; TP with async TP
  linears behind the dense GEMMs (one of four collectives exposed); CP, and
  TP without async TP, exposed; EP inside the MoE kernel;
- PP: ``pipeline.simulate_pipeline`` over the virtual stages' times and hops;
  a hop slows the sender's and receiver's compute.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from torchtitan.experiments.training_playbook.latency.cluster import Cluster, Slowdown
from torchtitan.experiments.training_playbook.latency.pipeline import (
    overlap,
    simulate_pipeline,
)
from torchtitan.experiments.training_playbook.memory.fit import Remat
from torchtitan.experiments.training_playbook.memory.params import ParamRecord
from torchtitan.experiments.training_playbook.memory.weights import virtual_stages


@dataclass(frozen=True)
class StepConfig:
    """One parallelism config and its remat setting.

    Attributes:
        num_gpus: GPUs in the job.
        seq_len: Tokens per sequence.
        global_tokens: Tokens per optimizer step.
        pp: Pipeline stages; v: virtual stages per rank (interleaved if > 1).
        cp, tp, ep: Parallel degrees (EP carved from the stage's GPUs).
        rows: Sequences per microbatch.
        remat: "none", "default" (the routed experts' w13 output is
            recomputed) or "full".
        moe_keep: The MoE kernel keeps its intermediates instead of
            recomputing them.
        async_tp: TorchTitan's async TP linears.
    """

    num_gpus: int
    seq_len: int
    global_tokens: int
    pp: int = 1
    v: int = 1
    cp: int = 1
    tp: int = 1
    ep: int = 1
    rows: int = 1
    remat: Remat = "full"
    moe_keep: bool = False
    async_tp: bool = False
    # derived
    stage_gpus: int = field(init=False)
    dp: int = field(init=False)
    gemm_tokens: int = field(init=False)
    local_tokens: int = field(init=False)
    num_microbatches: int = field(init=False)

    def __post_init__(self):
        if self.num_gpus % self.pp or (self.num_gpus // self.pp) % (self.cp * self.tp):
            raise ValueError(f"invalid mesh: {self}")
        if (self.num_gpus // self.pp) % self.ep:
            raise ValueError(f"ep {self.ep} does not divide the stage")
        if self.seq_len % (self.cp * self.tp):
            raise ValueError("cp * tp must divide seq_len")
        stage = self.num_gpus // self.pp
        dp = stage // (self.cp * self.tp)
        set_ = object.__setattr__
        set_(self, "stage_gpus", stage)
        set_(self, "dp", dp)
        set_(
            self, "gemm_tokens", self.rows * self.seq_len // self.cp
        )  # after SP gather
        set_(self, "local_tokens", self.rows * self.seq_len // (self.cp * self.tp))
        set_(
            self,
            "num_microbatches",
            int(self.global_tokens // (self.rows * self.seq_len) // dp),
        )
        set_(self, "async_tp", self.async_tp and self.tp > 1)
        if self.num_microbatches < 1:
            raise ValueError(f"fewer than one microbatch per pipeline: {self}")
        if self.global_tokens % (self.rows * self.seq_len * dp):
            raise ValueError(
                f"{self.global_tokens} tokens per step do not split into whole "
                f"microbatches of {self.rows} x {self.seq_len} tokens over {dp} "
                "data-parallel ranks"
            )
        # TorchTitan's PP schedules need at least pp microbatches; interleaved
        # 1F1B also needs a multiple of pp.
        if self.pp > 1 and self.num_microbatches < self.pp:
            raise ValueError(
                f"{self.num_microbatches} microbatches cannot fill {self.pp} stages"
            )
        if self.v > 1 and self.num_microbatches % self.pp:
            raise ValueError(
                f"interleaved 1F1B needs a multiple of pp = {self.pp} "
                f"microbatches, got {self.num_microbatches}"
            )
        if self.remat not in ("none", "default", "full"):
            raise ValueError(f"unknown remat {self.remat!r}")


class ModelCosts(Protocol):
    """What the latency model needs from a model (``RooflineCosts`` is one)."""

    num_layers: int
    dim: int  # hidden size (TP's gathered activations)
    ep_bytes_per_token: float  # top-k x dispatch width x bf16 bytes, one way

    def layer_compute(self, c: StepConfig, i: int) -> dict[str, float]:
        """Seconds for one microbatch of layer i on one GPU. Keys: fwd, bwd
        (remat replay included), dense_fwd, dense_bwd (the TP GEMMs' window),
        recompute."""
        ...

    def memory_bound(self, c: StepConfig) -> tuple[float, float, float]:
        """(memory-bound seconds per layer per microbatch, seconds once per
        step (weight copies under PP's ZeRO-1), the share that prepares
        weights)."""
        ...

    def cp_comm(self, c: StepConfig, i: int, cluster: Cluster) -> float:
        """Seconds of CP communication of layer i per pass."""
        ...

    def hop_bytes(self, c: StepConfig, vstages: list[list[int]], q: int) -> float:
        """Bytes of the PP hop into virtual stage q."""
        ...

    def stage_extras(self, c: StepConfig, layers: Sequence[int]) -> dict[str, float]:
        """Per microbatch: compute / memory seconds of what runs outside the
        decoder layers on this stage (embedding, LM head)."""
        ...

    def optimizer_seconds(self, c: StepConfig) -> float:
        ...


_PARTS = (
    "compute",
    "memory",
    "exposed_fsdp",
    "exposed_ep",
    "exposed_tp",
    "exposed_cp",
    "penalty_fsdp",
    "penalty_fsdp_comm",
    "penalty_tpcp",
    "recompute",
)


class StepModel:
    """Step time of a config from a model's costs, its parameters and a cluster.

    Args:
        costs: The model's cost plug-in.
        params: The parameter inventory (FSDP bytes per layer).
        cluster: The cluster file.
        param_bytes: Bytes per element FSDP gathers (param dtype).
        reduce_bytes: Bytes per element FSDP reduce-scatters.
    """

    def __init__(
        self,
        costs: ModelCosts,
        params: Sequence[ParamRecord],
        cluster: Cluster,
        *,
        param_bytes: int = 2,
        reduce_bytes: int = 4,
    ):
        self.costs, self.cluster = costs, cluster
        self.param_bytes, self.reduce_bytes = param_bytes, reduce_bytes
        L = costs.num_layers
        self._dense_sharded = [0] * L  # TP-sharded dense elements per layer
        self._dense_whole = [0] * L
        self._experts = [0] * L
        for p in params:
            if 0 <= p.unit < L:
                if p.is_expert:
                    self._experts[p.unit] += p.numel
                elif p.tp_dim is None:
                    self._dense_whole[p.unit] += p.numel
                else:
                    self._dense_sharded[p.unit] += p.numel

    # ------------------------------------------------------------ communication
    def layer_comm(self, c: StepConfig, i: int) -> dict[str, float]:
        """Seconds of each collective of layer i for one microbatch."""
        cl = self.cluster
        num_dense_shards = c.stage_gpus // c.tp
        edp = c.stage_gpus // c.ep
        spans = c.stage_gpus > cl.nvlink_domain
        link = "ib_ring" if spans else "nvlink"
        domains = max(1, c.stage_gpus // cl.nvlink_domain)
        nd = self._dense_sharded[i] / c.tp + self._dense_whole[i]
        ag = cl.collective_time(
            "allgather", self.param_bytes * nd, num_dense_shards, link, domains=domains
        )
        rs = cl.collective_time(
            "reducescatter",
            self.reduce_bytes * nd,
            num_dense_shards,
            link,
            domains=domains,
        )
        ag_e = rs_e = 0.0
        if self._experts[i] and edp > 1:
            shard = self._experts[i] / c.ep
            ag_e = cl.collective_time(
                "allgather", self.param_bytes * shard, edp, link, domains=domains
            )
            rs_e = cl.collective_time(
                "reducescatter", self.reduce_bytes * shard, edp, link, domains=domains
            )
            ag += ag_e
            rs += rs_e
        ep = 0.0
        if self._experts[i]:
            # Dispatch / combine at NVLink's peak inside the NVLink domain,
            # over the NICs outside it.
            one_way = c.local_tokens * self.costs.ep_bytes_per_token
            nv = one_way * (min(c.ep, cl.nvlink_domain) - 1) / c.ep
            ib = one_way * max(0, c.ep - cl.nvlink_domain) / c.ep
            per_dir = nv / cl.nvlink_bw + ib / (cl.nic_bw * cl.ib_p2p_eff)
            # dispatch + combine in the forward, again when the MoE kernel
            # recomputes, and in the backward
            ep = 2 * per_dir * (2 - c.moe_keep) + 2 * per_dir
        tp = 0.0
        if c.tp > 1:
            x = c.gemm_tokens * self.costs.dim * 2
            tp = 2 * (
                cl.collective_time("allgather", x, c.tp, "nvlink")
                + cl.collective_time("reducescatter", x, c.tp, "nvlink")
            )
        cp = self.costs.cp_comm(c, i, cl) if c.cp > 1 else 0.0
        return {
            "fsdp_ag": ag,
            "fsdp_rs": rs,
            "fsdp_ag_experts": ag_e,
            "fsdp_rs_experts": rs_e,
            "ep": ep,
            "tp": tp,
            "cp": cp,
        }

    # ------------------------------------------------------------ one stage
    def stage_period(self, c: StepConfig, layers: Sequence[int]) -> dict[str, float]:
        """Per microbatch on one GPU of the stage (the whole model without
        PP): seconds by part."""
        cl = self.cluster
        mem_per, _, _ = self.costs.memory_bound(c)
        out = dict.fromkeys(_PARTS, 0.0)
        spans = c.stage_gpus > cl.nvlink_domain
        for i in layers:
            lc = self.costs.layer_compute(c, i)
            cm = self.layer_comm(c, i)
            out["compute"] += lc["fwd"] + lc["bwd"] - lc["recompute"]
            out["recompute"] += lc["recompute"]
            out["memory"] += mem_per
            if c.pp == 1:  # ZeRO-3: every microbatch

                def mix(total, experts):
                    # the expert part runs on one NIC (its own slowdowns);
                    # weight both by their share of the time
                    if not spans:
                        return cl.overlap_nvlink
                    if total <= 0:
                        return cl.overlap_ib
                    f = experts / total
                    return Slowdown(
                        cl.overlap_ib.compute * (1 - f)
                        + cl.overlap_one_nic.compute * f,
                        cl.overlap_ib.comm * (1 - f) + cl.overlap_one_nic.comm * f,
                    )

                e1, p1, q1 = overlap(
                    cm["fsdp_ag"],
                    lc["fwd"] + mem_per / 4,
                    mix(cm["fsdp_ag"], cm["fsdp_ag_experts"]),
                )
                # backward: the next layer's prefetched all-gather and this
                # layer's reduce-scatter
                bwd_c = cm["fsdp_ag"] + cm["fsdp_rs"]
                e2, p2, q2 = overlap(
                    bwd_c,
                    lc["bwd"] + 3 * mem_per / 4,
                    mix(bwd_c, cm["fsdp_ag_experts"] + cm["fsdp_rs_experts"]),
                )
                out["exposed_fsdp"] += e1 + e2
                out["penalty_fsdp"] += p1 + p2
                out["penalty_fsdp_comm"] += q1 + q2
            out["exposed_ep"] += cm["ep"]
            # TP's collectives sit in the dense layers (replayed under full
            # remat), CP's around attention (replayed whenever attention is)
            n_tp = 3 if c.remat == "full" else 2
            n_cp = 3 if c.remat == "full" else 2
            if c.async_tp:
                # four equal collectives per pass; async TP overlaps three with
                # their GEMMs, the gather before attention stays exposed
                q = cm["tp"] / 4
                e, p, x = overlap(
                    n_tp * 3 * q + q,
                    lc["dense_fwd"] + lc["dense_bwd"],
                    cl.overlap_nvlink,
                )
                # the attention input's gather is recomputed instead of kept,
                # unless full remat replays the layer anyway
                regather = q if c.remat != "full" else 0.0
                out["exposed_tp"] += n_tp * q + regather + e
                out["penalty_tpcp"] += p + x
            else:
                out["exposed_tp"] += n_tp * cm["tp"]
            out["exposed_cp"] += n_cp * cm["cp"]
        for k, x in self.costs.stage_extras(c, layers).items():
            out[k] += x
        return out

    # ------------------------------------------------------------ step
    def step(self, c: StepConfig) -> dict:
        """Forward + backward (or the pipeline), then the optimizer step."""
        res = self._fwd_bwd(c)
        opt = self.costs.optimizer_seconds(c)
        res["detail"]["optimizer"] = opt
        res["split"]["optimizer"] = opt
        res["step"] += opt
        return res

    def _fsdp_once(self, c: StepConfig, layers: Sequence[int]) -> float:
        return sum(
            self.layer_comm(c, i)["fsdp_ag"] + self.layer_comm(c, i)["fsdp_rs"]
            for i in layers
        )

    def _fwd_bwd(self, c: StepConfig) -> dict:
        L, M = self.costs.num_layers, c.num_microbatches
        res: dict = {}
        _, once_mem, wfrac = self.costs.memory_bound(c)
        if c.pp == 1:
            per = self.stage_period(c, list(range(L)))
            pa = {k: x * M for k, x in per.items()}
            res["step"] = sum(pa.values())
            res["detail"] = dict(
                pa,
                memory=pa["memory"] * (1 - wfrac),
                weight_prep=pa["memory"] * wfrac + once_mem,
                penalty_hop=0.0,
                bubble=0.0,
                hops=0.0,
                zero1=0.0,
            )
            res["split"] = _split(res["detail"])
            return res

        cl = self.cluster
        P, v = c.pp, c.v
        Q = P * v
        vst = virtual_stages(L, P, v)
        hop_pen = 1 - 1 / cl.overlap_pp_hop.compute
        hop = [
            cl.collective_time("sendrecv", self.costs.hop_bytes(c, vst, q + 1), 2, "ib")
            for q in range(Q - 1)
        ]
        vstage = []  # per virtual stage: [seconds per microbatch, forward share, parts]
        for q in range(Q):
            per = self.stage_period(c, vst[q])
            lcs = [self.costs.layer_compute(c, i) for i in vst[q]]
            fwd = sum(x["fwd"] for x in lcs)
            share = fwd / max(fwd + sum(x["bwd"] for x in lcs), 1e-12)
            vstage.append([sum(per.values()), share, per])
        ranks = []
        for r in range(P):
            qs = list(range(r, Q, P))
            t = sum(vstage[q][0] for q in qs)
            parts: dict[str, float] = {}
            for q in qs:
                for k, x in vstage[q][2].items():
                    parts[k] = parts.get(k, 0.0) + x
            # a hop slows whatever the rank computes meanwhile; per chunk the
            # rank takes part in four hops (forward and backward, in and out)
            hops_r = sum(
                (hop[q - 1] if q > 0 else 0.0) + (hop[q] if q < Q - 1 else 0.0)
                for q in qs
            )
            pen = 2 * hops_r * hop_pen
            for q in qs:
                vstage[q][0] *= 1 + pen / max(t, 1e-12)
            ranks.append({"period": t + pen, "hop_penalty": pen, "parts": parts})
        worst = max(ranks, key=lambda p: p["period"])
        fwd_t = [x[0] * x[1] for x in vstage]
        bwd_t = [x[0] * (1 - x[1]) for x in vstage]
        t_hops = simulate_pipeline(P, v, M, fwd_t, bwd_t, hop)
        t_none = simulate_pipeline(P, v, M, fwd_t, bwd_t, [0.0] * (Q - 1))
        stage0 = [i for q in range(0, Q, P) for i in vst[q]]
        z1 = self._fsdp_once(c, stage0)
        res["step"] = t_hops + z1 + once_mem
        wp = worst["parts"]
        res["detail"] = {k: M * x for k, x in wp.items()}
        res["detail"].update(
            memory=M * wp["memory"] * (1 - wfrac),
            weight_prep=M * wp["memory"] * wfrac + once_mem,
            penalty_hop=M * worst["hop_penalty"],
            bubble=max(0.0, t_none - M * worst["period"]),
            hops=t_hops - t_none,
            zero1=z1,
        )
        res["split"] = _split(res["detail"])
        return res


def _split(d: dict) -> dict:
    """The detail summed into the ranking's columns."""
    return {
        "compute": d["compute"] + d["memory"] + d["weight_prep"] + d["recompute"],
        "exposed": d["exposed_fsdp"]
        + d["exposed_ep"]
        + d["exposed_tp"]
        + d["exposed_cp"],
        "penalty": d["penalty_fsdp"]
        + d["penalty_fsdp_comm"]
        + d["penalty_hop"]
        + d["penalty_tpcp"],
        "pipeline": d["bubble"] + d["hops"] + d["zero1"],
    }
