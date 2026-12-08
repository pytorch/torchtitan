# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A first-pass ``ModelCosts`` for a model without kernel measurements:
FLOPs at assumed efficiencies, memory-bound work at an assumed share of HBM
bandwidth. Use it to get a first ranking, then replace its pieces with
fake-PG measurements or kernel benchmarks at the configs' shapes for the
configs that matter.

Per layer and microbatch, from the parameter inventory:

- dense GEMMs: ``2 x rows x params`` forward (TP-sharded parameters at
  ``1 / tp``, on the gathered sequence-parallel rows); backward = remat
  replay + dgrad + wgrad = 3 forwards;
- routed experts: ``8 x local tokens x top-k x params per expert`` over
  forward, remat and backward (a quarter forward), as an MoE kernel that
  recomputes its intermediates;
- softmax attention, causal: ``rows x T^2 x heads x (qk + v head dims)``
  forward on the GPU's ``heads / (cp tp)``, 3.5 x that for replay + backward;
- memory-bound: ``memory_bytes_per_token`` per layer and local token, plus
  FSDP's buffer copies (14 B per gathered parameter) and the experts' MXFP8
  weight quantization, at ``hbm_efficiency`` of HBM bandwidth;
- optimizer: ``optimizer_bytes_per_param`` per parameter shard, memory-bound.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from torchtitan.experiments.training_playbook.latency.cluster import Cluster
from torchtitan.experiments.training_playbook.latency.step import StepConfig
from torchtitan.experiments.training_playbook.memory.params import ParamRecord
from torchtitan.experiments.training_playbook.memory.weights import (
    Dtypes,
    MeshShape,
    weight_footprint,
)


@dataclass(frozen=True)
class AttentionShape:
    heads: int
    qk_head_dim: int
    v_head_dim: int


@dataclass(frozen=True)
class RooflineAssumptions:
    """Defaults measured with Kimi K3 on GB300: wide dense GEMMs plateau at
    67% of bf16 peak, DistMoE reaches about 55% of MXFP8 peak, FA4 about
    45%, memory-bound kernels about 60% of HBM bandwidth."""

    dense_efficiency: float = 0.67
    expert_efficiency: float = 0.55
    attention_efficiency: float = 0.45
    hbm_efficiency: float = 0.6
    # norms, residual adds, casts and activations, read + write, per local
    # token per layer, in units of the hidden size (Kimi K3: about 190)
    memory_bytes_per_token_per_dim: float = 190.0
    # AdamW: read master, grad and two moments, write master and moments
    optimizer_bytes_per_param: float = 24.0


class RooflineCosts:
    """``ModelCosts`` from FLOPs and bytes (see the module docstring).

    Args:
        params: The parameter inventory.
        cluster: The cluster file.
        dim: Hidden size.
        vocab_size: LM head width.
        top_k: Experts per token.
        num_experts: Routed experts per MoE layer.
        attention: The attention shape of each layer (one entry per layer).
        dtypes: Persistent-state dtypes (the optimizer's shard size).
        assumptions: Efficiencies and byte counts.
    """

    def __init__(
        self,
        params: Sequence[ParamRecord],
        cluster: Cluster,
        *,
        dim: int,
        vocab_size: int,
        top_k: int,
        num_experts: int,
        attention: Sequence[AttentionShape],
        dtypes: Dtypes,
        assumptions: RooflineAssumptions = RooflineAssumptions(),
    ):
        self.params, self.cluster, self.dtypes = params, cluster, dtypes
        self.dim, self.vocab, self.top_k, self.num_experts = (
            dim,
            vocab_size,
            top_k,
            num_experts,
        )
        self.attention, self.a = list(attention), assumptions
        self.num_layers = len(self.attention)
        self.ep_bytes_per_token = top_k * dim * 2
        L = self.num_layers
        self.sharded, self.whole, self.expert_params = [0] * L, [0] * L, [0] * L
        for p in params:
            if not 0 <= p.unit < L:
                continue
            if p.is_expert:
                self.expert_params[p.unit] += p.numel
            elif len(p.shape) >= 2:  # matmul weights
                if p.tp_dim is None:
                    self.whole[p.unit] += p.numel
                else:
                    self.sharded[p.unit] += p.numel

    def _peak(self, precision: str) -> float:
        return self.cluster.peak_flops["mxfp8" if precision == "mxfp8" else "bf16"]

    def layer_compute(self, c: StepConfig, i: int) -> dict[str, float]:
        a = self.a
        dense_peak = self._peak("bf16") * a.dense_efficiency
        fwd_d = (
            2 * c.gemm_tokens * (self.sharded[i] / c.tp + self.whole[i]) / dense_peak
        )
        bwd_d = 3 * fwd_d
        ex_f = ex_b = 0.0
        if self.expert_params[i]:
            per_expert = self.expert_params[i] / self.num_experts
            t = (
                8
                * c.local_tokens
                * self.top_k
                * per_expert
                / (self._peak("bf16") * a.expert_efficiency)
            )
            ex_f, ex_b = t / 4, 3 * t / 4
        at = self.attention[i]
        heads = at.heads / (c.cp * c.tp)
        flop = c.rows * c.seq_len * c.seq_len * heads * (at.qk_head_dim + at.v_head_dim)
        at_peak = self._peak("bf16") * a.attention_efficiency
        at_f, at_b = flop / at_peak, 3.5 * flop / at_peak
        r_dense, r_attn, r_moe = fwd_d, at_f, ex_f
        dense_saved = 0.0 if c.remat == "full" else r_dense
        # only full remat replays attention; the MoE kernel replays its
        # experts unless it keeps its intermediates
        save = dense_saved + (r_attn if c.remat != "full" else 0.0) + c.moe_keep * r_moe
        out = {
            "fwd": fwd_d + ex_f + at_f,
            "bwd": bwd_d + ex_b + at_b - save,
            "dense_fwd": fwd_d,
            "dense_bwd": bwd_d - dense_saved,
            "recompute": (
                r_dense
                - dense_saved
                + (r_attn if c.remat == "full" else 0.0)
                + (1 - c.moe_keep) * r_moe
            ),
        }
        return out

    def memory_bound(self, c: StepConfig) -> tuple[float, float, float]:
        bw = self.cluster.hbm_bw * self.a.hbm_efficiency
        L = self.num_layers
        acts = self.a.memory_bytes_per_token_per_dim * self.dim * c.local_tokens / bw
        gathered = sum(s / c.tp + w for s, w in zip(self.sharded, self.whole)) / L
        experts_local = sum(self.expert_params) / L / c.ep
        per_gather = 14 * (gathered + experts_local) / bw
        # ZeRO-3 (no PP) prepares each layer's weights every microbatch;
        # ZeRO-1 under PP once per step
        weights_per_layer = per_gather if c.pp == 1 else 0.0
        once = 0.0 if c.pp == 1 else per_gather * L / c.pp
        per = acts + weights_per_layer
        return per, once, weights_per_layer / per

    def cp_comm(self, c: StepConfig, i: int, cluster: Cluster) -> float:
        """Ulysses: all-to-alls of q, k, v and the output."""
        at = self.attention[i]
        per_tok = at.heads / c.tp * (2 * at.qk_head_dim + 2 * at.v_head_dim) * 2
        return cluster.collective_time(
            "alltoall", c.local_tokens * per_tok, c.cp, "nvlink"
        )

    def hop_bytes(self, c: StepConfig, vstages, q: int) -> float:
        return c.local_tokens * self.dim * 2

    def stage_extras(self, c: StepConfig, layers) -> dict[str, float]:
        out = {}
        if layers[0] == 0:
            out["memory"] = 14 * c.local_tokens * self.dim / self.cluster.hbm_bw
        if layers[-1] == self.num_layers - 1:
            peak = self._peak("bf16") * self.a.dense_efficiency
            out["compute"] = 6 * c.gemm_tokens * self.vocab * self.dim / c.tp / peak
        return out

    def optimizer_seconds(self, c: StepConfig) -> float:
        mesh = MeshShape(c.num_gpus, pp=c.pp, tp=c.tp, cp=c.cp, ep=c.ep)
        shard = weight_footprint(self.params, mesh, zero=3, dtypes=self.dtypes).master
        # the whole model over one stage's GPUs; each GPU holds 1 / pp of it
        numel = shard / self.dtypes.master / c.pp
        return (
            numel
            * self.a.optimizer_bytes_per_param
            / (self.cluster.hbm_bw * self.a.hbm_efficiency)
        )
