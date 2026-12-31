# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The playbook for DeepSeek-V3 671B with no model-specific measurements: a
test of what is generic, and a template for a new model.

The job comes from the verified 671B Dist-MoE bf16 recipe
(``deepseek_v3_671b_dist_moe_bf16``): the model config with its Dist-MoE
transform, the optimizer, the precision and the batch. The recipe's fused MLA
and SwiGLU overrides are not applied, and the activation stash is measured
on the stock MoE layers (Dist-MoE's forward needs real process groups). On top of it:

- weights: the ShardingConfig walk;
- activations: the fake-tensor stash with no remat, the default remat policy
  and full remat, measured once at the recipe's sequence length and scaled
  by local tokens (CP and TP assumed to split the stash evenly);
- extras: 1.5 x the largest layer's stash (the recompute working set), the
  loss's logits (bf16 + an fp32 copy), and 5% of HBM for the allocator;
- latency: ``RooflineCosts`` (assumed kernel efficiencies; no fake-PG runs).

    python -m torchtitan.experiments.training_playbook.examples.deepseek_v3.explore

Treat the result as a first ranking: measure the top configs before
trusting the order.
"""

import dataclasses

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.training_playbook.latency.cluster import Cluster
from torchtitan.experiments.training_playbook.latency.roofline import (
    AttentionShape,
    RooflineCosts,
)
from torchtitan.experiments.training_playbook.latency.step import StepConfig, StepModel
from torchtitan.experiments.training_playbook.memory.activations import (
    measure_saved_activations,
)
from torchtitan.experiments.training_playbook.memory.fit import (
    FitResult,
    greedy_fit,
    inflight_share,
)
from torchtitan.experiments.training_playbook.memory.params import (
    build_param_inventory,
    DTYPE_BYTES,
)
from torchtitan.experiments.training_playbook.memory.weights import (
    Dtypes,
    MeshShape,
    pipeline_stages,
    weight_footprint,
)
from torchtitan.experiments.training_playbook.search import (
    enumerate_configs,
    report,
    search,
)

NUM_GPUS = 512
CLUSTER = "gb300"
TOP = 15
# Share of HBM the caching allocator holds beyond live tensors.
ALLOCATOR_SLACK = 0.05
# The backward's working set: the recomputed layer's stash plus its
# gradients, in multiples of the largest layer's stash.
RECOMPUTE_WORKING_SET = 1.5
# Logits per token: bf16 plus the loss's fp32 copy.
LOGIT_BYTES = 2 + 4


def _recipe():
    from torchtitan_recipes.models.deepseek_v3 import deepseek_v3_671b_dist_moe_bf16

    return deepseek_v3_671b_dist_moe_bf16()


def _model_config(parallelism: ParallelismConfig, *, dist_moe: bool):
    """The recipe's model config built for ``parallelism``, with the
    recipe's Dist-MoE transform if ``dist_moe``."""
    from torchtitan.config.transform.apply import transform_model_config_
    from torchtitan.config.transform.dist_moe import DistMoeTransform
    from torchtitan.models.deepseek_v3 import build_model_config

    config = build_model_config("671B", parallelism=parallelism)
    if not dist_moe:
        return config
    return transform_model_config_(config, [DistMoeTransform()])


class DeepSeekV3Playbook:
    def __init__(self):
        from torchtitan.distributed.activation_remat import (
            DefaultActivationRematConfig,
            FullActivationRematConfig,
        )

        recipe = _recipe()
        model = recipe.model
        moe = model.layers[-1].feed_forward
        attention = model.layers[-1].attention
        self.seq_len = model.max_context_length
        self.global_tokens = recipe.training.num_tokens_per_train_step
        self.num_experts = moe.num_experts
        self.vocab_size = model.vocab_size
        self.num_layers = len(model.layers)
        precision = recipe.precision
        self.dtypes = Dtypes(
            master=DTYPE_BYTES[precision.dtype],
            reduce=DTYPE_BYTES[precision.reduce_dtype],
        )
        # TP and EP > 1 so that the model declares their placements; the
        # footprint formulas take the degrees from each config.
        probe = ParallelismConfig(
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
            data_parallel_shard_degree=2,
        )
        self.params = build_param_inventory(
            _model_config(probe, dist_moe=True),
            optimizer_configs=recipe.optim.optimizer.optimizers,
            master_dtype=precision.dtype,
            param_dtype=precision.param_dtype,
            expert_precision="bf16",
        )
        self.cluster = Cluster.load(CLUSTER)
        mla = AttentionShape(
            heads=attention.n_heads,
            qk_head_dim=attention.qk_nope_head_dim + attention.qk_rope_head_dim,
            v_head_dim=attention.v_head_dim,
        )
        costs = RooflineCosts(
            self.params,
            self.cluster,
            dim=model.dim,
            vocab_size=self.vocab_size,
            top_k=moe.router.top_k,
            num_experts=self.num_experts,
            attention=[mla] * self.num_layers,
            dtypes=self.dtypes,
        )
        self.model = StepModel(
            costs,
            self.params,
            self.cluster,
            param_bytes=DTYPE_BYTES[precision.param_dtype],
            reduce_bytes=self.dtypes.reduce,
        )
        remat_configs = {
            "none": None,
            "default": DefaultActivationRematConfig(),
            "full": FullActivationRematConfig(),
        }
        self.stash_per_token = {}
        for remat, remat_config in remat_configs.items():
            # TODO: Dist-MoE's forward needs its runtime context (real process
            # groups), so the stash is measured on the stock MoE layers.
            inv = measure_saved_activations(
                _model_config(ParallelismConfig(), dist_moe=False),
                seq_len=self.seq_len,
                activation_remat=remat_config,
            )
            self.stash_per_token[remat] = inv.total / self.seq_len
            if remat == "none":
                max_layer = max(
                    b for u, b in inv.by_unit().items() if 0 <= u < self.num_layers
                )
        self.extras_per_token = (
            RECOMPUTE_WORKING_SET * max_layer / self.seq_len
            + self.vocab_size * LOGIT_BYTES
        )

    def weights(self, c: StepConfig) -> float:
        mesh = MeshShape(c.num_gpus, pp=c.pp, tp=c.tp, cp=c.cp, ep=c.ep)
        if c.pp == 1:
            return weight_footprint(self.params, mesh, zero=3, dtypes=self.dtypes).total
        units = pipeline_stages(self.num_layers, c.pp, c.v)[0]
        return weight_footprint(
            self.params, mesh, zero=1, dtypes=self.dtypes, units=units
        ).total

    def fit(self, c: StepConfig) -> FitResult:
        tokens = c.local_tokens
        share = inflight_share(self.num_layers, c.pp, c.v, c.num_microbatches)
        base = (
            self.weights(c)
            + self.extras_per_token * tokens
            + ALLOCATOR_SLACK * self.cluster.hbm_bytes
        )
        peaks = {
            remat: base + share * per_token * tokens
            for remat, per_token in self.stash_per_token.items()
        }
        return greedy_fit(peaks, self.cluster.hbm_bytes)

    def step(self, c: StepConfig, fit: FitResult) -> dict:
        # Without remat, Dist-MoE keeps its intermediates; the default policy
        # recomputes w13 (charged as the whole expert forward).
        return self.model.step(
            dataclasses.replace(
                c, remat=fit.remat, moe_keep=fit.remat == "none", async_tp=True
            )
        )


def main() -> None:
    pb = DeepSeekV3Playbook()
    configs = enumerate_configs(
        num_gpus=NUM_GPUS,
        seq_len=pb.seq_len,
        global_tokens=pb.global_tokens,
        num_layers=pb.num_layers,
        num_experts=pb.num_experts,
        nvlink_domain=pb.cluster.nvlink_domain,
    )
    print(report(search(configs, fit=pb.fit, step=pb.step), top=TOP))


if __name__ == "__main__":
    main()
