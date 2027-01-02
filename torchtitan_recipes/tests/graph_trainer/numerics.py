# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Import-safe GraphTrainer numerical-test configurations."""

from dataclasses import replace
from functools import partial
from typing import Literal

from torch.distributed.tensor import distribute_tensor, DTensor

from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.storage_sharding import FlexShardConfig
from torchtitan.experiments.graph_trainer.common_utils import (
    disable_inplace_wgrad_accum,
)
from torchtitan.models.base.module import Module

from torchtitan_recipes.models.kimi_k3 import dist_muon_optimizer
from torchtitan_recipes.tests.graph_trainer.b200 import (
    graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2,
)

from torchtitan_recipes.tests.graph_trainer.deepseek_v3 import (
    graph_trainer_deepseek_v3_debugmodel,
)
from torchtitan_recipes.tests.graph_trainer.kimi_k3 import (
    graph_trainer_kimi_k3_debugmodel,
    kimi_k3_debugmodel_text,
)
from torchtitan_recipes.tests.graph_trainer.llama3 import (
    graph_trainer_llama3_debugmodel,
    graph_trainer_llama3_debugmodel_varlen_cross_entropy_loss,
)
from torchtitan_recipes.tests.graph_trainer.muse_glimmer import (
    graph_trainer_muse_glimmer_debugmodel_flex,
)
from torchtitan_recipes.tests.graph_trainer.qwen3 import (
    graph_trainer_qwen3_debugmodel,
    graph_trainer_qwen3_debugmodel_moe,
)
from torchtitan_recipes.tests.models.deepseek_v3 import (
    deepseek_v3_debugmodel,
    deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2,
)
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel
from torchtitan_recipes.tests.models.muse_glimmer import muse_glimmer_debugmodel
from torchtitan_recipes.tests.models.qwen3 import qwen3_debugmodel, qwen3_moe_debug


def _without_inplace_wgrad_accum(config):
    """Turn off in-place WGRAD accumulation in an eager baseline.

    GraphTrainer traces the backward, which cannot add a WGRAD into
    ``weight.grad`` in place, so a bitwise comparison needs the eager run to
    accumulate gradients the same way.
    """
    # TODO: add a GraphTrainer graph pass that matches eager in-place WGRAD
    # accumulation, including adding a bf16 WGRAD into an fp32 gradient with
    # addmm(out_dtype=), so these baselines can keep it on.
    # fuse_wgrad_accumulation_pass is opt-in and only fuses same-dtype
    # accumulators.
    disable_inplace_wgrad_accum(config.model)
    return config


def llama3_eager_numerics():
    config = llama3_debugmodel(seq_len=2048)
    # Match GraphTrainer, which captures model and loss in one eager FX graph.
    config.model.local_compile.regions = []
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.data_parallel_shard_degree = 4
    config.training.num_tokens_per_microbatch_per_dp_rank = 16384
    return _without_inplace_wgrad_accum(config)


def llama3_graph_numerics():
    config = graph_trainer_llama3_debugmodel()
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.data_parallel_shard_degree = 4
    config.training.num_tokens_per_microbatch_per_dp_rank = 16384
    return config


def llama3_eager_hsdp_gradient_accumulation_numerics():
    config = llama3_debugmodel(seq_len=2048)
    # Match GraphTrainer, which captures model and loss in one eager FX graph.
    config.model.local_compile.regions = []
    config.parallelism.data_parallel_replicate_degree = 2
    config.parallelism.data_parallel_shard_degree = 2
    config.training.num_tokens_per_microbatch_per_dp_rank = 8192
    config.training.num_tokens_per_train_step = 65536
    return _without_inplace_wgrad_accum(config)


def llama3_graph_hsdp_gradient_accumulation_numerics():
    config = graph_trainer_llama3_debugmodel()
    config.parallelism.data_parallel_replicate_degree = 2
    config.parallelism.data_parallel_shard_degree = 2
    config.training.num_tokens_per_microbatch_per_dp_rank = 8192
    config.training.num_tokens_per_train_step = 65536
    return config


def _llama3_hsdp_pp_numerics(config):
    config.training.disable_accelerator_graphs = True
    config.training.num_tokens_per_microbatch_per_dp_rank = 2048
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.num_pp_microbatches = 8
    config.parallelism.data_parallel_replicate_degree = 2
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    return config


def llama3_eager_hsdp_pp_numerics():
    config = llama3_debugmodel(seq_len=2048)
    config.model.local_compile.regions = []
    return _without_inplace_wgrad_accum(_llama3_hsdp_pp_numerics(config))


def llama3_graph_hsdp_pp_numerics():
    config = _llama3_hsdp_pp_numerics(graph_trainer_llama3_debugmodel())
    config.compile.inductor_compilation = "regional"
    return config


def _init_full_parameter(param, *, init_fn):
    if isinstance(param, DTensor):
        full = param.to_local().new_empty(param.shape)
        init_fn(full)
        param.copy_(distribute_tensor(full, param.device_mesh, param.placements))
    else:
        init_fn(param)


def _fsdp_only(config, *, dp_shard: int):
    """Shard with FSDP alone, as FlexShard supports no TP and no HSDP."""
    config.parallelism.tensor_parallel_degree = 1
    config.parallelism.data_parallel_replicate_degree = 1
    config.parallelism.data_parallel_shard_degree = dp_shard
    # Match FlexShard's full-shape initialization without loading a checkpoint.
    for _, module, _, _ in config.model.traverse(Module.Config, recurse=True):
        if module.param_init is not None:
            module.param_init = {
                name: partial(_init_full_parameter, init_fn=init_fn)
                for name, init_fn in module.param_init.items()
            }
    return config


def _flex_shard(config):
    from torchtitan.experiments.graph_trainer.flex_shard import (
        GraphTrainerFlexShardConfig,
    )

    parallelism = replace(
        config.parallelism, storage_sharding=GraphTrainerFlexShardConfig()
    )
    return replace(config, parallelism=parallelism)


def llama3_eager_fsdp_numerics():
    return _fsdp_only(llama3_eager_numerics(), dp_shard=4)


def llama3_graph_flex_shard_numerics():
    return _flex_shard(_fsdp_only(llama3_graph_numerics(), dp_shard=4))


def llama3_eager_flex_shard_numerics():
    config = llama3_eager_numerics()
    config.parallelism.tensor_parallel_degree = 1
    config.parallelism.data_parallel_shard_degree = 4
    config.parallelism.storage_sharding = FlexShardConfig()
    # Eager FlexShard does not support chunked loss or accelerator graphs.
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    config.loss = config.loss.loss_fn
    config.training.disable_accelerator_graphs = True
    return replace(config)


def llama3_graph_flex_shard_eager_reference_numerics():
    config = llama3_graph_numerics()
    config.parallelism.tensor_parallel_degree = 1
    config.parallelism.data_parallel_shard_degree = 4
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    config.loss = config.loss.loss_fn
    return _flex_shard(config)


def llama3_eager_fsdp_gradient_accumulation_numerics():
    config = _fsdp_only(llama3_eager_hsdp_gradient_accumulation_numerics(), dp_shard=4)
    config.training.num_tokens_per_train_step = 98304
    config.loss.num_chunks = 1
    return config


def llama3_graph_flex_shard_gradient_accumulation_numerics():
    config = _flex_shard(
        _fsdp_only(llama3_graph_hsdp_gradient_accumulation_numerics(), dp_shard=4)
    )
    config.training.num_tokens_per_train_step = 98304
    # FlexShard traces one reduction per loss chunk; GA needs one head boundary.
    config.loss.num_chunks = 1
    return config


def llama3_graph_flex_shard_gradient_accumulation_every_microbatch_numerics():
    config = llama3_graph_flex_shard_gradient_accumulation_numerics()
    accumulation = config.compile.spmd_gradient_accumulation
    accumulation.fsdp_param_unshard_mode = "every_microbatch"
    accumulation.fsdp_grad_reduce_mode = "every_microbatch"
    return config


def llama3_eager_fsdp_pp_numerics():
    config = _fsdp_only(llama3_eager_hsdp_pp_numerics(), dp_shard=2)
    config.loss.num_chunks = 1
    return config


def llama3_graph_flex_shard_pp_numerics():
    config = _flex_shard(_fsdp_only(llama3_graph_hsdp_pp_numerics(), dp_shard=2))
    # Keep the head reduction extractable, as in the GA comparison above.
    config.loss.num_chunks = 1
    return config


def deepseek_v3_eager_numerics():
    config = deepseek_v3_debugmodel(
        seq_len=2048,
        attn_backend="flex",
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=4,
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
        ),
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 16384
    # The numerics baselines keep CUDA graphs on.
    config.training.disable_accelerator_graphs = False
    return _without_inplace_wgrad_accum(config)


def deepseek_v3_graph_numerics():
    config = graph_trainer_deepseek_v3_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=4,
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
        )
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 16384
    # The numerics baselines keep CUDA graphs on.
    config.training.disable_accelerator_graphs = False
    return config


def _pp_ep_parallelism() -> ParallelismConfig:
    """EP layout of the DeepSeek V3 PP numerics tests; PP degrees are set later."""
    return ParallelismConfig(expert_parallel_degree=2)


def _deepseek_v3_pp_numerics(config, *, schedule: str):
    """Configure PP numerics on a config built with ``_pp_ep_parallelism()``."""
    config.training.disable_accelerator_graphs = True
    config.training.num_tokens_per_microbatch_per_dp_rank = 2048
    config.optim.max_norm = float("inf")
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.num_pp_microbatches = 8
    config.parallelism.data_parallel_shard_degree = 4
    config.parallelism.pipeline_parallel_schedule = schedule
    config.metrics.save_for_all_ranks = True
    return config


def deepseek_v3_eager_pp_numerics():
    return _without_inplace_wgrad_accum(
        _deepseek_v3_pp_numerics(
            deepseek_v3_debugmodel(
                seq_len=2048, attn_backend="flex", parallelism=_pp_ep_parallelism()
            ),
            schedule="Interleaved1F1B",
        )
    )


def deepseek_v3_graph_pp_interleaved_numerics():
    config = _deepseek_v3_pp_numerics(
        graph_trainer_deepseek_v3_debugmodel(parallelism=_pp_ep_parallelism()),
        schedule="Interleaved1F1B",
    )
    config.compile.inductor_compilation = "regional"
    return config


def deepseek_v3_graph_pp_zbv_numerics():
    config = _deepseek_v3_pp_numerics(
        graph_trainer_deepseek_v3_debugmodel(parallelism=_pp_ep_parallelism()),
        schedule="ZBVZeroBubble",
    )
    config.compile.inductor_compilation = "regional"
    return config


def deepseek_v3_graph_pp_dual_pipe_v_numerics():
    config = _deepseek_v3_pp_numerics(
        graph_trainer_deepseek_v3_debugmodel(parallelism=_pp_ep_parallelism()),
        schedule="DualPipeV",
    )
    config.compile.inductor_compilation = "regional"
    return config


def _deepseek_v3_dist_moe_pp_numerics(
    config,
    *,
    slot_policy: Literal["microbatch", "stage_microbatch"],
):
    """Configure the shared four-GPU Dist-MoE PP numerics contract."""
    from torchtitan.models.common.dist_moe import DistMoeRoutedExperts
    from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime

    runtime_config = config.dist_moe_runtime
    assert isinstance(runtime_config, DistMoeRuntime.Config)
    runtime_config.activation_slot_capacity_factor = 2.0
    runtime_config.pp_activation_slot_policy = slot_policy
    for _, experts, _, _ in config.model.traverse(DistMoeRoutedExperts.Config):
        experts.inplace_wgrad_accum = False
    config.model.local_compile.regions = []
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.num_pp_microbatches = 8
    return config


def deepseek_v3_dist_moe_eager_pp_microbatch_numerics():
    return _without_inplace_wgrad_accum(
        _deepseek_v3_dist_moe_pp_numerics(
            deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2(),
            slot_policy="microbatch",
        )
    )


def deepseek_v3_dist_moe_eager_pp_stage_microbatch_numerics():
    return _without_inplace_wgrad_accum(
        _deepseek_v3_dist_moe_pp_numerics(
            deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2(),
            slot_policy="stage_microbatch",
        )
    )


def deepseek_v3_dist_moe_graph_pp_stage_microbatch_numerics():
    config = _deepseek_v3_dist_moe_pp_numerics(
        graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2(),
        slot_policy="stage_microbatch",
    )
    config.training.disable_accelerator_graphs = True
    return config


def qwen3_eager_numerics():
    config = qwen3_debugmodel(seq_len=2048)
    # Match GraphTrainer, which captures model and loss in one eager FX graph.
    config.model.local_compile.regions = []
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.data_parallel_shard_degree = 4
    config.training.num_tokens_per_microbatch_per_dp_rank = 16384
    return _without_inplace_wgrad_accum(config)


def qwen3_graph_numerics():
    config = graph_trainer_qwen3_debugmodel()
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.data_parallel_shard_degree = 4
    config.training.num_tokens_per_microbatch_per_dp_rank = 16384
    return config


def qwen3_moe_eager_numerics():
    config = qwen3_moe_debug(
        seq_len=2048,
        attn_backend="flex",
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=4,
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
        ),
    )
    config.dataloader.max_num_documents = None
    # Match GraphTrainer, which captures model and loss in one eager FX graph.
    config.model.local_compile.regions = []
    config.training.disable_accelerator_graphs = True
    config.training.num_tokens_per_microbatch_per_dp_rank = 16384
    return _without_inplace_wgrad_accum(config)


def qwen3_moe_graph_numerics():
    config = graph_trainer_qwen3_debugmodel_moe()
    config.training.disable_accelerator_graphs = True
    config.training.num_tokens_per_microbatch_per_dp_rank = 16384
    config.parallelism.data_parallel_shard_degree = 4
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.expert_parallel_degree = 2
    return config


def _muse_glimmer_numerics(config):
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.tensor_parallel_degree = 2
    return config


# FlexAttention: FA4's Varlen backward is not deterministic for full causal
# attention on Blackwell, so a Varlen eager run does not reproduce itself.
def muse_glimmer_eager_numerics():
    config = muse_glimmer_debugmodel(attn_backend="flex")
    # Match GraphTrainer, which captures model and loss in one eager FX graph.
    config.model.local_compile.regions = []
    return _without_inplace_wgrad_accum(_muse_glimmer_numerics(config))


def muse_glimmer_graph_numerics():
    return _muse_glimmer_numerics(graph_trainer_muse_glimmer_debugmodel_flex())


def _kimi_k3_numerics(config):
    """Run Kimi K3 with Ulysses context parallelism for MLA and KDA, and DistMuon.

    SimpleFSDP and FSDP2 shard parameters over the CP axis.
    """
    from torchtitan.config.transform import apply_transforms, ContextParallelTransform
    from torchtitan.models.common.attention.cp_kda import UlyssesInnerKDA
    from torchtitan.models.common.attention.cp_mla import UlyssesMLAAttention
    from torchtitan.models.common.attention.kda import InnerKDA
    from torchtitan.models.common.attention.mla import MLAAttention

    # The debugmodel's DistMuon rejects TP, so TP is set after construction.
    config.parallelism.context_parallel_degree = 2
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.expert_parallel_degree = 2
    # Ulysses moves the CP shard onto heads, so tokens stay contiguous.
    config.parallelism.context_parallel_load_balancer = None
    # Built after the degrees above, so DistMuon's compute layouts declare the
    # storage axes the parameters end up on under both FSDP2 and SimpleFSDP.
    config.optim.optimizer = dist_muon_optimizer(
        config.model, muon_lr=8e-4, adamw_lr=8e-4, parallelism=config.parallelism
    )
    return apply_transforms(
        config,
        [
            ContextParallelTransform(
                inner_attention_map={
                    InnerKDA: UlyssesInnerKDA,
                    MLAAttention: UlyssesMLAAttention,
                }
            )
        ],
    )


def kimi_k3_seed_numerics():
    """Create the Kimi K3 seed checkpoint on one GPU.

    The seed run sets every parallel degree to 1, which CP inner attention
    rejects. CP inner attention has no parameters, so the checkpoint matches.
    """
    return kimi_k3_debugmodel_text()


def kimi_k3_eager_numerics():
    config = kimi_k3_debugmodel_text(
        parallelism=ParallelismConfig(expert_parallel_degree=2)
    )
    # Match GraphTrainer, which captures model and loss in one eager FX graph.
    config.model.local_compile.regions = []
    return _without_inplace_wgrad_accum(_kimi_k3_numerics(config))


def kimi_k3_graph_numerics():
    return _kimi_k3_numerics(
        graph_trainer_kimi_k3_debugmodel(
            parallelism=ParallelismConfig(expert_parallel_degree=2)
        )
    )


def _kimi_k3_pp_numerics(config):
    """Run Kimi K3 on two PP stages, one per rank, with FSDP2 and EP2.

    With one stage per rank, eager PP's attention-residual cache carries the
    whole block stack on every hop, as GraphPP does, so the two match bitwise.
    """
    config.training.num_tokens_per_microbatch_per_dp_rank = 2048
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.num_pp_microbatches = 8
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.expert_parallel_degree = 2
    num_layers = len(config.model.layers)
    config.parallelism.pipeline_parallel_module_fqns_per_model_part = [
        ["tok_embeddings", *[f"layers.{i}" for i in range(num_layers // 2)]],
        [
            *[f"layers.{i}" for i in range(num_layers // 2, num_layers)],
            "norm",
            "lm_head",
            "output_res_proj",
            "output_res_norm",
        ],
    ]
    return config


def kimi_k3_eager_pp_numerics():
    config = kimi_k3_debugmodel_text(
        parallelism=ParallelismConfig(expert_parallel_degree=2)
    )
    # Match GraphTrainer, which captures model and loss in one eager FX graph.
    config.model.local_compile.regions = []
    return _without_inplace_wgrad_accum(_kimi_k3_pp_numerics(config))


def kimi_k3_graph_pp_numerics():
    return _kimi_k3_pp_numerics(
        graph_trainer_kimi_k3_debugmodel(
            parallelism=ParallelismConfig(expert_parallel_degree=2)
        )
    )


def llama3_varlen_manual_numerics():
    config = graph_trainer_llama3_debugmodel_varlen_cross_entropy_loss()
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.tensor_parallel_degree = 2
    return config


def llama3_varlen_autoparallel_numerics():
    config = llama3_varlen_manual_numerics()
    config.compile.enable_autoparallel = True
    return config


def deepseek_v3_autoparallel_numerics():
    config = deepseek_v3_graph_numerics()
    config.parallelism.tensor_parallel_degree = 1
    config.compile.enable_autoparallel = True
    return config


def deepseek_v3_manual_numerics():
    config = deepseek_v3_eager_numerics()
    config.parallelism.tensor_parallel_degree = 1
    return config
