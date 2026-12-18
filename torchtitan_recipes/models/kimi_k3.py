# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Full-scale text-only Kimi K3 MXFP8 recipes and shared optimizer policy."""

import os
from collections.abc import Callable, Collection
from dataclasses import replace
from typing import cast

import torch
from torch.distributed.tensor import Shard

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    DistMuon,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import (
    CommConfig,
    derive,
    OverrideConfig,
    PrecisionConfig,
    TrainingConfig,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    ContextParallelTransform,
    ModelConfigTransform,
    transform_model_config_,
)
from torchtitan.config.transform.quantization import MXFP8LinearTransform
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    BlockRematOverride,
)
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.process_group_options import NCCLProcessGroupOptions
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
from torchtitan.models.common.attention.cp_mla import UlyssesMLAAttention
from torchtitan.models.common.attention.kda import InnerKDA, KDA
from torchtitan.models.common.attention.mla import MLAAttention
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.moe import MoE, RoundRobinTokenChoiceTopKRouter
from torchtitan.models.kimi_k3 import (
    build_model_config,
    KIMI_K3_SPECIAL_TOKENS,
    KimiK3Model,
)
from torchtitan.models.kimi_k3.attention import KimiMLAAttention
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import KinetoTraceProfiler, Profiler
from torchtitan.trainer import Trainer

from torchtitan_recipes.data import FixedLengthDocumentsConfig
from torchtitan_recipes.dist_moe import require_dist_moe


def _on_dense_axes(placement, parallelism: ParallelismConfig) -> ComputeLayout:
    """A BF16 compute layout with ``placement`` on every dense storage axis.

    FSDP flattens dp_shard and cp into one storage axis under CP, so both
    names map to the same placement. tp is declared only when TP is enabled.
    """
    axes = (
        MeshAxisName.DP_SHARD.value,
        f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}",
    ) + ((MeshAxisName.TP.value,) if parallelism.tensor_parallel_degree > 1 else ())
    return ComputeLayout(
        shardings_by_mesh_axis={axis: placement for axis in axes},
        compute_dtype=torch.bfloat16,
    )


def _per_expert_compute_layout(parallelism: ParallelismConfig) -> ComputeLayout:
    ep_size = parallelism.expert_parallel_degree
    if ep_size <= 0:
        raise ValueError("expert_parallel_degree must be positive")
    if ep_size == 1:
        # MoE validation requires EP >= TP, so ep == 1 implies tp == 1.
        return _on_dense_axes(Shard(0), parallelism)

    # Preserve exact EP-first DTensor ownership. If an EP-local expert count is
    # smaller than the edp_shard size, add balanced rank assignment only after
    # benchmarks show that the fixed nonempty edp_shard coordinates are a hotspot.
    return ComputeLayout(
        shardings_by_mesh_axis={
            MeshAxisName.EDP_SHARD.value: Shard(0),
            MeshAxisName.EP.value: Shard(0),
        },
        # EP splits the expert dimension first, then edp_shard repartitions each
        # EP-local expert domain, which reverses the storage-mesh axis order.
        shard_order_by_tensor_dim={
            0: (MeshAxisName.EP.value, MeshAxisName.EDP_SHARD.value),
        },
        compute_dtype=torch.bfloat16,
    )


def dist_muon_optimizer(
    model_config: KimiK3Model.Config,
    *,
    muon_lr: float,
    adamw_lr: float,
    parallelism: ParallelismConfig,
    extra_full_attention_block_sizes: dict[str, tuple[int, ...]] | None = None,
) -> OptimizersContainer.Config:
    """Build Kimi's per-projection BF16 Newton-Schulz and AdamW policy.

    Args:
        model_config: Kimi architecture, including fused projection layouts.
        muon_lr: Learning rate for logical matrix parameters.
        adamw_lr: Learning rate for remaining parameters.
        parallelism: Storage and compute meshes selected by the recipe.
        extra_full_attention_block_sizes: Additional full-attention projections
            and their Newton-Schulz block sizes; an empty tuple means the whole
            matrix.

    Returns:
        DistMuon for matrix parameters and AdamW for the rest.
    """
    attention = cast(KimiMLAAttention.Config, model_config.first_full_attention)
    delta_attention = next(
        layer.attention
        for layer in model_config.layers
        if isinstance(layer.attention, KDA.Config)
    )
    owned = _on_dense_axes(Owned(), parallelism)

    def blocks_of(*num_rows: int) -> ComputeLayout:
        """A repeating BlockShard pattern with one Muon matrix per entry."""
        return _on_dense_axes(BlockShard(dim=0, block_sizes=num_rows), parallelism)

    # MLA fuses several projections into one parameter; Kimi runs Newton-Schulz
    # per logical projection, so each fused block is split (see #4692).
    attention_shardings = {
        "wq_a": owned,
        # per head: [q_nope_h; q_rope_h]
        "wq_b": blocks_of(attention.qk_nope_head_dim, attention.qk_rope_head_dim),
        # one block: [kv_latent; k_rope]
        "wkv_a": blocks_of(attention.kv_lora_rank, attention.qk_rope_head_dim),
        # per head: [k_nope_h; v_h]
        "inner_attention.wkv_b": blocks_of(
            attention.qk_nope_head_dim, attention.v_head_dim
        ),
        "gate": blocks_of(attention.v_head_dim),
        "wo": owned,
    }
    attention_shardings |= {
        projection: blocks_of(*block_sizes) if block_sizes else owned
        for projection, block_sizes in (extra_full_attention_block_sizes or {}).items()
    }
    per_kda_head = blocks_of(delta_attention.head_dim)
    # forget_a is the shared low-rank down projection and output_proj mixes
    # heads back into the model dimension, so both are whole-matrix compute.
    delta_attention_shardings = {
        "q_proj": per_kda_head,
        "k_proj": per_kda_head,
        "v_proj": per_kda_head,
        "forget_a": owned,
        "forget_b": per_kda_head,
        "output_gate": per_kda_head,
        "output_proj": owned,
    }
    feed_forward_shardings = {
        "w13": _on_dense_axes(Shard(0), parallelism),
        "w2": owned,
    }
    per_expert = _per_expert_compute_layout(parallelism)
    # Suffixes under each MoE layer's feed_forward, in DistMuon bucket order.
    moe_shardings = {
        "routed_experts.w13": per_expert,
        "routed_experts.w2": per_expert,
        "router.gate": owned,
        **{
            f"shared_experts.{name}": layout
            for name, layout in feed_forward_shardings.items()
        },
        "routed_down": owned,
        "routed_up": owned,
    }

    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    routed_fqns_per_layer, non_routed_fqns_per_layer = [], []
    for layer_id, layer in enumerate(model_config.layers):
        attention_table = (
            attention_shardings
            if isinstance(layer.attention, KimiMLAAttention.Config)
            else delta_attention_shardings
        )
        feed_forward_table = (
            feed_forward_shardings
            if isinstance(layer.feed_forward, DenseFeedForward.Config)
            else moe_shardings
        )
        layer_shardings = {
            f"layers.{layer_id}.{module}.{name}.weight": layout
            for module, table in (
                ("attention", attention_table),
                ("feed_forward", feed_forward_table),
            )
            for name, layout in table.items()
        }
        compute_sharding_by_fqn |= layer_shardings
        routed_fqns_per_layer.append(
            [fqn for fqn, layout in layer_shardings.items() if layout is per_expert]
        )
        non_routed_fqns_per_layer.append(
            [fqn for fqn, layout in layer_shardings.items() if layout is not per_expert]
        )

    # Group the dense first layer with the first MoE pair so DistMuon can
    # balance their work. Routed experts still use separate buckets.
    num_layers = len(model_config.layers)
    bucket_layer_ids = [list(range(min(3, num_layers)))] + [
        list(range(first, min(first + 2, num_layers)))
        for first in range(3, num_layers, 2)
    ]
    bucket_configs = []
    for layer_ids in bucket_layer_ids:
        name = "layers." + "-".join(map(str, layer_ids))
        non_routed = tuple(f for i in layer_ids for f in non_routed_fqns_per_layer[i])
        routed = tuple(f for i in layer_ids for f in routed_fqns_per_layer[i])
        bucket_configs.append(BucketConfig(name=name, patterns=non_routed))
        if routed:
            bucket_configs.append(
                BucketConfig(name=f"{name}.routed-experts", patterns=routed)
            )

    # Muon is designed for matrix parameters; AdamW handles non-matrix
    # parameters (RMSNorm, embeddings, LM head, biases, A_log, dt_bias, the
    # depthwise convolutions) and the degenerate matrices: beta's rows are
    # per-head scalar matrices and the residual projections are
    # single-row [1, D], so Newton-Schulz would only rescale them.
    muon_pattern = (
        r"(?:"
        rf"attention\.(?:{'|'.join(attention_shardings)}|"
        rf"{'|'.join(delta_attention_shardings)})\.weight|"
        r"routed_experts\.w(?:13|2)\.weight|"
        r"feed_forward\.w(?:13|2)\.weight|"
        r"feed_forward\.router\.gate\.weight|"
        r"feed_forward\.shared_experts\.w(?:13|2)\.weight|"
        r"feed_forward\.routed_(?:down|up)\.weight"
        r")$"
    )
    return OptimizersContainer.Config(
        optimizers=[
            DistMuon.Config(
                pattern=muon_pattern,
                bucket_configs=tuple(bucket_configs),
                compute_sharding_by_fqn=compute_sharding_by_fqn,
                lr=muon_lr,
                weight_decay=0.1,
                adjust_lr_fn="match_rms_adamw",
                ns_device="accelerator",
                # Start with 8 CTAs to reduce all-to-all memory without limiting
                # FSDP. At 64 ranks and ~12 MiB per peer/channel, the 32-to-8
                # channel connection-state estimate falls from ~23.6 to ~5.9 GiB
                # per rank; revisit the cap if redistribution is bandwidth-bound.
                redistribution_process_group_options=NCCLProcessGroupOptions(
                    max_ctas=8, split_share=False
                ),
            ),
            # The remaining parameters are embeddings, norms, biases, the LM
            # head, the KDA scalars/convolutions, and the vision tower.
            AdamW.Config(
                pattern=r".*",
                lr=adamw_lr,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.1,
                foreach=True,
                fused=False,
            ),
        ],
    )


# Kimi-K3's 93 decoder layers: 24 MLA layers, the other 69 KDA. Layer 0 has a
# dense FFN; the others are MoE.
_NUM_LAYERS = 93
_MLA_LAYERS = [*range(3, 92, 4), 92]
_KDA_LAYERS = [i for i in range(_NUM_LAYERS) if i not in _MLA_LAYERS]

# Remat regions, relative to a decoder block.
_PROJECTIONS = "attention.*.linear"
_FFN_LINEARS = "feed_forward.*.linear"
_CORE_ATTENTION = "attention.inner_attention"
# Offload patterns match region names exactly. Under Ulysses most of MLA's
# saved core attention data sits in its all-to-all sub-regions
# (attention.inner_attention.cp_all_to_all_*), so offloading it needs the "*".
_CORE_ATTENTION_AND_ALL_TO_ALL = "attention.inner_attention*"
# Dist-MoE's region is never recomputed; saving it only lets it be offloaded.
_DIST_MOE = "feed_forward.routed_experts.dist_moe"

_TOKENS_PER_GPU_PER_UPDATE = 65_536


def _kimi_k3_gb300(
    *,
    num_gpus: int,
    seq_len: int,
    pp: int,
    cp: int,
    ep: int = 64,
    model_part_sizes: list[int] | None = None,
    block_regions: Callable[[int], tuple[list[str], list[str]]],
    offload_block_input_layers: Collection[int] = (),
) -> Trainer.Config:
    """Kimi K3 text-only throughput recipe on ``num_gpus`` GB300s.

    Forced round-robin routing, MXFP8 Dist-MoE and dense linears, FP32
    parameters, gradients and optimizer state, DistMuon, CUDA graphs, and
    65,536 tokens per GPU per update in ``seq_len``-token microbatches.
    4K microbatches pack C4 documents; longer ones each hold one
    ``seq_len``-token document. With ``pp > 1``, Interleaved1F1B runs
    ``model_part_sizes`` decoder layers per model part. With ``cp > 1``, KDA
    passes its state across CP ranks and MLA uses Ulysses. Decoder layer ``i``
    saves the remat regions ``block_regions(i)[0]`` and offloads
    ``block_regions(i)[1]`` to host memory; the rest is recomputed.

    The throughput in the Kimi K3 README was measured with
    ``CUDA_DEVICE_MAX_CONNECTIONS=32`` set in the launch environment.
    """
    dist_moe = require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform

    dp_shard = num_gpus // (pp * cp)
    num_tokens_per_train_step = _TOKENS_PER_GPU_PER_UPDATE * num_gpus
    assert (model_part_sizes is not None) == (pp > 1)
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=dp_shard,
        context_parallel_degree=cp,
        expert_parallel_degree=ep,
        # Without PP each rank holds all 93 layers, which don't fit unsharded:
        # reshard after forward and re-gather per microbatch.
        storage_sharding=FullyShardConfig(reshard_after_forward="always"),
    )
    if pp > 1:
        parallelism = replace(
            parallelism,
            pipeline_parallel_degree=pp,
            pipeline_parallel_schedule="Interleaved1F1B",
            num_pp_microbatches=num_tokens_per_train_step // (dp_shard * seq_len),
            pipeline_parallel_max_outstanding_sends=8,
            storage_sharding=FullyShardConfig(reshard_after_forward="never"),
        )
    model = build_model_config(
        "Kimi-K3", seq_len=seq_len, attn_backend="varlen", parallelism=parallelism
    )
    assert [
        i
        for i, layer in enumerate(model.layers)
        if isinstance(layer.attention, KimiMLAAttention.Config)
    ] == _MLA_LAYERS and len(model.layers) == _NUM_LAYERS
    if model_part_sizes is not None:
        assert sum(model_part_sizes) == _NUM_LAYERS
        starts = [sum(model_part_sizes[:k]) for k in range(len(model_part_sizes))]
        parts = [
            [f"layers.{i}" for i in range(start, start + size)]
            for start, size in zip(starts, model_part_sizes)
        ]
        parts[0].insert(0, "tok_embeddings")
        parts[-1].extend(["norm", "lm_head", "output_res_proj", "output_res_norm"])
        parallelism = replace(
            parallelism, pipeline_parallel_module_fqns_per_model_part=parts
        )
    for _, moe, _, _ in model.traverse(MoE.Config):
        moe.router = derive(moe.router, RoundRobinTokenChoiceTopKRouter.Config)
    transforms: list[ModelConfigTransform] = [
        DistMoeTransform(
            expert_precision="mxfp8",
            block_scaled_config=dist_moe.BlockScaledConfig(fast_math=True),
        ),
        # DeepSeek-V3's dense MXFP8 policy with K3 module names, plus the latent
        # MoE projections (routed_down 7168 -> 3584, routed_up 3584 -> 7168).
        # Only single-consumer inputs (MLA wkv_b and the down projections) are
        # saved in MXFP8 for backward. "attention." keeps the match off the
        # 7168 -> 1 attention_res_proj; the router gate and the AttnRes
        # projections keep their precision.
        MXFP8LinearTransform(
            fqns=[
                "attention.",
                "shared_experts",
                "feed_forward.w13",
                "feed_forward.w2",
                "feed_forward.routed_down",
                "feed_forward.routed_up",
                "lm_head",
            ],
            linears_saving_inputs_for_backward_in_mxfp8=[
                "attention.inner_attention.wkv_b",
                "feed_forward.w2",
                "shared_experts.w2",
            ],
        ),
    ]
    if cp > 1:
        transforms.append(
            ContextParallelTransform(
                inner_attention_map={
                    InnerKDA: ContextParallelInnerKDA,
                    MLAAttention: UlyssesMLAAttention,
                }
            )
        )
    # Trainer.Config validates graph-safe dispatch at construction time.
    # Select the backend before constructing that config, not afterwards.
    model = cast(KimiK3Model.Config, transform_model_config_(model, transforms))
    for layer in model.layers:
        cp_attention = layer.attention.inner_attention
        if isinstance(cp_attention, UlyssesMLAAttention.Config):
            # TODO: the throughput was measured with FA4; compare cuDNN, whose
            # SM100 varlen backward handles Ulysses' strided q since
            # pytorch/pytorch#205562.
            cp_attention.inner_attention = replace(
                cp_attention.inner_attention, sdpa_backends=["FLASH_ATTENTION"]
            )
    groups: dict[tuple[tuple[str, ...], tuple[str, ...], bool], list[str]] = {}
    for layer_id in range(_NUM_LAYERS):
        save, offload = block_regions(layer_id)
        key = (tuple(save), tuple(offload), layer_id in offload_block_input_layers)
        groups.setdefault(key, []).append(f"layers.{layer_id}")
    optimizer = dist_muon_optimizer(
        model, muon_lr=8e-4, adamw_lr=8e-4, parallelism=parallelism
    )
    rank = int(os.environ.get("RANK", "-1"))
    return Trainer.Config(
        model=model,
        hf_assets_path="./assets/hf/Kimi-K3",
        tokenizer=MultiModalTokenizer.Config(**KIMI_K3_SPECIAL_TOKENS),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(
                dataset=(
                    DATASETS["c4"]
                    if seq_len == 4096
                    else FixedLengthDocumentsConfig(dataset=DATASETS["c4"])
                )
            ),
            max_num_documents=32 if seq_len == 4096 else 1,
            # With PP, the loader thread fills the next 64 microbatches while
            # the forward/backward graph replays (replay releases the GIL).
            num_prefetch_microbatches=64 if pp > 1 else 4,
        ),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model))
        ),
        optim=Optim.Config(
            optimizer=optimizer,
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        precision=PrecisionConfig(
            dtype="float32",
            param_dtype="bfloat16",
            reduce_dtype="float32",
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq_len,
            num_tokens_per_train_step=num_tokens_per_train_step,
            steps=12,
            disable_accelerator_graphs=False,
        ),
        parallelism=parallelism,
        # Offload needs a PyTorch nightly from 2026-11-19 or later
        # (pytorch/pytorch#205180).
        activation_remat=ActivationRematConfig(
            save_regions=[],
            block_overrides=[
                BlockRematOverride(
                    blocks=blocks,
                    save_regions=list(save),
                    offload_regions=list(offload),
                    offload_block_input=offload_block_input,
                )
                for (save, offload, offload_block_input), blocks in groups.items()
            ],
        ),
        dist_moe_runtime=DistMoeRuntime.Config(),
        checkpointer=None,
        comm=CommConfig(init_timeout_seconds=1800, train_timeout_seconds=600),
        metrics=MetricsProcessor.Config(log_freq=1),
        override=OverrideConfig(
            imports=[
                "torchtitan_recipes.overrides.kimi_attention_residual.triton_attention_residual"
            ]
        ),
        # Trace one rank per PP stage: PP is the outermost mesh axis.
        profiler=Profiler.Config(
            trace=(
                KinetoTraceProfiler.Config(freq=6, warmup=2, active=1, repeat=1)
                if rank >= 0 and rank % (num_gpus // pp) == 0
                else None
            ),
        ),
    )


def kimi_k3_dist_moe_mxfp8_gb300_512_4k() -> Trainer.Config:
    """512 GB300, 4K: PP4/VPP2/FSDP128/EP64, 64 microbatches of 4K tokens per GPU.

    Attention projection and FFN linear outputs are saved and offloaded to
    host. A model part's last block keeps its saves on GPU: its backward starts
    as soon as the gradient arrives, so its reload can't be prefetched
    (ACTIVATION_OFFLOAD.md, "The last block"). Layers 79-92 also save core
    attention on GPU: their model parts hold the fewest microbatches at once
    (PP ranks 2 and 3), so only they have HBM to spare.
    """
    # 93 layers plus the embedding and output modules (one layer each) in 8
    # near-equal model parts; PP rank r holds parts r and r + 4.
    part_sizes = [11] + [12] * 6 + [10]
    last_blocks = {sum(part_sizes[: k + 1]) - 1 for k in range(len(part_sizes))}
    linears = [_PROJECTIONS, _FFN_LINEARS]

    def block_regions(i: int) -> tuple[list[str], list[str]]:
        save = [*linears, _CORE_ATTENTION] if i >= 79 else linears
        return save, [] if i in last_blocks else linears

    return _kimi_k3_gb300(
        num_gpus=512,
        seq_len=4096,
        pp=4,
        cp=1,
        model_part_sizes=part_sizes,
        block_regions=block_regions,
    )


def kimi_k3_dist_moe_mxfp8_gb300_512_16k() -> Trainer.Config:
    """512 GB300, 16K: PP1/FSDP512/EP64, 4 microbatches of 16K tokens per GPU.

    No pipeline: FSDP re-gathers every layer per microbatch, but there is no
    bubble. Dist-MoE's saved state is offloaded on every MoE layer. Attention
    projections are saved and offloaded on the MLA layers and 12 KDA layers,
    saved on GPU on the last 40 KDA layers, and recomputed elsewhere.
    """
    kda_on_gpu = _KDA_LAYERS[-40:]
    kda_offloaded = _KDA_LAYERS[-52:-40]

    def block_regions(i: int) -> tuple[list[str], list[str]]:
        moe = [_DIST_MOE] if i > 0 else []
        if i in _MLA_LAYERS or i in kda_offloaded:
            return [_PROJECTIONS, *moe], [_PROJECTIONS, *moe]
        if i in kda_on_gpu:
            return [_PROJECTIONS, *moe], moe
        return moe, moe

    return _kimi_k3_gb300(
        num_gpus=512, seq_len=16384, pp=1, cp=1, block_regions=block_regions
    )


def kimi_k3_dist_moe_mxfp8_gb300_512_64k() -> Trainer.Config:
    """512 GB300, 64K: PP8/VPP2/CP8/FSDP8/EP64, 64 microbatches of 8K tokens per GPU.

    Model parts hold 6 layers (two hold 5 and 4), which spreads the MLA
    layers over the PP ranks (2-4 per rank). Attention projections are saved
    and offloaded, FFN linears recomputed; model parts' last blocks keep their
    saves on GPU; layers 80-92 also save core attention on GPU. On PP ranks
    2-7, the other MLA layers keep core attention on GPU too: those ranks pace
    the pipeline (ranks 0 and 1 don't), and rank 0 has no HBM to spare.
    """
    part_sizes = [6] * 9 + [5] + [6] * 5 + [4]
    part_ends = [sum(part_sizes[: k + 1]) - 1 for k in range(len(part_sizes))]
    # Model part k runs on PP rank k % 8.
    pp_rank = {
        i: k % 8
        for k, end in enumerate(part_ends)
        for i in range(end - part_sizes[k] + 1, end + 1)
    }

    def block_regions(i: int) -> tuple[list[str], list[str]]:
        core = i >= 80 or (i in _MLA_LAYERS and i not in part_ends and pp_rank[i] >= 2)
        save = [_PROJECTIONS, _CORE_ATTENTION] if core else [_PROJECTIONS]
        return save, [] if i in part_ends else [_PROJECTIONS]

    return _kimi_k3_gb300(
        num_gpus=512,
        seq_len=65536,
        pp=8,
        cp=8,
        model_part_sizes=part_sizes,
        block_regions=block_regions,
    )


def _pp1_256k_block_regions(
    num_mla_on_gpu: int,
) -> Callable[[int], tuple[list[str], list[str]]]:
    """Block regions for a PP1 256K recipe.

    Core attention is saved on GPU on the last ``num_mla_on_gpu`` MLA layers and
    saved and offloaded on the others; Dist-MoE's saved state is offloaded on
    every MoE layer; everything else is recomputed.
    """
    mla_on_gpu = _MLA_LAYERS[len(_MLA_LAYERS) - num_mla_on_gpu :]

    def block_regions(i: int) -> tuple[list[str], list[str]]:
        moe = [_DIST_MOE] if i > 0 else []
        if i in mla_on_gpu:
            return [_CORE_ATTENTION, *moe], moe
        if i in _MLA_LAYERS:
            return [_CORE_ATTENTION, *moe], [_CORE_ATTENTION_AND_ALL_TO_ALL, *moe]
        return moe, moe

    return block_regions


def kimi_k3_dist_moe_mxfp8_gb300_512_256k() -> Trainer.Config:
    """512 GB300, 256K: PP1/CP16/FSDP32/EP64, 4 microbatches of 16K tokens per GPU.

    Core attention is saved on GPU on the last 12 MLA layers and saved and
    offloaded on the other 12; Dist-MoE's saved state is offloaded on every
    MoE layer.
    """
    return _kimi_k3_gb300(
        num_gpus=512,
        seq_len=262144,
        pp=1,
        cp=16,
        block_regions=_pp1_256k_block_regions(num_mla_on_gpu=12),
    )


def kimi_k3_dist_moe_mxfp8_gb300_512_1m() -> Trainer.Config:
    """512 GB300, 1M: PP1/CP32/FSDP16/EP64, 2 microbatches of 32K tokens per GPU.

    Dist-MoE's saved state is offloaded on every MoE layer. MLA core attention
    is saved on GPU on the last layer (92), whose backward runs right after its
    forward, recomputed on 6 evenly spread MLA layers, and saved and offloaded
    on the other 17. Runs eagerly: CUDA graphs' private memory pool leaves no
    room for the DistMuon step's scratch at 1M.
    """
    recomputed_mla = [3, 15, 31, 47, 63, 79]

    def block_regions(i: int) -> tuple[list[str], list[str]]:
        moe = [_DIST_MOE] if i > 0 else []
        if i == 92:
            return [_CORE_ATTENTION, *moe], moe
        if i in _MLA_LAYERS and i not in recomputed_mla:
            return [_CORE_ATTENTION, *moe], [_CORE_ATTENTION_AND_ALL_TO_ALL, *moe]
        return moe, moe

    config = _kimi_k3_gb300(
        num_gpus=512, seq_len=1 << 20, pp=1, cp=32, block_regions=block_regions
    )
    config.training = replace(config.training, disable_accelerator_graphs=True)
    config.comm = replace(config.comm, train_timeout_seconds=1800)
    return config


def kimi_k3_dist_moe_mxfp8_gb300_256_4k() -> Trainer.Config:
    """256 GB300, 4K: PP4/VPP2/FSDP64/EP64, 64 microbatches of 4K tokens per GPU.

    The 512-GPU 4K layout on half the GPUs, so each GPU holds twice the expert
    and FSDP state. Dist-MoE's saved state is offloaded on every MoE layer,
    and model parts' last blocks offload only that: as at 512 GPUs, their
    linear saves stay on GPU because the reload can't be prefetched. Layers
    79-92 also save core attention on GPU.
    """
    part_sizes = [11] + [12] * 6 + [10]
    last_blocks = {sum(part_sizes[: k + 1]) - 1 for k in range(len(part_sizes))}
    linears = [_PROJECTIONS, _FFN_LINEARS]

    def block_regions(i: int) -> tuple[list[str], list[str]]:
        moe = [_DIST_MOE] if i > 0 else []
        save = [*linears, *moe, *([_CORE_ATTENTION] if i >= 79 else [])]
        return save, moe if i in last_blocks else [*linears, *moe]

    return _kimi_k3_gb300(
        num_gpus=256,
        seq_len=4096,
        pp=4,
        cp=1,
        model_part_sizes=part_sizes,
        block_regions=block_regions,
    )


def kimi_k3_dist_moe_mxfp8_gb300_256_16k() -> Trainer.Config:
    """256 GB300, 16K: PP8/VPP2/CP4/FSDP8/EP32, 128 microbatches of 4K tokens per GPU.

    The 512-GPU 64K recipe's model parts and policy (attention projections
    saved and offloaded, FFN linears recomputed, model parts' last blocks
    keep their saves on GPU, layers 80-92 also save core attention), without
    the MLA core attention saves, and with Dist-MoE's saved state offloaded
    on the remaining layers.
    """
    part_sizes = [6] * 9 + [5] + [6] * 5 + [4]
    part_ends = [sum(part_sizes[: k + 1]) - 1 for k in range(len(part_sizes))]

    def block_regions(i: int) -> tuple[list[str], list[str]]:
        save = [_PROJECTIONS, *([_CORE_ATTENTION] if i >= 80 else [])]
        if i in part_ends:
            return save, []
        if i >= 80:
            return save, [_PROJECTIONS]
        moe = [_DIST_MOE] if i > 0 else []
        return [*save, *moe], [_PROJECTIONS, *moe]

    return _kimi_k3_gb300(
        num_gpus=256,
        seq_len=16384,
        pp=8,
        cp=4,
        ep=32,
        model_part_sizes=part_sizes,
        block_regions=block_regions,
    )


def kimi_k3_dist_moe_mxfp8_gb300_256_64k() -> Trainer.Config:
    """256 GB300, 64K: PP4/VPP2/CP16/FSDP4/EP64, 64 microbatches of 4K tokens per GPU.

    Every layer saves attention projections and FFN linears. Layers 0-91
    offload them, model parts' last blocks included: unlike the 4K recipes,
    this layout doesn't fit otherwise (a dry run without the last-block and
    block-input offload peaked at 248 GiB). Layers 1-83 also offload Dist-MoE's
    saved state, and layers 0-83 their block inputs. Layers 84-92 keep those on
    GPU and also save core attention there. The last layer (92) offloads
    nothing.
    """

    def block_regions(i: int) -> tuple[list[str], list[str]]:
        linears = [_PROJECTIONS, _FFN_LINEARS]
        if i == 92:
            return [*linears, _CORE_ATTENTION], []
        if i >= 84:
            return [*linears, _CORE_ATTENTION], linears
        moe = [_DIST_MOE] if i > 0 else []
        return [*linears, *moe], [*linears, *moe]

    return _kimi_k3_gb300(
        num_gpus=256,
        seq_len=65536,
        pp=4,
        cp=16,
        model_part_sizes=[12] * 7 + [9],
        block_regions=block_regions,
        offload_block_input_layers=range(84),
    )


def kimi_k3_dist_moe_mxfp8_gb300_256_256k() -> Trainer.Config:
    """256 GB300, 256K: PP1/CP16/FSDP16/EP64, 4 microbatches of 16K tokens per GPU.

    The 512-GPU 256K recipe, with core attention offloaded on every MLA layer
    but the last (92), whose copies no following compute can hide.
    """
    return _kimi_k3_gb300(
        num_gpus=256,
        seq_len=262144,
        pp=1,
        cp=16,
        block_regions=_pp1_256k_block_regions(num_mla_on_gpu=1),
    )
