# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FlexShard sharding backend for GraphTrainer: apply, initialize, clip."""

import functools
import logging
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import spmd_types as spmd
import torch
import torch.distributed as dist
from flex_shard import (
    BucketSpec,
    flex_shard,
    get_flex_shard_global_layouts,
    get_mesh,
    get_placements,
    init_from_full,
    MixedPrecisionPolicy,
    PlacementFn,
    register_optimizer_checkpoint_hook,
    set_state_dict_global_layouts,
)
from flex_shard.custom_placements import BlockShard, BucketedBlockShard, Shard
from flex_shard.layout_adapters.spmd_types import spmd_types_to_global_layout
from torch.distributed import ProcessGroup
from torch.utils.weak import WeakTensorKeyDictionary

from torchtitan.components.optim import Adam, AdamW, DistMuon, GradientClipper
from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext, utils as dist_utils
from torchtitan.distributed.flex_shard_backend import flex_shard_grad_norm
from torchtitan.distributed.fsdp import (
    get_fsdp_reshard_after_forward_policy,
    linear_param_shard_placements,
)
from torchtitan.distributed.sharding_backend import ShardingBackend
from torchtitan.distributed.spmd_types import spmd_axes
from torchtitan.experiments.graph_trainer.common_utils import (
    get_default_transformer_block_buckets,
    get_simple_fsdp_mesh,
)
from torchtitan.experiments.graph_trainer.flex_shard_passes import (
    deduplicate_flex_shard_unshard_pass,
    flex_shard_fsdp_scheduling,
    flex_shard_save_nodes,
    get_flex_shard_graph_regions,
    mark_flex_shard_unshard_recompute_regions_pass,
)
from torchtitan.experiments.graph_trainer.fsdp_strategy import FsdpGraphStrategy
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.quantization.utils import has_quantization

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.components.loss import Loss
    from torchtitan.components.optim import Optim
    from torchtitan.config import DebugConfig, TrainingConfig
    from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
    from torchtitan.models.base.model import BaseModel


def _ep_group(
    parallelism_context: ParallelismContext, layout: spmd.SpmdType
) -> ProcessGroup | None:
    """The EP group, if ``layout`` splits a parameter across EP."""
    ep_mesh = parallelism_context.get_optional_mesh("ep")
    if ep_mesh is None:
        return None
    if not isinstance(layout.local_type.get("ep"), spmd.Shard) and not any(
        axes == "ep" or isinstance(axes, tuple) and "ep" in axes
        for axes in layout.partition_spec or ()
    ):
        return None
    return ep_mesh.get_group("ep")


def _declare_ep_layouts(
    model: Decoder, parallelism_context: ParallelismContext
) -> None:
    """Tell FlexShard how EP already splits each parameter before it shards it."""
    if not parallelism_context.ep_enabled:
        return
    for module_fqn, module in model.named_modules():
        if not isinstance(module, Module) or module._sharding_config is None:
            continue
        for name, param in module.named_parameters(recurse=False):
            layout = module._sharding_config.state_shardings[name]
            if "ep" not in layout.local_type:
                continue
            if param.requires_grad and layout.local_type["ep"] is spmd.R:
                fqn = f"{module_fqn}.{name}".lstrip(".")
                raise ValueError(
                    "FlexShard tracing does not reduce partial gradients for "
                    f"{fqn} replicated across ep."
                )
            mesh = parallelism_context.get_optional_mesh(
                [axis.value for axis in spmd_axes(layout)],
                include_singleton_axes=True,
            )
            assert mesh is not None
            spmd_types_to_global_layout(module, {name: layout}, mesh)


def _param_shard_placements(
    model: Decoder, parallelism_context: ParallelismContext, expert_mesh
) -> dict[torch.nn.Parameter, Shard]:
    """The dim each parameter shards on, when it is not dim 0."""
    shard_placements = linear_param_shard_placements(model)
    if parallelism_context.ep_enabled:
        assert expert_mesh is not None
        for module in model.modules():
            if not isinstance(module, MoE):
                continue
            experts = module.routed_experts
            if expert_mesh.size() * parallelism_context.ep <= experts.w13.group_size:
                for param in experts.parameters():
                    shard_placements.pop(param, None)
            else:
                shard_placements.update(
                    linear_param_shard_placements(
                        experts, include_unstacked_grouped=True
                    )
                )
    return shard_placements


def _shard_placements_fn(shard_placements, named_params, mesh):
    del mesh
    return {
        fqn: (Shard(shard_placements[param].dim if param in shard_placements else 0),)
        for fqn, param in named_params
    }


def _init_flex_shard_param(
    param, *, layout, global_layout, init_fn, parallelism_context, ep_groups
) -> None:
    """Initialize a shard as its slice of one device's initialization.

    ``init_from_full`` holds the whole parameter, all experts of a MoE layer
    included, on the device for the duration of the call.
    TODO: initialize the experts in chunks to bound that temporary.
    """
    if not all(
        isinstance(p, (Shard, BlockShard, BucketedBlockShard))
        for p in get_placements(param)
    ):
        raise ValueError("GraphTrainer supports Shard and block-sharded storage.")
    ep_groups[param] = _ep_group(parallelism_context, layout)
    if init_fn is not skip_param_init:
        init_from_full(param, global_layout, init_fn)


_MEMORY_POLICIES = frozenset({"none", "default", "full", "eager", "min_cut"})


def _raise_if_unsupported(unsupported: list[str]) -> None:
    if unsupported:
        raise ValueError(
            "parallelism.fsdp_backend=GraphTrainerFlexShardBackend.Config() does "
            f"not support {', '.join(unsupported)} yet."
        )


class GraphTrainerFlexShardBackend(ShardingBackend):
    """FlexShard sharding, initialization and clipping for traced training graphs.

    Unlike ``FlexShardBackend``, it shards through GraphTrainer's manual
    scheduling buckets, supports EP and PP, and initializes parameters from their
    global layouts.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ShardingBackend.Config):
        placement_fn: PlacementFn | None = None

    config: Config

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        # The EP group of each parameter that EP splits, else None.
        self._ep_groups: WeakTensorKeyDictionary = WeakTensorKeyDictionary()

    def validate_model(
        self,
        model_config: "BaseModel.Config",
        *,
        parallelism: ParallelismConfig,
        training: "TrainingConfig",
        debug: "DebugConfig",
    ) -> None:
        unsupported = [
            f"parallelism.{name}={degree}"
            for name, degree in (
                (
                    "data_parallel_replicate_degree",
                    parallelism.data_parallel_replicate_degree,
                ),
                ("tensor_parallel_degree", parallelism.tensor_parallel_degree),
                ("context_parallel_degree", parallelism.context_parallel_degree),
            )
            if degree != 1
        ]
        if parallelism.fsdp_enable_cpu_offloading:
            unsupported.append("parallelism.fsdp_enable_cpu_offloading=True")
        if parallelism.fsdp_unshard_in_current_stream:
            unsupported.append("parallelism.fsdp_unshard_in_current_stream=True")
        if debug.spmd_typechecking:
            unsupported.append("debug.spmd_typechecking")
        if getattr(model_config, "mtp_layers", None):
            unsupported.append("multi-token prediction layers")
        if getattr(model_config, "enable_weight_tying", False):
            unsupported.append("tied weights")
        if any(
            module_config.param_init is None
            and callable(getattr(module_config._owner, "reset_parameters", None))
            for _, module_config, _, _ in model_config.traverse(
                Module.Config, recurse=True
            )
        ):
            unsupported.append(
                "modules initialized by reset_parameters() (set param_init)"
            )
        if has_quantization(model_config) and self.config.placement_fn is None:
            unsupported.append(
                "MXFP8 and NVFP4 weights without block storage "
                "(see flex_shard_mxfp8.configure_flex_shard_mxfp8_blocks)"
            )
        _raise_if_unsupported(unsupported)

    def validate_trainer(
        self,
        *,
        loss: "Loss.Config",
        checkpointer: "CheckpointManager.Config | None",
        optim: "Optim.Config",
        trainer: type | None,
    ) -> None:
        if trainer is None or not issubclass(trainer, GraphTrainer):
            raise ValueError("GraphTrainerFlexShardBackend requires GraphTrainer.")
        unsupported = []
        if any(isinstance(o, DistMuon.Config) for o in optim.optimizer.optimizers):
            # DistMuon needs DTensor parameters.
            unsupported.append("DistMuon")
        # Another clipper might clip plain local shards by each rank's own norm.
        if type(optim.gradient_clipper) is not GradientClipper.Config:
            unsupported.append(
                "gradient clippers other than GradientClipper "
                f"({type(optim.gradient_clipper).__qualname__})"
            )
        if checkpointer is not None:
            # DCP's process-based async save drops plain-tensor layouts, and
            # thread-based async staging is untested with them.
            if not checkpointer.load_only and checkpointer.async_mode != "disabled":
                unsupported.append("async checkpoint saves")
            if checkpointer.initial_load_in_hf or (
                not checkpointer.load_only and checkpointer.last_save_in_hf
            ):
                unsupported.append("HF checkpoints")
            if optim.ema is not None:
                unsupported.append("optim.ema with checkpointing")
            if not all(
                isinstance(o, (Adam.Config, AdamW.Config))
                for o in optim.optimizer.optimizers
            ):
                unsupported.append("checkpointing optimizers other than Adam and AdamW")
        _raise_if_unsupported(unsupported)

    def apply_to_decoder(
        self,
        model: Decoder,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        """Use the manual scheduling module groups as FlexShard buckets."""
        fsdp_mesh = get_simple_fsdp_mesh(parallelism_context)
        expert_mesh = parallelism_context.get_optional_mesh(
            "edp_shard", include_singleton_axes=True
        )
        shard_placements = _param_shard_placements(
            model, parallelism_context, expert_mesh
        )
        _declare_ep_layouts(model, parallelism_context)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
            reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
        )
        placement_fn = self.config.placement_fn or partial(
            _shard_placements_fn, shard_placements
        )
        *module_buckets, final_bucket = get_default_transformer_block_buckets(
            len(model.config.layers),
            moe_layer_ids=frozenset(
                int(layer_id)
                for layer_id, layer in model.layers.items()
                if isinstance(layer.feed_forward, MoE)
            ),
            split_moe_expert_buckets=parallelism_context.ep_enabled,
        )
        buckets = []
        # norm and lm_head unshard separately.
        for module_bucket in [*module_buckets, *final_bucket]:
            module_fqns = (
                [module_bucket] if isinstance(module_bucket, str) else module_bucket
            )
            mesh = fsdp_mesh
            if any(fqn.endswith(".routed_experts") for fqn in module_fqns):
                assert expert_mesh is not None
                mesh = expert_mesh
            buckets.append(
                BucketSpec(
                    [f"{fqn}.*" for fqn in module_fqns],
                    mesh=mesh,
                    placement_fn=placement_fn,
                    mp_policy=mp_policy,
                    gradient_reduce_op=dist.ReduceOp.SUM,
                    reshard_after_forward=False,
                )
            )
        flex_shard(model, buckets=buckets)

        def checkpoint_layouts(module, state_dict, prefix, _local_metadata):
            set_state_dict_global_layouts(
                module,
                {
                    key.removeprefix(prefix): value
                    for key, value in state_dict.items()
                    if key.startswith(prefix)
                },
            )

        model.register_state_dict_post_hook(checkpoint_layouts)
        global_layouts = get_flex_shard_global_layouts(model)
        for module_fqn, module in model.named_modules():
            if not any(module.named_parameters(recurse=False)):
                continue
            if not isinstance(module, Module) or module._param_init is None:
                raise ValueError(
                    f"FlexShard initializes the parameters of {module_fqn!r} "
                    "through param_init, which it lacks."
                )
            param_init = module._param_init.copy()
            for name, _ in module.named_parameters(recurse=False):
                param_init[name] = partial(
                    _init_flex_shard_param,
                    layout=module._sharding_config.state_shardings[name],
                    global_layout=global_layouts[f"{module_fqn}.{name}".lstrip(".")],
                    init_fn=param_init[name],
                    parallelism_context=parallelism_context,
                    ep_groups=self._ep_groups,
                )
            module._param_init = param_init
        logger.info("Applied FlexShard with %s module buckets", len(buckets))

    @torch.no_grad()
    def clip_grad_norm_(
        self,
        parameters: list[torch.nn.Parameter],
        max_norm: float,
        *,
        foreach: bool | None,
        parallelism_context: ParallelismContext,
    ) -> torch.Tensor:
        # The grads are plain local shards over their bucket's mesh, and over
        # the EP group that a parameter was already split along.
        params_by_group: dict[tuple, list[torch.nn.Parameter]] = {}
        for param in parameters:
            if param.grad is not None:
                key = (get_mesh(param), self._ep_groups[param])
                params_by_group.setdefault(key, []).append(param)
        norms = []
        for (mesh, ep_group), params in params_by_group.items():
            norm = flex_shard_grad_norm(
                params,
                mesh=mesh,
                norm_type=2.0,
                error_if_nonfinite=False,
                foreach=foreach,
            )
            if ep_group is not None:
                squared_norm = norm.square()
                dist.all_reduce(squared_norm, group=ep_group)
                norm = squared_norm.sqrt()
            norms.append(norm)
        # A rank without grads, e.g. a PP rank, contributes a norm of 0.
        if not norms:
            norms = [torch.nn.utils.get_total_norm([], foreach=foreach)]
        return dist_utils.clip_grads_with_mesh_norms_(
            list(params_by_group.values()),
            norms,
            max_norm=max_norm,
            norm_type=2.0,
            foreach=foreach,
            pp_mesh=parallelism_context.get_optional_mesh("pp"),
        )


class FlexShardStrategy(FsdpGraphStrategy):
    """FlexShard: plain local shards, whose traced collectives carry annotations."""

    def apply_to_model(self, model, *, parallelism_context, precision, parallelism):
        parallelism_context.sharding_backend.apply_to_decoder(
            model,
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
        )
        return model

    @property
    def deduplicate_unshards_pass(self):
        return deduplicate_flex_shard_unshard_pass

    @property
    def scheduling_function(self):
        return flex_shard_fsdp_scheduling

    def scheduling_pass(self, *, module_bucket_plans, state_fqns):
        return functools.partial(flex_shard_fsdp_scheduling)

    def scheduling_options(self, *, all_gathers, reduce_scatters, all_reduces):
        if not (all_gathers or reduce_scatters):
            return None
        return dict(
            schedule_all_gathers=all_gathers, schedule_reduce_scatters=reduce_scatters
        )

    def graph_regions(self, gm, *, include_reduce_grad_inputs=True):
        return get_flex_shard_graph_regions(
            gm, include_reduce_grad_inputs=include_reduce_grad_inputs
        )

    def prepare_memory_policy(self, gm, *, policy_fn, parallelism, save_unshards):
        reshard_after_forward = get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward,
            pp_enabled=parallelism.pipeline_parallel_degree > 1,
        )
        if policy_fn is not None:
            mark_flex_shard_unshard_recompute_regions_pass(
                gm, policy_fn=policy_fn, strict=reshard_after_forward
            )
        return flex_shard_save_nodes(gm, reshard_after_forward=reshard_after_forward)

    def validate_config(self, compile_config: "GraphTrainerCompileConfig") -> None:
        policy = compile_config.memory_policy
        unsupported = []
        # sac_and_offload and sac_and_paged_stash offload an unsharded buffer's
        # empty tensor before FlexShard fills it, so backward reloads garbage.
        if policy not in _MEMORY_POLICIES:
            unsupported.append(f"compile.memory_policy={policy!r}")
        # The overlap passes key on SimpleFSDP's parameter-to-collective chains, which
        # FlexShard's unshards lack, and AutoParallel places parameters itself.
        for name in (
            "enable_fsdp_ag_rs_overlap",
            "enable_fsdp_dense_region_overlap",
            "enable_autoparallel",
        ):
            if getattr(compile_config, name):
                unsupported.append(f"compile.{name}")
        _raise_if_unsupported(unsupported)

    def register_checkpoint_hooks(self, model_parts, optimizers):
        model_parts = torch.nn.ModuleList(model_parts)
        for optimizer in optimizers.optimizers:
            register_optimizer_checkpoint_hook(optimizer, model_parts)

    def post_metadata_inference_cleanup(self, model_parts):
        def cleanup() -> None:
            for model_part in model_parts:
                model_part.reshard()
                for parameter in model_part.parameters():
                    parameter.grad = None

        return cleanup


FLEX_SHARD_STRATEGY = FlexShardStrategy()
