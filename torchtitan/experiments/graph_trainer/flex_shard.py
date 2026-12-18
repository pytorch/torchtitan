# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FlexShard sharding backend for GraphTrainer: apply, initialize, clip."""

import functools
import logging
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import spmd_types as spmd
import torch
import torch.distributed as dist
from flex_shard import (
    BucketSpec,
    flex_shard,
    get_placements,
    MixedPrecisionPolicy,
    PlacementFn,
    set_state_dict_global_layouts,
)
from flex_shard.custom_placements import Shard
from flex_shard.layout_adapters.spmd_types import spmd_types_to_global_layout

from torchtitan.components.optim import DistMuon, GradientClipper
from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.fsdp import (
    get_fsdp_reshard_after_forward_policy,
    linear_param_shard_placements,
)
from torchtitan.distributed.spmd_types import spmd_axes
from torchtitan.distributed.storage_sharding import FlexShardConfig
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
from torchtitan.experiments.graph_trainer.graph_pp.utils import graph_outputs
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.moe import MoE
from torchtitan.quantization.utils import has_quantization

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.components.loss import Loss
    from torchtitan.components.optim import Optim
    from torchtitan.config import DebugConfig, TrainingConfig
    from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
    from torchtitan.models.base.model import BaseModel


def _declare_ep_layouts(
    model: Decoder, parallelism_context: ParallelismContext
) -> None:
    """Tell FlexShard how EP already splits each parameter before it shards it.

    Unlike core's ``_declare_expert_parallelism``, it rejects trainable
    parameters replicated across ep: tracing cannot all-reduce their partial
    grads, which core does through ``set_partial_grad_group``.
    """
    if not parallelism_context.ep_enabled:
        return
    for module_fqn, module in model.named_modules():
        if not isinstance(module, Module) or module._sharding_config is None:
            continue
        for name, param in module.named_parameters(recurse=False):
            layout = module._sharding_config.state_shardings[name]
            if "ep" not in layout.local_type:
                continue
            fqn = f"{module_fqn}.{name}".lstrip(".")
            if param.requires_grad and layout.local_type["ep"] is spmd.R:
                raise ValueError(
                    "FlexShard tracing does not reduce partial gradients for "
                    f"{fqn} replicated across ep."
                )
            in_routed_experts = ".routed_experts." in f".{fqn}"
            if layout.local_type["ep"] is not spmd.R and not in_routed_experts:
                raise ValueError(
                    "FlexShard shards the experts split across ep on the expert mesh "
                    f"only under routed_experts, but {fqn} is split across ep."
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


_MEMORY_POLICIES = frozenset({"none", "default", "full", "eager", "min_cut"})


@dataclass(kw_only=True, slots=True)
class GraphTrainerFlexShardConfig(FlexShardConfig):
    """FlexShard sharding, initialization and clipping for traced training graphs.

    It uses GraphTrainer's manual scheduling buckets and supports EP and PP.
    Initialization and clipping are inherited from ``FlexShardConfig``.
    """

    # Hashed per parameter through the placement signature, not the config repr.
    placement_fn: PlacementFn | None = field(default=None, repr=False)

    def validate_model(
        self,
        model_config: "BaseModel.Config",
        *,
        parallelism: ParallelismConfig,
        training: "TrainingConfig",
        debug: "DebugConfig",
    ) -> None:
        # Traced collectives, manual buckets and full-shape initialization have
        # different constraints from core FlexShard's eager execution.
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
        if (
            parallelism.pipeline_parallel_degree > 1
            and parallelism.pipeline_parallel_schedule.lower() != "interleaved1f1b"
        ):
            unsupported.append(
                "parallelism.pipeline_parallel_schedule="
                f"{parallelism.pipeline_parallel_schedule!r}"
            )
        if self.symm_mem_scope is not None:
            unsupported.append(
                f"parallelism.storage_sharding.symm_mem_scope={self.symm_mem_scope!r}"
            )
        if self.defer_gradient_reduction:
            unsupported.append(
                "parallelism.storage_sharding.defer_gradient_reduction=True"
            )
        if self.enable_cpu_offloading:
            unsupported.append(
                "parallelism.storage_sharding.enable_cpu_offloading=True"
            )
        if self.unshard_in_current_stream:
            unsupported.append(
                "parallelism.storage_sharding.unshard_in_current_stream=True"
            )
        if debug.spmd_typechecking:
            unsupported.append("debug.spmd_typechecking")
        if getattr(model_config, "mtp_layers", None):
            unsupported.append("multi-token prediction layers")
        if getattr(model_config, "enable_weight_tying", False):
            unsupported.append("tied weights")
        # FlexShard still uses one parameter dtype for every bucket.
        if any(
            module_config.preserve_dtype_params
            for _, module_config, _, _ in model_config.traverse(
                Module.Config, recurse=True
            )
        ):
            unsupported.append("preserve_dtype_params")
        if any(
            module_config.param_init is None
            and callable(getattr(module_config._owner, "reset_parameters", None))
            and getattr(module_config, "elementwise_affine", True)
            for _, module_config, _, _ in model_config.traverse(
                Module.Config, recurse=True
            )
        ):
            unsupported.append(
                "modules initialized by reset_parameters() (set param_init)"
            )
        if has_quantization(model_config):
            unsupported.append("quantized weights (requires FlexShard block storage)")
        self._raise_if_unsupported(unsupported)

    def validate_trainer(
        self,
        *,
        loss: "Loss.Config",
        checkpointer: "CheckpointManager.Config | None",
        optim: "Optim.Config",
        trainer: type | None,
    ) -> None:
        # Core validation rejects GraphTrainer, chunked loss, EMA and every
        # checkpoint load; traced training supports these with the limits below.
        if trainer is None or not issubclass(trainer, GraphTrainer):
            raise ValueError("GraphTrainerFlexShardConfig requires GraphTrainer.")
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
        # Only a model-only load, such as loss_compare.py's seed checkpoint.
        if checkpointer is not None and not (
            checkpointer.load_only and checkpointer.initial_load_model_only
        ):
            unsupported.append("checkpointing other than a model-only load")
        self._raise_if_unsupported(unsupported)

    def apply_to_decoder(
        self,
        model: Decoder,
        *,
        dp_mesh,
        dp_mesh_dims,
        edp_mesh,
        edp_mesh_dims,
        pp_enabled: bool,
        precision: PrecisionConfig,
    ) -> None:
        raise ValueError("GraphTrainer FlexShard requires its graph strategy.")

    def apply_to_model(
        self,
        model: Decoder,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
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
        placement_fn = self.placement_fn or partial(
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
        self._wrap_param_inits(model)
        logger.info("Applied FlexShard with %s module buckets", len(buckets))

    @staticmethod
    def _raise_if_unsupported(unsupported: list[str]) -> None:
        if unsupported:
            raise ValueError(
                "parallelism.storage_sharding=GraphTrainerFlexShardConfig() does not "
                f"support {', '.join(unsupported)} yet."
            )


class FlexShardStrategy(FsdpGraphStrategy):
    """FlexShard: plain local shards, whose traced collectives carry annotations."""

    def apply_to_model(self, model, *, parallelism_context, precision):
        parallelism_context.storage_sharding.apply_to_model(
            model, parallelism_context=parallelism_context, precision=precision
        )
        return model

    def parameter_placements(self, parameter):
        return get_placements(parameter)

    @property
    def deduplicate_unshards_pass(self):
        return deduplicate_flex_shard_unshard_pass

    def scheduling_pass(self, *, module_bucket_plans, state_fqns):
        return functools.partial(flex_shard_fsdp_scheduling)

    def graph_regions(
        self,
        gm,
        *,
        param_input_names=None,
        num_param_grads=0,
        param_grad_output_start=0,
        include_reduce_grad_inputs=True,
    ):
        return get_flex_shard_graph_regions(
            gm,
            param_input_names=param_input_names,
            param_grad_outputs=tuple(
                graph_outputs(gm.graph)[
                    param_grad_output_start : param_grad_output_start + num_param_grads
                ]
            ),
            include_reduce_grad_inputs=include_reduce_grad_inputs,
        )

    def prepare_memory_policy(self, gm, *, policy_fn, parallelism, save_unshards):
        reshard_after_forward = get_fsdp_reshard_after_forward_policy(
            parallelism.storage_sharding.reshard_after_forward,
            pp_enabled=parallelism.pipeline_parallel_degree > 1,
        )
        if policy_fn is not None:
            mark_flex_shard_unshard_recompute_regions_pass(
                gm, policy_fn=policy_fn, strict=reshard_after_forward
            )
        return flex_shard_save_nodes(gm, reshard_after_forward=reshard_after_forward)

    def validate_config(
        self,
        compile_config: "GraphTrainerCompileConfig",
        *,
        parallelism: ParallelismConfig,
    ) -> None:
        policy = compile_config.memory_policy
        unsupported = []
        # sac_and_offload and sac_and_paged_stash offload an unsharded buffer's
        # empty tensor before FlexShard fills it, so backward reloads garbage.
        if policy not in _MEMORY_POLICIES:
            unsupported.append(f"compile.memory_policy={policy!r}")
        if policy == "min_cut" and get_fsdp_reshard_after_forward_policy(
            parallelism.storage_sharding.reshard_after_forward,
            pp_enabled=parallelism.pipeline_parallel_degree > 1,
        ):
            unsupported.append(
                "compile.memory_policy='min_cut' with resharding after forward "
                "(set parallelism.storage_sharding.reshard_after_forward='never')"
            )
        # The overlap passes key on SimpleFSDP's parameter-to-collective chains, which
        # FlexShard's unshards lack, and AutoParallel places parameters itself. A traced
        # optimizer step clips FakeTensor parameters, which carry no FlexShard mesh.
        for name in (
            "enable_fsdp_ag_rs_overlap",
            "enable_fsdp_dense_region_overlap",
            "enable_autoparallel",
            "trace_optimizer_step",
        ):
            if getattr(compile_config, name):
                unsupported.append(f"compile.{name}")
        GraphTrainerFlexShardConfig._raise_if_unsupported(unsupported)

    def post_metadata_inference_cleanup(self, model_parts):
        def cleanup() -> None:
            for model_part in model_parts:
                # Eager PP metadata inference leaves FlexShard buckets gathered
                # and iteration state populated. Reset every bucket before joint
                # tracing sees full parameters as local shards. SimpleFSDP keeps
                # parameters sharded and has no such eager bucket state.
                model_part.reset_iter_state()
                for parameter in model_part.parameters():
                    parameter.grad = None

        return cleanup


FLEX_SHARD_STRATEGY = FlexShardStrategy()
