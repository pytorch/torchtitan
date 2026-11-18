# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Where GraphTrainer's graph passes differ between SimpleFSDP (the default) and
FlexShard, which ``parallelism.fsdp_backend`` selects."""

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch.fx as fx
from torch import nn

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.fsdp import get_fsdp_reshard_after_forward_policy
from torchtitan.distributed.sharding_backend import FullyShardBackend
from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
from torchtitan.experiments.graph_trainer.fsdp_passes import (
    deduplicate_fsdp_unshard_chains_pass,
    get_fsdp_param_module_order,
    joint_transformer_block_bucketing_reordering_pass,
)
from torchtitan.experiments.graph_trainer.fsdp_patterns import (
    find_fsdp_unshard_outputs_by_param,
)
from torchtitan.experiments.graph_trainer.graph_pp.split_fsdp_collectives import (
    FSDPGraphRegions,
)

if TYPE_CHECKING:
    from torchtitan.components.optim import OptimizersContainer
    from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig


class FsdpGraphStrategy(ABC):
    """The places where SimpleFSDP and FlexShard differ in GraphTrainer."""

    @abstractmethod
    def apply_to_model(
        self,
        model: nn.Module,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> nn.Module:
        """Shard ``model`` and return the module to compile."""

    @property
    @abstractmethod
    def deduplicate_unshards_pass(self) -> Callable[..., fx.GraphModule]:
        """The pass that reuses one unshard for every read of a parameter."""

    @property
    @abstractmethod
    def scheduling_function(self) -> Callable[..., fx.GraphModule]:
        """The function behind ``scheduling_pass``, to find it in a pass list."""

    @abstractmethod
    def scheduling_pass(
        self, *, module_bucket_plans: list, state_fqns: list[str]
    ) -> functools.partial:
        """The pass that buckets or schedules the FSDP collectives."""

    @abstractmethod
    def scheduling_options(
        self, *, all_gathers: bool, reduce_scatters: bool, all_reduces: bool
    ) -> dict[str, bool] | None:
        """Options that restrict ``scheduling_pass`` to the given collective
        types, or None if it has nothing to do for them."""

    @abstractmethod
    def graph_regions(
        self, gm: fx.GraphModule, *, include_reduce_grad_inputs: bool = True
    ) -> FSDPGraphRegions | None:
        """The unshard and reduce-grad regions the traced graph annotates, or
        None to find them by pattern."""

    @abstractmethod
    def prepare_memory_policy(
        self,
        gm: fx.GraphModule,
        *,
        policy_fn: Callable[[fx.Node], object] | None,
        parallelism: ParallelismConfig,
        save_unshards: bool,
    ) -> set[fx.Node] | None:
        """Prepare ``gm`` for a memory policy; return the nodes it must save.

        ``policy_fn`` is None for min-cut. ``save_unshards`` asks for unsharded
        parameters to be saved when FSDP does not reshard after forward; FlexShard
        does so under every policy."""

    def validate_config(self, compile_config: "GraphTrainerCompileConfig") -> None:
        """Raise on compile options that this implementation does not support."""

    def register_checkpoint_hooks(
        self, model_parts: list[nn.Module], optimizers: "OptimizersContainer"
    ) -> None:
        """Make the sharded parameters and their optimizer state checkpointable."""

    def post_metadata_inference_cleanup(
        self, model_parts: list[nn.Module]
    ) -> Callable[[], None] | None:
        """What to run after PP metadata inference, if anything."""
        return None


class SimpleFsdpStrategy(FsdpGraphStrategy):
    """SimpleFSDP: DTensor parameters; the passes find the collectives by pattern."""

    def apply_to_model(self, model, *, parallelism_context, precision, parallelism):
        return apply_simple_fsdp(
            model, parallelism_context=parallelism_context, precision=precision
        )

    @property
    def deduplicate_unshards_pass(self):
        return deduplicate_fsdp_unshard_chains_pass

    @property
    def scheduling_function(self):
        return joint_transformer_block_bucketing_reordering_pass

    def scheduling_pass(self, *, module_bucket_plans, state_fqns):
        return functools.partial(
            joint_transformer_block_bucketing_reordering_pass,
            module_bucket_plans=module_bucket_plans,
            # FSDP2 packs buckets in managed parameter order. The traced state
            # FQNs preserve that registration order, unlike graph execution order.
            fsdp_param_module_order=get_fsdp_param_module_order(state_fqns),
        )

    def scheduling_options(self, *, all_gathers, reduce_scatters, all_reduces):
        return dict(
            bucket_all_gathers=all_gathers,
            bucket_reduce_scatters=reduce_scatters,
            bucket_all_reduces=all_reduces,
        )

    def graph_regions(self, gm, *, include_reduce_grad_inputs=True):
        return None

    def prepare_memory_policy(self, gm, *, policy_fn, parallelism, save_unshards):
        reshard_after_forward = get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward,
            pp_enabled=parallelism.pipeline_parallel_degree > 1,
        )
        if reshard_after_forward or not save_unshards:
            return None
        outputs_by_param = find_fsdp_unshard_outputs_by_param(
            gm.graph.find_nodes(op="placeholder")
        )
        return {output for outputs in outputs_by_param.values() for output in outputs}


SIMPLE_FSDP_STRATEGY = SimpleFsdpStrategy()


def get_fsdp_strategy(parallelism: ParallelismConfig) -> FsdpGraphStrategy:
    """The strategy for ``parallelism.fsdp_backend``.

    The default backend selects SimpleFSDP, which GraphTrainer owns. FlexShard is
    imported only when selected, as it is an optional dependency.
    """
    backend = parallelism.fsdp_backend
    if isinstance(backend, FullyShardBackend.Config):
        return SIMPLE_FSDP_STRATEGY
    from torchtitan.experiments.graph_trainer.flex_shard import (
        FLEX_SHARD_STRATEGY,
        GraphTrainerFlexShardBackend,
    )

    if isinstance(backend, GraphTrainerFlexShardBackend.Config):
        return FLEX_SHARD_STRATEGY
    raise ValueError(
        "GraphTrainer shards with SimpleFSDP (the default parallelism.fsdp_backend) "
        f"or with GraphTrainerFlexShardBackend.Config(), got {backend!r}."
    )
