# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Where GraphTrainer's graph passes differ between SimpleFSDP (the default) and
FlexShard, which ``parallelism.storage_sharding`` selects."""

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
from torchtitan.distributed.storage_sharding import (
    FullyShardConfig,
    StorageShardingConfig,
)
from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
from torchtitan.experiments.graph_trainer.fsdp_passes import (
    deduplicate_fsdp_unshard_chains_pass,
    get_fsdp_param_module_order,
    joint_transformer_block_bucketing_reordering_pass,
)
from torchtitan.experiments.graph_trainer.fsdp_patterns import (
    find_fsdp_unshard_outputs_by_param,
)

if TYPE_CHECKING:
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
    ) -> nn.Module:
        """Shard ``model`` and return the module to compile."""

    @property
    @abstractmethod
    def deduplicate_unshards_pass(self) -> Callable[..., fx.GraphModule]:
        """The pass that reuses one unshard for every read of a parameter."""

    @abstractmethod
    def scheduling_pass(
        self, *, module_bucket_plans: list, state_fqns: list[str]
    ) -> functools.partial:
        """The pass that buckets or schedules the FSDP collectives."""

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

    def validate_config(
        self,
        compile_config: "GraphTrainerCompileConfig",
        *,
        parallelism: ParallelismConfig,
    ) -> None:
        """Raise on compile options that this implementation does not support."""


class SimpleFsdpStrategy(FsdpGraphStrategy):
    """SimpleFSDP: DTensor parameters; the passes find the collectives by pattern."""

    def apply_to_model(self, model, *, parallelism_context, precision):
        return apply_simple_fsdp(
            model, parallelism_context=parallelism_context, precision=precision
        )

    @property
    def deduplicate_unshards_pass(self):
        return deduplicate_fsdp_unshard_chains_pass

    def scheduling_pass(self, *, module_bucket_plans, state_fqns):
        return functools.partial(
            joint_transformer_block_bucketing_reordering_pass,
            module_bucket_plans=module_bucket_plans,
            # FSDP2 packs buckets in managed parameter order. The traced state
            # FQNs preserve that registration order, unlike graph execution order.
            fsdp_param_module_order=get_fsdp_param_module_order(state_fqns),
        )

    def prepare_memory_policy(self, gm, *, policy_fn, parallelism, save_unshards):
        reshard_after_forward = get_fsdp_reshard_after_forward_policy(
            parallelism.storage_sharding.reshard_after_forward,
            pp_enabled=parallelism.pipeline_parallel_degree > 1,
        )
        if reshard_after_forward or not save_unshards:
            return None
        outputs_by_param = find_fsdp_unshard_outputs_by_param(
            gm.graph.find_nodes(op="placeholder")
        )
        return {output for outputs in outputs_by_param.values() for output in outputs}


SIMPLE_FSDP_STRATEGY = SimpleFsdpStrategy()


def get_fsdp_strategy(storage_sharding: StorageShardingConfig) -> FsdpGraphStrategy:
    """The strategy for ``parallelism.storage_sharding``.

    The default backend selects SimpleFSDP, which GraphTrainer owns. FlexShard is
    imported only when selected, as it is an optional dependency.
    """
    if isinstance(storage_sharding, FullyShardConfig):
        return SIMPLE_FSDP_STRATEGY
    from torchtitan.experiments.graph_trainer.flex_shard import (
        FLEX_SHARD_STRATEGY,
        GraphTrainerFlexShardConfig,
    )

    if isinstance(storage_sharding, GraphTrainerFlexShardConfig):
        return FLEX_SHARD_STRATEGY
    raise ValueError(
        "GraphTrainer shards with SimpleFSDP (the default parallelism.storage_sharding) "
        f"or with GraphTrainerFlexShardConfig(), got {storage_sharding!r}."
    )
