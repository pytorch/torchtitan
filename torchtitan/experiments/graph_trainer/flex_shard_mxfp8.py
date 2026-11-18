# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 block storage for GraphTrainer FlexShard: linear, placements and config rewrite."""

from dataclasses import dataclass, fields
from functools import partial
from typing import TYPE_CHECKING

import torch_remat as remat
from flex_shard import Placement
from flex_shard.blockwise_mxfp8 import BlockwiseMxfp8Weight
from flex_shard.blockwise_mxfp8.mxfp8_blockwise_linear import Mxfp8BlockwiseGemms
from flex_shard.blockwise_quant.linear import FlexShardPrequantizedLinear
from flex_shard.custom_placements.mixed_bucket import MixedBucketPlacement
from flex_shard.custom_placements.mxfp8_bucketed_block_shard import (
    make_mxfp8_bucketed_block_placement_fn,
)
from torch import Tensor

from torchtitan.experiments.graph_trainer.flex_shard import GraphTrainerFlexShardBackend
from torchtitan.models.common.linear import Linear
from torchtitan.quantization.mxfp8 import MXFP8Linear

if TYPE_CHECKING:
    from torchtitan.experiments.graph_trainer.trainer import GraphTrainer


class FlexShardMXFP8Linear(FlexShardPrequantizedLinear, Linear):
    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        pass

    weight_type = BlockwiseMxfp8Weight

    def _prequantized_gemms(self) -> Mxfp8BlockwiseGemms:
        return Mxfp8BlockwiseGemms(
            out_dtype=self.weight.dtype,
            wgrad_dtype=self.weight.grad_dtype or self.weight.dtype,
        )

    def forward(self, input: Tensor) -> Tensor:
        return remat.region(
            super().forward,
            self.remat_region_name("linear"),
            recompute=self.remat_should_recompute("linear"),
        )(input)


def _mxfp8_block_placements(
    named_params, mesh, *, linear_weight_fqns
) -> dict[str, tuple[Placement]]:
    mixed = MixedBucketPlacement({})
    quantized = make_mxfp8_bucketed_block_placement_fn(
        weight_factory=BlockwiseMxfp8Weight,
    )(named_params, mesh)
    placements = {}
    for fqn, _ in named_params:
        if fqn in linear_weight_fqns:
            placement = mixed.blockwise_quant_bucketed_block_shard(quantized[fqn][0])
        elif ".routed_experts." in fqn:
            placement = mixed.block_shard(blocks_per_rank=(1,) * mesh.size())
        else:
            placement = mixed.shard0
        placements[fqn] = (placement,)
    return placements


def configure_flex_shard_mxfp8_blocks(
    config: "GraphTrainer.Config",
) -> "GraphTrainer.Config":
    """Store each MXFP8 linear's weight in FlexShard blocks, in place.

    Replaces every ``MXFP8Linear.Config`` with ``FlexShardMXFP8Linear.Config``, which
    keeps the ``Linear.Config`` fields only. It saves its input for backward in bf16,
    so each linear must set ``input_activation_format_for_backward="bf16"``, or this
    raises before changing anything. Selects ``GraphTrainerFlexShardBackend`` with
    the block placements.
    """
    kept = {field.name for field in fields(FlexShardMXFP8Linear.Config)}
    linears = list(config.model.traverse(MXFP8Linear.Config))
    for fqn, linear_config, _, _ in linears:
        for field in fields(linear_config):
            value = getattr(linear_config, field.name)
            if field.name not in kept and value != field.default:
                raise ValueError(
                    f"FlexShard block storage does not support {field.name}={value!r} "
                    f"on {fqn}; set it to {field.default!r}."
                )
    linear_weight_fqns = set()
    for fqn, linear_config, parent, attr in linears:
        replacement = FlexShardMXFP8Linear.Config(
            **{name: getattr(linear_config, name) for name in kept}
        )
        setattr(parent, attr, replacement)
        linear_weight_fqns.add(f"{fqn}.weight")
    config.parallelism.fsdp_backend = GraphTrainerFlexShardBackend.Config(
        placement_fn=partial(
            _mxfp8_block_placements, linear_weight_fqns=frozenset(linear_weight_fqns)
        )
    )
    return config
