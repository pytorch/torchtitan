# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model config helpers shared by the RL recipes."""

from collections.abc import Callable, Sequence
from typing import Any, cast

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    DisableMoELoadBalancingTransform,
    LMHeadFP32OutputTransform,
    ModelConfigTransform,
    transform_model_config_,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig


def build_rl_model_configs(
    build_model_config: Callable[..., Decoder.Config],
    flavor: str,
    *,
    trainer_parallelism: ParallelismConfig,
    generator_parallelism: InferenceParallelismConfig,
    transforms: Sequence[ModelConfigTransform] = (),
    fp32_lm_head: bool = True,
    disable_moe_load_balancing: bool = True,
    num_generator_mtp_layers: int = 0,
    **kwargs: Any,
) -> tuple[Decoder.Config, Decoder.Config]:
    """Build the ``(trainer, generator)`` model configs of an RL recipe.

    Both come from the same ``build_model_config(flavor, **kwargs)`` call, so
    they share the architecture; each is sharded for its own role's
    parallelism. Changes made to one afterwards must be made to the other.
    ``transforms`` are applied to both, together with the RL defaults.

    RL defaults, applied to both (pass False to skip one):
        fp32_lm_head                lm_head -> HiMidLoLinear (fp32 logits)
        disable_moe_load_balancing  expert bias frozen as loaded, no router aux loss
                                    (DisableMoELoadBalancingTransform); a moving
                                    bias grows the trainer-vs-generator logprob gap
    Per-role transforms go through ``apply_transforms(config.generator, ...)``.

    ``num_generator_mtp_layers`` MTP layers go to the generator only, which drafts with
    them (``VLLMEngine.Config.drafter=MTPDrafter.Config(...)``): the trainer does not train them,
    so they stay frozen at the checkpoint's weights and weight syncs leave them out.
    """
    generator_kwargs = dict(kwargs)
    if num_generator_mtp_layers:
        generator_kwargs["num_mtp_layers"] = num_generator_mtp_layers
    model_configs = (
        build_model_config(flavor, parallelism=trainer_parallelism, **kwargs),
        build_model_config(
            flavor, parallelism=generator_parallelism.to_training(), **generator_kwargs
        ),
    )
    all_transforms = list(transforms)
    if fp32_lm_head:
        all_transforms.append(LMHeadFP32OutputTransform())
    if disable_moe_load_balancing:
        all_transforms.append(DisableMoELoadBalancingTransform())
    # A transform may return a new root (e.g. LoRA), so keep what it returns.
    trainer_model, generator_model = (
        cast(Decoder.Config, transform_model_config_(model_config, all_transforms))
        for model_config in model_configs
    )
    return trainer_model, generator_model
