# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LoRA whose core-layer adapters can be switched off, for the looped model's first core pass."""

import functools
from dataclasses import dataclass

import torch

from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.config.transform import convert_config_type, LoRATransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.lora import get_lora_linear


class SwitchableLoRA:
    """Marks a LoRA projection that runs as its base projection while `lora_enabled` is False."""

    lora_enabled: bool = True


# TODO: the release's per-pass LoRA gates (`pass_delta`, `rem_delta`: one scale per rank and pass
# row). In v3.1 they change the LoRA scale by 0.4% on average; its plugin uses 1 without them.
@functools.cache
def get_switchable_lora_linear(parent_cls: type[Linear]) -> type[Linear]:
    """`get_lora_linear(parent_cls)` plus the `lora_enabled` switch.

    Example:

        projection = get_switchable_lora_linear(Linear).Config(..., rank=16, alpha=32).build()
        projection.lora_enabled = False
        projection(x)   # == F.linear(x, projection.weight): no adapter, no adapter gradient
    """
    lora_cls = get_lora_linear(parent_cls)

    class SwitchableLoRALinear(SwitchableLoRA, lora_cls):  # type: ignore[misc, valid-type]
        @dataclass(kw_only=True, slots=True)
        class Config(lora_cls.Config):  # type: ignore[misc, name-defined]
            pass

        def _linear(
            self,
            input: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
        ) -> torch.Tensor:
            if self.lora_enabled:
                return lora_cls._linear(self, input, weight, bias)
            return parent_cls._linear(self, input, weight, bias)

    SwitchableLoRALinear.__name__ = f"Switchable{lora_cls.__name__}"
    SwitchableLoRALinear.__qualname__ = f"Switchable{lora_cls.__qualname__}"
    return SwitchableLoRALinear


@dataclass(kw_only=True, slots=True)
class LoopedLoRATransform(LoRATransform):
    """`LoRATransform` whose core-layer adapters are `SwitchableLoRA`.

    The core layers are the model config's `[core_start, core_end)`. The looped model turns
    their adapters off for its first core pass, which must run the base layers.
    Checkpoint types (`param_checkpoint_type`):

        workspace_entry.*, cross_pass_mixers.*   NEW, trainable or not (the HF checkpoint has none)
        any other key                            as in `LoRATransform.param_checkpoint_type`
    """

    def param_checkpoint_type(self, key: str) -> ParamCheckpointType:
        if key.startswith(("workspace_entry.", "cross_pass_mixers.")):
            return ParamCheckpointType.NEW
        return LoRATransform.param_checkpoint_type(self, key)

    def transform(self, model: Module.Config) -> Module.Config:
        core_layer_ids = range(model.core_start, model.core_end)  # type: ignore[attr-defined]

        # LoRA configs keep their projection class only as a base, so record it first.
        projection_classes = {}
        for layer_id in core_layer_ids:
            layer = model.layers[layer_id]  # type: ignore[attr-defined]
            for fqn, config, _, _ in layer.traverse(Linear.Config):
                projection_classes[f"layers.{layer_id}.{fqn}"] = config._owner

        root = LoRATransform.transform(self, model)

        # Then turn each core LoRA config into its switchable version.
        for layer_id in core_layer_ids:
            layer = root.layers[layer_id]  # type: ignore[attr-defined]
            for fqn, config, parent, attr in list(layer.traverse(Linear.Config)):
                parent_cls = projection_classes[f"layers.{layer_id}.{fqn}"]
                if config._owner is not get_lora_linear(parent_cls):
                    continue

                switchable_config = convert_config_type(
                    config, get_switchable_lora_linear(parent_cls)
                )
                setattr(parent, attr, switchable_config)
        return root
