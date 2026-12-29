# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Looped / recurrent-depth decoder built on top of :class:`Decoder`."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Literal

import spmd_types as spmd
import torch

from torchtitan.models.base.model import BaseModel, FlopsEstimator
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import Attention, AttentionMetadataMap
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.flops import active_parameter_flops_per_token

__all__ = ["LoopedDecoder"]


def _equal_ignoring_param_init(a: object, b: object) -> bool:
    if is_dataclass(a) and type(a) is type(b):
        return all(
            field.name == "param_init"
            or _equal_ignoring_param_init(
                getattr(a, field.name), getattr(b, field.name)
            )
            for field in fields(a)
        )
    return a == b


class LoopedDecoder(Decoder):
    """Autoregressive decoder with a weight-tied recurrent-depth core.

    Partitions ``config.layers`` into three contiguous groups:

    1. **Prelude** (``layers[:prelude_layers]``): executed once.
    2. **Recurrent core** (``layers[prelude_layers : n - coda_layers]``):
       iterated ``num_loops`` times with shared weights.
    3. **Coda** (``layers[n - coda_layers :]``): executed once.

    Supports optional input injection (adding the prelude hidden state back
    into the recurrent state on iterations ``> 0``) and truncated BPTT via
    ``bptt_loops`` (running the first ``num_loops - bptt_loops`` iterations
    under ``torch.no_grad()``).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        prelude_layers: int = 0
        coda_layers: int = 0
        num_loops: int = 1
        bptt_loops: int | None = None
        input_injection: Literal["none", "add"] = "none"

        def __post_init__(self) -> None:
            Decoder.Config.__post_init__(self)
            if self.prelude_layers < 0 or self.coda_layers < 0:
                raise ValueError(
                    "prelude_layers and coda_layers must be non-negative, got "
                    f"{self.prelude_layers} and {self.coda_layers}."
                )
            if self.prelude_layers + self.coda_layers >= len(self.layers):
                raise ValueError(
                    "Recurrent core must contain at least one layer, got "
                    f"len(layers)={len(self.layers)}, "
                    f"prelude_layers={self.prelude_layers}, "
                    f"coda_layers={self.coda_layers}."
                )
            if self.num_loops < 1:
                raise ValueError(
                    f"num_loops must be >= 1, got {self.num_loops}."
                )
            if self.bptt_loops is not None and not (
                1 <= self.bptt_loops <= self.num_loops
            ):
                raise ValueError(
                    "bptt_loops must be None or in [1, num_loops], got "
                    f"bptt_loops={self.bptt_loops}, num_loops={self.num_loops}."
                )
            if self.input_injection not in ("none", "add"):
                raise ValueError(
                    "input_injection must be 'none' or 'add', got "
                    f"{self.input_injection!r}."
                )

        @property
        def core_layer_range(self) -> tuple[int, int]:
            return (self.prelude_layers, len(self.layers) - self.coda_layers)

        @property
        def effective_loop_flops_multiplier(self) -> float:
            """Effective training-FLOP multiplier for the recurrent core.

            Standard training FLOPs are 6N = 2N (fwd) + 4N (bwd). Detached
            iterations under ``torch.no_grad()`` contribute only the forward
            pass (1/3 of a full fwd+bwd iteration).
            """
            bptt = self.num_loops if self.bptt_loops is None else self.bptt_loops
            detached = self.num_loops - bptt
            return bptt + detached / 3.0

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            del seq_len
            core_start, core_end = self.core_layer_range
            core_mult = self.effective_loop_flops_multiplier

            # Base parameter FLOPs count every module once; add (core_mult - 1)
            # times the recurrent core's parameter FLOPs.
            base_param_flops_per_token = active_parameter_flops_per_token(
                model, excluded_submodules=excluded_submodules
            )
            core_param_flops_per_token = 0
            if isinstance(model, Decoder):
                for idx in range(core_start, core_end):
                    layer = model.layers[str(idx)]
                    if layer in excluded_submodules:
                        continue
                    core_param_flops_per_token += active_parameter_flops_per_token(
                        layer, excluded_submodules=excluded_submodules
                    )

            total_param_flops_per_token = int(
                round(
                    base_param_flops_per_token
                    + (core_mult - 1.0) * core_param_flops_per_token
                )
            )

            # Weight each layer's attention FLOPs by 1 (prelude/coda) or core_mult.
            attention_weights: list[tuple[Attention.Config, float]] = []
            for idx, layer_config in enumerate(self.layers):
                weight = core_mult if core_start <= idx < core_end else 1.0
                for _, attention, _, _ in layer_config.traverse(Attention.Config):
                    for i, (seen, total_w) in enumerate(attention_weights):
                        if _equal_ignoring_param_init(seen, attention):
                            attention_weights[i] = (seen, total_w + weight)
                            break
                    else:
                        attention_weights.append((attention, weight))

            def estimate(input_dict: Mapping[str, Any]) -> int:
                positions = input_dict["positions"][~input_dict["padding_mask"]]
                attn_flops = sum(
                    weight * attention.flops(positions)
                    for attention, weight in attention_weights
                )
                return total_param_flops_per_token * positions.numel() + int(
                    round(attn_flops)
                )

            return estimate

    config: Config

    def pipeline(self, **kwargs: Any) -> tuple[Any, list[BaseModel], bool, bool]:
        raise NotImplementedError(
            "Pipeline parallelism is not supported for LoopedDecoder yet: "
            "splitting the recurrent core across pipeline stages changes "
            "execution order."
        )

    def _run_layer(
        self,
        layer: Module,
        h: torch.Tensor,
        positions: torch.Tensor | None,
        attention_metadata: AttentionMetadataMap | None,
        padding_mask: torch.Tensor | None,
        aux_loss_denominator: torch.Tensor | None,
    ) -> torch.Tensor:
        layer_attention_metadata = (
            None
            if attention_metadata is None
            else attention_metadata.get(type(layer.attention.inner_attention))
        )
        return layer(
            h,
            layer_attention_metadata,
            positions,
            padding_mask=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
        )

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        with spmd.no_typecheck():
            aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )

        all_layers = list(self.layers.values())
        if len(all_layers) != len(self.config.layers):
            raise RuntimeError(
                f"LoopedDecoder expected all {len(self.config.layers)} layers "
                f"to be present, got {len(all_layers)}. Partial/pruned layer "
                "stages (such as pipeline parallelism) are not supported."
            )
        core_start, core_end = self.config.core_layer_range
        prelude = all_layers[:core_start]
        core = all_layers[core_start:core_end]
        coda = all_layers[core_end:]

        for layer in prelude:
            h = self._run_layer(
                layer, h, positions, attention_metadata, padding_mask, aux_loss_denominator
            )

        h_prelude = h
        num_loops = self.config.num_loops
        bptt_loops = (
            num_loops if self.config.bptt_loops is None else self.config.bptt_loops
        )
        detached_loops = num_loops - bptt_loops

        for loop_idx in range(num_loops):
            if self.config.input_injection == "add" and loop_idx > 0:
                h = h + h_prelude
            if loop_idx < detached_loops:
                with torch.no_grad():
                    for layer in core:
                        h = self._run_layer(
                            layer,
                            h,
                            positions,
                            attention_metadata,
                            padding_mask,
                            aux_loss_denominator,
                        )
                h = h.detach()
            else:
                for layer in core:
                    h = self._run_layer(
                        layer,
                        h,
                        positions,
                        attention_metadata,
                        padding_mask,
                        aux_loss_denominator,
                    )

        for layer in coda:
            h = self._run_layer(
                layer, h, positions, attention_metadata, padding_mask, aux_loss_denominator
            )

        h = self._pre_lm_head_norm_and_gather(h)
        if self._skip_lm_head:
            return h
        return self.lm_head(h) if self.lm_head is not None else h
