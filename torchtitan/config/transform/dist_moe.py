# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model transforms for the standalone Dist-MoE routed-expert backend."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from torchtitan.models.base.model import BaseModel
from torchtitan.models.base.module import Module

from torchtitan.models.common.activation import ClampedSwiGLU, SiTUGLU, SwiGLU
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.dist_moe import (
    _dist_moe as dist_moe,
    DistMoeRoutedExperts,
    MXFP8DistMoeRoutedExperts,
    NVFP4W4A16DistMoeRoutedExperts,
)
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher
from .base import ModelConfigTransform


__all__ = ["DistMoeTransform"]


def _replace_routed_experts(
    model: Module.Config,
    replacement_type: type[DistMoeRoutedExperts],
    **values: Any,
) -> Module.Config:
    """Replace every stock routed-expert config with one Dist-MoE variant."""
    for fqn, source, parent, attr in list(model.traverse(RoutedExperts.Config)):
        if type(source) is not RoutedExperts.Config:
            raise TypeError(
                "Dist-MoE requires an unmodified RoutedExperts.Config source; "
                f"got {type(source).__qualname__} at {fqn!r}"
            )
        if (
            type(source.w13) is not GroupedLinear.Config
            or type(source.w2) is not GroupedLinear.Config
        ):
            raise TypeError("Dist-MoE requires stock GroupedLinear W13/W2 projections")
        if isinstance(source.activation_fn, SwiGLU.Config):
            activation_values: dict[str, Any] = {"activation": "swiglu"}
        elif isinstance(source.activation_fn, ClampedSwiGLU.Config):
            activation_values = {
                "activation": "swiglu_clamped",
                "swiglu_alpha": source.activation_fn.alpha,
                "swiglu_limit": source.activation_fn.limit,
            }
        elif isinstance(source.activation_fn, SiTUGLU.Config):
            if source.activation_fn.linear_beta is None:
                raise ValueError("Dist-MoE SiTU-GLU requires linear_beta")
            activation_values = {
                "activation": "situ_glu",
                "situ_glu_gate_beta": source.activation_fn.beta,
                "situ_glu_up_beta": source.activation_fn.linear_beta,
            }
        else:
            raise TypeError(
                "Dist-MoE supports SwiGLU.Config, ClampedSwiGLU.Config, or "
                "SiTUGLU.Config; "
                f"got {type(source.activation_fn).__qualname__} at {fqn!r}"
            )
        if not isinstance(source.token_dispatcher, AllToAllTokenDispatcher.Config):
            raise ValueError(
                "Dist-MoE requires the standard all-to-all source config; "
                "the annex replaces its runtime dispatch and combine"
            )
        # Dist-MoE runs the postprocess on the token owner. The routed-expert
        # input is token-sharded over DP, CP, and TP, so the state gradients
        # are partial over those axes and the states use the dense mesh.
        output_postprocess = source.output_postprocess
        if (
            output_postprocess is not None
            and (sharding_config := output_postprocess.sharding_config) is not None
        ):
            output_postprocess = replace(
                output_postprocess,
                sharding_config=replicated_state_sharding_config(
                    *sharding_config.state_shardings
                ),
            )
        replacement = replacement_type.Config(
            param_init=source.param_init,
            sharding_config=source.sharding_config,
            w13=source.w13,
            w2=source.w2,
            top_k=source.token_dispatcher.top_k,
            output_postprocess=output_postprocess,
            **activation_values,
            **values,
        )
        if parent is None:
            model = replacement
        elif isinstance(parent, list):
            assert isinstance(attr, int)
            parent[attr] = replacement
        else:
            assert isinstance(attr, str)
            setattr(parent, attr, replacement)
    return model


@dataclass(kw_only=True, slots=True)
class DistMoeTransform(ModelConfigTransform):
    """Replace SwiGLU or SiTU-GLU experts with BF16, MXFP8 or NVFP4 W4A16 Dist-MoE.

    Expert activation semantics come from each source
    ``RoutedExperts.Config.activation_fn``. The transform translates supported
    source activations to the Annex kernel policy instead of owning an
    independent activation setting.

    Args:
        expert_precision: Expert compute precision. BF16 is the high-precision
            default; MXFP8 selects the annex's asynchronous block-scaled path;
            ``"nvfp4_w4a16"`` runs the BF16 path on NVFP4 QDQ expert weights
            (or the fused W4A16 Mega kernel with ``mega_fused_inference=True``).
        inplace_wgrad_accum: Whether Dist-MoE writes W13/W2 gradients directly
            into existing standard ``parameter.grad`` buffers. This is enabled
            by default; Dist-MoE derives the owners from the logical expert
            weights and exposes the destination to graph tracing.
        bf16_grouped_gemm_preset: Optional expert override for the annex BF16
            FPROP/DGRAD grouped-GEMM schedule. ``None`` uses production defaults.
        block_scaled_config: MXFP8 kernel policy. ``None`` selects the annex
            defaults when ``expert_precision`` is ``"mxfp8"``.
        mega_fused_inference: RL generator only: prepare the expert weights
            for dist_moe's fused Mega inference kernel, which has no backward.
            MXFP8 interleaves the gate/up rows so the kernel fuses SwiGLU into
            the W13 GEMM; its quantized weights and scales match training
            numerics exactly, and it requires
            ``block_scaled_config.pipeline="mega"``. NVFP4 W4A16 runs the fused
            W4A16 Mega kernel on the codes and scales of the trainer's QDQ
            weights. Requires ``expert_precision`` ``"mxfp8"`` or
            ``"nvfp4_w4a16"``.
    """

    expert_precision: Literal["bf16", "mxfp8", "nvfp4_w4a16"] = "bf16"
    inplace_wgrad_accum: bool = True
    bf16_grouped_gemm_preset: dist_moe.Bf16GroupedGemmPreset | None = None
    block_scaled_config: dist_moe.BlockScaledConfig | None = None
    mega_fused_inference: bool = False

    def __post_init__(self) -> None:
        if self.mega_fused_inference and self.expert_precision == "bf16":
            raise ValueError(
                "mega_fused_inference requires expert_precision='mxfp8' or "
                "'nvfp4_w4a16'"
            )
        if self.expert_precision in ("bf16", "nvfp4_w4a16"):
            if self.block_scaled_config is not None:
                raise ValueError(
                    "block_scaled_config requires expert_precision='mxfp8'"
                )
            if (
                self.expert_precision == "nvfp4_w4a16"
                and self.mega_fused_inference
                and self.bf16_grouped_gemm_preset is not None
            ):
                raise ValueError(
                    "bf16_grouped_gemm_preset is not used with "
                    "mega_fused_inference=True"
                )
        elif self.expert_precision == "mxfp8":
            if self.bf16_grouped_gemm_preset is not None:
                raise ValueError(
                    "bf16_grouped_gemm_preset requires expert_precision 'bf16' or "
                    "'nvfp4_w4a16'"
                )
            block_scaled_config = (
                self.block_scaled_config or dist_moe.BlockScaledConfig()
            )
            if block_scaled_config.format is not dist_moe.BlockScaledFormat.MXFP8_E4M3:
                raise ValueError("Dist-MoE MXFP8 requires the MXFP8_E4M3 format")
            if self.mega_fused_inference and block_scaled_config.pipeline != "mega":
                raise ValueError(
                    "mega_fused_inference requires "
                    "block_scaled_config.pipeline='mega' for MXFP8"
                )
        else:
            raise ValueError(
                f"unsupported Dist-MoE expert precision {self.expert_precision!r}"
            )

    def transform(self, model: Module.Config) -> Module.Config:
        """Replace each stock routed-expert config with the selected precision.

        Given a whole model, also enables the ``dist_moe_padded_route_mask``
        local-compile region, which masks padded routes in one kernel.
        """
        if self.expert_precision == "bf16":
            model = _replace_routed_experts(
                model,
                DistMoeRoutedExperts,
                inplace_wgrad_accum=self.inplace_wgrad_accum,
                bf16_grouped_gemm_preset=self.bf16_grouped_gemm_preset,
            )
        elif self.expert_precision == "nvfp4_w4a16":
            model = _replace_routed_experts(
                model,
                NVFP4W4A16DistMoeRoutedExperts,
                inplace_wgrad_accum=self.inplace_wgrad_accum,
                bf16_grouped_gemm_preset=self.bf16_grouped_gemm_preset,
                mega_fused_inference=self.mega_fused_inference,
            )
        else:
            model = _replace_routed_experts(
                model,
                MXFP8DistMoeRoutedExperts,
                inplace_wgrad_accum=self.inplace_wgrad_accum,
                block_scaled_config=(
                    self.block_scaled_config or dist_moe.BlockScaledConfig()
                ),
                mega_fused_inference=self.mega_fused_inference,
            )
        if (
            isinstance(model, BaseModel.Config)
            and "dist_moe_padded_route_mask" not in model.local_compile.regions
        ):
            model.local_compile.regions.append("dist_moe_padded_route_mask")
        return model
