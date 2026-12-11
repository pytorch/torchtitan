# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import spmd_types as spmd
import torch
import torch_remat as remat

from torchtitan.config.function import Function
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import local_compile, LocalCompileConfig
from torchtitan.distributed.parallelism_context import MeshAxisName, ParallelismContext
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    invariant_to_replicate,
    spmd_local_context,
)
from torchtitan.models.common import Linear
from torchtitan.models.common.attention import AttentionMetadata, AttentionMetadataMap
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import (
    decoder_input_sharding,
    loss_kwarg_sharding,
    token_id_placement,
)
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.common.multimodal import (
    build_dummy_vision_inputs,
    build_vision_bank_indices,
    gather_vision_embeds,
    MultimodalModel,
    replicate_to_residual,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding

# Registers the DSA indexer local-compile regions (from deepseek_v4/compressor.py).
# Kimi K3.1 shares KimiK3Model.Config, whose defaults list them, while Kimi K3 never builds DSA.
from . import dsa as _dsa  # noqa: F401

from .attention import KimiMLAAttention
from .moe import KimiLatentMoE
from .state_dict_adapter import KimiK3StateDictAdapter
from .vision_encoder import KimiK3VisionEncoder

# Shape suffixes:
# T = packed tokens, D = model dimension, C = projection channels, H = heads,
# K = query/key head dimension, V = value head dimension,
# N = attention-residual entries.


class AttentionResidual(Function[torch.Tensor]):
    """Configurable callable for Kimi K3 attention residual aggregation."""

    @dataclass(kw_only=True, slots=True)
    class Config(Function.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    # N grows across attention-residual blocks, so keep one shape-polymorphic graph.
    @local_compile("attention_residual", batch_invariant=True, dynamic=True)
    def __call__(
        self,
        partial_block_TD: torch.Tensor | None,
        block_residual_TND: torch.Tensor,
        projection: Linear,
        norm: RMSNorm,
    ) -> torch.Tensor:
        """Apply Kimi's block-level attention residual in FP32."""
        assert norm.eps is not None

        values_TND = (
            block_residual_TND
            if partial_block_TD is None
            else torch.cat((block_residual_TND, partial_block_TD.unsqueeze(1)), dim=1)
        )
        values_float = values_TND.float()
        variance = values_float.pow(2).mean(dim=-1, keepdim=True)
        keys_TND = values_float * torch.rsqrt(variance + norm.eps)
        score_weight_D = norm.weight.float() * projection.weight.squeeze(0).float()
        scores_TN = (keys_TND * score_weight_D).sum(dim=-1)
        probs_TN1 = torch.softmax(scores_TN, dim=-1).unsqueeze(-1)
        output_TD = (probs_TN1 * values_float).sum(dim=1)
        return output_TD.to(values_TND.dtype)


class KimiK3TransformerBlock(TransformerBlock):
    """Hybrid KDA/MLA decoder block with Kimi attention residuals."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        layer_id: int
        attn_res_block_size: int
        attention_res_norm: RMSNorm.Config | None
        attention_res_proj: Linear.Config | None
        ffn_res_norm: RMSNorm.Config
        ffn_res_proj: Linear.Config
        attention_residual: AttentionResidual.Config

    def __init__(self, config: Config):
        super().__init__()
        # A block's first layer closes the previous block and joins the stack.
        self.first_layer_in_block = config.layer_id % config.attn_res_block_size == 0
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.attention_res_norm = (
            config.attention_res_norm.build()
            if config.attention_res_norm is not None
            else None
        )
        self.attention_res_proj = (
            config.attention_res_proj.build()
            if config.attention_res_proj is not None
            else None
        )
        self.ffn_res_norm = config.ffn_res_norm.build()
        self.ffn_res_proj = config.ffn_res_proj.build()
        self.attention_residual = config.attention_residual.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        block_residual_TND: torch.Tensor,
        attention_metadata: AttentionMetadata | None = None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.first_layer_in_block:
            block_residual_TND = torch.cat(
                (block_residual_TND, x_TD.unsqueeze(1)), dim=1
            )
            partial_block_TD = None
        else:
            partial_block_TD = x_TD

        if self.attention_res_proj is None:
            h_TD = x_TD
        else:
            assert self.attention_res_norm is not None
            h_TD = self.attention_residual(
                partial_block_TD,
                block_residual_TND,
                self.attention_res_proj,
                self.attention_res_norm,
            )
        h_TD = self.attention_norm(h_TD)
        if isinstance(self.attention, KimiMLAAttention):
            h_TD = self.attention(
                h_TD,
                attention_metadata,
                positions,
                padding_mask=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            h_TD = self.attention(h_TD, attention_metadata, positions)
        # The residual add reads the attention output with bare ops.
        remat.recompute_needs_tensor(h_TD)
        prefix_sum_TD = h_TD if self.first_layer_in_block else x_TD + h_TD

        h_TD = self.attention_residual(
            prefix_sum_TD,
            block_residual_TND,
            self.ffn_res_proj,
            self.ffn_res_norm,
        )
        h_TD = self.ffn_norm(h_TD)
        if isinstance(self.feed_forward, KimiLatentMoE):
            h_TD = self.feed_forward(
                h_TD,
                padding_mask_T=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            h_TD = self.feed_forward(h_TD)
        # Trailing add, always saved: it saves nothing for backward, so replay skips
        # it and its inputs need no persisting, matching checkpoint early stop.
        out_TD = remat.region(
            torch.add, self.remat_region_name("ffn_residual"), recompute=False
        )(prefix_sum_TD, h_TD)
        return out_TD, block_residual_TND


class KimiK3Model(Decoder):
    """Kimi K3 language model. ``KimiK3MultimodalModel`` adds the vision encoder."""

    state_dict_adapter_cls = KimiK3StateDictAdapter

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        from torchtitan.models.common.aux_loss import register_aux_loss_zero_hook
        from torchtitan.models.common.moe import register_moe_quantile_balancing_hook

        register_moe_quantile_balancing_hook(
            optimizers, model_parts, parallelism_context
        )
        register_aux_loss_zero_hook(optimizers, model_parts, parallelism_context)

    pipeline_last_stage_module_fqns = ("output_res_proj", "output_res_norm")

    def pipeline(self, **kwargs):
        """Partition the model, then route the attention-residual blocks along the split."""
        from .pipeline_parallel import pipeline_kimi_k3

        return pipeline_kimi_k3(self, **kwargs)

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        # pyrefly: ignore [bad-override]
        layers: list[KimiK3TransformerBlock.Config]
        output_res_norm: RMSNorm.Config
        output_res_proj: Linear.Config
        attention_residual: AttentionResidual.Config = field(
            default_factory=AttentionResidual.Config
        )
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=[
                    "loss",
                    "gated_rmsnorm",
                    "fused_binary_activation",
                    "fp32_to_bf16_split",
                    "attention_residual",
                    "attn_output_gate",
                    "mla_kv",
                    "indexer_teacher",
                    "sparse_indexer_scores",
                    "indexer_loss",
                ]
            )
        )

    def __init__(self, config: Config):
        super().__init__(config)
        self.output_res_norm = config.output_res_norm.build()
        self.output_res_proj = config.output_res_proj.build()
        self.attention_residual = config.attention_residual.build()

    def forward(  # pyrefly: ignore[bad-param-name-override, bad-override]
        self,
        tokens: torch.Tensor,
        block_residual_TND: torch.Tensor | None = None,
        *,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h_TD = (
            self.tok_embeddings(tokens) if self.tok_embeddings is not None else tokens
        )
        return self.forward_embeddings(
            h_TD,
            positions,
            attention_metadata,
            block_residual_TND=block_residual_TND,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        block_residual_TND: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """`Decoder.forward_embeddings` through Kimi K3's attention-residual blocks.

        ``block_residual_TND`` is the previous pipeline stage's block residual.
        Pipeline stages without the output residual return
        ``(h_TD, block_residual_TND)`` for the next stage.
        """
        h_TD = h
        if block_residual_TND is None:
            block_residual_TND = h_TD.unsqueeze(1)[:, :0]
        with spmd.no_typecheck():
            aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )
        for block in self.layers.values():
            h_TD, block_residual_TND = block(
                h_TD,
                block_residual_TND,
                (
                    attention_metadata[type(block.attention.inner_attention)]
                    if attention_metadata is not None
                    else None
                ),
                positions,
                padding_mask=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )

        if self.output_res_proj is None:
            return h_TD, block_residual_TND
        h_TD = self.attention_residual(
            h_TD,
            block_residual_TND,
            self.output_res_proj,
            self.output_res_norm,
        )
        h_TD = self._pre_lm_head_norm_and_gather(h_TD)
        if self._skip_lm_head:
            return h_TD
        return self.lm_head(h_TD) if self.lm_head is not None else h_TD


class KimiK3MultimodalModel(KimiK3Model, MultimodalModel):
    """Kimi K3 with its MoonViT vision encoder."""

    multimodal_encoder_fqns = ("vision_encoder",)
    pipeline_first_stage_module_fqns = ("vision_encoder",)

    @dataclass(kw_only=True, slots=True)
    class Config(KimiK3Model.Config, MultimodalModel.Config):
        vision_encoder: KimiK3VisionEncoder.Config

    def __init__(self, config: Config):
        from torchtitan.distributed.spmd_types import spmd_mesh_size

        tp = spmd_mesh_size("tp")
        vision_heads = config.vision_encoder.block.attn.num_heads
        if tp > 1 and vision_heads % tp != 0:
            raise ValueError(
                f"tensor parallel degree ({tp}) must divide "
                f"vision num_heads ({vision_heads})."
            )
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        global_routing_token_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]:
        """Build metadata, CP-shard inputs, and annotate K3 layouts."""
        del kwargs
        loss_kwargs = input_dict.pop("loss_kwargs", {})
        positions = input_dict.get("positions")
        padding_mask = input_dict.get("padding_mask", None)
        if positions is not None:
            input_dict["attention_metadata"] = self._get_attention_metadata(
                positions=positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
            )

        special_tokens = input_dict.pop("special_tokens", None)
        if self.vision_encoder is not None:
            self._prepare_vision_inputs(input_dict, special_tokens=special_tokens)

        input_shardings = {
            **decoder_input_sharding(),
            **multimodal_input_sharding(),
        }
        if "vision_bank_indices_T" in input_dict:
            input_shardings["vision_bank_indices_T"] = token_id_placement()
        input_shardings.update(
            loss_kwarg_sharding(loss_kwargs, input_shardings["labels"])
        )
        input_dict.update(loss_kwargs)
        if parallelism_context.cp_enabled:
            input_dict = self._cp_shard(
                input_dict,
                input_shardings=input_shardings,
                parallelism_context=parallelism_context,
                parallelism=parallelism,
            )
        input_dict = annotate_input_spmd_types(
            parallelism_context, input_dict, input_shardings
        )

        loss_kwargs = {name: input_dict.pop(name) for name in loss_kwargs}
        inputs = input_dict.pop("input")
        labels = input_dict.pop("labels")
        input_dict["aux_loss_denominators"] = global_routing_token_counts
        return inputs, labels, input_dict, loss_kwargs

    def _prepare_vision_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        special_tokens: dict[str, int] | None,
    ) -> None:
        """Add the first stage's vision inputs, so its forward has no branches.

        A microbatch without images encodes one zero-patch dummy item, so every
        rank runs the encoder (its FSDP collectives, zero gradients).
        ``vision_bank_indices_T`` maps each image placeholder token to its row
        of the packed encoder output; no token reads the dummy's row. The
        placeholder runs are checked against grid_thw on the device, without a
        host sync.
        """
        tokens_T = input_dict["input"]
        grid_thw = input_dict.get("grid_thw")
        if (input_dict.get("pixel_values") is None) != (grid_thw is None):
            raise ValueError(
                "pixel_values and grid_thw must either both be provided or "
                "both be omitted."
            )
        kernel_h, kernel_w = self.vision_encoder.merge_kernel_size
        if grid_thw is None:
            (
                input_dict["pixel_values"],
                input_dict["grid_thw"],
            ) = build_dummy_vision_inputs(
                patch_dim=self.vision_encoder.patch_embed.in_features,
                grid_thw=(1, kernel_h, kernel_w),
                device=tokens_T.device,
            )
            # The dummy item has no placeholder tokens.
            num_vision_tokens_N = tokens_T.new_zeros(0)
        elif special_tokens is None or "image_id" not in special_tokens:
            raise ValueError(
                "pixel_values require special_tokens with an 'image_id' entry."
            )
        else:
            # MoonViT collapses time and merges spatially: (h/kh)*(w/kw) per item.
            num_vision_tokens_N = (grid_thw[:, 1] // kernel_h) * (
                grid_thw[:, 2] // kernel_w
            )
        if special_tokens is None:
            input_dict["vision_bank_indices_T"] = torch.full_like(tokens_T, -1)
            return
        image_id = special_tokens["image_id"]
        vision_bank_indices_T = build_vision_bank_indices(
            tokens_T, placeholder_id=image_id
        )
        is_vision_T = vision_bank_indices_T >= 0
        # TODO: torch._assert_async is private; switch to a public
        # device-side assert once PyTorch has one.
        torch._assert_async(
            is_vision_T.sum() == num_vision_tokens_N.sum(),
            "Multimodal misalignment: the number of image placeholder tokens "
            "differs from the number of vision tokens in grid_thw.",
        )
        # Each contiguous placeholder run must hold exactly one item's tokens, in
        # order: a placeholder's run index equals the item its bank row is in.
        run_start_T = is_vision_T.clone()
        run_start_T[1:] &= ~is_vision_T[:-1]
        run_T = torch.cumsum(run_start_T, dim=0) - 1
        item_T = torch.searchsorted(
            torch.cumsum(num_vision_tokens_N, dim=0),
            vision_bank_indices_T,
            right=True,
        )
        torch._assert_async(
            torch.where(is_vision_T, item_T == run_T, True).all(),
            "Multimodal misalignment: an image placeholder run's length "
            "differs from its image's number of vision tokens in grid_thw.",
        )
        input_dict["vision_bank_indices_T"] = vision_bank_indices_T

    def _prepare_multimodal_embeds(
        self,
        tokens: torch.Tensor,
        *,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        vision_bank_indices_T: torch.Tensor,
    ) -> torch.Tensor:
        embeddings_TD = self.tok_embeddings(tokens)
        # The vision gather writes arbitrary positions, so every TP rank
        # needs the full sequence.
        embeddings_TD = maybe_gather_tp_input(self.tok_embeddings, embeddings_TD)
        pixel_values = pixel_values.to(self.vision_encoder.patch_embed.weight.dtype)
        vision_embeds = self.vision_encoder(pixel_values, grid_thw=grid_thw)
        # The encoder output is TP- and CP-invariant; the decoder consumes it in
        # TP-sharded computation on CP-sharded tokens, so its gradient is summed
        # across both. Converting TP first reduces CP first in backward.
        vision_embeds = invariant_to_replicate(vision_embeds, MeshAxisName.TP)
        vision_embeds = invariant_to_replicate(vision_embeds, MeshAxisName.CP)
        return gather_vision_embeds(
            embeddings_TD,
            vision_bank_VD=vision_embeds,
            vision_bank_indices_T=vision_bank_indices_T,
        )

    def forward(  # pyrefly: ignore[bad-param-name-override, bad-override]
        self,
        tokens: torch.Tensor,
        block_residual_TND: torch.Tensor | None = None,
        *,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        grid_thw_videos: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        padding_mask: torch.Tensor | None = None,
        vision_bank_indices_T: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if pixel_values_videos is not None or grid_thw_videos is not None:
            raise NotImplementedError("Kimi K3 v1 supports images but not videos.")

        if self.tok_embeddings is not None:
            if (
                pixel_values is None
                or grid_thw is None
                or vision_bank_indices_T is None
            ):
                raise ValueError(
                    "The first stage needs pixel_values, grid_thw, and "
                    "vision_bank_indices_T; preprocess_inputs adds them."
                )
            with spmd_local_context("dp"):
                h_TD = self._prepare_multimodal_embeds(
                    tokens,
                    pixel_values=pixel_values,
                    grid_thw=grid_thw,
                    vision_bank_indices_T=vision_bank_indices_T,
                )
            if spmd.is_type_checking():
                spmd.assert_type(
                    h_TD,
                    spmd.SpmdType(
                        {
                            MeshAxisName.DP: spmd.V,
                            MeshAxisName.CP: spmd.V,
                            MeshAxisName.TP: spmd.R,
                        },
                        partition_spec=spmd.PartitionSpec(
                            (MeshAxisName.DP, MeshAxisName.CP), None
                        ),
                    ),
                )
            h_TD = replicate_to_residual(h_TD)
        else:
            h_TD = tokens

        return self.forward_embeddings(
            h_TD,
            positions,
            attention_metadata,
            block_residual_TND=block_residual_TND,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )
