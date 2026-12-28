# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V4.1 Flash training model with explicit cross-layer state.

T: tokens, C: HC branches, D: model width, S: global KV tokens,
K: selected keys, P: candidate keys, L: Engram layers, Q: hash columns,
V: aligned visual tokens, M: image marker rows.
"""

from dataclasses import dataclass, field

import spmd_types as spmd
import torch
import torch_remat as remat

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    invariant_to_replicate,
    spmd_local_context,
)
from torchtitan.models.base.module import ModuleDict
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import token_id_placement
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.common.multimodal import (
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    build_vision_bank_indices,
    gather_vision_embeds,
    MultimodalModel,
    replicate_to_residual,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.row_sharded_embedding import (
    exclude_row_sharded_embeddings_from_fsdp,
    max_ids_per_owner,
    prepare_row_sharded_embedding,
)
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding
from torchtitan.models.deepseek_v4.mhc import HcPost

from .attention import CSA2InnerAttention, DeepSeekV41Attention, rms_norm
from .engram import Engram, EngramHash
from .mhc import HcCoefficients, initial_pre_mix, mix_branches
from .moe import ModalityMoE, update_image_expert_bias
from .state_dict_adapter import DeepSeekV41StateDictAdapter
from .vision import VisionEncoder


def _engram_token_mask(padding_mask_T, image_mask_T):
    """Positions that join Engram n-grams: text tokens that are not padding."""
    token_mask_T = None if image_mask_T is None else ~image_mask_T
    if padding_mask_T is not None:
        token_mask_T = (
            ~padding_mask_T if token_mask_T is None else token_mask_T & ~padding_mask_T
        )
    return token_mask_T


class DeepSeekV41TransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: DeepSeekV41Attention.Config  # pyrefly: ignore [bad-override]
        feed_forward: ModalityMoE.Config  # pyrefly: ignore [bad-override]
        attention_norm: RMSNorm.Config  # pyrefly: ignore [bad-override]
        ffn_norm: RMSNorm.Config  # pyrefly: ignore [bad-override]
        hc_attn: HcCoefficients.Config
        hc_ffn: HcCoefficients.Config
        hc_post: HcPost.Config
        engram: Engram.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        # pyrefly: ignore [bad-override]
        self.attention: DeepSeekV41Attention = config.attention.build()
        self.attention_norm: RMSNorm = config.attention_norm.build()
        self.ffn_norm: RMSNorm = config.ffn_norm.build()
        # pyrefly: ignore [bad-override]
        self.feed_forward: ModalityMoE = config.feed_forward.build()
        self.hc_attn: HcCoefficients = config.hc_attn.build()
        self.hc_ffn: HcCoefficients = config.hc_ffn.build()
        self.hc_post: HcPost = config.hc_post.build()
        self.engram = config.engram.build() if config.engram is not None else None

    def forward(
        self,
        x_TCD,
        pre_TC,
        global_k_SD,
        index_k_SD,
        indices_TK,
        scores_TK,
        candidates_TP,
        *,
        positions,
        attention_metadata=None,
        padding_mask=None,
        image_mask_T=None,
        engram_hashes_TQ=None,
        engram_token_mask_T=None,
        engram_routing=None,
        aux_loss_denominator=None,
        **attention_kwargs,
    ):
        if self.engram is not None:
            assert engram_hashes_TQ is not None
            x_TCD = self.engram(
                x_TCD,
                engram_hashes_TQ,
                token_mask_T=engram_token_mask_T,
                routing=engram_routing,
            )
        residual_TCD = x_TCD
        attn_pre_TC, post_TC, comb_TCC = self.hc_attn(x_TCD)
        attn_input_TD = rms_norm(self.attention_norm, mix_branches(x_TCD, pre_TC))
        (
            out_TD,
            global_k_SD,
            index_k_SD,
            indices_TK,
            scores_TK,
            candidates_TP,
        ) = self.attention(
            attn_input_TD,
            global_k_SD,
            index_k_SD,
            indices_TK,
            scores_TK,
            candidates_TP,
            positions=positions,
            attention_metadata=attention_metadata,
            aux_loss_denominator=aux_loss_denominator,
            padding_mask=padding_mask,
            **attention_kwargs,
        )
        remat.recompute_needs_tensor(out_TD)
        x_TCD = self.hc_post(out_TD, residual_TCD, post_TC, comb_TCC)
        residual_TCD = x_TCD
        pre_TC, post_TC, comb_TCC = self.hc_ffn(x_TCD)
        out_TD = self.feed_forward(
            rms_norm(self.ffn_norm, mix_branches(x_TCD, attn_pre_TC)),
            padding_mask_T=padding_mask,
            image_mask_T=image_mask_T,
            aux_loss_denominator=aux_loss_denominator,
        )
        remat.recompute_needs_tensor(out_TD)
        x_TCD = self.hc_post(out_TD, residual_TCD, post_TC, comb_TCC)
        return (
            x_TCD,
            pre_TC,
            global_k_SD,
            index_k_SD,
            indices_TK,
            scores_TK,
            candidates_TP,
        )


class DeepSeekV41Model(Decoder):
    """Teacher-forced training evaluates the complete causal encoder and decoder.

    Full layers replace the shared global pool. Reindex replaces selections;
    Reuse consumes both. Carried tensors keep autograd history, and are scoped to one forward/microbatch.
    """

    state_dict_adapter_cls = DeepSeekV41StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        # pyrefly: ignore [bad-override]
        layers: list[DeepSeekV41TransformerBlock.Config]
        hc_mult: int
        num_encoder_layers: int
        compress_ratios: tuple[int, ...]
        kv_source_layers: tuple[int, ...]
        index_source_layers: tuple[int, ...]
        engram_layer_ids: tuple[int, ...]
        engram_hash: EngramHash.Config
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "fused_binary_activation", "rope"]
            )
        )

        def __post_init__(self):
            super(DeepSeekV41Model.Config, self).__post_init__()
            if len(self.layers) != len(self.compress_ratios):
                raise ValueError("Each backbone layer requires a compression ratio.")
            if not set(self.kv_source_layers).issubset(self.index_source_layers):
                raise ValueError(
                    "Every Full layer must also produce index keys and selections."
                )
            if not 0 < self.num_encoder_layers < len(self.layers):
                raise ValueError("V4.1 requires both encoder and decoder layers.")
            latest_ratio = 0
            for layer_id, ratio in enumerate(self.compress_ratios):
                if layer_id in self.kv_source_layers:
                    latest_ratio = ratio
                if ratio and ratio != latest_ratio:
                    raise ValueError(
                        "Shared KV consumers must use their producer's compression ratio."
                    )

    def __init__(self, config: Config):
        super().__init__(config)
        self.config: DeepSeekV41Model.Config = config  # pyrefly: ignore [bad-override]
        # pyrefly: ignore [bad-override]
        self.layers: ModuleDict[DeepSeekV41TransformerBlock]
        self.engram_hash = config.engram_hash.build()

    def _apply_fsdp(self, *, parallelism_context, precision, parallelism):
        exclude_row_sharded_embeddings_from_fsdp(self)
        super()._apply_fsdp(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
        )

    @classmethod
    def _register_optimizer_hooks(cls, optimizers, model_parts, parallelism_context):
        from torchtitan.models.common.aux_loss import register_aux_loss_zero_hook
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)
        register_aux_loss_zero_hook(optimizers, model_parts, parallelism_context)

    def preprocess_inputs(
        self,
        input_dict,
        *,
        parallelism_context,
        parallelism,
        image_mask_T=None,
        **kwargs,
    ):
        from .sharding import engram_hash_placement

        with spmd.no_typecheck():
            extras = {
                "engram_hashes": self.engram_hash(
                    input_dict["input"],
                    input_dict["positions"],
                    token_mask_T=_engram_token_mask(
                        input_dict.get("padding_mask"), image_mask_T
                    ),
                )
            }
        inputs, labels, model_kwargs, loss_kwargs = super().preprocess_inputs(
            input_dict,
            parallelism_context=parallelism_context,
            parallelism=parallelism,
            **kwargs,
        )
        routings = self._engram_routings(extras["engram_hashes"])
        if routings is not None:
            model_kwargs["engram_routings"] = routings
        extras = annotate_input_spmd_types(
            parallelism_context, extras, {"engram_hashes": engram_hash_placement()}
        )
        model_kwargs.update(extras)
        return inputs, labels, model_kwargs, loss_kwargs

    def _engram_routings(self, engram_hashes_TLQ):
        """Route each Engram layer's hashes to the DP ranks owning its rows."""
        routings = []
        for index, layer_id in enumerate(self.config.engram_layer_ids):
            engram = self.layers[str(layer_id)].engram
            assert engram is not None
            table = engram.embed
            if table.row_mesh is None:
                return None
            with spmd.no_typecheck():
                hashes_TQ = engram_hashes_TLQ[:, index]
                routings.append(
                    prepare_row_sharded_embedding(
                        hashes_TQ,
                        num_embeddings=table.num_embeddings,
                        row_mesh=table.row_mesh,
                        # Packing pads every microbatch to the configured token
                        # count, so the bound agrees on all row owners.
                        max_ids_per_owner=max_ids_per_owner(
                            [
                                rows
                                for order in self.config.engram_hash.primes[index]
                                for rows in order
                            ],
                            num_embeddings=table.num_embeddings,
                            num_tokens=hashes_TQ.shape[0],
                            num_owners=table.row_mesh.size(),
                        ),
                    )
                )
        return tuple(routings)

    def forward(
        self,
        tokens,
        positions=None,
        attention_metadata=None,
        *,
        padding_mask=None,
        aux_loss_denominators=None,
        engram_hashes=None,
        engram_routings=None,
    ):
        return self._forward_backbone(
            self.tok_embeddings(tokens),
            tokens,
            positions=positions,
            attention_metadata=attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
            engram_hashes=engram_hashes,
            engram_routings=engram_routings,
            image_mask_T=None,
        )

    def _forward_backbone(
        self,
        hidden_TD,
        tokens,
        *,
        positions,
        attention_metadata,
        padding_mask,
        aux_loss_denominators,
        engram_hashes,
        engram_routings,
        image_mask_T,
    ):
        """Run the blocks on token embeddings; image positions skip Engram."""
        if positions is None:
            positions = torch.arange(tokens.size(0), device=tokens.device)
        token_mask_T = _engram_token_mask(padding_mask, image_mask_T)
        if engram_hashes is None:
            engram_hashes = self.engram_hash(
                tokens, positions, token_mask_T=token_mask_T
            )
        h_TCD = hidden_TD[:, None, :].expand(-1, self.config.hc_mult, -1)
        pre_mix = initial_pre_mix(h_TCD)
        # Empty shared state is replicated across TP, unlike the residual.
        with spmd.no_typecheck():
            global_k = hidden_TD.new_empty(0, self.config.layers[0].attention.head_dim)
            first_indexer = self.config.layers[
                self.config.kv_source_layers[0]
            ].attention.indexer
            assert first_indexer is not None
            index_k = hidden_TD.new_empty(0, first_indexer.head_dim)
            selected_indices = torch.empty(
                tokens.size(0), 0, dtype=torch.int32, device=tokens.device
            )
            selected_scores = hidden_TD.new_empty(
                tokens.size(0), 0, dtype=torch.float32
            )
        candidates = selected_indices
        if spmd.is_type_checking():
            from torchtitan.models.common.decoder_sharding import (
                replicated_activation_placement,
            )

            spmd.assert_type(
                (global_k, index_k, selected_indices, selected_scores, candidates),
                replicated_activation_placement(),
            )
        with spmd.no_typecheck():
            denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )
        metadata = (
            None
            if attention_metadata is None
            else attention_metadata.get(CSA2InnerAttention)
        )
        for layer_id, layer in self.layers.items():
            layer_routing = None
            if layer.engram is not None:
                assert engram_hashes is not None
                engram_index = self.config.engram_layer_ids.index(int(layer_id))
                layer_hashes_TQ = engram_hashes[:, engram_index]
                if engram_routings is not None:
                    layer_routing = engram_routings[engram_index]
            else:
                layer_hashes_TQ = None
            (
                h_TCD,
                pre_mix,
                global_k,
                index_k,
                selected_indices,
                selected_scores,
                candidates,
            ) = layer(
                h_TCD,
                pre_mix,
                global_k,
                index_k,
                selected_indices,
                selected_scores,
                candidates,
                positions=positions,
                attention_metadata=metadata,
                padding_mask=padding_mask,
                image_mask_T=image_mask_T,
                engram_hashes_TQ=layer_hashes_TQ,
                engram_token_mask_T=token_mask_T,
                engram_routing=layer_routing,
                aux_loss_denominator=denominator,
            )
        hidden_TD = maybe_gather_tp_input(
            self.norm, rms_norm(self.norm, mix_branches(h_TCD, pre_mix))
        )
        output = hidden_TD if self._skip_lm_head else self.lm_head(hidden_TD)
        return output


class DeepSeekV41MultimodalModel(DeepSeekV41Model, MultimodalModel):
    """V4.1 backbone with DeepSeek ViT, its aligner, and image marker rows.

    ``token_types`` labels each packed position: -1 text, 0 image start,
    1 aligned visual token, 2 row newline, 3 image end. Image positions get no
    Engram update and use the image expert biases for routing.

    TODO: no data pipeline produces ``token_types``, DeepSeek patches and
    ``grid_thw`` yet, so only tests and the HF parity script feed images.
    """

    multimodal_encoder_fqns = ("vision",)

    # MultimodalModel.Config comes first so its flops estimator excludes the
    # encoder before the V4.1 estimator counts the backbone.
    @dataclass(kw_only=True, slots=True)
    class Config(MultimodalModel.Config, DeepSeekV41Model.Config):
        vision: VisionEncoder.Config
        image_embeddings: VocabParallelEmbedding.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.vision = config.vision.build()
        self.image_embeddings = config.image_embeddings.build()

    @classmethod
    def _register_optimizer_hooks(cls, optimizers, model_parts, parallelism_context):
        super()._register_optimizer_hooks(optimizers, model_parts, parallelism_context)
        optimizers.register_step_pre_hook(
            lambda *args, **kwargs: update_image_expert_bias(
                model_parts, parallelism_context
            )
        )

    def preprocess_inputs(
        self, input_dict, *, parallelism_context, parallelism, **kwargs
    ):
        image_inputs = {
            name: input_dict.pop(name)
            for name in ("token_types", "pixel_values", "grid_thw")
            if name in input_dict
        }
        if "pixel_values" in image_inputs and not {
            "grid_thw",
            "token_types",
        }.issubset(image_inputs):
            raise ValueError("Images require grid_thw and token_types.")
        if "grid_thw" in image_inputs and "pixel_values" not in image_inputs:
            raise ValueError("grid_thw requires pixel_values.")
        image_mask_T = None
        if "token_types" in image_inputs:
            with spmd.no_typecheck():
                image_mask_T = image_inputs["token_types"] >= 0
        inputs, labels, model_kwargs, loss_kwargs = super().preprocess_inputs(
            input_dict,
            parallelism_context=parallelism_context,
            parallelism=parallelism,
            image_mask_T=image_mask_T,
            **kwargs,
        )
        layouts = {
            "token_types": token_id_placement(),
            **multimodal_input_sharding(),
        }
        model_kwargs.update(
            annotate_input_spmd_types(parallelism_context, image_inputs, layouts)
        )
        return inputs, labels, model_kwargs, loss_kwargs

    def _merge_images(self, hidden_TD, *, pixel_values, grid_thw, token_types):
        if pixel_values is None:
            if token_types is not None and not torch.compiler.is_compiling():
                torch._assert_async(
                    (token_types < 0).all(), "Image positions require pixel_values."
                )
            # Run the encoder on a dummy image so FSDP reduces its gradients on
            # ranks without images.
            pixel_values, _ = build_dummy_vision_inputs(
                patch_dim=self.vision.patch_embed.in_features,
                grid_thw=(1, 3, 3),
                device=hidden_TD.device,
            )
            features_VD = invariant_to_replicate(
                self.vision(pixel_values, grid_hw=((3, 3),)), MeshAxisName.TP
            )
            hidden_TD = add_zero_vision_dependency(hidden_TD, features_VD)
            # The marker table also needs a (zero) gradient for FSDP.
            with spmd.local():
                return hidden_TD + 0.0 * self.image_embeddings.weight.sum().to(
                    hidden_TD.dtype
                )
        if grid_thw is None or token_types is None:
            raise ValueError("Images require grid_thw and token_types.")
        # TODO: keep grid_thw on the host from the data side to avoid this sync.
        grids = grid_thw.tolist()
        if any(time != 1 or height <= 0 or width <= 0 for time, height, width in grids):
            raise ValueError("V4.1 vision expects positive image grids with time=1.")
        max_coordinate = self.vision.layers[0].attn.rope.cache.shape[0]
        if any(max(height, width) > max_coordinate for _, height, width in grids):
            raise ValueError(
                f"V4.1 vision supports image grids up to {max_coordinate} patches "
                "per side."
            )
        # The encoder output is TP-invariant, but the merged stream's gradient
        # is TP-partial.
        features_VD = invariant_to_replicate(
            self.vision(
                pixel_values,
                grid_hw=tuple((height, width) for _, height, width in grids),
            ),
            MeshAxisName.TP,
        )
        if not torch.compiler.is_compiling():
            torch._assert_async(
                (token_types == 1).sum() == features_VD.size(0),
                "Image patch placeholders must match the aligned visual token count.",
            )
        hidden_TD = gather_vision_embeds(
            hidden_TD,
            vision_bank_VD=features_VD,
            vision_bank_indices_T=build_vision_bank_indices(
                token_types, placeholder_id=1
            ),
        )
        # The marker table is TP-Replicate like the merged stream; FSDP sums
        # its TP-partial gradient.
        markers_MD = self.image_embeddings.weight.to(hidden_TD.dtype)
        for token_type, row in ((0, 0), (2, 1), (3, 2)):
            with spmd.local():
                merged_TD = torch.where(
                    (token_types == token_type)[:, None], markers_MD[row], hidden_TD
                )
            if spmd.is_type_checking():
                spmd.assert_type_like(merged_TD, hidden_TD)
            hidden_TD = merged_TD
        return hidden_TD

    def forward(
        self,
        tokens,
        positions=None,
        attention_metadata=None,
        *,
        padding_mask=None,
        aux_loss_denominators=None,
        engram_hashes=None,
        engram_routings=None,
        token_types=None,
        pixel_values=None,
        grid_thw=None,
    ):
        with spmd_local_context("dp"):
            # The image merge writes arbitrary positions, so every TP rank
            # needs the full sequence.
            hidden_TD = maybe_gather_tp_input(
                self.tok_embeddings, self.tok_embeddings(tokens)
            )
            hidden_TD = self._merge_images(
                hidden_TD,
                pixel_values=pixel_values,
                grid_thw=grid_thw,
                token_types=token_types,
            )
        return self._forward_backbone(
            replicate_to_residual(hidden_TD),
            tokens,
            positions=positions,
            attention_metadata=attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
            engram_hashes=engram_hashes,
            engram_routings=engram_routings,
            image_mask_T=None if token_types is None else token_types >= 0,
        )
