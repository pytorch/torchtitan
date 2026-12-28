# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer 1.5: the Muse Glimmer multimodal model plus video.

Shape suffixes: T tokens, D model dim, N packed patches, P patch dim, I visual
items (images or videos), M merged encoder tokens, O encoder output dim, V
vision bank rows.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast, Literal

import spmd_types as spmd
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import MeshAxisName, ParallelismContext
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    invariant_to_replicate,
    spmd_dense_sp_enabled,
    spmd_local_context,
)
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import AttentionMetadataMap
from torchtitan.models.common.decoder_sharding import (
    decoder_input_sharding,
    loss_kwarg_sharding,
)
from torchtitan.models.common.multimodal import (
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    build_vision_bank_indices,
    gather_vision_embeds,
)
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding
from torchtitan.models.muse_glimmer.model import MuseGlimmerMultimodalModel
from torchtitan.models.muse_glimmer.sharding import vision_bank_indices_placement


def _num_vision_bank_rows(
    grids: Sequence[Sequence[int]], *, merge: int, pool: int
) -> int:
    """LLM tokens of the packed items with patch grids ``grids`` (``[t, h, w]`` each)."""
    return sum(t * h * w for t, h, w in grids) // (merge * pool) ** 2


def _pool_merged_video_tokens(
    video_MO: torch.Tensor,
    video_grids: Sequence[Sequence[int]],
    *,
    merge: int,
    pool: int,
) -> torch.Tensor:
    """Average-pool video features over ``pool x pool`` patch blocks, as Glimmer 1.5
    does between the encoder's ``ln_post`` and its pixel shuffle.

    The encoder output is already shuffled: each merged token concatenates one
    ``merge x merge`` patch block. Averaging its chunks (and, when pool > merge,
    those of the neighboring merged tokens in the same ``pool x pool`` block)
    gives the pooled patch; shuffling the pooled grid again gives the same result
    as pooling before the shuffle.

    Example, one frame pair of 8x8 patches (D = latent dim, merge 2):

        pool 2: 4x4 merged tokens of 4D -> 4x4 pooled patches of D -> 2x2 tokens of 4D
        pool 4: 4x4 merged tokens of 4D -> 2x2 pooled patches of D -> 1 token of 4D
    """
    assert pool % merge == 0, (pool, merge)
    latent_dim = video_MO.shape[-1] // merge**2
    neighbors = pool // merge
    pooled: list[torch.Tensor] = []
    offset = 0
    for temporal, grid_h, grid_w in video_grids:
        pooled_h, pooled_w = grid_h // pool, grid_w // pool
        num_merged = temporal * (grid_h // merge) * (grid_w // merge)
        pooled_patches = (
            video_MO[offset : offset + num_merged]
            .view(
                temporal,
                pooled_h,
                neighbors,
                pooled_w,
                neighbors,
                latent_dim,
                merge * merge,
            )
            .mean(dim=(2, 4, 6))
        )
        pooled.append(
            pooled_patches.view(
                temporal,
                pooled_h // merge,
                merge,
                pooled_w // merge,
                merge,
                latent_dim,
            )
            .permute(0, 1, 3, 5, 2, 4)
            .reshape(-1, latent_dim * merge * merge)
        )
        offset += num_merged
    return pooled[0] if len(pooled) == 1 else torch.cat(pooled)


class MuseGlimmer15MultimodalModel(MuseGlimmerMultimodalModel):
    """Muse Glimmer 1.5: the Muse Glimmer multimodal model with video.

    Images and videos share one packed encoder forward; video features are then
    average-pooled over ``video_pool_size x video_pool_size`` patch blocks
    (``_pool_merged_video_tokens``). Images and videos fill separate banks, each
    with its own bank indices built before CP.

    TODO: the bank-index, sharding, pack and split plumbing below repeats Muse
    Glimmer's and Muse Spark's; share it across the three models.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MuseGlimmerMultimodalModel.Config):
        # Video LLM tokens per frame pair are the merged tokens divided by this
        # ratio (a 2x2 or 4x4 average pool before the pixel shuffle). Glimmer 1.5
        # was trained with both; the release config uses 4. Must match the video
        # processor's ``MuseGlimmerVideoResize.Config.compression_ratio``.
        video_compression_ratio: Literal[4, 16] = 4

        def __post_init__(self) -> None:
            super(MuseGlimmer15MultimodalModel.Config, self).__post_init__()
            if self.video_compression_ratio not in (4, 16):
                raise ValueError(
                    "video_compression_ratio must be 4 or 16, got "
                    f"{self.video_compression_ratio}"
                )
            if self.video_pool_size % self.vision_encoder.downsample_factor:
                raise ValueError(
                    f"video pool size {self.video_pool_size} must be a multiple of "
                    "the vision encoder's downsample_factor "
                    f"{self.vision_encoder.downsample_factor}"
                )

        @property
        def video_pool_size(self) -> int:
            return math.isqrt(self.video_compression_ratio)

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            from torchtitan.models.common.flops import active_parameter_flops_per_token

            model = cast(MuseGlimmer15MultimodalModel, model)
            vision_outputs = (
                model.vision_adapter,
                model.vision_projection,
                model.perception_emb_norm,
            )
            # Skip the parent's estimate, which counts unpooled video tokens.
            base_estimate = super(
                MuseGlimmerMultimodalModel.Config, self
            ).build_flops_estimator(
                model,
                seq_len=seq_len,
                excluded_submodules=(*vision_outputs, *excluded_submodules),
            )
            merge = self.vision_encoder.downsample_factor
            pool = self.video_pool_size
            # Pipeline stages other than the first drop the vision modules.
            vision_output_flops = sum(
                active_parameter_flops_per_token(module)
                for module in vision_outputs
                if module is not None
            )
            # Video tokens are pooled; the encoder's own count
            # (get_num_output_tokens) is not.
            return lambda input_dict: base_estimate(
                input_dict
            ) + vision_output_flops * sum(
                _num_vision_bank_rows(
                    input_dict[grid_name].tolist(), merge=merge, pool=item_pool
                )
                for grid_name, item_pool in (("grid_thw", 1), ("grid_thw_videos", pool))
                if input_dict.get(grid_name) is not None
            )

    def __init__(self, config: MuseGlimmer15MultimodalModel.Config) -> None:
        super().__init__(config)
        self.video_pool_size = config.video_pool_size
        self._checked_video_compression_ratio = False

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]:
        """Build first-stage image and video bank indices and masks, then shard
        the batch."""
        del kwargs
        loss_kwargs = input_dict.pop("loss_kwargs", {})
        special_tokens = input_dict.get("special_tokens")
        # Images and videos fill separate banks; each set of indices is relative
        # to its own bank.
        for pixels_name, grid_name, placeholder_key, bank_indices_name in (
            ("pixel_values", "grid_thw", "image_id", "image_vision_bank_indices_T"),
            (
                "pixel_values_videos",
                "grid_thw_videos",
                "video_id",
                "video_vision_bank_indices_T",
            ),
        ):
            if input_dict.get(pixels_name) is None:
                continue
            if input_dict.get(grid_name) is None:
                raise ValueError(
                    f"{pixels_name} were provided but {grid_name} was not provided."
                )
            if bank_indices_name in input_dict:
                continue
            if special_tokens is None or placeholder_key not in special_tokens:
                raise ValueError(
                    f"{pixels_name} were provided but special_tokens with a "
                    f"'{placeholder_key}' entry was not provided."
                )
            if self.tok_embeddings is not None:
                input_dict[bank_indices_name] = build_vision_bank_indices(
                    input_dict["input"],
                    placeholder_id=special_tokens[placeholder_key],
                )
                if (
                    pixels_name == "pixel_values_videos"
                    and not self._checked_video_compression_ratio
                ):
                    # The video processor and the model each set the compression
                    # ratio; a mismatch would otherwise silently gather the wrong
                    # bank rows. It is a static config error and the check syncs
                    # device to host, so only the first video microbatch runs it.
                    num_placeholders = int(
                        (input_dict["input"] == special_tokens[placeholder_key]).sum()
                    )
                    num_rows = _num_vision_bank_rows(
                        input_dict[grid_name].tolist(),
                        merge=self.vision_encoder.downsample_factor,
                        pool=self.video_pool_size,
                    )
                    if num_placeholders != num_rows:
                        raise ValueError(
                            f"{num_placeholders} video placeholder tokens but the video "
                            f"grids give {num_rows} LLM tokens at compression ratio "
                            f"{self.video_pool_size**2}; the video processor and model "
                            "compression ratios must match."
                        )
                    self._checked_video_compression_ratio = True
        input_dict.pop("special_tokens", None)

        positions = input_dict.get("positions", None)
        padding_mask = input_dict.pop("padding_mask", None)
        if positions is not None:
            input_dict["attention_metadata"] = self._get_attention_metadata(
                positions=positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
            )

        input_shardings = {
            **decoder_input_sharding(),
            **multimodal_input_sharding(),
        }
        bank_indices_placement = vision_bank_indices_placement(
            enable_sp=parallelism.enable_sequence_parallel
        )
        input_shardings["image_vision_bank_indices_T"] = bank_indices_placement
        input_shardings["video_vision_bank_indices_T"] = bank_indices_placement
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
        if parallelism.enable_sequence_parallel and parallelism_context.tp_enabled:
            for bank_indices_name in (
                "image_vision_bank_indices_T",
                "video_vision_bank_indices_T",
            ):
                if bank_indices_name in input_dict:
                    input_dict[bank_indices_name] = spmd.shard(
                        input_dict[bank_indices_name],
                        parallelism_context.get_dense_tp_mesh().get_group(),
                        src=spmd.I,
                        dst=spmd.S(0),
                    )
        input_dict = annotate_input_spmd_types(
            parallelism_context, input_dict, input_shardings
        )

        loss_kwargs = {name: input_dict.pop(name) for name in loss_kwargs}
        inputs = input_dict.pop("input")
        labels = input_dict.pop("labels")
        return inputs, labels, input_dict, loss_kwargs

    def _check_vision_grids(
        self,
        pixels_NP: torch.Tensor,
        grid_I3: torch.Tensor,
        *,
        is_video: bool,
    ) -> list[list[int]]:
        """Validate one modality's packed patches against its grids and return
        the grids on the host, so forward copies them from the device once."""
        grids = grid_I3.tolist()
        if not is_video and any(temporal != 1 for temporal, _, _ in grids):
            raise ValueError("Muse Glimmer image inputs require grid_thw[:, 0] == 1")
        if is_video:
            tile = self.vision_encoder.downsample_factor * self.video_pool_size
            if any(grid_h % tile or grid_w % tile for _, grid_h, grid_w in grids):
                raise ValueError(
                    f"Muse Glimmer video patch grids must be multiples of {tile} "
                    f"(merge x pool), got {grids}"
                )
        num_patches = sum(t * grid_h * grid_w for t, grid_h, grid_w in grids)
        if num_patches != pixels_NP.shape[0]:
            suffix = "_videos" if is_video else ""
            raise ValueError(
                f"grid_thw{suffix} describes {num_patches} patches, but "
                f"pixel_values{suffix} contains {pixels_NP.shape[0]}"
            )
        return grids

    def _vision_bank(self, merged_MO: torch.Tensor) -> torch.Tensor:
        """Adapter, projection and norm: merged encoder rows -> LLM-dim bank rows."""
        # The encoder output is CP-invariant; each CP rank consumes it for its own
        # token shard, so its gradient is summed across CP.
        vision_features_VD = self.vision_adapter(
            invariant_to_replicate(merged_MO, MeshAxisName.CP)
        )
        vision_bank_VD = self.perception_emb_norm(
            self.vision_projection(vision_features_VD)
        )
        if spmd_dense_sp_enabled():
            # Each rank selects vision rows for its own token shard.
            vision_bank_VD = invariant_to_replicate(vision_bank_VD, MeshAxisName.TP)
        return vision_bank_VD

    def get_vision_embeds(
        self,
        pixel_values: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode images; return packed embeddings with token counts.

        The vLLM generator calls this for image prompts
        (``torchtitan/rl/generator/vllm/multimodal_wrapper.py``).

        Args:
            pixel_values: Packed patches ``(total_num_patches, patch_dim)``.
            grid_thw: Patch grids ``(num_images, 3)`` for ``[t, h, w]``, ``t == 1``.

        Returns:
            vision_embeds: Packed image embeddings ``(total_tokens, dim)``.
            num_tokens_per_item: ``(num_images,)`` token count per image.
        """
        vision_embeds = self._vision_bank(
            self.vision_encoder(pixel_values, grid_thw=grid_thw)
        )
        num_tokens_per_item = (
            grid_thw.prod(-1) // self.vision_encoder.downsample_factor**2
        )
        return vision_embeds, num_tokens_per_item

    def _prepare_multimodal_embeds(
        self,
        h_TD: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None,
        grid_thw: torch.Tensor | None,
        image_vision_bank_indices_T: torch.Tensor | None,
        # Video arguments default to None (no videos) so this stays a valid
        # override of the image-only parent method.
        pixel_values_videos: torch.Tensor | None = None,
        grid_thw_videos: torch.Tensor | None = None,
        video_vision_bank_indices_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode images and videos in one packed forward and inject both banks
        on the embedding pipeline stage."""
        merge = self.vision_encoder.downsample_factor
        # (pixels, grid, host grid, bank indices, is_video) per present modality,
        # images first.
        vision_inputs: list[
            tuple[
                torch.Tensor, torch.Tensor, list[list[int]], torch.Tensor | None, bool
            ]
        ] = []
        video_grids: list[list[int]] | None = None
        for pixels_NP, grid_I3, indices_T, is_video in (
            (pixel_values, grid_thw, image_vision_bank_indices_T, False),
            (pixel_values_videos, grid_thw_videos, video_vision_bank_indices_T, True),
        ):
            if pixels_NP is None:
                continue
            assert grid_I3 is not None
            host_grids = self._check_vision_grids(pixels_NP, grid_I3, is_video=is_video)
            if is_video:
                video_grids = host_grids
            vision_inputs.append((pixels_NP, grid_I3, host_grids, indices_T, is_video))

        # All ranks enter the encoder once, even with no local media, so FSDP
        # collectives stay matched.
        is_dummy = not vision_inputs
        if is_dummy:
            pixels_NP, grid_I3 = build_dummy_vision_inputs(
                patch_dim=self.vision_encoder.conv1_linear.in_features,
                grid_thw=(1, merge, merge),
                device=h_TD.device,
            )
        else:
            patches, grids, _, _, _ = zip(*vision_inputs)
            pixels_NP = patches[0] if len(patches) == 1 else torch.cat(patches)
            grid_I3 = grids[0] if len(grids) == 1 else torch.cat(grids)
        merged_MO = self.vision_encoder(pixels_NP, grid_thw=grid_I3)
        if video_grids is not None:
            assert pixel_values_videos is not None
            num_video_merged = pixel_values_videos.shape[0] // merge**2
            image_MO, video_MO = merged_MO.split(
                [merged_MO.shape[0] - num_video_merged, num_video_merged]
            )
            video_MO = _pool_merged_video_tokens(
                video_MO,
                video_grids,
                merge=merge,
                pool=self.video_pool_size,
            )
            merged_MO = (
                video_MO if pixel_values is None else torch.cat([image_MO, video_MO])
            )

        vision_bank_VD = self._vision_bank(merged_MO)
        if is_dummy:
            return add_zero_vision_dependency(h_TD, vision_bank_VD)

        # Bank sizes come from the unsharded grids; indices stay relative to each
        # modality's bank.
        bank_sizes = [
            _num_vision_bank_rows(
                host_grids, merge=merge, pool=self.video_pool_size if is_video else 1
            )
            for _, _, host_grids, _, is_video in vision_inputs
        ]
        for bank_VD, (_, _, _, indices_T, is_video) in zip(
            vision_bank_VD.split(bank_sizes), vision_inputs, strict=True
        ):
            if indices_T is None:
                modality = "video" if is_video else "image"
                raise ValueError(f"bank indices are required for {modality} inputs")
            h_TD = gather_vision_embeds(
                h_TD, vision_bank_VD=bank_VD, vision_bank_indices_T=indices_T
            )
        return h_TD

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        grid_thw_videos: torch.Tensor | None = None,
        image_vision_bank_indices_T: torch.Tensor | None = None,
        video_vision_bank_indices_T: torch.Tensor | None = None,
    ):
        # Embedding stage: embed tokens (the scaleless norm is bundled inside
        # tok_embeddings) and inject vision features before the decoder layers.
        # On non-embedding pipeline stages tok_embeddings is None and the input
        # is already hidden states, so injection is skipped there.
        if self.tok_embeddings is not None:
            h_TD = self.tok_embeddings(tokens)
            tensor_logger.log_fwd(self.tok_embeddings, output=h_TD)
            with spmd_local_context("dp"):
                h_TD = self._prepare_multimodal_embeds(
                    h_TD,
                    pixel_values=pixel_values,
                    grid_thw=grid_thw,
                    pixel_values_videos=pixel_values_videos,
                    grid_thw_videos=grid_thw_videos,
                    image_vision_bank_indices_T=image_vision_bank_indices_T,
                    video_vision_bank_indices_T=video_vision_bank_indices_T,
                )
        else:
            h_TD = tokens
        return self.forward_embeddings(
            h_TD,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )


__all__ = ["MuseGlimmer15MultimodalModel"]
