# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Multimodal collator for text and media datasets."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from torchtitan.components.data.collators import Collator
from torchtitan.components.data.padding import pack_microbatch_fields
from torchtitan.components.data.types import (
    DatasetBuildContext,
    TokenizedTrainingMicrobatch,
)
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.models.common.mtp import get_mtp_token_counts

from .mrope import get_mrope_positions


class MultiModalCollator(Collator):
    """Prepare text and optional image, video, or audio model inputs.

    Images and videos arrive resized and normalized by the sample processor
    (``VisionProcessor.resize_and_normalize`` /
    ``resize_and_normalize_video``); the collator patchifies them
    (``VisionProcessor.patchify``) and reads the processor's spatial merge size
    for M-RoPE positions.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Collator.Config):
        """Configure media collation.

        Audio transport is enabled only when ``waveform_pad_multiple`` and
        ``audio_input_channels`` are both set.
        """

        max_images_per_microbatch: int = 128
        waveform_pad_multiple: int | None = None
        audio_input_channels: int | None = None

        def __post_init__(self) -> None:
            if (self.waveform_pad_multiple is None) != (
                self.audio_input_channels is None
            ):
                raise ValueError(
                    "waveform_pad_multiple and audio_input_channels must be "
                    "provided together"
                )
            for name in ("waveform_pad_multiple", "audio_input_channels"):
                value = getattr(self, name)
                if value is not None and value <= 0:
                    raise ValueError(f"{name} must be positive")

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        self._num_tokens_per_microbatch = context.num_tokens_per_microbatch
        self._max_context_length = context.max_context_length
        self._num_mtp_layers = context.num_mtp_layers
        self.max_images_per_microbatch = config.max_images_per_microbatch
        self.vision_processor = context.vision_processor
        if (
            context.build_mrope_positions
            and self.vision_processor is not None
            and self.vision_processor.config.patch_order != "block"
        ):
            # MRoPE position IDs are laid out in block order; a raster patch
            # order would desync them from the patch sequence.
            raise ValueError(
                "MRoPE requires patch_order='block', got "
                f"{self.vision_processor.config.patch_order!r}."
            )
        self.tokenizer = cast(MultiModalTokenizer, context.tokenizer)
        self.build_mrope_positions = context.build_mrope_positions
        self.waveform_pad_multiple = config.waveform_pad_multiple
        self.audio_input_channels = config.audio_input_channels

    def collate_images(
        self, all_images: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process image/video tensors into packed patches and grid dimensions.

        Args:
            all_images: Non-empty list of resized, normalized image/video tensors,
                each of shape (T, H, W, C)

        Returns:
            pixel_values: Packed patches (num_patches, patch_dim)
            grid_thw: Grid dimensions (num_images, 3) with [T, H_patches, W_patches]

        ``grid_thw.prod(-1)`` gives each item's length in the patch sequence.
        """
        # The sample processor needs the processor to produce the items.
        processor = self.vision_processor
        assert processor is not None
        # TODO: normalize here too, so the sample processor only decodes and
        # resizes and packing buffers hold uint8 images (4x fewer bytes than
        # float32). That needs VisionProcessor to expose resize and normalize as
        # separate steps.
        return processor.patchify_all(all_images)

    def collate_text(
        self,
        rows: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate whole samples and pad only the token-microbatch tail."""
        packed = pack_microbatch_fields(
            {
                "input_ids": [sample["input_ids"] for sample in rows],
                "labels": [sample["labels"] for sample in rows],
                "positions": [sample["positions"] for sample in rows],
                "padding_mask": [
                    (
                        sample["padding_mask"]
                        if "padding_mask" in sample
                        else torch.zeros(sample["input_ids"].shape[0], dtype=torch.bool)
                    )
                    for sample in rows
                ],
            },
            num_tokens=self._num_tokens_per_microbatch,
            max_context_length=self._max_context_length,
            # pyrefly: ignore [missing-attribute]
            fill_values={"input_ids": self.tokenizer.pad_id, "labels": IGNORE_INDEX},
            dtypes={"input_ids": torch.int64, "labels": torch.int64},
            pin_memory=False,
        )
        return (
            packed["input_ids"],
            packed["labels"],
            packed["positions"],
            packed["padding_mask"],
        )

    def collate_audio(
        self, all_waveforms: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Independently pad and concatenate audio clips.

        Returns concatenated samples, true clip lengths, and padded clip
        lengths. Prefix sums of the padded lengths delimit storage segments;
        each true length gives the valid sample count within its segment.
        """
        assert self.waveform_pad_multiple is not None
        assert self.audio_input_channels is not None

        padded_waveforms = []
        waveform_lengths = []
        waveform_padded_lengths = []
        for index, waveform in enumerate(all_waveforms):
            if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2:
                raise ValueError(f"waveform {index} must be a rank-2 tensor")
            if waveform.shape[0] == 0:
                raise ValueError(f"waveform {index} must be nonempty")
            if waveform.shape[1] != self.audio_input_channels:
                raise ValueError(
                    f"waveform {index} has {waveform.shape[1]} channels, expected "
                    f"{self.audio_input_channels}"
                )

            length = waveform.shape[0]
            padded_length = (
                (length + self.waveform_pad_multiple - 1)
                // self.waveform_pad_multiple
                * self.waveform_pad_multiple
            )
            padded_waveforms.append(
                torch.nn.functional.pad(waveform, (0, 0, 0, padded_length - length))
            )
            waveform_lengths.append(length)
            waveform_padded_lengths.append(padded_length)

        return (
            torch.cat(padded_waveforms),
            torch.tensor(waveform_lengths, dtype=torch.int64),
            torch.tensor(waveform_padded_lengths, dtype=torch.int64),
        )

    def _build_mrope_positions(
        self,
        tokens: torch.Tensor,
        grid_thw: torch.Tensor | None,
        grid_thw_videos: torch.Tensor | None,
        positions: torch.Tensor | None,
        *,
        image_token_id: int,
        video_token_id: int,
    ) -> torch.Tensor:
        """Build 3D (temporal, height, width) MRoPE position IDs per token.

        Finds each packed document's image and video placeholder runs and builds the
        document's positions with `get_mrope_positions`, which the RL generator and
        trainer use too. Runs here on CPU data workers, off the GPU path.

        Args:
            tokens: (num_tokens,) token IDs.
            grid_thw: (num_images, 3) image grid dims, or None.
            grid_thw_videos: (num_videos, 3) video grid dims, or None.
            positions: (num_tokens,) per-token positions; document
                boundaries are detected where positions reset.
            image_token_id: Placeholder token ID marking image positions.
            video_token_id: Placeholder token ID marking video positions.

        Returns:
            (num_tokens, 3) MRoPE position IDs.
        """
        # Transformers splits Qwen3.5 video grids into per-frame entries because
        # timestamps split its video tokens into matching modality runs. Our data
        # pipeline emits one contiguous placeholder run per video instead, so each
        # run must consume the original [T, H, W] grid as a single 3D region.

        num_tokens = tokens.shape[0]
        # With sample packing, a sample holds several documents, and each starts at
        # position 0. A decrease check misses 0 -> 0 boundaries after padding or a
        # single-token document.
        doc_starts = [0]
        if positions is not None:
            doc_starts += (torch.where(positions[1:] == 0)[0] + 1).tolist()
        doc_ends = doc_starts[1:] + [num_tokens]

        # Vision placeholder token indices in sequence order; each run consumes
        # the next grid of its modality and advances past that grid's tokens.
        vision_positions = torch.where(
            (tokens == image_token_id) | (tokens == video_token_id)
        )[0].tolist()
        image_grids = iter(grid_thw.tolist() if grid_thw is not None else [])
        video_grids = iter(
            grid_thw_videos.tolist() if grid_thw_videos is not None else []
        )

        # Called only for microbatches with images or videos, which the
        # processor produced.
        assert self.vision_processor is not None
        merge = self.vision_processor.config.spatial_merge_size
        mrope_positions = torch.empty(
            num_tokens, 3, dtype=tokens.dtype, device=tokens.device
        )
        pos_idx = 0
        num_vision_positions = len(vision_positions)
        for doc_start, doc_end in zip(doc_starts, doc_ends):
            vision_items = []
            while (
                pos_idx < num_vision_positions and vision_positions[pos_idx] < doc_end
            ):
                start = vision_positions[pos_idx]
                token_id = int(tokens[start].item())
                modality = "image" if token_id == image_token_id else "video"
                grid = next(image_grids if modality == "image" else video_grids, None)
                # A bare StopIteration here would end Grain's batch iterator, i.e. the
                # data, without an error.
                if grid is None:
                    raise ValueError(
                        f"The microbatch has more {modality} placeholder runs than "
                        f"{modality} grids, e.g. a raw {modality} placeholder token in "
                        "the text."
                    )
                t, h, w = grid
                grid_t, grid_h, grid_w = t, h // merge, w // merge
                length = grid_t * grid_h * grid_w
                if length <= 0:
                    raise ValueError(
                        f"Expected a positive number of {modality} placeholder tokens "
                        f"for grid {(t, h, w)}, got {length}."
                    )
                if start + length > doc_end or not bool(
                    (tokens[start : start + length] == token_id).all().item()
                ):
                    raise ValueError(
                        f"Expected {length} contiguous {modality} placeholder tokens "
                        f"at offset {start - doc_start} for grid {(t, h, w)}."
                    )
                vision_items.append((start - doc_start, (grid_t, grid_h, grid_w)))
                pos_idx += length
            mrope_positions[doc_start:doc_end] = get_mrope_positions(
                doc_end - doc_start, vision_items
            )
        return mrope_positions

    def __call__(self, rows: Sequence[dict[str, Any]]) -> TokenizedTrainingMicrobatch:
        """Collate rows into one multimodal training microbatch.

        Audio batches add ``waveforms``, ``waveform_lengths``, and
        ``waveform_padded_lengths`` to model kwargs. Non-audio batches do not.
        """
        rows = list(rows)
        all_waveforms = [
            waveform for sample in rows for waveform in sample.get("waveforms", [])
        ]
        audio_enabled = self.waveform_pad_multiple is not None
        if all_waveforms and not audio_enabled:
            raise ValueError("audio rows cannot be collated when audio is disabled")

        all_images = [
            image for sample in rows for image in sample.get("pixel_values", [])
        ]
        patches, grids = self.collate_images(all_images) if all_images else (None, None)
        all_videos = [
            video for sample in rows for video in sample.get("pixel_values_videos", [])
        ]
        video_patches, video_grids = (
            self.collate_images(all_videos) if all_videos else (None, None)
        )

        # Each image is one vision entry; each video is one per temporal patch.
        total_images = (len(grids) if grids is not None else 0) + (
            int(video_grids[:, 0].sum()) if video_grids is not None else 0
        )
        if total_images > self.max_images_per_microbatch:
            raise ValueError(
                f"multimodal microbatch has {total_images} vision entries, exceeding "
                f"max_images_per_microbatch={self.max_images_per_microbatch}"
            )

        # Pad text.
        input_ids, labels, positions, padding_mask = self.collate_text(rows)
        model_kwargs = {
            "pixel_values": patches,
            "grid_thw": grids,
            "pixel_values_videos": video_patches,
            "grid_thw_videos": video_grids,
            "special_tokens": {
                f"{name}_id": getattr(self.tokenizer, f"{name}_id")
                for name in self.tokenizer.TOKEN_FIELDS
            },
        }
        if all_waveforms:
            waveforms, waveform_lengths, waveform_padded_lengths = self.collate_audio(
                all_waveforms
            )
            model_kwargs.update(
                {
                    "waveforms": waveforms,
                    "waveform_lengths": waveform_lengths,
                    "waveform_padded_lengths": waveform_padded_lengths,
                }
            )

        # Build multimodal RoPE positions.
        if self.build_mrope_positions and (
            grids is not None or video_grids is not None
        ):
            special_tokens = cast(dict[str, int], model_kwargs["special_tokens"])
            model_kwargs["mrope_positions"] = self._build_mrope_positions(
                input_ids,
                grids,
                video_grids,
                positions,
                image_token_id=special_tokens["image_id"],
                video_token_id=special_tokens["video_id"],
            )

        loss_token_counts, routing_token_counts = get_mtp_token_counts(
            target_mask=labels != IGNORE_INDEX,
            positions=positions,
            padding_mask=padding_mask,
            num_mtp_layers=self._num_mtp_layers,
        )
        return TokenizedTrainingMicrobatch(
            input=input_ids,
            labels=labels,
            positions=positions,
            padding_mask=padding_mask,
            loss_token_counts=loss_token_counts,
            routing_token_counts=routing_token_counts,
            model_kwargs=model_kwargs,
        )
