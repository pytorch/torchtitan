# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared data-pipeline types."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import grain.python as grain
import torch

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.tokenizer import BaseTokenizer


class TrainingMicrobatch(ABC):
    """A data-parallel-rank-local input to one training forward/backward.

    ``loss_token_counts`` is scalar for one objective and has one entry per
    objective for MTP. ``routing_token_counts`` has one entry per routing depth.
    Both are local counts; the standard trainer accumulates and reduces them.
    """

    __slots__ = ()

    labels: torch.Tensor
    loss_token_counts: torch.Tensor
    routing_token_counts: torch.Tensor

    @abstractmethod
    def as_input_dict(self) -> dict[str, Any]:
        """Return the model-facing representation used by ``preprocess_inputs``."""
        ...

    def to_input_dict(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> dict[str, Any]:
        """Return model inputs with top-level and ``loss_kwargs`` tensors moved to ``device``."""

        def to_device(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.to(device, non_blocking=non_blocking)
            return value

        input_dict = {
            key: to_device(value) for key, value in self.as_input_dict().items()
        }
        if "loss_kwargs" in input_dict:
            input_dict["loss_kwargs"] = {
                key: to_device(value)
                for key, value in input_dict["loss_kwargs"].items()
            }
        return input_dict


@dataclass(kw_only=True, slots=True)
class TokenizedTrainingMicrobatch(TrainingMicrobatch):
    """One fixed-size, data-parallel-rank-local token microbatch.

    Each data-parallel rank receives a distinct instance. A training step may
    consume one or more of these through gradient accumulation and pipeline
    parallel microbatching.
    """

    input: torch.Tensor
    labels: torch.Tensor
    positions: torch.Tensor
    padding_mask: torch.Tensor
    loss_token_counts: torch.Tensor
    routing_token_counts: torch.Tensor
    model_kwargs: dict[str, Any] = field(default_factory=dict)

    def as_input_dict(self) -> dict[str, Any]:
        """Return the model-facing representation used by ``preprocess_inputs``."""
        return {
            "input": self.input,
            "labels": self.labels,
            "positions": self.positions,
            "padding_mask": self.padding_mask,
            **self.model_kwargs,
        }


@dataclass(frozen=True, kw_only=True, slots=True)
class DatasetBuildContext:
    """Runtime values shared while building the data pipeline."""

    tokenizer: BaseTokenizer
    max_context_length: int
    num_tokens_per_microbatch: int
    read_options: grain.ReadOptions
    max_num_documents: int | None = None
    num_mtp_layers: int = 0
    per_sample_pad_multiple: int = 1
    vision_processor: VisionProcessor | None = None
    """The model's image and video preprocessing. None: no image or video
    inputs."""
    build_mrope_positions: bool = False
    """Whether to build 3D M-RoPE positions for image and video tokens: the model's
    `MultimodalModel.Config.uses_mrope_positions`."""


@dataclass(frozen=True, kw_only=True, slots=True)
class DatasetIterationPolicy:
    """Controls dataset order, repetition, and data-parallel ownership."""

    seed: int
    shuffle: bool
    repeat: bool
    dp_rank: int
    dp_world_size: int
    streaming_shuffle_buffer_size: int
    map_dataset_dp_sharding: Literal["contiguous", "strided"] = "contiguous"

    def __post_init__(self) -> None:
        if self.dp_world_size < 1 or not 0 <= self.dp_rank < self.dp_world_size:
            raise ValueError(
                f"dp_rank={self.dp_rank} must be within [0, dp_world_size={self.dp_world_size})"
            )
        if self.map_dataset_dp_sharding not in ("contiguous", "strided"):
            raise ValueError(
                "map_dataset_dp_sharding must be 'contiguous' or 'strided', "
                f"got {self.map_dataset_dp_sharding!r}"
            )
