# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Grain-backed TorchTitan dataloader."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import grain.python as grain
from grain import experimental as grain_experimental
from torch.distributed.checkpoint.stateful import Stateful
from torchtitan.components.data.balancing import (
    MicrobatchBalancer,
    MicrobatchBalancingIterDataset,
)
from torchtitan.components.data.collators import Collator, TextCollator
from torchtitan.components.data.dataset import DatasetConfig

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.data.packing import ConcatThenSplitPackingConfig
from torchtitan.components.data.types import (
    DatasetBuildContext,
    DatasetIterationPolicy,
    TrainingMicrobatch,
)
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.config import Configurable


# NOTE: This class deliberately inherits from `Exception` and not `StopIteration`.
# According to PEP 479, raising a `StopIteration` or its subclass from within a
# generator will wrap it in a `RuntimeError`. Since this exception is designed
# to be raised from a generator-based dataloader and caught by the training loop,
# inheriting from `StopIteration` would make it uncatchable and would crash the
# program.
# See: https://peps.python.org/pep-0479/
class DataloaderExhaustedError(Exception):
    """An exception that indicates dataloader exhaustion."""

    pass


class BaseDataLoader(Stateful, ABC, Configurable):
    """Enforces the `Stateful`, `state_dict()`, and `load_state_dict()` contract."""

    max_num_documents: int | None = None

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        max_num_documents: int | None = None
        """Maximum non-padding document segments in one local token microbatch."""
        num_mtp_layers: int = 0
        """Model-derived MTP depth used while preparing token counts."""

        def __post_init__(self) -> None:
            if self.num_mtp_layers < 0:
                raise ValueError("num_mtp_layers must be non-negative")
            if self.max_num_documents is not None and self.max_num_documents <= 0:
                raise ValueError("max_num_documents must be positive")

    @abstractmethod
    def __iter__(self) -> Iterator[TrainingMicrobatch]:
        ...

    def close(self) -> None:
        pass


# GrainDataLoader state version -> the map-dataset sharding it was saved with.
# Version 1 predates strided sharding, so it is contiguous. Version 2 is retired;
# do not reuse it.
_STATE_VERSION_SHARDING = {1: "contiguous", 3: "strided"}


class GrainDataLoader(BaseDataLoader):
    """Batches and checkpoints one composed Grain dataset graph."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset: DatasetConfig
        per_sample_pad_multiple: int = 1
        """Pad each emitted document segment to this multiple after shifting labels
        and splitting. 1 leaves lengths unchanged; larger values require
        document-aware packing."""
        collator: Collator.Config = field(default_factory=TextCollator.Config)
        seed: int = 42
        shuffle: bool = True
        repeat: bool = True
        map_dataset_dp_sharding: Literal["contiguous", "strided"] = "contiguous"
        """Indexed row ownership after global ordering; strided rejects streams."""
        streaming_shuffle_buffer_size: int = 1_000
        """Streaming rows retained per rank for approximate shuffling."""
        read_options: grain.ReadOptions = field(default_factory=grain.ReadOptions)
        """Concurrent indexed reads used when a `MapDataset` becomes an `IterDataset`."""
        num_prefetch_microbatches: int = 2
        """Collated microbatches queued per rank for trainer consumption."""
        balancer: MicrobatchBalancer.Config | None = None
        """Reorder each window of collated microbatches so that data-parallel
        ranks run similar-cost microbatches in the same step, e.g.
        ``LocalBalancer.Config()``. None keeps the packed order."""

        def __post_init__(self) -> None:
            BaseDataLoader.Config.__post_init__(self)
            if self.map_dataset_dp_sharding not in ("contiguous", "strided"):
                raise ValueError(
                    "map_dataset_dp_sharding must be 'contiguous' or 'strided', "
                    f"got {self.map_dataset_dp_sharding!r}"
                )
            if self.map_dataset_dp_sharding == "strided" and self.balancer is not None:
                # Balancing reorders microbatches across steps, so a step no
                # longer reads the fixed global rows strided ownership assigns.
                raise ValueError(
                    "map_dataset_dp_sharding='strided' does not support a balancer"
                )
            if self.per_sample_pad_multiple < 1:
                raise ValueError("per_sample_pad_multiple must be positive")
            if self.per_sample_pad_multiple == 1:
                return
            if self.max_num_documents is None:
                raise ValueError(
                    "per_sample_pad_multiple requires max_num_documents so documents "
                    "are emitted as separate segments."
                )
            if not isinstance(self.dataset, ConcatThenSplitPackingConfig):
                raise ValueError(
                    "per_sample_pad_multiple requires ConcatThenSplitPackingConfig."
                )

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        max_context_length: int,
        num_tokens_per_microbatch: int,
        vision_processor: VisionProcessor | None = None,
        build_mrope_positions: bool = False,
        dp_ranks: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        # Validate the run policy.
        # TODO(data-finite-dp): Support finite distributed datasets with a global
        # remainder policy. Simple map datasets can truncate or pad before DP
        # sharding; filtered, mixed, packed, and streaming datasets need coordinated
        # exhaustion so every rank runs the same number of steps.
        if dp_world_size > 1 and not config.repeat:
            raise ValueError(
                "repeat=False with data parallelism can exhaust ranks at different "
                "steps and hang collectives; use repeat=True with a trainer-"
                "controlled step count"
            )
        self._dp_world_size = dp_world_size
        self._map_dataset_dp_sharding = config.map_dataset_dp_sharding
        self._rank_id = f"dp_rank_{dp_rank}"
        self.max_num_documents = config.max_num_documents

        # Build the dataset graph and collator.
        read_options = config.read_options
        context = DatasetBuildContext(
            tokenizer=tokenizer,
            max_context_length=max_context_length,
            num_tokens_per_microbatch=num_tokens_per_microbatch,
            read_options=read_options,
            max_num_documents=config.max_num_documents,
            num_mtp_layers=config.num_mtp_layers,
            per_sample_pad_multiple=config.per_sample_pad_multiple,
            vision_processor=vision_processor,
            build_mrope_positions=build_mrope_positions,
        )
        dataset_iteration_policy = DatasetIterationPolicy(
            seed=config.seed,
            shuffle=config.shuffle,
            repeat=config.repeat,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            streaming_shuffle_buffer_size=config.streaming_shuffle_buffer_size,
            map_dataset_dp_sharding=config.map_dataset_dp_sharding,
        )

        dataset = config.dataset.build(
            context=context,
            dataset_iteration_policy=dataset_iteration_policy,
        )
        collator = config.collator.build(context=context)

        # TODO(data-multiprocessing): CPU-heavy processing should use multiple
        # processes rather than only threads. Grain can divide map-style data among
        # workers, but packing and mixing map data with a stream produce an iterable
        # before the loader sees it. Investigate an earlier boundary where one
        # shared worker pool processes samples, instead of creating a pool per
        # dataset or packing per worker.
        if config.map_dataset_dp_sharding == "strided" and not isinstance(
            dataset, grain.MapDataset
        ):
            # Packing (or any iterable stage) changes how many rows a microbatch
            # takes, so steps would read different global rows at each DP degree.
            raise ValueError(
                "map_dataset_dp_sharding='strided' requires an indexed dataset "
                "with no packing"
            )
        if isinstance(dataset, grain.MapDataset):
            dataset = dataset.to_iter_dataset(read_options=read_options)

        # Group and collate samples into training microbatches. ``batch`` and
        # ``batch_fn`` are names from Grain's API.
        dataset = dataset.batch(
            collator.num_rows_per_microbatch(),
            drop_remainder=config.repeat,
            batch_fn=collator,
        )

        self._balancer: MicrobatchBalancer | None = None
        if config.balancer is not None:
            # Built on every rank's main thread: balancers that communicate
            # create their process groups here.
            balancer = self._balancer = config.balancer.build(
                dp_rank=dp_rank, dp_world_size=dp_world_size, dp_ranks=dp_ranks
            )
            dataset = MicrobatchBalancingIterDataset(dataset, balancer=balancer)

        # Queue completed microbatches while the trainer consumes the previous one.
        dataset = grain_experimental.ThreadPrefetchIterDataset(
            dataset, prefetch_buffer_size=config.num_prefetch_microbatches
        )
        self._iterator = iter(dataset)

    def __iter__(self) -> Iterator[TrainingMicrobatch]:
        return self._iterator

    def state_dict(self) -> dict[str, Any]:
        # The version records the map-dataset sharding (_STATE_VERSION_SHARDING).
        # A separate key would break resuming version-1 checkpoints: DCP plans
        # the load from this dict's keys.
        (version,) = (
            version
            for version, sharding in _STATE_VERSION_SHARDING.items()
            if sharding == self._map_dataset_dp_sharding
        )
        return {
            "version": version,
            "dp_world_size": self._dp_world_size,
            self._rank_id: self._iterator.get_state(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not state_dict:
            return
        version = state_dict["version"]
        checkpoint_sharding = _STATE_VERSION_SHARDING.get(version)
        if checkpoint_sharding is None:
            raise ValueError(
                f"unsupported GrainDataLoader state version {version}; supported "
                f"versions: {_STATE_VERSION_SHARDING}"
            )
        if state_dict["dp_world_size"] != self._dp_world_size:
            raise ValueError(
                "cannot resume after changing the effective data-parallel degree"
            )
        if checkpoint_sharding != self._map_dataset_dp_sharding:
            raise ValueError(
                "cannot resume after changing map-dataset sharding "
                f"from {checkpoint_sharding!r} to {self._map_dataset_dp_sharding!r}"
            )
        if self._rank_id not in state_dict:
            raise ValueError(
                f"checkpoint is missing dataloader state for {self._rank_id}"
            )
        try:
            self._iterator.set_state(state_dict[self._rank_id])
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._balancer is not None:
            self._balancer.close()  # unblock the prefetch thread first
        self._iterator.close()
