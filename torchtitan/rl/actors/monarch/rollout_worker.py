# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from monarch.actor import concurrent_endpoint, current_rank

# TODO: load the `grain` and `datasets` packages only where they are used, to save ~450 MiB per rollout worker.
#   This import runs `torchtitan/components/data/__init__.py`, which loads both. The renderer and
#   `rl/rollout/data.py` import them too. First check that a worker doesn't need them.
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.renderer import RendererConfig

from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.monarch.rdma_object import MonarchRDMAObject
from torchtitan.rl.rollout.finished_group import finish_rollout_group
from torchtitan.rl.rollout.recorder import RolloutSampleEncoder, RolloutSampleRecorder
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.serialized_group import (
    serialize_rollout_group,
    SerializedRolloutGroup,
)
from torchtitan.rl.rollout.types import RolloutGroupMetadata


class RolloutWorkerActor(Actor):
    """Monarch adapter that owns a configurable standalone rollout worker."""

    def __init__(
        self,
        *,
        worker_config: BaseRolloutWorker.Config,
        worker_kwargs: dict[str, Any],
        num_threads: int,
        structured_logger_init_fn: functools.partial[None] | None,
    ) -> None:
        if structured_logger_init_fn is not None:
            structured_logger_init_fn(
                source="rl_rollout_worker", rank=current_rank().rank
            )
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=num_threads)
        )
        if worker_config.rdma_min_image_bytes is not None:
            worker_kwargs = {
                **worker_kwargs,
                "register_rdma_object": MonarchRDMAObject.register,
            }
        self._worker = worker_config.build(**worker_kwargs)

    @concurrent_endpoint
    async def setup_async(
        self,
        *,
        tokenizer_config: HuggingFaceTokenizer.Config,
        renderer_config: RendererConfig,
        hf_assets_path: str,
        rollout_recorder_config: RolloutSampleRecorder.Config,
        vision_processor_config: VisionProcessor.Config | None = None,
    ) -> None:
        self._encoder = RolloutSampleEncoder(rollout_recorder_config)
        await self._worker.setup_async(
            tokenizer_config=tokenizer_config,
            renderer_config=renderer_config,
            hf_assets_path=hf_assets_path,
            vision_processor_config=vision_processor_config,
        )

    @concurrent_endpoint
    async def run_group(
        self,
        *,
        generate_fn: Any,
        release_session_fn: Any,
        sample: object,
        group_id: int,
        group_size: int,
        sampling: Any,
        is_validation: bool,
    ) -> tuple[RolloutGroupMetadata, SerializedRolloutGroup]:
        """Returns the scored group, with its rollout metrics and recorder lines
        (`finish_rollout_group`), serialized (`serialize_rollout_group`): its metadata for the batcher and
        its bytes for the trainer."""
        # The worker's time in the call. The controller's `rollout_group` span times the whole
        # call, so the difference is the hop's transfer, serialization and dispatch time.
        with sl.log_trace_span("run_group"):
            group = await self._worker.run_group(
                generate_fn=generate_fn,
                release_session_fn=release_session_fn,
                sample=sample,
                group_id=group_id,
                group_size=group_size,
                sampling=sampling,
            )
            return serialize_rollout_group(
                finish_rollout_group(
                    group, is_validation=is_validation, encoder=self._encoder
                )
            )

    @concurrent_endpoint
    async def sync_log_step(self, step: int) -> None:
        sl.set_step(step)
