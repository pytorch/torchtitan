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
from torchtitan.rl.rollout.rollout_group_store import RolloutGroupRef
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.types import RolloutGroup, RolloutGroupMetadata
from torchtitan.rl.transport.torch_transport_rdma import RDMAProbe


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
        dump_dir: str,
        worker_rank: int,
        vision_processor_config: VisionProcessor.Config | None = None,
    ) -> None:
        await self._worker.setup_async(
            tokenizer_config=tokenizer_config,
            renderer_config=renderer_config,
            hf_assets_path=hf_assets_path,
            dump_dir=dump_dir,
            worker_rank=worker_rank,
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
    ) -> tuple[RolloutGroupMetadata, RolloutGroupRef | None]:
        """Returns the scored group's metadata, with its rollout metrics
        (`run_and_record_group`), and for a training group its ref (`keep_group`)."""
        # The worker's time in the call. The controller's `rollout_group` span times the whole
        # call, so the difference is the hop's transfer, serialization and dispatch time.
        with sl.log_trace_span("run_group"):
            group = await self._worker.run_and_record_group(
                generate_fn=generate_fn,
                release_session_fn=release_session_fn,
                sample=sample,
                group_id=group_id,
                group_size=group_size,
                sampling=sampling,
                is_validation=is_validation,
            )
            return self._worker.keep_group(group, is_validation=is_validation)

    @concurrent_endpoint
    async def get_rollouts(
        self, *, groups: list[tuple[int, tuple[int, ...]]]
    ) -> list[RolloutGroup]:
        with sl.log_trace_span("get_rollouts"):
            return self._worker.get_rollouts(groups)

    @concurrent_endpoint
    async def release_groups(self, group_ids: list[int]) -> None:
        self._worker.release_groups(group_ids)

    @concurrent_endpoint
    async def close(self) -> None:
        self._worker.close()

    @concurrent_endpoint
    async def make_rdma_probe(self) -> RDMAProbe:
        return self._worker.make_rdma_probe()

    @concurrent_endpoint
    async def sync_log_step(self, step: int) -> None:
        sl.set_step(step)
