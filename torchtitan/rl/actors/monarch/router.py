# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Monarch actor adapter for the inter-generator router."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from monarch.actor import concurrent_endpoint, current_size

from torchtitan.rl.actors.monarch.actor import Actor
from torchtitan.rl.actors.system import GeneratorIncarnation, ServiceHandle
from torchtitan.rl.routing.inter_generator import GeneratorHealth, InterGeneratorRouter


class _InterGeneratorRouterActorEndpoints:
    def __init__(
        self,
        config: InterGeneratorRouter.Config,
        *,
        generators: Sequence[ServiceHandle],
    ) -> None:
        num_actors = math.prod(current_size().values())
        assert (
            num_actors == 1
        ), f"InterGeneratorRouter must be a singleton, but its mesh holds {num_actors} actors"
        super().__init__(config, generators=generators)

    @concurrent_endpoint
    async def reserve(self, request_id: str, *, routing_session_id: str | None) -> Any:
        # The reservation commits before any await, and Monarch starts one sender's concurrent endpoint calls in the
        # order sent (`concurrent_endpoint`'s docstring), so a release a turn sends after its reserve finds it.
        return super().reserve(request_id, routing_session_id=routing_session_id)

    @concurrent_endpoint
    async def release_reservation(self, request_id: str) -> None:
        super().release_reservation(request_id)

    @concurrent_endpoint
    async def mark_failed(self, request_id: str, *, error: BaseException) -> None:
        super().mark_failed(request_id, error=error)

    @concurrent_endpoint
    async def generator_health(self) -> list[GeneratorHealth]:
        return super().generator_health()

    @concurrent_endpoint
    async def has_reservations(self, generator: GeneratorIncarnation) -> bool:
        return super().has_reservations(generator)

    @concurrent_endpoint
    async def join_generator(
        self, generator: GeneratorIncarnation, *, handle: ServiceHandle
    ) -> None:
        await super().join_generator(generator, handle=handle)

    @concurrent_endpoint
    async def start_engine_loop(self) -> None:
        await super().start_engine_loop()

    @concurrent_endpoint
    async def sync_log_step(self, step: int) -> None:
        await super().sync_log_step(step)

    @concurrent_endpoint
    async def release_session(self, routing_session_id: str) -> None:
        await super().release_session(routing_session_id)

    @concurrent_endpoint
    async def release_groups(self, group_ids: list[int]) -> None:
        await super().release_groups(group_ids)

    @concurrent_endpoint
    async def pull_model_state_dict(self, policy_version: int) -> None:
        await super().pull_model_state_dict(policy_version)

    @concurrent_endpoint
    async def close_generators(self) -> None:
        await super().close_generators()


class InterGeneratorRouterActor(
    Actor, _InterGeneratorRouterActorEndpoints, InterGeneratorRouter
):
    """Expose the singleton :class:`InterGeneratorRouter` through Monarch endpoints."""
