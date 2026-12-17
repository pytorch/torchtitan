# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generator scheduling."""

import asyncio
from typing import Any

# A scan of the router's record is one cheap call. Each periodic scan starts 1s after the last one returns, and the
# controller also scans when training ends and when the validation after training ends.
_GENERATOR_POLL_INTERVAL_S = 1.0


class GeneratorScheduler:
    """Polls the router's record of failed generators and ends the run at the first failure."""

    def __init__(self, *, generator_router: Any):
        self._generator_router = generator_router

    async def run(self) -> None:
        """Raise at the first generator failure the router records, with 1s between scans of its record."""
        while True:
            await self.check()
            await asyncio.sleep(_GENERATOR_POLL_INTERVAL_S)

    async def check(self) -> None:
        """Raise if the router recorded a generator failure, chained from the lowest-numbered one."""
        health = await self._generator_router.generator_health.call_one()
        failures = {g.index: g.failure for g in health if g.failure is not None}
        if failures:
            raise RuntimeError(f"Generators {sorted(failures)} failed") from failures[
                min(failures)
            ]
