# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Monarch's `RDMAObject` (`rl/transport/rdma_object.py`): the owner registers a bytes value as a
Monarch RDMA buffer, and a reader reads it by RDMA. The rollout workers send prompt image files
this way (`BaseRolloutWorker.Config.rdma_min_image_bytes`).
"""

from __future__ import annotations

import dataclasses

import torch
from monarch.rdma import RDMAAction, RDMABuffer


@dataclasses.dataclass(frozen=True, slots=True)
class MonarchRDMAObject:
    """A bytes value that stays in its owner, the process that registered it, as a Monarch RDMA
    buffer.

    Example (a 5 MB prompt image file stays in the rollout worker):
        rdma_file = MonarchRDMAObject.register(image.data)  # owner
        data = await rdma_file.read()  # reader: one RDMA read
        await rdma_file.drop()         # owner, after every reader has read it
    """

    buffer: RDMABuffer
    """A copy of the bytes, registered for RDMA reads."""

    @classmethod
    def register(cls, data: bytes) -> MonarchRDMAObject:
        # A copy: RDMABuffer takes a writable tensor, and bytes are read-only. The buffer keeps it
        # alive until drop().
        return cls(
            buffer=RDMABuffer(torch.frombuffer(bytearray(data), dtype=torch.uint8))
        )

    async def read(self) -> bytes:
        destination = torch.empty(self.buffer.size(), dtype=torch.uint8)
        action = RDMAAction()
        action.read_remote(destination, self.buffer)
        await action.submit()
        return destination.numpy().tobytes()

    async def drop(self) -> None:
        await self.buffer.drop()
