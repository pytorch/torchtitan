# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lossless compression of a delta record, independent of its encoding."""

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from torchtitan.config import Configurable


class DeltaCompression(Configurable, ABC):
    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    @abstractmethod
    def compress(self, record: torch.Tensor) -> torch.Tensor:
        """Compress a contiguous uint8 tensor. Implementations may run concurrently."""

    @abstractmethod
    def decompress(self, payload: torch.Tensor) -> torch.Tensor:
        """Recover the encoded record; the output may borrow the input buffer."""


class _ZstdContexts(threading.local):
    """A zstd compressor and decompressor for each thread, created on the thread's
    first use: callers run concurrently, and a zstandard (de)compressor must not be
    used by several threads at once."""

    def __init__(self) -> None:
        # TODO: switch to compression.zstd once TorchTitan requires Python 3.14.
        import zstandard

        # Level 1, the fastest standard level: the trainer compresses on every push.
        self.compressor = zstandard.ZstdCompressor(level=1)
        self.decompressor = zstandard.ZstdDecompressor()


class ZstdDeltaCompression(DeltaCompression):
    """Compress CPU byte tensors with zstd. Requires the ``zstandard`` package."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeltaCompression.Config):
        pass

    def __init__(self, config: Config):
        self._contexts = _ZstdContexts()

    def compress(self, record: torch.Tensor) -> torch.Tensor:
        return torch.frombuffer(
            bytearray(self._contexts.compressor.compress(record.numpy())),
            dtype=torch.uint8,
        )

    def decompress(self, payload: torch.Tensor) -> torch.Tensor:
        # Use writable storage: torch tensors cannot represent read-only bytes.
        return torch.frombuffer(
            bytearray(self._contexts.decompressor.decompress(payload.numpy())),
            dtype=torch.uint8,
        )
