# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Moves a sharded weight over the real ``torch.distributed._transport`` backends
on TCP, which needs no RDMA NIC or GPU. ``test_model_state_dict.py`` covers the
layouts and read plans over a fake transport."""

import asyncio
import functools

import pytest
import torch

from torchtitan.rl.transport import model_state_dict as m
from torchtitan.rl.transport.model_state_dict import ModelStateDictTransport


@pytest.mark.parametrize("backend", ["mooncake", "nixl"])
def test_stacked_weight_over_tcp(monkeypatch, backend):
    if backend == "mooncake":
        monkeypatch.setenv("MC_FORCE_TCP", "1")
        # Mooncake resolves the hostname over IPv4, which fails on CI runners.
        monkeypatch.setattr(
            m, "new_transport", functools.partial(m.new_transport, host="127.0.0.1")
        )
    else:
        monkeypatch.setenv("UCX_TLS", "tcp")
    # Plain tensors have no placements, so state each one's offset in the weight.
    offsets = {}
    monkeypatch.setattr(
        m,
        "_global_offset_and_local_shape",
        lambda tensor: (offsets[id(tensor)], tuple(tensor.shape)),
    )
    config = ModelStateDictTransport.Config(backend=backend)

    # A stacked [2, F, D] weight: 4 trainer ranks split F, 2 generator ranks split
    # D, so every piece is read packed and unpacked on load.
    weight = torch.arange(2 * 8 * 6, dtype=torch.float32).reshape(2, 8, 6)
    trainer_shards = [shard.clone() for shard in weight.chunk(4, dim=1)]
    for i, shard in enumerate(trainer_shards):
        offsets[id(shard)] = (0, 2 * i, 0)
    expected = weight.chunk(2, dim=2)
    prefetched = [m.prefetch_buffers({"w": torch.empty(2, 8, 3)}) for _ in expected]
    for i, buffers in enumerate(prefetched):
        offsets[id(buffers["w"])] = (0, 0, 3 * i)

    layouts = [m.shard_layout(buffers) for buffers in prefetched]
    # Keep the trainers alive: generators read from their staging buffers.
    trainers = [config.build() for _ in trainer_shards]
    sources = []
    for trainer, shard in zip(trainers, trainer_shards):
        sources.append(
            trainer.register_trainer_source(
                {"w": shard},
                generator_rank_layouts=layouts,
                transfer_dtype=None,
                preserve_dtype_keys=frozenset(),
            )
        )
        asyncio.run(trainer.prepare_transfer({"w": shard}))

    for rank, buffers in enumerate(prefetched):
        generator = config.build()
        generator.connect_generator(
            buffers,
            load_groups=[["w"]],
            sources=sources,
            rank=rank,
            generator_index=0,
        )
        asyncio.run(generator.read())
        loaded = {"w": torch.full((2, 8, 3), -1.0)}
        generator.copy_prefetched_(loaded)
        torch.testing.assert_close(loaded["w"], expected[rank], rtol=0, atol=0)
