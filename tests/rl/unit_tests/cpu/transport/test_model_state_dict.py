# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checks that staging, the read plan, the reads and the load move every
element of a generator shard from the right trainer rank to the right place,
across trainer FSDP/HSDP and generator TP shardings, over an in-process fake
transport."""

import asyncio
import itertools
from unittest.mock import AsyncMock, patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor, Partial, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.rl.transport import model_state_dict as m
from torchtitan.rl.transport.model_state_dict import ModelStateDictTransport


class _FakeRemoteBuffer:
    def __init__(self, data, url):
        self.data = data
        self.url = url

    def slice(self, offset, nbytes):
        assert offset + nbytes <= self.data.numel()
        return _FakeRemoteBuffer(self.data[offset : offset + nbytes], self.url)


class _FakeMemory:
    def __init__(self, tensor, url):
        self.data = tensor.view(-1).view(torch.uint8)
        self.url = url

    def to_remote_buffer(self):
        return _FakeRemoteBuffer(self.data, self.url)

    def to_mutable_view(self, offset, nbytes):
        assert offset + nbytes <= self.data.numel()
        return self.data[offset : offset + nbytes]


class _FakeTransport:
    _urls = itertools.count()

    def __init__(self):
        self.url = str(next(self._urls)).encode()
        self.connected = set()
        self.batch_timeouts = []
        self.registered = []
        self.unregistered = []
        self.read_batches = []

    def register_memory(self, tensor):
        assert tensor.numel() > 0 and tensor.is_contiguous()
        memory = _FakeMemory(tensor, self.url)
        self.registered.append(memory)
        return memory

    def bind(self):
        return self.url

    def connect(self, url):
        self.connected.add(url)

    async def read_batch_async(self, transfers, *, timeout):
        self.batch_timeouts.append(timeout)
        for local, remote in transfers:
            assert remote.url in self.connected
            assert local.shape == remote.data.shape
            local.copy_(remote.data)

    def read_batch(self, transfers, *, async_op, timeout):
        self.batch_timeouts.append(timeout)
        self.read_batches.append(transfers)
        for local, remote in transfers:
            assert remote.url in self.connected
            assert local.shape == remote.data.shape
            local.copy_(remote.data)
        return _FakeWork()

    def unregister_memory(self, memory):
        self.unregistered.append(memory)


class _FakeWork:
    def wait(self):
        pass


def _boxes(shape, num_shards, dim):
    """Offset and shape of each even shard of ``shape`` along ``dim``."""
    size = shape[dim] // num_shards
    return [
        (
            tuple(i * size if d == dim else 0 for d in range(len(shape))),
            tuple(size if d == dim else n for d, n in enumerate(shape)),
        )
        for i in range(num_shards)
    ]


def _index(offset, shape):
    return tuple(slice(o, o + n) for o, n in zip(offset, shape))


def _transfer(
    monkeypatch,
    trainer_shards,
    generator_shards,
    *,
    generator_index=0,
    transfer_dtype=None,
    preserve_dtype_keys=frozenset(),
):
    """Register and stage each trainer rank's ``{key: (local tensor, box)}``, then
    connect, read and load each generator rank's ``{key: (box, dtype)}``; returns
    the generator ranks' loaded state dicts."""
    boxes = {}
    monkeypatch.setattr(
        m,
        "_global_offset_and_local_shape",
        lambda tensor: boxes[id(tensor)],
    )
    config = ModelStateDictTransport.Config(backend="nixl", min_read_bytes_per_s=1e3)

    def new_transport(backend):
        assert backend == config.backend
        return _FakeTransport()

    monkeypatch.setattr(m, "new_transport", new_transport)

    generator_sds = []
    for shards in generator_shards:
        sd = {}
        for key, (box, dtype) in shards.items():
            sd[key] = torch.zeros(box[1], dtype=dtype)
            boxes[id(sd[key])] = box
        generator_sds.append(sd)
    rank_layouts = [m.shard_layout(sd) for sd in generator_sds]

    sources, trainers = [], []
    for shards in trainer_shards:
        sd = {key: local for key, (local, _) in shards.items()}
        for key, (local, box) in shards.items():
            boxes[id(local)] = box
        trainer = ModelStateDictTransport(config)
        sources.append(
            trainer.register_trainer_source(
                sd,
                generator_rank_layouts=rank_layouts,
                transfer_dtype=transfer_dtype,
                preserve_dtype_keys=preserve_dtype_keys,
            )
        )
        trainer.stage(sd)
        trainers.append(trainer)

    loaded_sds = []
    for rank, sd in enumerate(generator_sds):
        rank_nbytes = sum(t.numel() * t.element_size() for t in sd.values())
        generator = ModelStateDictTransport(config)
        generator.connect_generator(
            sd, sources=sources, rank=rank, generator_index=generator_index
        )
        asyncio.run(generator.read())
        timeout = m._READ_TIMEOUT_BASE_S + rank_nbytes / config.min_read_bytes_per_s
        assert generator._transport.batch_timeouts == ([timeout] if rank_nbytes else [])
        loaded = {key: torch.full_like(tensor, -1) for key, tensor in sd.items()}
        generator.copy_prefetched_(loaded)
        loaded_sds.append(loaded)
    return loaded_sds


def _transfer_w(monkeypatch, trainer_locals, generator_boxes, *, dtype, **kwargs):
    """``_transfer`` of one key ``w`` from (local tensor, box) pairs to boxes."""
    sds = _transfer(
        monkeypatch,
        [{"w": local_box} for local_box in trainer_locals],
        [{"w": (box, dtype)} for box in generator_boxes],
        transfer_dtype=dtype,
        **kwargs,
    )
    return [sd["w"] for sd in sds]


@pytest.mark.parametrize("generator_tp,generator_dim", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("generator_index", [0, 1])
def test_hsdp_to_tp(monkeypatch, generator_tp, generator_dim, generator_index):
    full = torch.arange(8 * 6, dtype=torch.float32).reshape(8, 6)
    # HSDP 3x4: three replicas of an FSDP-4 row sharding. The replicas hold
    # different values only to show which one each generator rank reads.
    trainer_locals = [
        (full[_index(*box)] + 100 * replica, box)
        for replica in range(3)
        for box in _boxes(full.shape, 4, 0)
    ]
    generator_boxes = _boxes(full.shape, generator_tp, generator_dim)
    outputs = _transfer_w(
        monkeypatch,
        trainer_locals,
        generator_boxes,
        dtype=torch.bfloat16,
        generator_index=generator_index,
    )
    for rank, (out, box) in enumerate(zip(outputs, generator_boxes)):
        # Generator ranks take the replicas round-robin, across generators too.
        replica = (generator_index * generator_tp + rank) % 3
        expected = (full[_index(*box)] + 100 * replica).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("generator_tp,generator_dim", [(1, 1), (2, 1), (2, 2)])
def test_stacked_pieces(monkeypatch, generator_tp, generator_dim):
    # A stacked [2, F, D] weight sharded on F: each [2, F/4, ...] piece spans
    # both stacked linears, so it is read packed and unpacked on load.
    full = torch.arange(2 * 8 * 6, dtype=torch.float32).reshape(2, 8, 6)
    generator_boxes = _boxes(full.shape, generator_tp, generator_dim)
    outputs = _transfer_w(
        monkeypatch,
        [(full[_index(*box)], box) for box in _boxes(full.shape, 4, 1)],
        generator_boxes,
        dtype=torch.float32,
    )
    for out, box in zip(outputs, generator_boxes):
        torch.testing.assert_close(out, full[_index(*box)], rtol=0, atol=0)


def test_replicated_pieces(monkeypatch):
    # Generator ranks that receive the same piece share one staged copy.
    full = torch.arange(8 * 6, dtype=torch.float32).reshape(8, 6)
    trainer_box = _boxes(full.shape, 4, 0)[1]
    shard = m.TensorShard((0, 0), (8, 6), torch.float32)
    pieces, nbytes = m._staged_pieces({"w": trainer_box}, [{"w": shard}] * 2)
    assert pieces[0] == pieces[1] and nbytes == 2 * 6 * 4
    outputs = _transfer_w(
        monkeypatch,
        [(full[_index(*box)], box) for box in _boxes(full.shape, 4, 0)],
        [((0, 0), (8, 6))] * 2,
        dtype=torch.float32,
    )
    for out in outputs:
        torch.testing.assert_close(out, full, rtol=0, atol=0)


def test_missing_coverage(monkeypatch):
    full = torch.zeros(8, 6)
    with pytest.raises(ValueError, match="covers"):
        _transfer_w(
            monkeypatch,
            [(full[_index(*box)], box) for box in _boxes(full.shape, 4, 0)[:3]],
            [((0, 0), (8, 6))],
            dtype=torch.float32,
        )


def test_overlapping_pieces(monkeypatch):
    # Rows 0-1, 1-2 and 4-7: 8 rows in total, but row 3 is missing.
    full = torch.zeros(8, 6)
    boxes = [((0, 0), (2, 6)), ((1, 0), (2, 6)), ((4, 0), (4, 6))]
    with pytest.raises(ValueError, match="overlapping"):
        _transfer_w(
            monkeypatch,
            [(full[_index(*box)], box) for box in boxes],
            [((0, 0), (8, 6))],
            dtype=torch.float32,
        )


def test_mixed_dtypes(monkeypatch):
    # An odd-sized bf16 key, then a key kept in fp32: the second piece starts at
    # an aligned offset and keeps its dtype.
    a = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
    b = torch.arange(2 * 4, dtype=torch.float32).reshape(2, 4) / 3
    (out,) = _transfer(
        monkeypatch,
        [
            {
                "a": (a[i : i + 1], ((i, 0), (1, 3))),
                "b": (b[i : i + 1], ((i, 0), (1, 4))),
            }
            for i in range(2)
        ],
        [
            {
                "a": (((0, 0), (2, 3)), torch.bfloat16),
                "b": (((0, 0), (2, 4)), torch.float32),
            }
        ],
        transfer_dtype=torch.bfloat16,
        preserve_dtype_keys=frozenset({"b"}),
    )
    torch.testing.assert_close(out["a"], a.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(out["b"], b, rtol=0, atol=0)


def test_dtype_mismatch(monkeypatch):
    w = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="receives"):
        _transfer(
            monkeypatch,
            [{"w": (w, ((0, 0), (2, 3)))}],
            [{"w": (((0, 0), (2, 3)), torch.float32)}],
            transfer_dtype=torch.bfloat16,
        )


def test_no_reads(monkeypatch):
    # A generator rank whose shards are all empty has nothing to read.
    (out,) = _transfer(
        monkeypatch,
        [{"w": (torch.zeros(2, 3), ((0, 0), (2, 3)))}],
        [{"w": (((0, 0), (0, 3)), torch.float32)}],
    )
    assert out["w"].shape == (0, 3)


def test_gpu_fetch_reads_through_staging_buffers(monkeypatch):
    # 24-byte buffers: chunks a + b[:2], b[2:] + c[:2], c[2:], so a chunk spans
    # two groups.
    config = ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=24)
    monkeypatch.setattr(m, "new_transport", lambda backend: _FakeTransport())
    # Staging buffers on CPU.
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
    initial = {key: torch.full((4,), float(i)) for i, key in enumerate("abc")}
    layout = m.shard_layout(initial)
    trainer = ModelStateDictTransport(config)
    source = trainer.register_trainer_source(
        initial,
        generator_rank_layouts=[layout],
        transfer_dtype=None,
        preserve_dtype_keys=frozenset(),
    )
    generator = ModelStateDictTransport(config)
    generator.connect_generator_gpu(
        [{key: shard} for key, shard in layout.items()],
        sources=[source],
        rank=0,
        generator_index=0,
    )
    batches = generator._transport.read_batches

    for push in range(2):
        target = {key: value + 10 * push for key, value in initial.items()}
        trainer.stage(target)
        # Reading a prefetches chunk 1, reading b prefetches chunk 2, c
        # prefetches nothing, so the next load reads fresh values.
        for i, key in enumerate("abc"):
            destination = {key: torch.zeros(4)}
            assert generator.read_into(destination) == destination.keys()
            torch.testing.assert_close(destination[key], target[key])
            assert len(batches) == 3 * push + min(i + 2, 3)
    # Each load unregisters its staging buffers after its last group.
    assert generator._transport.unregistered == generator._transport.registered

    # Check the load order before consuming a prefetched chunk.
    generator.read_into({"a": torch.zeros(4)})
    with pytest.raises(AssertionError, match="expected load group 1"):
        generator.read_into({"c": torch.zeros(4)})

    # Waiting on the prefetched second chunk times out while its registration
    # may still be in use. Do not attempt to unregister either buffer.
    timeout = TimeoutError("RDMA read timed out")
    with patch.object(_FakeWork, "wait", side_effect=timeout) as wait:
        with pytest.raises(TimeoutError) as error:
            generator.read_into({"b": torch.zeros(4)})
        assert error.value is timeout
        wait.assert_called_once_with()
    assert len(generator._transport.registered) == 6
    assert len(generator._transport.unregistered) == 4
    with pytest.raises(RuntimeError, match="cannot reuse a staging reader"):
        generator.read_into({"b": torch.zeros(4)})
    assert len(batches) == 8

    with patch.object(
        generator._transport, "close_async", new_callable=AsyncMock, create=True
    ) as close:
        asyncio.run(generator.close())
        close.assert_awaited_once_with()


def test_gpu_fetch_unpacks_staged_pieces_across_chunks(monkeypatch):
    # Five 12-byte rows of a [8, 3] float32 piece fit a buffer.
    config = ModelStateDictTransport.Config(backend="nixl", gpu_staging_nbytes=64)
    monkeypatch.setattr(m, "new_transport", lambda backend: _FakeTransport())
    # Staging buffers on CPU.
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
    full = torch.arange(8 * 6, dtype=torch.float32).reshape(8, 6)
    boxes = {}
    monkeypatch.setattr(
        m, "_global_offset_and_local_shape", lambda tensor: boxes[id(tensor)]
    )
    layout = {"w": m.TensorShard((0, 0), (8, 6), torch.float32)}
    sources = []
    for box in _boxes(full.shape, 2, 1):
        local = full[_index(*box)]
        boxes[id(local)] = box
        trainer = ModelStateDictTransport(config)
        sources.append(
            trainer.register_trainer_source(
                {"w": local},
                generator_rank_layouts=[layout],
                transfer_dtype=None,
                preserve_dtype_keys=frozenset(),
            )
        )
        trainer.stage({"w": local})

    generator = ModelStateDictTransport(config)
    generator.connect_generator_gpu(
        [layout], sources=sources, rank=0, generator_index=0
    )
    destination = {"w": torch.zeros_like(full)}
    generator.read_into(destination)
    torch.testing.assert_close(destination["w"], full, rtol=0, atol=0)
    # The two [8, 3] column pieces are read in chunks of rows [0, 5), then [5, 8)
    # and [0, 1) of the second piece, then [1, 6), then [6, 8).
    assert len(generator._transport.read_batches) == 4
    assert all(memory.data.numel() <= 64 for memory in generator._transport.registered)


def test_shared_rank_layouts():
    a = m.TensorShard((0,), (2,), torch.float32)
    b = m.TensorShard((2,), (2,), torch.float32)
    assert m.shared_rank_layouts([[(1, {"w": b}), (0, {"w": a})]] * 2) == [
        {"w": a},
        {"w": b},
    ]
    with pytest.raises(ValueError, match="differ"):
        m.shared_rank_layouts([[(0, {"w": a})], [(0, {"w": b})]])


@pytest.mark.parametrize(
    "placements,shape,match",
    [
        ([Partial(), Shard(0)], (8, 6), "Partial"),
        ([_StridedShard(0, split_factor=3), Shard(0)], (8, 6), "Uneven"),
    ],
)
def test_box_rejects(placements, shape, match):
    dist.init_process_group("fake", rank=0, world_size=4, store=FakeStore())
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
        tensor = DTensor.from_local(
            torch.empty(2, 6), mesh, placements, shape=torch.Size(shape), stride=(6, 1)
        )
        with pytest.raises(ValueError, match=match):
            m._global_offset_and_local_shape(tensor)
    finally:
        dist.destroy_process_group()


def _fsdp_over_tp(full, mesh, dim):
    """FSDP2 over TP on the same dim: each rank holds its FSDP chunk of its TP
    chunk."""
    dp, tp = mesh.get_coordinate()
    local = full.chunk(2, dim)[tp].chunk(2, dim)[dp].contiguous()
    return DTensor.from_local(
        local,
        mesh,
        [_StridedShard(dim, split_factor=2), Shard(dim)],
        shape=full.shape,
        stride=full.stride(),
    )


class TestStageDTensors(DTensorTestBase):
    """Stages real FSDP 2 x TP 2 DTensors on 4 gloo ranks and reads them into
    generator TP 2 shards, checking packing and the boxes against the shards
    DTensor and FSDP2 actually hold."""

    @property
    def world_size(self) -> int:
        return 4

    @property
    def backend(self) -> str:
        return "gloo"

    @property
    def device_type(self) -> str:
        return "cpu"

    @with_comms
    def test_fsdp_tp_to_tp(self):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
        full = {
            # Row-parallel: FSDP Shard(0), TP Shard(1).
            "row": torch.arange(8 * 6, dtype=torch.float32).reshape(8, 6),
            # Colwise: FSDP over TP on dim 0.
            "col": torch.arange(8 * 6, dtype=torch.float32).reshape(8, 6) + 1000,
            # Stacked [2, F, D] w13: FSDP over TP on dim 1.
            "w13": torch.arange(2 * 8 * 6, dtype=torch.float32).reshape(2, 8, 6) + 2000,
            # Row-parallel with 2 rows: split on dim 0, the generator holds one
            # row, so column pieces are still read in place.
            "small": torch.arange(2 * 6, dtype=torch.float32).reshape(2, 6) + 3000,
        }
        sd = {
            "row": distribute_tensor(full["row"], mesh, [Shard(0), Shard(1)]),
            "col": _fsdp_over_tp(full["col"], mesh, 0),
            "w13": _fsdp_over_tp(full["w13"], mesh, 1),
            "small": distribute_tensor(full["small"], mesh, [Shard(0), Shard(1)]),
        }
        boxes = {}
        global_offset_and_local_shape = m._global_offset_and_local_shape
        with (
            patch.object(m, "new_transport", lambda backend: _FakeTransport()),
            patch.object(
                m,
                "_global_offset_and_local_shape",
                lambda tensor: boxes.get(id(tensor))
                or global_offset_and_local_shape(tensor),
            ),
        ):
            # Generator TP dims per key, and the keys read packed: as its
            # trainer TP, and all on dim 0.
            for dims, packed in (
                ({"row": 1, "col": 0, "w13": 1, "small": 1}, {"w13"}),
                (dict.fromkeys(full, 0), {"row"}),
            ):
                rank_layouts = [
                    {
                        key: m.TensorShard(
                            *_boxes(tuple(full[key].shape), 2, dim)[rank],
                            torch.float32,
                        )
                        for key, dim in dims.items()
                    }
                    for rank in range(2)
                ]
                config = ModelStateDictTransport.Config()
                trainer = ModelStateDictTransport(config)
                source = trainer.register_trainer_source(
                    sd,
                    generator_rank_layouts=rank_layouts,
                    transfer_dtype=None,
                    preserve_dtype_keys=frozenset(),
                )
                trainer.stage(sd)
                sources = [None] * self.world_size
                dist.all_gather_object(sources, source)

                for rank, layout in enumerate(rank_layouts):
                    generator_sd = {}
                    for key, shard in layout.items():
                        generator_sd[key] = torch.zeros(shard.shape)
                        boxes[id(generator_sd[key])] = (shard.offset, shard.shape)
                    generator = ModelStateDictTransport(config)
                    generator.connect_generator(
                        generator_sd, sources=sources, rank=rank, generator_index=0
                    )
                    asyncio.run(generator.read())
                    self.assertEqual(set(generator._packed), packed)
                    loaded = {key: torch.zeros(s.shape) for key, s in layout.items()}
                    generator.copy_prefetched_(loaded)
                    for key, shard in layout.items():
                        torch.testing.assert_close(
                            loaded[key],
                            full[key][_index(shard.offset, shard.shape)],
                            rtol=0,
                            atol=0,
                        )
