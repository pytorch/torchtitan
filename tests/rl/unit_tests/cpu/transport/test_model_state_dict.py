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

from torchtitan.rl.transport import (
    model_state_dict as m,
    model_state_dict_delta_encoding as encoding,
    model_state_dict_delta_transport as m_delta,
)
from torchtitan.rl.transport.model_state_dict import ModelStateDictTransport
from torchtitan.rl.transport.model_state_dict_delta_compression import (
    ZstdDeltaCompression,
)
from torchtitan.rl.transport.model_state_dict_delta_encoding import SparseXorRecordCodec
from torchtitan.rl.transport.model_state_dict_delta_transport import (
    ModelStateDictDeltaTransport,
)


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
        self.registered = []
        self.unregistered = []
        self.read_batches = []
        self.reads = []
        self.batch_timeouts = []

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
            self.reads.append((local, remote))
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


def _has_delta(trainer) -> bool:
    """Whether the trainer's latest delta push staged its changes."""
    return (
        m_delta._DeltaHeader.decode(trainer._trainer_delta._delta).records is not None
    )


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
    update=None,
    capacity_divisor=16,
):
    """Register and stage each trainer rank's ``{key: (local tensor, box)}``, then
    connect, read and load each generator rank's ``{key: (box, dtype)}``; returns
    the generator ranks' loaded state dicts. With ``update``, which changes the
    trainer's local tensors in place, push and load a second time with delta
    sync."""
    boxes = {}
    monkeypatch.setattr(
        m,
        "_global_offset_and_local_shape",
        lambda tensor: boxes[id(tensor)],
    )
    if update is None:
        config = ModelStateDictTransport.Config(
            backend="nixl", min_read_bytes_per_s=1e3
        )
    else:
        config = ModelStateDictDeltaTransport.Config(
            backend="nixl",
            record_codec=SparseXorRecordCodec.Config(capacity_divisor=capacity_divisor),
        )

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
        trainer = config.build()
        sources.append(
            trainer.register_trainer_source(
                sd,
                generator_rank_layouts=rank_layouts,
                transfer_dtype=transfer_dtype,
                preserve_dtype_keys=preserve_dtype_keys,
            )
        )
        asyncio.run(trainer.prepare_transfer(sd))
        trainers.append(trainer)

    generators = []
    for rank, sd in enumerate(generator_sds):
        generator = config.build()
        generator.connect_generator(
            sd,
            load_groups=[list(sd)],
            sources=sources,
            rank=rank,
            generator_index=generator_index,
        )
        generators.append(generator)

    def pull() -> list[dict[str, torch.Tensor]]:
        loaded_sds = []
        for generator, sd in zip(generators, generator_sds):
            asyncio.run(generator.read())
            if update is None:
                rank_nbytes = sum(t.nbytes for t in sd.values())
                timeout = (
                    m._READ_TIMEOUT_BASE_S + rank_nbytes / config.min_read_bytes_per_s
                )
                assert generator._transport.batch_timeouts == (
                    [timeout] if rank_nbytes else []
                )
            loaded = {key: torch.full_like(tensor, -1) for key, tensor in sd.items()}
            generator.copy_prefetched_(loaded)
            loaded_sds.append(loaded)
        return loaded_sds

    loaded_sds = pull()
    if update is None:
        return loaded_sds
    update()
    for trainer, shards in zip(trainers, trainer_shards):
        model_state_dict = {key: local for key, (local, _) in shards.items()}
        asyncio.run(trainer.prepare_transfer(model_state_dict))
    # Not read whole.
    assert all(_has_delta(trainer) for trainer in trainers)
    return pull()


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


@pytest.mark.parametrize("update", [None, lambda: None])
def test_no_reads(monkeypatch, update):
    # A generator rank whose shards are all empty has nothing to read; with delta
    # sync, the trainer rank then stages nothing and sends an empty delta.
    (out,) = _transfer(
        monkeypatch,
        [{"w": (torch.zeros(2, 3), ((0, 0), (2, 3)))}],
        [{"w": (((0, 0), (0, 3)), torch.float32)}],
        update=update,
    )
    assert out["w"].shape == (0, 3)


def test_full_sync_reads_every_push_whole(monkeypatch):
    config = ModelStateDictTransport.Config(backend="nixl")
    monkeypatch.setattr(m, "new_transport", lambda backend: _FakeTransport())

    initial = {"w": torch.arange(8, dtype=torch.float32)}
    prefetched = {"w": torch.zeros_like(initial["w"])}
    layouts = [m.shard_layout(prefetched)]
    trainer = config.build()
    source = trainer.register_trainer_source(
        initial,
        generator_rank_layouts=layouts,
        transfer_dtype=None,
        preserve_dtype_keys=frozenset(),
    )
    assert len(trainer._transport.registered) == 1

    asyncio.run(trainer.prepare_transfer(initial))
    generator = config.build()
    generator.connect_generator(
        prefetched,
        load_groups=[list(prefetched)],
        sources=[source],
        rank=0,
        generator_index=0,
    )
    asyncio.run(generator.read())

    target = {"w": initial["w"] + 10}
    asyncio.run(trainer.prepare_transfer(target))
    asyncio.run(generator.read())
    assert len(generator._transport.reads) == 2
    torch.testing.assert_close(prefetched["w"], target["w"], rtol=0, atol=0)


@pytest.mark.parametrize("dim", [0, 1])
def test_delta_loads_changes(monkeypatch, dim):
    """A delta load XORs the changes into a key read in place (row pieces) and
    into a packed key (column pieces), with pieces spanning windows."""
    monkeypatch.setattr(encoding, "_WINDOW_NBYTES", 32)
    full = torch.arange(64, dtype=torch.bfloat16).view(8, 8)
    boxes = _boxes(full.shape, 2, dim)
    trainer_locals = [full[_index(*box)].clone() for box in boxes]

    def update():
        trainer_locals[0].view(-1)[[0, 5, 20]] += 1
        trainer_locals[1].view(-1)[-1] -= 1

    (loaded,) = _transfer(
        monkeypatch,
        [{"w": (local, box)} for local, box in zip(trainer_locals, boxes)],
        [{"w": (((0, 0), (8, 8)), torch.bfloat16)}],
        update=update,
        capacity_divisor=1,
    )
    expected = torch.empty_like(full)
    for local, box in zip(trainer_locals, boxes):
        expected[_index(*box)] = local
    torch.testing.assert_close(loaded["w"], expected, rtol=0, atol=0)


def test_delta_odd_capacity_from_several_trainer_ranks(monkeypatch):
    """Each trainer rank sends 3 words, so its record capacity is 12 bytes: the
    next trainer rank's header in the receive buffer must still be 8-byte
    aligned to decode."""
    full = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
    boxes = _boxes(full.shape, 2, 0)
    trainer_locals = [full[_index(*box)].clone() for box in boxes]

    def update():
        trainer_locals[0].view(-1)[0] += 1
        trainer_locals[1].view(-1)[2] -= 1

    (loaded,) = _transfer(
        monkeypatch,
        [{"w": (local, box)} for local, box in zip(trainer_locals, boxes)],
        [{"w": (((0, 0), (2, 3)), torch.bfloat16)}],
        update=update,
        capacity_divisor=1,
    )
    expected = torch.cat(trainer_locals)
    torch.testing.assert_close(loaded["w"], expected, rtol=0, atol=0)


def _load(generator, prefetched, groups=None, *, noncontiguous=False):
    """Load the prefetched model state dict into a new state dict."""
    loaded = {key: torch.full_like(value, -1) for key, value in prefetched.items()}
    if noncontiguous:
        loaded = {
            key: torch.empty((value.numel(), 2), dtype=value.dtype)[:, 0].view(
                value.shape
            )
            for key, value in loaded.items()
        }
    for keys in groups or [list(loaded)]:
        generator.copy_prefetched_({key: loaded[key] for key in keys})
    return loaded


@pytest.mark.parametrize("compression", [ZstdDeltaCompression.Config(), None])
def test_delta_reads_only_changed_pieces(monkeypatch, compression):
    config = ModelStateDictDeltaTransport.Config(
        backend="nixl",
        record_codec=SparseXorRecordCodec.Config(capacity_divisor=1),
        compression=compression,
    )
    monkeypatch.setattr(m, "new_transport", lambda backend: _FakeTransport())
    # Allow both raw and framed records to fit the receive budget.
    initial = {
        "unchanged": torch.arange(128, dtype=torch.bfloat16),
        "changed": torch.zeros(66048, dtype=torch.bfloat16),
        "many_changes": torch.arange(128, dtype=torch.bfloat16) + 400,
    }
    prefetched = {key: torch.zeros_like(value) for key, value in initial.items()}
    layouts = [m.shard_layout(prefetched)]

    trainer = config.build()
    source = trainer.register_trainer_source(
        initial,
        generator_rank_layouts=layouts,
        transfer_dtype=None,
        preserve_dtype_keys=frozenset(),
    )
    # One dense staging buffer and one delta buffer.
    assert len(trainer._transport.registered) == 2
    asyncio.run(trainer.prepare_transfer(initial))
    assert not _has_delta(trainer)

    load_groups = [["unchanged", "changed"], ["many_changes"]]
    generator = config.build()
    generator.connect_generator(
        prefetched,
        load_groups=load_groups,
        sources=[source],
        rank=0,
        generator_index=0,
    )
    # The prefetch buffers, the header buffer, and the buffer records are received in.
    assert len(generator._transport.registered) == len(prefetched) + 2
    reads = generator._transport.reads
    asyncio.run(generator.read())
    # The rank's part of the header, then the three pieces whole.
    assert len(reads) == 1 + 3
    for key in initial:
        torch.testing.assert_close(prefetched[key], initial[key], rtol=0, atol=0)

    target = {key: value.clone() for key, value in initial.items()}
    target["changed"][3] += 1
    target["many_changes"][:125].neg_()
    asyncio.run(trainer.prepare_transfer(target))
    assert _has_delta(trainer)

    asyncio.run(generator.read())
    # The rank's part of the header, then the two changed pieces' records, which
    # are adjacent in the delta buffer: one read each. The unchanged piece is not
    # read.
    assert len(reads) == 4 + 2
    assert reads[-1][0].numel() < sum(local.numel() for local, _ in reads[1:4])
    with pytest.raises(RuntimeError, match="previous read was never loaded"):
        asyncio.run(generator.read())
    with pytest.raises(RuntimeError, match="omits changed keys"):
        generator.copy_prefetched_({"unchanged": torch.empty_like(target["unchanged"])})
    loaded = _load(generator, prefetched, load_groups, noncontiguous=True)
    for key in target:
        torch.testing.assert_close(loaded[key], target[key], rtol=0, atol=0)

    # The trainer's staging buffer and the generator's prefetch buffers both
    # advance, so the following push is relative to `target`.
    next_target = {key: value.clone() for key, value in target.items()}
    next_target["changed"][17] += 2
    # A gap larger than 65535 must survive the 32-bit record path.
    next_target["changed"][66000] -= 3
    asyncio.run(trainer.prepare_transfer(next_target))
    asyncio.run(generator.read())
    assert len(reads) == 4 + 2 + 2
    # The read waited for the loaded changes to reach the prefetch buffers.
    for key in target:
        torch.testing.assert_close(prefetched[key], target[key], rtol=0, atol=0)
    delta = generator._generator_delta
    assert delta is not None

    def fail_write_back(group):
        raise RuntimeError("write-back failed")

    monkeypatch.setattr(delta, "_write_back", fail_write_back)
    loaded = _load(generator, prefetched, load_groups)
    for key in next_target:
        torch.testing.assert_close(loaded[key], next_target[key], rtol=0, atol=0)

    # A failed write-back must not publish the next decoded delta as loadable.
    asyncio.run(trainer.prepare_transfer(target))
    with pytest.raises(RuntimeError, match="write-back failed"):
        asyncio.run(generator.read())
    assert not delta._pending
    assert not delta._writebacks
    with pytest.raises(RuntimeError, match="restart weight sync"):
        asyncio.run(generator.read())


def test_delta_rejects_invalid_load_groups(monkeypatch):
    monkeypatch.setattr(m, "new_transport", lambda backend: _FakeTransport())
    config = ModelStateDictDeltaTransport.Config()
    state = {"w": torch.zeros(128, dtype=torch.bfloat16)}
    source = config.build().register_trainer_source(
        state,
        generator_rank_layouts=[m.shard_layout(state)],
        transfer_dtype=None,
        preserve_dtype_keys=frozenset(),
    )
    for groups, message in [
        ([], "missing read keys"),
        ([["w"], ["w"]], "multiple times"),
    ]:
        with pytest.raises(ValueError, match=message):
            config.build().connect_generator(
                state, load_groups=groups, sources=[source], rank=0, generator_index=0
            )


def test_read_buffers_batches_and_scales_timeout(monkeypatch):
    backend = _FakeTransport()
    backend.read_batch_async = AsyncMock()
    monkeypatch.setattr(m, "new_transport", lambda backend_name: backend)
    transport = ModelStateDictTransport.Config(min_read_bytes_per_s=25).build()
    reads = [(object(), object()), (object(), object())]
    asyncio.run(transport._read_buffers(reads, nbytes=100))
    backend.read_batch_async.assert_awaited_once_with(reads, timeout=64.0)
    assert backend.reads == []


def test_delta_reads_whole_past_capacity(monkeypatch):
    """A window with more changed words than it sends makes the push read whole."""
    config = ModelStateDictDeltaTransport.Config(backend="nixl")
    monkeypatch.setattr(m, "new_transport", lambda backend: _FakeTransport())
    # One window of 128 words, which sends at most 8.
    initial = {"w": torch.arange(128, dtype=torch.bfloat16)}
    prefetched = {"w": torch.zeros_like(initial["w"])}
    trainer = config.build()
    source = trainer.register_trainer_source(
        initial,
        generator_rank_layouts=[m.shard_layout(prefetched)],
        transfer_dtype=None,
        preserve_dtype_keys=frozenset(),
    )
    asyncio.run(trainer.prepare_transfer(initial))
    generator = config.build()
    generator.connect_generator(
        prefetched,
        load_groups=[list(prefetched)],
        sources=[source],
        rank=0,
        generator_index=0,
    )
    asyncio.run(generator.read())
    target = {"w": initial["w"].clone()}
    target["w"][:9] += 1
    asyncio.run(trainer.prepare_transfer(target))
    assert not _has_delta(trainer)
    asyncio.run(generator.read())
    torch.testing.assert_close(prefetched["w"], target["w"], rtol=0, atol=0)
    torch.testing.assert_close(_load(generator, prefetched)["w"], target["w"])
    # The first full load after a capacity fallback is a valid base for the
    # next delta; a full transfer does not reset the trainer's baseline.
    next_target = {"w": target["w"].clone()}
    next_target["w"][-1] += 1
    asyncio.run(trainer.prepare_transfer(next_target))
    assert _has_delta(trainer)
    asyncio.run(generator.read())
    torch.testing.assert_close(
        _load(generator, prefetched)["w"], next_target["w"], rtol=0, atol=0
    )


def test_delta_pieces_span_windows(monkeypatch):
    """A window holding several pieces, and a piece spanning windows, of mixed
    dtypes, each sent as one record."""
    config = ModelStateDictDeltaTransport.Config(
        backend="nixl", record_codec=SparseXorRecordCodec.Config(capacity_divisor=1)
    )
    monkeypatch.setattr(m, "new_transport", lambda backend: _FakeTransport())
    monkeypatch.setattr(encoding, "_WINDOW_NBYTES", 160)
    initial = {
        "a": torch.arange(40, dtype=torch.bfloat16),
        "b": torch.arange(100, dtype=torch.float32),
        "c": torch.arange(24, dtype=torch.bfloat16),
    }
    prefetched = {key: torch.zeros_like(value) for key, value in initial.items()}
    trainer = config.build()
    source = trainer.register_trainer_source(
        initial,
        generator_rank_layouts=[m.shard_layout(prefetched)],
        transfer_dtype=None,
        preserve_dtype_keys=frozenset(),
    )
    asyncio.run(trainer.prepare_transfer(initial))
    generator = config.build()
    generator.connect_generator(
        prefetched,
        load_groups=[list(prefetched)],
        sources=[source],
        rank=0,
        generator_index=0,
    )
    asyncio.run(generator.read())
    target = {key: value.clone() for key, value in initial.items()}
    target["a"][39] += 1
    target["b"][[0, 50, 99]] += 0.5
    target["c"][0] -= 1
    asyncio.run(trainer.prepare_transfer(target))
    assert _has_delta(trainer)
    asyncio.run(generator.read())
    loaded = _load(generator, prefetched)
    for key in target:
        torch.testing.assert_close(loaded[key], target[key], rtol=0, atol=0)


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
        asyncio.run(trainer.prepare_transfer(target))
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
        asyncio.run(trainer.prepare_transfer({"w": local}))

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


def _gpu_delta_setup(monkeypatch, trainer_shards, layout, *, gpu_staging_nbytes):
    """Register each trainer rank's ``{key: (local, box)}`` and connect one
    generator rank of ``layout`` with gpu_fetch delta sync, one load group per
    key, with staging buffers on CPU."""
    config = ModelStateDictDeltaTransport.Config(
        backend="nixl",
        gpu_staging_nbytes=gpu_staging_nbytes,
        record_codec=SparseXorRecordCodec.Config(capacity_divisor=1),
    )
    monkeypatch.setattr(m, "new_transport", lambda backend: _FakeTransport())
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
    boxes = {}
    monkeypatch.setattr(
        m, "_global_offset_and_local_shape", lambda tensor: boxes[id(tensor)]
    )
    trainers, sources = [], []
    for shards in trainer_shards:
        for local, box in shards.values():
            boxes[id(local)] = box
        trainer = config.build()
        sources.append(
            trainer.register_trainer_source(
                {key: local for key, (local, _) in shards.items()},
                generator_rank_layouts=[layout],
                transfer_dtype=None,
                preserve_dtype_keys=frozenset(),
            )
        )
        trainers.append(trainer)
    generator = config.build()
    generator.connect_generator_gpu(
        [{key: shard} for key, shard in layout.items()],
        sources=sources,
        rank=0,
        generator_index=0,
    )
    return trainers, generator


def _gpu_delta_push_and_load(trainers, trainer_shards, generator, weights):
    """Push every trainer rank's locals, then load each key of ``weights`` in
    place. Returns the bytes the load read, and its batched reads."""
    for trainer, shards in zip(trainers, trainer_shards):
        asyncio.run(
            trainer.prepare_transfer({key: local for key, (local, _) in shards.items()})
        )
    batches = generator._transport.read_batches
    first = len(batches)
    for key, tensor in weights.items():
        assert generator.read_into({key: tensor}) == {key}
    nbytes = sum(local.numel() for batch in batches[first:] for local, _ in batch)
    return nbytes, len(batches) - first


def test_gpu_delta_updates_changed_pieces_in_place(monkeypatch):
    """With gpu_fetch delta sync, the first load and the load after a missed push
    read every piece whole; the others read only this rank's headers and the
    records of the changed pieces, through staging buffers smaller than them, and
    update the load's tensors in place. A load that fails partway refuses later
    loads."""
    trainer_locals = {
        key: torch.arange(64, dtype=torch.bfloat16) + 100 * i
        for i, key in enumerate("abc")
    }
    shards = [{key: (local, ((0,), (64,))) for key, local in trainer_locals.items()}]
    layout = {key: m.TensorShard((0,), (64,), torch.bfloat16) for key in "abc"}
    trainers, generator = _gpu_delta_setup(
        monkeypatch, shards, layout, gpu_staging_nbytes=8
    )
    header_nbytes = m_delta._DeltaHeader.nbytes(3)
    weights = {key: torch.zeros(64, dtype=torch.bfloat16) for key in "abc"}

    def check():
        for key, tensor in weights.items():
            torch.testing.assert_close(tensor, trainer_locals[key], rtol=0, atol=0)

    whole = header_nbytes + 3 * 128
    # The first push is read whole.
    assert _gpu_delta_push_and_load(trainers, shards, generator, weights)[0] == whole
    check()
    # a and c change. Their records (9 and 5 bytes: a gap width, then 2-byte gaps
    # and XORs) are read after the headers in chunks [a[:8]] [a[8:]] [c], so a's
    # record spans two chunks and the chunk after it spans two load groups.
    trainer_locals["a"][[1, 40]] += 1
    trainer_locals["c"][7] -= 1
    read = _gpu_delta_push_and_load(trainers, shards, generator, weights)
    assert read == (header_nbytes + 9 + 5, 4)
    check()
    # No change: only the headers.
    read = _gpu_delta_push_and_load(trainers, shards, generator, weights)
    assert read == (header_nbytes, 1)
    check()
    # A push the generator misses: the next load reads every piece whole.
    trainer_locals["b"][0] += 1
    _gpu_delta_push_and_load(trainers, shards, generator, {})
    trainer_locals["b"][1] += 1
    assert _gpu_delta_push_and_load(trainers, shards, generator, weights)[0] == whole
    check()
    # A load that fails in its first group leaves the weights holding part of the
    # push: every later load raises.
    trainer_locals["a"][2] += 1

    def fail(records):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(generator._gpu_generator_delta, "decode", fail)
    with pytest.raises(RuntimeError, match="decode failed"):
        _gpu_delta_push_and_load(trainers, shards, generator, weights)
    with pytest.raises(RuntimeError, match="restart weight sync"):
        _gpu_delta_push_and_load(trainers, shards, generator, weights)


def test_gpu_delta_updates_a_packed_key_from_two_trainer_ranks(monkeypatch):
    """Two [8, 3] column pieces from two trainer ranks pack an [8, 6] shard: its
    changes from both trainer ranks apply in place."""
    full = torch.arange(8 * 6, dtype=torch.float32).reshape(8, 6)
    shards = []
    for box in _boxes(full.shape, 2, 1):
        shards.append({"w": (full[_index(*box)].clone(), box)})
    layout = {"w": m.TensorShard((0, 0), (8, 6), torch.float32)}
    trainers, generator = _gpu_delta_setup(
        monkeypatch, shards, layout, gpu_staging_nbytes=64
    )
    weights = {"w": torch.zeros_like(full)}

    def expected():
        return torch.cat([shard["w"][0] for shard in shards], dim=1)

    _gpu_delta_push_and_load(trainers, shards, generator, weights)
    torch.testing.assert_close(weights["w"], expected(), rtol=0, atol=0)
    shards[0]["w"][0][2, 1] += 1
    shards[1]["w"][0][[5, 7], [0, 2]] -= 3
    nbytes, _ = _gpu_delta_push_and_load(trainers, shards, generator, weights)
    assert nbytes < full.nbytes
    torch.testing.assert_close(weights["w"], expected(), rtol=0, atol=0)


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
                asyncio.run(trainer.prepare_transfer(sd))
                sources = [None] * self.world_size
                dist.all_gather_object(sources, source)

                for rank, layout in enumerate(rank_layouts):
                    generator_sd = {}
                    for key, shard in layout.items():
                        generator_sd[key] = torch.zeros(shard.shape)
                        boxes[id(generator_sd[key])] = (shard.offset, shard.shape)
                    generator = ModelStateDictTransport(config)
                    generator.connect_generator(
                        generator_sd,
                        load_groups=[list(generator_sd)],
                        sources=sources,
                        rank=rank,
                        generator_index=0,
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
