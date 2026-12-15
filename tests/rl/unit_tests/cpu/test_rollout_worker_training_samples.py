# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A rollout worker builds each training group's samples, keeps them and sends their specs in
their place (`BaseRolloutWorker.store_training_samples`); a trainer DP replica leader takes each
sample from the worker that keeps it (`read_training_samples`). `LocalRolloutWorker` stands in
for a worker's actor handle in other tests."""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from monarch.actor import ActorError, this_host
from renderers import PlaceholderRange

from torchtitan.rl.actors.monarch.rollout_worker import RolloutWorkerActor
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout import Rollout, RolloutGroup, RolloutStatus, RolloutTurn
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
    TrainingSampleGroup,
    TrainingSampleSpec,
)
from torchtitan.rl.rollout.types import PromptImage, RolloutTurnID
from torchtitan.rl.trainer.training_batch_builder import read_training_samples
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAObject

from tests.rl.unit_tests.cpu.test_training_batch_planner import _assert_samples_equal
from tests.rl.unit_tests.cpu.transport.rdma_loopback import use_loopback_rdma


_IMAGE_BYTES = 1 << 20


def _group(
    *,
    group_id: int = 3,
    group_size: int = 8,
    rollout_ids_with_image: Collection[int] | None = None,
) -> RolloutGroup:
    """A scored group whose rollouts (all, or `rollout_ids_with_image`) each read the same image
    file into their own bytes."""
    rollouts = []
    for rollout_id in range(group_size):
        with_image = rollout_ids_with_image is None or (
            rollout_id in rollout_ids_with_image
        )
        images = (
            (
                PromptImage(
                    hash_value="h",
                    source_path="a.png",
                    grid_thw=(1, 2, 2),
                    # A copy per rollout, as each env reads the file.
                    data=bytes(bytearray(_IMAGE_BYTES)),
                ),
            )
            if with_image
            else ()
        )
        turn = RolloutTurn(
            rollout_id=RolloutTurnID(
                group_id=group_id, rollout_id=rollout_id, turn_id=0
            ),
            prompt_prefix_len=0,
            prompt_delta_token_ids=np.arange(4, dtype=np.int32),
            prompt_delta_images=images,
            prompt_delta_image_placeholders=(
                (PlaceholderRange(offset=1, length=1),) if with_image else ()
            ),
            completion_token_ids=np.array([5, 6], dtype=np.int32),
            completion_logprobs=np.array([-0.5, -1.5], dtype=np.float32),
            completion_topk_logprobs=np.zeros((2, 4), dtype=np.float32),
            min_policy_version=1,
            max_policy_version=1,
            prompt_messages=[{"role": "user", "content": "sort: b a"}],
            completion_message={"role": "assistant", "content": "a b"},
            env_messages=[{"role": "tool", "content": "ok"}],
            env_rewards={"format": 1.0},
            metrics=[m.Metric("generator/queue_time_ms", m.Mean(2.0))],
        )
        rollouts.append(
            Rollout(
                group_id=group_id,
                rollout_id=rollout_id,
                status=RolloutStatus.COMPLETED,
                turns=[turn],
                reward=float(rollout_id),
                reward_breakdown={"correct": float(rollout_id)},
                advantage=float(rollout_id) - 3.5,
                logs={"finish": "stop"},
            )
        )
    return RolloutGroup(
        group_id=group_id,
        rollouts=rollouts,
        metrics=[m.Metric("worker/x", m.Mean(1.0))],
    )


def _built_samples(group: RolloutGroup) -> list[TrainingSample]:
    """The training samples a default builder builds from `group`, as a worker builds them."""
    return (
        TrainingSampleBuilder.Config()
        .build(num_mtp_layers=0)
        .build_from_group(rollout_group=group)
        .training_samples
    )


class _StoringWorker(BaseRolloutWorker):
    """A `BaseRolloutWorker` that only builds and stores training samples: no rubric, renderer or
    recorder."""

    def __init__(
        self,
        *,
        rank: int,
        num_mtp_layers: int,
        training_sample_builder: TrainingSampleBuilder.Config,
        rdma_min_tensor_bytes: int | None,
    ) -> None:
        self._training_sample_builder_config = training_sample_builder
        self._rdma_min_tensor_bytes = rdma_min_tensor_bytes
        self.start_storing_training_samples(
            worker_rank=rank, num_mtp_layers=num_mtp_layers
        )

    async def run_group(self, **kwargs) -> RolloutGroup:
        raise NotImplementedError


class LocalRolloutWorker:
    """A rollout worker in this process (`worker`), standing in for the worker's actor handle
    at `rank` in the `rollout_workers` a leader takes samples from: it answers
    `get_training_samples.call_one` as the actor does. Its samples count tokens at MTP depth
    `num_mtp_layers`, `training_sample_builder` builds them, and with `rdma_min_tensor_bytes` it
    replies by RDMA (`BaseRolloutWorker.Config`)."""

    def __init__(
        self,
        *,
        rank: int = 0,
        num_mtp_layers: int = 0,
        training_sample_builder: TrainingSampleBuilder.Config = TrainingSampleBuilder.Config(),
        rdma_min_tensor_bytes: int | None = None,
    ) -> None:
        self.worker = _StoringWorker(
            rank=rank,
            num_mtp_layers=num_mtp_layers,
            training_sample_builder=training_sample_builder,
            rdma_min_tensor_bytes=rdma_min_tensor_bytes,
        )
        self.get_training_samples = SimpleNamespace(call_one=self._get_training_samples)
        # The `sample_ids` of each `get_training_samples` call.
        self.get_calls: list[list[RolloutTurnID]] = []

    async def _get_training_samples(
        self, *, sample_ids: list[RolloutTurnID]
    ) -> list[TrainingSample] | RDMAObject:
        self.get_calls.append(sample_ids)
        return self.worker.get_training_samples(sample_ids)

    def store_training_samples(
        self, group: RolloutGroup
    ) -> TrainingSampleGroup[TrainingSampleSpec]:
        """Build training group `group`'s samples in the worker, which keeps them; returns what
        it sends: their specs."""
        return self.worker.store_training_samples(group)


def test_workers_keep_every_sample_and_a_leader_takes_each_from_its_worker() -> None:
    """Each worker keeps its training group's samples, with or without an image, and returns
    their specs with its index in the pool. A leader takes each sample from the worker that keeps
    it, one call per worker."""
    groups = [
        _group(group_id=3, group_size=4, rollout_ids_with_image={0, 2}),
        _group(group_id=4, group_size=2, rollout_ids_with_image=()),
    ]
    workers = [LocalRolloutWorker(rank=rank) for rank in (0, 1)]

    training_sample_groups = [
        worker.store_training_samples(group)
        for worker, group in zip(workers, groups, strict=True)
    ]

    built = [_built_samples(group) for group in groups]
    for training_sample_group, rank, group_built in zip(
        training_sample_groups, (0, 1), built, strict=True
    ):
        assert training_sample_group.training_samples == [
            sample.spec(worker_rank=rank) for sample in group_built
        ]
    specs = [
        spec
        for training_sample_group in training_sample_groups
        for spec in training_sample_group.training_samples
    ]

    [[samples]] = asyncio.run(read_training_samples(workers, [[specs]]))
    samples_by_id = {sample.rollout_id: sample for sample in samples}

    for worker, group_built in zip(workers, built, strict=True):
        _assert_samples_equal(
            [samples_by_id[sample.rollout_id] for sample in group_built], group_built
        )
        assert worker.get_calls == [[sample.rollout_id for sample in group_built]]


def test_a_worker_serves_each_kept_sample_once_until_its_group_is_released() -> None:
    """A leader takes the samples it trains on out of the worker: asking again for one raises,
    as does asking for one of a released group."""
    worker = LocalRolloutWorker()
    sample_ids = [
        spec.rollout_id
        for spec in worker.store_training_samples(
            _group(group_id=3, group_size=3, rollout_ids_with_image=())
        ).training_samples
    ]

    _assert_samples_equal(
        worker.worker.get_training_samples(sample_ids[:2]),
        _built_samples(_group(group_id=3, group_size=3, rollout_ids_with_image=()))[:2],
    )

    with pytest.raises(KeyError):
        worker.worker.get_training_samples(sample_ids[1:2])
    asyncio.run(worker.worker.release_groups([3]))
    with pytest.raises(KeyError):
        worker.worker.get_training_samples(sample_ids[2:])


def test_a_worker_drops_a_reply_once_every_group_it_has_samples_of_is_released(
    monkeypatch,
) -> None:
    """A reply's RDMA object goes back to the pool only once all the groups it has samples of are
    released: dropped earlier, a later reply could reuse its range while a leader still reads
    it; never dropped, the pool would only grow."""
    use_loopback_rdma(monkeypatch)
    # 16 bytes: each sample's int64 token ids (48 B) and float32 logprobs (24 B) go out of band.
    worker = LocalRolloutWorker(rdma_min_tensor_bytes=16)
    sample_ids = [
        spec.rollout_id
        for group_id in (0, 1)
        for spec in worker.store_training_samples(
            _group(group_id=group_id, group_size=2, rollout_ids_with_image=())
        ).training_samples
    ]
    reply = worker.worker.get_training_samples(sample_ids)
    [(chunk, offset, num_bytes)] = reply.registered

    asyncio.run(worker.worker.release_groups([0]))

    assert reply.registered == [(chunk, offset, num_bytes)]
    assert chunk.free == [(num_bytes, chunk.buffer.numel() - num_bytes)]

    asyncio.run(worker.worker.release_groups([1]))

    assert not reply.registered
    assert chunk.free == [(0, chunk.buffer.numel())]


@dataclass(frozen=True)
class _FixedGroupWorkerConfig:
    """Stands in for a `BaseRolloutWorker.Config`: its worker's group `group_id` is
    `_group(group_id=group_id, group_size=group_size)`."""

    rdma_min_tensor_bytes: int | None = None

    def build(self) -> _FixedGroupWorker:
        return _FixedGroupWorker(rdma_min_tensor_bytes=self.rdma_min_tensor_bytes)


class _FixedGroupWorker(BaseRolloutWorker):
    def __init__(self, *, rdma_min_tensor_bytes: int | None) -> None:
        # No rubric or advantage estimator: this worker never scores.
        self._recorder_config = RolloutSampleRecorder.Config()
        self._training_sample_builder_config = TrainingSampleBuilder.Config()
        self._rdma_min_tensor_bytes = rdma_min_tensor_bytes

    async def setup_async(
        self, *, dump_dir: str, worker_rank: int, num_mtp_layers: int, **kwargs
    ) -> None:
        self.start_storing_training_samples(
            worker_rank=worker_rank, num_mtp_layers=num_mtp_layers
        )
        self.start_recorder(dump_dir=dump_dir, worker_rank=worker_rank)

    async def run_group(
        self, *, group_id: int, group_size: int, **kwargs
    ) -> RolloutGroup:
        return _group(group_id=group_id, group_size=group_size)


# 64 bytes: the 1 MiB image files go out of band, the short token arrays in the pickle bytes.
@pytest.mark.parametrize(
    "rdma_min_tensor_bytes",
    [None, 64],
    ids=["by_value", "rdma"],
)
def test_a_leader_thread_takes_a_training_groups_samples_from_its_worker_actor(
    tmp_path, monkeypatch, rdma_min_tensor_bytes: int | None
) -> None:
    """The rollout worker actors keep each training group's samples and return their specs, with
    the worker's index in the pool; a leader's background thread takes the samples it trains on
    from its own event loop (with RDMA, one read per worker over real NIXL), and the controller
    releases the groups after. A validation group returns only its metrics, and the worker keeps
    nothing of it."""
    # This process reads with fresh transports, closed afterwards.
    monkeypatch.setattr(rdma_object, "_owner", None)
    monkeypatch.setattr(rdma_object, "_reader", None)

    async def run() -> None:
        mesh = this_host().spawn_procs(per_host={"cpus": 2})
        try:
            workers = mesh.spawn(
                "rollout_worker",
                RolloutWorkerActor,
                worker_config=_FixedGroupWorkerConfig(
                    rdma_min_tensor_bytes=rdma_min_tensor_bytes
                ),
                num_threads=1,
                structured_logger_init_fn=None,
                first_worker_index=0,
            )
            by_worker = [workers.slice(cpus=rank) for rank in range(2)]
            await workers.setup_async.call(
                tokenizer_config=None,
                renderer_config=None,
                hf_assets_path="",
                dump_dir=str(tmp_path),
                num_mtp_layers=0,
            )
            kwargs = dict(
                generate_fn=None, release_session_fn=None, sample=None, sampling=None
            )
            training_sample_groups = [
                await worker.run_group.call_one(
                    group_id=group_id, group_size=3, is_validation=False, **kwargs
                )
                for worker, group_id in zip(by_worker, (3, 4), strict=True)
            ]
            validation_group = await by_worker[0].run_group.call_one(
                group_id=5, group_size=3, is_validation=True, **kwargs
            )
            # Samples 0 and 2 of each group, as a leader trains on part of a group.
            specs = [
                spec
                for training_sample_group in training_sample_groups
                for spec in training_sample_group.training_samples[::2]
            ]

            [[samples]] = await read_training_samples(by_worker, [[specs]])
            samples_by_id = {sample.rollout_id: sample for sample in samples}

            for training_sample_group, worker_rank, group_id in zip(
                training_sample_groups, (0, 1), (3, 4), strict=True
            ):
                built = _built_samples(_group(group_id=group_id, group_size=3))
                assert training_sample_group.group_id == group_id
                assert training_sample_group.training_samples == [
                    sample.spec(worker_rank=worker_rank) for sample in built
                ]
                assert training_sample_group.metrics  # the rollout and builder metrics
                _assert_samples_equal(
                    [samples_by_id[sample.rollout_id] for sample in built[::2]],
                    built[::2],
                )
            assert validation_group.training_samples == []
            assert (
                m.MetricsProcessor._aggregate_metrics(validation_group.metrics)[
                    "validation_reward/best_of_3/mean"
                ]
                == 2.0
            )
            await workers.release_groups.call([3, 4])
            # Sample 1 of group 3 was kept until the release.
            with pytest.raises(ActorError, match="KeyError"):
                await by_worker[0].get_training_samples.call_one(
                    sample_ids=[
                        training_sample_groups[0].training_samples[1].rollout_id
                    ]
                )
            # The validation group was never stored.
            with pytest.raises(ActorError, match="KeyError"):
                await by_worker[0].get_training_samples.call_one(
                    sample_ids=[RolloutTurnID(group_id=5, rollout_id=0, turn_id=0)]
                )
        finally:
            await mesh.stop()

    try:
        asyncio.run(run())
    finally:
        for transport_state in (rdma_object._owner, rdma_object._reader):
            if transport_state is not None:
                transport_state[0].close()
