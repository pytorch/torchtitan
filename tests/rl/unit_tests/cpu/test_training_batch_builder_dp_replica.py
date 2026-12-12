# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Each trainer DP replica's leader reads the training samples in its batch plan
(`read_training_samples`), then packs each microbatch group and broadcasts it to the replica's
other ranks as the engine takes it (`MicrobatchGroups`): every rank must train on exactly its batch
plan's microbatches packed in plan order from the full groups.

The samples stay in a rollout worker (`LocalRolloutWorker`). With RDMA (the worker's
`rdma_min_tensor_bytes`), the multi-process tests read them over real NIXL, the worker and the
leader in one process with separate transports; the single-process test reads them over
`LoopbackTransport`."""

from __future__ import annotations

import asyncio
import dataclasses
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.rl.rollout.training_sample_builder import (
    TrainingSampleBuilder,
    TrainingSampleGroup,
    TrainingSampleSpec,
)
from torchtitan.rl.rollout.types import RolloutGroup, RolloutTurnID
from torchtitan.rl.trainer.trainer import build_dp_replica_group, Trainer
from torchtitan.rl.trainer.training_batch_builder import (
    MicrobatchGroups,
    MicrobatchPacker,
    read_training_samples,
    TrainingMicrobatch,
)
from torchtitan.rl.trainer.training_batch_planner import (
    TrainingBatchPlan,
    TrainingBatchPlanner,
)
from torchtitan.rl.transport import rdma_object

from tests.rl.unit_tests.cpu.test_rollout_worker_training_samples import (
    LocalRolloutWorker,
)
from tests.rl.unit_tests.cpu.test_training_sample_spec import _NAN, _rollout
from tests.rl.unit_tests.cpu.transport.rdma_loopback import use_loopback_rdma


_SEQ_LEN = 16
_NUM_TOKENS_PER_MICROBATCH = 32
# A sample's int64 token ids of 2+ tokens and float32 logprobs of 4+ go out of band, the rest in
# the pickle bytes.
_RDMA_MIN_TENSOR_BYTES = 16


def _groups() -> list[RolloutGroup]:
    """4 text groups of 4 rollouts: varied lengths, NaN logprobs, a two-turn sample and a
    history edit (two samples of one rollout)."""
    groups = []
    for group_id in range(4):
        rollouts = [
            _rollout(
                0,
                [([1, 2], [-0.1] * (3 + group_id))],
                group_id=group_id,
                reward=0.0,
            ),
            _rollout(
                1,
                [([1], [_NAN, -0.2, -0.3])],
                group_id=group_id,
                reward=1.0,
            ),
            _rollout(
                2,
                [([1, 2, 3], [-0.1, -0.2]), ([1, 2, 3, 200, 201, 9], [-0.1, _NAN])],
                group_id=group_id,
                reward=2.0,
            ),
            _rollout(
                3,
                [([1, 2], [-0.1]), ([9, 9, 9], [-0.1, -0.2, -0.3])],
                group_id=group_id,
                reward=3.0,
            ),
        ]
        groups.append(RolloutGroup(group_id=group_id, rollouts=rollouts))
    return groups


def _packer() -> MicrobatchPacker:
    return MicrobatchPacker.Config(per_sample_pad_multiple=1).build(
        num_tokens_per_microbatch_per_dp_rank=_NUM_TOKENS_PER_MICROBATCH,
        max_context_length=_SEQ_LEN,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0,
        replays_kept_sets=False,
        vision_processor=None,
        build_mrope_positions=False,
    )


def _batch_plans_and_worker(
    *,
    dp_degree: int,
    num_pp_microbatches: int,
    rdma_min_tensor_bytes: int | None = None,
) -> tuple[list[list[list[list[TrainingSampleSpec]]]], LocalRolloutWorker]:
    """Keep `_groups()`'s training samples in a rollout worker, plan them with the training batch
    planner, and cut each DP rank's batch plan as the controller does. Also returns the worker,
    for the leaders to take the samples from."""
    worker = LocalRolloutWorker(rdma_min_tensor_bytes=rdma_min_tensor_bytes)
    plan = _plan(
        [worker.store_training_samples(group) for group in _groups()],
        dp_degree=dp_degree,
        num_pp_microbatches=num_pp_microbatches,
    )
    return _batch_plans(plan, dp_degree=dp_degree), worker


def _batch_plans(
    plan: TrainingBatchPlan, *, dp_degree: int
) -> list[list[list[list[TrainingSampleSpec]]]]:
    """Each DP rank's part of `plan`, as the controller sends it."""
    return [plan.microbatch_groups_for_dp_rank(dp_rank) for dp_rank in range(dp_degree)]


def _plan(
    training_sample_groups: list[TrainingSampleGroup[TrainingSampleSpec]],
    *,
    dp_degree: int,
    num_pp_microbatches: int,
) -> TrainingBatchPlan:
    """Plan `_groups()`'s training sample groups with a training batch planner."""
    training_batch_planner = TrainingBatchPlanner.Config().build(
        num_tokens_per_microbatch_per_dp_rank=_NUM_TOKENS_PER_MICROBATCH,
        max_context_length=_SEQ_LEN,
        num_prompts_per_train_step=4,
        dp_degree=dp_degree,
        num_pp_microbatches=num_pp_microbatches,
        per_sample_pad_multiple=1,
        num_mtp_layers=0,
    )
    # The 4th group completes the step.
    [*_, (batch, _)] = [
        training_batch_planner.add_group(training_sample_group=training_sample_group)
        for training_sample_group in training_sample_groups
    ]
    assert batch is not None
    return batch


def _reference_packed_batch_plan(
    batch_plan: list[list[list[TrainingSampleSpec]]],
) -> list[list[TrainingMicrobatch]]:
    """The batch plan packed in plan order from the full groups: each spec's sample built from
    its full group, then each microbatch packed."""
    builder = TrainingSampleBuilder.Config().build(num_mtp_layers=0)
    samples_by_id = {
        sample.rollout_id: sample
        for group in _groups()
        for sample in builder.build_from_group(rollout_group=group).training_samples
    }
    packer = _packer()
    return [
        [
            packer.pack([samples_by_id[spec.rollout_id] for spec in specs])
            for specs in group
        ]
        for group in batch_plan
    ]


def _assert_microbatches_equal(
    actual: list[list[TrainingMicrobatch]], expected: list[list[TrainingMicrobatch]]
) -> None:
    assert [len(group) for group in actual] == [len(group) for group in expected]
    for actual_group, expected_group in zip(actual, expected, strict=True):
        for actual_microbatch, expected_microbatch in zip(
            actual_group, expected_group, strict=True
        ):
            torch.testing.assert_close(
                dataclasses.asdict(actual_microbatch),
                dataclasses.asdict(expected_microbatch),
                rtol=0,
                atol=0,
                equal_nan=True,
            )


def _run_rank(
    rank: int,
    world_size: int,
    init_file: str,
    result_dir: str,
    layout: dict[str, int],
    num_pp_microbatches: int,
    failure: str | None,
    rdma_min_tensor_bytes: int | None,
    start_early: bool,
) -> None:
    """One trainer rank: join its DP replica's group (gloo), take its microbatch groups one at a
    time, as the engine does, from the trainer's `MicrobatchGroups`
    (`Trainer._build_microbatch_groups`), and save them, with how many microbatches its packer had
    packed when it took each group (or the error it raised and how many groups it took first), to
    `result_dir`. With `rdma_min_tensor_bytes`, its rollout worker owns the samples' RDMA objects
    and its leader reads them, both over real NIXL. `failure`: "read" releases the samples before
    the leaders read them; "pack" makes the leaders' packer fail on the second group. With
    `start_early`, the leader starts its read first, as read-ahead does
    (`Trainer.start_reading_training_samples`)."""
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=layout["dp_degree"],
            cp=layout["cp_degree"],
            tp=layout["tp_degree"],
            pp=layout["pp_degree"],
            ep=1,
            world_size=world_size,
            enable_sequence_parallel=False,
        )
        # The trainer's own grouping and leader choice.
        replica_group, is_leader = build_dp_replica_group(
            parallelism_context, timeout=timedelta(seconds=60)
        )
        dp_rank = parallelism_context.get_optional_mesh(
            "dp", include_singleton_axes=True
        ).get_local_rank()
        batch_plans, worker = _batch_plans_and_worker(
            dp_degree=layout["dp_degree"],
            num_pp_microbatches=num_pp_microbatches,
            rdma_min_tensor_bytes=rdma_min_tensor_bytes,
        )
        batch_plan = batch_plans[dp_rank]
        if failure == "read":
            # The worker no longer has the samples: the leader's read raises.
            asyncio.run(
                worker.worker.release_groups([group.group_id for group in _groups()])
            )
        packer = _CountingPacker(
            _packer(),
            fail_at_call=num_pp_microbatches + 1 if failure == "pack" else None,
        )
        # The trainer's state that `Trainer._build_microbatch_groups` uses.
        trainer = object.__new__(Trainer)
        trainer._is_replica_leader = is_leader
        trainer._replica_batch_plans = deque([batch_plan] if is_leader else [])
        trainer._started_read = None
        trainer._read_thread = ThreadPoolExecutor(max_workers=1)
        trainer._rollout_workers = [worker] if is_leader else None
        trainer._microbatch_packer = packer
        trainer._replica_group = replica_group
        trainer.engine = SimpleNamespace(device=torch.device("cpu"))
        if start_early and is_leader:
            asyncio.run(trainer.start_reading_training_samples())
        microbatch_groups = asyncio.run(
            trainer._build_microbatch_groups(
                num_microbatch_groups=len(batch_plans[dp_rank])
            )
        )
        groups, num_packed_when_taken = [], []
        try:
            for group in microbatch_groups:
                groups.append(group)
                num_packed_when_taken.append(packer.num_calls)
            times = microbatch_groups.times
        except Exception as error:
            Path(result_dir, f"{rank}.error").write_text(
                f"{type(error).__name__}: {error}\n{len(groups)}"
            )
        else:
            # This process's reader transport exists once it has read by RDMA.
            read_by_rdma = rdma_object._reader is not None
            torch.save(
                (
                    groups,
                    num_packed_when_taken,
                    times["pack_microbatches"],
                    times["read_training_samples"],
                    read_by_rdma,
                ),
                Path(result_dir, f"{rank}.pt"),
            )
    finally:
        dist.destroy_process_group()
        for transport_state in (rdma_object._owner, rdma_object._reader):
            if transport_state is not None:
                transport_state[0].close()


class _CountingPacker:
    """`packer`, counting its `pack` calls; with `fail_at_call`, that call raises."""

    def __init__(self, packer: MicrobatchPacker, *, fail_at_call: int | None) -> None:
        self._packer = packer
        self._fail_at_call = fail_at_call
        self.num_calls = 0

    def pack(self, samples):
        self.num_calls += 1
        if self.num_calls == self._fail_at_call:
            raise ValueError("packing failed")
        return self._packer.pack(samples)


def _spawn_ranks(
    tmp_path: Path,
    *,
    layout: dict[str, int],
    num_pp_microbatches: int = 1,
    failure: str | None = None,
    rdma_min_tensor_bytes: int | None = None,
    start_early: bool = False,
) -> int:
    world_size = (
        layout["pp_degree"]
        * layout["dp_degree"]
        * layout["cp_degree"]
        * layout["tp_degree"]
    )
    mp.spawn(
        _run_rank,
        args=(
            world_size,
            str(tmp_path / "init"),
            str(tmp_path),
            layout,
            num_pp_microbatches,
            failure,
            rdma_min_tensor_bytes,
            start_early,
        ),
        nprocs=world_size,
        join=True,
    )
    return world_size


# By value and by RDMA differ only in the leader's read, which the in-process leader test below
# covers for both, so each layout spawns its ranks once, with one of the two. pp2_tp2's leaders
# start their reads first, as read-ahead does; dp2_tp2's read when the groups are built.
@pytest.mark.parametrize(
    (
        "layout",
        "num_pp_microbatches",
        "ranks_by_dp_rank",
        "rdma_min_tensor_bytes",
        "start_early",
    ),
    [
        (
            dict(pp_degree=1, dp_degree=2, cp_degree=1, tp_degree=2),
            1,
            [[0, 1], [2, 3]],
            None,
            False,
        ),
        (
            dict(pp_degree=2, dp_degree=1, cp_degree=1, tp_degree=2),
            2,
            [[0, 1, 2, 3]],
            _RDMA_MIN_TENSOR_BYTES,
            True,
        ),
    ],
    ids=["dp2_tp2_by_value", "pp2_tp2_rdma_started"],
)
def test_every_rank_trains_on_its_batch_plan_packed_in_plan_order(
    tmp_path: Path,
    layout: dict[str, int],
    num_pp_microbatches: int,
    ranks_by_dp_rank: list[list[int]],
    rdma_min_tensor_bytes: int | None,
    start_early: bool,
) -> None:
    """Every rank of a DP replica (the trainer's (pp, dp, cp, tp) layout) trains on its
    batch plan packed in plan order from the full groups, and reports its leader's read and packing
    times. The leader packs group i + 1 only once group i - 1 was taken: one group ahead, as lazy
    groups need."""
    world_size = _spawn_ranks(
        tmp_path,
        layout=layout,
        num_pp_microbatches=num_pp_microbatches,
        rdma_min_tensor_bytes=rdma_min_tensor_bytes,
        start_early=start_early,
    )

    batch_plans, _ = _batch_plans_and_worker(
        dp_degree=layout["dp_degree"], num_pp_microbatches=num_pp_microbatches
    )
    for dp_rank, ranks in enumerate(ranks_by_dp_rank):
        expected = _reference_packed_batch_plan(batch_plans[dp_rank])
        assert all(len(group) == num_pp_microbatches for group in expected)
        times_by_rank, read_by_rdma_by_rank, num_packed_by_rank = {}, {}, {}
        for rank in ranks:
            (
                microbatch_groups,
                num_packed_by_rank[rank],
                *times_by_rank[rank],
                read_by_rdma_by_rank[rank],
            ) = torch.load(tmp_path / f"{rank}.pt", weights_only=False)
            _assert_microbatches_equal(microbatch_groups, expected)
        # When it took group i, the leader had packed groups 0..i + 1 and no more; the other
        # ranks pack nothing.
        assert num_packed_by_rank == {
            rank: [
                min(index + 2, len(expected)) * num_pp_microbatches
                if rank == ranks[0]
                else 0
                for index in range(len(expected))
            ]
            for rank in ranks
        }
        # Only the leader reads, by RDMA when it is on.
        assert read_by_rdma_by_rank == {
            rank: rank == ranks[0] and rdma_min_tensor_bytes is not None
            for rank in ranks
        }
        leader_pack_s, leader_read_s = times_by_rank[ranks[0]]
        assert leader_pack_s > 0 and leader_read_s > 0
        assert all(
            times == [leader_pack_s, leader_read_s] for times in times_by_rank.values()
        )
    assert sorted(path.name for path in tmp_path.glob("*.pt")) == sorted(
        f"{rank}.pt" for rank in range(world_size)
    )


@pytest.mark.parametrize(
    ("failure", "leader_error"), [("read", "KeyError"), ("pack", "ValueError")]
)
def test_a_leader_that_fails_to_read_or_pack_fails_every_rank_of_its_replica(
    tmp_path: Path, failure: str, leader_error: str
) -> None:
    """A leader whose read fails (at its first group) or whose packing fails (at its second
    group, which it packs before the engine takes the first) raises, and the other ranks of its
    replica raise its error at that group instead of waiting. The leaders start their reads first,
    as read-ahead does."""
    _spawn_ranks(
        tmp_path,
        layout=dict(pp_degree=1, dp_degree=2, cp_degree=1, tp_degree=2),
        failure=failure,
        start_early=True,
    )

    failed_group = {"read": 0, "pack": 1}[failure]
    for rank in range(4):
        error, groups_taken = (tmp_path / f"{rank}.error").read_text().rsplit("\n", 1)
        assert int(groups_taken) == 0
        if rank in (0, 2):  # the leaders
            assert error.startswith(leader_error)
        else:
            assert error.startswith(
                "RuntimeError: The DP replica's leader failed to read or pack microbatch "
                f"group {failed_group}"
            )
            assert leader_error in error


@pytest.mark.parametrize(
    "rdma_min_tensor_bytes", [None, _RDMA_MIN_TENSOR_BYTES], ids=["by_value", "rdma"]
)
def test_a_leader_takes_only_its_training_samples_from_each_worker_in_one_call(
    monkeypatch, rdma_min_tensor_bytes: int | None
) -> None:
    """Rollout worker 0 keeps the samples of the even groups, worker 1 those of the odd groups.
    Each leader takes the samples in its batch plan, one call per worker, all in flight together;
    with RDMA, each reply is one RDMA object read in one read (one registered buffer, one
    transfer). It packs exactly what it packs from the full groups."""
    transport = use_loopback_rdma(monkeypatch)
    rollout_workers = [
        LocalRolloutWorker(rank=rank, rdma_min_tensor_bytes=rdma_min_tensor_bytes)
        for rank in range(2)
    ]
    plan = _plan(
        [
            rollout_workers[group.group_id % 2].store_training_samples(group)
            for group in _groups()
        ],
        dp_degree=2,
        num_pp_microbatches=1,
    )

    def num_pool_chunks() -> int:
        # By value, no worker starts its RDMA owner.
        return 0 if rdma_object._owner is None else len(rdma_object._owner[2]._chunks)

    for batch_plan in _batch_plans(plan, dp_degree=2):
        expected = _reference_packed_batch_plan(batch_plan)
        for worker in rollout_workers:
            worker.get_calls.clear()
        transport.reads.clear()
        num_registrations = len(transport.registered_sizes)
        num_pool_chunks_before = num_pool_chunks()
        training_samples = asyncio.run(
            read_training_samples(rollout_workers, batch_plan)
        )

        _assert_microbatches_equal(_leader_microbatch_groups(training_samples), expected)
        # One call per worker, naming only the batch plan's samples it keeps, in plan order.
        specs = [spec for group in batch_plan for row in group for spec in row]
        sample_ids_by_worker_rank = {
            worker_rank: [
                spec.rollout_id for spec in specs if spec.worker_rank == worker_rank
            ]
            for worker_rank in range(2)
        }
        assert all(sample_ids_by_worker_rank.values())
        assert [worker.get_calls for worker in rollout_workers] == [
            [sample_ids_by_worker_rank[worker_rank]] for worker_rank in range(2)
        ]
        num_rdma_reads = 0 if rdma_min_tensor_bytes is None else 2
        assert len(transport.reads) == num_rdma_reads
        # Each read registers one buffer; a new pool chunk is a worker's registration.
        num_new_pool_chunks = num_pool_chunks() - num_pool_chunks_before
        assert len(transport.registered_sizes) == (
            num_registrations + num_new_pool_chunks + num_rdma_reads
        )


def _leader_microbatch_groups(
    training_samples: list[list[list]],
) -> list[list[TrainingMicrobatch]]:
    """The microbatch groups of a replica of one rank, its leader, from its samples."""
    return list(
        MicrobatchGroups(
            training_samples,
            num_microbatch_groups=len(training_samples),
            microbatch_packer=_packer(),
            replica_group=None,
            device=torch.device("cpu"),
        )
    )


def test_a_rank_preprocesses_the_next_group_on_a_thread_while_the_engine_trains(
    monkeypatch,
) -> None:
    """Turning image files into pixel values takes the CPU for a while (a 4096 px PNG decodes in
    ~0.1 s), so each rank does it for group i + 1 on a thread while the engine trains on group
    i, not on the engine's thread when the engine asks for group i + 1."""
    [batch_plan], worker = _batch_plans_and_worker(dp_degree=1, num_pp_microbatches=1)
    training_samples = asyncio.run(read_training_samples([worker], batch_plan))
    assert len(training_samples) >= 2
    preprocessing_threads = []
    second_group_started = threading.Event()
    preprocess_images = TrainingMicrobatch.preprocess_images

    def recording_preprocess_images(microbatch):
        preprocessing_threads.append(threading.current_thread())
        if len(preprocessing_threads) == 2:  # one microbatch per group
            second_group_started.set()
        return preprocess_images(microbatch)

    monkeypatch.setattr(
        TrainingMicrobatch, "preprocess_images", recording_preprocess_images
    )
    microbatch_groups = iter(
        MicrobatchGroups(
            training_samples,
            num_microbatch_groups=len(training_samples),
            microbatch_packer=_packer(),
            replica_group=None,
            device=torch.device("cpu"),
        )
    )

    next(microbatch_groups)  # The engine takes group 0 and trains on it.
    assert second_group_started.wait(timeout=10)
    list(microbatch_groups)
    assert len(preprocessing_threads) == len(training_samples)
    assert threading.current_thread() not in preprocessing_threads


@pytest.mark.parametrize("kind", ["loss", "routing"])
def test_a_leader_raises_when_a_microbatch_packs_other_token_counts_than_its_samples(
    monkeypatch, kind: str
) -> None:
    """The step's loss normalizer is the samples' token counts summed (`TrainingBatchPlan`): a
    sample that counts one token more than it packs to fails its microbatch."""
    [batch_plan], worker = _batch_plans_and_worker(dp_degree=1, num_pp_microbatches=1)
    last_group = len(batch_plan) - 1
    miscounted_id = batch_plan[last_group][0][0].rollout_id
    counts_field = f"{kind}_token_counts"
    get_training_samples = worker.worker.get_training_samples

    def get_miscounted_training_samples(sample_ids):
        return [
            dataclasses.replace(
                sample,
                **{
                    counts_field: tuple(
                        count + 1 for count in getattr(sample, counts_field)
                    )
                },
            )
            if sample.rollout_id == miscounted_id
            else sample
            for sample in get_training_samples(sample_ids)
        ]

    monkeypatch.setattr(
        worker.worker, "get_training_samples", get_miscounted_training_samples
    )
    training_samples = asyncio.run(read_training_samples([worker], batch_plan))

    with pytest.raises(
        ValueError,
        match=f"microbatch 0 of microbatch group {last_group} packs {kind} token counts",
    ):
        _leader_microbatch_groups(training_samples)


class _FakeRolloutWorker:
    """Stands in for a rollout worker's actor handle: the sample of id `RolloutTurnID(0, i, 0)`
    has `index` i and counts one loss token and one routing token."""

    def __init__(self) -> None:
        self.get_training_samples = SimpleNamespace(call_one=self._get)

    async def _get(self, *, sample_ids: list[RolloutTurnID]) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                rollout_id=sample_id,
                index=sample_id.rollout_id,
                loss_token_counts=(1,),
                routing_token_counts=(1,),
            )
            for sample_id in sample_ids
        ]


# Where `fake_batch_plan`'s samples are: set it as the trainer's `_rollout_workers`.
fake_rollout_workers = [_FakeRolloutWorker()]


def fake_batch_plan(microbatch_groups: list[list[list[int]]]) -> list[list[list]]:
    """A batch plan whose samples have the given indices, read from rollout worker 0 of
    `fake_rollout_workers`."""
    return [
        [
            [
                SimpleNamespace(
                    rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
                    worker_rank=0,
                )
                for index in microbatch
            ]
            for microbatch in group
        ]
        for group in microbatch_groups
    ]

