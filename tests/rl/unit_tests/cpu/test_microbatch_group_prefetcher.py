# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Each trainer DP replica's leader reads the rollouts its column of the training batch plan names,
packs the column and broadcasts it to the replica's other ranks (`MicrobatchGroupPrefetcher`):
every rank must train on exactly its column's microbatches packed in plan order from the full
groups."""

from __future__ import annotations

import contextvars
import copy
import dataclasses
import threading
import time
import weakref
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.rl.controller.controller import Controller
from torchtitan.rl.rollout.rollout_group_ref import RolloutGroupRef
from torchtitan.rl.rollout.types import (
    RolloutGroup,
    RolloutGroupMetadata,
    RolloutTurnID,
)
from torchtitan.rl.trainer.microbatch_group_prefetcher import (
    _NUM_MICROBATCH_GROUPS_PREFETCHED,
    MicrobatchGroupPrefetcher,
    ReplicaColumn,
)
from torchtitan.rl.trainer.trainer import build_dp_replica_group
from torchtitan.rl.trainer.training_batch_builder import (
    MicrobatchPacker,
    TrainingBatchBuilder,
    TrainingBatchPlan,
    TrainingMicrobatch,
)
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
)

from tests.rl.unit_tests.cpu.test_rollout_group_ref import LocalRolloutWorker
from tests.rl.unit_tests.cpu.test_training_sample_spec import _NAN, _rollout
from tests.rl.unit_tests.cpu.transport.rdma_loopback import use_loopback_rdma

_SEQ_LEN = 16
_NUM_TOKENS_PER_MICROBATCH = 32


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
    )


def _plan_columns(
    *, dp_degree: int, num_pp_microbatches: int
) -> tuple[list[ReplicaColumn], list[LocalRolloutWorker]]:
    """Plan `_groups()` with the training batch builder, keep them in a rollout worker, and cut each DP rank's
    column as the controller does. Also returns the workers the columns' refs name."""
    plan = _plan(dp_degree=dp_degree, num_pp_microbatches=num_pp_microbatches)
    worker = LocalRolloutWorker()
    columns = _columns(
        plan,
        {group.group_id: worker.store_group(group) for group in _groups()},
        dp_degree=dp_degree,
    )
    return columns, [worker]


def _columns(
    plan: TrainingBatchPlan,
    rollout_group_refs_by_id: dict[int, RolloutGroupRef],
    *,
    dp_degree: int,
) -> list[ReplicaColumn]:
    """Cut each DP rank's column of `plan` as the controller does."""
    controller = SimpleNamespace(
        trainer_dp_degree=dp_degree, _rollout_group_refs_by_id=rollout_group_refs_by_id
    )
    return Controller._replica_columns(controller, plan)


def _plan(*, dp_degree: int, num_pp_microbatches: int) -> TrainingBatchPlan:
    """Plan `_groups()` with the training batch builder."""
    training_batch_builder = TrainingBatchBuilder.Config().build(
        num_tokens_per_microbatch_per_dp_rank=_NUM_TOKENS_PER_MICROBATCH,
        max_context_length=_SEQ_LEN,
        num_prompts_per_train_step=4,
        dp_degree=dp_degree,
        num_pp_microbatches=num_pp_microbatches,
    )
    # The 4th group completes the step.
    [*_, (batch, _)] = [
        training_batch_builder.add_group(
            rollout_group_metadata=RolloutGroupMetadata.from_group(group)
        )
        for group in _groups()
    ]
    assert batch is not None
    return batch


def _reference_packed_column(column: ReplicaColumn) -> list[list[TrainingMicrobatch]]:
    """The column packed in plan order from the full groups: each spec's sample built
    from its full group, then each microbatch packed."""
    builder = TrainingSampleBuilder.Config().build()
    full_groups = {group.group_id: group for group in _groups()}
    samples = iter(
        builder.build_training_samples(
            training_sample_specs=[spec],
            rollout_group=full_groups[spec.rollout_id.group_id],
        )[0]
        for group in column.microbatch_groups
        for specs in group
        for spec in specs
    )
    packer = _packer()
    return [
        [packer.pack([next(samples) for _ in specs]) for specs in group]
        for group in column.microbatch_groups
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
    break_leader_column: bool,
    start_early: bool,
) -> None:
    """One trainer rank: join its DP replica's gloo group, take its microbatch groups, and save
    them (or the error it raised) to `result_dir`. With `start_early`, every rank starts its
    prefetcher before taking them, as read-ahead does."""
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
        columns, rollout_workers = _plan_columns(
            dp_degree=layout["dp_degree"], num_pp_microbatches=num_pp_microbatches
        )
        column = columns[dp_rank] if is_leader else None
        if column is not None and break_leader_column:
            # Without its rollouts, build_training_samples raises on the leader's first group.
            column = dataclasses.replace(column, rollout_group_refs=[])
        prefetcher = MicrobatchGroupPrefetcher(
            num_microbatch_groups=len(columns[dp_rank].microbatch_groups),
            replica_group=replica_group,
            column=column,
            training_sample_builder=TrainingSampleBuilder.Config().build(),
            microbatch_packer=_packer(),
            rollout_workers=rollout_workers if is_leader else None,
        )
        try:
            if start_early:
                prefetcher.start()
            microbatch_groups = list(prefetcher)
        except Exception as error:
            Path(result_dir, f"{rank}.error").write_text(
                f"{type(error).__name__}: {error}"
            )
        else:
            torch.save(
                (microbatch_groups, prefetcher.pack_s, prefetcher.read_s),
                Path(result_dir, f"{rank}.pt"),
            )
    finally:
        dist.destroy_process_group()


def _spawn_ranks(
    tmp_path: Path,
    *,
    layout: dict[str, int],
    num_pp_microbatches: int = 1,
    break_leader_column: bool = False,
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
            break_leader_column,
            start_early,
        ),
        nprocs=world_size,
        join=True,
    )
    return world_size


@pytest.mark.parametrize(
    ("layout", "num_pp_microbatches", "ranks_by_dp_rank", "start_early"),
    [
        (
            dict(pp_degree=1, dp_degree=2, cp_degree=1, tp_degree=2),
            1,
            [[0, 1], [2, 3]],
            False,
        ),
        (
            dict(pp_degree=2, dp_degree=1, cp_degree=1, tp_degree=2),
            2,
            [[0, 1, 2, 3]],
            False,
        ),
        # Read-ahead: every rank starts its prefetcher before the engine takes the groups.
        (
            dict(pp_degree=2, dp_degree=1, cp_degree=1, tp_degree=2),
            2,
            [[0, 1, 2, 3]],
            True,
        ),
    ],
    ids=["dp2_tp2", "pp2_tp2", "pp2_tp2_started"],
)
def test_every_rank_trains_on_its_column_packed_in_plan_order(
    tmp_path: Path,
    layout: dict[str, int],
    num_pp_microbatches: int,
    ranks_by_dp_rank: list[list[int]],
    start_early: bool,
) -> None:
    """Every rank of a DP replica (the trainer's (pp, dp, cp, tp) layout) trains on its
    column packed in plan order from the full groups, and reports its leader's read and packing
    times."""
    world_size = _spawn_ranks(
        tmp_path,
        layout=layout,
        num_pp_microbatches=num_pp_microbatches,
        start_early=start_early,
    )

    columns, _ = _plan_columns(
        dp_degree=layout["dp_degree"], num_pp_microbatches=num_pp_microbatches
    )
    for dp_rank, ranks in enumerate(ranks_by_dp_rank):
        expected = _reference_packed_column(columns[dp_rank])
        assert all(len(group) == num_pp_microbatches for group in expected)
        times_by_rank = {}
        for rank in ranks:
            microbatch_groups, *times_by_rank[rank] = torch.load(
                tmp_path / f"{rank}.pt", weights_only=False
            )
            _assert_microbatches_equal(microbatch_groups, expected)
        leader_pack_s, leader_read_s = times_by_rank[ranks[0]]
        assert leader_pack_s > 0 and leader_read_s > 0
        assert all(
            times == [leader_pack_s, leader_read_s] for times in times_by_rank.values()
        )
    assert sorted(path.name for path in tmp_path.glob("*.pt")) == sorted(
        f"{rank}.pt" for rank in range(world_size)
    )


@pytest.mark.parametrize("start_early", [False, True], ids=["", "started"])
def test_a_leader_that_fails_to_pack_fails_every_rank_of_its_replica(
    tmp_path: Path, start_early: bool
) -> None:
    _spawn_ranks(
        tmp_path,
        layout=dict(pp_degree=1, dp_degree=2, cp_degree=1, tp_degree=2),
        break_leader_column=True,
        start_early=start_early,
    )

    for rank in range(4):
        error = (tmp_path / f"{rank}.error").read_text()
        if rank in (0, 2):  # the leaders
            assert error.startswith("KeyError")
        else:
            assert error.startswith("RuntimeError: The DP replica's leader failed")
            assert "KeyError" in error


def test_a_leader_reads_only_its_rollouts_from_the_workers(monkeypatch) -> None:
    """With some groups kept as RDMA objects and the others as Python objects, each leader reads
    the rollouts its column names (all reads together, before its first group) and packs exactly
    what it packs from the full groups."""
    transport = use_loopback_rdma(monkeypatch)
    rollout_workers = [
        LocalRolloutWorker(rank=0, rdma_min_group_bytes=1),
        LocalRolloutWorker(rank=1),
    ]
    plan = _plan(dp_degree=2, num_pp_microbatches=1)
    # Even group ids stay in worker 0 as RDMA objects, odd ones as Python objects in worker 1.
    refs_by_id = {
        group.group_id: rollout_workers[group.group_id % 2].store_group(group)
        for group in _groups()
    }

    for column in _columns(plan, refs_by_id, dp_degree=2):
        rdma_refs = [ref for ref in column.rollout_group_refs if ref.group_id % 2 == 0]
        assert rdma_refs and len(rdma_refs) < len(column.rollout_group_refs)
        expected = _reference_packed_column(column)
        transport.reads.clear()
        for worker in rollout_workers:
            worker.get_calls.clear()
        prefetcher = MicrobatchGroupPrefetcher(
            num_microbatch_groups=len(column.microbatch_groups),
            replica_group=None,
            column=column,
            training_sample_builder=TrainingSampleBuilder.Config().build(),
            microbatch_packer=_packer(),
            rollout_workers=rollout_workers,
        )

        _assert_microbatches_equal(list(prefetcher), expected)
        assert prefetcher.read_bytes == sum(ref.num_bytes for ref in rdma_refs)
        assert prefetcher.read_s > 0
        # One read per selected rollout and image file, one call to the other worker.
        assert len(transport.reads) == sum(len(ref.rdma_objects()) for ref in rdma_refs)
        assert rollout_workers[0].get_calls == []
        [groups] = rollout_workers[1].get_calls
        assert groups == [
            (ref.group_id, ref.rollout_ids)
            for ref in column.rollout_group_refs
            if ref.group_id % 2 == 1
        ]


def test_a_leader_whose_read_fails_raises_from_the_prefetcher(monkeypatch) -> None:
    transport = use_loopback_rdma(monkeypatch)
    worker = LocalRolloutWorker(rdma_min_group_bytes=1)
    plan = _plan(dp_degree=1, num_pp_microbatches=1)
    [column] = _columns(
        plan,
        {group.group_id: worker.store_group(group) for group in _groups()},
        dp_degree=1,
    )
    transport.fail_reads = True
    prefetcher = MicrobatchGroupPrefetcher(
        num_microbatch_groups=len(column.microbatch_groups),
        replica_group=None,
        column=column,
        training_sample_builder=TrainingSampleBuilder.Config().build(),
        microbatch_packer=_packer(),
        rollout_workers=[worker],
    )

    with pytest.raises(RuntimeError, match="peer unreachable"):
        list(prefetcher)


# The rollout worker `fake_column`'s ref names: pass it as the prefetcher's `rollout_workers`.
fake_rollout_workers = [LocalRolloutWorker()]


def fake_column(microbatch_groups: list[list[list[int]]]) -> ReplicaColumn:
    """A column whose specs `fake_training_sample_builder` turns into the given ints, all from
    one empty rollout group (in `fake_rollout_workers`)."""
    return ReplicaColumn(
        microbatch_groups=[
            [
                [
                    SimpleNamespace(
                        rollout_id=RolloutTurnID(
                            group_id=0, rollout_id=index, turn_id=0
                        )
                    )
                    for index in microbatch
                ]
                for microbatch in group
            ]
            for group in microbatch_groups
        ],
        rollout_group_refs=[
            fake_rollout_workers[0].store_group(RolloutGroup(group_id=0, rollouts=[]))
        ],
    )


fake_training_sample_builder = SimpleNamespace(
    build_training_samples=lambda *, training_sample_specs, rollout_group: [
        spec.rollout_id.rollout_id for spec in training_sample_specs
    ]
)


def _counting_prefetcher(
    num_groups: int, packed: list[int], *, pack=None
) -> MicrobatchGroupPrefetcher:
    """A prefetcher on a replica of one rank whose packer records each group it packs."""

    def default_pack(samples: list[int]) -> SimpleNamespace:
        [index] = samples
        packed.append(index)
        return SimpleNamespace(preprocess_images=lambda: index)

    return MicrobatchGroupPrefetcher(
        num_microbatch_groups=num_groups,
        replica_group=None,
        column=fake_column([[[index]] for index in range(num_groups)]),
        training_sample_builder=fake_training_sample_builder,
        microbatch_packer=SimpleNamespace(
            pack_planned=lambda specs, samples: (pack or default_pack)(samples)
        ),
        rollout_workers=fake_rollout_workers,
    )


def test_prefetcher_yields_in_order_and_packs_two_groups_ahead() -> None:
    packed: list[int] = []
    prefetcher = _counting_prefetcher(6, packed)

    assert len(prefetcher) == 6
    for [index] in prefetcher:
        # Wait for the expected group, then 20 ms more, so a group packed too far ahead shows.
        expected = min(index + _NUM_MICROBATCH_GROUPS_PREFETCHED, 5)
        deadline = time.monotonic() + 5
        while max(packed) < expected and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.02)
        assert max(packed) == expected
    assert packed == list(range(6))


def test_a_started_prefetcher_makes_the_groups_ahead_before_the_first_pass() -> None:
    packed: list[int] = []
    prefetcher = _counting_prefetcher(5, packed)

    prefetcher.start()
    deadline = time.monotonic() + 10
    while (
        len(packed) < _NUM_MICROBATCH_GROUPS_PREFETCHED and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    time.sleep(0.05)

    # Only the groups the pass would have made ahead of the first wait; the pass continues them.
    assert packed == list(range(_NUM_MICROBATCH_GROUPS_PREFETCHED))
    assert list(prefetcher) == [[0], [1], [2], [3], [4]]
    assert packed == [0, 1, 2, 3, 4]


def test_closing_a_started_prefetcher_cancels_its_queued_reads() -> None:
    packed: list[int] = []
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def pack(samples: list[int]) -> SimpleNamespace:
        [index] = samples
        started.set()
        release.wait(timeout=10)
        packed.append(index)
        finished.set()
        return SimpleNamespace(preprocess_images=lambda: index)

    prefetcher = _counting_prefetcher(5, [], pack=pack)
    prefetcher.start()
    # Group 0 is running before the close, so only group 1 is still queued.
    assert started.wait(timeout=10)
    prefetcher.close()
    release.set()
    assert finished.wait(timeout=10)
    time.sleep(0.05)  # A still-queued group 1 would run now.

    # Group 0 was running and finishes; group 1 was queued and never runs.
    assert packed == [0]


def test_prefetch_thread_sees_the_callers_context() -> None:
    step = contextvars.ContextVar("step")
    step.set(7)
    threads = []

    def pack(samples: list[int]) -> SimpleNamespace:
        threads.append(threading.current_thread())
        return SimpleNamespace(preprocess_images=lambda: step.get())

    assert list(_counting_prefetcher(1, [], pack=pack)) == [[7]]
    assert threads[0] is not threading.main_thread()


def test_prefetcher_skips_queued_groups_when_training_stops() -> None:
    packed: list[int] = []
    group_1_started, group_1_done = threading.Event(), threading.Event()

    def pack(samples: list[int]) -> SimpleNamespace:
        [index] = samples
        if index == 1:
            group_1_started.set()
            time.sleep(0.2)
        packed.append(index)
        if index == 1:
            group_1_done.set()
        return SimpleNamespace(preprocess_images=lambda: index)

    iterator = iter(_counting_prefetcher(3, packed, pack=pack))

    assert next(iterator) == [0]
    assert group_1_started.wait(timeout=5)
    # Group 1 is packing and group 2 is queued: closing cancels group 2.
    iterator.close()
    assert group_1_done.wait(timeout=5)
    time.sleep(0.05)
    assert packed == [0, 1]


def test_the_leader_frees_each_rollout_group_before_the_next_is_built() -> None:
    """The column's rollouts and their samples (copies) are never all alive at once on the
    leader: each rollout group read goes as soon as its samples exist."""
    # One array of each group read, as a stand-in for the group (a slotted dataclass takes no
    # weak references).
    array_refs: list[weakref.ref] = []
    num_alive_at_build = []

    class _CountingBuilder(TrainingSampleBuilder):
        def build_training_samples(self, *, training_sample_specs, rollout_group):
            array = rollout_group.rollouts[0].turns[0].completion_token_ids
            array_refs.append(weakref.ref(array))
            del array
            num_alive_at_build.append(
                sum(array_ref() is not None for array_ref in array_refs)
            )
            return super().build_training_samples(
                training_sample_specs=training_sample_specs,
                rollout_group=rollout_group,
            )

    class _CopyingWorker(LocalRolloutWorker):
        # A copy per fetch, as from the actor, so the store's group doesn't keep it alive.
        async def _get_rollouts(self, *, groups):
            return copy.deepcopy(await super()._get_rollouts(groups=groups))

    builder = _CountingBuilder(TrainingSampleBuilder.Config())
    worker = _CopyingWorker()
    refs, specs = [], []
    for group in _groups()[:3]:
        rollout_group_metadata = RolloutGroupMetadata.from_group(group)
        specs += builder.plan_training_samples(
            rollout_group=rollout_group_metadata.group,
            turn_lengths=rollout_group_metadata.turn_lengths,
            num_mtp_layers=0,
        ).training_sample_specs
        refs.append(worker.store_group(group))
    prefetcher = MicrobatchGroupPrefetcher(
        num_microbatch_groups=1,
        replica_group=None,
        column=ReplicaColumn(microbatch_groups=[[specs]], rollout_group_refs=refs),
        training_sample_builder=builder,
        microbatch_packer=SimpleNamespace(
            pack_planned=lambda specs, samples: SimpleNamespace(
                preprocess_images=lambda: len(samples)
            )
        ),
        rollout_workers=[worker],
    )

    assert list(prefetcher) == [[len(specs)]]
    # Each build sees the groups built before it gone.
    assert num_alive_at_build == [1, 1, 1]


class _MaskedSampleBuilder(TrainingSampleBuilder):
    """Builds samples that mask their last completion token, which the specs count."""

    def _build_training_sample(self, spec, rollout, **kwargs) -> TrainingSample:
        sample = super()._build_training_sample(spec, rollout, **kwargs)
        loss_mask = sample.loss_mask.copy()
        loss_mask[-1] = False
        return dataclasses.replace(sample, loss_mask=loss_mask)


class _LongerSampleBuilder(TrainingSampleBuilder):
    """Builds samples one masked token longer than their specs."""

    def _build_training_sample(self, spec, rollout, **kwargs) -> TrainingSample:
        sample = super()._build_training_sample(spec, rollout, **kwargs)
        return dataclasses.replace(
            sample,
            token_ids=np.append(sample.token_ids, 0),
            loss_mask=np.append(sample.loss_mask, False),
            logprobs=np.append(sample.logprobs, np.float32(0)),
            advantage=np.append(sample.advantage, np.float32(0)),
        )


@pytest.mark.parametrize(
    "builder_class",
    [_MaskedSampleBuilder, _LongerSampleBuilder],
    ids=["mask", "length"],
)
def test_the_leader_raises_when_a_sample_disagrees_with_its_spec(builder_class) -> None:
    """The leader checks each sample against its spec: the trainer divides the loss by the
    specs' counts summed, so a sample whose loss mask drifts would silently rescale the loss,
    and a longer one overfills the microbatch the specs planned (here, exactly full)."""
    builder = builder_class(TrainingSampleBuilder.Config())
    group = _groups()[0]
    worker = LocalRolloutWorker()
    rollout_group_metadata = RolloutGroupMetadata.from_group(group)
    [spec, *_] = builder.plan_training_samples(
        rollout_group=rollout_group_metadata.group,
        turn_lengths=rollout_group_metadata.turn_lengths,
        num_mtp_layers=0,
    ).training_sample_specs
    prefetcher = MicrobatchGroupPrefetcher(
        num_microbatch_groups=1,
        replica_group=None,
        column=ReplicaColumn(
            microbatch_groups=[[[spec]]],
            rollout_group_refs=[worker.store_group(group)],
        ),
        training_sample_builder=builder,
        # The spec's labels fill the microbatch.
        microbatch_packer=MicrobatchPacker.Config().build(
            num_tokens_per_microbatch_per_dp_rank=spec.num_tokens - 1,
            max_context_length=spec.num_tokens - 1,
            pad_id=0,
            temperature=1.0,
            num_topk_logprobs=0,
            replays_kept_sets=False,
            vision_processor=None,
        ),
        rollout_workers=[worker],
    )

    with pytest.raises(ValueError, match="rollout_to_training_sample_specs"):
        list(prefetcher)
