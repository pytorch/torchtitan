# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import asyncio
import itertools
import logging
import math
import random
import traceback
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.renderer import RendererConfig

from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import Configurable
from torchtitan.observability import structured_logger as sl
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.data import RLDataset, RolloutDataLoader
from torchtitan.rl.rollout.message_env import MessageEnv
from torchtitan.rl.rollout.metrics import compute_rollout_metrics
from torchtitan.rl.rollout.recorder import RolloutSampleRecorder
from torchtitan.rl.rollout.rubric import Rubric, RubricOutput
from torchtitan.rl.rollout.token_env import TokenEnv
from torchtitan.rl.rollout.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
    TrainingSampleGroup,
    TrainingSampleSpec,
)
from torchtitan.rl.rollout.types import (
    error_entry,
    GenerateFn,
    ReleaseSessionFn,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)
from torchtitan.rl.transport import rdma_object
from torchtitan.rl.transport.rdma_object import RDMAObject
from torchtitan.tools.garbage_collector import GarbageCollector

if TYPE_CHECKING:
    from renderers import Renderer

    from torchtitan.rl.actors.system import ActorSystem, RolloutWorkersHandle

    # Type-only: importing the generator module here would pull in vLLM at import time.
    from torchtitan.rl.generator.types import RequestSampling


logger = logging.getLogger(__name__)


class TrainingSampleBuildError(Exception):
    """A rollout worker failed to build a training group's samples, e.g. from a turn that breaks
    the `split_prompt` contract. A bug in the rollouter or env, which later groups would hit too,
    so it ends the run: the controller drops a group that fails to run, but not this one
    (`Controller._rollout_loop`)."""


class Rollouter(Configurable):
    """Turns a problem (train/val datasets and a rollout worker config) into scored rollouts, the
    RL training data.

    Like a `Dataloader` turns a `Dataset` into training batches, a `Rollouter`
    turns a problem into rollouts: its worker builds the envs, drives them against the inference engine
    (via a `generate_fn` the controller provides), and scores the results with `score_group`.

    The flow for one prompt group: the controller passes a `generate_fn` callable; each rollout
    drives its own calls, so the generator runs a whole group's calls together in one continuous
    batch.

        index, sample = rollouter.get_training_sample()
        # One worker runs and scores the group, then builds its training samples: it keeps them
        # and returns their specs.
        training_sample_group = await rollouter.run_group_rollouts(
            generate_fn=generate_fn, release_session_fn=release_session_fn,
            sample=sample, group_id=index,
            group_size=N, sampling=sampling, is_validation=False)

    Example:
        rollouter = Rollouter.Config(
            training_dataloader=IterableRolloutDataLoader.Config(
                dataset=MyDataset.Config()
            ),
            validation_dataset=MyDataset.Config(),
            worker=MessageEnvRolloutWorker.Config(
                rubric=Rubric.Config(
                    reward_fns=[RewardCorrect.Config(), RewardFormat.Config(weight=0.3)]
                ),
                message_env=MyEnv.Config(),
                token_env=TokenEnv.Config(max_rollout_tokens=32768),
            ),
        ).build(max_rollouts_in_flight=256)

    Customization:
        Rollouter supports customization at several levels:
          - Sample source: provide source configs for training and validation.
          - Group execution, coarse: override `run_group_rollouts` for your own
            orchestration. A group must come from a pool worker's `run_group` endpoint
            (`self.workers.by_worker[i].run_group.call_one(...)`): unlike
            `BaseRolloutWorker.run_group`, the endpoint also records the group, builds a training
            group's samples, keeps them in that worker for the trainer DP replica leaders, and
            returns the `TrainingSampleGroup` of their specs; return that unchanged, and raise the
            `TrainingSampleBuildError` it returns instead.
          - Group execution, fine: keep the stock orchestration and point `worker`
            at a `MessageEnvRolloutWorker.Config` subclass, overriding only what you need
            (`make_env_group`, `score_group`, `run_group`). A worker whose env isn't a
            `MessageEnv` subclasses `BaseRolloutWorker` and implements `run_group`.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        training_dataloader: RolloutDataLoader.Config
        """Builds a checkpointable iterator of identified training inputs."""

        validation_dataset: RLDataset.Config
        """Builds an iterable validation dataset."""

        worker: BaseRolloutWorker.Config
        """How a rollout group is built, driven, scored and advantaged. Selects the
        `BaseRolloutWorker` subclass by config type; one worker is built per pool process."""

        rollouts_per_worker: int = 128
        """Training rollouts in flight per rollout worker process, on average. It sets the pool size,
        rounded up: 300 training rollouts in flight / 128 per worker -> 3 workers. Not a cap: validation
        rollouts come on top, and groups can land unevenly."""

        rollouts_per_thread: int = 4
        """Rollouts per thread in each worker's `asyncio.to_thread` pool. Threads = rollouts_per_worker /
        rollouts_per_thread, rounded up: 128 / 4 -> 32, 7 / 4 -> 2, 2 / 4 -> 1. Lower it when rollouts
        block threads, e.g. 1 for one blocking call per rollout."""

        run_group_drain_timeout_s: float = 30.0
        """How long `close` waits for in-flight `run_group` calls before it closes their workers
        anyway. The generators close first, so a group waiting on a model call ends at once. The
        limit is for a group stuck in a slow env step. Not tuned."""

        worker_close_timeout_s: float = 60.0
        """How long `close` waits for the workers' own `close`, all workers together. A worker's
        `close` stops what it still runs, e.g. its episodes' sandboxes. Past the limit, the workers
        stop anyway, and what they still ran is left behind. Not tuned."""

        def __post_init__(self) -> None:
            if self.rollouts_per_thread < 1:
                raise ValueError(
                    f"rollouts_per_thread must be at least 1, got {self.rollouts_per_thread}"
                )

            if self.run_group_drain_timeout_s <= 0 or self.worker_close_timeout_s <= 0:
                raise ValueError(
                    "run_group_drain_timeout_s and worker_close_timeout_s must be positive, got "
                    f"{self.run_group_drain_timeout_s} and {self.worker_close_timeout_s}"
                )

    def __init__(self, config: Config, *, max_rollouts_in_flight: int) -> None:
        self._config = config
        # The most training rollouts in flight at once. Validation rollouts come on top.
        # `setup_async` sizes the worker pool from it.
        self._max_rollouts_in_flight = max_rollouts_in_flight
        training_dataloader = config.training_dataloader.build()
        if not isinstance(training_dataloader, RolloutDataLoader):
            raise ValueError("training_dataloader must build a RolloutDataLoader")
        self._training_dataloader = iter(training_dataloader)

        # The rollout workers' handles and the actor system that spawned them.
        self._workers: RolloutWorkersHandle | None = None
        self._actor_system: ActorSystem | None = None
        # `run_group` calls still running on a worker, including those whose caller was cancelled.
        self._inflight_run_group_calls: set[
            asyncio.Future[
                TrainingSampleGroup[TrainingSampleSpec] | TrainingSampleBuildError
            ]
        ] = set()

    def get_training_sample(self) -> tuple[int, object]:
        """Return the next globally identified input from the training loader."""
        return next(self._training_dataloader)

    def commit_training_sample_ids(self, sample_ids: Iterable[int]) -> None:
        """Mark training samples as safe to omit from the next checkpoint."""
        self._training_dataloader.commit(sample_ids)

    def get_validation_samples(self, steps: int) -> list[object]:
        """Materialize one fresh validation pass, optionally bounded by steps."""
        validation_data = self._config.validation_dataset.build()
        try:
            iterator = iter(validation_data)
        except TypeError as error:
            raise ValueError("validation_dataset must build an iterable") from error
        if steps == -1:
            return list(iterator)
        return list(itertools.islice(iterator, steps))

    async def setup_async(
        self,
        *,
        actor_system: ActorSystem,
        tokenizer_config: HuggingFaceTokenizer.Config,
        renderer_config: RendererConfig,
        hf_assets_path: str,
        dump_dir: str,
        num_mtp_layers: int,
        vision_processor_config: VisionProcessor.Config | None = None,
    ) -> None:
        """Spawn one rollout worker per `rollouts_per_worker` training rollouts in flight, rounded up,
        and initialize them.

        ``dump_dir``: each worker records the groups it runs to its own JSONL file under it
        (`BaseRolloutWorker.start_recorder`).
        ``num_mtp_layers``: see `BaseRolloutWorker.setup_async`.
        """
        if self._workers is not None:
            raise RuntimeError("rollout worker pool is already initialized")

        num_workers = math.ceil(
            self._max_rollouts_in_flight / self._config.rollouts_per_worker
        )
        logger.info(
            "%d rollout workers (%d training rollouts in flight, rollouts_per_worker=%d)",
            num_workers,
            self._max_rollouts_in_flight,
            self._config.rollouts_per_worker,
        )

        self._actor_system = actor_system
        self._workers = await actor_system.spawn_rollout_workers(
            self._config.worker,
            num_workers=num_workers,
            num_threads=math.ceil(
                self._config.rollouts_per_worker / self._config.rollouts_per_thread
            ),
        )
        await asyncio.gather(
            *(
                host_workers.setup_async.call(
                    tokenizer_config=tokenizer_config,
                    renderer_config=renderer_config,
                    hf_assets_path=hf_assets_path,
                    dump_dir=dump_dir,
                    num_mtp_layers=num_mtp_layers,
                    vision_processor_config=vision_processor_config,
                )
                for host_workers in self._workers.by_host
            )
        )

    @property
    def workers(self) -> RolloutWorkersHandle:
        """The rollout workers' handles. A trainer DP replica leader takes a sample whose spec
        names a worker (`TrainingSampleSpec.worker_rank`) from `by_worker[worker_rank]`."""
        assert self._workers is not None
        return self._workers

    async def close(self) -> None:
        """Wait for in-flight `run_group` calls, close each worker (what it still runs, then its
        recorder), then stop the worker pool.

        Close the generators first, so pending `generate_fn` calls fail fast:

            generators closed -> generate_fn raises -> run_group returns -> workers' close -> stop_rollout_workers()
            run_group still running after run_group_drain_timeout_s        -> workers' close -> stop_rollout_workers()
            workers' close still running after worker_close_timeout_s                         -> stop_rollout_workers()

        Why wait: so each in-flight `run_group` ends on its own (closing its envs and releasing its
        sessions) instead of being cut off when its worker stops.
        """
        actor_system = self._actor_system
        workers = self._workers
        self._workers = None
        self._actor_system = None

        # ======== Drain the groups ========
        calls = tuple(self._inflight_run_group_calls)
        if calls:
            _, pending = await asyncio.wait(
                calls, timeout=self._config.run_group_drain_timeout_s
            )
            if pending:
                logger.warning(
                    "Stopping rollout workers with %d run_group calls still running",
                    len(pending),
                )
                for call in pending:
                    call.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

        if actor_system is None:
            return

        # ======== Close the workers, then stop them ========
        try:
            # `workers` is None if spawning failed: there is nothing to `close`. The `finally`
            # below still stops the pool.
            if workers is not None:
                # Each worker stops what it still runs, e.g. its episodes' sandboxes, then closes its
                # recorder.
                await asyncio.wait_for(
                    asyncio.gather(
                        *(host_workers.close.call() for host_workers in workers.by_host)
                    ),
                    timeout=self._config.worker_close_timeout_s,
                )
        except TimeoutError:
            logger.warning(
                "Rollout workers still closing after %.0f s; stopping them anyway",
                self._config.worker_close_timeout_s,
            )
        finally:
            await actor_system.stop_rollout_workers()

    async def sync_log_step(self, step: int) -> None:
        """Propagate the controller log step to every rollout worker."""
        if self._workers is not None:
            await asyncio.gather(
                *(
                    host_workers.sync_log_step.call(step)
                    for host_workers in self._workers.by_host
                )
            )

    def release_groups(self, group_ids: list[int]) -> None:
        """Tell every rollout worker that these groups are released: the worker that keeps
        training samples of each drops them. One-way, not awaited."""
        assert self._workers is not None
        for host_workers in self._workers.by_host:
            host_workers.release_groups.broadcast(group_ids)

    async def run_group_rollouts(
        self,
        *,
        generate_fn: GenerateFn,
        release_session_fn: ReleaseSessionFn,
        sample: object,
        group_id: int,
        group_size: int,
        sampling: RequestSampling,
        is_validation: bool,
    ) -> TrainingSampleGroup[TrainingSampleSpec]:
        """Send one prompt group to a rollout worker and return its training samples' specs; the
        worker keeps the samples.

        Args:
            generate_fn: Async callable that returns a Completion given a prompt.
            release_session_fn: Async callable called once per routing session, after its last
                call, to release resources associated to that session. E.g. generator's kv-cache.
            sample: Dataset sample shared by the group.
            group_id: Stable group id; siblings share it for advantage centering.
            group_size: Number of sibling rollouts.
            sampling: Sampling config for every generate call in the group.
            is_validation: A validation group: its metrics are named `validation/*` and its
                recorded rollouts carry `is_validation` (see `BaseRolloutWorker.run_and_record_group`).

        Returns:
            The specs of the group's training samples (none for a validation group), which its
            worker keeps until `release_groups`, with its metrics. The worker has recorded the
            group (`BaseRolloutWorker.run_group_and_store_training_samples`).

        Raises:
            TrainingSampleBuildError: The worker failed to build the training group's samples.
            Any other exception: The group failed to run.
        """
        if self._workers is None:
            raise RuntimeError("rollout worker pool is not initialized")

        # A worker picked uniformly at random from the whole pool, as Monarch's `.choose()` did
        # on one mesh: `by_worker` holds one handle per worker, across every host.
        call = asyncio.ensure_future(
            random.choice(self._workers.by_worker).run_group.call_one(
                generate_fn=generate_fn,
                release_session_fn=release_session_fn,
                sample=sample,
                group_id=group_id,
                group_size=group_size,
                sampling=sampling,
                is_validation=is_validation,
            )
        )
        self._inflight_run_group_calls.add(call)
        call.add_done_callback(self._on_run_group_call_done)
        # Shield `call` from the controller's end-of-training cancel, so `close` can still wait for it.
        result = await asyncio.shield(call)
        if isinstance(result, TrainingSampleBuildError):
            raise result
        return result

    def _on_run_group_call_done(
        self,
        call: asyncio.Future[
            TrainingSampleGroup[TrainingSampleSpec] | TrainingSampleBuildError
        ],
    ) -> None:
        self._inflight_run_group_calls.discard(call)
        # A cancelled caller never reads the error; read it so asyncio does not log it.
        if not call.cancelled():
            call.exception()

    def state_dict(self) -> dict[str, object]:
        """Return the checkpoint state of the training input iterator."""
        return self._training_dataloader.state_dict()

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        """Restore the training iterator, including uncommitted inputs."""
        self._training_dataloader.load_state_dict(state_dict)


def log_failed_rollout(rollout: Rollout) -> None:
    """Log a rollout whose status is an error. A rollout that didn't fail logs nothing.

    Example:
        "rollout group=3/rollout=1 failed: ERROR_TIMEOUT | TimeoutError: MessageEnv.step timed out
        after 1800.0s"
    """
    if not rollout.status.is_error():
        return

    parts = [
        f"rollout group={rollout.group_id}/rollout={rollout.rollout_id} failed: "
        f"{rollout.status.name}"
    ]

    # add errors from logs, if any
    errors = rollout.logs.get("errors", [])
    if errors:
        error = errors[-1]
        parts.append(f"{error['type']}: {error['message']}")
        parts.extend((error.get("traceback") or "").strip().splitlines()[-3:])

    # add other logs, if any
    other_logs = {key: value for key, value in rollout.logs.items() if key != "errors"}
    if other_logs:
        parts.append(" ".join(f"{key}={value}" for key, value in other_logs.items()))

    logger.warning(" | ".join(parts))


class BaseRolloutWorker(Configurable, ABC):
    """Runs one rollout group in a rollout worker process, then scores it and computes its
    advantages. Subclasses implement `run_group`. It builds each training group's training
    samples and keeps them (`store_training_samples`) until a trainer DP replica leader takes them
    (`get_training_samples`) or the controller releases the group (`release_groups`)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        rubric: Rubric.Config
        """Reward functions + weights used by `score_group`."""

        advantage: Configurable.Config = field(
            default_factory=AdvantageEstimator.Config
        )
        """Post-scoring advantage estimator. Default = Dr.GRPO (mean-baseline only);
        set `AdvantageEstimator.Config(should_std_normalize=True)` for standard GRPO."""

        training_sample_builder: TrainingSampleBuilder.Config = field(
            default_factory=TrainingSampleBuilder.Config
        )
        """How a scored training group becomes training samples: its filters, e.g.
        `drop_zero_std_reward_groups` (`store_training_samples`)."""

        # TODO: once a nixl release includes https://github.com/ai-dynamo/nixl/pull/2541, bump
        # nixl in scripts/install_rl_env.sh. Until then each worker's NIXL agent keeps a core busy
        # (nixl 1.5's progress thread polls with no delay).
        rdma_min_tensor_bytes: int | None = 1024
        """Send the training samples of a `get_training_samples` reply to a trainer DP replica
        leader by RDMA, as one RDMA object (`RDMAObject.register`), and their arrays of at
        least this many bytes out of band, so that the leader views them in its read buffer:
            None: the samples in the reply, by value.
            1024 (default): the leader reads every sample in one read; arrays >= 1 KiB are views
            of the read buffer, smaller ones (e.g. a short sample's loss mask) are unpickled.
        1 KiB because a view saves little on a few bytes. A worker's RDMA pool keeps its peak
        size. Requires NIXL in the workers and the trainer (`scripts/install_rl_env.sh`)."""

        recorder: RolloutSampleRecorder.Config = field(
            default_factory=RolloutSampleRecorder.Config
        )
        """Records sampled rollouts to `dump_folder/rollout_samples.rank_<N>.jsonl` for
        inspection and debugging; each worker writes its own file (`start_recorder`) on the host
        it runs on. With workers on several hosts, `dump_folder` must be a shared filesystem."""

        def __post_init__(self) -> None:
            if (
                self.rdma_min_tensor_bytes is not None
                and self.rdma_min_tensor_bytes < 1
            ):
                raise ValueError(
                    "rdma_min_tensor_bytes must be None or >= 1 (transports reject empty tensors), "
                    f"got {self.rdma_min_tensor_bytes}"
                )

    def __init__(self, config: Config) -> None:
        # Set in start_storing_training_samples, which gets this worker's rank and the trainer's
        # MTP depth.
        self._worker_rank: int
        self._training_sample_builder: TrainingSampleBuilder
        # group id -> sample id -> sample, for each training group with samples until it is
        # released; a leader takes the samples it trains on out (`get_training_samples`).
        self._training_samples_by_group_id: dict[
            int, dict[RolloutTurnID, TrainingSample]
        ]
        # Each RDMA reply of `get_training_samples`, with the groups its samples came from that
        # are not released yet.
        self._rdma_replies: list[tuple[RDMAObject, set[int]]]
        self._training_sample_builder_config = config.training_sample_builder
        self._rdma_min_tensor_bytes = config.rdma_min_tensor_bytes
        self.rubric: Rubric = config.rubric.build()
        self.advantage_estimator: AdvantageEstimator = config.advantage.build()
        self._recorder_config = config.recorder
        # Built in `start_recorder`, at setup.
        self._recorder: RolloutSampleRecorder | None = None
        # Created in start_process_metrics, so setup isn't counted as lag.
        self._event_loop_lag: m.EventLoopLag
        self._thread_pool_lag: m.ThreadPoolLag

    async def setup_async(
        self,
        *,
        tokenizer_config: HuggingFaceTokenizer.Config,
        renderer_config: RendererConfig,
        hf_assets_path: str,
        dump_dir: str,
        worker_rank: int,
        num_mtp_layers: int,
        vision_processor_config: VisionProcessor.Config | None = None,
    ) -> None:
        """Called once in the worker process after it is spawned:
        1. start storing training samples (`start_storing_training_samples`),
        2. build the renderer,
        3. start the rollout recorder (`start_recorder`),
        4. freeze the setup objects,
        5. start this process's metrics.
        A subclass that overrides it calls `super().setup_async(...)` last, or does steps 1 and
        3-5 itself.

        ``dump_dir``: see `start_recorder`.
        ``worker_rank``: this worker's index in the whole pool, across hosts
        (`RolloutWorkersHandle.by_worker`).
        ``num_mtp_layers``: the trainer's MTP depth (`MicrobatchPacker.Config.num_mtp_layers`).
        The loss at each MTP depth is divided by that depth's token count over the whole step
        (`TrainingBatchPlan.global_loss_token_counts`), which the planner sums from the samples'
        counts instead of counting packed microbatches. Depth d shifts a sample's labels d
        positions left, so its counts differ per depth, and this worker counts them as it builds
        the sample (`TrainingSample.loss_token_counts`).
        ``vision_processor_config``: `Controller.Config.vision_processor`, for a renderer that
        reads image files; None for text prompts.
        """
        self.start_storing_training_samples(
            worker_rank=worker_rank, num_mtp_layers=num_mtp_layers
        )
        tokenizer = tokenizer_config.build(tokenizer_path=hf_assets_path)
        vision_processor = (
            vision_processor_config.build()
            if vision_processor_config is not None
            else None
        )
        self._renderer: Renderer = renderer_config.build(
            tokenizer=tokenizer, vision_processor=vision_processor
        )
        self.start_recorder(dump_dir=dump_dir, worker_rank=worker_rank)

        # Setup objects live until exit: freeze them, so later full GCs skip them.
        GarbageCollector.freeze(
            "Full GC before freezing the rollout worker's setup objects"
        )

        # Start measuring after setup and the freeze: both hold the loop.
        self.start_process_metrics()

    def start_recorder(self, *, dump_dir: str, worker_rank: int) -> None:
        """Start recording the groups this worker runs (`Config.recorder`) to its own JSONL file
        under `dump_dir` (`Controller.Config.dump_folder`), named with `worker_rank` (this
        worker's index in the whole pool, across hosts), e.g. `rollout_samples.rank_3.jsonl`."""
        self._recorder = self._recorder_config.build(
            dump_dir=dump_dir, worker_rank=worker_rank
        )

    def start_storing_training_samples(
        self, *, worker_rank: int, num_mtp_layers: int
    ) -> None:
        """Start storing the training samples this worker builds (`store_training_samples`).
        `worker_rank` (this worker's index in the whole pool) goes into each sample's spec, so a
        trainer DP replica leader knows which worker to take the sample from.
        Each sample counts its tokens at every MTP depth up to `num_mtp_layers` (see
        `setup_async`). With `rdma_min_tensor_bytes` set, a host without the RDMA backend fails
        here, at setup."""
        self._worker_rank = worker_rank
        self._training_sample_builder = self._training_sample_builder_config.build(
            num_mtp_layers=num_mtp_layers
        )
        self._training_samples_by_group_id = {}
        self._rdma_replies = []
        if self._rdma_min_tensor_bytes is not None:
            rdma_object.start_owner()

    def store_training_samples(
        self, group: RolloutGroup
    ) -> TrainingSampleGroup[TrainingSampleSpec]:
        """Build a scored training group's samples (`TrainingSampleBuilder.build_from_group`: its
        filters, then `rollout_to_training_samples`) with the group's metrics. Keep the samples
        here until a trainer DP replica leader takes them (`get_training_samples`) or the
        controller releases the group (`release_groups`), and return their specs in their place.
        The rollouts are not kept: this worker already computed their metrics and recorded them.

        Raises:
            Whatever building a sample raises, e.g. `ValueError` for a turn that breaks the
            `split_prompt` contract.
        """
        with sl.log_trace_span("training_sample_builder"):
            training_sample_group = self._training_sample_builder.build_from_group(
                rollout_group=group
            )
        samples = training_sample_group.training_samples
        if samples:
            self._training_samples_by_group_id[group.group_id] = {
                sample.rollout_id: sample for sample in samples
            }
        return TrainingSampleGroup(
            group_id=training_sample_group.group_id,
            training_samples=[
                sample.spec(worker_rank=self._worker_rank) for sample in samples
            ],
            metrics=training_sample_group.metrics,
        )

    def get_training_samples(
        self, sample_ids: list[RolloutTurnID]
    ) -> list[TrainingSample] | RDMAObject:
        """Take the training samples kept here with these ids out, in that order, for a trainer
        DP replica leader (`read_training_samples`): as values, or with `rdma_min_tensor_bytes` set
        as one RDMA object of all of them (`RDMAObject.register`), which the leader reads
        (`RDMAObject.read`) and which stays until `release_groups` drops it.

        Served once: each leader asks only for the samples it trains on, so a second request for
        one raises `KeyError`.
        """
        training_samples = [
            self._training_samples_by_group_id[sample_id.group_id].pop(sample_id)
            for sample_id in sample_ids
        ]
        if self._rdma_min_tensor_bytes is None:
            return training_samples
        reply = RDMAObject.register(
            training_samples, min_buffer_bytes=self._rdma_min_tensor_bytes
        )
        self._rdma_replies.append(
            (reply, {sample_id.group_id for sample_id in sample_ids})
        )
        return reply

    async def release_groups(self, group_ids: list[int]) -> None:
        """Drop the training samples still kept of these released groups, and each RDMA reply of
        `get_training_samples` whose groups are all released, returning its pool range. The
        controller releases a group after its step's weight pull, when every leader has read its
        samples, and sends every worker the same ids, so the others are ignored. A reply with a
        group not released yet stays: a leader may still be reading it."""
        for group_id in group_ids:
            self._training_samples_by_group_id.pop(group_id, None)
        released = set(group_ids)
        kept_replies = []
        for reply, unreleased_group_ids in self._rdma_replies:
            unreleased_group_ids -= released
            if unreleased_group_ids:
                kept_replies.append((reply, unreleased_group_ids))
            else:
                await reply.drop()
        self._rdma_replies = kept_replies

    def start_process_metrics(self) -> None:
        """Start measuring this process's event-loop lag and thread-pool lag."""
        self._event_loop_lag = m.EventLoopLag("rollout_worker")
        self._thread_pool_lag = m.ThreadPoolLag("rollout_worker")

    def flush_process_metrics(self, group_id: int) -> list[m.Metric]:
        """Return this process's lag since the previous training group and its RAM (now and peak),
        then reset the lag trackers.

            training group (group_id >= 0)    gets the metrics
            validation group (group_id < 0)   gets none: the controller never reads its metrics.
                                              Its lag counts in the next training group.
        """
        if group_id < 0:
            return []

        # RAM this worker uses now (VmRSS) and the most it has used (VmHWM), shared libraries counted
        # in full. Each line reads e.g. "VmRSS:  1745628 kB".
        with open("/proc/self/status") as status:
            kib = {
                line.split(":")[0]: int(line.split()[1])
                for line in status
                if line.startswith(("VmRSS:", "VmHWM:"))
            }
        return [
            # The event loop's longest delay, and how many ms late it ran per second
            *self._event_loop_lag.flush(),
            # How late the thread pool starts a call: the longest delay, and ms late per second
            *self._thread_pool_lag.flush(),
            m.Metric("rollout_worker/ram_gib", m.Max(kib["VmRSS"] / 2**20)),
            m.Metric("rollout_worker/peak_ram_gib", m.Max(kib["VmHWM"] / 2**20)),
        ]

    async def score_group(
        self,
        rollouts: list[Rollout],
        env_input: object,
    ) -> list[RubricOutput]:
        """Score one group's rollouts. Default impl delegates to `self.rubric.score_group`.

        Args:
            rollouts: Sibling rollouts in one prompt group, already stepped.
            env_input: the env initial input shared by the group.

        Returns:
            One `RubricOutput` per rollout, in input order.
        """
        return await self.rubric.score_group(rollouts, env_input)

    @abstractmethod
    async def run_group(
        self,
        *,
        generate_fn: GenerateFn,
        release_session_fn: ReleaseSessionFn,
        sample: object,
        group_id: int,
        group_size: int,
        sampling: RequestSampling,
    ) -> RolloutGroup:
        """Roll out one prompt group. A worker ends it by adding this process's metrics:

            group = await self.make_scored_group(...)
            group.metrics += self.flush_process_metrics(group_id)
            return group

        Args:
            generate_fn: Async callable that returns a Completion given a prompt.
            release_session_fn: Async callable called once per routing session, after its last
                call, to release resources associated to that session. E.g. generator's kv-cache.
            sample: Dataset sample shared by the group.
            group_id: Stable group id; siblings share it for advantage centering.
            group_size: Number of sibling rollouts.
            sampling: Sampling config for every generate call in the group.

        Returns:
            One scored `RolloutGroup`.
        """

    async def run_and_record_group(
        self,
        *,
        generate_fn: GenerateFn,
        release_session_fn: ReleaseSessionFn,
        sample: object,
        group_id: int,
        group_size: int,
        sampling: RequestSampling,
        is_validation: bool,
    ) -> RolloutGroup:
        """Run one group (`run_group`), add its rollout metrics and record it, then return it.

        Validation metrics are named `validation/*`, training metrics `rollout/*`, and the
        recorded rollouts carry `is_validation`. Recording here, before the controller sees the
        group, keeps groups it later drops inspectable on disk.
        """
        group = await self.run_group(
            generate_fn=generate_fn,
            release_session_fn=release_session_fn,
            sample=sample,
            group_id=group_id,
            group_size=group_size,
            sampling=sampling,
        )
        group.metrics.extend(
            compute_rollout_metrics(
                prefix="validation" if is_validation else "rollout",
                rollouts=group.rollouts,
            )
        )
        assert self._recorder is not None, "setup_async starts the recorder"
        self._recorder.record(is_validation=is_validation, rollout_groups=[group])
        return group

    async def run_group_and_store_training_samples(
        self,
        *,
        generate_fn: GenerateFn,
        release_session_fn: ReleaseSessionFn,
        sample: object,
        group_id: int,
        group_size: int,
        sampling: RequestSampling,
        is_validation: bool,
    ) -> TrainingSampleGroup[TrainingSampleSpec] | TrainingSampleBuildError:
        """Run one group (`run_and_record_group`) and return what the controller gets for it; the
        worker's `run_group` endpoint runs this.

            training group    its training samples' specs with its metrics: the samples stay
                              here (`store_training_samples`)
            validation group  its metrics, plus `validation_reward/best_of_{group_size}` when
                              group_size > 1; nothing stays here

        A group that fails to run raises, and the controller drops it. A training group whose
        samples fail to build returns a `TrainingSampleBuildError` instead, which ends the run
        (`Rollouter.run_group_rollouts` raises it): returned, not raised, so that the controller
        can tell it from a failed group, as an actor framework wraps what an endpoint raises.
        """
        group = await self.run_and_record_group(
            generate_fn=generate_fn,
            release_session_fn=release_session_fn,
            sample=sample,
            group_id=group_id,
            group_size=group_size,
            sampling=sampling,
            is_validation=is_validation,
        )
        if is_validation:
            metrics = list(group.metrics)
            if group_size > 1:
                # The mean over groups is pass@n when rewards are 0/1. A group with no scored
                # rollout adds no observation to it.
                rewards = [
                    rollout.reward
                    for rollout in group.rollouts
                    if rollout.reward is not None
                ]
                metrics.append(
                    m.Metric(
                        f"validation_reward/best_of_{group_size}",
                        m.Mean.from_list([max(rewards)] if rewards else []),
                    )
                )
            return TrainingSampleGroup(
                group_id=group_id, training_samples=[], metrics=metrics
            )
        try:
            return self.store_training_samples(group)
        except Exception:
            return TrainingSampleBuildError(
                f"Building the training samples of rollout group {group_id} failed:\n"
                f"{traceback.format_exc()}"
            )

    async def close(self) -> None:
        """Stop what this worker still runs, then write every recorded rollout to its file and close
        it. `Rollouter.close` calls it once, after it stops waiting for the groups, so some may
        still run. It also calls it after a failed `setup_async`, which may not have started the
        recorder. A subclass that overrides it calls `await super().close()` last."""
        if self._recorder is not None:
            self._recorder.close()

    async def make_scored_group(
        self,
        *,
        rollouts: list[Rollout],
        sample: object,
        group_id: int,
    ) -> RolloutGroup:
        """Score one group's trainable rollouts and fill their advantages.

        Example, group 7, rewards from `score_group`:

            rollouts    [Rollout(0, COMPLETED), Rollout(1, ERROR_INFRA), Rollout(2, ERROR)]
            rewards     [1.0,                   None,                    0.0]
            advantages  [0.5,                   None,                    -0.5]

        A rollout that isn't `is_trainable()` gets no reward or advantage, and isn't trained.

        Args:
            rollouts: one per sibling, in rollout-id order.
            sample: the dataset sample the group shares; passed to `score_group`.
            group_id: the group's id.
        """
        # ======== Score the trainable rollouts ========
        # "Trainable" is about the status, not about training: validation groups are scored here too.
        rollouts_to_score = [
            rollout for rollout in rollouts if rollout.status.is_trainable()
        ]
        if not rollouts_to_score:
            return RolloutGroup(group_id=group_id, rollouts=rollouts)

        # TODO: score each rollout as it ends, so fast rollouts don't wait for the slowest sibling.
        #   Keep group scoring for rewards that compare siblings, e.g. a ranking.
        # TODO: a reward fn that raises (e.g. a judge that is down) fails the whole group. Catch it
        #   per rollout instead, so its siblings still train.
        rubric_outputs = await self.score_group(rollouts_to_score, sample)
        for rollout, rubric_output in zip(
            rollouts_to_score, rubric_outputs, strict=True
        ):
            rollout.reward = rubric_output.reward
            rollout.reward_breakdown = rubric_output.reward_breakdown

        # ======== Compute advantages ========
        # TODO: run an ordered list of group postprocessors here, e.g. a length penalty, or drop a
        # group whose rewards all match, then compute advantages. The advantage estimator becomes
        # one of them.
        advantages = self.advantage_estimator(
            RolloutGroup(group_id=group_id, rollouts=rollouts_to_score)
        )
        for rollout, advantage in zip(rollouts_to_score, advantages, strict=True):
            rollout.advantage = advantage
        return RolloutGroup(group_id=group_id, rollouts=rollouts)


class MessageEnvRolloutWorker(BaseRolloutWorker):
    """Builds each rollout's env from `message_env` and `token_env`, and drives it against the
    generator."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseRolloutWorker.Config):
        message_env: MessageEnv.Config
        """The env to build per sample; `make_env_group` calls `build(env_input=sample)`."""

        token_env: TokenEnv.Config
        """`TokenEnv` wraps the `MessageEnv` in `make_env_group`."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._message_env_config = config.message_env
        self._token_env_config = config.token_env

    def make_env_group(
        self,
        *,
        sample: object,
        group_size: int,
    ) -> list[TokenEnv]:
        """Construct `group_size` single-use envs from one dataset sample.

        Args:
            sample: The source sample used to build the environment.
            group_size: number of sibling envs for this prompt group.

        Returns:
            `TokenEnv` * `group_size` instances, each ready for one rollout.
        """
        return [
            self._token_env_config.build(
                message_env=self._message_env_config.build(env_input=sample),
                renderer=self._renderer,
            )
            for _ in range(group_size)
        ]

    async def run_group(
        self,
        *,
        generate_fn: GenerateFn,
        release_session_fn: ReleaseSessionFn,
        sample: object,
        group_id: int,
        group_size: int,
        sampling: RequestSampling,
    ) -> RolloutGroup:
        """Build `group_size` envs from `sample`, run them concurrently, then score them and fill their advantages."""
        # One prompt becomes [env] * group_size.
        envs = self.make_env_group(
            sample=sample,
            group_size=group_size,
        )

        # TODO(perf): siblings in a group share the first-turn prompt; tokenize it once per group and
        # reuse across the group_size rollouts (truest spot is the worker's first-turn render).
        try:
            async with asyncio.TaskGroup() as task_group:
                tasks = [
                    task_group.create_task(
                        self._run_single_rollout(
                            generate_fn=generate_fn,
                            release_session_fn=release_session_fn,
                            env=env,
                            sampling=(
                                sampling
                                if sampling.seed is None
                                else replace(sampling, seed=sampling.seed + sample_idx)
                            ),
                            group_id=group_id,
                            rollout_id=sample_idx,
                        )
                    )
                    for sample_idx, env in enumerate(envs)
                ]
        finally:
            # close the envs
            await asyncio.gather(*(env.close() for env in envs), return_exceptions=True)
        group = await self.make_scored_group(
            rollouts=[task.result() for task in tasks], sample=sample, group_id=group_id
        )
        group.metrics += self.flush_process_metrics(group_id)
        return group

    async def _run_single_rollout(
        self,
        *,
        generate_fn: GenerateFn,
        release_session_fn: ReleaseSessionFn,
        env: TokenEnv,
        sampling: RequestSampling,
        group_id: int,
        rollout_id: int,
    ) -> Rollout:
        """Produce a single rollout, alternating between env and generator calls,
        until the env is terminal (env `done`, truncation, errors). An exception ends it as
        `ERROR_INFRA`. A failed rollout is logged once, at the end.

        For custom logic, users can override this method.

        Args:
            generate_fn: Async callable that runs one generation; keeps the worker
                decoupled from the generator actor.
            release_session_fn: Async callable this rollout calls once after its last turn,
                with its `routing_session_id`.
            env: The env for this rollout; `run_group` closes it.
            sampling: Sampling config for every generate call.
            group_id: The GRPO group id.
            rollout_id: Sibling index within the group; combined with the turn index into the
                per-turn `RolloutTurnID`, and stored as `Rollout.rollout_id`.

        Returns:
            One unscored `Rollout`; `make_scored_group` fills its reward later.
        """
        # Per-sample sticky key: a sample's turns reuse one generator's prefix cache.
        routing_session_id = RolloutTurnID(
            group_id=group_id, rollout_id=rollout_id, turn_id=0
        ).to_string(include_turn=False)
        turns: list[RolloutTurn] = []
        try:
            env_step = await env.init()
            while not env_step.status.is_terminal():
                turn_rollout_id = RolloutTurnID(
                    group_id=group_id,
                    rollout_id=rollout_id,
                    turn_id=len(turns),
                )

                # generator call
                completion = await generate_fn(
                    prompt=env_step.next_prompt,
                    request_id=turn_rollout_id.to_string(),
                    group_id=group_id,
                    routing_session_id=routing_session_id,
                    sampling_config=sampling,
                )

                # env call
                next_env_step = await env.step(completion)

                # this turn from a token and message perspective
                turns.append(
                    RolloutTurn(
                        rollout_id=turn_rollout_id,
                        prompt_prefix_len=env_step.next_prompt_prefix_len,
                        prompt_delta_token_ids=env_step.next_prompt_delta_token_ids,
                        prompt_delta_images=env_step.next_prompt_delta_images,
                        prompt_delta_image_placeholders=(
                            env_step.next_prompt_delta_image_placeholders
                        ),
                        prompt_messages=env_step.next_prompt_messages or [],
                        completion_token_ids=np.asarray(
                            completion.token_ids, dtype=np.int32
                        ),
                        completion_logprobs=np.asarray(
                            completion.token_logprobs, dtype=np.float32
                        ),
                        completion_topk_token_ids=completion.topk_token_ids,
                        completion_topk_logprobs=completion.topk_logprobs,
                        completion_message=next_env_step.completion_message,
                        env_messages=next_env_step.env_messages,
                        env_rewards=next_env_step.env_rewards,
                        min_policy_version=completion.min_policy_version,
                        max_policy_version=completion.max_policy_version,
                        metrics=completion.metrics,
                    )
                )

                # holds the input for next generation call
                env_step = next_env_step

            status = env_step.status
            errors = env_step.errors
        except Exception as error:
            # An exception is ERROR_INFRA.
            # TODO: at shutdown, every rollout still generating lands here and logs a failure.
            # Raise a typed error on generator close, and skip the log for it.
            status = RolloutStatus.ERROR_INFRA
            errors = [error_entry(error)]

        await release_session_fn(routing_session_id=routing_session_id)
        rollout = Rollout(
            group_id=group_id,
            rollout_id=rollout_id,
            status=status,
            turns=turns,
            logs={"errors": errors} if errors else {},
        )
        log_failed_rollout(rollout)
        return rollout
