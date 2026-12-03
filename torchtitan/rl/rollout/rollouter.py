# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import asyncio
import functools
import itertools
import logging
import math
import socket
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any, TYPE_CHECKING

import numpy as np

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.renderer import RendererConfig

from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import Configurable
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.data import (
    check_paths_exist_on_this_host,
    RLDataset,
    RolloutDataLoader,
)
from torchtitan.rl.rollout.message_env import MessageEnv
from torchtitan.rl.rollout.rubric import Rubric, RubricOutput
from torchtitan.rl.rollout.token_env import TokenEnv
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
from torchtitan.rl.routing.strategies import LeastLoadedRoutingStrategy
from torchtitan.rl.routing.types import RoutingCandidate, RoutingContext
from torchtitan.tools.garbage_collector import GarbageCollector

if TYPE_CHECKING:
    from renderers import Renderer

    from torchtitan.rl.actors.system import ActorSystem, RolloutWorkersHandle

    # Type-only: importing the generator module here would pull in vLLM at import time.
    from torchtitan.rl.generator.types import SamplingConfig


logger = logging.getLogger(__name__)

# TODO: support dedicated CPU-only hosts for rollout workers so they don't share CPUs with trainer
#   or generator ranks. Blocked: no launcher requests CPU-only nodes yet.
@dataclass(kw_only=True, slots=True)
class RolloutWorkerRoles:
    """Which hosts run rollout workers, selected by role (workers spread evenly across them).

        True:   include hosts with this role
        False:  veto hosts with this role
        None:   no opinion

    A host runs workers when at least one role is True and none is False. Example (t0 = trainer +
    controller, t1 = trainer, g0/g1 = generators):

        RolloutWorkerRoles() (default: generator=True)               -> g0 g1
        RolloutWorkerRoles(trainer=True, controller=False)           -> t1 g0 g1
        RolloutWorkerRoles(trainer=True)                             -> t0 t1 g0 g1
        RolloutWorkerRoles(generator=None, controller=True)          -> t0
        RolloutWorkerRoles(controller=True) (generator stays True)   -> t0 g0 g1

    `generator` defaults to True:

        controller host only   set `generator=None, controller=True` (`generator=False` vetoes a
                               shared controller+generator host, e.g. a 1-host launcher job)
        no launcher            all workers run on this host regardless of roles
    """

    trainer: bool | None = None
    """The trainer's hosts."""

    generator: bool | None = True
    """The generators' hosts."""

    controller: bool | None = None
    """The controller's host (also has the `trainer` role when launched on trainer host 0)."""

    def __post_init__(self) -> None:
        if True not in (self.trainer, self.generator, self.controller):
            raise ValueError(
                f"rollouter.worker_roles needs at least one role set to True, got {self}"
            )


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
        group = await rollouter.run_group_rollouts(     # one worker runs and scores the group
            generate_fn=generate_fn, release_session_fn=release_session_fn,
            sample=sample, group_id=index,
            group_size=N, sampling=sampling)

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
            orchestration. The worker then becomes optional -- but override
            `setup_async` too, or the worker pool is still spawned unused.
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

        worker_roles: RolloutWorkerRoles = field(default_factory=RolloutWorkerRoles)
        """Which hosts run the rollout workers. See `RolloutWorkerRoles`."""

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
        self._inflight_run_group_calls: set[asyncio.Future[RolloutGroup]] = set()

        # Each worker's rollouts in flight, in `by_worker` order. `setup_async` fills it.
        self._worker_loads: list[_RolloutWorkerLoad] = []
        self._worker_strategy = LeastLoadedRoutingStrategy.Config().build()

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
        vision_processor_config: VisionProcessor.Config | None = None,
    ) -> None:
        """Spawn one rollout worker per `rollouts_per_worker` training rollouts in flight, rounded up,
        and initialize them."""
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
            worker_roles=self._config.worker_roles,
        )

        # Track in-flight rollouts per worker across all hosts for least-loaded dispatch.
        self._worker_loads = [
            _RolloutWorkerLoad(actor=actor) for actor in self._workers.by_worker
        ]

        # Checked on every worker host at startup. Validation paths are skipped because the
        # validation dataset is built lazily and may download on first use.
        paths_on_every_host = (
            self._config.training_dataloader.dataset.paths_on_every_host
        )
        await asyncio.gather(
            *(
                host_workers.setup_async.call(
                    tokenizer_config=tokenizer_config,
                    renderer_config=renderer_config,
                    hf_assets_path=hf_assets_path,
                    paths_on_every_host=paths_on_every_host,
                    vision_processor_config=vision_processor_config,
                )
                for host_workers in self._workers.by_host
            )
        )

    async def close(self) -> None:
        """Wait for in-flight `run_group` calls, close each worker, then stop the worker pool.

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
            # `workers` is None if spawn failed partway; skip `close()`, and let `finally` stop
            # any meshes that already started.
            if workers is not None:
                # Close all hosts at once under one shared timeout so each stops running sandboxes;
                # `close_host` ensures one failing host doesn't cut the others short.
                async def close_host(host_workers: Any) -> None:
                    await host_workers.close.call()

                results = await asyncio.wait_for(
                    asyncio.gather(
                        *(close_host(host_workers) for host_workers in workers.by_host),
                        return_exceptions=True,
                    ),
                    timeout=self._config.worker_close_timeout_s,
                )
                for host_index, result in enumerate(results):
                    if isinstance(result, BaseException):
                        logger.error(
                            "rollout workers on host %d failed to close",
                            host_index,
                            exc_info=result,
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
                    host_workers.sync_log_step.call(step=step)
                    for host_workers in self._workers.by_host
                )
            )

    async def run_group_rollouts(
        self,
        *,
        generate_fn: GenerateFn,
        release_session_fn: ReleaseSessionFn,
        sample: object,
        group_id: int,
        group_size: int,
        sampling: SamplingConfig,
    ) -> RolloutGroup:
        """Send one prompt group to a rollout worker and return its scored group.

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
        if self._workers is None:
            raise RuntimeError("rollout worker pool is not initialized")

        # Pick the worker with the fewest rollouts in flight (ties go to the least recently used).
        # TODO: lower `reserved_load` as each rollout ends; today a group of 8 with 7 finished still
        #   counts as 8 until the slowest rollout returns. Needs workers to report per-rollout ends.
        # TODO: retire a worker whose groups keep failing (e.g. its env can't start). Its count drops to
        #   0 at once, so it gets most new groups. Needs a rule for "broken", e.g. 3 failed groups in a row.
        worker = self._worker_strategy.choose(RoutingContext(), self._worker_loads)
        call = asyncio.ensure_future(
            worker.actor.run_group.call_one(
                generate_fn=generate_fn,
                release_session_fn=release_session_fn,
                sample=sample,
                group_id=group_id,
                group_size=group_size,
                sampling=sampling,
            )
        )

        # Increment load only after `call_one` succeeds: if sending raises (e.g. unpicklable arg),
        # the done callback below never runs, so an earlier increment would leak forever.
        worker.reserved_load += group_size
        self._inflight_run_group_calls.add(call)

        # When run_group ends: lower this worker's count, forget the call and read its error.
        call.add_done_callback(
            functools.partial(
                self._on_run_group_call_done, worker=worker, group_size=group_size
            )
        )

        # Shield `call` from the controller's end-of-training cancel, so `close` can still wait for it.
        return await asyncio.shield(call)

    def _on_run_group_call_done(
        self,
        call: asyncio.Future[RolloutGroup],
        *,
        worker: _RolloutWorkerLoad,
        group_size: int,
    ) -> None:
        worker.reserved_load -= group_size
        self._inflight_run_group_calls.discard(call)
        # A cancelled caller never reads the error; read it so asyncio does not log it.
        if not call.cancelled():
            call.exception()

    def metrics(self) -> list[m.Metric]:
        """Return the max and mean in-flight rollouts across workers right now.

        Example (3 workers with 16, 8, and 0 rollouts in flight):

            rollout_worker/num_rollouts_in_flight_max    16
            rollout_worker/num_rollouts_in_flight_mean    8

        A max well above the mean signals uneven worker load.
        """
        # A Rollouter subclass that overrides `setup_async` may spawn no workers.
        if not self._worker_loads:
            return []

        loads = [worker.reserved_load for worker in self._worker_loads]
        return [
            m.Metric(
                "rollout_worker/num_rollouts_in_flight_max",
                m.NoReduce(float(max(loads))),
            ),
            m.Metric(
                "rollout_worker/num_rollouts_in_flight_mean",
                m.NoReduce(sum(loads) / len(loads)),
            ),
        ]

    def state_dict(self) -> dict[str, object]:
        """Return the checkpoint state of the training input iterator."""
        return self._training_dataloader.state_dict()

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        """Restore the training iterator, including uncommitted inputs."""
        self._training_dataloader.load_state_dict(state_dict)


@dataclass(kw_only=True, slots=True)
class _RolloutWorkerLoad(RoutingCandidate):
    """A rollout worker and its rollouts in flight, for `LeastLoadedRoutingStrategy` to pick from."""

    actor: Any
    """The worker's actor, from `RolloutWorkersHandle.by_worker`."""

    reserved_load: int = 0
    """Rollouts in flight on this worker (+`group_size` on send, -`group_size` on return)."""


def log_failed_rollout(rollout: Rollout) -> None:
    """Log a rollout whose status is an error. A rollout that didn't fail logs nothing.

    Example:
        "rollout group=3/rollout=1 failed: ERROR_TIMEOUT | TimeoutError: MessageEnv.step timed out
        after 1800.0s | host=gpu-host-7"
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

    # Rollout workers can run on any host of the job: name it.
    parts.append(f"host={socket.gethostname()}")

    logger.warning(" | ".join(parts))


class BaseRolloutWorker(Configurable, ABC):
    """Runs one rollout group in a rollout worker process, then scores it and computes its
    advantages. Subclasses implement `run_group`."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        rubric: Rubric.Config
        """Reward functions + weights used by `score_group`."""

        advantage: Configurable.Config = field(
            default_factory=AdvantageEstimator.Config
        )
        """Post-scoring advantage estimator. Default = Dr.GRPO (mean-baseline only);
        set `AdvantageEstimator.Config(should_std_normalize=True)` for standard GRPO."""

    def __init__(self, config: Config) -> None:
        self.rubric: Rubric = config.rubric.build()
        self.advantage_estimator: AdvantageEstimator = config.advantage.build()
        # Created in start_process_metrics, so setup isn't counted as lag.
        self._event_loop_lag: m.EventLoopLag
        self._thread_pool_lag: m.ThreadPoolLag

    async def setup_async(
        self,
        *,
        tokenizer_config: HuggingFaceTokenizer.Config,
        renderer_config: RendererConfig,
        hf_assets_path: str,
        paths_on_every_host: list[str],
        vision_processor_config: VisionProcessor.Config | None = None,
    ) -> None:
        """Called once in the worker process after it is spawned:
        1. check that the training dataset's paths exist on this host,
        2. build the renderer,
        3. freeze the setup objects,
        4. start this process's metrics.
        A subclass that overrides it calls `super().setup_async(...)` last, or does steps 1, 3 and 4 itself.

        ``vision_processor_config``: `Controller.Config.vision_processor`, for a renderer that
        reads image files; None for text prompts.
        """
        # A missing path fails the job at start, with the path and the host.
        check_paths_exist_on_this_host(paths=paths_on_every_host)

        tokenizer = tokenizer_config.build(tokenizer_path=hf_assets_path)
        vision_processor = (
            vision_processor_config.build()
            if vision_processor_config is not None
            else None
        )
        self._renderer: Renderer = renderer_config.build(
            tokenizer=tokenizer, vision_processor=vision_processor
        )

        # Setup objects live until exit: freeze them, so later full GCs skip them.
        GarbageCollector.freeze(
            "Full GC before freezing the rollout worker's setup objects"
        )

        # Start measuring after setup and the freeze: both hold the loop.
        self.start_process_metrics()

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
        sampling: SamplingConfig,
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

    async def close(self) -> None:
        """Stop what this worker still runs. `Rollouter.close` calls it once, after it stops waiting
        for the groups, so some may still run. It also calls it after a failed `setup_async`. The
        default stops nothing: its lag trackers end with the process."""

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
        sampling: SamplingConfig,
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
        sampling: SamplingConfig,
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
