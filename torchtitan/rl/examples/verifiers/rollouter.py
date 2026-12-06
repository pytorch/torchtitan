# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A TitanRL rollout worker that runs Verifiers envs."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, TYPE_CHECKING

import numpy as np
import verifiers.v1 as vf
from verifiers.v1.configs.taskset import TasksetConfig as VerifiersTasksetConfig
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.env import RunSlot

from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.renderer import RendererConfig, RenderersConfigAdapter
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.rl.examples.verifiers.data import VerifiersTaskSample
from torchtitan.rl.examples.verifiers.generation_server import (
    GenerationServer,
    VerifiersGenerationMetadata,
)
from torchtitan.rl.examples.verifiers.worker_setup import register_local_taskset_alias
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker, log_failed_rollout
from torchtitan.rl.rollout.rubric import RewardFn
from torchtitan.rl.rollout.types import (
    error_entry,
    GenerateFn,
    ReleaseSessionFn,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
    split_prompt,
)
from torchtitan.tools.garbage_collector import GarbageCollector

if TYPE_CHECKING:
    from torchtitan.rl.generator.types import RequestSampling


logger = logging.getLogger(__name__)

VERIFIERS_REWARD_KEY = "verifiers_reward"


class RewardFromVerifiers(RewardFn):
    """Pass through the reward Verifiers computed for the rollout, or 0.0 if it has none."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: object) -> float:
        del env_input
        for turn in reversed(rollout.turns):
            if VERIFIERS_REWARD_KEY in turn.env_rewards:
                return float(turn.env_rewards[VERIFIERS_REWARD_KEY])
        return 0.0


class VerifiersRolloutWorker(BaseRolloutWorker):
    """Runs Verifiers envs in a TitanRL rollout worker.

        TitanRL provides     the tasks (`VerifiersTaskDataset`), the model, rewards, advantages
        Verifiers provides   the env, the agent loop, the sandbox, the grade

    The model reaches Verifiers through this worker's `GenerationServer`, which calls `generate_fn`.

    One group = one task, run `group_size` times with `env.run_slot`. Each episode's trainable
    trace becomes one TitanRL `Rollout`. How the pieces connect: "Integration flow" in this
    folder's README.md.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseRolloutWorker.Config):
        # TODO: load the env per sample, so a job can mix tasksets. Needs each sample's env config.
        #   Until then, this taskset isn't checked against the training or validation datasets.
        environment: vf.EnvConfig
        """The Verifiers env each worker loads. Give it the training dataset's taskset. The
        validation taskset needs the same task class and task config: this env builds its tasks."""

        generation_server: GenerationServer.Config
        """Local HTTP bridge from Verifiers to TitanRL generation; each rollout worker runs one."""

        run_id: str = field(
            default_factory=lambda: os.environ.get("VF_RUN_ID")
            or f"torchtitan-{uuid.uuid4().hex}"
        )
        """Shared Verifiers run id: `VF_RUN_ID` on the controller, else a new id per start. It tags
        sandboxes (`verifiers.run=<run_id>` on Docker) and scopes Verifiers' sandbox limiter."""

        # TODO: evaluate sharing this renderer pool with TitanRL's native rollout path.
        renderer_multiplex: int = 256
        """Maximum concurrent rollouts sharing one Verifiers renderer instance."""

        def __post_init__(self) -> None:
            if self.renderer_multiplex <= 0:
                raise ValueError("renderer_multiplex must be positive")

        def to_dict(self) -> dict[str, Any]:
            return {
                "rubric": self.rubric.to_dict(),
                "advantage": self.advantage.to_dict(),
                "environment": self.environment.model_dump(mode="json"),
                "generation_server": self.generation_server.to_dict(),
                "run_id": self.run_id,
                "renderer_multiplex": self.renderer_multiplex,
            }

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._config = config
        self._generation_server: GenerationServer = config.generation_server.build()

        # A taskset under a local alias id can be imported only after this process registers it.
        taskset_module = _local_taskset_module(config.environment.taskset)
        if taskset_module is not None:
            register_local_taskset_alias(taskset_module)

        # Verifiers reads `VF_RUN_ID` at each call, not at import. All workers set the same id, so
        # they share one sandbox label and one creation limiter.
        os.environ["VF_RUN_ID"] = config.run_id
        self._verifiers_env = vf.load_environment(
            vf.resolve_env_config(config.environment)
        )

        # Holds `env.serving()` open from `setup_async` to `close`.
        self._serving = contextlib.AsyncExitStack()

        # In-flight rollout tasks, so `close` can cancel them.
        self._running_rollouts: set[asyncio.Task[Rollout]] = set()
        # Shielded session releases: a strong reference keeps each running if its rollout is
        # cancelled, and `close` waits for them.
        self._session_releases: set[
            asyncio.Task[dict[str, VerifiersGenerationMetadata | None]]
        ] = set()
        self._train_client_config: vf.TrainClientConfig

    async def setup_async(
        self,
        *,
        tokenizer_config: HuggingFaceTokenizer.Config,
        renderer_config: RendererConfig,
        hf_assets_path: str,
        vision_processor_config: VisionProcessor.Config | None = None,
    ) -> None:
        """Start the local servers this worker's episodes use:

        1. `no_proxy` lists 127.0.0.1, so the local calls below skip the host's HTTP proxy.
        2. Our generation server: Verifiers' model calls -> `generate_fn`.
        3. `env.serving()`: Verifiers' interception server (the agent's model calls go through it)
           and its shared tools. It must stay open until `close`, so an `AsyncExitStack` holds it
           across the two calls.

        Verifiers builds its renderer from `renderer_config` and the tokenizer files in
        `hf_assets_path`, so `tokenizer_config` is unused.
        """
        del tokenizer_config
        if vision_processor_config is not None:
            # TODO: pass the vision processor to the renderer this worker's train client builds.
            raise NotImplementedError(
                "Verifiers environments do not support image prompts yet; unset "
                "Controller.Config.vision_processor."
            )

        if not isinstance(renderer_config, RenderersConfigAdapter):
            raise ValueError(
                "Verifiers' train client builds the renderer from a `renderers` config, the same "
                "config TitanRL uses: configure the renderer with from_renderers(...)"
            )

        # Bypass `http_proxy` for loopback calls: Verifiers' HTTP client proxies 127.0.0.1 unless
        # `no_proxy` lists it. Append the loopback names: ".corp" -> ".corp,127.0.0.1,localhost".
        no_proxy_entries = (
            os.environ.get("no_proxy"),
            os.environ.get("NO_PROXY"),
            "127.0.0.1",
            "localhost",
        )
        no_proxy = ",".join(dict.fromkeys(entry for entry in no_proxy_entries if entry))
        os.environ["no_proxy"] = os.environ["NO_PROXY"] = no_proxy

        # Verifiers' train client runs in this process, so it calls this server on the loopback
        # address.
        await self._generation_server.start()
        await self._serving.enter_async_context(self._verifiers_env.serving())
        self._train_client_config = vf.TrainClientConfig(
            base_url=self._generation_server.base_url,
            # The local endpoint does not authenticate. An empty environment
            # variable name makes Verifiers send its required "EMPTY" value.
            api_key_var="",
            renderer=renderer_config.get_renderers_config(),
            multiplex=self._config.renderer_multiplex,
            renderer_model_name=hf_assets_path,
        )

        # The end of `BaseRolloutWorker.setup_async`, which this worker skips: Verifiers builds its own renderer.
        GarbageCollector.freeze(
            "Full GC before freezing the rollout worker's setup objects"
        )
        self.start_process_metrics()

    async def close(self) -> None:
        """Cancel the rollouts still running, stop serving the env and the generation server, then
        wait for the session releases left running. Each cancelled `run_slot` stops its own sandbox,
        e.g. removes its Docker container.
        """
        # TODO: a killed worker never runs `close`, so its running sandboxes (e.g. Docker
        # containers) stay up. Removing them needs a cleanup that runs outside the worker.

        # Rollouts unwind before the server's close: the generators close first, so calls end at once.
        # With a live generator, a late call takes one generation, capped by `worker_close_timeout_s`.
        running_rollouts = list(self._running_rollouts)
        for rollout_task in running_rollouts:
            rollout_task.cancel()
        await asyncio.gather(*running_rollouts, return_exceptions=True)
        await self._serving.aclose()
        await self._generation_server.close()
        # A rollout cancelled during its release wait left the release running. The server's close
        # cancelled its calls.
        await asyncio.gather(*self._session_releases, return_exceptions=True)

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
        """Run one task `group_size` times in Verifiers, then compute rewards and advantages."""
        # Each group sets it again. That's safe: every group's `generate_fn` routes the same way.
        self._generation_server.set_generate_fn(generate_fn)

        # ======== Build the task ========
        if not isinstance(sample, VerifiersTaskSample):
            raise TypeError(
                f"Verifiers rollouts need a VerifiersTaskSample, got {type(sample).__name__}"
            )

        # The sample carries only the task's data; the env's taskset gives its class and config.
        task_type = self._verifiers_env.taskset.task_type()
        task = task_type(
            data=task_type.data_type().model_validate(sample.verifiers_task_data),
            config=self._verifiers_env.config.taskset.task,
        )

        # ======== Run the episodes ========
        # Verifiers plans one `RunSlot` per episode; `run_slot` runs it with the env's retries.
        slots = self._verifiers_env.slots(task, n=group_size)
        async with asyncio.TaskGroup() as task_group:
            rollout_tasks = [
                task_group.create_task(
                    self._run_single_rollout(
                        release_session_fn=release_session_fn,
                        slot=slot,
                        sampling=(
                            sampling
                            if sampling.seed is None
                            else replace(sampling, seed=sampling.seed + rollout_id)
                        ),
                        group_id=group_id,
                        rollout_id=rollout_id,
                    )
                )
                for rollout_id, slot in enumerate(slots)
            ]
            for rollout_task in rollout_tasks:
                self._running_rollouts.add(rollout_task)
                # Remove the task from the set once it finishes, fails or is cancelled.
                rollout_task.add_done_callback(self._running_rollouts.discard)

        # ======== Collect Verifiers' rewards and compute advantages ========
        group = await self.make_scored_group(
            rollouts=[rollout_task.result() for rollout_task in rollout_tasks],
            sample=sample,
            group_id=group_id,
        )
        group.metrics += self.flush_process_metrics(group_id)
        return group

    async def _run_single_rollout(
        self,
        *,
        release_session_fn: ReleaseSessionFn,
        slot: RunSlot,
        sampling: RequestSampling,
        group_id: int,
        rollout_id: int,
    ) -> Rollout:
        """Run one Verifiers episode and return its rollout. Any exception makes it ERROR_INFRA."""

        try:
            # ======== Run the episode and release its sessions ========
            model_context = vf.ModelContext(
                client=self._train_client_config,
                model=self._generation_server.model_id,
                sampling=vf.SamplingConfig(
                    temperature=sampling.temperature,
                    top_p=sampling.top_p,
                    max_tokens=sampling.max_tokens,
                    seed=sampling.seed,
                    # top-k logprobs to retrieve, for score centering or top-k/top-p replay
                    # (0: none)
                    logprobs=sampling.num_topk_logprobs,
                    **({} if sampling.top_k is None else {"top_k": sampling.top_k}),
                ),
            )

            # Session ids (= Verifiers trace ids) opened by this rollout; a retried episode
            # adds more.
            session_ids: list[str] = []

            def start_session(trace: vf.Trace) -> None:
                # Verifiers calls this for each new trace. A retried agent that starts over gets a
                # new trace under the same id: it keeps its session, and the session's policy
                # versions and metrics start over.
                # TODO(https://github.com/felipemello1/verifiers/issues/4): a retry that restores a
                #   checkpoint rewinds its trace without calling this, so the session keeps the rewound
                #   calls' versions and metrics. Fix: join calls by a request id (Verifiers' `ModelCall`
                #   keeps none). For versions alone: return `weight_versions` (needs one per token span;
                #   `Completion` has one min/max per call).
                if trace.id not in session_ids:
                    session_ids.append(trace.id)

                self._generation_server.start_session(
                    session_id=trace.id, group_id=group_id, sampling=sampling
                )

            # TODO: free each session's KV cache once its agent stops. Today the release waits for
            #   grading. Needs a Verifiers agent-end hook.
            async def end_and_release_sessions() -> (
                dict[str, VerifiersGenerationMetadata | None]
            ):
                # End before release: a call in flight uses its routing session until it returns.
                generation_metadata = await asyncio.gather(
                    *(
                        self._generation_server.end_session(session_id=session_id)
                        for session_id in session_ids
                    )
                )
                await asyncio.gather(
                    *(
                        release_session_fn(routing_session_id=session_id)
                        for session_id in session_ids
                    )
                )
                return dict(zip(session_ids, generation_metadata, strict=True))

            try:
                verifiers_episode = await self._verifiers_env.run_slot(
                    slot=slot, ctx=model_context, on_trace=start_session
                )
            finally:
                # Shielded: cancelling the rollout during this wait must not skip the release.
                session_release = asyncio.create_task(end_and_release_sessions())
                self._session_releases.add(session_release)
                session_release.add_done_callback(self._session_releases.discard)
                generation_metadata_by_session = await asyncio.shield(session_release)

            # ======== Pick the policy's trace ========
            # Traces of the last attempt only, one per agent; only the policy's trains.
            trainable_traces = [
                trace for trace in verifiers_episode.traces if trace.agent.trainable
            ]

            # TODO: allow several trainable traces per episode, e.g. Verifiers' `best_of_n` env.
            if len(trainable_traces) != 1:
                raise ValueError(
                    "Verifiers expects one trainable trace per rollout; got "
                    f"{len(trainable_traces)}"
                )
            (trace,) = trainable_traces

            # ======== Convert it to turns and a status ========
            # Verifiers' graph trace becomes TitanRL's linear rollout turns.
            turns = self.trace_to_rollout_turns(
                trace=trace,
                generation_metadata=generation_metadata_by_session[trace.id],
                group_id=group_id,
                rollout_id=rollout_id,
                num_topk_logprobs=sampling.num_topk_logprobs,
            )
            status = self.rollout_status(
                verifiers_episode=verifiers_episode, trace=trace
            )

            # TODO: Many of these should be metrics, not logs.
            logs = verifiers_rollout_logs(
                verifiers_episode=verifiers_episode, trace=trace
            )

            # No turns: nothing the policy wrote trains, so a trainable status becomes ERROR_INFRA.
            if not turns and status.is_trainable():
                status = RolloutStatus.ERROR_INFRA
                logs["errors"].append(
                    {
                        "type": "no_trainable_token",
                        "message": f"{trace.id}: no model call has a trainable token",
                    }
                )

            # ======== Record the reward and logs ========
            # Attach Verifiers' named rewards (raw scores; `trace.reward` is their weighted sum) and
            # metrics to turn 0, e.g. verifiers/reward/solved. Skip None (never computed).
            if turns:
                turns[0].metrics.extend(
                    m.Metric(f"verifiers/reward/{name}", m.Mean(reward.score))
                    for name, reward in trace.rewards.items()
                    if reward is not None
                )
                turns[0].metrics.extend(
                    m.Metric(f"verifiers/metric/{name}", m.Mean(value))
                    for name, value in trace.metrics.items()
                    if value is not None
                )

            # A trainable errored trace keeps a reward only if the env fixed one for its stop in
            # Verifiers' `scoring.skip` (e.g. `format_violation`, a timeout). `Rubric.error_reward`,
            # when set, replaces it.
            skip_reason = trace.info.get("scoring_skipped")
            scoring_skipped_with_reward = (
                skip_reason is not None and trace.rewards.get(skip_reason) is not None
            )
            if status is RolloutStatus.DROPPED:
                # Log the grader's drop reason here (`log_failed_rollout` skips non-errors).
                logger.info(
                    "rollout group=%d/rollout=%d dropped by the env's grader: %s",
                    group_id,
                    rollout_id,
                    trace.dropped,
                )
            elif (
                turns
                and status.is_trainable()
                and (not status.is_error() or scoring_skipped_with_reward)
            ):
                # Verifiers' reward goes on the last turn, where `RewardFromVerifiers` reads it.
                # TODO: provide better support to carry rewards per trace
                turns[-1].env_rewards[VERIFIERS_REWARD_KEY] = trace.reward

            rollout = Rollout(
                group_id=group_id,
                rollout_id=rollout_id,
                status=status,
                turns=turns,
                logs=logs,
            )
        except Exception as error:
            # e.g. `run_slot` raised, or the trace can't be converted
            rollout = Rollout(
                group_id=group_id,
                rollout_id=rollout_id,
                status=RolloutStatus.ERROR_INFRA,
                logs={"errors": [error_entry(error)]},
            )

        log_failed_rollout(rollout)

        return rollout

    @staticmethod
    def rollout_status(
        *, verifiers_episode: vf.Episode, trace: vf.Trace
    ) -> RolloutStatus:
        """Map a Verifiers trace to its status. `RolloutStatus` says which statuses train.

        status                     the trace ...
        COMPLETED                  finished, and so did its episode
        DROPPED                    was dropped by the env's grader, e.g. a judge found the reference answer wrong
        ERROR                      failed on a HarnessError or TaskError, e.g. the agent's `pkill -f`
                                   killed its harness
        ERROR_INFRA                ended before the policy's first answer, failed on any other error
                                   (e.g. SandboxError, a 502), or finished in an episode that failed
                                   (e.g. a judge)
        ERROR_PARSE                ended on a response its harness rejected (Verifiers' `format_violation`),
                                   e.g. no usable compaction summary
        ERROR_TIMEOUT              missed a deadline after the policy's first answer (agent, finalize, scoring)
        ERROR_UNKNOWN              was truncated for a reason not mapped here, e.g. the RLM harness's
                                   `compaction_failed`
        FIRST_PROMPT_TOO_LONG      got a 400 on its first model call (the prompt reached `max_rollout_tokens`)
        TRUNCATED_LENGTH           ended after a completion hit `max_tokens`, or used up a Verifiers token
                                   budget (`max_input_tokens`, `max_output_tokens`, `max_total_tokens`,
                                   `max_turn_tokens`)
        TRUNCATED_MAX_TURNS        hit max_turns
        TRUNCATED_PROMPT_TOO_LONG  ended on a 400 on a later model call (the prompt reached `max_rollout_tokens`)
        """
        # Check `is not None`: an empty drop reason ("") still means the grader dropped it.
        if trace.dropped is not None:
            return RolloutStatus.DROPPED

        # TODO: an error type or a deadline says where a rollout broke, not who broke it.
        # We could add more granularity e.g. Harbor wraps a sandbox error in a TaskError.
        last_call_error = trace.calls[-1].error if trace.calls else None
        refused = last_call_error is not None and last_call_error.status_code == 400

        # A first prompt that doesn't fit can't train, so nothing after it changes the status.
        # TODO: drop from the dataset tasks whose first prompt doesn't fit. Today each one starts a
        #   sandbox per rollout and ends FIRST_PROMPT_TOO_LONG. Needs the prompt's token count when
        #   the dataset loads.
        if refused and trace.num_turns == 0:
            return RolloutStatus.FIRST_PROMPT_TOO_LONG

        # The policy never answered (e.g. the sandbox didn't start, or the harness died before
        # its first model call), so the failure isn't the policy's, and there is nothing to train.
        if trace.num_turns == 0:
            return RolloutStatus.ERROR_INFRA

        if trace.is_timeout or verifiers_episode.is_timeout:
            return RolloutStatus.ERROR_TIMEOUT

        if trace.ok and not verifiers_episode.ok:
            return RolloutStatus.ERROR_INFRA

        if refused and (trace.ok or trace.last_error.status_code == 400):
            return RolloutStatus.TRUNCATED_PROMPT_TOO_LONG

        if not trace.ok:
            # A failed trace always records its error. The newest one ended the trace.
            if trace.last_error.type in ("HarnessError", "TaskError"):
                return RolloutStatus.ERROR
            return RolloutStatus.ERROR_INFRA

        # The harness rejected the policy's response, and Verifiers doesn't grade such a trace.
        if trace.is_format_violation:
            return RolloutStatus.ERROR_PARSE

        if not trace.is_truncated:
            return RolloutStatus.COMPLETED

        if trace.stop_condition == "max_turns":
            return RolloutStatus.TRUNCATED_MAX_TURNS

        # TODO: support more granularity
        if trace.stop_condition in (
            "max_input_tokens",
            "max_output_tokens",
            "max_total_tokens",
            "max_turn_tokens",
        ):
            return RolloutStatus.TRUNCATED_LENGTH

        if trace.calls and trace.calls[-1].finish_reason == "length":
            return RolloutStatus.TRUNCATED_LENGTH

        return RolloutStatus.ERROR_UNKNOWN

    @staticmethod
    def trace_to_rollout_turns(
        *,
        trace: vf.Trace,
        generation_metadata: VerifiersGenerationMetadata | None,
        group_id: int,
        rollout_id: int,
        num_topk_logprobs: int,
    ) -> list[RolloutTurn]:
        """Flatten a Verifiers trace into TitanRL rollout turns, one per span of trainable tokens.

        Example, one branch: user [1, 2], sampled [3, 4], tool result [5, 6], sampled [7, 8].
        A turn stores its prompt as the length it shares with the previous turn's prompt +
        completion (`prompt_prefix_len`), plus the new tokens (`prompt_delta_token_ids`):

            turn 0   prefix 0, delta [1, 2]   completion [3, 4]   env_messages [tool result]
            turn 1   prefix 4, delta [5, 6]   completion [7, 8]

        A node shared by several branches is emitted once. Every turn gets the rollout-wide
        min/max policy version from the generation server; generator metrics go on turn 0 only.

        With ``num_topk_logprobs`` > 0 (score centering or top-k/top-p sampling), each turn also
        gets its completion tokens' top-k logprobs from the trace (`_padded_topk_logprobs`).
        """
        if generation_metadata is None:
            if any(any(node.mask) for node in trace.nodes):
                raise ValueError(
                    "Verifiers trace has trainable tokens but no generation metadata"
                )
            return []

        node_index = {id(node): index for index, node in enumerate(trace.nodes)}
        trained_nodes: set[int] = set()
        replied_nodes: set[int] = set()
        last_turn_by_node: dict[int, RolloutTurn] = {}
        turns: list[RolloutTurn] = []
        # The last appended turn's prompt + completion; not reset between branches
        previous_token_ids = np.empty(0, dtype=np.int32)

        for branch in trace.branches:
            # Skip untrainable branches (e.g. a rejected compaction attempt); any node shared
            # with a trainable branch still trains on that branch.
            if not branch.trainable:
                continue

            # int32 and float32 arrays; the turns below keep views of them.
            token_ids = branch.token_ids
            logprobs = branch.logprobs
            # [num_tokens, k] each, or None without top-k rows.
            topk_token_ids = topk_logprobs = None
            if num_topk_logprobs > 0:
                topk_token_ids, topk_logprobs = _padded_topk_logprobs(
                    branch.sampler_support,
                    num_tokens=len(token_ids),
                    k=num_topk_logprobs,
                )
            branch_offset = 0
            reply_to: RolloutTurn | None = None

            for node in branch.nodes:
                index = node_index[id(node)]
                mask = node.mask

                # Validate `node` before slicing `branch.logprobs`, which silently pads missing
                # logprobs with 0.0 and drops extras.
                num_sampled = int(np.count_nonzero(mask))
                if (
                    len(mask) != len(node.token_ids)
                    or len(node.logprobs) != num_sampled
                ):
                    raise ValueError(
                        f"Verifiers trace {trace.id} branch {branch.index} node {index}: "
                        f"{len(node.token_ids)} tokens, {len(mask)} mask entries, "
                        f"{num_sampled} sampled tokens, {len(node.logprobs)} logprobs"
                    )

                if node.sampled and num_sampled:
                    if index in trained_nodes:
                        mask = np.zeros_like(mask)
                    else:
                        trained_nodes.add(index)

                for start, end in _trainable_token_spans(mask):
                    absolute_start = branch_offset + start
                    absolute_end = branch_offset + end
                    prompt_prefix_len, prompt_delta_token_ids = split_prompt(
                        token_ids[:absolute_start], previous=previous_token_ids
                    )
                    previous_token_ids = token_ids[:absolute_end]

                    # TODO: record `RolloutTurn.prompt_messages` so saved rollouts include the task
                    #   prompt (empty today). Full per-turn copies scale as O(turns^2); turn 0 alone
                    #   would show the task.
                    turns.append(
                        RolloutTurn(
                            rollout_id=RolloutTurnID(
                                group_id=group_id,
                                rollout_id=rollout_id,
                                turn_id=len(turns),
                            ),
                            prompt_prefix_len=prompt_prefix_len,
                            prompt_delta_token_ids=prompt_delta_token_ids,
                            completion_token_ids=token_ids[
                                absolute_start:absolute_end
                            ].astype(np.int32, copy=False),
                            completion_logprobs=logprobs[
                                absolute_start:absolute_end
                            ].astype(np.float32, copy=False),
                            completion_topk_token_ids=(
                                None
                                if topk_token_ids is None
                                else topk_token_ids[absolute_start:absolute_end]
                            ),
                            completion_topk_logprobs=(
                                None
                                if topk_logprobs is None
                                else topk_logprobs[absolute_start:absolute_end]
                            ),
                            min_policy_version=generation_metadata.min_policy_version,
                            max_policy_version=generation_metadata.max_policy_version,
                            completion_message=message_to_wire(node.message),
                            metrics=(
                                list(generation_metadata.metrics) if not turns else []
                            ),
                        )
                    )
                    last_turn_by_node[index] = turns[-1]
                if node.sampled:
                    reply_to = last_turn_by_node.get(index)
                elif reply_to is not None and index not in replied_nodes:
                    replied_nodes.add(index)
                    reply_to.env_messages.append(message_to_wire(node.message))
                branch_offset += len(node.token_ids)
        return turns


def _padded_topk_logprobs(
    support: vf.SamplerSupport | None, *, num_tokens: int, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """A branch's top-k logprobs as ``[num_tokens, k]`` id and logprob arrays, padded with
    id 0 and logprob -inf, which the loss reads as outside the head.

    Verifiers stores each token's sampler support flat (its top-k head, or its kept set with
    top-k/top-p sampling): token i owns the next ``counts[i]`` entries (0 for tokens that
    weren't sampled).

    Example (k = 3):

        support.ids      = [5,    8,    2,    4,    1]
        support.logprobs = [-0.1, -2.5, -0.3, -0.9, -1.2]
        support.counts   = [0, 2, 3]
        -> ids      [[0, 0, 0],          [5, 8, 0],          [2, 4, 1]]
           logprobs [[-inf, -inf, -inf], [-0.1, -2.5, -inf], [-0.3, -0.9, -1.2]]

    A head can have fewer than k entries: `renderers` drops every token tied with the k-th, so
    the result doesn't depend on how the engine broke the tie. With bf16 logits such ties are
    common.
    """
    # `logprobs` is None when the engine returned the ids without their logprobs.
    num_rows = (
        None if support is None or support.logprobs is None else len(support.counts)
    )
    if num_rows != num_tokens:
        raise ValueError(
            "score centering or top-k/top-p sampling needs top-k logprobs for every token of a "
            "Verifiers trace, "
            f"got {'none' if num_rows is None else num_rows} for {num_tokens} tokens"
        )

    counts = support.counts[:, None]
    if (counts > k).any():
        raise ValueError(
            f"top-k logprobs with {counts.max()} entries, more than k = {k}"
        )

    starts = (np.cumsum(support.counts) - support.counts)[:, None]
    columns = np.arange(k)
    # Columns past a token's entries point at one padding entry appended at the end.
    flat = np.where(columns < counts, starts + columns, len(support.ids))
    ids = np.append(support.ids, 0).astype(np.int32)[flat]
    logprobs = np.append(support.logprobs, -np.inf).astype(np.float32)[flat]
    return ids, logprobs


def _trainable_token_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open `(start, end)` spans where `mask` is True.

    Example:
        _trainable_token_spans(np.array([False, True, True, False, True]))  # -> [(1, 3), (4, 5)]
    """
    # Pad with False on both ends so every True run has a False->True start and True->False end.
    edges = np.flatnonzero(
        np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    )
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def _local_taskset_module(taskset: VerifiersTasksetConfig) -> str | None:
    """Return the module backing a locally registered taskset alias."""
    module = type(taskset).__module__
    alias = module.replace(".", "_").lower()
    return module if taskset.id == alias else None


def verifiers_rollout_logs(
    verifiers_episode: vf.Episode, trace: vf.Trace
) -> dict[str, Any]:
    """Summarize how a Verifiers rollout ended, for ``Rollout.logs``.

    Keeps the error messages and tracebacks (a failed harness's message ends
    with its stderr), per-phase wall time and model-call latency. For example,
    ``agent_sec=7200 model_sec=6900
    slowest_model_call_sec=1801`` on an agent timeout points at slow generation,
    not the task.
    """
    timing = trace.timing
    call_seconds = [call.time.duration for call in trace.calls]
    return {
        "verifiers_trace_id": trace.id,
        "task": trace.task.key,
        "stop_condition": trace.stop_condition,
        "dropped": trace.dropped,
        # Retried attempts' errors too, so one rollout can add several to `rollout/errors/<type>`.
        "errors": [
            error.model_dump(mode="json")
            for error in (*verifiers_episode.errors, *trace.errors)
        ],
        "setup_sec": timing.setup.duration,
        "agent_sec": timing.agent.duration,
        "model_sec": timing.agent.model.duration,
        "harness_sec": timing.agent.harness.duration,
        "scoring_sec": timing.scoring.duration,
        "model_calls": len(call_seconds),
        "failed_model_calls": sum(call.error is not None for call in trace.calls),
        "slowest_model_call_sec": max(call_seconds, default=0.0),
    }
