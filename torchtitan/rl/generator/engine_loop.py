# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The generator's SPMD engine loop and the thread it runs on."""

from __future__ import annotations

import asyncio
import concurrent.futures
import enum
import functools
import gc
import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TypeVar

import torch
import torch.distributed as dist

from torchtitan.observability import structured_logger as sl
from torchtitan.rl.generator.dispatcher import RequestDispatcher
from torchtitan.rl.generator.engine import GenerationEngine
from torchtitan.rl.generator.types import EngineRequest
from torchtitan.rl.rollout.types import Completion

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def _deadline_s(timeout_s: float | None) -> float | None:
    """`timeout_s` from now on the monotonic clock, or None for no deadline."""
    return None if timeout_s is None else time.monotonic() + timeout_s


class GeneratorUnavailableError(RuntimeError):
    """This generator's engine loop failed, so the generator serves no more calls."""


class EngineLoopThread:
    """A daemon thread running its own event loop, where the engine and the engine loop live.

    `engine.step()` blocks, so the engine and everything the engine loop touches run here,
    keeping the caller's (e.g. an actor's) event loop free to take calls while the engine steps.

    Args:
        name: The thread's name.
    """

    def __init__(self, name: str):
        self.event_loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self.event_loop.run_forever, name=name, daemon=True
        )
        self.thread.start()

    def call(self, fn: Callable[[], _T]) -> _T:
        """Call `fn` on the engine loop thread, in the caller's contextvars, and block until it returns.
        For setup, before the engine loop starts."""
        result: concurrent.futures.Future[_T] = concurrent.futures.Future()

        def call() -> None:
            # A plain callback rather than a task, which would re-raise a `SystemExit` out of
            # `run_forever` before resolving its future, leaving the caller waiting forever.
            try:
                result.set_result(fn())
            except BaseException as exc:
                result.set_exception(exc)

        # `call_soon_threadsafe` runs `call` in a copy of the caller's contextvars.
        self.event_loop.call_soon_threadsafe(call)
        return result.result()


class EngineLoop:
    """Drives concurrent `generate` calls and model state dict loads through one SPMD engine loop.

    Rank 0 puts each call on a thread-safe queue and awaits its reply. One background loop per
    rank executes the `LoopDecision` rank 0 makes from the queue. Rank 0 resolves each reply when
    its request finishes.

    Notice that the engine step, which is a TP collective, and the request intake are decoupled,
    so a new request can join mid-flight, instead of waiting for the current batch to drain.

    One loop iteration, the `RequestDispatcher` dispatches requests to different ranks and
    collects results. Take DP=1, TP=2 for example, after the caller fired generate(prompt_0) and
    generate(prompt_1):

        # request intake in `generate` takes a prompt, puts in a queue, releases control back to the caller
        generate(prompt_0): enqueue prompt_0, await reply_0   ┐ rank 0 owns the queue + replies
        generate(prompt_1): enqueue prompt_1, await reply_1   ┘ (other ranks are no-op)

        # meanwhile, the engine loop, which is its own coroutine, is continuously running.
        rank 0   _decide_next_action -> LoopDecision(STEP, [prompt_0, prompt_1])─┐  broadcast_object_list (gloo)
        rank 1   (blocked inside the broadcast) ─────────────────────────────────┘  decision from rank0 is broadcast

        # The loop now executes the decision. In this example: STEP.
        ALL      engine.add_requests([prompt_0, prompt_1])
        ALL      engine.step() * max_engine_steps_between_decisions # N step burst before a new decision

        # resolve the reply, waking up `generate` so it returns the result to the caller.
        # Note that prompt_1 can be done before prompt_0. The result is per request, not per batch.
        rank 0   request_dispatcher.process_finished_requests -> prompt_1 done? reply_1.set_result(Completion)
        rank 1   request_dispatcher.process_finished_requests -> no-op (tp_rank != 0, holds no replies)

    For DP>1, the requests will be routed among DPs first. See RequestDispatcher's docstring for more details.

    Threading: the engine and everything the loop touches (queue, replies, dispatcher) live on
    the engine loop thread, whose event loop is `event_loop`. `generate` and `load_model_state_dict`
    run on the caller's event loop and reach the loop only through the thread-safe queue and the
    `concurrent.futures.Future`s it resolves. `release_groups` is an exception: it pops cache-salt
    pins directly; each pop, like the loop's `setdefault`, is a single dict operation, atomic
    under the GIL. `wait` and `log_engine_stats` may also read the stall deadline and the engine's stats directly.

    A model state dict load rides the same loop: `load_model_state_dict` puts a
    `ModelStateDictLoadMessage` on the queue, which rank 0 turns into a
    `LoopDecision(LoopAction.LOAD_MODEL_STATE_DICT)` applied between step bursts. Without `drain`
    ("hot swap"), the load is applied at the next decision, mid-flight for running requests. With
    `drain`, rank 0 first stops admitting requests and keeps stepping the admitted ones until none
    is left, then loads; requests that arrive meanwhile are admitted right after the load:

        load(drain=True) queued, r0 admitted earlier, r1 arrives
        decision: STEP, admit nothing    # r0 keeps stepping; r1 is held back
        decision: STEP, admit nothing    # ... until r0 finishes
        decision: LOAD_MODEL_STATE_DICT
        decision: STEP, admit [r1]       # under the new weights

    The load fills the engine's weights through `fetch_model_state_dict`: with
    ``model_state_dict_load_mode="cpu_prefetch"`` a local copy from the pinned CPU buffers the
    network transfer already filled, with ``"gpu_fetch"`` the network transfer itself.

    Args:
        engine: The inference engine, built on the engine loop thread. The loop releases it on exit.
        event_loop: The engine loop thread's event loop.
        request_dispatcher: Dispatches requests across DP replicas and resolves their replies.
        rank: Global rank of this process.
        broadcast_group: All-ranks gloo group that `LoopDecision`s are broadcast over.
        max_engine_steps_between_decisions: ``Generator.Config``'s field.
        reset_kv_cache_on_model_state_dict_load: ``Generator.Config``'s field.
        fetch_model_state_dict: Fills the given model state dict tensors in place with the new
            weights and returns the keys it filled.
        stall_timeout_s: How long rank 0's busy loop may go with no decision or finished step once its first step
            returns, and how long a model state dict load may run, or None for no stall check.
    """

    def __init__(
        self,
        engine: GenerationEngine,
        *,
        event_loop: asyncio.AbstractEventLoop,
        request_dispatcher: RequestDispatcher,
        rank: int,
        broadcast_group: dist.ProcessGroup,
        max_engine_steps_between_decisions: int,
        reset_kv_cache_on_model_state_dict_load: bool,
        fetch_model_state_dict: Callable[[dict[str, torch.Tensor]], Iterable[str]],
        stall_timeout_s: float | None,
    ):
        self._engine: GenerationEngine | None = engine
        self._rank0_stall_timeout_s = stall_timeout_s if rank == 0 else None
        self._fetch_model_state_dict = fetch_model_state_dict
        self._event_loop = event_loop
        self._request_dispatcher = request_dispatcher
        self._rank = rank
        self._broadcast_group = broadcast_group
        self._max_engine_steps_between_decisions = max_engine_steps_between_decisions
        self._reset_kv_cache_on_model_state_dict_load = (
            reset_kv_cache_on_model_state_dict_load
        )
        # Read once: the engine is released on exit, and only the engine loop thread uses it.
        self._holds_session_kv = engine.holds_session_kv

        self.policy_version = 0
        # RANK 0: group id -> min policy version the group is pinned to, set at the
        # group's first admission and used as its prefix cache salt. Unused with
        # reset_kv_cache_on_model_state_dict_load. All rollouts of a group share the pin, so a
        # rollout first admitted after a load still reuses its group's prompt KV, at the
        # cost of depending on the group's older version. Only the controller knows when
        # a group makes no more generation calls, so entries live until it calls
        # `release_groups`.
        self._group_min_policy_versions: dict[int, int] = {}

        # Rank 0: messages `generate` and `load_model_state_dict` put; the loop takes them off to decide.
        self._queue = EngineLoopQueue(event_loop)

        # `_run` running on the engine loop thread's event loop, as a future any thread can await;
        # None until `start` starts it.
        self._future: concurrent.futures.Future[None] | None = None
        # RANK 0: when the busy loop must next decide, finish an engine step, or finish a load, for `wait`
        # to read. None while idle or without a stall timeout.
        self._rank0_stall_deadline_s: float | None = None
        # RANK 0: raised after broadcasting CLOSE so peers leave their collective first.
        self._rank0_result_drain_failure: Exception | None = None

    def start(self) -> None:
        """Start the loop on the engine loop thread (one-time, idempotent)."""
        if self._future is None:
            self._future = asyncio.run_coroutine_threadsafe(
                self._run(), self._event_loop
            )

    async def wait(self) -> None:
        """Wait until the loop exits, raising whatever crashed it. With a stall timeout it also raises
        `TimeoutError` on rank 0 once the busy loop passes its stall deadline."""
        if self._future is None:
            raise RuntimeError(
                "engine loop not started; call start_engine_loop before wait_engine_loop"
            )
        exited = asyncio.wrap_future(self._future)
        while self._rank0_stall_timeout_s is not None and not exited.done():
            deadline = self._rank0_stall_deadline_s
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(
                    f"engine loop made no progress within its {self._rank0_stall_timeout_s:g}s stall timeout"
                )
            # Check again at the deadline, had the loop made no progress since.
            await asyncio.wait(
                {exited},
                timeout=self._rank0_stall_timeout_s
                if deadline is None
                else deadline - time.monotonic(),
            )
        await exited

    async def generate(self, engine_request: EngineRequest) -> Completion:
        """RANK 0: queue `engine_request` and wait for its `Completion`. If the engine rejects the
        request at admission, only this call raises the engine's error."""
        self._rank0_check_running("generate")
        # Put the call on the queue; the loop will admit + process it, then resolve `reply`.
        reply: concurrent.futures.Future[Completion] = concurrent.futures.Future()
        self._queue.put(GenerationMessage(engine_request=engine_request, reply=reply))
        return await asyncio.wrap_future(reply)

    async def load_model_state_dict(self, version: int, *, drain: bool) -> None:
        """RANK 0: queue a model state dict load for `version` and wait until the loop has applied
        it. Loads queued together are applied once, at the highest version. With `drain`, the
        loop first finishes every admitted request and holds back new ones until the load is
        applied."""
        self._rank0_check_running("load_model_state_dict")
        reply: concurrent.futures.Future[None] = concurrent.futures.Future()
        self._queue.put(
            ModelStateDictLoadMessage(version=version, drain=drain, reply=reply)
        )
        await asyncio.wrap_future(reply)

    def release_groups(self, group_ids: list[int]) -> None:
        """RANK 0: drop the pinned cache salts of finished rollout groups."""
        # A pop can land partway through `_decide_next_action`'s stamping loop, so requests of a
        # released group in one batch can get different versions. If every batch must see one
        # consistent snapshot of the pins, send releases through the queue instead.
        for group_id in group_ids:
            self._group_min_policy_versions.pop(group_id, None)
        if self._holds_session_kv and self._rank == 0:
            self._queue.put(SessionReleaseMessage(group_ids=group_ids))

    def release_sessions(self, session_ids: list[str]) -> None:
        """RANK 0: release the held KV of sessions whose rollout ended (a no-op unless the
        engine holds session KV)."""
        if self._holds_session_kv and self._rank == 0:
            self._queue.put(SessionReleaseMessage(session_ids=session_ids))

    def log_engine_stats(self, step: int) -> None:
        """Log the engine's per-step stats, if it has any (rank 0)."""
        engine = self._engine
        if engine is not None and self._rank == 0:
            engine.log_stats(step)

    async def close(self) -> None:
        """Stop the loop, which releases the dispatcher and the engine on exit.

        Rank 0 closes the queue: calls already queued stay ahead of the `CloseMessage` that makes
        the loop quit, and later calls raise.
        """
        if self._rank == 0:
            self._queue.close(
                CloseMessage(),
                error_factory=functools.partial(RuntimeError, "generator is closed"),
            )

        if self._future is None:
            # The loop never started (or an earlier `close` already awaited it), so release here, on
            # the engine loop thread, which makes every engine call.
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    self._release_resources(), self._event_loop
                )
            )
            return
        try:
            await asyncio.wrap_future(self._future)
        except Exception:
            logger.exception("engine loop raised during shutdown")
        self._future = None

    def _rank0_check_running(self, endpoint_name: str) -> None:
        """Guard for the rank-0-only calls"""
        assert self._rank == 0, f"{endpoint_name} must be routed to rank 0 only"
        if self._queue.closed:
            raise self._queue.closed_error()
        if self._future is None:
            raise RuntimeError(
                "engine loop not started; call start_engine_loop on all ranks "
                f"before {endpoint_name}"
            )

    @sl.log_trace_span("engine_loop")
    async def _run(self) -> None:
        """Non-stop loop running on all ranks to produce new tokens.

        Rank 0 decides a `LoopDecision` and broadcasts it; ALL ranks apply it in
        lockstep until `LoopAction.CLOSE`. On crash, fail every outstanding reply so callers don't hang. On exit,
        release the dispatcher and the engine.

        `_decide_next_action` is consulted once every `max_engine_steps_between_decisions` steps (a burst),
        so new requests buffer and prefill together instead of on every step.

        Example:
            max_engine_steps_between_decisions = 16
            check `_decide_next_action` --> "STEP"         --> run engine.step 16 times
            check `_decide_next_action` --> "LOAD_MODEL_STATE_DICT" --> run `_load_model_state_dict`
            check `_decide_next_action` --> "STEP"         --> run engine.step 16 times
            check `_decide_next_action` --> "CLOSE"        --> stop
        """
        # Loop state (rank 0): engine requests taken off the queue but not yet put in a `LoopAction.STEP`.
        # We need to cache such requests in this field, so they can be carried across `_decide_next_action` calls.
        # Note these requests' parent `GenerationMessage`s have been registered as `OutstandingGeneration` in dispatcher.
        pending_engine_requests: list[EngineRequest] = []
        # Loop state (rank 0): model state dict loads taken off the queue but not yet applied. They
        # carry across decisions only while a drain waits for admitted requests to finish.
        pending_load_messages: list[ModelStateDictLoadMessage] = []
        # The last all-rank step check. A burst ending after a step stays awake
        # until the next check confirms that requests and cleanup have drained.
        has_unfinished_requests = False
        # Rank 0's step deadline arms once a first step returns, since that step can compile or autotune past it.
        stepped = False
        try:
            # One-time dispatcher setup before the loop starts. It waits on every rank when DP>1, so
            # it gets the stall deadline too, which the first idle decision clears.
            self._rank0_stall_deadline_s = _deadline_s(self._rank0_stall_timeout_s)
            self._request_dispatcher.setup(self._rank0_result_drain_failed)
            while True:
                # Rank 0 decides next decision; followers pass None and learn from the broadcast.
                decision = (
                    await self._decide_next_action(
                        pending_engine_requests,
                        pending_load_messages,
                        has_unfinished_requests=has_unfinished_requests,
                    )
                    if self._rank == 0
                    else None
                )
                self._rank0_stall_deadline_s = _deadline_s(self._rank0_stall_timeout_s)

                # Barrier(gloo, CPU): Ship rank 0's decision (incl. prompts) to every TP rank via gloo/CPU, off the
                # NCCL stream. broadcast_object_list mutates a list in place; `to_thread` runs the
                # blocking call in a worker so the event loop can still serve generate/load/close.
                # TODO(perf): overlap this broadcast with the step burst (pipeline the next decision) so
                # gloo transfer hides behind GPU compute.
                # TODO(perf): swap broadcast_object_list (double serialization of pickle+broadcast) for a byte
                # broadcast, to cut pickle overhead. i.e. serialize the decision to bytes on rank 0, then broadcast.
                # TODO: Revisit when enabling DP>1
                decision_broadcast_container = [decision] if self._rank == 0 else [None]
                await asyncio.to_thread(
                    dist.broadcast_object_list,
                    decision_broadcast_container,
                    src=0,
                    group=self._broadcast_group,
                    device=torch.device("cpu"),
                )
                # get rank 0's broadcasted decision
                decision = decision_broadcast_container[0]  # [num_ranks]

                if decision.action is LoopAction.CLOSE:
                    if self._rank == 0:
                        if self._rank0_result_drain_failure is not None:
                            raise self._rank0_result_drain_failure
                        _fail_loads(
                            pending_load_messages,
                            RuntimeError(
                                "generator closed before the load was applied"
                            ),
                        )
                    return

                self._engine.release_sessions(
                    decision.released_session_ids, decision.released_group_ids
                )

                if decision.action is LoopAction.LOAD_MODEL_STATE_DICT:
                    # The load gets a full stall timeout of its own, after the decision's broadcast.
                    self._rank0_stall_deadline_s = _deadline_s(
                        self._rank0_stall_timeout_s
                    )
                    await self._load_model_state_dict(decision.load_version)
                    # One load serves every load this decision coalesced (only rank 0 holds any).
                    for load in pending_load_messages:
                        load.reply.set_result(None)
                    pending_load_messages.clear()
                    continue  # back to the start for the next decision

                if decision.action is LoopAction.STEP:
                    # Rank 0 holds every outstanding generation, so it stamps the admitted (min) version for the
                    # whole decision.
                    # TODO: move under the engine_step call (register at generation_start, not admission).
                    # The way to do it is probably to change to RequestOutputKind.CUMULATIVE and mark per token.
                    if self._rank == 0:
                        self._request_dispatcher.rank0_stamp_min_policy_version(
                            decision.requests_per_dp_rank
                        )
                    # Admit only this rank's DP replica slice. TP ranks in the same
                    # replica compute the same dp_rank, so they add the identical
                    # set in the same FCFS order.
                    rejected_requests = self._engine.add_requests(
                        decision.requests_per_dp_rank[self._request_dispatcher.dp_rank]
                    )
                    if rejected_requests:
                        self._request_dispatcher.process_rejected_requests(
                            rejected_requests
                        )

                # Barrier (NCCL): engine.step() runs SPMD in lockstep.
                # The step burst `max_engine_steps_between_decisions` gives the generator time to buffer
                # new requests and avoid a prefill in between every engine decode step, which is inefficient.
                with sl.log_trace_span("vllm_engine_step_burst"):
                    for _ in range(self._max_engine_steps_between_decisions):
                        # After a full burst this is the value from before the last step.
                        # If that step finished all work, rank 0 decides once more without
                        # waiting and broadcasts an empty STEP, whose first check breaks.
                        # Cheaper than rechecking after every full burst, a collective on
                        # the busy path with multi-rank KV offload.
                        has_unfinished_requests = self._engine.has_unfinished_requests()
                        if not has_unfinished_requests:
                            break
                        if not stepped:
                            self._rank0_stall_deadline_s = None
                        finished_requests = self._engine.step()
                        stepped = True
                        self._rank0_stall_deadline_s = _deadline_s(
                            self._rank0_stall_timeout_s
                        )
                        self._request_dispatcher.process_finished_requests(
                            finished_requests, self.policy_version
                        )
                        await asyncio.sleep(0)  # let pending generate() calls enqueue

        except Exception as exc:
            logger.exception("engine loop crashed; failing all outstanding replies")
            if self._rank == 0:
                # Pickling drops `__cause__`, so the message names the crash for the caller.
                error_factory = functools.partial(
                    GeneratorUnavailableError,
                    f"generator's engine loop crashed: {exc!r}",
                )
                self._request_dispatcher.fail_outstanding_generations(error_factory())
                _fail_loads(pending_load_messages, exc)
                await self._rank0_close_and_fail_queue(error_factory)
            raise
        finally:
            await self._release_resources()

    async def _rank0_close_and_fail_queue(
        self, error_factory: Callable[[], GeneratorUnavailableError]
    ) -> None:
        """RANK 0: after the loop crashed, close the queue with `error_factory` if open and fail queued and later
        calls with the queue's error."""
        self._queue.close(CloseMessage(), error_factory=error_factory)
        # Puts that beat the close have scheduled their enqueue ahead of this task's next step.
        await asyncio.sleep(0)
        while not self._queue.empty():
            message = self._queue.get_nowait()
            if isinstance(
                message,
                (CloseMessage, ResultDrainFailureMessage, SessionReleaseMessage),
            ):
                continue
            if message.reply.set_running_or_notify_cancel():
                message.reply.set_exception(self._queue.closed_error())

    def _rank0_result_drain_failed(self, exc: Exception) -> None:
        """Wake the engine loop and make it fail with a result-drain error."""
        assert self._rank == 0
        self._queue.close(
            ResultDrainFailureMessage(exc=exc),
            error_factory=functools.partial(
                GeneratorUnavailableError, f"generator's result drain failed: {exc!r}"
            ),
        )

    async def _decide_next_action(
        self,
        pending_engine_requests: list[EngineRequest],
        pending_load_messages: list[ModelStateDictLoadMessage],
        *,
        has_unfinished_requests: bool,
    ) -> LoopDecision:
        """RANK 0: takes everything off the queue and picks the next action. Sleeps until there is
        something to do.
        """
        # * If there are outstanding generations, or KV transfers still running after final outputs, we
        #   empty the queue and make the next decision right away, so they can keep stepping.
        # * If a draining load is pending, decide right away too: its last admitted request may just
        #   have finished, and nothing else may arrive to wake the loop.
        # * Otherwise there is nothing to step, so we wait on the queue for the next decision.
        messages: list[EngineLoopMessage]
        if (
            self._request_dispatcher.rank0_num_outstanding_generations()
            or has_unfinished_requests
            or pending_load_messages
        ):
            messages = []
        else:
            if pending_engine_requests:
                raise AssertionError(
                    f"{len(pending_engine_requests)} pending engine requests but no outstanding "
                    "generation"
                )
            self._rank0_stall_deadline_s = None
            messages = [await self._queue.get()]

        # Take everything currently in the queue if there is any, so they all can be part of this decision.
        while not self._queue.empty():
            messages.append(self._queue.get_nowait())

        released_session_ids: list[str] = []
        released_group_ids: list[int] = []
        for message in messages:
            if isinstance(message, ResultDrainFailureMessage):
                # Peers are already waiting in the decision broadcast. Send them
                # CLOSE before rank 0 raises, or they remain blocked forever.
                self._rank0_result_drain_failure = message.exc
                return LoopDecision(action=LoopAction.CLOSE, requests_per_dp_rank=[])
            if isinstance(message, CloseMessage):
                # Drops nothing: the queue rejects puts once closed, so the `CloseMessage` is the last message.
                return LoopDecision(action=LoopAction.CLOSE, requests_per_dp_rank=[])
            if isinstance(message, SessionReleaseMessage):
                released_session_ids.extend(message.session_ids)
                released_group_ids.extend(message.group_ids)
                continue
            # Skip a call its caller already cancelled; once running, the reply ignores cancellation, so only
            # the loop resolves it.
            if not message.reply.set_running_or_notify_cancel():
                continue
            if isinstance(message, ModelStateDictLoadMessage):
                pending_load_messages.append(message)
            else:
                self._request_dispatcher.rank0_register_generation(
                    message.engine_request.request_id, message.reply
                )
                pending_engine_requests.append(message.engine_request)

        # A model state dict load takes priority over admitting new requests.
        # Generations are registered when taken off the queue, before admission, so the admitted
        # ones are those outstanding minus `pending_engine_requests`. Counting those too would
        # deadlock: the load would wait for them, and they wait for the load.
        num_admitted_generations = (
            self._request_dispatcher.rank0_num_outstanding_generations()
            - len(pending_engine_requests)
        )
        if (
            any(load.drain for load in pending_load_messages)
            and num_admitted_generations > 0
        ):
            # Drain: keep stepping the admitted requests, and admit nothing until the load.
            decision = LoopDecision(
                action=LoopAction.STEP,
                requests_per_dp_rank=self._request_dispatcher.rank0_route([]),
            )
        elif pending_load_messages:
            # Pending loads are coalesced into one, at the highest version: every load reads the
            # latest push from one TorchStore key, so the weights read are at least as new as any
            # version requested.
            decision = LoopDecision(
                action=LoopAction.LOAD_MODEL_STATE_DICT,
                requests_per_dp_rank=[],
                load_version=max(load.version for load in pending_load_messages),
            )
        else:
            # `LoopAction.STEP`: admit whatever is pending (may be empty -> just keep stepping in-flight work).
            for request in pending_engine_requests:
                if self._reset_kv_cache_on_model_state_dict_load:
                    # Each load resets all KV, so requests need no pin or salt.
                    request.min_policy_version = self.policy_version
                else:
                    request.min_policy_version = (
                        self._group_min_policy_versions.setdefault(
                            request.group_id, self.policy_version
                        )
                    )
            requests_per_dp_rank = self._request_dispatcher.rank0_route(
                pending_engine_requests
            )
            pending_engine_requests.clear()
            decision = LoopDecision(
                action=LoopAction.STEP,
                requests_per_dp_rank=requests_per_dp_rank,
            )
        decision.released_session_ids = released_session_ids
        decision.released_group_ids = released_group_ids
        return decision

    @sl.log_trace_span("load_model_state_dict_copy")
    async def _load_model_state_dict(self, version: int) -> None:
        """ALL RANKS: collectively load the model state dict through `fetch_model_state_dict`,
        wait for every rank to finish, and bump the policy version.

        Rank 0 replies to the load right after this returns, and the trainer may then
        overwrite the StorageVolume snapshot the other ranks read from. A fetch that fails on
        one rank stops every rank here instead of leaving the others in the next decision
        broadcast; a failure in an FSDP reshard or unshard relies on collective timeouts.
        """
        error: Exception | None = None
        try:
            self._engine.load_model_state_dict(self._fetch_model_state_dict)
        except Exception as e:
            # Log now: peers may be stuck in a collective until it times out.
            logger.exception("Model state dict load failed")
            error = e
        failed = torch.tensor([int(error is not None)])
        await asyncio.to_thread(dist.all_reduce, failed, group=self._broadcast_group)
        if error is not None:
            raise error
        if failed.item():
            raise RuntimeError("model state dict load failed on another generator rank")
        self.policy_version = version
        gc.collect()

    async def _release_resources(self) -> None:
        """Stop the dispatcher, fail the replies it left unresolved, and drop the engine. No-op
        once released."""
        # Stop the result-drain task on rank 0.
        await self._request_dispatcher.shutdown()

        # The loop has stopped; fail any replies it left unresolved so awaiting callers get an
        # exception instead of hanging.
        self._request_dispatcher.fail_outstanding_generations(
            RuntimeError("generator closed before the request finished")
        )

        if self._engine is not None:
            self._engine.shutdown()
            self._engine = None


# ---- Engine-loop queue: rank 0's queued calls; a LoopDecision broadcasts only their EngineRequests. ----


@dataclass(kw_only=True, slots=True)
class GenerationMessage:
    """A queued `generate` call: its `engine_request`, and what only rank 0 needs to answer the caller.
    Never broadcast; a `LoopDecision` carries just the `engine_request`."""

    engine_request: EngineRequest
    reply: concurrent.futures.Future[Completion]


@dataclass(kw_only=True, slots=True)
class ModelStateDictLoadMessage:
    """A queued model state dict load: the policy `version` to load, whether to `drain` admitted
    requests first, and the `reply` the engine loop resolves once the load has been applied."""

    version: int
    drain: bool
    reply: concurrent.futures.Future[None]


def _fail_loads(
    pending_load_messages: list[ModelStateDictLoadMessage], exc: BaseException
) -> None:
    """Fail the replies of `pending_load_messages`, which the engine loop took off the queue but never
    applied."""
    for load in pending_load_messages:
        if not load.reply.done():
            load.reply.set_exception(exc)


@dataclass(kw_only=True, slots=True)
class CloseMessage:
    """The shutdown signal (no payload) `EngineLoop.close` closes the queue with; the engine loop
    returns `LoopAction.CLOSE` when it sees one."""


@dataclass(kw_only=True, slots=True)
class SessionReleaseMessage:
    """Sessions (and every session of groups) whose held KV the engine loop releases; no reply."""

    session_ids: list[str] = field(default_factory=list)
    group_ids: list[int] = field(default_factory=list)


@dataclass(kw_only=True, slots=True)
class ResultDrainFailureMessage:
    """A failure from the rank-0 peer-result drain task."""

    exc: Exception


EngineLoopMessage = (
    GenerationMessage
    | ModelStateDictLoadMessage
    | CloseMessage
    | SessionReleaseMessage
    | ResultDrainFailureMessage
)


class EngineLoopQueue:
    """Rank 0's queue of `EngineLoopMessage`s for the engine loop.

    `put`, `close`, `closed`, and `closed_error` may run on any thread. The other methods must run on `event_loop`,
    which owns the queue.

    Args:
        event_loop: The engine loop thread's event loop.
    """

    def __init__(self, event_loop: asyncio.AbstractEventLoop) -> None:
        self._event_loop = event_loop
        self._queue: asyncio.Queue[EngineLoopMessage] = asyncio.Queue()
        # The function `close` gave, which builds the error each later put raises.
        self._closed_error_factory: Callable[[], RuntimeError] | None = None
        # Orders each put against `close`, so that no message can land behind the last one.
        self._lock = threading.Lock()

    @property
    def closed(self) -> bool:
        """Whether `close` has been called."""
        return self._closed_error_factory is not None

    def closed_error(self) -> RuntimeError:
        """A new error from `close`'s `error_factory`, since each raise of one instance adds to its traceback."""
        assert self._closed_error_factory is not None, "the queue is not closed"
        return self._closed_error_factory()

    def put(self, message: EngineLoopMessage) -> None:
        """Enqueue `message`; it lands on the next iteration of `event_loop`. Raises once closed."""
        with self._lock:
            if self._closed_error_factory is not None:
                raise self.closed_error()
            # asyncio.Queue is not thread-safe, so hand the put to the loop that owns it.
            self._event_loop.call_soon_threadsafe(self._queue.put_nowait, message)

    def close(
        self,
        last_message: EngineLoopMessage,
        *,
        error_factory: Callable[[], RuntimeError],
    ) -> None:
        """Queue `last_message` behind every message already put. Each later put raises `error_factory()`.
        No-op once closed."""
        with self._lock:
            if self._closed_error_factory is not None:
                return
            self._closed_error_factory = error_factory
            self._event_loop.call_soon_threadsafe(self._queue.put_nowait, last_message)

    async def get(self) -> EngineLoopMessage:
        """Wait for the next message."""
        return await self._queue.get()

    def get_nowait(self) -> EngineLoopMessage:
        """Take the next message; raises `asyncio.QueueEmpty` if there is none."""
        return self._queue.get_nowait()

    def empty(self) -> bool:
        """Whether no message is waiting."""
        return self._queue.empty()


class LoopAction(enum.Enum):
    """What the engine loop does each loop iteration (rank 0 decides; the choice is broadcast to all)."""

    STEP = "step"
    # run a burst of engine.step(); first admit any newly-queued requests.

    LOAD_MODEL_STATE_DICT = "load_model_state_dict"
    # load the latest model state dict between bursts

    CLOSE = "close"
    # stop the loop


@dataclass(kw_only=True, slots=True)
class LoopDecision:
    """The per-iteration decision rank 0 broadcasts so every rank acts identically.
    This is broadcasted (pickled) in the engine loop"""

    action: LoopAction

    requests_per_dp_rank: list[list[EngineRequest]] | None = None
    # Per-DP-rank requests to admit before a STEP burst; index == DP rank, fixed
    # length data_parallel_degree. Each rank admits only its own DP-rank slice.
    # (empty unless any queued)

    load_version: int | None = None
    # set iff action is LOAD_MODEL_STATE_DICT

    released_session_ids: list[str] = field(default_factory=list)
    released_group_ids: list[int] = field(default_factory=list)
    # sessions (and groups) whose held KV every rank releases before acting (session_kv_holder)
