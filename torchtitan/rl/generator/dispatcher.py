# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The generator's request dispatch across data-parallel replicas and completion fan-in."""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cloudpickle
import torch
import torch.distributed as dist

from torchtitan.rl.generator.types import (
    EngineRequest,
    FinishedRequest,
    RequestMetricsInputs,
)
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import Completion
from torchtitan.rl.routing.intra_generator import IntraGeneratorRouter

logger = logging.getLogger(__name__)

# Shutdown bound for rank 0's result-reader thread after sending _StopDrain;
# bounds teardown if Monarch's local port delivery fails during actor crash cleanup.
_READER_JOIN_TIMEOUT_S = 2.0


class RequestDispatcher:
    """Handles the generator's DP/TP request dispatch.

    Every rank holds one dispatcher; methods act according to the rank's role:
    - Rank 0 is the coordinator (and DP0's tp_rank=0): it holds the outstanding
      generations, routes requests, opens the fan-in port, and resolves every
      completion -- its own replica's locally, peers' from a reader thread's
      buffer that the engine-loop thread drains after each step and before
      each decision. State and methods only ever used on rank 0 are prefixed
      ``rank0_``.
    - Other DP's tp_rank=0 send their finished requests to rank 0 over the port.
    - tp_rank!=0 hold no outputs; their dispatcher only carries the layout.

    Supported rank layout:

        global_rank = dp_rank * tp_degree + tp_rank

    EP reuses the same global-rank -> (dp, tp) mapping, so it needs no special
    handling here.

    Data flow:

    Take DP=2, TP=2 for example. Only rank 0 holds the replies and talks to the
    controller, so requests finished by any other DP replica must be sent
    back ("fanned in") to rank 0:

        controller --generate--> rank 0  (registers the generation)
                                   |
            rank0_route(): pick a DP rank for the queued requests
                                   |   (broadcast in the LoopDecision, elsewhere)
              +--------------------+--------------------+
              v                                         v
        DP0's tp_rank=0 (i.e. rank 0)               DP1's tp_rank=0 (i.e. rank 2)
          engine.step()                             engine.step()
          resolve own replies locally   <--port--   send finished requests to rank 0
                                                    (tp_rank!=0: hold no outputs)
        rank 0 reader thread: receive() -> buffer; the engine-loop thread drains it
        after each step and before each decision
    """

    def __init__(
        self,
        *,
        rank: int,
        dp_rank: int,
        tp_rank: int,
        dp_degree: int,
        broadcast_group: dist.ProcessGroup,
        intra_generator_router: IntraGeneratorRouter.Config,
        open_result_channel: Callable[[], tuple[Any, Callable[[], Any]]] | None,
    ):
        self._rank = rank
        self._dp_degree = dp_degree
        self.dp_rank = dp_rank
        self._tp_rank = tp_rank
        # Reused for the one-time result-port broadcast (see ``setup``).
        self._broadcast_group = broadcast_group

        # RANK 0: generations taken off the queue and not yet answered, keyed by
        # request id. An entry is removed once its reply is resolved, with the
        # completion or an error. Only rank 0 ever populates this.
        self._rank0_outstanding_generations: dict[str, OutstandingGeneration] = {}

        # --- Result fan-in (only when DP>1) ---
        # rank 0 opens the channel, reads peer messages on a dedicated thread
        # concurrently with blocking engine.step() bursts, and resolves buffered
        # replies on the engine-loop thread. ``_result_port`` is the sending
        # end, held only by peer tp_rank=0. All None for DP=1.
        self._open_result_channel = open_result_channel
        self._result_port: Any | None = None
        self._rank0_receive_result: Callable[[], Any] | None = None
        self._rank0_stop_port: Any | None = None
        self._rank0_ready_results: collections.deque[
            _FinishedRequests | _RejectedRequests
        ] = collections.deque()
        self._rank0_reader_thread: threading.Thread | None = None
        self._rank0_on_result_drain_failure: Callable[[Exception], None] | None = None

        # --- DP routing ---
        # RANK-0 DP routing: pick a DP rank per request, reserving its load until
        # the completion resolves.
        self._rank0_dp_router: IntraGeneratorRouter | None = (
            intra_generator_router.build(dp_degree=self._dp_degree)
            if self._rank == 0 and self._dp_degree > 1
            else None
        )
        if self._rank0_dp_router is not None:
            # Callers append without waking the engine loop. Only the loop thread
            # drains these buffers and mutates the router and its session indexes.
            self._rank0_pending_session_releases: collections.deque[
                str
            ] = collections.deque()
            self._rank0_pending_group_releases: collections.deque[
                int
            ] = collections.deque()
            # Only the last pinned generator receives a session release. Every
            # generator receives the group release, even with non-sticky routing.
            self._rank0_group_sessions: dict[int, set[str]] = {}
            self._rank0_session_groups: dict[str, int] = {}

    def rank0_register_generation(
        self,
        request_id: str,
        reply: concurrent.futures.Future[Completion],
    ) -> None:
        """RANK 0: register a generation taken off the queue, whose ``reply`` is resolved with
        ``request_id``'s completion."""
        if request_id in self._rank0_outstanding_generations:
            raise AssertionError(f"request_id {request_id!r} is already in flight")
        self._rank0_outstanding_generations[request_id] = OutstandingGeneration(
            reply=reply
        )

    def rank0_num_outstanding_generations(self) -> int:
        """RANK 0: the number of outstanding generations (reply unresolved).

        A generation stays registered until its completion comes back, so it stays
        counted while any peer DP rank is still running it.
        """
        return len(self._rank0_outstanding_generations)

    def rank0_release_sessions(self, session_ids: list[str]) -> None:
        """Buffer finished sessions for the engine-loop thread to unpin."""
        if self._rank0_dp_router is not None and session_ids:
            self._rank0_pending_session_releases.extend(session_ids)

    def rank0_release_groups(self, group_ids: list[int]) -> None:
        """Buffer finished groups for the engine-loop thread to unpin."""
        if self._rank0_dp_router is not None and group_ids:
            self._rank0_pending_group_releases.extend(group_ids)

    def _rank0_untrack_session(self, session_id: str) -> None:
        group_id = self._rank0_session_groups.pop(session_id, None)
        if group_id is not None:
            sessions = self._rank0_group_sessions[group_id]
            sessions.remove(session_id)
            if not sessions:
                del self._rank0_group_sessions[group_id]

    def _rank0_drain_session_releases(self) -> None:
        """Drop completed pins before new sessions can evict live ones."""
        assert self._rank0_dp_router is not None
        while self._rank0_pending_session_releases:
            session_id = self._rank0_pending_session_releases.popleft()
            self._rank0_untrack_session(session_id)
            self._rank0_dp_router.release_session(session_id)
        while self._rank0_pending_group_releases:
            group_id = self._rank0_pending_group_releases.popleft()
            for session_id in self._rank0_group_sessions.pop(group_id, ()):
                del self._rank0_session_groups[session_id]
                self._rank0_dp_router.release_session(session_id)

    def rank0_route(self, requests: list[EngineRequest]) -> list[list[EngineRequest]]:
        """RANK 0: pick which DP rank serves each queued request.

        Returns a fixed-length (``dp_degree``) list; index == DP rank. Each rank
        later admits only its own slice. With a single DP rank, everything goes
        to DP rank 0; otherwise ``IntraGeneratorRouter`` reserves a DP rank per
        request and that reservation is released when the request's completion
        resolves.
        """
        if self._rank0_dp_router is None:
            return [requests.copy()]

        self._rank0_drain_session_releases()
        requests_per_dp_rank: list[list[EngineRequest]] = [
            [] for _ in range(self._dp_degree)
        ]
        for request in requests:
            session_id = request.routing_session_id
            dp_rank = self._rank0_dp_router.reserve(
                request.request_id, routing_session_id=session_id
            )
            if (
                session_id is not None
                and self._rank0_session_groups.get(session_id) != request.group_id
            ):
                self._rank0_untrack_session(session_id)
                self._rank0_session_groups[session_id] = request.group_id
                self._rank0_group_sessions.setdefault(request.group_id, set()).add(
                    session_id
                )
            requests_per_dp_rank[dp_rank].append(request)

        return requests_per_dp_rank

    def rank0_stamp_min_policy_version(
        self,
        requests_per_dp_rank: list[list[EngineRequest]],
    ) -> None:
        """RANK 0: stamp each request's min policy version on its outstanding generation, for every
        request in this `LoopAction.STEP` decision, across all DP ranks. Without a KV reset the request
        may reuse KV cached under that version, so it is the oldest policy the completion can depend
        on. Rank 0 holds the outstanding generations regardless of which DP rank serves the request,
        so it stamps them all here."""
        for dp_requests in requests_per_dp_rank:
            for request in dp_requests:
                self._rank0_outstanding_generations[
                    request.request_id
                ].min_policy_version = request.min_policy_version

    def setup(self, on_result_drain_failure: Callable[[Exception], None]) -> None:
        """One-time setup before the engine loop starts (DP>1): distribute rank 0's
        result-fan-in port and start rank 0's reader thread.

        All ranks call this so the broadcast over the all-ranks ``_broadcast_group``
        completes; only TP rank 0 keep the port.
        """
        if self._dp_degree == 1:
            return

        # rank 0 opens the channel and keeps the receiving callback; it broadcasts
        # only the sending port to the peers.
        if self._rank == 0:
            if self._open_result_channel is None:
                raise RuntimeError(
                    "data-parallel generation requires a result-channel factory"
                )
            port, self._rank0_receive_result = self._open_result_channel()
            # Monarch Port objects need cloudpickle, so we cloudpickle it into bytes
            # first. Otherwise, broadcast_object_list will attempt to pickle the
            # port object with stdlib pickle and result in error.
            container = [cloudpickle.dumps(port)]
        else:
            container = [None]
        dist.broadcast_object_list(
            container, src=0, group=self._broadcast_group, device=torch.device("cpu")
        )
        assert container[0] is not None
        # Only peer TP rank 0s send finished requests to global rank 0, so only
        # they keep the port. Global rank 0 resolves locally and tp_rank!=0
        # produce no outputs.
        if self._rank != 0 and self._tp_rank == 0:
            self._result_port = cloudpickle.loads(container[0])
        if self._rank == 0:
            self._rank0_stop_port = port
            self._rank0_on_result_drain_failure = on_result_drain_failure
            self._rank0_reader_thread = threading.Thread(
                target=self._rank0_read_results_loop,
                name="dp-result-reader",
                daemon=True,
            )
            self._rank0_reader_thread.start()

    def process_finished_requests(
        self, finished_requests: list[FinishedRequest], policy_version: int
    ) -> None:
        """TP rank 0s report finished requests after each engine step:
          - Global rank 0 resolves its own replica's requests locally and drains
            peer results buffered by the reader thread;
          - every other TP rank 0 sends them over the port to rank 0.
          - Other ranks hold no finished outputs and do nothing.

        ``policy_version`` is the version installed when they finished.
        """
        if self._tp_rank != 0:
            return

        if self._rank == 0:
            self._rank0_resolve_generations(finished_requests, policy_version)
            self.rank0_drain_ready_results()
        elif finished_requests:
            self._result_port.send(
                _FinishedRequests(
                    requests=finished_requests, policy_version=policy_version
                )
            )

    def process_rejected_requests(
        self, rejected_requests: list[tuple[str, Exception]]
    ) -> None:
        """TP rank 0s report the requests their DP replica's engine rejected at admission:
        - global rank 0 fails its own replica's replies locally;
        - every other TP rank 0 sends them over the port to global rank 0;
        - other ranks rejected the same requests and do nothing.
        """
        if self._tp_rank != 0:
            return

        for request_id, exc in rejected_requests:
            logger.warning("Engine rejected request %s: %s", request_id, exc)
        if self._rank == 0:
            self._rank0_fail_generations(rejected_requests)
        else:
            self._result_port.send(_RejectedRequests(requests=rejected_requests))

    def _rank0_resolve_generations(
        self, finished_requests: list[FinishedRequest], policy_version: int
    ) -> None:
        """RANK 0: build each finished request's ``Completion``, including its metrics (rank 0
        is the only place that knows the request's admitted version), then resolve its reply."""
        for finished in finished_requests:
            # in flight when this one finished (includes itself; counted before the pop)
            inflight_requests_at_completion = float(
                len(self._rank0_outstanding_generations)
            )
            generation = self._rank0_outstanding_generations.pop(finished.request_id)

            metrics = _prepare_generation_request_metrics(finished.metrics_inputs)
            for metric_type in [m.Max, m.Mean]:
                metrics.append(
                    m.Metric(
                        "generator/inflight_requests_at_completion",
                        metric_type(inflight_requests_at_completion),
                    )
                )

            generation.reply.set_result(
                Completion(
                    # The version stamped at admission, and the version installed at finish.
                    min_policy_version=generation.min_policy_version,
                    max_policy_version=policy_version,
                    request_id=finished.request_id,
                    token_ids=finished.token_ids,
                    token_logprobs=finished.token_logprobs,
                    topk_token_ids=finished.topk_token_ids,
                    topk_logprobs=finished.topk_logprobs,
                    finish_reason=finished.finish_reason,
                    metrics=metrics,
                )
            )
            # Free the request's reserved load on its DP rank so load-aware
            # routing sees the accurate loads on DPs.
            if self._rank0_dp_router is not None:
                self._rank0_dp_router.release(finished.request_id)

    def _rank0_fail_generations(
        self, rejected_requests: list[tuple[str, Exception]]
    ) -> None:
        """RANK 0: fail the reply of each rejected request with its error."""
        for request_id, exc in rejected_requests:
            self._rank0_outstanding_generations.pop(request_id).reply.set_exception(exc)
            if self._rank0_dp_router is not None:
                self._rank0_dp_router.release(request_id)

    def rank0_drain_ready_results(self) -> None:
        """RANK 0: resolve every peer completion already buffered by the reader thread.

        Resolution errors route through ``on_result_drain_failure`` so the next
        decision broadcasts CLOSE to peers instead of leaving them stuck in a
        collective.
        """
        try:
            while self._rank0_ready_results:
                results = self._rank0_ready_results.popleft()
                if isinstance(results, _RejectedRequests):
                    self._rank0_fail_generations(results.requests)
                else:
                    self._rank0_resolve_generations(
                        results.requests, results.policy_version
                    )
        except Exception as exc:
            logger.exception("rank 0 result drain failed")
            assert self._rank0_on_result_drain_failure is not None
            self._rank0_on_result_drain_failure(exc)

    def _rank0_read_results_loop(self) -> None:
        """Read peer completions in parallel with blocking GPU engine.step() bursts."""
        assert self._rank0_receive_result is not None
        assert self._rank0_on_result_drain_failure is not None
        try:
            while not isinstance(results := self._rank0_receive_result(), _StopDrain):
                self._rank0_ready_results.append(results)
        except Exception as exc:
            logger.exception("rank 0 result reader thread failed")
            # EngineLoopQueue.close is thread-safe and a no-op once closed.
            self._rank0_on_result_drain_failure(exc)

    def fail_outstanding_generations(self, exc: BaseException) -> None:
        """RANK 0: fail outstanding replies and clear buffered results and session
        tracking after an exception or teardown."""
        for generation in self._rank0_outstanding_generations.values():
            if not generation.reply.done():
                generation.reply.set_exception(exc)
        self._rank0_outstanding_generations.clear()
        self._rank0_ready_results.clear()
        if self._rank0_dp_router is not None:
            self._rank0_pending_session_releases.clear()
            self._rank0_pending_group_releases.clear()
            self._rank0_group_sessions.clear()
            self._rank0_session_groups.clear()

    async def shutdown(self) -> None:
        """Stop rank 0's reader thread, if any (no-op elsewhere)."""
        reader_thread = self._rank0_reader_thread
        if reader_thread is None:
            return
        self._rank0_reader_thread = None
        try:
            self._rank0_stop_port.send(_StopDrain())
        except Exception:
            logger.exception("could not send stop message to the result reader")
        await asyncio.to_thread(reader_thread.join, _READER_JOIN_TIMEOUT_S)
        if reader_thread.is_alive():
            logger.warning(
                "result reader thread still running after %.0f s",
                _READER_JOIN_TIMEOUT_S,
            )


@dataclass(kw_only=True, slots=True)
class OutstandingGeneration:
    """A generation rank 0 took off the queue and has not answered yet: the `reply` it resolves with
    the `Completion`, and what it needs to build that `Completion`."""

    reply: concurrent.futures.Future[Completion]
    min_policy_version: int = field(init=False)
    """Policy version the request was admitted (sampled) under; the max is read at finish (see `Completion`)."""


@dataclass(frozen=True, slots=True)
class _FinishedRequests:
    """Requests a peer DP replica's engine finished, sent to rank 0 with the policy version
    installed when they finished."""

    requests: list[FinishedRequest]
    policy_version: int


@dataclass(frozen=True, slots=True)
class _RejectedRequests:
    """Requests a peer DP replica's engine rejected at admission, sent to rank 0 with each error."""

    requests: list[tuple[str, Exception]]


@dataclass(frozen=True, slots=True)
class _StopDrain:
    """Sentinel sent by rank 0 to stop its result-reader thread cleanly on shutdown."""


def _prepare_generation_request_metrics(inputs: RequestMetricsInputs) -> list[m.Metric]:
    """Prepare per-request generation metrics from the raw inputs.

    Each key describes this request only; validation renames every `generator/*` key it carries.

    Caveat for vLLM under `SamplingParams.n > 1`: vLLM stores one `RequestStateStats`
    per child request; the parent output exposes the **last-finishing**
    child's timeline. `arrival_time` is shared across siblings, but
    [`queued_ts`, `scheduled_ts`, `first_token_ts`, `last_token_ts`,
    `num_generation_tokens`, `num_preemptions`] describe one specific child -
    not an aggregate, not the first sibling's. The other `n-1` siblings' stats
    are dropped by vLLM at ``output_processor._finish_request``.
    """

    # TODO: Per-request fields here come from vLLM's RequestOutput.metrics
    # (RequestStateStats). Engine-aggregate stats, such as KV-cache usage,
    # prefix-cache hit rate, exact preemption counts, and batch occupancy, live
    # in SchedulerStats / IterationStats and require registering a
    # vllm.v1.metrics.loggers.StatLoggerBase via
    # LLMEngine.from_engine_args(..., stat_loggers=[...]); VllmOtelStatLogger
    # does this when VLLMEngine.Config.stat_logger is set.

    metric_values: dict[str, float] = {}
    if inputs.num_cached_tokens is not None:
        metric_values["generator/num_cached_tokens"] = inputs.num_cached_tokens

    if inputs.has_stats:
        metric_values["generator/queue_time_ms"] = (
            inputs.scheduled_ts - inputs.queued_ts
        ) * 1000
        metric_values["generator/num_preemptions"] = inputs.num_preemptions

        if inputs.num_generation_tokens > 0:
            metric_values["generator/time_to_first_token_ms"] = (
                inputs.first_token_latency * 1000
            )
            metric_values["generator/prefill_time_ms"] = (
                inputs.first_token_ts - inputs.scheduled_ts
            ) * 1000

        if inputs.num_generation_tokens > 1:
            first_to_last_token_ms = (
                inputs.last_token_ts - inputs.first_token_ts
            ) * 1000
            metric_values["generator/decode_time_ms"] = first_to_last_token_ms
            metric_values[
                "generator/inter_token_latency_ms"
            ] = first_to_last_token_ms / (inputs.num_generation_tokens - 1)

    # Emit each value with both Mean and Max aggregators.
    return [
        metric
        for key, value in metric_values.items()
        for metric in (m.Metric(key, m.Mean(value)), m.Metric(key, m.Max(value)))
    ]
