# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HTTP generation server connecting Verifiers to TitanRL."""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import logging
from dataclasses import dataclass

from typing import TYPE_CHECKING

import numpy as np
from aiohttp import web

from torchtitan.config import Configurable
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import Completion, GenerateFn, Prompt

if TYPE_CHECKING:
    from torchtitan.rl.generator.types import SamplingConfig

logger = logging.getLogger(__name__)

_SESSION_ID_HEADER = "X-Session-ID"

# Compact JSON: renderers' client finds the routed-experts base64 by the exact bytes
# `"routed_experts":{"data":"` (`renderers.client.ROUTED_EXPERTS_DATA_PREFIX`), and
# json.dumps' default separators would write `": "` instead.
_compact_json_dumps = functools.partial(json.dumps, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class VerifiersGenerationMetadata:
    """TorchTitan generation data aggregated over one Verifiers rollout.

    Verifiers sends the trace ID as the generation session ID, but does not
    retain TorchTitan policy versions or generator metrics in the returned
    trace. The generation server therefore records their rollout-wide span.
    """

    min_policy_version: int
    """Oldest policy version used to generate the completion."""

    max_policy_version: int
    """Newest policy version used to generate the completion."""

    metrics: list[m.Metric]
    """Metrics from every generation in the rollout, merged with `m.fold`."""


class GenerationServer(Configurable):
    """Serves TitanRL's `generate_fn` as the vLLM endpoint that Verifiers' train client calls.

    Each rollout worker runs one, on the worker's host:

        Verifiers' train client --POST /inference/v1/generate--> GenerationServer
                                  (X-Session-ID: the trace id)        |
                                                                      generate_fn --> generator
                                <---- token ids + logprobs ----------  <-- Completion --

    Verifiers keeps each completion's tokens and logprobs in its trace, and, when its train client
    asks for top logprobs (score centering or top-k/top-p sampling), each token's top-k head.
    This server keeps what a trace has no field for: each session's policy versions and
    generator metrics.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        host: str = "127.0.0.1"
        """Interface on which the local HTTP server listens."""

        max_rollout_tokens: int
        """Context length; set it to the generator's ``max_model_len``.
        Prompts of this many tokens or more get a 400.

        The server advertises this value as ``max_model_len`` through
        ``GET /v1/models`` so Verifiers can reject longer prompts before
        forwarding them to the generator.
        """

        def __post_init__(self) -> None:
            if self.max_rollout_tokens <= 0:
                raise ValueError("max_rollout_tokens must be positive")

    model_id = "torchtitan"

    def __init__(self, config: Config) -> None:
        self.host = config.host
        self.max_rollout_tokens = config.max_rollout_tokens
        self.generate_fn: GenerateFn | None = None
        self.runner: web.AppRunner | None = None
        self.bound_port: int | None = None
        self.request_counts: dict[str, int] = {}
        self.generation_metadata: dict[str, VerifiersGenerationMetadata] = {}

        # Each session's rollout group, e.g. {"9f3c": 7}: the generator needs it per call.
        self.group_ids: dict[str, int] = {}
        # Each session's run sampling, which its calls must keep: see `start_session`.
        self.sampling_by_session: dict[str, SamplingConfig] = {}

    @property
    def port(self) -> int:
        if self.bound_port is None:
            raise RuntimeError("GenerationServer has not started")
        return self.bound_port

    @property
    def base_url(self) -> str:
        """OpenAI-compatible base URL used by the local Verifiers client."""
        return f"http://{self.host}:{self.port}/v1"

    def set_generate_fn(self, generate_fn: GenerateFn) -> None:
        self.generate_fn = generate_fn

    async def start(self) -> None:
        if self.runner is not None:
            return
        # aiohttp refuses a body over 1 MiB by default: a prompt past ~150K token ids. Verifiers'
        # interception server, which forwards these calls, accepts 1 GiB.
        app = web.Application(client_max_size=1024**3)
        app.router.add_get("/healthz", self._handle_health_request)
        app.router.add_get("/v1/models", self._handle_models_request)
        app.router.add_post("/inference/v1/generate", self._handle_generate_request)
        runner = web.AppRunner(app, access_log_class=_DebugAccessLogger)
        await runner.setup()
        # Port 0: the OS picks a free port. Each rollout worker runs its own server,
        # so a fixed port would collide.
        site = web.TCPSite(runner, self.host, 0)
        await site.start()
        sockets = getattr(site._server, "sockets", None)
        if not sockets:
            await runner.cleanup()
            raise RuntimeError("generation server did not bind a listening socket")
        self.runner = runner
        self.bound_port = int(sockets[0].getsockname()[1])
        logger.info(
            "Verifiers generation server listening on http://%s:%d",
            self.host,
            self.bound_port,
        )

    async def close(self) -> None:
        runner = self.runner
        if runner is not None:
            await runner.cleanup()
        self.runner = None
        self.bound_port = None
        self.request_counts.clear()
        self.generation_metadata.clear()
        self.group_ids.clear()
        self.sampling_by_session.clear()

    def start_session(
        self, *, session_id: str, group_id: int, sampling: SamplingConfig
    ) -> None:
        """Accept model calls for `session_id`, as calls of rollout group `group_id`. A call
        whose temperature, top-k or top-p differ from `sampling` (an env's own) answers 422."""
        self.group_ids[session_id] = group_id
        self.sampling_by_session[session_id] = sampling

    def end_session(self, *, session_id: str) -> VerifiersGenerationMetadata | None:
        """Refuse further calls for `session_id`, and return its generation metadata."""
        self.group_ids.pop(session_id, None)
        self.sampling_by_session.pop(session_id, None)
        self.request_counts.pop(session_id, None)
        return self.generation_metadata.pop(session_id, None)

    async def _handle_health_request(self, request: web.Request) -> web.Response:
        del request
        return web.json_response({"status": "ok"})

    async def _handle_models_request(self, request: web.Request) -> web.Response:
        """Return OpenAI-compatible model metadata for Verifiers clients."""
        del request
        model: dict[str, object] = {
            "id": self.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "torchtitan",
            "max_model_len": self.max_rollout_tokens,
        }
        return web.json_response({"object": "list", "data": [model]})

    async def _handle_generate_request(self, request: web.Request) -> web.Response:
        """Run one model call through `generate_fn`. Its error answers:

            503  `generate_fn` is not set yet
            400  a prompt with no room for an output token
            422  no X-Session-ID header, a session `start_session` didn't open, a malformed body, or
                 a temperature, top-k or top-p other than the run's
            500  `generate_fn` raised, or the completion's token ids and logprobs differ in length
            502  no completion, no top-k logprobs when asked for them, or a finish reason other
                 than "stop" or "length"

        Example request and reply (one completion of 2 tokens):

            headers  {"X-Session-ID": "9f3c..."}
            body     {"token_ids": [151644, 872, ...],
                      "sampling_params": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 512,
                                          "stop_token_ids": [151645], "logprobs": 1, ...}}
            reply    {"request_id": "9f3c.../request=0",
                      "choices": [{"token_ids": [9707, 151645], "finish_reason": "stop",
                                   "completion_logprobs": {"data": "<base64 float32>",
                                                           "shape": [2], "dtype": "float32"}}]}

        With score centering the request also asks for top-k logprobs
        (`_requested_num_topk_logprobs`), and the reply carries ``"compact_logprobs"``
        (`_compact_logprobs`) instead of ``"completion_logprobs"``. With top-k/top-p sampling it
        also carries each token's kept set as ``"sampling_mask"`` (`_packed_sampling_mask`).

        With router replay, the choice also holds the experts of the tokens from
        ``sampling_params.routed_experts_prompt_start`` on (12 prompt tokens, start 10):

            "routed_experts": {"data": "<base64 uint8>", "shape": [3, 48, 8], "start": 10,
                               "dtype": "uint8"}
        """
        # ======== Check the request ========
        if self.generate_fn is None:
            return web.json_response(
                {"error": "TorchTitan GenerateFn is not ready"}, status=503
            )

        session_id = request.headers.get(_SESSION_ID_HEADER)
        if not session_id:
            return web.json_response(
                {"error": f"missing {_SESSION_ID_HEADER} header"}, status=422
            )

        try:
            body = await request.json()
            prompt_token_ids = _validate_token_ids(
                body.get("token_ids"), field_name="token_ids"
            )
            sampling = _parse_sampling_config(
                body.get("sampling_params"), num_prompt_tokens=len(prompt_token_ids)
            )
            if body.get("features") is not None:
                raise ValueError("multimodal features are not supported")
        except (TypeError, ValueError) as error:
            return web.json_response({"error": str(error)}, status=422)

        # After reading the body: `end_session` may have run during that await.
        group_id = self.group_ids.get(session_id)
        if group_id is None:
            return web.json_response(
                {"error": f"session {session_id!r} has no rollout group"}, status=422
            )
        # The training batch builder scores every token at the run's temperature, and replays
        # kept sets only when the run samples with top-k/top-p.
        run_sampling = self.sampling_by_session[session_id]
        call_params = (sampling.temperature, sampling.top_k, sampling.top_p)
        run_params = (run_sampling.temperature, run_sampling.top_k, run_sampling.top_p)
        if call_params != run_params:
            return web.json_response(
                {
                    "error": f"sampling_params (temperature, top_k, top_p) = {call_params} "
                    f"differ from the run's {run_params}: the trainer assumes the run's"
                },
                status=422,
            )

        # vLLM needs room for one output token. Keep vLLM's wording: Verifiers' harnesses match it
        # as a context overflow.
        if len(prompt_token_ids) >= self.max_rollout_tokens:
            return web.json_response(
                {
                    "error": f"This model's maximum context length is {self.max_rollout_tokens} "
                    f"tokens, and the prompt has {len(prompt_token_ids)} tokens, "
                    "leaving no room for an output token"
                },
                status=400,
            )

        # ======== Generate ========
        request_index = self.request_counts.get(session_id, 0)
        self.request_counts[session_id] = request_index + 1
        request_id = f"{session_id}/request={request_index}"
        try:
            completion = await self.generate_fn(
                Prompt(token_ids=prompt_token_ids),
                request_id=request_id,
                group_id=group_id,
                routing_session_id=session_id,
                sampling_config=sampling,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            # TODO: at shutdown, every call still in flight fails here and logs a traceback. Raise a
            # typed error on generator close and log it at info, without the traceback, as the TODO
            # in `MessageEnvRolloutWorker` also plans.
            logger.exception("TorchTitan generation failed for %s", request_id)
            return web.json_response({"error": str(error)}, status=500)

        # ======== Check the completion, and keep its versions and metrics ========
        if completion is None:
            return web.json_response(
                {"error": f"generation returned no completion for {request_id}"},
                status=502,
            )
        if len(completion.token_ids) != len(completion.token_logprobs):
            return web.json_response(
                {"error": "completion token IDs and logprobs have different lengths"},
                status=500,
            )
        if sampling.num_topk_logprobs > 0 and completion.topk_token_ids is None:
            return web.json_response(
                {"error": f"generation returned no top-k logprobs for {request_id}"},
                status=502,
            )
        if completion.finish_reason not in ("stop", "length"):
            return web.json_response(
                {
                    "error": "generation finished without a usable completion: "
                    f"{completion.finish_reason}"
                },
                status=502,
            )

        # The session may have ended during `generate_fn`: Verifiers stopped waiting for this call,
        # so its tokens are not in the rollout. Skip its metadata (see the TODO in
        # `VerifiersRolloutWorker._run_single_rollout`).
        if session_id in self.group_ids:
            previous = self.generation_metadata.get(session_id)
            self.generation_metadata[session_id] = VerifiersGenerationMetadata(
                min_policy_version=(
                    completion.min_policy_version
                    if previous is None
                    else min(previous.min_policy_version, completion.min_policy_version)
                ),
                max_policy_version=(
                    completion.max_policy_version
                    if previous is None
                    else max(previous.max_policy_version, completion.max_policy_version)
                ),
                # Fold so a long rollout holds one set of generator records, not one per
                # generation: every full GC walks them.
                metrics=m.fold(
                    completion.metrics
                    if previous is None
                    else [*previous.metrics, *completion.metrics]
                ),
            )

        # ======== Reply ========
        # Pack logprobs as one base64 float32 array for `renderers` (16K tokens encode+decode
        # on CPU: 2.6 ms vs 31 ms for one JSON dict per token).
        if sampling.num_topk_logprobs > 0:
            logprobs_field: dict[str, object] = {
                "compact_logprobs": _compact_logprobs(
                    completion, replays_kept_sets=sampling.filters_vocab
                )
            }
            if sampling.filters_vocab:
                # The top-k rows are the kept sets (padded with -inf): `renderers` takes each
                # token's head as its kept set and checks that its logprobs sum to 1.
                logprobs_field["sampling_mask"] = _packed_sampling_mask(completion)
        else:
            logprobs = np.asarray(completion.token_logprobs, dtype=np.float32)
            logprobs_field = {
                "completion_logprobs": {
                    "data": base64.b64encode(logprobs.tobytes()).decode(),
                    "shape": [len(logprobs)],
                    "dtype": "float32",
                }
            }
        routed_experts_field: dict[str, object] = {}
        if completion.routed_expert_ids is not None:
            # TODO: if worker memory runs out on long agent rollouts, keep the rows per session
            # on the generator and send 4-byte row handles through Verifiers; fetch rows for
            # trained rollouts only.
            # TODO: splice the base64 into the body instead of passing it through json.dumps
            # (112 -> 27 ms per reply at 65k rows). Not done: with new rows per turn a bridged
            # turn is ~2k rows, 3.5 -> 1.4 ms.
            rows = completion.routed_expert_ids
            # "data" first: see `_compact_json_dumps`.
            routed_experts_field["routed_experts"] = {
                "data": base64.b64encode(rows.tobytes()).decode(),
                "shape": list(rows.shape),
                "start": sampling.routed_experts_prompt_start,
                "dtype": str(rows.dtype),
            }
        return web.json_response(
            {
                "request_id": completion.request_id,
                "choices": [
                    {
                        "index": 0,
                        "token_ids": completion.token_ids,
                        **logprobs_field,
                        **routed_experts_field,
                        "finish_reason": completion.finish_reason,
                    }
                ],
                "prompt_logprobs": None,
                "kv_transfer_params": None,
            },
            dumps=_compact_json_dumps,
        )


class _DebugAccessLogger(web.AbstractAccessLogger):
    """Log each request at DEBUG on the ``aiohttp.access`` logger.

    aiohttp's default logs one INFO line per request, most of the process's log lines. To see them,
    run with ``TITAN_LOG_LEVEL=DEBUG``: aiohttp checks the level once per connection, so it must be
    set before the server starts.
    """

    @property
    def enabled(self) -> bool:
        # False skips the per-request timing and formatting.
        return self.logger.isEnabledFor(logging.DEBUG)

    def log(
        self, request: web.BaseRequest, response: web.StreamResponse, time: float
    ) -> None:
        self.logger.debug(
            "%s %s %d %.3fs session=%s",
            request.method,
            request.path,
            response.status,
            time,
            request.headers.get(_SESSION_ID_HEADER),
        )


def _validate_token_ids(value: object, *, field_name: str) -> list[int]:
    """Validate an untyped JSON value as integer token IDs and return it."""
    if not isinstance(value, list) or not set(map(type, value)) <= {int}:
        raise ValueError(f"{field_name} must be a list of integer token IDs")
    return value


def _parse_sampling_config(value: object, *, num_prompt_tokens: int):
    """Convert Verifiers' vLLM sampling payload to TorchTitan config."""
    from torchtitan.rl.generator.types import RequestSampling

    if not isinstance(value, dict):
        raise ValueError("sampling_params must be an object")
    supported = {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "max_tokens",
        "seed",
        "stop_token_ids",
        "routed_experts_prompt_start",
    }
    protocol_fields = {
        "logprobs",
        "extra_args",
        "skip_special_tokens",
    }
    unsupported = set(value) - supported - protocol_fields
    if unsupported:
        raise ValueError(f"unsupported sampling parameters: {sorted(unsupported)}")
    num_topk_logprobs = _requested_num_topk_logprobs(value)
    # Verifiers sends top_k=-1 (no top-k, unless the rollouter sets it) and min_p=0.0 on every
    # call. min_p filtering isn't supported: the generators return no kept sets for it.
    top_k, min_p = value.get("top_k", -1), value.get("min_p", 0.0)
    if type(top_k) is not int or top_k < -1 or min_p != 0.0:
        raise ValueError(
            "sampling_params need top_k -1, 0 or a positive int, and min_p 0.0; "
            f"got top_k={top_k!r}, min_p={min_p!r}"
        )

    # The generator stops only on these ids; the renderer client always sends them.
    stop_token_ids = _validate_token_ids(
        value.get("stop_token_ids"),
        field_name="stop_token_ids",
    )
    # The rollouter always sends these. Without them the generator would silently use
    # SamplingConfig's defaults (temperature 0.8, max_tokens 100).
    missing = {"temperature", "top_p", "max_tokens"} - set(value)
    if missing:
        raise ValueError(f"sampling_params must include {sorted(missing)}")

    # Verifiers sets it on a bridged turn, so the reply holds only the rows its trace lacks.
    # vLLM's own bound, checked here: an HTTP value outside it would fail the generator call.
    routed_experts_prompt_start = value.get("routed_experts_prompt_start", 0)
    if (
        type(routed_experts_prompt_start) is not int
        or not 0 <= routed_experts_prompt_start <= num_prompt_tokens
    ):
        raise ValueError(
            "sampling_params.routed_experts_prompt_start must be an integer in "
            f"[0, {num_prompt_tokens}], got {routed_experts_prompt_start!r}"
        )

    return RequestSampling(
        temperature=float(value["temperature"]),
        top_p=float(value["top_p"]),
        top_k=top_k if top_k > 0 else None,
        max_tokens=int(value["max_tokens"]),
        seed=value.get("seed"),
        stop_token_ids=stop_token_ids,
        num_topk_logprobs=num_topk_logprobs,
        routed_experts_prompt_start=routed_experts_prompt_start,
    )


def _requested_num_topk_logprobs(sampling_params: dict) -> int:
    """How many top-k logprobs a request asks for, 0 for none. `renderers` sends one of:

        {"logprobs": 1}                                                    -> 0
        {"logprobs": n, "extra_args": {"prl_compact_logprobs": True}}, n > 1 -> n

    For score centering's k, `renderers` asks for n = k + 2 and keeps at most k per token.
    """
    num_logprobs = sampling_params.get("logprobs", 1)
    extra_args = sampling_params.get("extra_args") or {}
    if num_logprobs == 1 and not extra_args:
        return 0
    if (
        type(num_logprobs) is int
        and num_logprobs > 1
        and extra_args == {"prl_compact_logprobs": True}
    ):
        return num_logprobs
    raise ValueError(
        "sampling_params must ask for logprobs=1, or logprobs > 1 with extra_args "
        f"{{'prl_compact_logprobs': True}}; got logprobs={num_logprobs!r}, "
        f"extra_args={extra_args!r}"
    )


def _compact_logprobs(
    completion: Completion, *, replays_kept_sets: bool
) -> dict[str, object]:
    """A completion's logprobs in `renderers`' compact format (``u32-f32-le-v1``, the format
    prime-rl's vLLM server sends).

    Each token gets a row of ids: its sampled id, then its top-k ids, leaving out -inf entries
    (they pad a kept set under top-k/top-p sampling, and `renderers` rejects them). A matching
    row holds their logprobs. The reply packs all id rows, then all logprob rows, into one
    base64 string.

    Example (2 tokens, k = 2):

        sampled ids  [7, 9]               top-k ids  [[7, 3], [4, 5]]
        id rows      [7, 7, 3], [9, 4, 5]
        offsets      [0, 3, 6]            (where each row starts)
        data         base64(6 ids as uint32, then 6 logprobs as float32, little-endian)

    A sampled token that is also in its top-k (7 above) appears twice, with the same
    logprob; `renderers` checks that the two agree. A kept set already holds its sampled
    token, so with `replays_kept_sets` each row is the kept set alone (`renderers` needs it
    exact): top-k ids [[7, 3], [9, 0]] with -inf on the 0 -> id rows [7, 3], [9].
    """
    assert completion.topk_token_ids is not None
    assert completion.topk_logprobs is not None
    token_ids = np.asarray(completion.token_ids)
    token_logprobs = np.asarray(completion.token_logprobs, dtype=np.float32)
    ids = np.concatenate([token_ids[:, None], completion.topk_token_ids], axis=1)
    logprobs = np.concatenate(
        [token_logprobs[:, None], completion.topk_logprobs], axis=1
    )
    keep = np.ones(ids.shape, dtype=bool)
    keep[:, 0] = not replays_kept_sets
    keep[:, 1:] = completion.topk_logprobs != -np.inf
    data = ids[keep].astype("<u4").tobytes() + logprobs[keep].astype("<f4").tobytes()
    return {
        "format": "u32-f32-le-v1",
        "offsets": [0, *np.cumsum(keep.sum(axis=1)).tolist()],
        "num_top_logprobs": completion.topk_token_ids.shape[1],
        "data": base64.b64encode(data).decode(),
    }


def _packed_sampling_mask(completion: Completion) -> dict[str, object]:
    """Each token's kept set, the entries of its top-k row other than -inf, in the packed form
    `renderers` reads (prime-rl's): flat int32 ``ids`` and per-token ``counts``.

    Example: top-k ids [[7, 3], [9, 0]], top-k logprobs [[-0.2, -1.7], [0.0, -inf]]
    -> ids [7, 3, 9], counts [2, 1], each a base64 ``{data, shape, dtype}`` int32 array.
    """
    assert completion.topk_token_ids is not None
    assert completion.topk_logprobs is not None
    kept = completion.topk_logprobs != -np.inf
    arrays = {
        "ids": completion.topk_token_ids[kept].astype(np.int32),
        "counts": kept.sum(axis=1).astype(np.int32),
    }
    return {
        name: {
            "data": base64.b64encode(array.tobytes()).decode(),
            "shape": [len(array)],
            "dtype": "int32",
        }
        for name, array in arrays.items()
    }
