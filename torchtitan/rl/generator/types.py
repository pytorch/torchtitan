# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inference-engine-agnostic data types shared by the generator's service, engine
loop, request dispatcher and inference engine."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from torchtitan.rl.rollout.types import Prompt


@dataclass(kw_only=True, slots=True)
class SamplingConfig:
    """A run's sampling parameters, set in recipes. The controller extends them into each
    request's `RequestSampling`."""

    temperature: float = 0.8
    """Sampling temperature. 0.0 = greedy, higher = more random."""

    top_p: float = 1.0
    """Nucleus sampling threshold: sample from the most likely tokens that hold ``top_p`` of the
    probability. Below 1.0 it needs ``top_k``, which bounds the kept set."""

    top_k: int | None = None
    """Sample from at most the ``top_k`` most likely tokens, fewer with ``top_p``; None keeps
    every token. The tokens kept form the set S, and each token is sampled from S renormalized:

        p = [A .50, B .30, C .15, D .05], top_k 3, top_p 0.7  ->  S = {A, B}, q_S = [.625, .375]

    vLLM applies ``top_p`` within the top-k, SGLang over the full vocabulary. On training
    requests each token's top-k row is S (`FinishedRequest.topk_logprobs`)."""

    max_tokens: int = 100
    """Maximum number of tokens to generate per completion."""

    def __post_init__(self) -> None:
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be None or >= 1, got {self.top_k}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_p < 1.0 and self.top_k is None:
            raise ValueError(
                f"top_p < 1 (got {self.top_p}) needs top_k, e.g. the model's recommended "
                "value: the trainer replays each sampled token's kept set, and top_k bounds its "
                "size (top-p alone can keep most of the vocabulary)."
            )

    @property
    def filters_vocab(self) -> bool:
        """Whether ``top_k`` or ``top_p`` samples from fewer tokens than the full vocabulary."""
        return self.top_k is not None or self.top_p < 1.0


@dataclass(kw_only=True, slots=True)
class RequestSampling(SamplingConfig):
    """One generation request's sampling: the run's `SamplingConfig` plus what the controller
    and the rollout worker fill in per request, so recipes never set these fields.

        RequestSampling(
            **asdict(SamplingConfig(temperature=1.0)),   # the recipe's
            stop_token_ids=[151645],                     # the renderer's
            num_topk_logprobs=32,                        # 0 on validation requests
            seed=7,                                      # the rollouter adds each sample's index
        )
    """

    stop_token_ids: list[int]
    """Renderer role-boundary stop tokens: the only ids that end a request (the engine's EOS
    stops are off)."""

    num_topk_logprobs: int
    """Top-k logprobs per generated token (the k most likely token ids and their logprobs), on
    top of the sampled token's logprob, which is always returned; 0 for none. On training
    requests, the policy loss's ``ScoreCentering.Config`` sets it, or ``top_k`` when sampling
    filters the vocabulary."""

    seed: int | None
    """RNG seed (None: nondeterministic). The rollouter offsets it per sample so a group's
    n=1 requests stay diverse while remaining reproducible."""

    routed_experts_prompt_start: int = 0
    """With ``Generator.Config.return_routed_experts``: the first token position whose
    experts the engine returns. The rollout worker sets it per turn, so a turn gets only
    the rows its sample doesn't have yet; 0 returns them all."""

    def __post_init__(self) -> None:
        # Explicit base call: zero-argument super() fails in slots dataclasses.
        SamplingConfig.__post_init__(self)
        if self.top_k is not None and 0 < self.num_topk_logprobs < self.top_k:
            raise ValueError(
                f"num_topk_logprobs ({self.num_topk_logprobs}) must be 0 or >= top_k "
                f"({self.top_k}): with top-k sampling the top-k logprobs hold the kept set."
            )


@dataclass(kw_only=True, slots=True)
class EngineRequest:
    """One `generate` call's request for the engine, awaiting admission; what a `LoopDecision` broadcasts."""

    request_id: str
    prompt: Prompt
    """The prompt's tokens and images, with the image files' bytes (not pixels)."""
    sampling: RequestSampling
    group_id: int
    """Rollout group id. Sets the vLLM priority: lower is admitted first and preempted last.
    Training ids grow as groups start. Validation ids count down (-1, -2, ...),
    so all validation gets priority -1: it runs in arrival order (not newest first), before training.

        waiting, in arrival order:  g7 turn 1   g9 turn 1   g4 turn 2   val -1      val -2
        priority:                   7           9           4           -1          -1
        vLLM admits:                val -1      val -2      g4 turn 2   g7 turn 1   g9 turn 1
                                                            ^ g4 started before g7
    """
    routing_session_id: str
    arrival_time: float
    """Rank 0's `time.time()` in `generate`; vLLM breaks priority ties by it and measures TTFT from it.
    All TP ranks pass this one value, so they order ties the same way even if their clocks differ."""
    min_policy_version: int = field(init=False)
    """Oldest policy version this request's KV can come from; rank 0 sets it at admission.
    Without a KV reset on model state dict load it is the group's pinned version and salts the
    prefix cache."""


@dataclass(kw_only=True, slots=True)
class RequestMetricsInputs:
    """Raw inputs needed to build a request's metrics. Used to pass
    metric related information when fan-in from DPs to rank 0.
    """

    num_cached_tokens: int | None
    has_stats: bool
    queued_ts: float = 0.0
    scheduled_ts: float = 0.0
    first_token_ts: float = 0.0
    last_token_ts: float = 0.0
    first_token_latency: float = 0.0
    num_generation_tokens: int = 0
    num_preemptions: int = 0


@dataclass(kw_only=True, slots=True)
class FinishedRequest:
    """A request the engine finished: its one sample and the raw inputs of its metrics."""

    request_id: str
    token_ids: list[int]  # [generated_tokens]
    token_logprobs: list[float]  # [generated_tokens], of each sampled token
    finish_reason: str | None
    metrics_inputs: RequestMetricsInputs
    topk_token_ids: np.ndarray | None = None
    """[generated_tokens, k] int32; None unless `RequestSampling.num_topk_logprobs` > 0."""
    topk_logprobs: np.ndarray | None = None
    """[generated_tokens, k] float32 logprobs of `topk_token_ids`. With vocabulary filtering
    (`SamplingConfig.filters_vocab`), each row is the token's kept set, renormalized over it,
    padded with -inf (the padding ids are arbitrary valid ids, e.g. 0 on SGLang)."""
    routed_expert_ids: np.ndarray | None = None
    """[prompt_tokens + generated_tokens - 1 - start, num_layers, top_k] uint8 or uint16:
    the experts each token from position ``start`` on was routed to, with ``start =
    RequestSampling.routed_experts_prompt_start``. The last generated token never runs
    forward, so it has no row. None unless ``Generator.Config.return_routed_experts``."""
