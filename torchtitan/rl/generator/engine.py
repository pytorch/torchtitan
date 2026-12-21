# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The inference engine interface the generator's engine loop drives."""

from __future__ import annotations

import abc
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING

import torch

from torchtitan.config import Configurable
from torchtitan.rl.generator.types import EngineRequest, FinishedRequest
from torchtitan.rl.observability import metrics as m

if TYPE_CHECKING:
    from torchtitan.rl.transport.model_state_dict import TensorShard


ModelStateDictLoadMode = Literal["cpu_prefetch", "gpu_fetch"]


class GenerationEngine(Configurable, abc.ABC):
    """One inference engine replica that runs a TorchTitan model, driven by the engine loop.

    The generator builds the engine with ``config.build(...)`` on its engine loop thread,
    and every method runs there: implementations need not be thread-safe. Every rank of a
    replica receives the same calls in the same order, so collectives inside them (e.g. a
    TP engine step) line up across ranks.

    ``build`` passes the engine's own ``config`` and these keyword arguments, which every
    engine accepts:

        model: The generator's model config.
        parallelism: The generator's parallelism; each rank's DP / TP rank derives from
            ``rank`` and this layout.
        model_path: Path to the HF model checkpoint (tokenizer assets and, with a
            ``checkpointer``, initial weights).
        max_num_seqs: Upper bound on concurrently scheduled sequences.
        max_num_topk_logprobs: Upper bound on a request's ``RequestSampling.num_topk_logprobs``.
        precision: The trainer's parameter and compute dtypes, which the engine's model
            mirrors: it computes in ``param_dtype`` and receives the trainer's weights
            in the dtypes the trainer sends them.
        gpu_memory_limit: Fraction of GPU memory the engine may use.
        max_num_batched_tokens: Max tokens scheduled per engine step, or None for the
            engine's default.
        checkpointer: Optional initial-weight loader; None when weights arrive through
            model state dict loads.
        dist_moe_runtime: Dist-MoE runtime policy, when the model has Dist-MoE experts.
        debug: Debug and determinism settings.
        reset_kv_cache_on_model_state_dict_load: Whether each model state dict load resets
            all KV (and vLLM's encoder cache for image prompts). When False, a request may
            reuse only KV and image embeddings salted with its ``min_policy_version``.
        model_state_dict_load_mode: ``"cpu_prefetch"`` allocates the pinned CPU buffers of
            ``prefetched_model_state_dict``; ``"gpu_fetch"`` does not.
        vision_processor: Preprocesses image prompts' files (`PromptImage.data`). None:
            text only; requests with images are rejected.
        mooncake_master_address: ``host:port`` of the Mooncake Store master the
            controller started when ``config.uses_mooncake_store``, else None.
        rank: Global rank of this process.
        generator_name: Name of the generator, unique within a run and shared by its
            ranks; names engine metrics and per-generator connector resources.
        output_dir: Output directory, for engine metrics.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        @property
        def uses_mooncake_store(self) -> bool:
            """Whether the generators share a Mooncake Store. The controller then
            starts its master and builds the engines with its address."""
            return False

    @property
    @abc.abstractmethod
    def data_parallel_size(self) -> int:
        """The data-parallel size the engine derived."""

    @property
    @abc.abstractmethod
    def data_parallel_rank(self) -> int:
        """The data-parallel rank the engine derived for this process."""

    @property
    @abc.abstractmethod
    def prefetched_model_state_dict(self) -> dict[str, torch.Tensor] | None:
        """The pinned CPU buffers a model state dict is prefetched into, and loaded from by
        a model state dict load. Safe to fill from any thread while no load runs. None with
        ``model_state_dict_load_mode="gpu_fetch"``."""

    @property
    @abc.abstractmethod
    def model_state_dict_load_groups(self) -> list[dict[str, TensorShard]]:
        """The ``shard_layout`` of the tensors of each ``fetch`` call of a model state
        dict load, in load order."""

    @abc.abstractmethod
    def add_requests(
        self, requests: list[EngineRequest]
    ) -> list[tuple[str, Exception]]:
        """Admit ``requests`` in order and return the ``(request_id, error)`` of each request
        the engine rejected. A rejected request must leave no engine state."""

    @abc.abstractmethod
    def has_unfinished_requests(self) -> bool:
        """Whether requests or their remaining engine work need more steps.

        All ranks must call this together before stepping: implementations may
        synchronize local work so every rank makes the same continue/idle decision.
        """

    @abc.abstractmethod
    def step(self) -> list[FinishedRequest]:
        """Run one engine step and return the requests it finished."""

    @abc.abstractmethod
    def load_model_state_dict(
        self, fetch: Callable[[dict[str, torch.Tensor]], Iterable[str]]
    ) -> None:
        """Load a model state dict by having ``fetch`` fill the model's weights in place, and
        reset the KV cache when configured.

        Args:
            fetch: Fills each tensor of the given subset of the model state dict in place
                with the new weights and returns the keys it filled.
        """

    @property
    def holds_session_kv(self) -> bool:
        """Whether the engine holds multi-turn sessions' KV between turns, so callers must
        release sessions and groups when their rollouts end."""
        return False

    def release_sessions(self, session_ids: list[str], group_ids: list[int]) -> None:
        """Release the held KV of ``session_ids`` and of every session of ``group_ids``."""

    # TODO: fold log_stats (console lines) into flush_metrics so each engine has one
    # per-step stats hook; that moves vLLM's session-KV log into MetricsProcessor,
    # a change to an existing log outside this PR.
    def flush_metrics(self) -> list[m.Metric]:
        """Return and reset accumulated per-step engine metrics, if supported."""
        return []

    def log_stats(self, step: int) -> None:
        """Log the engine's own per-step stats, if any."""

    @abc.abstractmethod
    def shutdown(self) -> None:
        """Release engine-local resources; process teardown is the actor framework's."""
