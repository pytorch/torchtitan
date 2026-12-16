# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The RL generator service: rollout generation with an inference engine."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torchstore as ts
from torchstore import RankRole

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.config import Configurable, DebugConfig, PrecisionConfig
from torchtitan.distributed.batch_invariant import set_batch_invariance
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.logging import init_logger
from torchtitan.rl.generator.dispatcher import RequestDispatcher
from torchtitan.rl.generator.engine import GenerationEngine, ModelStateDictLoadMode
from torchtitan.rl.generator.engine_loop import EngineLoop, EngineLoopThread
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import EngineRequest, RequestSampling, SamplingConfig
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import Completion, Prompt
from torchtitan.rl.routing.intra_generator import IntraGeneratorRouter
from torchtitan.rl.transport.model_state_dict import (
    ModelStateDictTransport,
    TensorShard,
    TrainerSource,
)

logger = logging.getLogger(__name__)


def _default_engine_config() -> GenerationEngine.Config:
    # Imported here so the generator depends on vLLM only when it is the configured engine.
    from torchtitan.rl.generator.vllm.engine import VLLMEngine

    return VLLMEngine.Config()


class Generator(Configurable):
    """Generates completions with an inference engine, behind the endpoints the controller and
    router call.

    The controller fires independent calls (`generate`, `load_model_state_dict`, `close`), and the
    router calls `prefetch_model_state_dict` before `load_model_state_dict` to prefetch weights into
    CPU. Each rank runs one SPMD engine loop on a dedicated engine loop thread; rank 0 takes the
    calls and drives the other ranks through it.

    The generator is split by concern:
    - this class: the endpoints, setup, and the model state dict prefetch;
    - `EngineLoop` (`engine_loop.py`): the loop that turns queued calls into engine steps and
      model state dict loads on every rank;
    - `RequestDispatcher` (`dispatcher.py`): routes requests across data-parallel replicas and
      resolves each call's reply when its request finishes;
    - `GenerationEngine` (`engine.py`): the inference engine interface, implemented by
      `VLLMEngine` (`vllm/engine.py`) and `SGLangEngine` (`sglang/engine.py`) and selected by
      `Config.engine`.

    `prefetch_model_state_dict` runs on the caller's event loop and writes the staging buffers the
    engine loop reads on a load: the router awaits it before `load_model_state_dict`, and the
    controller awaits that load before the trainer's next push, so the two never overlap.
    With ``model_state_dict_load_mode="gpu_fetch"``, the prefetch is a no-op and the load reads
    the trainer's staging buffers (with a ``ModelStateDictTransport``) or the StorageVolume
    snapshot directly into the engine's weights; it resolves only after every
    rank finishes reading, so the trainer's next push cannot overwrite it mid-read.

    Args:
        config: Generator-specific configuration, including its model.
        precision: The trainer's dtypes, which the generator's model mirrors.
        model_path: Path to the HF model checkpoint.
        avg_num_seqs_per_dp_rank: Each generator DP rank's even share of the training
            rollouts in flight. With ``Config.max_num_seqs`` it sets the engine's upper bound
            on concurrently scheduled sequences (``Config.resolve_max_num_seqs``); the engine
            may admit fewer if KV is tight.
        max_num_topk_logprobs: The engine's upper bound on a request's
            ``RequestSampling.num_topk_logprobs``.
        output_dir: Structured-logger output directory.
        open_result_channel: Opens the asynchronous channel used to fan in
            completions from nonzero data-parallel replicas to rank 0. It must
            return the sending port and receiving endpoint. The Monarch actor
            adapter supplies ``Channel.open``; standalone runtimes can supply
            an equivalent transport. It is unused when data parallelism is
            disabled.
        vision_processor: How the model turns an image into vision tokens; the engine
            preprocesses image prompts' files with it. None: text only.
        mooncake_master_address: ``host:port`` of the Mooncake Store master the controller
            started, passed to the engine. None without a Mooncake Store.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        """Generator configuration."""

        model: Decoder.Config
        """Generator model config, built for ``parallelism.to_training()``.

        The RL controller requires the same model class as the trainer's model;
        keeping the two aligned otherwise is the recipe's responsibility.
        """

        parallelism: InferenceParallelismConfig = field(
            default_factory=InferenceParallelismConfig
        )
        """Parallelism configuration for the inference engine."""

        engine: GenerationEngine.Config = field(default_factory=_default_engine_config)
        """The inference engine and its engine-specific settings, selected by config type,
        e.g. ``VLLMEngine.Config()`` (default)."""

        intra_generator_router: IntraGeneratorRouter.Config = field(
            default_factory=IntraGeneratorRouter.Config
        )
        """In-mesh DP routing config: how rank 0 partitions requests across the
        engine's data-parallel ranks (no effect when data_parallel_degree == 1,
        where there is a single DP rank)."""

        # TODO: only the controller reads this (into each request's `RequestSampling`); move
        # it to the controller's config, with the recipes that set `generator.sampling`.
        sampling: SamplingConfig = field(default_factory=SamplingConfig)
        """The run's sampling parameters; the controller extends them into each request's
        `RequestSampling`."""

        dist_moe_runtime: DistMoeRuntime.Config | None = None
        """Dist-MoE runtime policy, with ``inference=True``, required when the
        model config carries Dist-MoE routed experts. Separate from the trainer's
        ``Trainer.Config.dist_moe_runtime``: the generator plans scratch-only execution
        over its own, smaller, expert-parallel mesh."""

        gpu_memory_limit: float = 0.9
        """Fraction of GPU memory to use for the engine (0.0 to 1.0)."""

        max_num_batched_tokens: int | None = None
        """The engine's chunked-prefill chunk size: max tokens scheduled per engine step
        (prefill + decode, summed over the batch). ``None`` (default) leaves the
        engine's own default in place."""

        max_num_seqs: int | None = None
        """The engine's cap on concurrently scheduled sequences per generator DP rank.
        ``None`` (default) derives it from the rollouts in flight
        (``resolve_max_num_seqs``). Set it lower when the derived cap OOMs the generator
        at startup: vLLM's CUDA graph memory profile allocates one KV page per sequence,
        and pages hold 256 tokens on GPUs older than SM90 (PyTorch's FA2 paged KV requires
        it, see ``VLLMEngine``)."""

        checkpointer: CheckpointManager.Config | None = None
        """Optional initial-weight loader for the engine's model.

        In the RL loop this stays ``None`` because weights arrive from
        the trainer. Standalone inference supplies a config that loads the
        initial Hugging Face weights.
        """

        debug: DebugConfig = field(default_factory=DebugConfig)
        """Debug and determinism settings."""

        max_engine_steps_between_decisions: int = 16
        """Controls how many `engine.step()` calls the `engine_loop` performs before processing a new decision.
        Every generation call is queued for execution by the `engine_loop`. A higher value enables buffering
        of more requests to avoid a prefill between every engine decode step, which is inefficient."""

        reset_kv_cache_on_model_state_dict_load: bool = False
        """Reset cached and running-request KV after each model state dict load.

        The default preserves in-flight requests and their KV: a rollout group keeps the
        cache salt pinned when this generator first admitted it, so its rollouts and
        later turns reuse its KV across model state dict loads, while new groups use the current
        version.
        Enable this to clear prefix-cache entries and preempt running requests; the engine
        then recomputes their KV under the new weights when they resume. With image
        prompts it also clears vLLM's encoder cache (image embeddings from the old vision
        weights); without it, image embeddings are salted by the pinned version like the
        KV."""

        model_state_dict_load_mode: ModelStateDictLoadMode = "cpu_prefetch"
        """How a model state dict load moves the pushed weights into the engine's weights.

        - ``"cpu_prefetch"``: `prefetch_model_state_dict` reads the weights into pinned CPU
          buffers while generation continues, and the load copies them to the GPU. Costs one
          full copy of the weights in generator host memory.
        - ``"gpu_fetch"``: the load reads the snapshot directly into the GPU weights, one FSDP
          group at a time, with no CPU copy. For hosts with little CPU memory, e.g. GB300. The
          transfer happens while the engine is paused: with hot_swap, in-flight requests stall
          for it; without it, the generator stays drained for it. Quantized parameters are not
          supported.

        A failed load leaves the weights partially loaded, so it stops the engine loop on every
        generator rank."""

        def __post_init__(self):
            # The generator runs full expert parallelism: the engine forms the EP
            # group from all DP*TP ranks, so expert_parallel_degree must equal
            # data_parallel_degree * tensor_parallel_degree (or 1 to disable EP).
            p = self.parallelism
            full_ep = p.data_parallel_degree * p.tensor_parallel_degree
            if p.data_parallel_degree > 1 and p.expert_parallel_degree == 1:
                raise ValueError(
                    "generator data_parallel_degree may be greater than 1 only "
                    "to supply ranks for expert parallelism. For independent "
                    "generator replicas, set data_parallel_degree=1 and increase "
                    "Controller.Config.num_generators instead."
                )
            if p.expert_parallel_degree not in (1, full_ep):
                raise ValueError(
                    f"expert_parallel_degree ({p.expert_parallel_degree}) must be 1 "
                    f"(no expert parallelism) or equal data_parallel_degree * "
                    f"tensor_parallel_degree ({full_ep}) in the generator."
                )

            if (
                self.debug.batch_invariant
                and not self.reset_kv_cache_on_model_state_dict_load
            ):
                raise ValueError(
                    "batch_invariant requires reset_kv_cache_on_model_state_dict_load=True so "
                    "cached KV cannot cross a policy update"
                )

        def resolve_max_num_seqs(self, avg_num_seqs_per_dp_rank: int) -> int:
            """The engine's ``max_num_seqs``: ``self.max_num_seqs`` when set, else 2x
            ``avg_num_seqs_per_dp_rank`` rounded up to a power of two. Either must lie in
            [token budget / 64, token budget]: an override outside raises, the derived value
            is clamped. The token budget is ``max_num_batched_tokens``, or 2048 when unset.

            Checked here, not in ``__post_init__``, so a value assigned after the config is
            built is checked too.

            Example (token budget unset, ``max_num_seqs`` unset):
                avg 192 -> 2 x 192 = 384 -> 512
                avg 22  -> 2 x 22 = 44   -> 64
                avg 8   -> 2 x 8 = 16    -> 32
            """
            max_num_batched_tokens = self.max_num_batched_tokens or 2048
            # TODO(https://github.com/Dao-AILab/flash-attention/issues/3117): drop the lower
            # bound once fixed. vLLM's memory profile splits a power-of-two budget evenly over
            # max_num_seqs; FA2 writes out of bounds past 64 each.
            min_num_seqs = max_num_batched_tokens / 64
            if self.max_num_seqs is not None:
                # vLLM requires max_num_seqs <= max_num_batched_tokens.
                if not min_num_seqs <= self.max_num_seqs <= max_num_batched_tokens:
                    raise ValueError(
                        f"generator.max_num_seqs ({self.max_num_seqs}) must be in "
                        f"[{math.ceil(min_num_seqs)}, {max_num_batched_tokens}], i.e. "
                        "[max_num_batched_tokens / 64, max_num_batched_tokens] with "
                        f"max_num_batched_tokens={max_num_batched_tokens}."
                    )
                return self.max_num_seqs
            # 2x is headroom
            max_num_seqs = 2 ** math.ceil(
                math.log2(max(2 * avg_num_seqs_per_dp_rank, min_num_seqs))
            )
            # vLLM requires max_num_seqs <= max_num_batched_tokens, which defaults to 2048 for
            # the engine torchtitan builds.
            return min(max_num_seqs, max_num_batched_tokens)

    def __init__(
        self,
        config: Config,
        *,
        precision: PrecisionConfig,
        model_path: str,
        avg_num_seqs_per_dp_rank: int,
        max_num_topk_logprobs: int,
        output_dir: str,
        rank: int | None = None,
        generator_name: str = "generator",
        open_result_channel: Callable[[], tuple[Any, Any]] | None = None,
        vision_processor: VisionProcessor.Config | None = None,
        mooncake_master_address: str | None = None,
    ):
        init_logger()
        # TODO: Quiet torchstore's per-op transport-resolve INFO spam (very noisy in CI).
        logging.getLogger("torchstore.transport").setLevel(logging.WARNING)
        sl.init_structured_logger(
            source="rl_generator",
            output_dir=output_dir,
            rank=rank if rank is not None else int(os.environ.get("RANK", "0")),
            enable=config.debug.enable_structured_logging,
        )
        sl.log_trace_instant("structured_logger_started")

        self.config = config

        self._rank = rank if rank is not None else int(os.environ.get("RANK", "0"))
        dp_degree = config.parallelism.data_parallel_degree
        tp_degree = config.parallelism.tensor_parallel_degree
        # TODO: revisit if PP/CP are added.
        dp_rank = self._rank // tp_degree
        tp_rank = self._rank % tp_degree

        set_batch_invariance(config.debug.batch_invariant)
        self._set_determinism(config.debug)

        max_num_seqs = config.resolve_max_num_seqs(avg_num_seqs_per_dp_rank)
        logger.info("max_num_seqs=%d per generator DP rank", max_num_seqs)

        with sl.log_trace_span("engine_init"):
            # The engine is built and used only on the engine loop thread (see `EngineLoop`).
            self._engine_loop_thread = EngineLoopThread(name="engine-loop")
            engine: GenerationEngine = self._engine_loop_thread.call(
                lambda: config.engine.build(
                    model=config.model,
                    parallelism=config.parallelism,
                    model_path=model_path,
                    max_num_seqs=max_num_seqs,
                    max_num_topk_logprobs=max_num_topk_logprobs,
                    precision=precision,
                    gpu_memory_limit=config.gpu_memory_limit,
                    max_num_batched_tokens=config.max_num_batched_tokens,
                    checkpointer=config.checkpointer,
                    dist_moe_runtime=config.dist_moe_runtime,
                    debug=config.debug,
                    reset_kv_cache_on_model_state_dict_load=(
                        config.reset_kv_cache_on_model_state_dict_load
                    ),
                    model_state_dict_load_mode=config.model_state_dict_load_mode,
                    vision_processor=vision_processor,
                    mooncake_master_address=mooncake_master_address,
                    rank=self._rank,
                    generator_name=generator_name,
                    output_dir=output_dir,
                )
            )
            # The prefetch buffers below and each prefetch's TorchStore read pin memory through
            # the CUDA runtime, on the calling thread's device. Both run on this thread, which
            # would otherwise use device 0, rank 0's GPU.
            torch.accelerator.set_device_index(
                self._engine_loop_thread.call(torch.accelerator.current_device_index)
            )
            logger.info("Generator engine initialized")

        # The default PG was initialized during engine build. Confirm the configured
        # rank matches the torch-distributed global rank so the two views cannot
        # silently diverge.
        torch_distributed_rank = dist.get_rank()
        if self._rank != torch_distributed_rank:
            raise RuntimeError(
                f"rank mismatch: configured rank ({self._rank}) != "
                f"torch dist.get_rank() ({torch_distributed_rank})"
            )
        # Confirm the DP layout we computed above matches what the engine derived
        # independently during its build, so the two views can't silently diverge.
        if engine.data_parallel_size != dp_degree:
            raise RuntimeError(
                f"DP layout mismatch on rank {self._rank}: our dp_size "
                f"({dp_degree}) != engine data_parallel_size "
                f"({engine.data_parallel_size})"
            )
        if engine.data_parallel_rank != dp_rank:
            raise RuntimeError(
                f"DP layout mismatch on rank {self._rank}: our dp_rank "
                f"({dp_rank}) != engine data_parallel_rank "
                f"({engine.data_parallel_rank})"
            )

        self._prefetched_model_state_dict = engine.prefetched_model_state_dict
        self._model_state_dict_load_groups = engine.model_state_dict_load_groups
        # Set by `connect_model_state_dict_transport`; None reads from TorchStore.
        self._model_state_dict_transport: ModelStateDictTransport | None = None
        # Set by `initialize_torchstore_client`: the event loop TorchStore reads run on.
        self._torchstore_loop: asyncio.AbstractEventLoop | None = None

        broadcast_group = dist.new_group(backend="gloo")  # for LoopDecisions
        # The engine loop owns the engine from here on and releases it on exit, so this
        # generator keeps no reference to it.
        self._engine_loop = EngineLoop(
            engine,
            event_loop=self._engine_loop_thread.event_loop,
            request_dispatcher=RequestDispatcher(
                rank=self._rank,
                dp_rank=dp_rank,
                tp_rank=tp_rank,
                dp_degree=dp_degree,
                broadcast_group=broadcast_group,
                intra_generator_router=config.intra_generator_router,
                open_result_channel=open_result_channel,
            ),
            rank=self._rank,
            broadcast_group=broadcast_group,
            max_engine_steps_between_decisions=config.max_engine_steps_between_decisions,
            reset_kv_cache_on_model_state_dict_load=config.reset_kv_cache_on_model_state_dict_load,
            fetch_model_state_dict=(
                self._copy_prefetched_model_state_dict
                if config.model_state_dict_load_mode == "cpu_prefetch"
                else self._fetch_model_state_dict_into_gpu
            ),
        )

        # Started after the engine is built, so its setup's collections don't count.
        # TODO: only rank 0 reports it, on the completions it returns. Report the other ranks too:
        # their collections stall the same engine step, and rank 0 sees only a slower step.
        self._garbage_collection_time = m.GarbageCollectionTime("generator")

        logger.info("Generator initialized")

    @staticmethod
    def _set_determinism(debug: DebugConfig) -> None:
        """Apply deterministic flags for the generator.

        The generator doesn't use torchtitan's ParallelismContext, so we apply
        the deterministic flags directly instead of using set_determinism().
        """
        if debug.deterministic:
            torch.use_deterministic_algorithms(
                True, warn_only=debug.deterministic_warn_only
            )
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

        if debug.seed is not None:
            torch.manual_seed(debug.seed)

    @property
    def policy_version(self) -> int:
        """The policy version of the installed model state dict."""
        return self._engine_loop.policy_version

    async def sync_log_step(self, step: int, relative_step: int | None = None) -> None:
        """Sync the structured-logger step counter from the controller."""
        sl.set_step(step, relative_step=relative_step)
        self._engine_loop.log_engine_stats(step)

    async def start_engine_loop(self) -> None:
        """Start the background engine loop on every rank (one-time, idempotent)."""
        self._engine_loop.start()

    async def wait_engine_loop(self) -> None:
        """Wait until this rank's engine loop exits, raising whatever crashed it.

        The controller watches this so a crashed loop fails the run, instead of leaving a closed
        generator that fails every call routed to it.
        """
        await self._engine_loop.wait()

    @sl.log_trace_span("generate")
    async def generate(
        self,
        prompt: Prompt,
        *,
        request_id: str,
        group_id: int,
        routing_session_id: str,
        sampling_config: RequestSampling,
    ) -> Completion:
        """Generates one completion for one prompt.

        Can be accepted by rank 0 only (rank 0 owns the queue + replies and
        drives the followers through the engine loop). Returns the `Completion`,
        which carries its own per-generation metrics (`Completion.metrics`) that
        the controller attaches to the rollout turn. If the engine rejects the request
        when the engine loop admits it (e.g. a prompt that leaves no room for an
        output token), only this call raises the engine's error (with vLLM,
        `VLLMValidationError` or `ValueError`).

        Args:
            prompt: One prompt: its tokens and images, with their files' bytes (the engine
                preprocesses the images).
            request_id: Unique id for this request, echoed on the `Completion`.
            group_id: Rollout group id. Requests of one group share a prefix cache
                salt; `release_groups` drops it. Also sets the vLLM priority; see
                `EngineRequest.group_id`.
            routing_session_id: Stable session key for in-mesh DP routing.
            sampling_config: This request's sampling, from the controller.

        Example:

            completion = await generator.slice(hosts=0, gpus=0).generate.call_one(
                Prompt(token_ids=[1, 2, 3]),
                request_id="step=3/group=0/sample=0/turn=0",
                group_id=0,
                routing_session_id="group=0/rollout=0",
                sampling_config=request_sampling,
            )
        """
        completion = await self._engine_loop.generate(
            EngineRequest(
                request_id=request_id,
                prompt=prompt,
                sampling=sampling_config,
                group_id=group_id,
                routing_session_id=routing_session_id,
                arrival_time=time.time(),
            )
        )

        # This process's garbage collection time since the previous completion: the longest
        # collection, and ms of collection per second.
        completion.metrics.extend(self._garbage_collection_time.flush())
        return completion

    async def release_groups(self, group_ids: list[int]) -> None:
        """Drop the pinned cache salts and the held KV of finished rollout groups.

        Args:
            group_ids: Groups with no more generation calls.
        """
        self._engine_loop.release_groups(group_ids)

    async def release_sessions(self, session_ids: list[str]) -> None:
        """Release the held KV of sessions whose rollout ended (rank 0; a no-op unless the
        engine holds session KV).

        Args:
            session_ids: Routing session ids with no more generation calls.
        """
        self._engine_loop.release_sessions(session_ids)

    async def initialize_torchstore_client(self, requester_index: int) -> None:
        """Initialize this process as a TorchStore routing requester.

        Args:
            requester_index: Index used to namespace this generator mesh.
        """
        await ts.client(role=RankRole.REQUESTER, group=requester_index)
        self._torchstore_loop = asyncio.get_running_loop()

    async def model_state_dict_layout(self) -> tuple[int, dict[str, TensorShard]]:
        """Return this rank and the layout of the model state dict its loads fill."""
        return self._rank, {
            key: shard
            for group in self._model_state_dict_load_groups
            for key, shard in group.items()
        }

    async def connect_model_state_dict_transport(
        self,
        config: ModelStateDictTransport.Config,
        *,
        trainer_sources: list[TrainerSource],
        generator_index: int,
    ) -> None:
        """Connect to every trainer rank's staging buffer for prefetches
        (``cpu_prefetch``) or loads (``gpu_fetch``) to read.

        Args:
            config: The transport config.
            trainer_sources: Every trainer rank's staging buffer.
            generator_index: Index of this generator.
        """
        self._model_state_dict_transport = config.build()
        if self.config.model_state_dict_load_mode == "gpu_fetch":
            self._model_state_dict_transport.connect_generator_gpu(
                self._model_state_dict_load_groups,
                sources=trainer_sources,
                rank=self._rank,
                generator_index=generator_index,
            )
            return
        assert self._prefetched_model_state_dict is not None
        self._model_state_dict_transport.connect_generator(
            self._prefetched_model_state_dict,
            load_groups=[list(group) for group in self._model_state_dict_load_groups],
            sources=trainer_sources,
            rank=self._rank,
            generator_index=generator_index,
        )

    @sl.log_trace_span("load_model_state_dict")
    async def load_model_state_dict(self, version: int, *, drain: bool) -> None:
        """Queues a model state dict load for `version` and blocks until the engine loop has finished loading.
        Loads queued together are applied once, at the highest version.

        With ``model_state_dict_load_mode="cpu_prefetch"``, the network transfer has already
        completed and this load copies the prefetched weights to the GPU. With
        ``"gpu_fetch"``, this load reads the weights directly into the GPU weights.

        Args:
            version: Policy version to load
            drain: If True, finish every admitted request before loading, and hold back
                `generate` calls that arrive meanwhile until the load is applied. If False,
                load mid-flight ("hot swap").
        """
        await self._engine_loop.load_model_state_dict(version, drain=drain)

    @sl.log_trace_span("prefetch_model_state_dict")
    async def prefetch_model_state_dict(self) -> None:
        """Fetch weights into pinned CPU memory without interrupting generation.

        A no-op with ``model_state_dict_load_mode="gpu_fetch"``: the load reads the weights.
        """
        if self.config.model_state_dict_load_mode == "gpu_fetch":
            return
        if self._model_state_dict_transport is not None:
            await self._model_state_dict_transport.read()
            return
        # Async RL uses a StorageVolume snapshot so generators do not read
        # live trainer GPU tensors while optimizer steps may be mutating them.
        await ts.get_state_dict(
            "model_state_dict",
            user_state_dict=self._prefetched_model_state_dict,
            strict=False,
            direct_rdma=False,
        )

    def _copy_prefetched_model_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> Iterable[str]:
        """Copy `state_dict`'s weights in place from the prefetched pinned CPU buffers.

        Called on the engine loop thread during a load.
        """
        if self._model_state_dict_transport is not None:
            return self._model_state_dict_transport.copy_prefetched_(state_dict)
        with torch.no_grad():
            for key, tensor in state_dict.items():
                tensor.copy_(self._prefetched_model_state_dict[key])
        return state_dict.keys()

    def _fetch_model_state_dict_into_gpu(
        self, state_dict: dict[str, torch.Tensor]
    ) -> Iterable[str]:
        """Read `state_dict`'s weights in place from the trainer's staging buffers with a
        ``ModelStateDictTransport``, else from the StorageVolume snapshot.

        Returns the keys read; TorchStore's strict=False skips unpublished keys.

        Called on the engine loop thread during a load; a TorchStore read blocks it while
        the read runs on the TorchStore client's event loop.
        """
        if self._model_state_dict_transport is not None:
            return self._model_state_dict_transport.read_into(state_dict)
        # The read writes outside the current stream; wait for queued work that
        # still uses state_dict's storage, e.g. its reallocation.
        torch.accelerator.current_stream().synchronize()
        return asyncio.run_coroutine_threadsafe(
            ts.get_state_dict(
                "model_state_dict",
                user_state_dict=state_dict,
                strict=False,
                direct_rdma=False,
            ),
            self._torchstore_loop,
        ).result()

    async def close(self) -> None:
        """Stop the engine loop and close this rank's weight transport."""
        try:
            await self._engine_loop.close()
        finally:
            self._garbage_collection_time.close()
            if self._model_state_dict_transport is not None:
                await self._model_state_dict_transport.close()
