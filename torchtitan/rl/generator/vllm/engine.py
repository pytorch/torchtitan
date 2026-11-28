# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""vLLM inference engine for the RL generator: every vLLM call the generator makes."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Literal

import torch
import torch.distributed as dist
from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.config import AttentionConfig
from vllm.distributed import get_world_group
from vllm.exceptions import VLLMClientError
from vllm.inputs import EngineInput
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind
from vllm.utils.cache import LRUCache
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.config import DebugConfig, PrecisionConfig
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.attention.kda import KDA
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.rl.generator.engine import GenerationEngine, ModelStateDictLoadMode
from torchtitan.rl.generator.model import validate_ep_token_dispatchers
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import (
    EngineRequest,
    FinishedRequest,
    RequestMetricsInputs,
    SamplingConfig,
)
from torchtitan.rl.generator.vllm.batch_invariance import (
    force_trainer_logprobs_for_batch_invariance,
)
from torchtitan.rl.generator.vllm.config import (
    MooncakeStoreKVOffloadConfig,
    SimpleCPUKVOffloadConfig,
    VLLMCudaGraphConfig,
)
from torchtitan.rl.generator.vllm.multimodal_wrapper import (
    image_prompt_to_engine_input,
    keep_prefix_cached_image_data,
)
from torchtitan.rl.generator.vllm.registry import (
    register_to_vllm,
    TORCHTITAN_CONFIG_FORMAT,
    TORCHTITAN_WORKER_CLS,
    vllm_attention_backend,
)
from torchtitan.rl.generator.vllm.session_kv_holder import VLLMSessionKVHolder
from torchtitan.rl.generator.vllm.stat_logger import (
    StatLoggerContext,
    VllmOtelStatLogger,
)
from torchtitan.tools.utils import device_type, has_cuda_capability

logger = logging.getLogger(__name__)

# Byte budget of `VLLMEngine`'s pixel values cache: ~400 Geometry3K images (2.4 MB each).
_PIXEL_VALUES_LRU_CACHE_BYTES = 1 << 30


def add_extra_vllm_engine_args(
    engine_kwargs: dict[str, Any], extra_engine_args: dict[str, Any]
) -> None:
    """Add ``VLLMEngine.Config.extra_engine_args`` to ``engine_kwargs`` in place.

    Raises ``ValueError`` for keys TorchTitan already set in ``engine_kwargs`` or
    derives from a config field, so they cannot silently diverge from it.
    """
    # Keys TorchTitan derives from a config field: the error names that field. Keys set
    # only when their field is set must be listed, since engine_kwargs may lack them.
    config_field_by_engine_arg = {
        "max_num_batched_tokens": "Generator.Config.max_num_batched_tokens",
        "compilation_config": "VLLMEngine.Config.cuda_graph",
        "kv_cache_dtype": "VLLMEngine.Config.kv_cache_dtype",
        "kv_transfer_config": "VLLMEngine.Config.kv_offload",
        "seed": "Generator.Config.debug.seed",
        "watermark": "VLLMEngine.Config.watermark",
        "speculative_config": "VLLMEngine.Config.num_speculative_tokens",
    }
    owned_keys = sorted(
        extra_engine_args.keys()
        & (engine_kwargs.keys() | config_field_by_engine_arg.keys())
    )
    if owned_keys:
        details = ", ".join(
            (
                f"{key} (use {config_field_by_engine_arg[key]})"
                if key in config_field_by_engine_arg
                else key
            )
            for key in owned_keys
        )
        raise ValueError(
            f"extra_engine_args cannot set EngineArgs that TorchTitan controls: {details}"
        )
    engine_kwargs.update(extra_engine_args)


def _validate_platform(
    config: VLLMEngine.Config, model: Decoder.Config, *, batch_invariant: bool
) -> None:
    """Reject what TorchTitan's vLLM path supports only on CUDA (and ROCm)."""
    if device_type == "cuda":
        return
    if config.cuda_graph.mode != "NONE":
        raise ValueError(
            f"vLLM CUDA graphs need CUDA; set cuda_graph.mode='NONE' on {device_type}."
        )
    # Off CUDA only flex attention runs: TorchTitan's CUSTOM backend and the
    # compressed-MLA prefill call varlen_attn -> aten::_flash_attention_forward,
    # which is CUDA-only (e.g. not implemented on XPU).
    # TODO(vllm-project/vllm#69044): vLLM's XPU platform accepts FLEX_ATTENTION.
    if vllm_attention_backend(model) is not AttentionBackendEnum.FLEX_ATTENTION:
        raise ValueError(
            f"Only flex attention (FlexInnerAttention) is supported on {device_type}; "
            "varlen attention and MLA with a compressed cache need CUDA."
        )
    if batch_invariant:
        raise ValueError(
            f"debug.batch_invariant is only verified on CUDA, got {device_type}."
        )

    # Only TorchTitanGPUWorker installs TorchTitanEagleProposer. vLLM's own drafter
    # looks up HF names (`model.embed_tokens`) that TorchTitan's model doesn't have.
    if config.num_speculative_tokens > 0:
        raise ValueError(
            f"num_speculative_tokens={config.num_speculative_tokens} needs CUDA, "
            f"got {device_type}."
        )

    # TorchTitan's GDN/KDA backend runs Attention Gym's paged linear-attention
    # kernels, which are only verified on CUDA.
    if any(
        isinstance(layer.attention, (GDN.Config, KDA.Config)) for layer in model.layers
    ):
        raise ValueError(
            f"GDN/KDA linear attention is only verified on CUDA, got {device_type}."
        )


def _enable_breakable_cuda_graphs() -> None:
    """Turn on vLLM's breakable CUDA graphs: piecewise graphs that run attention eagerly,
    which the MTP drafter replays.

    vLLM makes its attention op a graph break when it imports the op, and only if this
    variable is set then. Raises if the op was imported before.
    """
    # TODO: drop the import check once the pin reaches vLLM v0.33+, where graph breaks are
    # decided at call time (our pin, vLLM 9f03b510c from 2026-09-13, decides them at import).
    # Keep the variable until vLLM honors an explicit CompilationConfig.use_breakable_cudagraph
    # (https://github.com/felipemello1/vllm/issues/3).
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    from vllm.compilation import breakable_cudagraph
    from vllm.model_executor.layers.attention import attention as vllm_attention

    attention_op = vllm_attention.unified_attention_with_output
    # The wrapper that `eager_break_during_capture` returns is defined in breakable_cudagraph.py.
    # If vLLM moves it, this check raises on a wrapped op.
    if attention_op.__code__.co_filename != breakable_cudagraph.__file__:
        raise RuntimeError(
            "num_speculative_tokens > 0 with cuda_graph.mode='FULL' needs vLLM's attention "
            "op to be a graph break, but vLLM imported it before VLLM_USE_BREAKABLE_CUDAGRAPH "
            "was set: set VLLM_USE_BREAKABLE_CUDAGRAPH=1 at process start"
        )


def _use_mooncake_master(address: str) -> None:
    """Point this process's Store config (``MOONCAKE_CONFIG_PATH``) at the master the
    controller started. vLLM reads the master address only from that file, so write
    a copy with the address."""
    with open(os.environ["MOONCAKE_CONFIG_PATH"]) as f:
        store_config = json.load(f)
    # A copy this function wrote already holds the address.
    if store_config.get("master_server_address", address) != address:
        raise ValueError(
            f"Remove master_server_address from {os.environ['MOONCAKE_CONFIG_PATH']}: "
            "the controller starts the job's Mooncake master on its host and sets this "
            f"address for every generator (got {store_config['master_server_address']!r})"
        )
    store_config["master_server_address"] = address
    fd, path = tempfile.mkstemp(prefix="mooncake_store_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(store_config, f)
    os.environ["MOONCAKE_CONFIG_PATH"] = path


class VLLMEngine(GenerationEngine):
    """The generator's vLLM ``LLMEngine``, behind the calls the engine loop makes.

    See ``GenerationEngine`` for the build arguments and the threading contract;
    ``LLMEngine`` is not thread-safe. With an ``vision_processor`` it also serves image
    prompts (M-RoPE models such as Qwen3.5; see ``vllm/multimodal_wrapper.py``).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GenerationEngine.Config):
        cuda_graph: VLLMCudaGraphConfig = field(default_factory=VLLMCudaGraphConfig)
        """CUDA graph capture settings for the vLLM engine."""

        watermark: float = 0.1
        """vLLM's ``EngineArgs.watermark``: the fraction of KV cache blocks that must stay
        free after admitting a waiting or preempted request. vLLM's default is 0.0.

        0.1 admits only while KV usage stays <= 90%, so running requests have 10% of the
        blocks to grow into before vLLM preempts one. Raise it when
        ``generator/num_preemptions`` is high.
        Lower it when KV usage sits near ``1 - watermark`` while requests wait.

        Example, 10,000 blocks, 500 free, a waiting request needs 100 (400 free after):

            watermark=0.0    admitted
            watermark=0.03   admitted (400 >= 300)
            watermark=0.1    waits (400 < 1,000)
            no request running: admitted at any watermark
        """

        kv_cache_dtype: Literal["auto", "fp8"] = "auto"
        """KV cache element type:

            "auto"   the model dtype (bf16); attention runs the trainer's kernel
            "fp8"    e4m3 with scale 1; the query is quantized to e4m3 too, and attention
                     runs FA4's fp8 forward (varlen attention on the SM100 family only;
                     vLLM's flex backend refuses fp8)

        fp8 vs auto:

            KV cache full, or long unique contexts   fp8: 2x tokens fit, decode reads half the bytes
            many requests sharing long prompts       auto: fp8 decode can be slower
                                                     (see `paged_varlen_attention_out`)
            trainer-vs-generator logprob gap         fp8: ~2.3x auto's mean abs diff, ~3.5x k3 KL
            a hybrid model's KV block                fp8: ~2x the tokens per block (Qwen3.8-27B:
                                                     896 -> 1,664), so prefix-cache hits are coarser

        Ratios from an offline rescoring (Qwen3.8-27B, temperature 1). A run's step-1
        `bit_wise/logprob_diff/mean` gives its own fp8 floor.
        """

        kv_offload: SimpleCPUKVOffloadConfig | MooncakeStoreKVOffloadConfig | None = (
            None
        )
        """Offload GPU prefix KV: to local CPU DRAM (``SIMPLE_CPU_OFFLOAD.md``) or a
        Mooncake Store shared across generators (``MOONCAKE_STORE.md``). None: no
        offload."""

        extra_engine_args: dict[str, Any] = field(default_factory=dict)
        """Additional keyword arguments passed to vLLM's ``EngineArgs``, for engine
        options without a dedicated field (e.g. ``{"long_prefill_token_threshold": 4096}``).
        vLLM validates them. Keys that TorchTitan sets itself, or derives from a config
        field (e.g. ``max_num_batched_tokens``), raise a ``ValueError``; see
        ``add_extra_vllm_engine_args``."""

        stat_logger: VllmOtelStatLogger.Config | None = None
        """Optional logger instantiated on TP rank 0 to export vLLM metrics."""

        session_kv_holder: VLLMSessionKVHolder.Config | None = None
        """Keep each multi-turn session's cached prefix on GPU between its turns (see
        `VLLMSessionKVHolder`). With SimpleCPU offload configured, also send CPU
        cache release hints when sessions end. None disables both behaviors."""

        num_speculative_tokens: int = 0
        """Tokens the checkpoint's MTP head drafts per decode step; 0: off. The target
        verifies them with rejection sampling, so the output follows the target's
        distribution and the logprobs are the target's. Example: 3 emits 1 to 4 tokens
        per step.

        - Drafts: Qwen3.5-architecture MTP heads (vLLM's `Qwen3_5MTP`); others raise.
        - Weights: the draft shares the target's embedding and lm_head storage, so it sees
          their updates. Its own layers (`mtp.*`) keep the checkpoint's weights, so
          acceptance can fall as the policy drifts.
        - With `cuda_graph.mode="FULL"`, every target step up to the largest capture size
          replays a FULL graph; the drafter replays piecewise graphs (`VLLMCudaGraphConfig.mode`).
        - Not supported with `session_kv_holder`, `debug.batch_invariant`, generator data
          parallelism > 1, models with a vision encoder or non-CUDA devices. `add_requests`
          rejects prompts under 2 tokens."""

        @property
        def uses_mooncake_store(self) -> bool:
            return isinstance(self.kv_offload, MooncakeStoreKVOffloadConfig)

        def __post_init__(self) -> None:
            GenerationEngine.Config.__post_init__(self)
            if (
                isinstance(self.kv_offload, SimpleCPUKVOffloadConfig)
                and self.extra_engine_args.get("enable_prefix_caching") is False
            ):
                raise ValueError(
                    "SimpleCPUOffloadConnector requires prefix caching: it saves and "
                    "loads KV blocks by their prefix hashes."
                )

            if self.num_speculative_tokens < 0:
                raise ValueError(
                    f"num_speculative_tokens must be >= 0, got {self.num_speculative_tokens}"
                )

    def __init__(
        self,
        config: Config,
        *,
        model: Decoder.Config,
        parallelism: InferenceParallelismConfig,
        model_path: str,
        max_num_seqs: int,
        precision: PrecisionConfig,
        gpu_memory_limit: float,
        max_num_batched_tokens: int | None,
        checkpointer: CheckpointManager.Config | None,
        dist_moe_runtime: DistMoeRuntime.Config | None,
        debug: DebugConfig,
        reset_kv_cache_on_model_state_dict_load: bool,
        model_state_dict_load_mode: ModelStateDictLoadMode,
        vision_processor: VisionProcessor.Config | None,
        mooncake_master_address: str | None,
        rank: int,
        generator_name: str,
        output_dir: str,
    ):
        if mooncake_master_address is not None:
            _use_mooncake_master(mooncake_master_address)
        self._uses_kv_offload = config.kv_offload is not None
        # Multi-rank offload: TP ranks' schedulers must agree (KVOffloadScheduler,
        # a no-op for TP=1), and all ranks keep stepping while any rank has KV work
        # (has_unfinished_requests, DP dummy forwards in step).
        self._coordinate_kv_offload = self._uses_kv_offload and (
            parallelism.tensor_parallel_degree * parallelism.data_parallel_degree > 1
        )
        if config.kv_offload is not None:
            if reset_kv_cache_on_model_state_dict_load:
                raise ValueError(
                    "KV offload requires reset_kv_cache_on_model_state_dict_load=False: "
                    "asynchronous saves can still hold GPU blocks after requests finish."
                )
        if (
            config.session_kv_holder is not None
            and reset_kv_cache_on_model_state_dict_load
        ):
            raise ValueError(
                "session_kv_holder needs reset_kv_cache_on_model_state_dict_load=False: vLLM "
                "cannot reset the prefix cache while blocks are held"
            )
        if debug.batch_invariant and config.kv_cache_dtype != "auto":
            raise ValueError(
                f"debug.batch_invariant needs kv_cache_dtype='auto', got "
                f"{config.kv_cache_dtype!r}: fp8 attention runs FA4's fp8 forward, which the "
                "trainer does not run, so generator logprobs can't match the trainer's bitwise"
            )
        if config.num_speculative_tokens > 0 and debug.batch_invariant:
            # TODO: support it once the verify step runs the trainer's kernels.
            raise ValueError(
                f"num_speculative_tokens={config.num_speculative_tokens} needs "
                "debug.batch_invariant=False: the target verifies 1 + k tokens per step "
                "with kernels the trainer does not run"
            )
        if config.num_speculative_tokens > 0 and parallelism.data_parallel_degree > 1:
            # TODO: support drafts at DP > 1 once tested: a rank's verify graph padded to a peer's size
            # takes the packed graph (TorchTitanLinearAttentionMetadataBuilder._build_with_drafts), and
            # idle ranks run dummy batches.
            raise ValueError(
                f"num_speculative_tokens={config.num_speculative_tokens} needs "
                f"data_parallel_degree=1, got {parallelism.data_parallel_degree}: drafts at "
                "DP > 1 are untested (verify graphs padded to a peer rank's size, idle ranks' "
                "dummy batches)"
            )
        if config.kv_cache_dtype == "fp8":
            if parallelism.tensor_parallel_degree > 1:
                # TODO: allow TP > 1 once a TP2 run's fp8 logprobs match TP1's; no run has checked it.
                raise ValueError(
                    "kv_cache_dtype='fp8' is untested with tensor parallelism, but "
                    f"tensor_parallel_degree={parallelism.tensor_parallel_degree}; set "
                    "tensor_parallel_degree=1 or kv_cache_dtype='auto'"
                )
            windowed_layers = [
                (layer_id, layer.attention.sliding_window_size)
                for layer_id, layer in enumerate(model.layers)
                if getattr(layer.attention, "sliding_window_size", None) is not None
            ]
            if windowed_layers:
                # TODO: test fp8 with sliding windows (and gpt-oss's attention sinks), then lift this.
                raise ValueError(
                    "kv_cache_dtype='fp8' is untested with sliding-window attention, but "
                    f"(layer, window) {windowed_layers[:2]} use one; set kv_cache_dtype='auto'"
                )
            mla_layers = [
                layer_id
                for layer_id, layer in enumerate(model.layers)
                if hasattr(layer.attention, "qk_nope_head_dim")
            ]
            if mla_layers:
                # TODO: test fp8 with MLA (DeepSeek-V3, Kimi K3), then lift this. Its K and V head dims
                # differ, and vLLM runs the attention backend TorchTitan passes for it unchecked.
                raise ValueError(
                    "kv_cache_dtype='fp8' is untested with MLA attention, but layers "
                    f"{mla_layers[:2]} use it; set kv_cache_dtype='auto'"
                )
        if config.num_speculative_tokens > 0 and vision_processor is not None:
            # TODO: vLLM's drafter reads the image token id from the target's config
            # (SpecDecodeBaseProposer.load_model); support vision models once tested.
            raise ValueError(
                f"num_speculative_tokens={config.num_speculative_tokens} does not "
                "support models with a vision encoder yet"
            )
        validate_ep_token_dispatchers(
            model,
            parallelism=parallelism,
            cuda_graph=config.cuda_graph.mode != "NONE",
            deterministic=debug.deterministic,
        )
        _validate_platform(config, model, batch_invariant=debug.batch_invariant)
        self.config = config
        self._reset_kv_cache_on_model_state_dict_load = (
            reset_kv_cache_on_model_state_dict_load
        )
        self._setup(
            model,
            parallelism=parallelism,
            precision=precision,
            checkpointer=checkpointer,
            dist_moe_runtime=dist_moe_runtime,
            batch_invariant=debug.batch_invariant,
            model_state_dict_load_mode=model_state_dict_load_mode,
            vision_processor=vision_processor,
            # FULL with drafts: the drafter's piecewise graphs (see get_vllm_compilation_config).
            breakable_cuda_graphs=config.num_speculative_tokens > 0
            and config.cuda_graph.mode == "FULL",
        )
        self._vision_processor: VisionProcessor | None = (
            vision_processor.build() if vision_processor is not None else None
        )
        # Pixel values by image hash: a group's samples and later turns resend the same
        # images, and preprocessing one takes ~6.5 ms on the engine loop thread.
        self._pixel_values_lru_cache: LRUCache[str, torch.Tensor] = LRUCache(
            _PIXEL_VALUES_LRU_CACHE_BYTES,
            getsizeof=lambda pixel_values: pixel_values.nbytes,
        )
        engine_args = self._build_engine_args(
            model,
            parallelism=parallelism,
            model_path=model_path,
            max_num_seqs=max_num_seqs,
            param_dtype=precision.param_dtype,
            gpu_memory_limit=gpu_memory_limit,
            max_num_batched_tokens=max_num_batched_tokens,
            seed=debug.seed,
            serves_images=vision_processor is not None,
            generator_name=generator_name,
        )
        tp_degree = parallelism.tensor_parallel_degree
        stat_loggers = None
        if rank % tp_degree == 0:
            stat_loggers = self._build_stat_loggers(
                StatLoggerContext(
                    rank=rank,
                    tp_rank=0,
                    dp_rank=rank // tp_degree,
                    generator_name=generator_name,
                    output_dir=output_dir,
                )
            )
        if vision_processor is not None:
            keep_prefix_cached_image_data()
        logger.info("Initializing LLMEngine from EngineArgs...")
        self._engine = LLMEngine.from_engine_args(
            engine_args, stat_loggers=stat_loggers
        )
        # Every rank holds the same blocks in its own scheduler; only the engine loop thread
        # touches them.
        self._session_kv_holder: VLLMSessionKVHolder | None = None
        if config.session_kv_holder is not None:
            scheduler = self._engine.engine_core.engine_core.scheduler
            self._session_kv_holder = config.session_kv_holder.build(
                scheduler=scheduler,
                offload_connector=scheduler.connector
                if isinstance(config.kv_offload, SimpleCPUKVOffloadConfig)
                else None,
            )

    @staticmethod
    def _setup(
        model: Decoder.Config,
        *,
        parallelism: InferenceParallelismConfig,
        precision: PrecisionConfig,
        checkpointer: CheckpointManager.Config | None,
        dist_moe_runtime: DistMoeRuntime.Config | None,
        batch_invariant: bool,
        model_state_dict_load_mode: ModelStateDictLoadMode,
        vision_processor: VisionProcessor.Config | None,
        breakable_cuda_graphs: bool,
    ) -> None:
        """Process-wide vLLM setup before the engine build: turn on breakable CUDA graphs if
        asked, register the TorchTitan model and config parser with vLLM, and select vLLM's
        model runner."""
        if breakable_cuda_graphs:
            _enable_breakable_cuda_graphs()
        register_to_vllm(
            model,
            parallelism=parallelism,
            precision=precision,
            checkpointer_config=checkpointer,
            dist_moe_runtime=dist_moe_runtime,
            model_state_dict_load_mode=model_state_dict_load_mode,
            vision_processor=vision_processor,
        )
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        if batch_invariant:
            # The vLLM v2 logprob Triton kernel bypasses the batch-invariant aten
            # overrides; route it through trainer's function to match the trainer exactly.
            force_trainer_logprobs_for_batch_invariance()

    def _build_engine_args(
        self,
        model: Decoder.Config,
        *,
        parallelism: InferenceParallelismConfig,
        model_path: str,
        max_num_seqs: int,
        param_dtype: str,
        gpu_memory_limit: float,
        max_num_batched_tokens: int | None,
        seed: int | None,
        serves_images: bool,
        generator_name: str,
    ) -> EngineArgs:
        """Build the vLLM ``EngineArgs`` (see ``GenerationEngine`` for the arguments;
        ``serves_images``: the engine has a vision processor)."""
        enable_ep = parallelism.expert_parallel_degree > 1
        attention_backend = vllm_attention_backend(model)
        engine_kwargs = dict(
            # ``model`` is the path to the HF checkpoint directory. The
            # config is sourced from TorchTitan's model config via
            # ``config_format=TORCHTITAN_CONFIG_FORMAT`` (no config.json
            # read), but vLLM still uses this path to locate the
            # tokenizer assets and the safetensors weight shards.
            model=model_path,
            trust_remote_code=True,
            # Use the torchtitan custom config parser (registered by
            # register_to_vllm in _setup). It builds PretrainedConfig from
            # model config instead of reading config.json from disk.
            config_format=TORCHTITAN_CONFIG_FORMAT,
            dtype=param_dtype,
            tensor_parallel_size=parallelism.tensor_parallel_degree,
            data_parallel_size=parallelism.data_parallel_degree,
            # NOTE: Monarch launches the generator workers and sets the torch
            # elastic distributed env; with external_launcher, vLLM uses that
            # world to build its process groups. vLLM does not take an
            # explicit EP degree: when this boolean is set, it converts all
            # DP * TP ranks into the expert-parallel group for MoE layers.
            enable_expert_parallel=enable_ep,
            worker_cls=TORCHTITAN_WORKER_CLS,
            # Monarch already spawned TP workers via proc mesh. "external_launcher"
            # tells vLLM to run one worker per process (no subprocess spawning)
            distributed_executor_backend="external_launcher",
            gpu_memory_utilization=gpu_memory_limit,
            enforce_eager=self.config.cuda_graph.mode == "NONE",
            attention_config=AttentionConfig(backend=attention_backend),
            # Enables RequestOutput.metrics, so generator metrics can be returned
            disable_log_stats=False,
            enable_cumem_allocator=False,
            # Token-in-token-out: prompts and outputs are token ids, so vLLM
            # needs no tokenizer. This also drops the tokenizer's eos_token_id
            # as a stop; the generation config's eos ids are dropped by
            # ignore_eos in _build_sampling_params.
            skip_tokenizer_init=True,
        )
        engine_kwargs["max_model_len"] = model.max_context_length
        # Return logprobs of the distribution vLLM samples from (after temperature). vLLM's default
        # returns the raw model's logprobs, before temperature.
        engine_kwargs["logprobs_mode"] = "processed_logprobs"
        engine_kwargs["max_num_seqs"] = max_num_seqs
        if max_num_batched_tokens is not None:
            engine_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
        engine_kwargs["watermark"] = self.config.watermark
        # TODO: fp8 grows a hybrid model's KV block (Qwen3.8-27B: 896 -> 1,664 tokens), and a
        # prefix-cache hit ends on a block boundary, so each agent turn recomputes ~400 more
        # prompt tokens (GB300: 2,053 vs 1,679 per turn). Not measured: whether vLLM's
        # `prefix_match_unit` or a smaller `mamba_block_size` wins them back.
        engine_kwargs["kv_cache_dtype"] = self.config.kv_cache_dtype
        # Smaller `priority` runs first and is preempted last; we pass `EngineRequest.group_id`
        # (-1 for all validation), so older groups have higher priority (see its docstring).
        # TODO: validation requests (priority -1) are admitted before training requests, also while a
        # validation runs beside training. Measure the step-time cost of a validation; consider a priority
        # between training groups.
        engine_kwargs["scheduling_policy"] = "priority"
        # Which sliding-window / Mamba (GDN) state blocks are hashed into the prefix
        # cache; full-attention groups hash every block regardless.
        # - 0 (vLLM default since v0.29): only the replay boundary (the last block
        #   boundary before the prompt's final token) and shared-prefix junctions.
        #   Other prompt blocks and every block crossed during decode are freed
        #   unhashed, so a multi-turn rollout's next turn, whose prompt contains the
        #   previous completion, cannot reuse anything past the previous prompt.
        # - None: every full block boundary, as before v0.29. Blocks are still freed
        #   when the request moves past them; hashed ones stay reusable until evicted.
        engine_kwargs["prefix_cache_retention_interval"] = None
        if self.config.kv_offload is not None:
            kv_transfer_config = self.config.kv_offload.get_vllm_kv_transfer_config()
            if isinstance(self.config.kv_offload, MooncakeStoreKVOffloadConfig):
                # This option names an IPC socket, not a network port. Independent
                # generators on the same host must not bind/unlink each other's socket;
                # cache_prefix separates runs that reuse generator names, and hashing
                # bounds the socket path length.
                kv_transfer_config.kv_connector_extra_config[
                    "lookup_rpc_port"
                ] = sha256(
                    f"{self.config.kv_offload.cache_prefix}:{generator_name}".encode()
                ).hexdigest()[
                    :16
                ]
            engine_kwargs["kv_transfer_config"] = kv_transfer_config
            if self._coordinate_kv_offload:
                engine_kwargs[
                    "scheduler_cls"
                ] = "torchtitan.rl.generator.vllm.kv_offload_scheduler.create_kv_offload_scheduler"
        # FA2 requires block_size to be a multiple of 256
        if not has_cuda_capability(9, 0):
            engine_kwargs["block_size"] = 256
        if self.config.num_speculative_tokens > 0:
            engine_kwargs["speculative_config"] = {
                "method": "mtp",
                "num_speculative_tokens": self.config.num_speculative_tokens,
                # The draft's attention layer must take the target's page size. vLLM's
                # own pick (FlashInfer) has no block size in common with CUSTOM's
                # 128-token pages (FA4 on SM100).
                "attention_backend": attention_backend,
            }
        vllm_compilation_config = self.config.cuda_graph.get_vllm_compilation_config(
            max_num_seqs=max_num_seqs,
            max_model_len=model.max_context_length,
            max_num_batched_tokens=max_num_batched_tokens,
            expert_sequence_parallel_size=parallelism.expert_sequence_parallel_size,
            enable_sequence_parallel=parallelism.enable_sequence_parallel,
            num_speculative_tokens=self.config.num_speculative_tokens,
        )
        if vllm_compilation_config is not None:
            engine_kwargs["compilation_config"] = vllm_compilation_config
        if seed is not None:
            engine_kwargs["seed"] = seed
        if serves_images:
            # Image prompts bypass vLLM's processor, so its cache would only hold copies.
            engine_kwargs["mm_processor_cache_gb"] = 0
        add_extra_vllm_engine_args(engine_kwargs, self.config.extra_engine_args)
        return EngineArgs(**engine_kwargs)

    def _build_stat_loggers(self, context: StatLoggerContext) -> list | None:
        """Build the vLLM stat logger factories, or None without ``config.stat_logger``."""
        stat_logger_config = self.config.stat_logger
        if stat_logger_config is None:
            logger.info(
                "VllmOtelStatLogger inactive because stat_logger=None. To record vLLM "
                "metrics, set VLLMEngine.Config.stat_logger to VllmOtelStatLogger.Config() "
                "and set OTEL_METRICS_EXPORTER=jsonl or otlp"
            )
            return None

        def build_stat_logger(vllm_config, engine_index):
            return stat_logger_config.build(
                vllm_config=vllm_config,
                engine_index=engine_index,
                context=context,
            )

        return [build_stat_logger]

    @property
    def data_parallel_size(self) -> int:
        """The data-parallel size vLLM derived for this engine."""
        return self._engine.vllm_config.parallel_config.data_parallel_size

    @property
    def data_parallel_rank(self) -> int:
        """The data-parallel rank vLLM derived for this engine."""
        return self._engine.vllm_config.parallel_config.data_parallel_rank

    @property
    def holds_session_kv(self) -> bool:
        return self._session_kv_holder is not None

    @property
    def prefetched_model_state_dict(self) -> dict[str, torch.Tensor] | None:
        """The pinned CPU buffers a model state dict is prefetched into, and loaded from by
        a model state dict load. Safe to fill from any thread while no load runs. None with
        ``model_state_dict_load_mode="gpu_fetch"``."""
        return self._get_model().model_state_dict_loader.prefetched_model_state_dict

    def add_requests(
        self, requests: list[EngineRequest]
    ) -> list[tuple[str, Exception]]:
        """Admit ``requests`` in order and return the ``(request_id, error)`` of each request
        vLLM rejected."""
        rejected_requests: list[tuple[str, Exception]] = []
        for request in requests:
            # Rejected, not raised: the request's `generate` call fails and the engine keeps
            # serving. These checks run before LLMEngine.add_request registers the request,
            # so a rejection leaves no engine state:
            #   - a 1-token prompt with drafts (below);
            #   - `_preprocess_images`: no vision processor, or an image file does not decode;
            #   - vLLM's validation (prompt length, sampling params, token ids): render_cmpl
            #     and InputProcessor.process_inputs raise VLLMClientError (not a ValueError
            #     subclass) or ValueError (recheck on a vLLM upgrade).
            # All are deterministic and rank 0 broadcasts the same requests to every TP
            # rank, so all ranks reject the same ones; otherwise their collectives hang.
            try:
                # With drafts, vLLM pads a 1-token prompt with placeholder drafts, which GDN's
                # verify kernels can't run (TorchTitanLinearAttentionMetadataBuilder raises).
                if (
                    self.config.num_speculative_tokens > 0
                    and len(request.prompt.token_ids) < 2
                ):
                    raise ValueError(
                        f"{request.request_id} has a {len(request.prompt.token_ids)}-token "
                        f"prompt; num_speculative_tokens={self.config.num_speculative_tokens} "
                        "needs at least 2 tokens"
                    )
                sampling_params = _build_sampling_params(request.sampling)
                if self._coordinate_kv_offload:
                    # shared_request_id is a copy of Titan's request.request_id,
                    # shared by all TP ranks. vLLM may randomize its internal ID;
                    # this metadata preserves the original ID so the scheduler
                    # can match KV completions across ranks.
                    sampling_params.extra_args = {
                        "kv_transfer_params": {"shared_request_id": request.request_id}
                    }
                # vLLM appends a random suffix to the id; the scheduler knows only that one.
                internal_request_id = self._engine.add_request(
                    request_id=request.request_id,
                    prompt=self._prompt_to_engine_input(request),
                    params=sampling_params,
                    arrival_time=request.arrival_time,
                    priority=max(request.group_id, -1),
                )
                if self._session_kv_holder is not None:
                    self._session_kv_holder.track(
                        internal_request_id,
                        request.routing_session_id,
                        request.group_id,
                    )
            except (ValueError, VLLMClientError) as exc:
                rejected_requests.append((request.request_id, exc))
        return rejected_requests

    def _prompt_to_engine_input(self, request: EngineRequest) -> EngineInput:
        """vLLM's engine input for ``request``: its token ids, plus the pixel values of an
        image prompt."""
        # Salt by the pinned version so a request only reuses KV computed under that version.
        cache_salt = (
            None
            if self._reset_kv_cache_on_model_state_dict_load
            else str(request.min_policy_version)
        )
        if request.prompt.images:
            return image_prompt_to_engine_input(
                request.prompt, self._preprocess_images(request), cache_salt=cache_salt
            )
        prompt = {"prompt_token_ids": request.prompt.token_ids}
        if cache_salt is not None:
            prompt["cache_salt"] = cache_salt
        # render_cmpl is vLLM's input pipeline (tokenize is a no-op for tokenized prompts);
        # the high-level entry stays resilient to vLLM internals vs vllm.inputs.tokens_input.
        [engine_input] = self._engine.renderer.render_cmpl([prompt])
        return engine_input

    def _preprocess_images(self, request: EngineRequest) -> list[torch.Tensor]:
        """Each of ``request``'s images as ``(num_patches, patch_dim)`` pixel values
        (`VisionProcessor.resize_and_normalize`, then `patchify`), cached by image hash.

        Raises:
            ValueError: No vision processor, or an image file does not decode;
                `add_requests` rejects the request.
        """
        if self._vision_processor is None:
            raise ValueError(
                f"{request.request_id} has images; set Controller.Config.vision_processor "
                "to serve image prompts."
            )
        pixel_values = []
        for image in request.prompt.images:
            image_pixel_values = self._pixel_values_lru_cache.get(image.hash_value)
            if image_pixel_values is None:
                try:
                    pixels, _ = self._vision_processor.resize_and_normalize(image.data)
                except RuntimeError as error:
                    # torchvision raises RuntimeError for a truncated or non-image file, which
                    # gets past rendering (it reads only the header): fail just its rollout.
                    raise ValueError(
                        f"{request.request_id}: image file {image.source_path} does not "
                        f"decode: {error}"
                    ) from error
                image_pixel_values, _ = self._vision_processor.patchify(pixels)
                self._pixel_values_lru_cache.put(image.hash_value, image_pixel_values)
            pixel_values.append(image_pixel_values)
        return pixel_values

    def has_unfinished_requests(self) -> bool:
        """Whether requests or their remaining KV work need more engine steps."""
        if not self._uses_kv_offload:
            # NOTE: with data parallelism, vLLM's has_unfinished_requests is a CPU (gloo)
            # all-reduce over the DP group on every call, i.e. every step; SGLangEngine
            # does the same over the DP x TP world (SGLang's attention DP has no DP-only
            # group).
            return self._engine.has_unfinished_requests()

        # All ranks enter this check before stepping and use the result directly.
        has_work = self._has_unfinished_local_requests()
        if self._coordinate_kv_offload:
            work = torch.tensor(has_work, dtype=torch.int32)
            dist.all_reduce(
                work, op=dist.ReduceOp.MAX, group=get_world_group().cpu_group
            )
            has_work = bool(work.item())
        return has_work

    def _has_unfinished_local_requests(self) -> bool:
        """Whether this rank still needs engine steps, also after every request's output
        has returned:

        - ``output_processor.has_unfinished_requests()``: user-visible requests.
          Upstream ``LLMEngine.has_unfinished_requests`` checks only this (plus its DP
          all-reduce).
        - ``scheduler.has_requests()``: requests whose output finished but whose GPU
          blocks stay pinned until a step processes their CPU save completion, or
          requests waiting on a CPU load.
        - ``batch_queue``: with async scheduling, a dispatched batch whose output is
          not consumed yet.
        - ``session_kv_holder.has_pending_work``: session release hints waiting on
          those saves.

        Upstream's multiprocess ``EngineCoreProc`` keeps stepping on the same
        conditions (``has_work()``); the in-process ``LLMEngine`` that
        ``external_launcher`` uses does not, so the engine loop would otherwise sleep
        with pinned blocks and unsent hints until the next request.
        """
        # TODO(acisseJZhong): LLMEngine exposes neither pending KV work nor DP dummy
        # forwards, so this and step() use the private engine_core.engine_core
        # (scheduler, batch_queue), has_unfinished_requests_dp,
        # should_execute_dummy_batch and execute_dummy_batch:
        # https://github.com/vllm-project/vllm/issues/69786
        core = self._engine.engine_core.engine_core
        return (
            self._engine.output_processor.has_unfinished_requests()
            or core.scheduler.has_requests()
            or bool(core.batch_queue)
            or (
                self._session_kv_holder is not None
                and self._session_kv_holder.has_pending_work
            )
        )

    def step(self) -> list[FinishedRequest]:
        """Run one engine step, a TP collective, and return the requests it finished."""
        if self._coordinate_kv_offload and self._engine.dp_group is not None:
            core = self._engine.engine_core.engine_core
            # Idle DP replicas must still join the EP forward. Include KV-only
            # steps, which upstream executes as dummy forwards under DP.
            self._engine.has_unfinished_requests_dp(core.scheduler.has_requests())
            if self._engine.should_execute_dummy_batch:
                self._engine.should_execute_dummy_batch = False
                self._engine.engine_core.execute_dummy_batch()
            # Continue into step even after a dummy forward: this DP replica may
            # still have queued async outputs and KV completions to drain.
        with torch.no_grad():
            request_outputs = self._engine.step()
        if self._session_kv_holder is not None:
            self._session_kv_holder.after_step()
        return [_finished_request(request_output) for request_output in request_outputs]

    def release_sessions(self, session_ids: list[str], group_ids: list[int]) -> None:
        if not session_ids and not group_ids:
            return
        if self._session_kv_holder is not None:
            self._session_kv_holder.release(session_ids, group_ids)

    def log_stats(self, step: int) -> None:
        if self._session_kv_holder is not None:
            logger.info(
                "Session KV at step %d: %d sessions held, %d evicted so far",
                step,
                self._session_kv_holder.num_sessions,
                self._session_kv_holder.num_evicted,
            )

    def load_model_state_dict(
        self, fetch: Callable[[dict[str, torch.Tensor]], Iterable[str]]
    ) -> None:
        """Fetch the model state dict into the model's weights one FSDP group at a time, and
        reset the KV cache (and, for image prompts, vLLM's encoder cache) when configured."""
        # TODO: with num_speculative_tokens > 0, also load a trained MTP head (`mtp.*`)
        # into the drafter, once Qwen3.5 has an MTP module and loss, e.g. by inheriting
        # `MTPDecoder` (torchtitan/models/common/mtp.py) as DeepSeek-V3 and V4 do.
        self._get_model().model_state_dict_loader.load(fetch)
        if self._reset_kv_cache_on_model_state_dict_load:
            # Always reset running requests too: the only reason to reset is a strict
            # recompute under the new weights. Keeping running requests' KV while hiding
            # old KV from new requests is already what the default (no reset) does via the salt.
            self._engine.reset_prefix_cache(
                reset_running_requests=True,
            )
            if self._vision_processor is not None:
                # Unsalted image hashes carry no policy version: drop the old vision weights'
                # encoder outputs too. vLLM's warning here about queued requests is about its
                # processor caches, which image prompts turn off.
                self._engine.reset_encoder_cache()

    def shutdown(self) -> None:
        """Close renderer-local resources.

        With `external_launcher`, vLLM reuses the process group and actor lifetime that
        Monarch owns. Calling vLLM's internal `engine_core.shutdown()` can block while
        Monarch is also trying to stop the same actor mesh, so process teardown is left to
        `ProcMesh.stop()`.
        """
        renderer = getattr(self._engine, "renderer", None)
        if renderer is not None:
            logger.info("Shutting down vLLM renderer")
            renderer.shutdown()
        self._session_kv_holder = None

    def _get_model(self):
        """The ``VLLMModelWrapper`` the engine runs."""
        return self._engine.model_executor.driver_worker.get_model()


def _build_sampling_params(sampling: SamplingConfig) -> SamplingParams:
    """Translate a `SamplingConfig` into vLLM `SamplingParams` (n=1).

    ``seed`` and ``stop_token_ids`` are carried on the ``SamplingConfig``
    (the controller fills ``stop_token_ids`` and the rollouter offsets
    ``seed`` per sample), so each sample in a group is a distinct ``n=1``
    request that stays diverse and bitwise-reproducible.

    The engine loads no tokenizer, so its ``eos_token_id`` is not a stop,
    but vLLM still adds the generation config's ``eos_token_id`` (checkpoint
    ``generation_config.json`` or the ``vllm_registry`` HF config).
    ``ignore_eos`` turns that off, so the renderer's ``stop_token_ids``
    (which include EOS) are the only stops.
    """
    return SamplingParams(
        temperature=sampling.temperature,
        top_p=sampling.top_p,
        max_tokens=sampling.max_tokens,
        n=1,  # always expects a single sample per request. Caller can call N times.
        stop_token_ids=sampling.stop_token_ids,
        # Drops the generation config's eos ids, which vLLM merges into
        # stop_token_ids even with skip_tokenizer_init.
        ignore_eos=True,
        seed=sampling.seed,
        logprobs=0,  # return only the sampled token's logprob (for the GRPO ratio)
        # Token ids in, token ids and logprob floats out: stops are token ids and nothing reads
        # text, so skip vLLM's per-token detokenization and per-token logprob dicts.
        detokenize=False,
        flat_logprobs=True,
        # Return each request's result once, when it is fully done, instead of streaming partial
        # outputs as tokens arrive.
        # TODO(async-rl): use RequestOutputKind.CUMULATIVE for exact per-token
        #   (start_token, version) boundaries; today we keep only the per-turn min/max.
        output_kind=RequestOutputKind.FINAL_ONLY,
    )


def _finished_request(request_output: RequestOutput) -> FinishedRequest:
    """Convert a finished ``RequestOutput`` into a ``FinishedRequest``."""
    # We enforce n=1 in sampling params -> exactly one CompletionOutput per finished request
    # Here we just sanity check it (a single engine.step may still finish several requests).
    if len(request_output.outputs) != 1:
        raise ValueError(
            f"expected n=1 (one sample per request), got "
            f"{len(request_output.outputs)} for {request_output.request_id}"
        )

    # flat_logprobs=True: vLLM returns logprobs as plain lists instead of one dict per token.
    # logprobs=0 keeps only the sampled token, so `.logprobs` has exactly one float per generated token.
    completion_output = request_output.outputs[0]
    return FinishedRequest(
        request_id=request_output.request_id,
        token_ids=list(completion_output.token_ids),
        token_logprobs=list(completion_output.logprobs.logprobs),
        finish_reason=completion_output.finish_reason,
        metrics_inputs=_extract_request_metrics_inputs(request_output),
    )


def _extract_request_metrics_inputs(
    request_output: RequestOutput,
) -> RequestMetricsInputs:
    """Pull the raw metric inputs off a finished ``RequestOutput``.

    For an `add_request` call, vLLM returns a RequestOutput carrying a single
    `RequestStateStats`.
    """
    stats = request_output.metrics
    if stats is None:
        return RequestMetricsInputs(
            num_cached_tokens=request_output.num_cached_tokens, has_stats=False
        )
    return RequestMetricsInputs(
        num_cached_tokens=request_output.num_cached_tokens,
        has_stats=True,
        queued_ts=stats.queued_ts,
        scheduled_ts=stats.scheduled_ts,
        first_token_ts=stats.first_token_ts,
        last_token_ts=stats.last_token_ts,
        first_token_latency=stats.first_token_latency,
        num_generation_tokens=stats.num_generation_tokens,
        num_preemptions=stats.num_preemptions,
    )
