#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Test bitwise parity between vLLM generator and TorchTitan trainer.

Three tests:

  1. test_batch_invariance:
      Trainer prefill(bsz=m) == Trainer prefill(bsz=n, m!=n).
      Guards that model kernels are batch-invariant.
  2. test_trainer_vs_vllm_prefill:
      Trainer prefill == vLLM prefill (prompt-only).
      Ensures trainer and generator forward have bitwise parity.
  3. test_vllm_decode_vs_prefill:
      vLLM decode == vLLM 2nd-pass prefill (generated positions).
      Ensures prefill vs decode (KV-cache) parity.

By transitivity of test 2 and test 3: trainer == vLLM decode.

Run each backend in a separate torchrun invocation:
    torchrun --nproc_per_node=2 -m pytest \
        tests/rl/unit_tests/gpu/test_bitwise_parity.py::TestBitwiseParityVarlen -v

    torchrun --nproc_per_node=2 -m pytest \
        tests/rl/unit_tests/gpu/test_bitwise_parity.py::TestBitwiseParityFlex -v
"""

import copy
import dataclasses
import gc
import logging
import os
import shutil
import tempfile
import unittest
from functools import partial

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    set_model_state_dict,
    StateDictOptions,
)
from torch.distributed.tensor import distribute_tensor, DTensor

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import (
    compute_kept_set_logprobs,
    compute_logprobs,
    IGNORE_INDEX,
)
from torchtitan.config import apply_overrides, CommConfig, TORCH_DTYPE_MAP
from torchtitan.distributed import ParallelismContext, utils as dist_utils
from torchtitan.distributed.batch_invariant import (
    is_in_batch_invariant_mode,
    set_batch_invariance,
)
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.inkling2.attention import Inkling2Attention
from torchtitan.observability.logging import init_logger
from torchtitan.rl.controller.controller import Controller
from torchtitan.rl.generator.vllm.engine import add_extra_vllm_engine_args
from torchtitan.rl.generator.vllm.registry import (
    register_to_vllm,
    TORCHTITAN_CONFIG_FORMAT,
    TORCHTITAN_WORKER_CLS,
    vllm_attention_backend,
    VLLM_MODEL_NAME,
)
from torchtitan.tools import utils
from torchtitan_recipes.rl.alphabet_sort import (
    rl_grpo_qwen3_0_6b_flex_batch_invariant,
    rl_grpo_qwen3_0_6b_varlen_batch_invariant,
    rl_grpo_qwen3_5_9b_varlen_batch_invariant,
)
from torchtitan_recipes.tests.rl.alphabet_sort import (
    rl_grpo_gpt_oss_debug_varlen_batch_invariant,
    rl_grpo_inkling2_mini_debug,
    rl_grpo_kimi_k3_debug_varlen_batch_invariant,
    rl_grpo_qwen3_5_debug_varlen_batch_invariant,
    rl_grpo_qwen3_moe_debug_varlen_batch_invariant,
)
from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.config import AttentionConfig
from vllm.sampling_params import RequestOutputKind
from vllm.v1.attention.backends.registry import AttentionBackendEnum

logger = logging.getLogger(__name__)

# Each class runs under its own two-GPU torchrun launch.
pytestmark = pytest.mark.multi_gpu


# ---------------------------------------------------------------------------
# Model and Engine setup
# ---------------------------------------------------------------------------


# TODO: directly testing against Trainer with debug model to avoid OOM
def build_trainer_model(
    config: Controller.Config,
) -> tuple[torch.nn.Module, torch.device, ParallelismContext]:
    """Build, parallelize, and load weights for the trainer model.

    Mirrors Trainer._build_model() without the Monarch actor framework.
    """
    model_config = copy.deepcopy(config.trainer.model)
    hf_assets_path = config.hf_assets_path

    device = utils.get_local_device()
    utils.device_module.set_device(device)

    parallelism = config.trainer.parallelism
    parallelism_context = ParallelismContext(
        dp_shard=parallelism.data_parallel_shard_degree,
        dp_replicate=parallelism.data_parallel_replicate_degree,
        cp=parallelism.context_parallel_degree,
        tp=parallelism.tensor_parallel_degree,
        pp=parallelism.pipeline_parallel_degree,
        ep=parallelism.expert_parallel_degree,
        world_size=dist.get_world_size(),
        enable_sequence_parallel=parallelism.enable_sequence_parallel,
    )
    dist_utils.set_determinism(
        parallelism_context,
        device,
        config.trainer.debug,
        distinct_seed_mesh_axes=["pp"],
    )

    trainer_config = config.trainer

    with (
        parallelism_context.activate_spmd(),
        torch.device("meta"),
        utils.set_default_dtype(TORCH_DTYPE_MAP[config.precision.dtype]),
    ):
        model = model_config.build()

    model = model.parallelize(
        parallelism_context=parallelism_context,
        precision=config.precision,
        parallelism=parallelism,
        local_compile=model_config.local_compile,
        activation_remat=trainer_config.activation_remat,
        dump_folder=config.dump_folder,
    )
    with parallelism_context.activate_spmd():
        model.to_empty(device=device)
        with torch.no_grad():
            model.init_weights(buffer_device=None)

    # Load HF checkpoint if available
    adapter_cls = type(model).state_dict_adapter_cls
    if adapter_cls is not None and hf_assets_path:
        index_path = os.path.join(hf_assets_path, "model.safetensors.index.json")
        single_path = os.path.join(hf_assets_path, "model.safetensors")
        if os.path.exists(index_path) or os.path.exists(single_path):
            sd_adapter = adapter_cls(model_config, hf_assets_path)
            storage_reader = sd_adapter.get_hf_storage_reader(hf_assets_path)
            hf_state_dict = sd_adapter.to_hf(model.state_dict())
            dcp.load(hf_state_dict, storage_reader=storage_reader)
            tt_state_dict = sd_adapter.from_hf(hf_state_dict)
            set_model_state_dict(
                model=model,
                model_state_dict=tt_state_dict,
                options=StateDictOptions(strict=False),
            )

    model.eval()
    return model, device, parallelism_context


# TODO: directly testing against Generator with debug model to avoid OOM
def _set_generator_determinism(debug) -> None:
    """Apply deterministic flags for the generator side.

    Mirrors Generator._set_determinism() — the generator doesn't use
    torchtitan's ParallelismContext, so we apply the flags directly.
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


def clear_dtensor_sharding_caches() -> None:
    """Clear DTensor's sharding-propagation caches before building a generator.

    The caches match meshes by equality, not identity. A process that already built
    other meshes (a parity test's trainer, or an earlier test's engine) holds equal but
    separate mesh objects, and the generator's params can pick them up:
      a parity test's trainer mesh   -> fully_shard fails its mesh identity check
      an earlier test's engine mesh  -> its process groups are gone after vLLM's
                                        shutdown, so DTensor collectives fail
    No production impact: production builds one generator per process.
    """
    # TODO: delete this helper once DTensor's sharding-propagation caches drop the
    # entries of meshes whose process groups were destroyed; needs a PyTorch change.
    torch._C._clear_DTensor_sharding_propagator_cache()
    DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding.cache_clear()


def build_inference_engine(config: Controller.Config) -> LLMEngine:
    """Create a vLLM LLMEngine with torchtitan model from the RL config."""
    gen_config = config.generator

    # Mirror the production Generator so the test exercises the same
    # batch-invariant path. None: the model's layers pass their own backends.
    backend_enum = vllm_attention_backend(gen_config.model)
    if backend_enum is AttentionBackendEnum.FLEX_ATTENTION:
        os.environ["VLLM_ATTENTION_BACKEND"] = "FLEX_ATTENTION"
    elif backend_enum is AttentionBackendEnum.CUSTOM:
        os.environ["VLLM_ATTENTION_BACKEND"] = "CUSTOM"
        if gen_config.debug.batch_invariant:
            set_batch_invariance(True)
    if gen_config.debug.batch_invariant:
        from torchtitan.rl.generator.vllm.batch_invariance import (
            force_trainer_logprobs_for_batch_invariance,
        )

        force_trainer_logprobs_for_batch_invariance()

    _set_generator_determinism(gen_config.debug)

    enable_ep = gen_config.parallelism.expert_parallel_degree > 1
    engine_kwargs = dict(
        model=config.hf_assets_path,
        trust_remote_code=True,
        # Build the model config from torchtitan's model config via the custom
        # parser registered by register_to_vllm, instead of reading config.json.
        config_format=TORCHTITAN_CONFIG_FORMAT,
        dtype=config.precision.param_dtype,
        tensor_parallel_size=gen_config.parallelism.tensor_parallel_degree,
        data_parallel_size=gen_config.parallelism.data_parallel_degree,
        enable_expert_parallel=enable_ep,
        worker_cls=TORCHTITAN_WORKER_CLS,
        distributed_executor_backend="external_launcher",
        gpu_memory_utilization=gen_config.gpu_memory_limit,
        enforce_eager=gen_config.engine.cuda_graph.mode == "NONE",
        hf_overrides={"architectures": [VLLM_MODEL_NAME]},
        attention_config=AttentionConfig(backend=backend_enum),
        disable_log_stats=True,
        # As VLLMEngine: logprobs of the distribution vLLM samples from (after temperature
        # and top-k/top-p). Unlike VLLMEngine, allow any number of them per request.
        logprobs_mode="processed_logprobs",
        max_logprobs=decoder_vocab_size(gen_config.model),
    )

    engine_kwargs["max_model_len"] = gen_config.model.max_context_length
    max_num_seqs = gen_config.resolve_max_num_seqs(
        config.avg_num_seqs_per_generator_dp_rank
    )
    engine_kwargs["max_num_seqs"] = max_num_seqs
    expert_sequence_parallel_size = gen_config.parallelism.expert_sequence_parallel_size
    vllm_compilation_config = gen_config.engine.cuda_graph.get_vllm_compilation_config(
        max_num_seqs=max_num_seqs,
        max_model_len=gen_config.model.max_context_length,
        expert_sequence_parallel_size=expert_sequence_parallel_size,
    )
    if vllm_compilation_config is not None:
        engine_kwargs["compilation_config"] = vllm_compilation_config
    if gen_config.debug.seed is not None:
        engine_kwargs["seed"] = gen_config.debug.seed
    if gen_config.max_num_batched_tokens is not None:
        engine_kwargs["max_num_batched_tokens"] = gen_config.max_num_batched_tokens
    add_extra_vllm_engine_args(engine_kwargs, gen_config.engine.extra_engine_args)

    return LLMEngine.from_engine_args(EngineArgs(**engine_kwargs))


def _sync_trainer_weights_to_vllm(trainer_model, engine) -> None:
    """Copy the trainer model's weights into the vLLM model in-process."""

    wrapper = engine.model_executor.driver_worker.get_model()
    trainer_sd = trainer_model.state_dict()
    # As a model state dict load: fill the pinned CPU copy, then load from it.
    vllm_sd = wrapper.model_state_dict_loader.prefetched_model_state_dict

    trainer_buffers = {name for name, _ in trainer_model.named_buffers()}
    trainer_preserve_dtype_params = {
        name for name, _ in trainer_model.named_preserve_dtype_params()
    }
    missing = []
    for name, vparam in vllm_sd.items():
        tparam = trainer_sd.get(name)
        if tparam is None:
            missing.append(name)
            continue
        full = tparam.full_tensor() if isinstance(tparam, DTensor) else tparam
        # Weight sync over RDMA copies bytes, so the receive dtype is what the trainer sends:
        # parameters in the generator dtype (precision.param_dtype), buffers and
        # preserve_dtype_params in their own.
        if name in trainer_buffers or name in trainer_preserve_dtype_params:
            sent_dtype = full.dtype
        else:
            sent_dtype = engine.model_config.dtype
        assert vparam.dtype == sent_dtype, (name, vparam.dtype, sent_dtype)
        with torch.inference_mode():
            if isinstance(vparam, DTensor):
                vparam.copy_(
                    distribute_tensor(full, vparam.device_mesh, vparam.placements)
                )
            else:
                vparam.copy_(full)

    def fetch(state_dict: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for key, tensor in state_dict.items():
                tensor.copy_(vllm_sd[key])

    wrapper.model_state_dict_loader.load(fetch)

    if dist.get_rank() == 0 and missing:
        logger.warning("vLLM params not present in trainer state_dict: %s", missing)

    # Sinks were injected during build with uninitialized values (no HF load);
    # re-inject now that the real sink weights are in place.
    if hasattr(wrapper, "_inject_attention_sinks"):
        wrapper._inject_attention_sinks()


# ---------------------------------------------------------------------------
# Logprob helpers
# ---------------------------------------------------------------------------


def _flex_prefill_logprobs(model, input_tensors, seq_lens, device):
    """Compute per-sequence logprobs using flex attention with packed sequences.

    Mirrors the trainer's flex attention path: pack documents into a single
    row, pad each document to block-aligned boundaries in batch-invariant
    mode, build backend-specific attention metadata, and extract per-document
    logprobs.
    """
    inner_attn = model.config.layers[0].attention.inner_attention
    assert isinstance(inner_attn, FlexInnerAttention.Config)
    block_size = inner_attn.block_size

    batch_invariant = is_in_batch_invariant_mode()

    if batch_invariant:
        padded_seq_lens = [
            ((sl + block_size - 1) // block_size) * block_size for sl in seq_lens
        ]
    else:
        padded_seq_lens = list(seq_lens)

    # Build packed token_ids and positions (positions reset to 0 per doc)
    parts, pos_parts = [], []
    for tensor, sl, psl in zip(input_tensors, seq_lens, padded_seq_lens):
        padded = torch.zeros(psl, dtype=tensor.dtype, device=device)
        padded[:sl] = tensor
        parts.append(padded)
        pos_parts.append(torch.arange(psl, device=device))

    packed_ids = torch.cat(parts)
    positions = torch.cat(pos_parts)

    attention_metadata = model._get_attention_metadata(positions)

    logits = model(
        packed_ids, attention_metadata=attention_metadata, positions=positions
    )

    # Build pre-shifted labels matching the trainer convention:
    # labels[i] = packed_ids[i+1] for valid positions, IGNORE_INDEX otherwise.
    labels = torch.full_like(packed_ids, IGNORE_INDEX)
    offset = 0
    for sl, psl in zip(seq_lens, padded_seq_lens):
        labels[offset : offset + sl - 1] = packed_ids[offset + 1 : offset + sl]
        offset += psl

    logprobs = compute_logprobs(
        logits,
        labels,
        vocab_parallel_group=spmd_mesh_group("tp"),
        global_vocab_size=model.config.lm_head.out_features,
    )

    results = []
    offset = 0
    for sl, psl in zip(seq_lens, padded_seq_lens):
        results.append(logprobs[offset : offset + sl - 1])
        offset += psl
    return results


def varlen_prefill_logits(model, input_tensors, device):
    """``[sum of lengths, V]`` logits of one packed variable-length prefill of the
    ``input_tensors`` (one 1-D token tensor per sequence)."""
    packed_ids = torch.cat(input_tensors)
    positions = torch.cat(
        [torch.arange(ids.shape[0], device=device) for ids in input_tensors]
    )
    # Explicit positions avoid dynamic rope_cache[0:seqlen] slice in RoPE,
    # which can break torch.compile with symbolic shapes.
    # Hybrid models may require different metadata for each attention type.
    attention_metadata = model._get_attention_metadata(positions)
    return model(packed_ids, attention_metadata=attention_metadata, positions=positions)


def _varlen_prefill_logprobs(model, input_tensors, seq_lens, device):
    """Compute per-sequence logprobs using packed variable-length segments."""
    packed_ids = torch.cat(input_tensors)
    logits = varlen_prefill_logits(model, input_tensors, device)

    # Build pre-shifted labels matching the trainer convention:
    # labels[i] = packed_ids[i+1] within each segment, IGNORE_INDEX otherwise.
    labels = torch.full_like(packed_ids, IGNORE_INDEX)
    offset = 0
    for t in input_tensors:
        seq_len = t.shape[0]
        labels[offset : offset + seq_len - 1] = t[1:seq_len]
        offset += seq_len

    logprobs = compute_logprobs(
        logits,
        labels,
        vocab_parallel_group=spmd_mesh_group("tp"),
        global_vocab_size=model.config.lm_head.out_features,
    )

    results = []
    offset = 0
    for t in input_tensors:
        seq_len = t.shape[0]
        results.append(logprobs[offset : offset + seq_len - 1])
        offset += seq_len
    return results


def compute_trainer_prefill_logprobs(model, token_ids, device, attn_backend="varlen"):
    """Compute next-token logprobs using the trainer model.

    Args:
        token_ids: A single sequence (list[int]) or a batch of sequences
            (list[list[int]]). Batched sequences are packed with appropriate
            attention metadata.
        attn_backend: 'varlen' or 'flex'.

    Returns:
        Single sequence: float32 tensor with len = len(token_ids) - 1.
        Batch: list of float32 tensors, one per sequence.
    """
    batched = isinstance(token_ids[0], list)
    seqs = token_ids if batched else [token_ids]

    input_tensors = [torch.tensor(ids, dtype=torch.long, device=device) for ids in seqs]
    seq_lens = [t.shape[0] for t in input_tensors]

    if attn_backend == "flex":
        results = _flex_prefill_logprobs(model, input_tensors, seq_lens, device)
    else:
        results = _varlen_prefill_logprobs(model, input_tensors, seq_lens, device)

    return results if batched else results[0]


def _extract_logprobs_from_prompt(output, token_ids, start_pos: int = 0):
    """Extract per-token logprobs from vLLM prompt_logprobs starting at start_pos."""
    logprobs = []
    for i, lp_dict in enumerate(output.prompt_logprobs):
        if lp_dict is None or i < start_pos:
            continue
        tok = token_ids[i]
        if tok in lp_dict:
            logprobs.append(lp_dict[tok].logprob)
        else:
            logprobs.append(max(lp_dict.values(), key=lambda x: x.logprob).logprob)
    return logprobs


# ---------------------------------------------------------------------------
# vLLM operations
# ---------------------------------------------------------------------------

_PREFILL_PARAMS = SamplingParams(
    temperature=0.0,
    top_p=1.0,
    max_tokens=1,
    logprobs=1,
    prompt_logprobs=1,
    output_kind=RequestOutputKind.FINAL_ONLY,
)


def _run_engine(engine, request_prefix, batched_ids, sampling_params):
    """Submit requests to vLLM, run to completion, return outputs sorted by ID."""
    for i, ids in enumerate(batched_ids):
        engine.add_request(
            f"{request_prefix}_{i}", {"prompt_token_ids": ids}, sampling_params
        )
    outputs = []
    while engine.has_unfinished_requests():
        outputs.extend(engine.step())
    outputs.sort(key=lambda o: o.request_id)
    assert len(outputs) == len(batched_ids)
    return outputs


def vllm_prefill(engine, all_prompt_ids):
    """Run vLLM prefill and extract prompt logprobs for each sequence."""
    outputs = _run_engine(engine, "prefill", all_prompt_ids, _PREFILL_PARAMS)
    return [
        _extract_logprobs_from_prompt(out, ids)
        for out, ids in zip(outputs, all_prompt_ids, strict=True)
    ]


def vllm_generate(engine, all_prompt_ids, max_tokens):
    """Generate tokens and return (generated_ids, decode_logprobs) per sequence."""
    # TODO(https://github.com/pytorch/torchtitan/pull/5928): add a temperature 0.8 arm.
    # Greedy skips vLLM's temperature kernel, so this GPU test never runs that patch.
    params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        logprobs=1,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    outputs = _run_engine(engine, "generate", all_prompt_ids, params)
    all_ids, all_lps = [], []
    for out in outputs:
        sample = out.outputs[0]
        all_ids.append(list(sample.token_ids))
        all_lps.append([list(d.values())[0].logprob for d in sample.logprobs])
    return all_ids, all_lps


def vllm_2nd_pass_prefill(engine, all_prompt_ids, all_gen_ids):
    """Re-prefill [prompt + generated] and extract logprobs for generated positions."""
    all_combined = [
        list(p) + list(g) for p, g in zip(all_prompt_ids, all_gen_ids, strict=True)
    ]
    outputs = _run_engine(engine, "2nd_prefill", all_combined, _PREFILL_PARAMS)
    return [
        _extract_logprobs_from_prompt(out, combined, start_pos=len(p))
        for out, combined, p in zip(outputs, all_combined, all_prompt_ids, strict=True)
    ]


# ---------------------------------------------------------------------------
# Prompt generation
# ---------------------------------------------------------------------------

_FILLER_TEXT = (
    "You are a highly skilled mathematician and teacher. Your goal is to "
    "solve complex mathematical problems with detailed step-by-step reasoning. "
    "When presented with a problem, first identify the type of problem and "
    "the relevant mathematical concepts. Then, break down the solution into "
    "clear logical steps. Show all intermediate calculations and explain "
    "each transformation. Finally, verify your answer by substituting back "
    "or using an alternative method. Be precise with notation and careful "
    "with arithmetic. If the problem has multiple valid approaches, mention "
    "the alternatives briefly. Always state your final answer clearly."
)


def make_prompt_tokens(batch_size, prompt_length, tokenizer):
    """Create token ID sequences of the given prompt_length.

    For batch_size > 1, varies lengths across the batch (first seq at max,
    last seq ~40% of max) to test batch invariance with mixed lengths.
    """
    all_sequences = []
    for idx in range(batch_size):
        frac = 1.0 - (idx * 0.6 / max(batch_size - 1, 1))
        target_len = max(16, int(prompt_length * frac))

        text = ""
        while True:
            text += _FILLER_TEXT + " "
            tokens = tokenizer.encode(text)
            if len(tokens) >= target_len:
                break
        all_sequences.append(tokens[:target_len])

    return all_sequences


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
@unittest.skipUnless(
    dist.is_initialized() or "RANK" in os.environ,
    "requires torchrun launcher",
)
class BitwiseParityTestBase(unittest.TestCase):
    """Base class for bitwise parity tests. Subclass and set config_fn / attn_backend."""

    __test__ = False

    BATCH_SIZE = 5
    PROMPT_LENGTH = 150
    MAX_GEN_TOKENS = 50

    config_fn = staticmethod(rl_grpo_qwen3_0_6b_varlen_batch_invariant)
    attn_backend: str = "varlen"
    min_world_size: int = 1
    hf_assets_env_var: str = "HF_ASSETS_PATH"
    # Root dir for run artifacts (NCCL flight-recorder comm_traces). CI sets it
    # to $RUNNER_TEMP/artifacts-to-be-uploaded so traces are uploaded; when unset
    # (local runs) a temp dir is used instead.
    dump_folder_env_var: str = "RL_TEST_DUMP_FOLDER"
    # When True, vLLM skips its own checkpoint load and the trainer model's
    # weights (including attention sinks) are copied into the engine in-process.
    sync_weights_from_trainer: bool = False

    # Shared across all tests in the class (built once in setUpClass)
    model: torch.nn.Module
    engine: LLMEngine
    prompt_ids: list[list[int]]

    @classmethod
    def setUpClass(cls):
        world_size = (
            dist.get_world_size()
            if dist.is_initialized()
            else int(os.environ.get("WORLD_SIZE", "1"))
        )
        if world_size < cls.min_world_size:
            raise unittest.SkipTest(
                f"requires at least {cls.min_world_size} GPUs, got {world_size}"
            )

        config = cls.config_fn()
        hf_path = os.environ.get(cls.hf_assets_env_var)
        if hf_path:
            config.hf_assets_path = hf_path

        from torchtitan.tools.utils import get_cuda_flash_attention_impl

        flash_attention_impl = get_cuda_flash_attention_impl()
        if flash_attention_impl is not None:
            from torch.nn.attention import (
                activate_flash_attention_impl,
                current_flash_attention_impl,
            )

            if current_flash_attention_impl() != flash_attention_impl:
                activate_flash_attention_impl(flash_attention_impl)

        # Enable batch-invariant mode BEFORE init_distributed
        set_batch_invariance(config.trainer.debug.batch_invariant)

        if not dist.is_initialized():
            # Writable base_folder for comm_traces
            dump_root = os.environ.get(cls.dump_folder_env_var)
            if dump_root:
                base_folder = os.path.join(dump_root, cls.__name__)
                os.makedirs(base_folder, exist_ok=True)
            else:
                base_folder = tempfile.mkdtemp(prefix="rl_bitwise_")
                cls.addClassCleanup(shutil.rmtree, base_folder, ignore_errors=True)
            dist_utils.init_distributed(CommConfig(), base_folder=base_folder)

        if cls.sync_weights_from_trainer:
            generator_checkpointer = None
        else:
            generator_checkpointer = CheckpointManager.Config(
                initial_load_in_hf=True,
                initial_load_path=config.hf_assets_path,
            )

        if config.override.imports:
            apply_overrides(config.override, config)
        register_to_vllm(
            config.generator.model,
            parallelism=config.generator.parallelism,
            precision=config.precision,
            checkpointer_config=generator_checkpointer,
            model_state_dict_load_mode="cpu_prefetch",
        )

        # Test runs trainer and generator in the same process, so limit
        # GPU memory for vLLM to leave room for the trainer model.
        config.generator.gpu_memory_limit = 0.5

        cls.model, cls.device, cls.parallelism_context = build_trainer_model(config)

        clear_dtensor_sharding_caches()
        cls.engine = build_inference_engine(config)
        if cls.sync_weights_from_trainer:
            _sync_trainer_weights_to_vllm(cls.model, cls.engine)

        tokenizer = cls.engine.get_tokenizer()
        cls.prompt_ids = make_prompt_tokens(
            cls.BATCH_SIZE, cls.PROMPT_LENGTH, tokenizer
        )

    @classmethod
    def tearDownClass(cls):
        # Each class runs in its own torchrun process. Synchronize before
        # releasing local resources, then leave process-group cleanup to exit.
        # vLLM's internal shutdown destroys every registered process group,
        # including the trainer's groups, and deadlocks during global teardown.
        if dist.is_initialized():
            dist.barrier()
        if hasattr(cls, "engine"):
            renderer = getattr(cls.engine, "renderer", None)
            if renderer is not None:
                renderer.shutdown()
            del cls.engine
        if hasattr(cls, "model"):
            del cls.model
        gc.collect()
        torch.cuda.empty_cache()

    def _assert_logprobs_equal(self, name, a, b, label_a="A", label_b="B"):
        """Assert two logprob sequences are bitwise identical."""
        if isinstance(a, list):
            a = torch.tensor(a, dtype=torch.float32)
        else:
            a = a.detach().cpu().float()
        if isinstance(b, list):
            b = torch.tensor(b, dtype=torch.float32)
        else:
            b = b.detach().cpu().float()
        self.assertEqual(
            len(a),
            len(b),
            f"{name}: length mismatch ({label_a}={len(a)}, {label_b}={len(b)})",
        )
        n = len(a)

        max_delta = (a - b).abs().max().item() if n > 0 else 0.0
        num_diff = (a != b).sum().item()
        print(
            f"  {name}: max_delta={max_delta:.2e}, "
            f"num_diff={num_diff}/{n}, "
            f"bitwise_equal={torch.equal(a, b)}"
        )
        self.assertTrue(
            torch.equal(a, b),
            f"{name}: NOT bitwise identical (max_delta={max_delta:.2e})\n"
            f"  {label_a}[:5]: {a[:5].tolist()}\n"
            f"  {label_b}[:5]: {b[:5].tolist()}",
        )

    def test_batch_invariance(self):
        """Trainer prefill(bsz=m) == Trainer prefill(bsz=n) for shared sequences.

        Guards that model kernels are batch-invariant: the same sequence must
        produce bit-identical logits regardless of what other sequences are
        in the batch.
        """
        model = self.model
        n = len(self.prompt_ids)
        mid = max(1, n // 2)

        with type(self).parallelism_context.activate_spmd(), torch.no_grad():
            lps_partial = compute_trainer_prefill_logprobs(
                model,
                self.prompt_ids[:mid],
                self.device,
                attn_backend=self.attn_backend,
            )
            lps_full = compute_trainer_prefill_logprobs(
                model, self.prompt_ids, self.device, attn_backend=self.attn_backend
            )

        if dist.get_rank() == 0:
            for i in range(mid):
                # ``prompt_ids[:mid]`` is a list of sequences, so
                # ``compute_trainer_prefill_logprobs`` always returns a list
                # (even for mid==1) -> index per-sequence.
                partial_lp = lps_partial[i]
                self._assert_logprobs_equal(
                    f"seq {i}: prefill(bsz={mid}) vs prefill(bsz={n})",
                    partial_lp,
                    lps_full[i],
                    f"bsz={mid}",
                    f"bsz={n}",
                )

    def test_trainer_vs_vllm_prefill(self):
        """Trainer prefill == vLLM prefill (prompt-only).

        Ensures the trainer model forward and generator model forward produce
        bitwise identical logprobs.
        """
        model = self.model
        engine = self.engine

        with type(self).parallelism_context.activate_spmd(), torch.no_grad():
            trainer_lps = compute_trainer_prefill_logprobs(
                model, self.prompt_ids, self.device, attn_backend=self.attn_backend
            )

        vllm_lps = vllm_prefill(engine, self.prompt_ids)

        if dist.get_rank() == 0:
            for i in range(len(self.prompt_ids)):
                self._assert_logprobs_equal(
                    f"seq {i}: Trainer prefill vs vLLM prefill",
                    trainer_lps[i],
                    vllm_lps[i],
                    "Trainer",
                    "vLLM",
                )

    def test_vllm_decode_vs_prefill(self):
        """vLLM decode == vLLM 2nd-pass prefill (generated positions).

        Ensures prefill-stage attention and decode-stage KV-cache attention
        produce bitwise identical logprobs.
        """
        engine = self.engine

        gen_ids, decode_lps = vllm_generate(
            engine, self.prompt_ids, self.MAX_GEN_TOKENS
        )
        prefill_2nd_lps = vllm_2nd_pass_prefill(engine, self.prompt_ids, gen_ids)

        if dist.get_rank() == 0:
            for i in range(len(self.prompt_ids)):
                self._assert_logprobs_equal(
                    f"seq {i}: vLLM decode vs vLLM 2nd-pass prefill",
                    decode_lps[i],
                    prefill_2nd_lps[i],
                    "Decode",
                    "2ndPrefill",
                )

    def _check_vllm_prefill_and_decode_batch_invariance(self):
        """Check that vLLM prefill and decode do not depend on batch composition."""
        single_prompt = self.prompt_ids[:1]

        single_prefill_lps = vllm_prefill(self.engine, single_prompt)
        batched_prefill_lps = vllm_prefill(self.engine, self.prompt_ids)

        single_gen_ids, single_decode_lps = vllm_generate(
            self.engine, single_prompt, self.MAX_GEN_TOKENS
        )
        batched_gen_ids, batched_decode_lps = vllm_generate(
            self.engine, self.prompt_ids, self.MAX_GEN_TOKENS
        )

        if dist.get_rank() == 0:
            self._assert_logprobs_equal(
                "seq 0: vLLM prefill(bsz=1) vs prefill(bsz=3)",
                single_prefill_lps[0],
                batched_prefill_lps[0],
                "bsz=1",
                "bsz=3",
            )
            self.assertEqual(
                single_gen_ids[0],
                batched_gen_ids[0],
                "seq 0: greedy decode token IDs differ by batch composition",
            )
            self._assert_logprobs_equal(
                "seq 0: vLLM decode(bsz=1) vs decode(bsz=3)",
                single_decode_lps[0],
                batched_decode_lps[0],
                "bsz=1",
                "bsz=3",
            )


class TestBitwiseParityVarlen(BitwiseParityTestBase):
    """Bitwise parity tests using varlen attention."""

    __test__ = True
    config_fn = staticmethod(rl_grpo_qwen3_0_6b_varlen_batch_invariant)
    attn_backend = "varlen"

    def test_trainer_vs_vllm_kept_set_logprobs(self):
        """Top-k/top-p sampling: vLLM's sampled logprobs and top-k rows (each token's kept set,
        padded with -inf) equal the trainer's ``compute_kept_set_logprobs`` over the same
        ids, bitwise, so the loss's replayed ratios are exactly 1."""
        from torchtitan.rl.generator.types import RequestSampling
        from torchtitan.rl.generator.vllm.engine import (
            _build_sampling_params,
            _finished_request,
        )

        top_k, temperature = 4, 0.8
        sampling = RequestSampling(
            temperature=temperature,
            top_k=top_k,
            top_p=0.9,
            max_tokens=self.MAX_GEN_TOKENS,
            seed=0,
            stop_token_ids=[],
            num_topk_logprobs=top_k,
        )
        results = [
            _finished_request(output)
            for output in _run_engine(
                self.engine,
                "kept_set",
                self.prompt_ids,
                _build_sampling_params(sampling),
            )
        ]
        sequences = [
            torch.tensor(prompt + result.token_ids, device=self.device)
            for prompt, result in zip(self.prompt_ids, results, strict=True)
        ]
        # Packed rows: position p of a sequence predicts its token p + 1, so a completion's
        # rows start at its prompt length - 1.
        num_tokens = sum(len(ids) for ids in sequences)
        labels = torch.zeros(num_tokens, dtype=torch.long, device=self.device)
        kept_token_ids = torch.zeros(
            num_tokens, top_k, dtype=torch.long, device=self.device
        )
        kept_mask = torch.zeros(num_tokens, top_k, dtype=torch.bool, device=self.device)
        completion_rows = []
        offset = 0
        for ids, prompt, result in zip(
            sequences, self.prompt_ids, results, strict=True
        ):
            start = offset + len(prompt) - 1
            rows = slice(start, start + len(result.token_ids))
            labels[rows] = torch.tensor(result.token_ids, device=self.device)
            kept_token_ids[rows] = torch.from_numpy(result.topk_token_ids).long()
            kept_mask[rows] = torch.from_numpy(np.isfinite(result.topk_logprobs))
            completion_rows.append(rows)
            offset += len(ids)
        with type(self).parallelism_context.activate_spmd(), torch.no_grad():
            logits = varlen_prefill_logits(self.model, sequences, self.device)
            trainer_sampled, trainer_kept = compute_kept_set_logprobs(
                logits,
                kept_token_ids,
                kept_mask,
                labels=labels,
                vocab_parallel_group=spmd_mesh_group("tp"),
                global_vocab_size=self.model.config.lm_head.out_features,
                temperature=torch.full((num_tokens,), temperature, device=self.device),
            )
        if dist.get_rank() != 0:
            return
        num_padded = 0
        for i, (result, rows) in enumerate(zip(results, completion_rows, strict=True)):
            num_padded += int((~kept_mask[rows]).sum())
            self._assert_logprobs_equal(
                f"seq {i}: trainer vs vLLM sampled logprobs (kept set)",
                trainer_sampled[rows],
                result.token_logprobs,
                "Trainer",
                "vLLM",
            )
            self._assert_logprobs_equal(
                f"seq {i}: trainer vs vLLM kept-set rows",
                trainer_kept[rows].flatten(),
                torch.from_numpy(result.topk_logprobs).flatten(),
                "Trainer",
                "vLLM",
            )
        # Top-p 0.9 cut some kept sets below top_k, so padding was exercised.
        self.assertGreater(num_padded, 0)


class TestBitwiseParityFlex(BitwiseParityTestBase):
    """Bitwise parity tests using flex attention."""

    __test__ = True
    config_fn = staticmethod(rl_grpo_qwen3_0_6b_flex_batch_invariant)
    attn_backend = "flex"


class TestBitwiseParityQwen35Varlen(BitwiseParityTestBase):
    """Test Qwen3.5 trainer/generator parity with head-sharded GDN at TP=2."""

    __test__ = True
    config_fn = staticmethod(rl_grpo_qwen3_5_9b_varlen_batch_invariant)
    attn_backend = "varlen"
    min_world_size = 2


def qwen3_5_debug_bitwise_config() -> Controller.Config:
    """Build a two-GPU random-weight Qwen3.5 parity configuration."""
    config = rl_grpo_qwen3_5_debug_varlen_batch_invariant()
    config.trainer = dataclasses.replace(
        config.trainer,
        parallelism=dataclasses.replace(
            config.trainer.parallelism,
            data_parallel_shard_degree=1,
        ),
    )
    return config


class TestBitwiseParityQwen35DebugVarlen(BitwiseParityTestBase):
    """Qwen3.5 GDN parity with random weights and matched TP=2."""

    __test__ = True
    config_fn = staticmethod(qwen3_5_debug_bitwise_config)
    attn_backend = "varlen"
    min_world_size = 2
    sync_weights_from_trainer = True
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 16

    def test_vllm_prefill_and_decode_batch_invariance(self):
        """vLLM prefill and decode must not depend on batch composition."""
        self._check_vllm_prefill_and_decode_batch_invariance()

    def test_reload_after_generate(self):
        """Reload changed weights after generation has replayed the captured graphs."""
        engine = self.engine

        def reload() -> None:
            _sync_trainer_weights_to_vllm(self.model, engine)
            # As the generator does after a load: drop KV computed with the old weights.
            engine.reset_prefix_cache(reset_running_requests=True)

        vllm_generate(engine, self.prompt_ids, self.MAX_GEN_TOKENS)
        before_lps = vllm_prefill(engine, self.prompt_ids)
        params = list(self.model.parameters())
        originals = [p.detach().clone() for p in params]
        # Every rank runs every collective before rank 0 asserts, so a mismatch
        # fails instead of hanging the other rank.
        try:
            with torch.no_grad():
                for p in params:
                    p.mul_(0.5)
            reload()
            with type(self).parallelism_context.activate_spmd(), torch.no_grad():
                trainer_lps = compute_trainer_prefill_logprobs(
                    self.model,
                    self.prompt_ids,
                    self.device,
                    attn_backend=self.attn_backend,
                )
            vllm_lps = vllm_prefill(engine, self.prompt_ids)
            gen_ids, decode_lps = vllm_generate(
                engine, self.prompt_ids, self.MAX_GEN_TOKENS
            )
            prefill_2nd_lps = vllm_2nd_pass_prefill(engine, self.prompt_ids, gen_ids)
        finally:
            with torch.no_grad():
                for p, original in zip(params, originals):
                    p.copy_(original)
            reload()

        if dist.get_rank() == 0:
            self.assertNotEqual(before_lps[0], vllm_lps[0])
            for i in range(len(self.prompt_ids)):
                self._assert_logprobs_equal(
                    f"seq {i}: Trainer prefill vs vLLM prefill after reload",
                    trainer_lps[i],
                    vllm_lps[i],
                    "Trainer",
                    "vLLM",
                )
                self._assert_logprobs_equal(
                    f"seq {i}: vLLM decode vs 2nd-pass prefill after reload",
                    decode_lps[i],
                    prefill_2nd_lps[i],
                    "Decode",
                    "2ndPrefill",
                )


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() >= (9, 0),
    "Batch-invariant Attention Gym KDA uses fixed-tile TMA kernels (SM90+)",
)
class KimiK3BitwiseParityTestBase(BitwiseParityTestBase):
    """Run Kimi K3 parity checks with the trainer in training mode."""

    __test__ = False

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model.train()


def kimi_k3_debug_bitwise_config() -> Controller.Config:
    """Build a one-GPU random-weight Kimi K3 parity configuration."""
    config = rl_grpo_kimi_k3_debug_varlen_batch_invariant()
    config.trainer = dataclasses.replace(
        config.trainer,
        parallelism=dataclasses.replace(
            config.trainer.parallelism,
            data_parallel_shard_degree=1,
        ),
    )
    return config


class TestBitwiseParityKimiK3DebugVarlen(KimiK3BitwiseParityTestBase):
    """Kimi K3 KDA/MLA parity with random weights and matched TP=1."""

    __test__ = True
    config_fn = staticmethod(kimi_k3_debug_bitwise_config)
    attn_backend = "varlen"
    sync_weights_from_trainer = True
    BATCH_SIZE = 3
    PROMPT_LENGTH = 64
    MAX_GEN_TOKENS = 128

    def test_vllm_prefill_and_decode_batch_invariance(self):
        """vLLM prefill and decode must not depend on batch composition."""
        self._check_vllm_prefill_and_decode_batch_invariance()


class TestBitwiseParityMoEEP(BitwiseParityTestBase):
    """Test bitwise parity between trainer and vLLM generator with MoE EP.

    On 4 GPUs: trainer uses dp_shard=2, TP=2, EP=4; the generator maps
    dp_shard=2 to vLLM data parallelism with TP=2, EP=4.

    Uses the bundled debug MoE assets by default. Override with
    MOE_HF_ASSETS_PATH if needed.
    """

    __test__ = True

    BATCH_SIZE = 3
    PROMPT_LENGTH = 100
    MAX_GEN_TOKENS = 30

    config_fn = staticmethod(rl_grpo_qwen3_moe_debug_varlen_batch_invariant)
    attn_backend = "varlen"
    min_world_size = 4
    hf_assets_env_var = "MOE_HF_ASSETS_PATH"


class TestBitwiseParityGptOssVarlen(BitwiseParityTestBase):
    """Bitwise parity for GPT-OSS varlen attention."""

    __test__ = True
    config_fn = staticmethod(rl_grpo_gpt_oss_debug_varlen_batch_invariant)
    attn_backend = "varlen"
    sync_weights_from_trainer = True


def _has_fa4_on_sm100() -> bool:
    """What the Inkling 2 generator's paged FA4 attention needs."""
    if torch.version.hip is not None or torch.cuda.get_device_capability()[0] != 10:
        return False
    try:
        import flash_attn.cute.interface  # noqa: F401
    except ImportError:
        return False
    return True


def _inkling2_mini_debug_dense_init() -> Controller.Config:
    """Debug Mini with its zero-initialized weights drawn at random.

    Zero block-mix and message queries make every snapshot mix uniform, and zero
    full-attention K/V convolution weights hide the static taps; random values make
    each cached path change the logits.
    """
    config = rl_grpo_inkling2_mini_debug(seq_len=1024)
    for model in (config.trainer.model, config.generator.model):
        for _, module_config, _, _ in model.traverse(Module.Config, recurse=True):
            for name, init in (module_config.param_init or {}).items():
                if init is nn.init.zeros_:
                    module_config.param_init[name] = partial(nn.init.normal_, std=0.1)
            if isinstance(module_config, Inkling2Attention.Config):
                # A relative bias comparable to the scores.
                module_config.param_init["rel_proj"] = partial(nn.init.normal_, std=0.5)
    # Prefill the prompts in chunks, over decodes of other requests.
    config.generator.max_num_batched_tokens = 64
    return config


@unittest.skipUnless(
    torch.cuda.is_available() and _has_fa4_on_sm100(),
    "Inkling 2 generation runs FA4 on SM100",
)
class TestInkling2TrainerGeneratorAgreement(BitwiseParityTestBase):
    """Inkling 2 debug Mini: the generator runs FA4 and the trainer FlexAttention,
    so trainer and generator prefill agree to rounding, and generator decode and
    prefill agree bitwise. Prompts are longer than every window and relative-bias
    extent and are prefilled in chunks, covering the paged sliding and full caches,
    each layer visit's convolution state, and Mini's per-pass caches.
    """

    __test__ = True
    config_fn = staticmethod(_inkling2_mini_debug_dense_init)
    attn_backend = "flex"
    sync_weights_from_trainer = True
    PROMPT_LENGTH = 150
    MAX_GEN_TOKENS = 40
    # Random-init logprobs are near -log(2020) = -7.6; FA4 vs Flex and the
    # generator's eager vs the trainer's compiled ops differ in bf16 rounding.
    LOGPROB_ATOL = 2e-2

    def test_batch_invariance(self):
        self.skipTest("The Inkling 2 recipe does not run in batch-invariant mode")

    def test_trainer_vs_vllm_prefill(self):
        """Trainer prefill == vLLM prefill (prompt-only), to rounding."""
        with type(self).parallelism_context.activate_spmd(), torch.no_grad():
            trainer_lps = compute_trainer_prefill_logprobs(
                self.model, self.prompt_ids, self.device, attn_backend="flex"
            )
        vllm_lps = vllm_prefill(self.engine, self.prompt_ids)
        if dist.get_rank() == 0:
            for i in range(len(self.prompt_ids)):
                a = torch.as_tensor(trainer_lps[i], dtype=torch.float32).cpu()
                b = torch.as_tensor(vllm_lps[i], dtype=torch.float32).cpu()
                self.assertEqual(len(a), len(b), f"seq {i}: length mismatch")
                max_delta = (a - b).abs().max().item()
                print(f"  seq {i}: trainer vs vLLM prefill max_delta={max_delta:.2e}")
                self.assertLess(max_delta, self.LOGPROB_ATOL, f"seq {i}")


if __name__ == "__main__":
    init_logger()
    unittest.main()
