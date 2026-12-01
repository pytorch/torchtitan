# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 Mega generator reloads preserve canonical and interleaved operands."""

import gc
import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("dist_moe")

from torchtitan.config import CommConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.distributed import utils as dist_utils
from torchtitan.models.common.dist_moe import (
    _dist_moe as dist_moe,
    DistMoeRuntime,
    NVFP4FwdBF16BwdDistMoeRoutedExperts,
)
from torchtitan.models.qwen3 import build_model_config
from torchtitan.quantization._fsdp_tensor import (
    _ShardedFSDPTensor,
    _UnshardedFSDPTensor,
)
from torchtitan.rl.controller.controller import Controller
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.vllm.registry import register_to_vllm
from torchtitan_recipes.rl.model_configs import build_rl_model_configs
from torchtitan_recipes.tests.rl.alphabet_sort import rl_grpo_qwen3_moe_debug_varlen
from vllm.config import CUDAGraphMode

from tests.rl.unit_tests.gpu.test_bitwise_parity import (
    _sync_trainer_weights_to_vllm,
    build_inference_engine,
)
from tests.rl.unit_tests.gpu.test_generator_dist_moe_mxfp8 import (
    _clear_cached_model_class,
    _generate,
    _make_prompt_tokens,
    _state_dict_with_random_experts,
)


def _nvfp4_generator_config(interleaved: bool) -> Controller.Config:
    """Build a small Mega generator without a pretrained checkpoint."""
    config = rl_grpo_qwen3_moe_debug_varlen()
    parallelism = InferenceParallelismConfig(
        data_parallel_degree=1, tensor_parallel_degree=1, expert_parallel_degree=1
    )
    _, model = build_rl_model_configs(
        build_model_config,
        "debugmodel_moe",
        seq_len=config.generator.model.max_context_length,
        attn_backend="varlen",
        trainer_parallelism=config.trainer.parallelism,
        generator_parallelism=parallelism,
    )
    model.local_compile.regions = []
    config.generator.model = model
    config.generator.parallelism = parallelism
    config.generator.gpu_memory_limit = 0.1
    config.generator.engine.cuda_graph.mode = "FULL"
    config.generator.dist_moe_runtime = DistMoeRuntime.Config(inference=True)
    config.generator = apply_transforms(
        config.generator,
        [
            DistMoeTransform(
                expert_precision="nvfp4_fwd_bf16_bwd",
                block_scaled_config=dist_moe.BlockScaledConfig(
                    format=dist_moe.BlockScaledFormat.NVFP4,
                    pipeline="mega",
                    use_four_over_six=True,
                ),
                nvfp4_interleaved_inference_weights=interleaved,
            )
        ],
    )
    return config


def _operand_tensors(experts) -> list[tuple[torch.Tensor, ...]]:
    """Return every independent NVFP4 allocation retained by FSDP."""
    return [
        (
            weight.operands.qdata,
            weight.operands.fprop_scale,
            weight.operands.global_scale,
            weight.operands.global_scale_inv,
        )
        for module in experts.values()
        for weight in (module.w13.weight, module.w2.weight)
    ]


@pytest.fixture(scope="module", autouse=True)
def _generator_process_group():
    """Keep one process group alive across both generator layout cases."""
    if dist.is_initialized():
        yield
        return
    with tempfile.TemporaryDirectory(prefix="rl_generator_nvfp4_") as dump_folder:
        dist_utils.init_distributed(CommConfig(), base_folder=dump_folder)
        try:
            yield
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="NVFP4 Mega requires Blackwell",
)
@pytest.mark.parametrize("interleaved", [False, True])
def test_nvfp4_mega_generator_replays_updated_weights(interleaved: bool) -> None:
    """Both layouts survive FULL CUDA graphs and trainer-to-generator reloads."""
    world_size = (
        dist.get_world_size()
        if dist.is_initialized()
        else int(os.environ.get("WORLD_SIZE", "1"))
    )
    if world_size != 1:
        pytest.skip("requires exactly one GPU")
    config = _nvfp4_generator_config(interleaved)
    engine = None
    try:
        _clear_cached_model_class()
        register_to_vllm(
            config.generator.model,
            parallelism=config.generator.parallelism,
            checkpointer_config=None,
            dist_moe_runtime=config.generator.dist_moe_runtime,
        )
        engine = build_inference_engine(config)
        assert (
            engine.vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL
        )
        assert not engine.vllm_config.model_config.enforce_eager
        wrapper = engine.model_executor.driver_worker.get_model()
        with torch.device("cpu"), torch.no_grad():
            reference_model = config.generator.model.build()
            reference_model.init_states()
        buffer_names = {name for name, _ in reference_model.named_buffers()}
        reference_state = {
            **dict(reference_model.named_buffers()),
            **reference_model.state_dict(),
        }
        initial_state = {}
        for name in wrapper._prefetched_model_state_dict:
            value = reference_state[name]
            if isinstance(value, _ShardedFSDPTensor):
                value = value.__get_tensor_shard__(None)
            initial_state[name] = (
                value.detach()
                if name in buffer_names
                else value.detach().to(engine.model_config.dtype)
            )
        _sync_trainer_weights_to_vllm(
            SimpleNamespace(
                state_dict=lambda: initial_state,
                named_buffers=reference_model.named_buffers,
            ),
            engine,
        )
        experts = {
            name: module
            for name, module in wrapper.model.named_modules()
            if isinstance(module, NVFP4FwdBF16BwdDistMoeRoutedExperts)
        }
        assert experts
        for module in experts.values():
            assert module.interleaved_inference_weights is interleaved
            assert module.block_scaled_config.pipeline == "mega"
            assert module.block_scaled_config.use_four_over_six
            for weight in (module.w13.weight, module.w2.weight):
                assert isinstance(weight, _UnshardedFSDPTensor)
            w13, w2 = module._weight_operands()
            assert w13._interleaved_fc13 is interleaved
            assert not w2._interleaved_fc13
        tensors = _operand_tensors(experts)
        pointers = [tuple(t.data_ptr() for t in group) for group in tensors]
        states = [
            _state_dict_with_random_experts(wrapper, experts, seed=seed)
            for seed in [0, 1]
        ]
        prompts = _make_prompt_tokens(2, 32, engine.get_tokenizer())
        results = []
        contents = None
        for index, state in enumerate([states[0], states[1], states[0]]):
            _sync_trainer_weights_to_vllm(
                SimpleNamespace(
                    state_dict=lambda: state,
                    named_buffers=wrapper.model.named_buffers,
                ),
                engine,
            )
            current = _operand_tensors(experts)
            for group, original, ptrs in zip(current, tensors, pointers, strict=True):
                assert all(a is b for a, b in zip(group, original, strict=True))
                assert tuple(t.data_ptr() for t in group) == ptrs
            if index == 0:
                contents = [group[0].view(torch.uint8).clone() for group in current]
            elif index == 1:
                assert all(
                    not torch.equal(group[0].view(torch.uint8), old)
                    for group, old in zip(current, contents, strict=True)
                )
            results.append(_generate(engine, prompts, f"nvfp4_reload_{index}"))
        assert results[0] != results[1]
        assert results[0] == results[2]
    finally:
        if engine is not None:
            renderer = getattr(engine, "renderer", None)
            if renderer is not None:
                renderer.shutdown()
            del engine
        _clear_cached_model_class()
        gc.collect()
        torch.cuda.empty_cache()
