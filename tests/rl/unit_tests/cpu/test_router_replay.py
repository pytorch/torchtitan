# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise the shipped vLLM capture/storage/output API on CPU, not a fake capturer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.config_utils import make_router_config
from torchtitan.models.qwen3 import build_model_config
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.generator.vllm import engine
from torchtitan.rl.generator.vllm.model_wrapper import VLLMModelWrapper
from torchtitan.rl.generator.vllm.registry import model_config_to_hf_config_dict
from torchtitan.rl.generator.vllm.worker import TorchTitanGPUModelRunner
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)
from torchtitan.rl.trainer.batcher import Batcher
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder
from vllm.model_executor.layers.fused_moe import routed_experts_capturer as sdk
from vllm.sampling_params import RequestOutputKind
from vllm.transformers_utils.config import PretrainedConfig
from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)
from vllm.v1.engine import FinishReason
from vllm.v1.engine.output_processor import RequestState
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.worker import gpu_model_runner


def _capture_config(num_layers=2, num_experts=4, top_k=2, dp_rank=0):
    hf = PretrainedConfig(
        model_type="torchtitan",
        num_hidden_layers=num_layers,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
    )
    arch = ModelArchConfigConvertorBase(hf, hf)
    model = SimpleNamespace(
        hf_text_config=hf,
        get_total_num_hidden_layers=arch.get_num_hidden_layers,
        get_num_experts=arch.get_num_experts,
        get_num_experts_per_tok=arch.get_num_experts_per_token,
    )
    return SimpleNamespace(
        model_config=model,
        parallel_config=SimpleNamespace(
            data_parallel_rank=dp_rank, tensor_parallel_size=1
        ),
    )


def _kv_config():
    return KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["0"],
                kv_cache_spec=FullAttentionSpec(
                    block_size=2, num_kv_heads=1, head_size=4, dtype=torch.bfloat16
                ),
            )
        ],
    )


def _wrapper(num_layers=2):
    wrapper = VLLMModelWrapper.__new__(VLLMModelWrapper)
    nn.Module.__init__(wrapper)
    wrapper.model = nn.Module()
    wrapper.model.layers = nn.ModuleDict()
    wrapper.parallelism_context = SimpleNamespace(ep_enabled=True, tp_enabled=False)
    for layer in range(num_layers):
        router = make_router_config(
            dim=4,
            num_experts=4,
            score_func=Sigmoid.Config(),
            top_k=2,
            gate_param_init={"weight": nn.init.normal_},
        ).build()
        router.init_states()
        wrapper.model.layers[str(layer)] = router
    wrapper._expose_routed_experts_to_vllm()
    return wrapper


def test_shipped_v1_binds_before_capture_and_returns_only_valid_rows(monkeypatch):
    monkeypatch.setattr(sdk, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(gpu_model_runner, "PIN_MEMORY", False)
    # DP4/TP1/EP4: routing is local, even when all replicas use a padded graph size.
    monkeypatch.setattr(
        sdk,
        "get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(
                num_tokens_across_dp_cpu=torch.tensor([8, 8, 8, 8])
            )
        ),
    )
    runner = TorchTitanGPUModelRunner.__new__(TorchTitanGPUModelRunner)
    runner.device = torch.device("cpu")
    runner.vllm_config = _capture_config(dp_rank=1)
    runner.model_config = SimpleNamespace(enable_return_routed_experts=True)
    runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=8)
    runner.kv_cache_config = _kv_config()
    runner.model = _wrapper()
    # Actual inherited V1 initialization binds the structural capture protocol.
    runner.init_routed_experts_capturer()
    pointer = runner.routed_experts_capturer.device_buffer.data_ptr()
    expected = []
    for router in runner.model.model.layers.values():
        _, ids, _ = router(torch.randn(8, 4))
        expected.append(ids[:3])
    runner.routed_experts_slot_mapping_device[:3].copy_(torch.tensor([4, 5, 8]))
    snapshot = runner.get_routed_experts(3)
    assert snapshot.routing_data.shape == (3, 2, 2)
    assert torch.equal(snapshot.routing_data, torch.stack(expected, dim=1).int())
    assert snapshot.slot_mapping.tolist() == [4, 5, 8]
    for router in runner.model.model.layers.values():
        router(torch.randn(8, 4))
    runner.routed_experts_slot_mapping_device.fill_(0)
    assert runner.routed_experts_capturer.device_buffer.data_ptr() == pointer
    assert torch.equal(snapshot.routing_data, torch.stack(expected, dim=1).int())
    assert snapshot.slot_mapping.tolist() == [4, 5, 8]


def test_sdk_slot_cache_prefill_decode_output_and_trainer_alignment(monkeypatch):
    manager = sdk.RoutedExpertsManager(_capture_config(), _kv_config())
    # Logical p0,p1,p2,c0 occupy non-contiguous physical blocks [2,4].
    rows = np.array(
        [[[0, 1], [1, 2]], [[1, 2], [2, 3]], [[2, 3], [3, 0]], [[3, 0], [0, 1]]],
        dtype=np.int32,
    )
    manager.store_batch(rows[:2], np.array([4, 5]))
    # A prefix hit needs no new capture: its original slot rows survive.
    manager.store_batch(rows[2:3], np.array([8]))
    prompt_rows = manager.get([2, 4], 3, token_start=0)
    np.testing.assert_array_equal(prompt_rows, rows[:3])
    manager.store_batch(rows[3:], np.array([9]))
    decode_rows = manager.get([2, 4], 4, token_start=3)
    assert prompt_rows.dtype == np.uint8
    state = RequestState(
        request_id="internal",
        external_req_id="0",
        parent_req=None,
        request_index=0,
        lora_request=None,
        output_kind=RequestOutputKind.FINAL_ONLY,
        prompt=None,
        prompt_token_ids=[10, 11, 12],
        prompt_embeds=None,
        logprobs_processor=SimpleNamespace(
            logprobs=SimpleNamespace(logprobs=[-0.1, -0.2]),
            cumulative_logprob=-0.3,
            prompt_logprobs=None,
        ),
        detokenizer=SimpleNamespace(
            get_next_output_text=lambda *args: "",
            output_token_ids=[13, 14],
        ),
        max_tokens_param=2,
        arrival_time=0.0,
        queue=None,
        log_stats=False,
        stream_interval=1,
    )
    state.routed_experts_chunks.extend([prompt_rows, decode_rows])
    output = state.make_request_output([14], None, FinishReason.LENGTH, None)
    finished = engine._finished_request(output)
    np.testing.assert_array_equal(finished.routed_expert_ids, rows)
    assert finished.routed_expert_ids.shape == (3 + 2 - 1, 2, 2)
    turn = RolloutTurn(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=[10, 11, 12],
        completion_token_ids=np.array(finished.token_ids),
        completion_logprobs=np.array(finished.token_logprobs, dtype=np.float32),
        routed_expert_ids=finished.routed_expert_ids,
        min_policy_version=0,
        max_policy_version=0,
    )
    rollout = Rollout(
        group_id=0,
        rollout_id=0,
        status=RolloutStatus.COMPLETED,
        turns=[turn],
        reward=1.0,
        advantage=1.0,
    )
    [sample] = (
        TrainingSampleBuilder.Config()
        .build(replay_routed_experts=True)
        .rollout_to_training_samples(rollout)
    )
    batcher = Batcher.Config(per_sample_pad_multiple=4).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        replay_routed_experts=True,
    )
    packed = batcher._pack_training_samples([sample]).as_input_dict()
    assert packed["input"].tolist() == [10, 11, 12, 13, 0, 0, 0, 0]
    assert packed["labels"].tolist() == [11, 12, 13, 14, 0, 0, 0, 0]
    np.testing.assert_array_equal(packed["routed_expert_ids"][:4].numpy(), rows)
    assert not packed["routed_expert_ids"][4:].any()
    # Labels (13,14) carry sampled-token logprobs; routes still describe inputs (12,13).
    torch.testing.assert_close(
        packed["loss_kwargs"]["generator_logprobs"][:4],
        torch.tensor([0.0, 0.0, -0.1, -0.2]),
    )
    padding_only = batcher._pack_training_samples([])
    assert padding_only.model_kwargs["routed_expert_ids"].shape == (8, 2, 2)
    assert padding_only.padding_mask.all()
    assert not padding_only.model_kwargs["routed_expert_ids"].any()
    # Completion/turn rows are copies, not views into the reused physical slots.
    manager.store_batch(np.zeros_like(rows), np.array([4, 5, 8, 9]))
    np.testing.assert_array_equal(finished.routed_expert_ids, rows)


def test_sdk_qwen_capture_shape_uses_native_registry_metadata():
    config = build_model_config("30B-A3B", parallelism=ParallelismConfig())
    hf = PretrainedConfig(**model_config_to_hf_config_dict(config))
    arch = ModelArchConfigConvertorBase(hf, hf)
    sdk_config = _capture_config()
    sdk_config.model_config.get_total_num_hidden_layers = arch.get_num_hidden_layers
    sdk_config.model_config.get_num_experts = arch.get_num_experts
    sdk_config.model_config.get_num_experts_per_tok = arch.get_num_experts_per_token
    assert sdk._get_routed_experts_shape(sdk_config) == (48, 128, 8)


def test_sampling_forwards_route_delta_and_stays_final_only():
    params = engine._build_sampling_params(
        SamplingConfig(routed_experts_prompt_start=3)
    )
    assert params.routed_experts_prompt_start == 3
    assert params.output_kind == RequestOutputKind.FINAL_ONLY


def test_missing_v1_capture_support_fails_before_registration(monkeypatch):
    monkeypatch.setattr(gpu_model_runner.GPUModelRunner, "get_routed_experts", None)
    config = build_model_config("debugmodel_moe", parallelism=ParallelismConfig())
    with pytest.raises(ValueError, match="V1 routed-experts capture support"):
        engine.VLLMEngine._setup(
            config,
            parallelism=InferenceParallelismConfig(),
            precision=PrecisionConfig(),
            checkpointer=None,
            dist_moe_runtime=None,
            batch_invariant=False,
            model_state_dict_load_mode="cpu_prefetch",
            return_routed_experts=True,
        )


def test_enabled_replay_rejects_missing_finished_routes(monkeypatch):
    from vllm.outputs import CompletionOutput, RequestOutput

    output = RequestOutput(
        request_id="0",
        prompt=None,
        prompt_token_ids=[1],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text="",
                token_ids=[2],
                cumulative_logprob=0.0,
                logprobs=SimpleNamespace(logprobs=[0.0]),
                finish_reason="length",
            )
        ],
        finished=True,
    )
    instance = engine.VLLMEngine.__new__(engine.VLLMEngine)
    instance.config = engine.VLLMEngine.Config(return_routed_experts=True)
    instance._session_kv_holder = None
    instance._engine = SimpleNamespace(step=lambda: [output])
    with pytest.raises(ValueError, match="no routed expert IDs"):
        instance.step()
