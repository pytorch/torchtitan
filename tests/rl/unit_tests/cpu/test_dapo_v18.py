# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Precision selection, native weights and context lifetime for DAPO v18."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

pytest.importorskip("dist_moe")

from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.config_utils import make_routed_experts_config
from torchtitan.models.common.dist_moe import (
    DistMoeRoutedExperts,
    DistMoeRuntime,
    NVFP4FwdBF16BwdDistMoeRoutedExperts,
)
from torchtitan.rl.actors.monarch.provisioning import (
    compute_generator_world_size,
    compute_trainer_world_size,
)
from torchtitan_recipes.rl.dapo_math import (
    rl_dapo_qwen3_30b_a3b_math_8k_nvfp4_fwd_bf16_bwd_last8_bf16_four_over_six_v18 as mixed_recipe,
    rl_dapo_qwen3_30b_a3b_math_8k_v18 as bf16_recipe,
)
from torchtitan_recipes.rl.qwen3_mixed_dist_moe import MixedQwen3DistMoeRuntime


def test_v18_changes_only_first_forty_experts_and_runtime() -> None:
    base = bf16_recipe()
    snapshots = [
        (
            role.parallelism,
            [block.attention for block in role.model.layers],
            [block.feed_forward.routed_experts for block in role.model.layers],
        )
        for role in (base.trainer, base.generator)
    ]
    with patch(
        "torchtitan_recipes.rl.dapo_math.rl_dapo_qwen3_30b_a3b_math_8k_v18",
        return_value=base,
    ):
        mixed = mixed_recipe()
    for (parallelism, attention, original), role in zip(
        snapshots, (mixed.trainer, mixed.generator), strict=True
    ):
        inference = role is mixed.generator
        experts = [
            entry[1] for entry in role.model.traverse(DistMoeRoutedExperts.Config)
        ]
        assert len(experts) == 48
        for index, expert in enumerate(experts):
            assert expert.w13 is original[index].w13
            assert expert.w2 is original[index].w2
            if index < 40:
                assert type(expert) is NVFP4FwdBF16BwdDistMoeRoutedExperts.Config
                assert expert.block_scaled_config.use_four_over_six
                assert expert.block_scaled_config.pipeline == (
                    "mega" if inference else "staged"
                )
                assert expert.interleaved_inference_weights is inference
            else:
                assert expert is original[index]
                assert type(expert) is DistMoeRoutedExperts.Config
        assert all(
            block.attention is old
            for block, old in zip(role.model.layers, attention, strict=True)
        )
        assert role.parallelism is parallelism
        assert isinstance(role.dist_moe_runtime, MixedQwen3DistMoeRuntime.Config)
        assert role.dist_moe_runtime.inference is inference
    assert compute_trainer_world_size(mixed.trainer.parallelism) == 4
    assert compute_generator_world_size(mixed.generator.parallelism) == 4
    assert mixed.num_generators == 1
    assert mixed.async_loop.num_training_steps == 50
    assert mixed.async_loop.validation.steps == 30
    assert mixed.async_loop.num_prompts_per_train_step == 32
    assert mixed.async_loop.num_samples_per_prompt == 16
    assert mixed.async_loop.target_offpolicy_steps == 4
    assert mixed.trainer.checkpointer.keep_latest_k == 2
    assert mixed.trainer.checkpointer.interval == 100
    assert not mixed.trainer.checkpointer.last_save_model_only
    assert mixed.hf_assets_path.endswith("Qwen3-30B-A3B-Base")
    assert mixed.generator.sampling.max_tokens == 8192


def _expert(precision: str) -> DistMoeRoutedExperts:
    source = make_routed_experts_config(
        dim=256,
        hidden_dim=256,
        num_experts=4,
        top_k=2,
        enable_ep=False,
        param_init={
            "w1_EFD": torch.nn.init.zeros_,
            "w2_EDF": torch.nn.init.zeros_,
            "w3_EFD": torch.nn.init.zeros_,
        },
    )
    return DistMoeTransform(expert_precision=precision).transform(source).build()


def test_bf16_state_dict_loads_without_changing_nvfp4_weight_policy() -> None:
    bf16 = _expert("bf16")
    nvfp4 = _expert("nvfp4_fwd_bf16_bwd")
    with torch.no_grad():
        bf16.w13.weight.fill_(0.5)
        bf16.w2.weight.fill_(-0.25)
    nvfp4.load_state_dict(bf16.state_dict())
    assert list(nvfp4.state_dict()) == list(bf16.state_dict())
    for name, weight in nvfp4.named_parameters():
        assert weight.use_four_over_six is False
        assert weight.interleaved_inference_weights is False
        torch.testing.assert_close(
            weight._tensor, bf16.state_dict()[name], rtol=0, atol=0
        )


def test_mixed_runtime_owns_disjoint_groups_and_closes_both() -> None:
    nvfp4 = _expert("nvfp4_fwd_bf16_bwd")
    bf16 = _expert("bf16")
    parts = torch.nn.ModuleList([nvfp4, bf16])
    before = {name: id(parameter) for name, parameter in parts.named_parameters()}
    nv_runtime, bf_runtime = Mock(), Mock()
    with patch.object(
        DistMoeRuntime.Config, "build", side_effect=[nv_runtime, bf_runtime]
    ) as build:
        runtime = MixedQwen3DistMoeRuntime(
            config=MixedQwen3DistMoeRuntime.Config(inference=True),
            model_parts=[parts],
            parallelism_context=SimpleNamespace(pp_enabled=False),
            device=torch.device("cpu"),
            num_tokens_per_microbatch_per_dp_rank=16,
            pp_schedule=None,
        )
    assert list(build.call_args_list[0].kwargs["model_parts"][0]) == [nvfp4]
    assert list(build.call_args_list[1].kwargs["model_parts"][0]) == [bf16]
    assert before == {
        name: id(parameter) for name, parameter in parts.named_parameters()
    }
    runtime.set_num_local_input_tokens_per_call(7)
    nv_runtime.set_num_local_input_tokens_per_call.assert_called_once_with(7)
    bf_runtime.set_num_local_input_tokens_per_call.assert_called_once_with(7)
    bf_runtime.close.side_effect = RuntimeError("cleanup test")
    with pytest.raises(RuntimeError, match="cleanup test"):
        runtime.close()
    nv_runtime.close.assert_called_once()
    bf_runtime.close.assert_called_once()
    runtime.close()
    nv_runtime.close.assert_called_once()
    bf_runtime.close.assert_called_once()


def test_mixed_runtime_closes_first_context_if_second_build_fails() -> None:
    parts = torch.nn.ModuleList([_expert("nvfp4_fwd_bf16_bwd"), _expert("bf16")])
    first = Mock()
    with patch.object(
        DistMoeRuntime.Config, "build", side_effect=[first, RuntimeError("build test")]
    ):
        with pytest.raises(RuntimeError, match="build test"):
            MixedQwen3DistMoeRuntime(
                config=MixedQwen3DistMoeRuntime.Config(),
                model_parts=[parts],
                parallelism_context=SimpleNamespace(pp_enabled=False),
                device=torch.device("cpu"),
                num_tokens_per_microbatch_per_dp_rank=16,
                pp_schedule=None,
            )
    first.close.assert_called_once()


def test_mixed_runtime_rejects_pipeline_parallelism() -> None:
    with pytest.raises(ValueError, match="does not support PP"):
        MixedQwen3DistMoeRuntime.Config().build(
            model_parts=[],
            parallelism_context=SimpleNamespace(pp_enabled=True),
            device=torch.device("cpu"),
            num_tokens_per_microbatch_per_dp_rank=16,
            pp_schedule=None,
        )
