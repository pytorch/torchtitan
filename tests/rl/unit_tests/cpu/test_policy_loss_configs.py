# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check that RL recipes select the intended loss and compile configurations, and that
the controller rejects unsupported ones."""

import importlib
import json
import shutil
from pathlib import Path

import pytest

_ALPHABET = "torchtitan_recipes.rl.alphabet_sort"
_ALPHABET_TEST = "torchtitan_recipes.tests.rl.alphabet_sort"
_SEARCH = "torchtitan_recipes.rl.search_r1"

_BATCH_INVARIANT_CONFIGS = [
    (_ALPHABET_TEST, "rl_grpo_gpt_oss_debug_varlen_batch_invariant"),
    (_ALPHABET_TEST, "rl_grpo_qwen3_moe_debug_varlen_batch_invariant"),
    (_ALPHABET, "rl_grpo_qwen3_0_6b_varlen_batch_invariant"),
    (_ALPHABET, "rl_grpo_qwen3_0_6b_flex_batch_invariant"),
    (_ALPHABET, "rl_grpo_qwen3_5_9b_varlen_batch_invariant"),
    (_ALPHABET_TEST, "rl_grpo_qwen3_5_debug_varlen_batch_invariant"),
]


@pytest.mark.parametrize(
    "module_name, factory_name",
    [
        (_ALPHABET, "rl_grpo_qwen3_0_6b_varlen"),
        (_ALPHABET, "rl_grpo_qwen3_0_6b_flex"),
        (_ALPHABET_TEST, "rl_opd_qwen3_0_6b_varlen"),
        (_ALPHABET_TEST, "rl_dppo_qwen3_0_6b_varlen"),
        (_ALPHABET_TEST, "rl_cispo_qwen3_0_6b_varlen"),
        (_ALPHABET_TEST, "rl_icepop_qwen3_0_6b_varlen"),
        (_ALPHABET_TEST, "rl_cispo_score_centering_qwen3_0_6b_varlen"),
        (_ALPHABET_TEST, "rl_icepop_score_centering_qwen3_0_6b_varlen"),
        (_ALPHABET_TEST, "rl_dppo_score_centering_qwen3_0_6b_varlen"),
        (_ALPHABET_TEST, "rl_grpo_gpt_oss_debug_varlen"),
        (_ALPHABET_TEST, "rl_grpo_qwen3_5_debug_varlen"),
        (_ALPHABET, "rl_grpo_qwen3_6_27b_varlen_perf"),
        (_SEARCH, "rl_grpo_qwen3_1_7b_search_r1"),
        (_SEARCH, "rl_grpo_qwen3_8b_search_r1"),
        (_ALPHABET_TEST, "rl_grpo_gpt_oss_debug_varlen_batch_invariant"),
        (_ALPHABET_TEST, "rl_grpo_qwen3_moe_debug_varlen_batch_invariant"),
        (_ALPHABET, "rl_grpo_qwen3_0_6b_varlen_batch_invariant"),
        (_ALPHABET, "rl_grpo_qwen3_0_6b_flex_batch_invariant"),
        (_ALPHABET, "rl_grpo_qwen3_5_9b_varlen_batch_invariant"),
        (_ALPHABET_TEST, "rl_grpo_qwen3_5_debug_varlen_batch_invariant"),
    ],
    ids=lambda value: value.rsplit(".", 1)[-1],
)
def test_policy_loss_vocab_size_matches_model_and_mode(module_name, factory_name):
    pytest.importorskip("vllm")
    pytest.importorskip("renderers")
    if module_name == _SEARCH:
        pytest.importorskip("datasets")

    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.models.common.config_utils import decoder_vocab_size
    from torchtitan.rl.trainer.losses import PolicyGradientLoss

    factory = getattr(importlib.import_module(module_name), factory_name)
    config = factory()
    loss_config = config.trainer.loss
    if isinstance(loss_config, ChunkedLossWrapper.Config):
        loss_config = loss_config.loss_fn
    assert isinstance(loss_config, PolicyGradientLoss.Config)

    assert loss_config.global_vocab_size == decoder_vocab_size(config.trainer.model)


@pytest.mark.parametrize(
    "break_config, match",
    [
        (
            lambda config: setattr(
                config.async_loop.training_batch_builder.training_sample_builder,
                "drop_zero_std_reward_groups",
                True,
            ),
            "drop_zero_std_reward_groups=False",
        ),
        (
            lambda config: setattr(config.generator.sampling, "top_k", 20),
            "does not support top-k/top-p",
        ),
    ],
    ids=["drop_zero_std_reward_groups", "top_k"],
)
def test_distillation_recipe_rejects_unsupported_options(break_config, match):
    pytest.importorskip("vllm")
    pytest.importorskip("renderers")
    from torchtitan_recipes.tests.rl.alphabet_sort import rl_opd_qwen3_0_6b_varlen

    config = rl_opd_qwen3_0_6b_varlen()
    break_config(config)
    with pytest.raises(ValueError, match=match):
        config.__post_init__()


def test_controller_rejects_a_teacher_tokenizer_with_different_token_ids(tmp_path):
    """Same vocabulary size, two ids swapped: the teacher would score the wrong tokens."""
    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from torchtitan.rl.controller.controller import _check_teacher_token_ids

    student_path = Path("tests/assets/tokenizer")
    tokenizer = json.loads((student_path / "tokenizer.json").read_text())
    vocab = tokenizer["model"]["vocab"]
    first, second = sorted(vocab, key=vocab.get)[:2]
    vocab[first], vocab[second] = vocab[second], vocab[first]
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    shutil.copy(student_path / "tokenizer_config.json", tmp_path)
    with pytest.raises(ValueError, match="maps 2 tokens to different ids"):
        _check_teacher_token_ids(
            HuggingFaceTokenizer(tokenizer_path=str(student_path)),
            HuggingFaceTokenizer(tokenizer_path=str(tmp_path)),
        )


@pytest.mark.parametrize(
    "module_name, factory_name",
    _BATCH_INVARIANT_CONFIGS,
    ids=lambda value: value.rsplit(".", 1)[-1],
)
def test_batch_invariant_configs_disable_local_compile(module_name, factory_name):
    pytest.importorskip("vllm")
    pytest.importorskip("renderers")

    factory = getattr(importlib.import_module(module_name), factory_name)
    config = factory()

    assert config.trainer.model.local_compile.regions == []
    assert config.generator.model.local_compile.regions == []
