# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests that need one GPU (the GatedDeltaNet kernels need CUDA). CI runs only `test_model.py`."""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.looped_depth.lora import SwitchableLoRA
from torchtitan.experiments.looped_depth.tests.test_model import (
    debug_model_config,
    FAMILIES,
)


def _build_bf16(config, seed: int = 0):
    """Build on meta, cast every parameter to bf16 except `preserve_dtype_params` (what FSDP's
    bf16 `param_dtype` computes with), then init on the GPU."""
    with torch.device("meta"):
        model = config.build()
    preserved = dict(model.named_preserve_dtype_params())
    for name, param in model.named_parameters():
        if name not in preserved:
            param.data = param.data.to(torch.bfloat16)
    model.to_empty(device="cuda")
    torch.manual_seed(seed)
    model.init_states()
    return model.eval()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="runs on CUDA: the debug models' attention kernels have no CPU path",
)
@pytest.mark.parametrize("family", list(FAMILIES))
def test_untrained_adapter_returns_the_base_model_output(family):
    build_model_config, _ = FAMILIES[family]
    base_config = build_model_config(
        "debugmodel", seq_len=256, parallelism=ParallelismConfig()
    )
    base = _build_bf16(base_config)
    looped = _build_bf16(debug_model_config(family=family))
    looped.load_state_dict(base.state_dict(), strict=False)
    tokens = torch.randint(0, 1000, (128,), device="cuda")
    positions = torch.arange(128, device="cuda")
    attention_metadata = base._get_attention_metadata(positions)

    with torch.no_grad():
        expected = base(tokens, positions, attention_metadata)
        for num_passes in (2, 3):
            looped.eval_num_passes = num_passes
            assert torch.equal(looped(tokens, positions, attention_metadata), expected)

        # A trained adapter changes the output.
        for param in looped.parameters():
            if param.requires_grad:
                param.normal_(std=0.02)
        assert not torch.allclose(
            looped(tokens, positions, attention_metadata), expected
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="runs on CUDA: the debug models' attention kernels have no CPU path",
)
@pytest.mark.parametrize("family", list(FAMILIES))
def test_core_lora_is_off_only_in_pass_zero_and_every_adapter_part_learns(family):
    looped = _build_bf16(debug_model_config(family=family))
    for param in looped.parameters():
        if param.requires_grad:
            torch.nn.init.normal_(param, std=0.02)
    tokens = torch.randint(0, 1000, (128,), device="cuda")
    positions = torch.arange(128, device="cuda")
    attention_metadata = looped._get_attention_metadata(positions)

    # One core projection records whether its LoRA was on, per call.
    core_lora = next(
        m for m in looped.layers["2"].modules() if isinstance(m, SwitchableLoRA)
    )
    lora_enabled_per_call = []
    core_lora.register_forward_pre_hook(
        lambda module, _: lora_enabled_per_call.append(module.lora_enabled)
    )

    looped.eval_num_passes = 3
    looped(tokens, positions, attention_metadata).float().square().mean().backward()

    assert lora_enabled_per_call == [False, True, True]
    for fqn, param in looped.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and param.grad.abs().sum() > 0, fqn
        else:
            assert param.grad is None, fqn
