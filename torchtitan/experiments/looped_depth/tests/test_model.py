# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re

import pytest
import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.experiments.looped_depth.export import release_key, release_lora_targets
from torchtitan.experiments.looped_depth.lora import (
    get_switchable_lora_linear,
    LoopedLoRATransform,
)
from torchtitan.experiments.looped_depth.model import (
    get_looped_decoder,
    looped_config_from,
)
from torchtitan.models import llama3, qwen3_5
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.linear import Linear

# The release's checkpoint keys (`v3.1/ckpt_200.safetensors` of the Looped Qwen3.8-27B release).
_RELEASE_KEY = (
    r"workspace_entry\.(entry_[ab]|norm_[sa]\.weight|g_(state|mix)_(base|pass|rem))"
    r"|core_steps\.\d+\.mixer\.(mix_[ab]|norm\.weight|gamma(_pass|_rem)?|delta_kappa|dkappa_(pass|rem))"
    r"|(core_steps\.\d+\.layer|coda\.\d+)\.(self_attn|linear_attn|mlp)\.\w+_proj\.lora_[ab]"
)


# Debug model per decoder family, and the block each test loops.
FAMILIES = {
    "qwen3_5": (qwen3_5.build_model_config, range(2, 6)),
    "llama3": (llama3.build_model_config, range(2, 4)),
}


def debug_model_config(
    *, family: str = "qwen3_5", train_loop: bool = True
) -> Decoder.Config:
    """A debug model looped on its block, with LoRA rank 4 on the block and every layer after it.

    Example:

        qwen3_5: 8 layers, core 2-5, the release's LoRA targets on layers 2-7
        llama3:  6 layers, core 2-3, LoRA on attention.wo and feed_forward.w2 of layers 2-5
    """
    build_model_config, core = FAMILIES[family]
    base = build_model_config(
        "debugmodel", seq_len=256, parallelism=ParallelismConfig()
    )
    model = looped_config_from(base, core_start=core.start, core_end=core.stop, rank=16)
    lora_end = len(base.layers)
    if family == "qwen3_5":
        targets = release_lora_targets(model, lora_end=lora_end)
    else:
        targets = [
            f"layers.{layer_id}.{name}"
            for layer_id in range(core.start, lora_end)
            for name in ("attention.wo", "feed_forward.w2")
        ]
    return LoopedLoRATransform(
        rank=4,
        alpha=8.0,
        target_modules=targets,
        trainable_modules=["workspace_entry", "cross_pass_mixers"]
        if train_loop
        else [],
    ).transform(model)


def test_adapter_parameters_map_to_release_keys():
    config = debug_model_config()
    with torch.device("meta"):
        model = config.build()
    keys = [
        release_key(fqn, config)
        for fqn, param in model.named_parameters()
        if param.requires_grad
    ]

    assert len(set(keys)) == len(keys)
    for key in keys:
        assert re.fullmatch(_RELEASE_KEY, key), key


def test_lora_only_control_trains_only_lora():
    with torch.device("meta"):
        model = debug_model_config(train_loop=False).build()
    trainable = [fqn for fqn, param in model.named_parameters() if param.requires_grad]

    assert trainable
    assert all(".lora_" in fqn for fqn in trainable)


def test_switched_off_lora_is_the_base_projection():
    torch.manual_seed(0)
    projection = (
        get_switchable_lora_linear(Linear)
        .Config(in_features=8, out_features=6, rank=2, alpha=4.0)
        .build()
    )
    projection.init_states()
    with torch.no_grad():
        projection.lora_b.weight.normal_()
    x = torch.randn(3, 8)

    projection.lora_enabled = False
    output = projection(x)
    assert torch.equal(output, torch.nn.functional.linear(x, projection.weight))
    # The base weight is frozen, so nothing in the output can get a gradient.
    assert not output.requires_grad

    projection.lora_enabled = True
    assert not torch.allclose(
        projection(x), torch.nn.functional.linear(x, projection.weight)
    )


def _looped_qwen3_5_debug_model() -> Decoder.Config:
    base = qwen3_5.build_model_config(
        "debugmodel", seq_len=256, parallelism=ParallelismConfig()
    )
    return looped_config_from(base, core_start=2, core_end=6)


def test_plain_lora_on_the_core_raises():
    model = LoRATransform(
        rank=4, target_modules=["layers.2.feed_forward.w2"]
    ).transform(_looped_qwen3_5_debug_model())
    with torch.device("meta"), pytest.raises(ValueError, match="LoopedLoRATransform"):
        model.build()


def test_lora_on_a_prelude_layer_raises():
    model = LoopedLoRATransform(
        rank=4, target_modules=["layers.1.feed_forward.w2"]
    ).transform(_looped_qwen3_5_debug_model())
    with torch.device("meta"), pytest.raises(ValueError, match="never trains"):
        model.build()


def test_decoder_with_its_own_layer_loop_raises():
    class OwnLoopDecoder(Decoder):
        def forward_embeddings(self, *args, **kwargs):
            raise NotImplementedError

    with pytest.raises(ValueError, match="Can't loop OwnLoopDecoder"):
        get_looped_decoder(OwnLoopDecoder)


def test_moe_in_the_core_raises():
    base = qwen3_5.build_model_config(
        "debugmodel_moe", seq_len=256, parallelism=ParallelismConfig()
    )
    with pytest.raises(ValueError, match="MoE feed-forward"):
        looped_config_from(base, core_start=1, core_end=3)


def test_entry_and_mixer_start_as_identities_whose_gates_learn():
    config = debug_model_config()
    entry = config.workspace_entry.build()
    mixer = config.cross_pass_mixers[0].build()
    entry.init_states()
    mixer.init_states()
    torch.manual_seed(0)
    x_TD, previous_TD = torch.randn(2, 3, config.dim)
    rows = dict(pass_index=0, passes_remaining=0)

    entry_output_TD = entry(x_TD, previous_TD, **rows)
    mixer_output_TD = mixer(x_TD, previous_TD, **rows)
    assert torch.equal(entry_output_TD, x_TD)
    assert torch.equal(mixer_output_TD, x_TD)

    # B starts non-zero, so every gate gets a gradient at the first step.
    (entry_output_TD.square().sum() + mixer_output_TD.square().sum()).backward()
    for gate in (entry.g_state_base, entry.g_mix_base, mixer.gamma, mixer.delta_kappa):
        assert gate.grad is not None and gate.grad.abs().sum() > 0


def test_gates_read_the_row_of_the_pass_and_of_the_passes_left():
    config = debug_model_config()
    entry = config.workspace_entry.build()
    mixer = config.cross_pass_mixers[0].build()
    entry.init_states()
    mixer.init_states()
    with torch.no_grad():
        # Rows of the second extra pass (pass_index 1) and of no pass left (passes_remaining 0).
        entry.g_mix_pass[1] = mixer.gamma_pass[1] = 0.5
        entry.g_mix_rem[0] = mixer.gamma_rem[0] = 0.25
    torch.manual_seed(0)
    x_TD, previous_TD = torch.randn(2, 3, config.dim)
    entry_delta_TD = entry.entry_b(
        entry.entry_a(
            torch.cat([entry.norm_s(previous_TD), entry.norm_a(x_TD)], dim=-1)
        )
    )
    mixer_delta_TD = mixer.mix_b(mixer.mix_a(mixer.norm(previous_TD)))

    rows = dict(pass_index=1, passes_remaining=0)
    assert torch.allclose(
        entry(x_TD, previous_TD, **rows), x_TD + 0.75 * entry_delta_TD, atol=1e-6
    )
    assert torch.allclose(
        mixer(x_TD, previous_TD, **rows), x_TD + 0.75 * mixer_delta_TD, atol=1e-6
    )

    # The swapped rows are still zero.
    swapped_rows = dict(pass_index=0, passes_remaining=1)
    assert torch.equal(entry(x_TD, previous_TD, **swapped_rows), x_TD)
    assert torch.equal(mixer(x_TD, previous_TD, **swapped_rows), x_TD)


@pytest.mark.parametrize("family", list(FAMILIES))
def test_layer_loop_runs_passes_in_order_and_calls_layers_as_core_does(family):
    config = debug_model_config(family=family)
    model = config.build()
    torch.manual_seed(0)
    model.init_states()
    model.eval()
    model.eval_num_passes = 3
    # (layer name, core LoRA on, (positional count, keyword names, attention metadata)) per layer call.
    calls: list[tuple[str, bool, tuple[int, tuple[str, ...], object]]] = []

    class StubAttention(nn.Module):
        pass

    # Stub layers run on CPU (the real GatedDeltaNet kernels need CUDA).
    class RecordingLayer(nn.Module):
        def __init__(self, name: str):
            super().__init__()
            self.name = name
            self.attention = nn.Module()
            self.attention.inner_attention = StubAttention()

        def forward(self, x_TD, attention_metadata, *args, **kwargs):
            lora_on = all(lora.lora_enabled for lora in model._core_loras)
            signature = (1 + len(args), tuple(sorted(kwargs)), attention_metadata)
            calls.append((self.name, lora_on, signature))
            return x_TD + 1

    for name in list(model.layers.keys()):
        model.layers[name] = RecordingLayer(name)
    hidden_TD = torch.zeros(4, config.dim)
    attention_metadata = {StubAttention: object()}

    # How core's layer loop calls each layer today, attention metadata included.
    with torch.no_grad():
        Decoder.forward_embeddings(
            model, hidden_TD, attention_metadata=attention_metadata
        )
    core_call_signature = {name: signature for name, _, signature in calls}
    calls.clear()

    with torch.no_grad():
        logits = model.forward_embeddings(
            hidden_TD, attention_metadata=attention_metadata
        )

    layer_names = list(model.layers.keys())
    prelude = layer_names[: config.core_start]
    core = layer_names[config.core_start : config.core_end]
    coda = layer_names[config.core_end :]
    assert [(name, lora_on) for name, lora_on, _ in calls] == (
        [(name, True) for name in prelude]
        + [(name, False) for name in core]  # pass 0 runs the base layers
        + [(name, True) for name in core] * 2  # passes 1 and 2
        + [(name, True) for name in coda]
    )
    assert all(signature == core_call_signature[name] for name, _, signature in calls)
    assert logits.shape[0] == 4
