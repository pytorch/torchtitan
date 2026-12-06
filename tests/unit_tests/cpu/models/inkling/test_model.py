# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.inkling import build_model_config
from torchtitan.models.inkling.flavors import MODEL_FLAVORS
from torchtitan.tools.utils import set_default_dtype

from tests.unit_tests.cpu.models.inkling.hf_reference import hf_config


@pytest.mark.parametrize(
    ("flavor", "block_size"),
    [
        pytest.param("debug-small", 1, id="debug-small"),
        pytest.param("debug-mini", 1, id="debug-mini"),
        pytest.param("debug-mini", 2, id="mini-multi-layer-blocks"),
    ],
)
def test_pretrained_decoder_logits_and_parameter_gradients(
    flavor: str, block_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference_config = hf_config(flavor, block_size=block_size)
    from transformers import AutoModelForCausalLM

    torch.manual_seed(42)
    reference = AutoModelForCausalLM.from_config(
        reference_config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="eager",
    )
    reference.config.use_cache = False
    with torch.no_grad():
        # Default zero queries make the block residuals uniform.
        for name, parameter in reference.named_parameters():
            if name.endswith(".query"):
                parameter.normal_(std=0.07)
        if block_size == 1:
            # Amplify logits to exercise softcapping on each default debug flavor.
            reference.lm_head.weight.mul_(16)

    if block_size > 1:
        shape = MODEL_FLAVORS[flavor]
        assert shape.loop is not None
        flavor = "debug-mini-multi-layer-blocks"
        # Two core blocks give each pass message a completed and a partial block.
        monkeypatch.setitem(
            MODEL_FLAVORS,
            flavor,
            replace(
                shape,
                num_layers=4 * block_size,
                block_size=block_size,
                loop=replace(shape.loop, start=block_size, end=3 * block_size),
            ),
        )
    config = build_model_config(flavor, parallelism=ParallelismConfig())
    with set_default_dtype(torch.bfloat16):
        model = config.build()
    adapter = model.state_dict_adapter_cls(config, None)
    model.load_state_dict(adapter.from_hf(reference.state_dict()), strict=True)

    tokens = 1 + 23 * torch.arange(13)
    labels = tokens.roll(-1)
    expected = reference(tokens[None]).logits[0]
    actual = model(tokens)
    eps = torch.finfo(torch.bfloat16).eps
    torch.testing.assert_close(actual, expected, rtol=2 * eps, atol=2 * eps)
    F.cross_entropy(actual, labels).backward()
    F.cross_entropy(expected, labels).backward()
    grads = adapter.to_hf({name: p.grad for name, p in model.named_parameters()})
    # Grouped and separate BF16 expert GEMMs round their gradient reductions
    # differently. Compare every parameter, including tied recurrent weights.
    for name, param in reference.named_parameters():
        ref = param.grad.float()
        delta = grads[name].float() - ref
        assert delta.norm() <= 4 * eps * ref.norm(), name

    model._skip_lm_head = True
    with torch.no_grad():
        chunked = torch.cat([model.lm_head(chunk) for chunk in model(tokens).chunk(3)])
        torch.testing.assert_close(chunked, actual.detach(), rtol=eps, atol=eps)


def test_default_activation_remat_preserves_parameter_gradients():
    torch.manual_seed(42)
    config = build_model_config("debug-mini", parallelism=ParallelismConfig())
    with set_default_dtype(torch.bfloat16):
        model = config.build()
    model.init_states()
    checkpointed = copy.deepcopy(model)
    DefaultActivationRematConfig().apply(checkpointed)
    tokens = torch.arange(13)
    for decoder in (model, checkpointed):
        F.cross_entropy(decoder(tokens), tokens.roll(-1)).backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(
            checkpointed.get_parameter(name).grad, param.grad, rtol=0, atol=0, msg=name
        )


def test_recurrent_compute_increases_without_duplicating_parameters():
    config = build_model_config("debug-mini", parallelism=ParallelismConfig())
    inputs = {
        "positions": torch.arange(12),
        "padding_mask": torch.zeros(12, dtype=torch.bool),
    }
    with torch.device("meta"):
        model = config.build()
    total = config.get_parameter_counts(model)
    before = config.build_flops_estimator(model, seq_len=12)(inputs)
    extra_pass = replace(
        config, loop=replace(config.loop, passes=config.loop.passes + 1)
    )
    with torch.device("meta"):
        repeated = extra_pass.build()
    assert extra_pass.get_parameter_counts(repeated) == total
    after = extra_pass.build_flops_estimator(repeated, seq_len=12)(inputs)

    # Both core blocks, including all four gates and their own query slices,
    # are revisited. Only the selected experts are active on each token.
    active = model.message_query.numel()
    for i in range(config.loop.start, config.loop.end):
        layer = model.layers[str(i)]
        active += sum(p.numel() for p in layer.parameters())
        experts = layer.feed_forward.routed_experts
        router = layer.feed_forward.router
        active -= (
            sum(p.numel() for p in experts.parameters())
            * (router.num_experts - router.top_k)
            // router.num_experts
        )
    num_keys = sum(min(i, 4) + i for i in range(1, 13))  # one sliding + one full layer
    assert after - before == 6 * (12 * active + num_keys * 4 * (16 + 16))
