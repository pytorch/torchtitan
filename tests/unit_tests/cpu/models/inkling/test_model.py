# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.inkling import build_model_config
from torchtitan.tools.utils import set_default_dtype

from tests.unit_tests.cpu.models.inkling.hf_reference import hf_config


def test_pretrained_decoder_logits_and_parameter_gradients():
    reference_config = hf_config()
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
        # Default zero queries make the block residuals uniform; exercise
        # learned residual mixing and observable logit softcapping instead.
        for name, parameter in reference.named_parameters():
            if name.endswith(".query"):
                parameter.normal_(std=0.07)
        reference.lm_head.weight.mul_(16)
    config = build_model_config("debug-small", parallelism=ParallelismConfig())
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
    # differently. Compare every parameter, including router and expert weights.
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
    config = build_model_config("debug-small", parallelism=ParallelismConfig())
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
