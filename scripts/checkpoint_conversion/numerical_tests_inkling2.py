#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compare BF16 debug decoders with same-weight eager Transformers 5.25.0.

CPU uses the dense eager reference for both logits and gradients. Use
--device cuda to check compiled FlexAttention against HF on the same GPU.
"""

from __future__ import annotations

import argparse
import json
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch.nn.attention.flex_attention import BlockMask, create_mask
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.inkling2 import build_model_config, MODEL_FLAVORS
from torchtitan.tools.utils import set_default_dtype

if TYPE_CHECKING:
    from transformers import PreTrainedConfig


def eager_relative_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    attention_metadata: BlockMask,
    *,
    kernel_options: dict,
) -> torch.Tensor:
    """Dense test oracle: softmax over the keys and one extra zero-value sink."""
    remat.recompute_needs_tensor(sinks)
    bias = r @ rel_proj
    tokens, heads, width = q.shape
    groups = heads // k.size(1)
    k = k.transpose(0, 1).repeat_interleave(groups, 0)
    v = v.transpose(0, 1).repeat_interleave(groups, 0)
    scores = (q.transpose(0, 1) @ k.transpose(1, 2)) * width**-0.5
    indices = torch.arange(tokens, device=q.device)
    lag = indices[:, None] - indices
    extent = bias.size(-1)
    relative_bias = bias.transpose(0, 1).gather(
        2, lag.clamp(0, extent - 1).expand_as(scores)
    )
    visible = create_mask(
        attention_metadata.mask_mod, 1, 1, tokens, tokens, device=q.device
    )[0]
    scores = (scores + relative_bias.masked_fill(lag >= extent, 0)).masked_fill(
        ~visible, -torch.inf
    )
    logits = torch.cat((scores, sinks.T.unsqueeze(-1)), dim=-1)
    probs = logits.float().softmax(-1)[..., :-1].to(q.dtype)
    return (probs @ v).transpose(0, 1)


def use_eager_reference_attention() -> AbstractContextManager:
    # Public FlexAttention rejects CPU tensors requiring gradients.
    return patch(
        "torchtitan.models.inkling2.attention.relative_attention",
        eager_relative_attention,
    )


def hf_config(flavor: str) -> PreTrainedConfig:
    """Match the native flavor's dimensions; use Hugging Face's text decoder."""
    from transformers import AutoConfig

    shape = MODEL_FLAVORS[flavor]
    loop = shape.loop
    return AutoConfig.for_model(
        "inkling2_loop_text" if loop else "inkling2_text",
        hidden_size=shape.dim,
        moe_intermediate_size=shape.expert_hidden_dim,
        n_routed_experts=shape.num_experts,
        num_experts_per_tok=shape.top_k,
        num_attention_heads=shape.num_heads,
        num_key_value_heads=shape.num_kv_heads,
        head_dim=shape.head_dim,
        swa_num_attention_heads=shape.num_heads,
        swa_num_key_value_heads=shape.num_kv_heads,
        swa_head_dim=shape.head_dim,
        sliding_window_size=shape.sliding_window,
        rel_extent=shape.rel_extent,
        d_rel=shape.d_rel,
        log_scaling_n_floor=shape.log_scaling_n_floor,
        n_layers_per_attn_res_block=shape.block_size,
        num_hidden_layers=shape.num_layers,
        layer_types=[
            "hybrid" if (i + 1) % shape.full_attention_every == 0 else "hybrid_sliding"
            for i in range(shape.num_layers)
        ],
        vocab_size=shape.vocab_size,
        unpadded_vocab_size=shape.output_vocab_size,
        eos_token_id=2003,
        **(
            dict(
                loop_layer_index_start=loop.start,
                loop_layer_index_end=loop.end,
                loop_num_passes=loop.passes,
                loop_gate_rank=shape.loop_gate_rank,
            )
            if loop
            else {}
        ),
    )


def check_decoder_parity(
    flavor: str, *, device: str = "cpu"
) -> dict[str, float | int | str]:
    from transformers import AutoModelForCausalLM

    config = build_model_config(flavor, parallelism=ParallelismConfig())
    torch.manual_seed(42)
    reference = AutoModelForCausalLM.from_config(
        hf_config(flavor),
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
        if flavor == "debug-small":
            # Small tests the shared softcap; 16x Mini's ~0.002 BF16 noise exceeds 2*eps.
            reference.lm_head.weight.mul_(16)

    with set_default_dtype(torch.bfloat16):
        model = config.build()
    adapter = model.state_dict_adapter_cls(config, None)
    model.load_state_dict(adapter.from_hf(reference.state_dict()), strict=True)

    reference.to(device)
    model.to(device)
    if device == "cpu":
        attention = "eager test reference (CPU)"
        attention_context = use_eager_reference_attention
    else:
        attention = "compiled FlexAttention (GPU)"
        attention_context = nullcontext
    positions = torch.arange(13, device=device)
    metadata = model._get_attention_metadata(positions)
    tokens = 1 + 23 * positions
    labels = tokens.roll(-1)
    expected = reference(tokens[None]).logits[0]
    with attention_context():
        actual = model(tokens, positions=positions, attention_metadata=metadata)
    eps = torch.finfo(torch.bfloat16).eps
    logit_diff = actual.detach().float() - expected.detach().float()
    relative_l2 = (logit_diff.norm() / expected.detach().float().norm()).item()
    top1_matches = (actual.argmax(-1) == expected.argmax(-1)).sum().item()
    if device == "cpu":
        torch.testing.assert_close(actual, expected, rtol=2 * eps, atol=2 * eps)
        # Grouped expert GEMMs round BF16 gradient reductions differently from HF.
        grad_rtol = 4 * eps
    else:
        # Flex rounds unnormalized exponentials to BF16 before PV and applies the
        # sink afterwards; HF rounds normalized sink-inclusive probabilities.
        # GB200 logit rel-L2: 0.72% (debug-Small), 0.84% (debug-Mini).
        assert relative_l2 <= 0.016, f"Logit relative L2 error: {relative_l2:.2%}"
        assert top1_matches == tokens.numel(), f"Top-1: {top1_matches}/{tokens.numel()}"
        # Flex softmax rounding also propagates into the decoder gradients.
        # Three cold GB200 autotunes peaked at 2.90%; leave room for other reductions.
        grad_rtol = 8 * eps  # 6.25%
    F.cross_entropy(actual, labels).backward()
    F.cross_entropy(expected, labels).backward()
    grads = adapter.to_hf({name: p.grad for name, p in model.named_parameters()})
    max_relative_l2 = 0.0
    for name, parameter in reference.named_parameters():
        ref = parameter.grad.float()
        delta = (grads[name].float() - ref).norm().item()
        norm = ref.norm().item()
        assert delta <= grad_rtol * norm, (
            f"{name}: gradient L2 error {delta:g} exceeds {grad_rtol:.2%} "
            f"of HF norm {norm:g}"
        )
        if norm:
            max_relative_l2 = max(max_relative_l2, delta / norm)

    model._skip_lm_head = True
    with torch.no_grad(), attention_context():
        hidden = model(tokens, positions=positions, attention_metadata=metadata)
        chunked = torch.cat([model.lm_head(chunk) for chunk in hidden.chunk(3)])
        torch.testing.assert_close(chunked, actual.detach(), rtol=eps, atol=eps)
    return {
        "attention": attention,
        "logits": actual.numel(),
        "max_absolute_logit_diff": logit_diff.abs().max().item(),
        "relative_l2_logit_diff": relative_l2,
        "top1_matches": top1_matches,
        "positions": tokens.numel(),
        "parameter_gradients": len(grads),
        "max_relative_l2_gradient_diff": max_relative_l2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flavor", choices=("debug-small", "debug-mini"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    for flavor in (args.flavor,) if args.flavor else ("debug-small", "debug-mini"):
        result = check_decoder_parity(flavor, device=args.device)
        print(json.dumps({"flavor": flavor, **result}))
