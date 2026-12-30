#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check Inkling 2 against same-weight eager Transformers 5.25.0.

CI's Transformers predates Inkling 2, so these checks run offline:

- decoder: BF16 logits and every parameter gradient of the Small and Mini debug
  decoders, and of Mini with a third recurrent pass. CPU uses the dense eager
  attention and PyTorch short convolution references; --device cuda uses
  compiled FlexAttention and Attention Gym's short convolution kernel.
- attention: one sliding and one full FP32 attention layer on packed
  documents vs HF on each document, with all gradients (CPU).
- checkpoint: HF import/export of every tensor, and conversion of a synthetic
  checkpoint in the published NVFP4/MXFP8 format into one the unmodified HF
  CausalLM loads (CPU).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.nn.attention.flex_attention import BlockMask, create_mask
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import create_varlen_metadata_for_document
from torchtitan.models.inkling2 import attention, build_model_config, MODEL_FLAVORS
from torchtitan.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter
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


def use_reference_short_convolution() -> AbstractContextManager:
    # Attention Gym's fused short convolution requires CUDA tensors.
    return patch(
        "torchtitan.models.inkling2.attention.causal_conv1d",
        partial(attention.causal_conv1d, impl="reference"),
    )


@contextmanager
def use_cpu_references() -> Iterator[None]:
    with use_eager_reference_attention(), use_reference_short_convolution():
        yield


def _hf_config(flavor: str) -> PreTrainedConfig:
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
                loop_gate_rank=shape.message_gate_rank,
            )
            if loop
            else {}
        ),
    )


def _check_decoder_parity(flavor: str, *, device: str) -> dict[str, float | int | str]:
    from transformers import AutoModelForCausalLM

    config = build_model_config(flavor, parallelism=ParallelismConfig())
    torch.manual_seed(42)
    reference = AutoModelForCausalLM.from_config(
        _hf_config(flavor),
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
        attention_context = use_cpu_references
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
        # Flex softmax rounding also propagates into the decoder gradients; leave
        # room for autotune choices and other reductions.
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


def _check_packed_attention_parity(*, full: bool) -> dict[str, float | str]:
    """Check uncompiled Flex and eager forwards, and test-only eager backward, vs HF."""
    from transformers.models.inkling2 import modeling_inkling2 as hf

    torch.manual_seed(17)
    model_config = build_model_config("debug-small", parallelism=ParallelismConfig())
    layer_id, layer = next(
        (i, layer)
        for i, layer in enumerate(model_config.layers)
        if layer.attention.inner_attention.is_full_attention == full
    )
    # Exercise clipping and logarithmic position scaling at a tractable doc length.
    c = replace(
        layer.attention,
        qk_l2_clip_threshold=1.0,
        rel_l2_clip_threshold=1.0,
        log_scaling_n_floor=2,
    )
    native = c.build()
    width = c.wq.in_features
    ref_config = hf.Inkling2TextConfig(
        hidden_size=width,
        num_hidden_layers=1,
        layer_types=["hybrid" if full else "hybrid_sliding"],
        num_attention_heads=c.n_heads,
        swa_num_attention_heads=c.n_heads,
        num_key_value_heads=c.n_kv_heads,
        swa_num_key_value_heads=c.n_kv_heads,
        head_dim=c.head_dim,
        swa_head_dim=c.head_dim,
        d_rel=c.d_rel,
        rel_extent=c.rel_extent,
        sliding_window_size=c.rel_extent,
        qk_l2_clip_threshold=c.qk_l2_clip_threshold,
        rel_l2_clip_threshold=c.rel_l2_clip_threshold,
        log_scaling_n_floor=c.log_scaling_n_floor,
        conv_kernel_size=c.conv_kernel_size,
    )
    ref_config._attn_implementation = "eager"
    reference = (hf.Inkling2FullAttention if full else hf.Inkling2SlidingAttention)(
        ref_config, layer_idx=0
    )
    with torch.no_grad():
        for p in reference.parameters():
            p.normal_(std=0.3)
    adapter = Inkling2StateDictAdapter(model_config, hf_assets_path=None)
    hf_prefix = f"model.layers.{layer_id}.self_attn."
    native_prefix = f"layers.{layer_id}.attention."

    def native_keys(tensors):
        translated = adapter.from_hf({hf_prefix + key: t for key, t in tensors})
        return {key.removeprefix(native_prefix): t for key, t in translated.items()}

    native.load_state_dict(native_keys(reference.named_parameters()))
    lengths = (c.rel_extent + 3, 1, c.conv_kernel_size - 1)
    positions = torch.cat([torch.arange(length) for length in lengths])
    inputs = [torch.randn(sum(lengths), width, requires_grad=True) for _ in range(3)]
    ref_inputs = [t.detach().clone().requires_grad_() for t in inputs]
    metadata = c.inner_attention.build_attention_metadata(positions)
    cu_seqlens = create_varlen_metadata_for_document(positions).cu_seq_q
    # CPU Inductor doesn't return LSE: run public Flex without the outer compile.
    with torch.no_grad(), use_reference_short_convolution(), patch.object(
        attention,
        "_compiled_projected_flex_attention",
        attention._projected_flex_attention,
    ):
        flex_output = native(*inputs, positions, metadata, conv_cu_seqlens=cu_seqlens)
    with use_cpu_references():
        y = native(*inputs, positions, metadata, conv_cu_seqlens=cu_seqlens)
    expected = []
    for q, k, v in zip(*(t.split(lengths) for t in ref_inputs), strict=True):
        pos = torch.arange(len(q))
        distance = hf.get_relative_distance(q.unsqueeze(0), None, not full)
        mask = torch.zeros_like(distance, dtype=q.dtype)
        mask.masked_fill_(distance < 0, -torch.inf)
        if not full:
            mask.masked_fill_(distance >= c.rel_extent, -torch.inf)
        out, _ = reference(
            hidden_states=q.unsqueeze(0),
            key_hidden_states=k.unsqueeze(0),
            value_hidden_states=v.unsqueeze(0),
            attention_mask=mask,
            relative_distance=distance,
            position_ids=pos.unsqueeze(0),
        )
        expected.append(out.squeeze(0))
    expected = torch.cat(expected)
    probe = torch.randn_like(y)
    expected.backward(probe)
    y.backward(probe)
    torch.testing.assert_close(flex_output, expected.detach())
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close([x.grad for x in inputs], [x.grad for x in ref_inputs])
    torch.testing.assert_close(
        {key: p.grad for key, p in native.named_parameters()},
        native_keys((key, p.grad) for key, p in reference.named_parameters()),
    )
    return {
        "attention": "full" if full else "sliding",
        "max_absolute_flex_output_diff": (flex_output - expected).abs().max().item(),
        "max_absolute_eager_output_diff": (y - expected).abs().max().item(),
    }


def _check_hf_checkpoint_round_trip(flavor: str, directory: Path) -> dict[str, int]:
    """Load a canonical HF checkpoint and export every tensor back bitwise."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_config(
        _hf_config(flavor), dtype=torch.bfloat16
    ).state_dict()
    # Include values not representable in BF16 in every FP32 control, including
    # the router correction buffer, which is normally initialized to zero.
    for value in hf.values():
        if value.dtype == torch.float32:
            value.uniform_(-0.1, 0.1)
    save_file(hf, directory / "model.safetensors")
    config = build_model_config(flavor, parallelism=ParallelismConfig())
    with set_default_dtype(torch.bfloat16):
        model = config.build()
    adapter = model.state_dict_adapter_cls(config, None)
    dest = adapter.to_hf(model.state_dict())
    assert dest.keys() == hf.keys()
    dcp.load(
        dest, storage_reader=adapter.get_hf_storage_reader(str(directory)), no_dist=True
    )
    model.load_state_dict(adapter.from_hf(dest), strict=True)
    gate, up = model.layers["0"].feed_forward.routed_experts.w13.weight.unbind(1)
    hf_gate, hf_up = hf["model.layers.0.mlp.experts.gate_up_proj"].chunk(2, dim=1)
    torch.testing.assert_close(gate, hf_gate, rtol=0, atol=0)
    torch.testing.assert_close(up, hf_up, rtol=0, atol=0)
    torch.testing.assert_close(adapter.to_hf(model.state_dict()), hf, rtol=0, atol=0)
    return {"hf_tensors": len(hf)}


def _check_published_checkpoint_conversion(
    flavor: str, directory: Path
) -> dict[str, int]:
    """Convert published scales and interleaved rows for the unmodified HF CausalLM."""
    from scripts.checkpoint_conversion.convert_inkling2_checkpoint import (
        convert_checkpoint,
    )
    from transformers import AutoModelForCausalLM
    from transformers.core_model_loading import revert_weight_conversion

    config = _hf_config(flavor)
    raw, output = directory / "raw", directory / "text"
    config.save_pretrained(raw)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    loop = MODEL_FLAVORS[flavor].loop is not None
    if loop:
        # The public snapshot stores Q/MLP and K/V separately. Distinguish all
        # four query streams when comparing the merged HF message parameter.
        with torch.no_grad():
            query = model.model.message_input.query
            query.copy_(torch.arange(query.numel()).view_as(query))
    state = revert_weight_conversion(model, model.state_dict())
    groups = {}
    for key, value in list(state.items()):
        if ".mlp.experts." not in key:
            transform = "cast"
            dtype = str(value.dtype).removeprefix("torch.")
        elif key.endswith("w13_weight"):
            # Distinct HF gate/up rows, negative high nibble, different FP4 block scales.
            e, rows, d = value.shape
            transform, dtype = "nvfp4_nearest", "uint8"
            state[key] = torch.full((e, rows, d // 2), 0xD1, dtype=torch.uint8)
            state[key][:, 1::2].fill_(0x3E)
            scale = torch.full((e, rows, d // 16), 0.25)
            scale[..., 1::2] = 0.5
            state[key + "_scale"] = scale.to(torch.float8_e4m3fn)
            state[key + "_amax"] = torch.arange(1, e + 1, dtype=torch.float32)
            state[key + "_outer_scale_denominator"] = torch.tensor([8.0])
        else:
            transform, dtype = "mxfp8_nearest", "float8_e4m3fn"
            e, rows, d = value.shape
            state[key] = torch.full_like(value, -1.5, dtype=torch.float8_e4m3fn)
            state[key + "_scale"] = (
                torch.arange(e, dtype=torch.uint8)
                .view(e, 1, 1)
                .expand(e, rows, d // 32)
                .contiguous()
                + 126
            )
        group = groups.setdefault(
            (transform, dtype),
            {"tensors": [], "weight_transform": transform, "output_dtype": dtype},
        )
        group["tensors"].append(key)
        if transform == "nvfp4_nearest":
            group.update(
                weight_scale_format="amax_denominator", weight_block_shape=[1, 16]
            )
        elif transform == "mxfp8_nearest":
            group["weight_block_shape"] = [32, 32]
    save_file(state, raw / "model.safetensors")
    (raw / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(state, "model.safetensors")})
    )
    (raw / "hf_quant_config.json").write_text(
        json.dumps({"model": {"parameter_groups": list(groups.values())}})
    )
    convert_checkpoint(raw, output)
    trained, info = AutoModelForCausalLM.from_pretrained(
        output, output_loading_info=True, dtype=torch.bfloat16
    )
    assert not any(info.values()), info
    experts = trained.model.layers[0].mlp.experts
    gate, up = experts.gate_up_proj.chunk(2, dim=1)
    for expert in range(config.n_routed_experts):
        outer = (expert + 1) / 8
        for act, pair in [(gate, [0.5, -3]), (up, [-4, 1.5])]:
            expected = torch.tensor(pair * 8) * outer
            for block, inner in enumerate([0.25, 0.5]):
                assert torch.equal(
                    act[expert, 0, block * 16 : (block + 1) * 16],
                    (inner * expected).bfloat16(),
                )
        assert (experts.down_proj[expert] == -1.5 * 2 ** (expert - 1)).all()
    assert all(p.requires_grad for p in trained.parameters())
    if loop:
        assert torch.equal(
            trained.model.message_input.query, model.model.message_input.query
        )
    torch.testing.assert_close(
        trained.lm_head.weight, model.lm_head.weight, rtol=0, atol=0
    )

    # A broadcastable outer scale would otherwise change many experts silently.
    key = "model.llm.layers.0.mlp.experts.w13_weight_amax"
    state[key] = state[key][:1].clone()
    save_file(state, raw / "model.safetensors")
    try:
        convert_checkpoint(raw, directory / "corrupt")
    except ValueError as error:
        assert "Wrong storage shape" in str(error), error
    else:
        raise AssertionError("A broadcastable outer scale was accepted")
    assert not (directory / "corrupt").exists()
    return {"source_tensors": len(state)}


if __name__ == "__main__":
    shape = MODEL_FLAVORS["debug-mini"]
    assert shape.loop is not None
    # Pass three uses only pass two's completed core block and final partial.
    MODEL_FLAVORS["debug-mini-three-passes"] = replace(
        shape, loop=replace(shape.loop, passes=3)
    )
    _FLAVORS = ("debug-small", "debug-mini", "debug-mini-three-passes")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--flavor", choices=_FLAVORS, help="Default: all flavors.")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for the decoder check; the other checks run on CPU.",
    )
    args = parser.parse_args()
    flavors = (args.flavor,) if args.flavor else _FLAVORS
    for full in (False, True):
        result = _check_packed_attention_parity(full=full)
        print(json.dumps({"check": "attention", **result}))
    # A third pass changes execution, not the checkpoint layout.
    for flavor in (f for f in flavors if f != "debug-mini-three-passes"):
        for name, check in (
            ("checkpoint_round_trip", _check_hf_checkpoint_round_trip),
            ("published_checkpoint", _check_published_checkpoint_conversion),
        ):
            with tempfile.TemporaryDirectory() as directory:
                result = check(flavor, Path(directory))
            print(json.dumps({"check": name, "flavor": flavor, **result}))
    for flavor in flavors:
        result = _check_decoder_parity(flavor, device=args.device)
        print(json.dumps({"check": "decoder", "flavor": flavor, **result}))
