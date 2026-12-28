# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verify every batch-invariant @local_compile function in an isolated subprocess.

Runs `set_batch_invariance(True)` in a subprocess so global ATen overrides,
NCCL env vars, and cuDNN flags cannot leak into or collide with peer tests.
The subprocess also sees only the batch-invariant functions that torchtitan
registers, none from other test modules.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types
import unittest
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils import _pytree as pytree

from tests.utils import local_compile_functions_declaring

_BIG_TOKENS = 2048
_SMALL_TOKENS = 16


@dataclass(frozen=True)
class BatchInvariantCase:
    """One `@local_compile(..., is_batch_invariant=True)` function and how to run it.

    Example:

        BatchInvariantCase(
            target=OffsetRMSNorm.forward,
            region="offset_rmsnorm",
            region="offset_rmsnorm",
            call=lambda forward, x_TD: forward(norm, x_TD),
            inputs_big=[x_TD],  # [2048, 4096]
        )
        # The test runs call(OffsetRMSNorm.forward, x_TD[:T]) compiled, and
        # call(OffsetRMSNorm.forward.__wrapped__, x_TD[:T]) under a static-shape compile.
    """

    target: Callable[..., Any]
    region: str
    """The region to enable in ``LocalCompileConfig``."""
    call: Callable[..., Any]
    """`call(target, *inputs)` runs one forward; it closes over modules and inputs without a T dim."""
    inputs_big: list[torch.Tensor]
    """Inputs with T as dim 0, at T=2048. Floating ones get grads; integer ones are ids or positions."""
    with_grad: bool = True
    """False for functions with only integer inputs or that only run under no_grad (generator, `*_no_grad`)."""


def _qualname(target: Callable[..., Any]) -> str:
    return f"{target.__module__}.{target.__qualname__}"


def _first_rows(
    inputs_big: list[torch.Tensor], num_tokens: int, requires_grad: bool
) -> list[torch.Tensor]:
    return [
        tensor[:num_tokens]
        .detach()
        .clone()
        .requires_grad_(requires_grad and tensor.is_floating_point())
        for tensor in inputs_big
    ]


def _output_tensors(output: Any) -> list[torch.Tensor]:
    """Flatten a region's output, nested tuples included, to its tensors."""
    return [
        leaf for leaf in pytree.tree_leaves(output) if isinstance(leaf, torch.Tensor)
    ]


def _assert_first_rows_equal(
    region: str,
    check: str,
    outputs_big: list[torch.Tensor],
    outputs_small: list[torch.Tensor],
) -> None:
    for index, (big, small) in enumerate(zip(outputs_big, outputs_small, strict=True)):
        torch.testing.assert_close(
            big[:_SMALL_TOKENS].detach(),
            small.detach(),
            atol=0,
            rtol=0,
            msg=lambda default, index=index: f"{region}: {check}, output {index}\n{default}",
        )


def _assert_region_batch_invariant(
    region: str,
    region_fn: Callable[..., Any],
    uncompiled_fn: Callable[..., Any],
    inputs_big: list[torch.Tensor],
    with_grad: bool,
) -> None:
    """Assert `region_fn` gives the same bits for the first 16 rows in every graph:
    (a) dynamic T: T=2048 vs T=16, forward, and backward when `with_grad`,
    (b) static T: T=2048 vs T=16, forward,
    (c) grad vs no_grad, and dynamic vs static.
    """
    from torchtitan.distributed.local_compile import LocalCompileConfig

    torch._dynamo.reset()
    LocalCompileConfig(regions=[region]).apply()

    # Warm up two distinct token counts so automatic dynamic shapes compile a
    # genuine dynamic-T graph before running T=2048 and T=16.
    with torch.no_grad():
        for num_tokens in (128, 512):
            region_fn(*_first_rows(inputs_big, num_tokens, requires_grad=False))
        out_nograd_big = _output_tensors(
            region_fn(*_first_rows(inputs_big, _BIG_TOKENS, requires_grad=False))
        )
        out_nograd_small = _output_tensors(
            region_fn(*_first_rows(inputs_big, _SMALL_TOKENS, requires_grad=False))
        )
    _assert_first_rows_equal(
        region, "dynamic T forward, no_grad", out_nograd_big, out_nograd_small
    )

    if with_grad:
        big_grad = _first_rows(inputs_big, _BIG_TOKENS, requires_grad=True)
        small_grad = _first_rows(inputs_big, _SMALL_TOKENS, requires_grad=True)
        out_big = _output_tensors(region_fn(*big_grad))
        out_small = _output_tensors(region_fn(*small_grad))
        _assert_first_rows_equal(region, "dynamic T forward", out_big, out_small)
        _assert_first_rows_equal(
            region,
            "grad vs no_grad",
            out_big,
            [output[:_SMALL_TOKENS] for output in out_nograd_big],
        )

        # Only the first 16 rows get a gradient, so both backwards see the same upstream rows.
        differentiable_big = [output for output in out_big if output.requires_grad]
        differentiable_small = [output for output in out_small if output.requires_grad]
        grad_outputs_small = [
            torch.randn_like(output) for output in differentiable_small
        ]
        grad_outputs_big = []
        for output, grad_output_small in zip(
            differentiable_big, grad_outputs_small, strict=True
        ):
            grad_output_big = torch.zeros_like(output)
            grad_output_big[:_SMALL_TOKENS] = grad_output_small
            grad_outputs_big.append(grad_output_big)

        # allow_unused: an input may be read only for its shape (materialize_mla_kv's query).
        grads_big = torch.autograd.grad(
            differentiable_big,
            [tensor for tensor in big_grad if tensor.requires_grad],
            grad_outputs_big,
            allow_unused=True,
        )
        grads_small = torch.autograd.grad(
            differentiable_small,
            [tensor for tensor in small_grad if tensor.requires_grad],
            grad_outputs_small,
            allow_unused=True,
        )
        used_grads = [
            (grad_big, grad_small)
            for grad_big, grad_small in zip(grads_big, grads_small, strict=True)
            if grad_big is not None or grad_small is not None
        ]
        _assert_first_rows_equal(
            region,
            "dynamic T backward",
            [grad_big for grad_big, _ in used_grads],
            [grad_small for _, grad_small in used_grads],
        )

    # Static T, as vLLM's CUDA graphs compile it: one graph per T, from the undecorated function.
    outputs_static = {}
    for num_tokens in (_BIG_TOKENS, _SMALL_TOKENS):
        torch._dynamo.reset()
        compiled = torch.compile(uncompiled_fn, fullgraph=True, dynamic=False)
        with torch.no_grad():
            outputs_static[num_tokens] = _output_tensors(
                compiled(*_first_rows(inputs_big, num_tokens, requires_grad=False))
            )
    _assert_first_rows_equal(
        region,
        "static T forward",
        outputs_static[_BIG_TOKENS],
        outputs_static[_SMALL_TOKENS],
    )
    _assert_first_rows_equal(
        region,
        "dynamic vs static",
        out_nograd_big,
        outputs_static[_SMALL_TOKENS],
    )
    LocalCompileConfig().apply()



def _request_layout(
    num_tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two real vLLM requests (8 + 4 tokens, state slots 1 and 0) followed by padding rows.

    Keeping rows 12..num_tokens-1 as padding at every T exercises masking branches in
    `_zero_padding_rows`, `vllm_query_positions`, `_decode_hashes`, and `_decode_conv`
    while keeping rows 0..15 identical between T=16 and T=2048.
    """
    assert num_tokens >= 16
    query_start_loc = torch.tensor([0, 8, 12], device=device, dtype=torch.int32)
    state_indices = torch.tensor([1, 0], device=device, dtype=torch.int32)
    return query_start_loc, state_indices


def _build_cases(device: torch.device) -> list[BatchInvariantCase]:
    """One case per registered batch-invariant function, at production-like hidden sizes."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common.activation import (
        BinaryActivationFn,
        ClampedSwiGLU,
        SiLU,
        SiTUGLU,
        SwiGLU,
    )
    from torchtitan.models.common.attention.gdn import (
        _split_in_proj_no_grad,
        _split_in_proj_with_grad,
        InnerGDN,
    )
    from torchtitan.models.common.attention.mla import materialize_mla_kv
    from torchtitan.models.common.dist_moe.routed_experts import _mask_padded_routes
    from torchtitan.models.common.linear.hi_mid_lo_linear import _split_into_bf16_pieces
    from torchtitan.models.common.norm import GatedRMSNorm
    from torchtitan.models.common.rope import ComplexRoPE, CosSinRoPE
    from torchtitan.models.deepseek_v3 import build_model_config as build_dsv3_config
    from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention
    from torchtitan.models.inkling2.model import _mix_blocks
    from torchtitan.models.kimi_k3.attention import KimiMLAAttention
    from torchtitan.models.muse_glimmer.model import SoftCappedLinear
    from torchtitan.models.muse_spark.model import (
        MuseSparkAttention,
        MuseSparkLMHead,
        MuseSparkNormPreservingResidualConnection,
        MuseSparkRMSNorm,
        MuseSparkRMSNormWithInputScale,
    )
    from torchtitan.models.qwen3_5 import build_model_config as build_qwen35_config
    from torchtitan.models.qwen3_5.model import OffsetRMSNorm, Qwen35Attention
    from torchtitan.models.qwen3_5.moe import sigmoid_gate
    from torchtitan.models.qwen3_8_flash_next import (
        build_model_config as build_flash_next_config,
    )
    from torchtitan.models.qwen3_8_flash_next.attention import _selected_block_scores
    from torchtitan.models.qwen3_8_flash_next.embedding import NGramEmbedding, PLELayer
    from torchtitan.models.qwen3_8_flash_next.gdn import SplitInProjGDN
    from torchtitan.models.qwen3_8_flash_next.model import (
        GatedResidual,
        Qwen38FlashNextBlock,
    )
    from torchtitan.models.qwen3_8_flash_next.norm import (
        GroupedOffsetRMSNorm,
        InputDtypeGatedRMSNorm,
    )
    from torchtitan.rl.generator.local_compile import INFERENCE_BATCH_INVARIANT_REGION
    from torchtitan.rl.generator.vllm.attention.qsa import _zero_padding_rows
    from torchtitan.rl.generator.vllm.attention.query_positions import (
        vllm_query_positions,
        vllm_query_requests,
    )
    from torchtitan.rl.generator.vllm.model.ple import _owned_rows, VLLMPLELayer

    dtype = torch.bfloat16
    tokens = _BIG_TOKENS
    parallelism = ParallelismConfig()

    def randn(*shape: int, dtype: torch.dtype = dtype) -> torch.Tensor:
        return torch.randn(tokens, *shape, device=device, dtype=dtype)

    def positions(max_context_length: int) -> torch.Tensor:
        return torch.randperm(max_context_length, device=device)[:tokens]

    # ======== Norms: bf16 weights, as batch-invariant RL runs; GatedRMSNorm keeps fp32 ========
    offset_norm_4096 = OffsetRMSNorm(OffsetRMSNorm.Config(dim=4096))
    offset_norm_5120 = OffsetRMSNorm(OffsetRMSNorm.Config(dim=5120))
    grouped_offset_norm = GroupedOffsetRMSNorm(
        GroupedOffsetRMSNorm.Config(dim=4 * 2560, group_size=2560)
    )
    gated_norm = GatedRMSNorm(
        GatedRMSNorm.Config(dim=128, eps=1e-6, activation_fn=SiLU.Config())
    ).to(device)
    input_dtype_gated_norm = InputDtypeGatedRMSNorm(
        InputDtypeGatedRMSNorm.Config(dim=128, eps=1e-6, activation_fn=SiLU.Config())
    )
    muse_spark_norm = MuseSparkRMSNorm(MuseSparkRMSNorm.Config(normalized_shape=8192))
    muse_spark_input_scaled_norm = MuseSparkRMSNormWithInputScale(
        MuseSparkRMSNormWithInputScale.Config(normalized_shape=8192)
    )
    for norm in (
        offset_norm_4096,
        offset_norm_5120,
        grouped_offset_norm,
        input_dtype_gated_norm,
        muse_spark_norm,
        muse_spark_input_scaled_norm,
    ):
        norm.to(device, dtype=dtype)
    for norm in (
        offset_norm_4096,
        offset_norm_5120,
        grouped_offset_norm,
        gated_norm,
        input_dtype_gated_norm,
        muse_spark_norm,
        muse_spark_input_scaled_norm,
    ):
        torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)

    muse_spark_residual = (
        MuseSparkNormPreservingResidualConnection.Config(dim=4096, eps=1e-6)
        .build()
        .to(device, dtype=dtype)
    )
    torch.nn.init.normal_(muse_spark_residual.gate, std=0.2)
    muse_spark_attention_stub = types.SimpleNamespace(
        output_norm=torch.nn.RMSNorm(64, elementwise_affine=False).to(device)
    )

    # ======== Activations, RoPE and logit caps ========
    swiglu = SwiGLU.Config().build()
    clamped_swiglu = ClampedSwiGLU.Config(alpha=1.702, limit=7.0).build()
    situglu = SiTUGLU.Config(beta=4.0, linear_beta=25.0).build()

    complex_rope = ComplexRoPE.Config(dim=64, max_context_length=4096).build()
    complex_rope.init_states(buffer_device=device)
    cos_sin_rope = CosSinRoPE.Config(dim=128, max_context_length=4096).build()
    cos_sin_rope.init_states(buffer_device=device)

    soft_capped_linear = SoftCappedLinear.Config(
        in_features=64,
        out_features=64,
        output_multiplier=0.5,
        output_soft_cap_temp=30.0,
    ).build()
    muse_spark_lm_head = MuseSparkLMHead.Config(
        in_features=64,
        out_features=64,
        output_multiplier=0.5,
        output_soft_cap_temp=30.0,
    ).build()

    # ======== Attention helpers from debug models ========
    dsv3_attention = (
        build_dsv3_config("debugmodel", parallelism=parallelism)
        .layers[0]
        .attention.build()
        .to(device)
    )
    dsv3_attention.init_states(buffer_device=device)
    qwen35_attention = next(
        layer.attention.build().to(device)
        for layer in build_qwen35_config("debugmodel", parallelism=parallelism).layers
        if isinstance(layer.attention, Qwen35Attention.Config)
    )
    qwen35_attention.init_states(buffer_device=device)

    # ======== Flash-Next PLE, shared with the vLLM generator's decode functions ========
    ple_layer = next(
        layer.ple
        for layer in build_flash_next_config(
            "debugmodel", parallelism=parallelism
        ).layers
        if layer.ple is not None
    ).build()
    ple_layer.to(device, dtype=dtype)
    for parameter in ple_layer.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    # VLLMPLELayer.__init__ needs a vLLM config; its decode functions read only these.
    ple_layer.window = max(ple_layer.conv_shifts())
    ple_layer.id_window = ple_layer.ple_embedding.ngram_size - 1
    ple_channels = ple_layer.dim * ple_layer.num_streams
    eos_token_id = ple_layer.ple_embedding.eos_token_id

    input_ids_T = torch.randint(0, 4096, (tokens,), device=device)
    input_ids_T[::50] = eos_token_id
    document_positions_T = torch.arange(tokens, device=device) % 37

    # Generator decode state: rows 0..7 in req 0 (slot 1), rows 8..11 in req 1 (slot 0),
    # and rows 12..tokens-1 as padding (decode_valid_T=False).
    query_start_loc, state_indices = _request_layout(tokens, device)
    row_T = torch.arange(tokens, device=device)
    request_T = (row_T >= 8).long().clamp(max=1)
    decode_positions_T = 5 + row_T % 8
    decode_state_T = state_indices[request_T].long()
    decode_starts_T = query_start_loc[request_T]
    decode_valid_T = row_T < int(query_start_loc[-1].item())
    num_state_slots = int(state_indices.max().item()) + 2
    id_state_BI = torch.randint(
        0, 4096, (num_state_slots, ple_layer.id_window), device=device
    )
    conv_state_BWC = torch.randn(
        num_state_slots, ple_layer.window, ple_channels, device=device, dtype=dtype
    )

    def decode_hashes(target, input_ids_T, positions_T):
        query_start_loc, state_indices = _request_layout(input_ids_T.shape[0], device)
        return target(
            ple_layer,
            input_ids_T,
            positions_T,
            query_start_loc,
            state_indices,
            id_state_BI,
            False,
        )

    def query_positions(target, rows_T):
        query_start_loc, _ = _request_layout(rows_T.shape[0], device)
        seq_lens = 5 + query_start_loc.diff()
        return target(query_start_loc, seq_lens, rows_T.shape[0])

    def query_requests(target, rows_T):
        query_start_loc, state_indices = _request_layout(rows_T.shape[0], device)
        return target(query_start_loc, state_indices.numel(), rows_T.shape[0])

    def zero_padding_rows(target, output_TQK):
        query_start_loc, _ = _request_layout(output_TQK.shape[0], device)
        return target(output_TQK, query_start_loc)

    # ======== Inputs closed over by the calls: no T dim ========
    gdn_a_log_H = torch.randn(48, device=device)
    gdn_dt_bias_H = torch.randn(48, device=device)
    # Indexer keys: 512 compressed entries (T / 4); -1 marks unused block slots.
    indexer_key_GK = torch.randn(512, 128, device=device, dtype=dtype)
    indexer_blocks_TB = torch.randint(0, 512, (tokens, 16), device=device)
    indexer_blocks_TB[:, -2:] = -1
    owned_weight_RE = torch.randn(1000, 64, device=device, dtype=dtype)

    # Inkling 2 block-mix query (no T dim): 2 queries over dim 1024.
    inkling2_query_QD = torch.randn(2, 1024, device=device, dtype=torch.float32)
    route_ids_TK = torch.randint(0, 64, (tokens, 8), device=device, dtype=torch.int32)
    route_pad_T = (torch.arange(tokens, device=device) % 7) == 0

    # Qwen3.5 27B GDN at TP4: 4 key heads, per key head [q 128 | k 128 | v 384 | z 384 | a 3 | b 3].
    gdn_split_sizes = [128, 128, 384, 384, 3, 3]

    return [
        # ---- norms and residuals ----
        BatchInvariantCase(
            target=OffsetRMSNorm.forward,
            region="offset_rmsnorm",
            call=lambda forward, x: forward(offset_norm_4096, x),
            inputs_big=[randn(4096)],
        ),
        BatchInvariantCase(
            target=OffsetRMSNorm.forward,
            region="offset_rmsnorm",
            call=lambda forward, x: forward(offset_norm_5120, x),
            inputs_big=[randn(5120)],
        ),
        BatchInvariantCase(
            target=GroupedOffsetRMSNorm.forward,
            region="offset_rmsnorm",
            call=lambda forward, x: forward(grouped_offset_norm, x),
            inputs_big=[randn(4 * 2560)],
        ),
        BatchInvariantCase(
            target=GatedRMSNorm.forward,
            region="gated_rmsnorm",
            call=lambda forward, x, gate: forward(gated_norm, x, gate),
            inputs_big=[randn(16, 128), randn(16, 128)],
        ),
        BatchInvariantCase(
            target=InputDtypeGatedRMSNorm.forward,
            region="gated_rmsnorm",
            call=lambda forward, x, gate: forward(input_dtype_gated_norm, x, gate),
            inputs_big=[randn(16, 128), randn(16, 128)],
        ),
        BatchInvariantCase(
            target=MuseSparkRMSNorm.forward,
            region="muse_spark_rmsnorm",
            call=lambda forward, x: forward(muse_spark_norm, x),
            inputs_big=[randn(8192)],
        ),
        BatchInvariantCase(
            target=MuseSparkRMSNormWithInputScale.forward,
            region="muse_spark_input_scaled_rmsnorm",
            call=lambda forward, x: forward(muse_spark_input_scaled_norm, x),
            inputs_big=[randn(8192)],
        ),
        BatchInvariantCase(
            target=MuseSparkNormPreservingResidualConnection.forward,
            region="muse_spark_residual",
            call=lambda forward, stream, branch: forward(
                muse_spark_residual, stream, branch
            ),
            inputs_big=[randn(4096), randn(4096)],
        ),
        BatchInvariantCase(
            target=MuseSparkAttention._flatten_attention_output,
            region="muse_spark_attention_output",
            call=lambda flatten, output, gate: flatten(
                muse_spark_attention_stub, output, gate
            ),
            inputs_big=[randn(128, 64), randn(128 * 64)],
        ),
        # ---- Flash-Next gated residual: 4 streams of 2560, rank 320 ----
        BatchInvariantCase(
            target=GatedResidual.mix_activation,
            region="gated_residual",
            call=lambda mix_activation, down: mix_activation(down, 4),
            inputs_big=[randn(320)],
        ),
        BatchInvariantCase(
            target=GatedResidual.write_gates,
            region="gated_residual",
            call=lambda write_gates, inject: write_gates(inject, 4),
            inputs_big=[randn(4)],
        ),
        BatchInvariantCase(
            target=GatedResidual.read_streams,
            region="gated_residual",
            call=lambda read_streams, logits, x_norm: read_streams(logits, x_norm, 4),
            inputs_big=[randn(4 * 2560), randn(4 * 2560)],
        ),
        BatchInvariantCase(
            target=Qwen38FlashNextBlock.add_residuals,
            region="gated_residual",
            call=lambda add_residuals, *inputs: add_residuals(*inputs),
            inputs_big=[randn(2560), randn(4 * 2560), randn(4)],
        ),
        BatchInvariantCase(
            target=_mix_blocks,
            region="inkling2_block_mix",
            call=lambda mix_blocks, partial, block0: mix_blocks(
                inkling2_query_QD, partial, block0, eps=1e-6
            ),
            inputs_big=[randn(1024), randn(1024, dtype=torch.float32)],
        ),
        BatchInvariantCase(
            target=KimiMLAAttention._apply_output_gate,
            region="attn_output_gate",
            call=lambda apply_gate, out, gate: apply_gate(out, gate),
            inputs_big=[randn(16, 128), randn(16 * 128)],
        ),
        BatchInvariantCase(
            target=_mask_padded_routes,
            region="dist_moe_padded_route_mask",
            call=lambda mask_routes, ids, scores, pad: mask_routes(ids, scores, pad),
            inputs_big=[route_ids_TK, randn(8), route_pad_T],
        ),
        # ---- activations and gates ----
        *(
            BatchInvariantCase(
                target=BinaryActivationFn.__call__,
                region="fused_binary_activation",
                call=lambda activate, gate_up, activation=activation: activate(
                    activation, gate_up
                ),
                inputs_big=[randn(2, 2048)],
            )
            for activation in (swiglu, clamped_swiglu, situglu)
        ),
        BatchInvariantCase(
            target=sigmoid_gate,
            region="shared_expert_gate",
            call=lambda gate_fn, gate, out: gate_fn(gate, out),
            inputs_big=[randn(1), randn(4096)],
        ),
        BatchInvariantCase(
            target=Qwen35Attention._apply_output_gate,
            region="attn_output_gate",
            call=lambda apply_gate, out, gate: apply_gate(out, gate),
            inputs_big=[randn(16, 256), randn(16, 256)],
        ),
        BatchInvariantCase(
            target=SoftCappedLinear.postprocess_logits,
            region="muse_glimmer_logit_postprocess",
            call=lambda postprocess, logits: postprocess(soft_capped_linear, logits),
            inputs_big=[randn(4096)],
        ),
        BatchInvariantCase(
            target=MuseSparkLMHead.postprocess_logits,
            region="muse_spark_logit_postprocess",
            call=lambda postprocess, logits: postprocess(muse_spark_lm_head, logits),
            inputs_big=[randn(4096)],
        ),
        BatchInvariantCase(
            target=_split_into_bf16_pieces,
            region="fp32_to_bf16_split",
            call=lambda split, x: split(x, 3, 1),
            inputs_big=[randn(4096, dtype=torch.float32)],
        ),
        # ---- RoPE: DeepSeek-V3 (128 heads of 64 rope dims) and 128-dim heads ----
        BatchInvariantCase(
            target=ComplexRoPE.forward,
            region="rope",
            call=lambda forward, query, key, pos: forward(
                complex_rope, query, key, pos
            ),
            inputs_big=[randn(128, 64), randn(1, 64), positions(4096)],
        ),
        BatchInvariantCase(
            target=CosSinRoPE.forward,
            region="rope",
            call=lambda forward, query, key, pos: forward(
                cos_sin_rope, query, key, pos
            ),
            inputs_big=[randn(32, 128), randn(8, 128), positions(4096)],
        ),
        BatchInvariantCase(
            target=Qwen35Attention._partial_rope,
            region="partial_rope",
            call=lambda partial_rope, query, key, pos: partial_rope(
                qwen35_attention, query, key, pos
            ),
            inputs_big=[
                randn(qwen35_attention.n_heads, qwen35_attention.head_dim),
                randn(qwen35_attention.n_kv_heads, qwen35_attention.head_dim),
                positions(4096),
            ],
        ),
        BatchInvariantCase(
            target=DeepSeekMLAAttention._apply_rope_to_q_and_k_pe,
            region="mla_qk",
            call=lambda apply_rope, query, k_pe, pos: apply_rope(
                dsv3_attention, query, k_pe, pos
            ),
            inputs_big=[
                randn(
                    dsv3_attention.n_heads,
                    dsv3_attention.qk_nope_head_dim + dsv3_attention.qk_rope_head_dim,
                ),
                randn(dsv3_attention.qk_rope_head_dim),
                positions(4096),
            ],
        ),
        # DeepSeek-V3 at TP8: 16 heads, nope 128 + rope 64, values 128.
        BatchInvariantCase(
            target=materialize_mla_kv,
            region="mla_kv",
            call=lambda materialize, *inputs: materialize(*inputs),
            inputs_big=[randn(16, 192), randn(16, 256), randn(64)],
        ),
        # ---- GDN ----
        BatchInvariantCase(
            target=InnerGDN._compute_gdn_gates,
            region="gdn_gate",
            call=lambda compute_gates, a, b: compute_gates(
                a, b, gdn_a_log_H, gdn_dt_bias_H
            ),
            inputs_big=[randn(48), randn(48)],
        ),
        BatchInvariantCase(
            target=_split_in_proj_with_grad,
            region="gdn_split_in_proj",
            call=lambda split, projected: split(projected, gdn_split_sizes, 128),
            inputs_big=[randn(4 * sum(gdn_split_sizes))],
        ),
        BatchInvariantCase(
            target=_split_in_proj_no_grad,
            region="gdn_split_in_proj",
            call=lambda split, projected: split(projected, gdn_split_sizes, 128),
            inputs_big=[randn(4 * sum(gdn_split_sizes))],
            with_grad=False,
        ),
        BatchInvariantCase(
            target=SplitInProjGDN._split_projections_with_grad,
            region="gdn_split_in_proj",
            call=lambda split, projection, gates: split(
                projection, gates, gdn_split_sizes, 128
            ),
            inputs_big=[randn(4 * 640), randn(4 * 390)],
        ),
        BatchInvariantCase(
            target=SplitInProjGDN._split_projections_no_grad,
            region="gdn_split_in_proj",
            call=lambda split, projection, gates: split(
                projection, gates, gdn_split_sizes, 128
            ),
            inputs_big=[randn(4 * 640), randn(4 * 390)],
            with_grad=False,
        ),
        # ---- Flash-Next indexer: 4 heads of 128 ----
        BatchInvariantCase(
            target=_selected_block_scores,
            region="indexer_scores",
            call=lambda scores, query, blocks: scores(
                query, indexer_key_GK, blocks, scale=128**-0.5
            ),
            inputs_big=[randn(4, 128), indexer_blocks_TB],
        ),
        # ---- Flash-Next PLE, training ----
        BatchInvariantCase(
            target=NGramEmbedding.hash_ids,
            region="ple_hash_ids",
            call=lambda hash_ids, ids, doc_positions: hash_ids(
                ple_layer.ple_embedding, ids, document_positions_T=doc_positions
            ),
            inputs_big=[input_ids_T, document_positions_T],
            with_grad=False,
        ),
        BatchInvariantCase(
            target=PLELayer._conv,
            region="ple_conv",
            call=lambda conv, gated, normed, doc_positions: conv(
                ple_layer, gated, normed, doc_positions
            ),
            inputs_big=[randn(ple_channels), randn(ple_channels), document_positions_T],
        ),
        # ---- vLLM generator, no_grad ----
        BatchInvariantCase(
            target=vllm_query_requests,
            region=INFERENCE_BATCH_INVARIANT_REGION,
            call=query_requests,
            inputs_big=[torch.arange(tokens, device=device)],
            with_grad=False,
        ),
        BatchInvariantCase(
            target=vllm_query_positions,
            region=INFERENCE_BATCH_INVARIANT_REGION,
            call=query_positions,
            inputs_big=[torch.arange(tokens, device=device)],
            with_grad=False,
        ),
        BatchInvariantCase(
            target=_zero_padding_rows,
            region=INFERENCE_BATCH_INVARIANT_REGION,
            call=zero_padding_rows,
            inputs_big=[randn(4, 64)],
            with_grad=False,
        ),
        BatchInvariantCase(
            target=VLLMPLELayer._decode_hashes,
            region=INFERENCE_BATCH_INVARIANT_REGION,
            call=decode_hashes,
            inputs_big=[input_ids_T, decode_positions_T],
            with_grad=False,
        ),
        BatchInvariantCase(
            target=VLLMPLELayer._decode_conv,
            region="ple_conv",
            call=lambda decode_conv, gated, normed, *coordinates: decode_conv(
                ple_layer, gated, normed, *coordinates, conv_state_BWC, None
            ),
            inputs_big=[
                randn(ple_channels),
                randn(ple_channels),
                decode_positions_T,
                decode_state_T,
                decode_starts_T,
                decode_valid_T,
            ],
            with_grad=False,
        ),
        BatchInvariantCase(
            target=_owned_rows,
            region=INFERENCE_BATCH_INVARIANT_REGION,
            call=lambda owned_rows, hashes: owned_rows(
                hashes, owned_weight_RE, row_start=100, dtype=dtype
            ),
            inputs_big=[torch.randint(0, 1200, (tokens, 4), device=device)],
            with_grad=False,
        ),
    ]


def _run_worker() -> None:
    from torchtitan.distributed.batch_invariant import set_batch_invariance
    from torchtitan.distributed.local_compile import LocalCompileConfig

    set_batch_invariance(True)

    # attention_residual is marked is_batch_invariant=False and must be rejected.
    with pytest.raises(ValueError, match="attention_residual"):
        LocalCompileConfig(regions=["attention_residual"]).apply()
    LocalCompileConfig().apply()

    torch.manual_seed(0)
    cases = _build_cases(torch.device("cuda"))

    declared = local_compile_functions_declaring("is_batch_invariant")
    covered = {_qualname(case.target) for case in cases}
    assert covered == declared, (
        "Every @local_compile(..., is_batch_invariant=True) function needs a case in _build_cases. "
        f"Missing: {sorted(declared - covered)}; "
        f"not declared: {sorted(covered - declared)}"
    )

    for case in cases:
        _assert_region_batch_invariant(
            case.region,
            lambda *inputs, case=case: case.call(case.target, *inputs),
            lambda *inputs, case=case: case.call(case.target.__wrapped__, *inputs),
            case.inputs_big,
            with_grad=case.with_grad,
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestLocalCompileBatchInvariance(unittest.TestCase):
    def test_every_batch_invariant_region_is_batch_invariant(self) -> None:
        repo_root = Path(__file__).resolve().parents[4]

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}"

        completed = subprocess.run(
            [sys.executable, __file__, "--worker"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        if completed.returncode != 0:
            self.fail(
                f"Batch-invariant local_compile worker failed (rc={completed.returncode}):\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _run_worker()
    else:
        unittest.main()
