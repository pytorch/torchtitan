# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for zero-GPU dispatch capture, glue coalescing, and lazy meta materialization.

Purpose and Design Rationale
----------------------------
Verifies the universal capture and meta-materialization layer that enables arbitrary
dynamic HuggingFace-style models (with keyword arguments, rotary embeddings, causal masks,
inter-block reshape/slice glue, and `torch.device("meta")` instantiation) to compile and
execute cleanly without GPU hardware.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.activation_stream import (
    stream_capture_real_activations,
)
from torchtitan.distributed.execution_plan.capture import (
    OptimizerSpec,
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.compiler.aot_blocks import SplitBlockRunner
from torchtitan.distributed.execution_plan.meta_init import (
    dematerialize_to_meta_,
    has_meta_tensors,
    materialize_meta_module_,
)


@dataclass
class _MockCausalOutput:
    logits: torch.Tensor


class _MockRotary(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim)))

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.unsqueeze(-1).float() * self.inv_freq.to(device=x.device)
        return freqs.cos().to(x.dtype), freqs.sin().to(x.dtype)


class _MockHfDecoderLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        use_cache: bool = False,
    ) -> torch.Tensor:
        del attention_mask, use_cache
        cos, sin = position_embeddings
        h = self.fc1(hidden_states)
        h = h + 0.0 * (cos.sum() + sin.sum())
        return hidden_states + self.fc2(F.silu(h))


class _MockHfCausalLM(nn.Module):
    """HuggingFace-like CausalLM with decorators/kwargs, RoPE, causal mask, and slice glue."""

    _no_split_modules = ["_MockHfDecoderLayer"]

    def __init__(self, vocab: int = 128, dim: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"vocab_size": vocab, "rope_theta": 10000.0})()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.rotary_emb = _MockRotary(dim)
        self.layers = nn.ModuleList([_MockHfDecoderLayer(dim) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> _MockCausalOutput:
        h = self.embed_tokens(input_ids)
        seq_len = input_ids.shape[1]
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        mask = torch.tril(torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
        pos_emb = self.rotary_emb(h, pos_ids)
        for layer in self.layers:
            h = layer(h, attention_mask=mask, position_embeddings=pos_emb, use_cache=use_cache)
        h = self.norm(h)
        h_sliced = h[:, :, :]
        logits = self.lm_head(h_sliced)
        return _MockCausalOutput(logits=logits)


def test_meta_materialize_and_dematerialize_round_trip() -> None:
    with torch.device("meta"):
        model = _MockHfCausalLM()
    assert has_meta_tensors(model)
    assert materialize_meta_module_(model, torch.device("cpu"), seed=11)
    assert not has_meta_tensors(model)
    dematerialize_to_meta_(model)
    assert has_meta_tensors(model)


def test_dispatch_capture_meta_model_and_streaming_activations() -> None:
    with torch.device("meta"):
        model = _MockHfCausalLM()
    sample_ids = torch.randint(0, 128, (2, 16), dtype=torch.long)

    captured = capture_model_graph(
        model,
        (sample_ids,),
        optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
    )
    # Meta parameters remain untouched on meta after zero-memory dispatch capture.
    assert has_meta_tensors(model)
    assert len(captured.terminal_output_value_ids) == 1
    assert any(s.call_adapter is not None for s in captured.steps)
    # Non-differentiable mask/rotary steps do not request backward units.
    assert any(not s.needs_backward for s in captured.steps)

    graph = build_task_graph(captured, num_microbatches=2, split_bw=True)
    assert any(u.kind == "Forward" for u in graph.units)
    assert any(u.kind == "BackwardInput" for u in graph.units)

    # Streaming real activation capture materializes one layer at a time and restores meta.
    store = stream_capture_real_activations(
        captured,
        [(sample_ids,)],
        device=torch.device("cpu"),
    )
    assert has_meta_tensors(model)
    assert store.used_bytes > 0


def test_split_block_runner_with_call_adapter_matches_eager() -> None:
    torch.manual_seed(0)
    model = _MockHfCausalLM()
    sample_ids = torch.randint(0, 128, (2, 16), dtype=torch.long)
    with torch.no_grad():
        ref = model(sample_ids).logits

    captured = capture_model_graph(model, (sample_ids,))
    vals: dict[int, torch.Tensor] = {captured.aux_input_value_ids[0]: sample_ids}
    for step in captured.steps:
        runner = SplitBlockRunner(
            step.module,
            call_adapter=step.call_adapter,
            diff_input_mask=tuple(
                vid in captured.differentiable_value_ids for vid in step.input_value_ids
            ),
        )
        ins = tuple(vals[vid] for vid in step.input_value_ids)
        outs, _ = runner.run_forward(ins)
        for vid, t in zip(step.output_value_ids, outs, strict=True):
            vals[vid] = t

    got = vals[captured.terminal_output_value_ids[0]]
    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5)
