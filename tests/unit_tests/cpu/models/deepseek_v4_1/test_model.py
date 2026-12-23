# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import copy

import pytest
import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.distributed.pipeline_parallel import DecoderStageIO
from torchtitan.models.deepseek_v4_1 import build_model_config
from torchtitan.models.deepseek_v4_1.state_dict_adapter import (
    DeepSeekV41StateDictAdapter,
)


def _build(flavor):
    torch.manual_seed(42)
    config = build_model_config(
        flavor,
        parallelism=ParallelismConfig(data_parallel_shard_degree=1),
        seq_len=32,
        attention_backend="reference",
        indexer_loss_coeff=0.01,
    )
    with torch.device("meta"):
        model = config.build()
    model.to_empty(device="cpu")
    model.init_states()
    model.eval()
    return model


@pytest.fixture
def model():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield _build("debugmodel")
    torch.set_num_threads(previous)


def test_packed_documents_match_separate_forwards(model):
    tokens = torch.tensor([9, 15, 23, 19, 6, 2, 8, 7, 5, 10, 3, 4, 1])
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5])
    metadata = model._get_attention_metadata(positions=positions)
    packed = model(tokens, positions=positions, attention_metadata=metadata)
    separate = torch.cat((model(tokens[:7]), model(tokens[7:])))
    torch.testing.assert_close(packed, separate, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("prefix_length,token_count", [(10, 17), (1, 1)])
def test_forward_is_causal_with_shared_decoder_kv(model, prefix_length, token_count):
    first = torch.arange(token_count)
    second = first.clone()
    second[prefix_length:] += 30
    # Future routing changes grouped GEMM row counts and their FP32 rounding.
    torch.testing.assert_close(
        model(first)[:prefix_length], model(second)[:prefix_length], rtol=0, atol=1e-6
    )
    embeddings = []

    def retain_embeddings(module, args, output):
        output.retain_grad()
        embeddings.append(output)

    hook = model.tok_embeddings.register_forward_hook(retain_embeddings)
    model(first)[:prefix_length].square().sum().backward()
    hook.remove()
    assert embeddings[0].grad is not None
    assert embeddings[0].grad[:prefix_length].norm() > 0
    assert torch.count_nonzero(embeddings[0].grad[prefix_length:]) == 0


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_dspark"])
def test_checkpoint_roundtrip_is_exact(flavor):
    model = _build(flavor)
    adapter = DeepSeekV41StateDictAdapter(model.config)
    original = model.state_dict()
    hf = adapter.to_hf(original)
    restored = adapter.from_hf(hf)
    assert original.keys() == restored.keys()
    if model.mtp_layers:
        # The drafter keeps the released mtp.* names.
        for key in (
            "mtp.0.main_proj.weight",
            "mtp.0.ffn.experts.3.w2.weight",
            "mtp.2.markov_head.head.weight",
            "mtp.2.confidence_head.proj.weight",
        ):
            assert key in hf
    assert "layers.2.attn.compressor.wgate.weight" in hf
    assert "layers.3.attn.compressor.wkv.weight" not in hf
    assert "layers.10.attn.indexer.wk.weight" not in hf
    engram = model.config.layers[1].engram
    assert hf["layers.1.engram.embed.weight"].shape[0] == engram.num_hash_rows
    assert engram.embed.num_embeddings > engram.num_hash_rows
    for key in original:
        expected = original[key]
        if key.endswith(".engram.embed.weight"):
            # HF stores the hashed rows; padding rows, never read, load as zero.
            rows = model.config.layers[int(key.split(".")[1])].engram.num_hash_rows
            expected = expected.clone()
            expected[rows:] = 0
        torch.testing.assert_close(restored[key], expected, rtol=0, atol=0)


# T: packed tokens; V: vocabulary.
def test_training_remat_preserves_gradients_and_routing_state(model):
    model.train()
    rematerialized = copy.deepcopy(model)
    DefaultActivationRematConfig().apply(rematerialized)
    positions_T = torch.tensor([*range(7), *range(12)])
    padding_T = torch.zeros(19, dtype=torch.bool)
    padding_T[-2:] = True
    denominator = torch.tensor([34.0])
    metadata = model._get_attention_metadata(
        positions=positions_T, padding_mask=padding_T
    )
    outputs = [[], []]
    labels = []
    for offset in (0, 40):
        tokens_T = torch.arange(19) + offset
        labels.append((tokens_T + 1).masked_fill(padding_T, -100))
        kwargs = dict(
            positions=positions_T,
            padding_mask=padding_T,
            attention_metadata=metadata,
            aux_loss_denominators=denominator,
        )
        for output, candidate in zip(outputs, (model, rematerialized), strict=True):
            output.append(candidate(tokens_T, **kwargs))
    losses = []
    for logits in outputs:
        losses.append(
            sum(
                F.cross_entropy(value, targets, reduction="sum")
                for value, targets in zip(logits, labels, strict=True)
            )
            / denominator[0]
        )
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    for loss in losses:
        loss.backward()
    actual_parameters = dict(rematerialized.named_parameters())
    for name, parameter in model.named_parameters():
        actual_grad = actual_parameters[name].grad
        assert (actual_grad is None) == (parameter.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(actual_grad, parameter.grad, rtol=0, atol=0)
    actual_buffers = dict(rematerialized.named_buffers(remove_duplicate=False))
    for name, value in model.named_buffers(remove_duplicate=False):
        torch.testing.assert_close(actual_buffers[name], value, rtol=0, atol=0)
    assert model.layers["8"].attention.compressor.wkv.weight.grad.norm() > 0
    assert model.layers["10"].attention.indexer.wq_b.weight.grad.norm() > 0


def test_pipeline_stage_metadata_matches_carried_state_at_every_cut(model):
    """Static PP boundary shapes must equal what each block actually returns.

    Fake and real PP receives allocate buffers from this metadata, so a wrong
    width or dtype would silently corrupt the carried state.
    """
    # Two context lengths of tokens, so the compressed pool is wider than
    # max_k // ratio, as in the packed CI recipe.
    max_k = model.config.max_context_length
    num_tokens = 2 * max_k
    positions = torch.cat(
        (torch.arange(20), torch.arange(max_k), torch.arange(num_tokens - 20 - max_k))
    )
    # A document capacity makes max_k static, as PP requires.
    metadata = model._get_attention_metadata(positions=positions, max_num_documents=4)
    outputs = []
    hooks = [
        block.register_forward_hook(lambda module, args, output: outputs.append(output))
        for block in model.layers.values()
    ]
    model.train()
    model(
        torch.arange(num_tokens) % model.config.vocab_size,
        positions=positions,
        attention_metadata=metadata,
        aux_loss_denominators=torch.tensor([float(num_tokens)]),
    )
    for hook in hooks:
        hook.remove()
    num_layers = len(model.config.layers)
    stage_io = DecoderStageIO(
        decoder_input=torch.empty(num_tokens, dtype=torch.int64, device="meta"),
        hidden=torch.empty(
            num_tokens, model.config.dim, device="meta", requires_grad=True
        ),
        decoder_output=torch.empty(
            num_tokens, model.config.vocab_size, device="meta", requires_grad=True
        ),
    )
    for stage in range(num_layers - 1):
        expected = model._pipeline_stage_metadata(
            stage,
            num_layers,
            module_fqns=[[f"layers.{layer}"] for layer in range(num_layers)],
            stage_io=stage_io,
        )["output_args"]
        for actual, example in zip(outputs[stage], expected, strict=True):
            assert actual.shape == example.shape, (stage, actual.shape, example.shape)
            assert actual.dtype == example.dtype, (stage, actual.dtype)
            assert actual.requires_grad == example.requires_grad, stage
