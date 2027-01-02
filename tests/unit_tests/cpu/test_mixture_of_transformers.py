# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU numerics, packing and distributed layouts for the multimodal decoder."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import Shard
from torch.nn.attention.flex_attention import create_block_mask
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.context_parallel import HeadTailCPLoadBalancer
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import annotate_replicated_parameters
from torchtitan.experiments.mixture_of_transformers import SplitMode
from torchtitan.experiments.mixture_of_transformers.infra.parallelize import (
    shard_placement_fn,
)
from torchtitan.experiments.mixture_of_transformers.model.args import build_model_config
from torchtitan.experiments.mixture_of_transformers.model.attention_mask import (
    build_attention_mask,
)
from torchtitan.experiments.mixture_of_transformers.model.model import build_dispatch
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
)


def _model(*, num_modalities=2, parallelism=None, latent_dim=4):
    config = build_model_config(
        parallelism=parallelism or ParallelismConfig(),
        dim=16,
        hidden_dim=32,
        num_heads=4,
        num_layers=2,
        vocab_size=32,
        latent_dim=latent_dim,
        max_context_length=512,
        num_modalities=num_modalities,
    )
    model = config.build()
    model.init_states()
    return model


def _pack():
    causal, full, noise = SplitMode
    return {
        "tokens": torch.tensor([1, 2, -1, -1, 3, -1, -1, 4, 5, -1, -1, 6]),
        "latents": torch.randn(12, 4, requires_grad=True),
        "positions": torch.tensor([0, 1, 2, 2, 3, 4, 4, 5, 0, 1, 1, 2]),
        "modality_ids": torch.tensor([0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0]),
        "doc_ids": torch.tensor([0] * 8 + [1] * 4),
        "split_ids": torch.tensor([0, 0, 1, 1, 2, 3, 3, 4, 0, 1, 1, 2]),
        "split_modes": torch.tensor(
            [
                causal,
                causal,
                full,
                full,
                causal,
                noise,
                noise,
                causal,
                causal,
                full,
                full,
                causal,
            ]
        ),
    }


def _mask(pack):
    return build_attention_mask(pack["doc_ids"], pack["split_ids"], pack["split_modes"])


def _by_modality(x, ids, weight, *, norm=False):
    # Independent reference. Gather variable-length slices in the original
    # order, then write each expert's results back to their original rows.
    out = x.new_empty((len(x), weight.size(1)))
    for expert, matrix in enumerate(weight):
        rows = ids == expert
        out[rows] = (
            F.rms_norm(x[rows], (x.size(1),), matrix, eps=1e-5)
            if norm
            else F.linear(x[rows], matrix)
        )
    return out


def _reference_layer(layer, x, pack):
    ids = pack["modality_ids"]
    attention = layer.attention
    normed = _by_modality(x, ids, layer.attention_norm.weight, norm=True)
    fused = _by_modality(normed, ids, attention.qkv.weight)
    q, k, v = fused.view(len(x), 4, 3, 4).unbind(2)
    q, k = attention.rope(q, k, pack["positions"])
    scores = torch.einsum("thd,shd->hts", q, k) / q.size(-1) ** 0.5
    probs = scores.masked_fill(~_mask(pack), -torch.inf).softmax(-1)
    mixed = torch.einsum("hts,shd->thd", probs, v).flatten(1)
    x = x + _by_modality(mixed, ids, attention.wo.weight)
    normed = _by_modality(x, ids, layer.ffn_norm.weight, norm=True)
    ffn = layer.feed_forward
    hidden = F.silu(_by_modality(normed, ids, ffn.w1.weight)) * _by_modality(
        normed, ids, ffn.w3.weight
    )
    return x + _by_modality(hidden, ids, ffn.w2.weight)


def _reference_model(model, pack):
    ids = pack["modality_ids"]
    x = F.linear(pack["latents"], model.latent_in.weight)
    x[ids == 0] = F.embedding(pack["tokens"][ids == 0], model.tok_embeddings.weight)
    for layer in model.layers.values():
        x = _reference_layer(layer, x, pack)
    x = _by_modality(x, ids, model.norm.weight, norm=True)
    return F.linear(x, model.lm_head.weight), F.linear(x, model.latent_out.weight)


@pytest.mark.parametrize("layer_only", [True, False])
def test_matches_packed_reference_forward_and_backward(layer_only):
    torch.manual_seed(42)
    pack = _pack()
    model = _model()
    if layer_only:
        model = model.layers["0"]
        reference = deepcopy(model)
        dispatch = build_dispatch(pack["modality_ids"], num_modalities=2)
        x = torch.randn(12, 16, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_()
        output = model(
            x[dispatch.sort_idx],
            dispatch=dispatch,
            mask=_mask(pack),
            positions=pack["positions"],
        )
        actual = (output[dispatch.unsort_idx],)
        expected = (_reference_layer(reference, x_ref, pack),)
    else:
        reference = deepcopy(model)
        x = pack["latents"]
        x_ref = x.detach().clone().requires_grad_()
        actual = model(**pack)
        expected = _reference_model(reference, {**pack, "latents": x_ref})
    for value, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, target, rtol=0, atol=1e-5)
    grads = tuple(torch.randn_like(t) for t in actual)
    torch.autograd.backward(actual, grads)
    torch.autograd.backward(expected, grads)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=1e-5)
    for name, param in model.named_parameters():
        assert param.grad is not None
        torch.testing.assert_close(
            param.grad, reference.get_parameter(name).grad, rtol=0, atol=1e-5
        )


@pytest.mark.parametrize("frozen", [0, 1])
def test_two_losses_with_one_frozen_expert(frozen):
    torch.manual_seed(42)
    model = _model()
    model.freeze_modality(frozen)
    before = model.layers["0"].attention.qkv.weight.detach().clone()
    pack = _pack()
    logits, prediction = model(**pack)
    text = pack["modality_ids"] == 0
    noise = pack["split_modes"] == SplitMode.NOISE
    ce = F.cross_entropy(logits[text], pack["tokens"][text])
    mse = F.mse_loss(prediction[noise], pack["latents"][noise].detach())
    (ce + mse).backward()
    for module in (model.layers, model.norm):
        for weight in module.parameters():
            assert weight.grad[frozen].count_nonzero() == 0
            assert weight.grad[1 - frozen].count_nonzero() > 0
    torch.optim.SGD(model.parameters(), lr=0.1, foreach=True).step()
    after = model.layers["0"].attention.qkv.weight.detach()
    assert torch.equal(before[frozen], after[frozen])
    assert not torch.equal(before[1 - frozen], after[1 - frozen])


def test_split_visibility_and_document_boundaries():
    pack = _pack()
    rows = [
        "100000000000",
        "110000000000",
        "111100000000",
        "111100000000",
        "111110000000",
        "111111100000",
        "111111100000",
        "111110010000",
        "000000001000",
        "000000001110",
        "000000001110",
        "000000001111",
    ]
    expected = torch.tensor([[c == "1" for c in row] for row in rows])
    assert torch.equal(_mask(pack), expected)
    mask = build_attention_mask(
        pack["doc_ids"], pack["split_ids"], pack["split_modes"], block_size=128
    )
    index = torch.arange(len(rows))
    assert torch.equal(mask.mask_mod(None, None, index[:, None], index), expected)
    # A later noisy split in the same document cannot read the previous one.
    pack["doc_ids"].zero_()
    pack["split_ids"][8:] += 5
    pack["split_modes"][9:11] = SplitMode.NOISE
    assert not _mask(pack)[9:11, 5:7].any()


def test_static_dispatch_with_empty_modalities():
    model = _model(num_modalities=3)
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(model, backend=capture, fullgraph=True)
    tokens = torch.arange(10)
    for ids in (
        [0, 1] * 2 + [0] * 6,
        [0, 1] * 2 + [1] * 6,
        [0] * 10,
        [2] * 10,
        [2, 0, 1, 2, 0] * 2,
    ):
        ids = torch.tensor(ids)
        dispatch = build_dispatch(ids, num_modalities=3)
        assert torch.equal(tokens[dispatch.sort_idx][dispatch.unsort_idx], tokens)
        counts = torch.bincount(ids, minlength=3)
        expected = torch.repeat_interleave(torch.arange(3), counts)
        assert torch.equal(ids[dispatch.sort_idx], expected)
        assert torch.equal(dispatch.sorted_ids, expected)
        assert torch.equal(dispatch.offsets, counts.cumsum(0))
        out, pred = compiled(
            tokens,
            latents=torch.randn(10, 4),
            positions=tokens,
            modality_ids=ids,
            doc_ids=torch.zeros_like(ids),
            split_ids=tokens,
            split_modes=torch.zeros_like(ids),
        )
        assert (out.shape, pred.shape) == ((10, 32), (10, 4))
        model.zero_grad(set_to_none=True)
        (out.sum() + pred.sum()).backward()
        for expert in set(range(3)) - set(ids.tolist()):
            assert (
                model.layers["0"].attention.qkv.weight.grad[expert].count_nonzero() == 0
            )

    assert len(graphs) == 1
    assert sum(node.target == "sort" for node in graphs[0].graph.nodes) == 1


def test_padding_and_packed_flops():
    model = _model()
    pack = _pack()
    padding = torch.zeros_like(pack["tokens"], dtype=torch.bool)
    padding[[3, 7, 11]] = True
    mask = build_attention_mask(
        pack["doc_ids"], pack["split_ids"], pack["split_modes"], padding_mask=padding
    )
    expected = _mask(pack) & ~padding[:, None] & ~padding[None, :]
    assert torch.equal(mask, expected)
    estimate = model.config.build_flops_estimator(model, seq_len=len(padding))
    _, active = model.config.get_parameter_counts(model)
    projections = active - model.tok_embeddings.weight.numel()
    assert estimate({**pack, "padding_mask": padding}) == (
        6 * projections * int((~padding).sum()) + 12 * 16 * 2 * int(expected.sum())
    )


def test_invalid_layout_and_topology():
    with pytest.raises(ValueError, match="at least two modalities"):
        _model(num_modalities=1)
    with pytest.raises(ValueError, match="must be positive"):
        _model(latent_dim=0)
    with pytest.raises(ValueError, match="TP must divide"):
        _model(parallelism=ParallelismConfig(tensor_parallel_degree=3))
    with pytest.raises(ValueError, match="integer modality IDs"):
        build_dispatch(torch.tensor([0.0, 1.5]), num_modalities=2)
    model = _model()
    with pytest.raises(ValueError, match="aligned packed"):
        model(**{**_pack(), "doc_ids": torch.zeros(11, dtype=torch.long)})


@pytest.fixture
def cpu_mesh(request):
    dp, cp, tp = getattr(request, "param", (4, 2, 2))
    world_size = dp * cp * tp
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=world_size)
    try:
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context = ParallelismContext(
                dp_replicate=1,
                dp_shard=dp,
                cp=cp,
                tp=tp,
                pp=1,
                ep=1,
                world_size=world_size,
                enable_sequence_parallel=False,
            )
            context.build_mesh()
            yield context
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cpu_mesh", [(2, 1, 1)], indirect=True)
def test_dp_local_mask_and_dispatch_with_typechecking(cpu_mesh):
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=2, enable_sequence_parallel=False
    )
    pack = _pack()
    model = _model(parallelism=parallelism)
    expected = model(**pack)
    tokens = pack.pop("tokens")
    annotate_replicated_parameters(model, cpu_mesh)
    with cpu_mesh.activate_spmd():
        model._parallelize(cpu_mesh)
        inputs, _, kwargs, _ = model.preprocess_inputs(
            {"input": tokens, "labels": tokens.clone(), **pack},
            parallelism_context=cpu_mesh,
            parallelism=parallelism,
        )
        with cpu_mesh.activate_spmd(typechecking=True):
            actual = model(inputs, **kwargs)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("cpu_mesh", [(1, 1, 2)], indirect=True)
def test_tp_reuses_a_model_selector_for_the_loss(cpu_mesh):
    parallelism = ParallelismConfig(
        tensor_parallel_degree=2, enable_sequence_parallel=False
    )
    model = _model(parallelism=parallelism)
    pack = _pack()
    tokens = pack.pop("tokens")
    selectors = {"modality_ids": pack["modality_ids"]}
    with cpu_mesh.activate_spmd():
        _, _, kwargs, losses = model.preprocess_inputs(
            {"input": tokens, "labels": tokens, "loss_kwargs": selectors, **pack},
            parallelism_context=cpu_mesh,
            parallelism=parallelism,
        )
    assert torch.equal(losses["modality_ids"], kwargs["modality_ids"])


def test_fsdp_and_tp_shard_actual_expert_weights(cpu_mesh):
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=4,
        context_parallel_degree=2,
        tensor_parallel_degree=2,
        enable_sequence_parallel=False,
    )
    model = _model(parallelism=parallelism)
    block = model.layers["0"]
    assert shard_placement_fn(block, dp_world_size=8)(
        block.attention.qkv.weight
    ) == Shard(1)
    assert (
        shard_placement_fn(block, dp_world_size=2)(block.attention.qkv.weight) is None
    )
    # Resolve actual TP shards before FSDP to check that the QKV split has
    # complete head triples, and both SwiGLU inputs cover the same features.
    original = deepcopy(block)
    annotate_replicated_parameters(model, cpu_mesh)
    with cpu_mesh.activate_spmd():
        model._parallelize(cpu_mesh)
        for path, dim in (
            ("attention.qkv", 1),
            ("attention.wo", 2),
            ("feed_forward.w1", 1),
            ("feed_forward.w3", 1),
            ("feed_forward.w2", 2),
        ):
            full = original.get_submodule(path).weight
            actual = block.get_submodule(path).weight
            assert torch.equal(actual, full.chunk(2, dim=dim)[0])
        model._apply_fsdp(
            parallelism_context=cpu_mesh,
            parallelism=parallelism,
            precision=PrecisionConfig(param_dtype="float32"),
        )
    for path in (
        "attention.qkv",
        "attention.wo",
        "feed_forward.w1",
        "feed_forward.w2",
        "feed_forward.w3",
    ):
        full = original.get_submodule(path).weight
        sharded = block.get_submodule(path).weight
        assert sharded.placements[0].dim == 1
        assert sharded.to_local().shape[0] == 2
        assert sharded.to_local().numel() == full.numel() // 16


def test_cp_permutation_preserves_layout_and_global_visibility(cpu_mesh):
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=4,
        context_parallel_degree=2,
        tensor_parallel_degree=2,
        enable_sequence_parallel=False,
        context_parallel_load_balancer=HeadTailCPLoadBalancer.Config(),
    )
    model = _model(parallelism=parallelism)
    index = torch.arange(512)
    pack = {
        "input": index % 32,
        "labels": (index + 1) % 32,
        "positions": index % 300,
        "latents": torch.randn(512, 4),
        "modality_ids": (index // 3) % 2,
        "doc_ids": index // 300,
        "split_ids": index // 5,
        "split_modes": (index // 5) % 3,
    }
    # Exercise the actual CP metadata hook without compiling a mask kernel in CI.
    with cpu_mesh.activate_spmd(), patch(
        "torchtitan.models.common.attention.cp_attention.create_attention_mask",
        create_block_mask,
    ):
        selectors = {
            "modality_ids": 1 - pack["modality_ids"],
            "targets": pack["latents"],
        }
        tokens, labels, kwargs, losses = model.preprocess_inputs(
            {**pack, "loss_kwargs": selectors},
            parallelism_context=cpu_mesh,
            parallelism=parallelism,
        )
    order = torch.cat((index[:128], index[-128:], index[128:384]))
    local = order[:256]
    assert torch.equal(tokens, pack["input"][local])
    assert torch.equal(labels, pack["labels"][local])
    metadata = kwargs.pop("attention_metadata")[AllGatherKVFlexInnerAttention]
    assert kwargs.keys() == pack.keys() - {"input", "labels"}
    assert losses.keys() == selectors.keys()
    for name, value in selectors.items():
        assert torch.equal(losses[name], value[local])
    for name, value in kwargs.items():
        assert torch.equal(value, pack[name][local])
    assert metadata.seq_lengths == (256, 512)
    visible = metadata.mask_mod(0, 0, index[:256, None], index)
    assert torch.equal(visible, _mask(pack)[local[:, None], order])
