# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.mixture_of_transformers import build_model_config
from torchtitan.experiments.mixture_of_transformers.model import model as decoder
from torchtitan.experiments.mixture_of_transformers.model.attention_mask import (
    build_attention_mask,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA FlexAttention")
def test_narrow_heads_match_sdpa():
    """The README's 8-wide heads must retain their scale through FlexAttention."""
    torch.manual_seed(42)
    model = build_model_config(
        parallelism=ParallelismConfig(),
        dim=32,
        hidden_dim=64,
        num_heads=4,
        num_layers=1,
        vocab_size=128,
        latent_dim=8,
        max_context_length=256,
    ).build()
    model.init_states()
    attention = model.layers["0"].attention.cuda()
    positions = torch.arange(7, device="cuda")
    modes = torch.tensor([0, 1, 1, 0, 2, 2, 0], device="cuda")
    splits = torch.tensor([0, 1, 1, 2, 3, 3, 4], device="cuda")
    docs = torch.zeros_like(splits)
    dispatch = decoder.build_dispatch((modes != 0).long(), num_modalities=2)
    x = torch.randn(7, 32, device="cuda", requires_grad=True)
    grad = torch.randn_like(x)

    def run(block_size):
        mask = build_attention_mask(docs, splits, modes, block_size=block_size)
        out = attention(x, dispatch=dispatch, positions=positions, mask=mask)
        return out, *torch.autograd.grad(out, (x, attention.qkv.weight), grad)

    torch.testing.assert_close(run(128), run(None), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA bfloat16")
def test_modality_norm_accumulates_repeated_rows():
    norm = (
        decoder.ModalityNorm.Config(dim=32, num_modalities=2).build().cuda().bfloat16()
    )
    torch.nn.init.ones_(norm.weight)
    ids = torch.arange(2, device="cuda").repeat_interleave(1024)
    dispatch = decoder.build_dispatch(ids, num_modalities=2)
    x = torch.ones(2048, 32, dtype=torch.bfloat16, device="cuda")
    norm(x, dispatch=dispatch).sum().backward()
    # Every normalized row is one. A bf16 atomic sum stalls at 256.
    torch.testing.assert_close(
        norm.weight.grad, torch.full_like(norm.weight, 1024), rtol=0, atol=0
    )
