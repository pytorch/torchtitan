# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import numpy as np
import pytest
import torch
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.deepseek_v4.mhc import HcPre
from torchtitan.models.deepseek_v4_1 import build_model_config
from torchtitan.models.deepseek_v4_1.attention import (
    CSA2InnerAttention,
    hierarchical_select,
)
from torchtitan.models.deepseek_v4_1.moe import Float32LimitedSwiGLU
from torchtitan.models.deepseek_v4_1.quantization import (
    fp4_activation,
    fp4_values,
    fp8_activation,
)


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_fp4_rounding_and_straight_through():
    values = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    expected = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    torch.testing.assert_close(fp4_values(values), expected, rtol=0, atol=0)
    torch.testing.assert_close(fp4_values(-values), -expected, rtol=0, atol=0)
    for quantizer in (
        fp4_activation,
        lambda x: fp4_activation(x, compressed_kv=True),
        fp8_activation,
    ):
        x = torch.randn(5, 64, requires_grad=True)
        y = quantizer(x)
        assert torch.isfinite(quantizer(torch.zeros_like(x))).all()
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)


def test_quantization_block_scales_against_scalar_oracle():
    x = torch.linspace(-3.0, 3.0, 64).reshape(2, 32)
    levels = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6])
    expected = np.empty_like(x.numpy())
    for row, block in enumerate(x.numpy()):
        scale = 2.0 ** np.ceil(np.log2(max(np.abs(block).max(), 6 * 2**-126) / 6))
        for col, value in enumerate(block):
            expected[row, col] = levels[np.abs(levels - value / scale).argmin()] * scale
    torch.testing.assert_close(
        fp4_activation(x), torch.from_numpy(expected), rtol=0, atol=0
    )

    # DeepSeek's kernels floor each block maximum before choosing the scale
    # (FP8: 1e-4; compressed KV: 6 * 2**-9). A power-of-two FP8 scale only
    # changes how values near zero round: under the floored scale they fall into
    # E4M3's subnormal range, so the block mixes small and near-zero values.
    tiny = torch.linspace(-4e-6, 3e-6, 32)
    tiny[::8] = torch.tensor([1e-9, -2.3e-9, 3.1e-9, -1.7e-9])
    tiny = tiny.reshape(1, 32)
    amax = tiny.abs().amax()
    for floor in (1e-4, None):
        bound = amax if floor is None else amax.clamp_min(floor)
        scale = 2.0 ** torch.ceil(torch.log2(bound / 448))
        rounded = (tiny / scale).to(torch.float8_e4m3fn).float() * scale
        if floor is not None:
            torch.testing.assert_close(fp8_activation(tiny), rounded, rtol=0, atol=0)
        else:
            assert not torch.equal(fp8_activation(tiny), rounded)
    tiny_kv = torch.linspace(-3e-3, 2e-3, 16).reshape(1, 16)
    for floor in (6 * 2**-9, None):
        bound = tiny_kv.abs().amax().clamp_min(floor or 0)
        scale = (bound / 6).to(torch.float8_e4m3fn).float()
        rounded = fp4_values(tiny_kv / scale) * scale
        if floor is not None:
            torch.testing.assert_close(
                fp4_activation(tiny_kv, compressed_kv=True), rounded, rtol=0, atol=0
            )
        else:
            assert not torch.equal(fp4_activation(tiny_kv, compressed_kv=True), rounded)


def test_single_pass_mhc_uses_incoming_coefficients():
    module = HcPre.Config(dim=8, hc_mult=4, sinkhorn_iters=3, norm_eps=1e-20).build()
    with torch.no_grad():
        module.hc_fn.normal_(std=0.1)
        module.hc_base.normal_(std=0.1)
        module.hc_scale.fill_(0.2)
    x = torch.randn(7, 4, 8, requires_grad=True)
    mixed, post, comb, pre = module(x)
    carried, carried_post, carried_comb, carried_pre = module(x, hc_pre=pre)
    torch.testing.assert_close(carried, mixed, rtol=0, atol=0)
    incoming = torch.zeros(7, 4)
    incoming[:, 2] = 1
    picked, picked_post, picked_comb, picked_pre = module(x, hc_pre=incoming)
    torch.testing.assert_close(picked, x[:, 2], rtol=0, atol=0)
    for outputs in (
        (carried_post, carried_comb, carried_pre),
        (picked_post, picked_comb, picked_pre),
    ):
        for actual, expected in zip(outputs, (post, comb, pre), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    (pre.sum() + post.sum() + comb.square().sum()).backward()
    assert x.grad.norm() > 0 and module.hc_fn.grad.norm() > 0


def test_bounded_swiglu_computes_in_fp32():
    bounded = Float32LimitedSwiGLU.Config(limit=10).build()
    gate = torch.linspace(-12, 12, 128, dtype=torch.bfloat16).requires_grad_()
    up = torch.linspace(12, -12, 128, dtype=torch.bfloat16).requires_grad_()
    expected_gate = gate.detach().clone().requires_grad_()
    expected_up = up.detach().clone().requires_grad_()
    expected = (
        F.silu(expected_gate.float().clamp(max=10)) * expected_up.float().clamp(-10, 10)
    ).to(torch.bfloat16)
    actual = bounded._activation_fn(gate, up)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(gate.grad, expected_gate.grad, rtol=0, atol=0)
    torch.testing.assert_close(up.grad, expected_up.grad, rtol=0, atol=0)


def test_engram_hash_boundaries_and_reference_rng():
    config = build_model_config(
        "debugmodel",
        parallelism=ParallelismConfig(),
        seq_len=16,
    )
    hasher = config.engram_hash.build()
    hasher.init_states()
    tokens = torch.tensor([8, 9, 10, 11, 12, 13, 14])
    positions = torch.tensor([0, 1, 2, 0, 1, 2, 3])
    alive = torch.tensor([True, True, False, True, True, True, True])
    hashes = hasher(tokens, positions, token_mask_T=alive)
    expected = torch.empty_like(hashes)
    for layer_index, layer_id in enumerate(config.engram_layer_ids):
        bound = (np.iinfo(np.int64).max // config.vocab_size) // 2
        multipliers = (
            np.random.default_rng(10007 * layer_id).integers(
                0, bound, 4, dtype=np.int64
            )
            * 2
            + 1
        )
        primes = config.engram_hash.primes[layer_index]
        for token_index in range(tokens.numel()):
            rolling, blocked, offset, columns = 0, False, 0, []
            for lookback in range(4):
                blocked |= (
                    positions[token_index] < lookback
                    or not alive[max(token_index - lookback, 0)]
                )
                source = 2 if blocked else int(tokens[token_index - lookback])
                rolling ^= source * int(multipliers[lookback])
                if lookback:
                    for prime in primes[lookback - 1]:
                        columns.append(rolling % prime + offset)
                        offset += prime
            expected[token_index, layer_index] = torch.tensor(columns)
    torch.testing.assert_close(hashes, expected, rtol=0, atol=0)
    isolated = hasher(tokens[3:], torch.arange(4), token_mask_T=alive[3:])
    torch.testing.assert_close(hashes[3:], isolated, rtol=0, atol=0)


def _ratio_one_pool(num_tokens):
    config = CSA2InnerAttention.Config(
        window_size=1, compress_ratio=1, softmax_scale=1.0, index_topk=1
    )
    return config.build_attention_metadata(torch.arange(num_tokens)).pools[1]


def test_candidate_hierarchy_matches_dense_scores_and_pins_recent_block():
    torch.manual_seed(3)
    q, keys, weights = torch.randn(11, 2, 8), torch.randn(11, 8), torch.rand(11, 2)
    positions = torch.arange(11)
    indices, candidates = hierarchical_select(
        q,
        keys,
        weights,
        positions,
        topk=3,
        ratio=1,
        num_candidate_blocks=2,
        block_size=2,
        attention_metadata=_ratio_one_pool(11),
        chunk_size=3,
    )
    scores = (torch.einsum("thd,kd->thk", q, keys).relu() * weights[:, :, None]).sum(1)
    for token in range(11):
        valid_indices = indices[token][indices[token] >= 0].long()
        expected_scores = (
            scores[token, : token + 1].topk(min(3, token + 1)).values.sort().values
        )
        torch.testing.assert_close(
            scores[token, valid_indices].sort().values, expected_scores
        )
        valid_candidates = candidates[token][candidates[token] >= 0]
        assert token in valid_candidates and (valid_candidates <= token).all()
        assert valid_candidates.unique().numel() == valid_candidates.numel()
    reindex_q = torch.randn_like(q)
    bounded, _ = hierarchical_select(
        reindex_q,
        keys,
        weights,
        positions,
        topk=3,
        ratio=1,
        candidates_TC=candidates,
        block_size=2,
        attention_metadata=_ratio_one_pool(11),
        chunk_size=4,
    )
    bounded_scores = (
        torch.einsum("thd,kd->thk", reindex_q, keys).relu() * weights[:, :, None]
    ).sum(1)
    for token in range(11):
        pool = candidates[token][candidates[token] >= 0].long()
        picked = bounded[token][bounded[token] >= 0].long()
        assert torch.isin(picked, pool).all()
        torch.testing.assert_close(
            bounded_scores[token, picked].sort().values,
            bounded_scores[token, pool].topk(min(3, pool.numel())).values.sort().values,
        )


def test_full_index_selection_matches_dense_topk_for_tied_scores():
    query, keys = torch.zeros(32, 2, 8), torch.zeros(32, 8)
    positions = torch.arange(32)
    indices, _ = hierarchical_select(
        query,
        keys,
        torch.ones(32, 2),
        positions,
        topk=4,
        ratio=1,
        block_size=8,
        attention_metadata=_ratio_one_pool(32),
    )
    scores = torch.zeros(32, 32).masked_fill(
        torch.arange(32)[None] > positions[:, None],
        -torch.inf,
    )
    expected = scores.topk(4, sorted=False).indices.sort(-1).values
    expected = expected.masked_fill(expected > positions[:, None], -1).int()
    torch.testing.assert_close(indices, expected, rtol=0, atol=0)
