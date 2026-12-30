# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.common.attention import materialize_mla_kv, sparse_indexer
from torchtitan.models.common.attention.sparse_indexer import (
    InnerIndexer,
    SparseIndexerLoss,
)
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.kimi_k3 import dsa
from torchtitan.models.kimi_k3.dsa import (
    AbsorbedKVProjection,
    AllGatherKVKimiSparseAttention,
    KimiSparseAttention,
)
from torchtitan.models.kimi_k3_1 import build_model_config


def _reference(
    q_THK,
    k_THK,
    v_THV,
    idx_q_TIE,
    idx_k_TE,
    idx_w_TI,
    *,
    topk,
    scale,
    lengths,
    padding_mask
):
    """Per-token sparse attention outputs and the summed indexer KL."""
    outputs_THV, losses = [], []
    start = 0
    for length in lengths:
        for local_t in range(length):
            token = start + local_t
            candidates = torch.arange(start, token + 1)
            dots_IC = torch.einsum("ie,ce->ic", idx_q_TIE[token], idx_k_TE[candidates])
            scores_C = (dots_IC.relu() * idx_w_TI[token, :, None]).sum(dim=0)
            scores_S, slots_S = scores_C.topk(min(topk, local_t + 1))
            selected = candidates[slots_S]
            logits_HS = (
                torch.einsum("hk,shk->hs", q_THK[token], k_THK[selected]) * scale
            )
            probs_HS = logits_HS.softmax(dim=-1)
            outputs_THV.append(torch.einsum("hs,shv->hv", probs_HS, v_THV[selected]))
            if not padding_mask[token]:
                teacher_S = probs_HS.detach().sum(dim=0)
                teacher_S = teacher_S / teacher_S.sum()
                student_log_S = scores_S.log_softmax(dim=-1)
                losses.append((teacher_S * (teacher_S.log() - student_log_S)).sum())
        start += length
    return torch.stack(outputs_THV), torch.stack(losses).sum()


@pytest.mark.parametrize("cp_size", [1, 2])
def test_sparse_attention_and_indexer_loss_match_oracle(cp_size: int) -> None:
    torch.manual_seed(19)
    lengths = [3, 5, 2]
    padding_mask = torch.tensor([False] * 8 + [True, True])
    q_THK, kv_c_normed_TL, k_shared_TR, idx_q_TIE, idx_k_TE, idx_w_TI = (
        torch.randn(*shape, dtype=torch.float64)
        for shape in ((10, 2, 6), (10, 14), (10, 2), (10, 3, 8), (10, 8), (10, 3))
    )
    idx_k_TE.abs_()
    idx_q_TIE[:, 0].abs_()
    main = (q_THK, kv_c_normed_TL, k_shared_TR)
    indexer = (idx_q_TIE, idx_k_TE, idx_w_TI)
    for tensor in main + indexer:
        tensor.requires_grad_()
    with patch.dict(AuxLoss._group_counts, clear=True), patch.dict(
        AuxLoss.group_acc, clear=True
    ):
        attention_type = (
            KimiSparseAttention if cp_size == 1 else AllGatherKVKimiSparseAttention
        )
        config = attention_type.Config(
            wkv_b=AbsorbedKVProjection.Config(
                kv_lora_rank=14, num_heads=2, qk_nope_head_dim=4, v_head_dim=5
            ),
            inner_indexer=InnerIndexer.Config(ratio=1, topk=3),
            impl="reference",
            aux_loss=SparseIndexerLoss.Config(
                coeff=0.01,
                reduce_mesh="loss",
                softmax_scale=0.173,
                num_heads=2,
            ),
        )
        attention = config.build().train()
        attention.wkv_b.double()
        with torch.no_grad():
            attention.wkv_b.weight.normal_()
        positions = torch.cat([torch.arange(length) for length in lengths]).int()
        metadata = config.build_attention_metadata(
            positions, padding_mask=padding_mask, max_context_length=10
        )
        local_len = 10 // cp_size
        outputs = []
        for cp_rank in range(cp_size):
            local = slice(cp_rank * local_len, (cp_rank + 1) * local_len)
            with patch.object(
                sparse_indexer,
                "spmd_mesh_group",
                side_effect=lambda axis: (
                    SimpleNamespace(size=lambda: cp_size)
                    if axis == MeshAxisName.CP
                    else None
                ),
            ), patch.object(
                sparse_indexer.dist, "get_rank", return_value=cp_rank
            ), patch.object(
                sparse_indexer, "_KEYS_PER_PAGE", 2
            ), patch.object(
                dsa,
                "cp_all_gather_tensors",
                return_value=(kv_c_normed_TL, k_shared_TR, idx_k_TE),
            ):
                outputs.append(
                    attention(
                        q_THK[local],
                        kv_c_normed_TL[local],
                        k_shared_TR[local],
                        idx_q_TIE=idx_q_TIE[local],
                        idx_k_TE=idx_k_TE[local],
                        idx_w_TI=idx_w_TI[local],
                        attention_metadata=(
                            metadata
                            if cp_size == 1
                            else attention.prepare_cp_metadata(
                                metadata, permutation=None
                            )
                        ),
                        scale=0.173,
                        aux_loss_denominator=torch.tensor(8.0),
                        padding_mask=padding_mask[local],
                    )
                )
        actual = torch.cat(outputs)
        kv_THP = F.linear(kv_c_normed_TL, attention.wkv_b.weight).unflatten(-1, (2, -1))
        k_THK, v_THV = materialize_mla_kv(q_THK, kv_THP, k_shared_TR)
        expected, expected_kl = _reference(
            q_THK,
            k_THK,
            v_THV,
            *indexer,
            topk=3,
            scale=0.173,
            lengths=lengths,
            padding_mask=padding_mask,
        )

        grad = torch.randn_like(actual)
        main += (attention.wkv_b.weight,)
        actual_grads = torch.autograd.grad(actual, main + indexer, grad)
        expected_grads = torch.autograd.grad(
            expected, main, grad, retain_graph=True
        ) + torch.autograd.grad(expected_kl * (0.01 / 8.0), indexer)

        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(
            actual_grads, expected_grads, strict=True
        ):
            torch.testing.assert_close(actual_grad, expected_grad)
        assert attention.aux_loss is not None
        torch.testing.assert_close(
            attention.aux_loss.instance_acc, (expected_kl.detach() / 8.0).float()
        )


def test_dsa_flops_index_every_key_and_attend_to_topk() -> None:
    def first_dsa(indexer_loss_coeff: float):
        return build_model_config(
            "debugmodel",
            parallelism=ParallelismConfig(),
            indexer_loss_coeff=indexer_loss_coeff,
        ).first_full_attention

    attention = first_dsa(indexer_loss_coeff=0.01)
    topk = attention.inner_attention.inner_indexer.topk
    positions = torch.tensor([0, topk])

    # Queries at positions 0 and topk have 1 and topk + 1 keys. Attention reads
    # 1 + topk of them. The indexer scores all topk + 2 without grad, and the
    # indexer loss recomputes the 1 + topk selected scores with grad; only that
    # backward counts, since its forward repeats the scoring.
    qk_head_dim = attention.qk_nope_head_dim + attention.qk_rope_head_dim
    index_dim = attention.indexer.num_index_heads * attention.indexer.index_head_dim
    attention_flops = (
        6 * attention.n_heads * (qk_head_dim + attention.v_head_dim) * (1 + topk)
    )
    scoring_flops = 2 * index_dim * (topk + 2)
    recompute_backward_flops = 4 * index_dim * (1 + topk)
    assert (
        attention.flops(positions)
        == attention_flops + scoring_flops + recompute_backward_flops
    )
    # Without the indexer loss, nothing recomputes the selected scores.
    assert (
        first_dsa(indexer_loss_coeff=0.0).flops(positions)
        == attention_flops + scoring_flops
    )
