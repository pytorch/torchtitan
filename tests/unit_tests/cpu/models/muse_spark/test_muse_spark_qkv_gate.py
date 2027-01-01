# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for native fused [Q, K, V, gate] packing in MuseSparkQKVLinear."""

import pytest
import torch
import torch.nn.functional as F
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.linear import ColumnParallelLinear, RowParallelLinear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.muse_spark.model import MuseSparkAttention, MuseSparkQKVLinear


class _IdentityInnerAttn(torch.nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw):
        return q


def test_muse_spark_native_fused_qkv_gate_matches_separate_and_validates() -> None:
    """Native [Q, K, V, gate] packing in MuseSparkQKVLinear matches separate
    q/k/v/gate projections in forward and backward (including wqkv.weight.grad)
    and rejects mis-sized wqkv."""
    dim, n_heads, n_kv_heads, head_dim = 32, 4, 2, 8
    heads_per_kv = n_heads // n_kv_heads

    with pytest.raises(ValueError, match="out_features"):
        MuseSparkQKVLinear.Config(
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv=ColumnParallelLinear.Config(
                in_features=dim, out_features=64, bias=False
            ),
        )

    fused = MuseSparkAttention.Config(
        dim=dim,
        rope=None,
        use_rope=False,
        scale_query_by=1.0,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        qkv_linear=MuseSparkQKVLinear.Config(
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv=ColumnParallelLinear.Config(
                in_features=dim, out_features=96, bias=False
            ),
        ),
        wo=RowParallelLinear.Config(in_features=dim, out_features=dim, bias=False),
        output_norm=RMSNorm.Config(normalized_shape=head_dim),
        inner_attention=FlexInnerAttention.Config(),
    ).build()
    fused.inner_attention = _IdentityInnerAttn()  # type: ignore[assignment]

    torch.manual_seed(7)
    wq = torch.randn(n_heads * head_dim, dim) * 0.05
    wk = torch.randn(n_kv_heads * head_dim, dim) * 0.05
    wv = torch.randn(n_kv_heads * head_dim, dim) * 0.05
    wgate = torch.randn(n_heads * head_dim, dim) * 0.05
    with torch.no_grad():
        packed = torch.cat(
            [
                wq.view(n_kv_heads, heads_per_kv, head_dim, dim),
                wk.view(n_kv_heads, 1, head_dim, dim),
                wv.view(n_kv_heads, 1, head_dim, dim),
                wgate.view(n_kv_heads, heads_per_kv, head_dim, dim),
            ],
            dim=1,
        ).reshape(-1, dim)
        fused.qkv_linear.wqkv.weight.copy_(packed)
        fused.wo.weight.normal_(0.0, 0.05)
        fused.output_norm.weight.normal_(0.0, 0.05)

    # Independent reference computation with separate projections
    wq_r = wq.clone().requires_grad_(True)
    wgate_r = wgate.clone().requires_grad_(True)
    wo_r = fused.wo.weight.detach().clone().requires_grad_(True)
    x_ref = torch.randn(5, dim, requires_grad=True)
    q_ref = F.linear(x_ref, wq_r).view(5, n_heads, head_dim)
    g_ref = F.linear(x_ref, wgate_r)
    out_ref = F.linear(
        fused.output_norm(q_ref).reshape(5, -1) * torch.sigmoid(g_ref), wo_r
    )
    out_ref.pow(2).mean().backward()

    try:
        LocalCompileConfig(
            regions=["muse_spark_attention_qk", "muse_spark_attention_output"]
        ).apply()
        x_fus = x_ref.detach().clone().requires_grad_(True)
        out_fus = fused(x_fus, None)
        out_fus.pow(2).mean().backward()
    finally:
        LocalCompileConfig(regions=[]).apply()

    torch.testing.assert_close(out_fus, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_fus.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fused.wo.weight.grad, wo_r.grad, rtol=1e-5, atol=1e-5)
    g_packed = fused.qkv_linear.wqkv.weight.grad.view(
        n_kv_heads, 2 * heads_per_kv + 2, head_dim, dim
    )
    torch.testing.assert_close(
        g_packed[:, :heads_per_kv].reshape(-1, dim), wq_r.grad, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        g_packed[:, heads_per_kv + 2 :].reshape(-1, dim),
        wgate_r.grad,
        rtol=1e-5,
        atol=1e-5,
    )
