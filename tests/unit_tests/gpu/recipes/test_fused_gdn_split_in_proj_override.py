# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest
import spmd_types as spmd
import torch
from spmd_types.checker import typecheck
from torch.distributed.device_mesh import init_device_mesh

from torchtitan.config import OverrideConfig, apply_overrides
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.spmd_types import set_current_spmd_mesh
from torchtitan.models.common.attention.gdn import GDN, _split_grouped_in_proj
from torchtitan.models.common.decoder_sharding import dense_activation_placement
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan_recipes.overrides.fused_gdn_split_in_proj import (
    FusedGDNSplitInProj,
    fused_gdn_split_in_proj_op,
    fused_split_grouped_in_proj,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _split_sizes(
    key_head_dim: int, value_head_dim: int, heads_per_key: int
) -> list[int]:
    vd = heads_per_key * value_head_dim
    return [key_head_dim, key_head_dim, vd, vd, heads_per_key, heads_per_key]


@pytest.mark.parametrize(
    "num_groups, key_head_dim, value_head_dim, heads_per_key, dtype",
    [
        (1, 128, 128, 1, torch.bfloat16),
        (4, 128, 128, 3, torch.bfloat16),
        (16, 128, 128, 4, torch.bfloat16),
        (4, 128, 128, 3, torch.float16),
        (4, 128, 128, 3, torch.float32),
    ],
    ids=[
        "g1_hpk1_bf16",
        "g4_hpk3_bf16",
        "g16_hpk4_bf16",
        "g4_hpk3_fp16",
        "g4_hpk3_fp32",
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 7, 129])
def test_fused_split_grouped_in_proj_matches_reference_bitwise(
    num_groups: int,
    key_head_dim: int,
    value_head_dim: int,
    heads_per_key: int,
    dtype: torch.dtype,
    num_tokens: int,
) -> None:
    torch.manual_seed(42)
    sizes = _split_sizes(key_head_dim, value_head_dim, heads_per_key)
    x_ref = torch.randn(
        num_tokens,
        num_groups * sum(sizes),
        device="cuda",
        dtype=dtype,
        requires_grad=True,
    )
    x_fused = x_ref.detach().clone().requires_grad_(True)

    ref_outs = _split_grouped_in_proj(x_ref, sizes, value_head_dim)
    fused_outs = fused_split_grouped_in_proj(
        x_fused, key_head_dim, value_head_dim, heads_per_key
    )

    for fused_out, ref_out in zip(fused_outs, ref_outs, strict=True):
        assert fused_out.is_contiguous()
        assert torch.equal(fused_out, ref_out)

    grads = [torch.randn_like(out) for out in ref_outs]
    torch.autograd.backward(ref_outs, grads)
    torch.autograd.backward(fused_outs, grads)
    assert torch.equal(x_fused.grad, x_ref.grad)


def test_fused_split_grouped_in_proj_partial_none_grads_and_strided_inputs() -> None:
    torch.manual_seed(7)
    sizes = _split_sizes(128, 128, 3)
    total_channels = 4 * sum(sizes)
    # Non-unit inner stride exercises _with_unit_last_stride's .contiguous() branch;
    # row-strided grad_a exercises non-default row strides.
    base_ref = torch.randn(7, total_channels * 2, device="cuda", dtype=torch.bfloat16)
    base_fused = base_ref.clone()
    x_ref = base_ref[:, ::2].requires_grad_(True)
    x_fused = base_fused[:, ::2].requires_grad_(True)

    ref_outs = _split_grouped_in_proj(x_ref, sizes, 128)
    fused_outs = fused_split_grouped_in_proj(x_fused, 128, 128, 3)
    grad_a = torch.randn(14, ref_outs[1].shape[1], device="cuda", dtype=torch.bfloat16)[
        ::2
    ]
    grad_gate = torch.randn_like(ref_outs[3])

    torch.autograd.backward((ref_outs[1], ref_outs[3]), (grad_a, grad_gate))
    torch.autograd.backward((fused_outs[1], fused_outs[3]), (grad_a, grad_gate))
    assert torch.equal(x_fused.grad, x_ref.grad)


def test_fused_split_grouped_in_proj_empty_batch() -> None:
    sizes = _split_sizes(128, 128, 3)
    x = torch.empty(
        0, 4 * sum(sizes), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    qkv, a, b, gate = fused_split_grouped_in_proj(x, 128, 128, 3)
    assert qkv.shape == (0, 4 * (128 + 128 + 384))
    assert a.shape == (0, 4 * 3)
    assert b.shape == (0, 4 * 3)
    assert gate.shape == (0, 4 * 3, 128)
    (qkv.sum() + a.sum() + b.sum() + gate.sum()).backward()
    assert x.grad is not None and x.grad.shape == x.shape


def test_fused_split_grouped_in_proj_compile_fullgraph_dynamic_and_opcheck() -> None:
    torch.manual_seed(13)
    sizes = _split_sizes(128, 128, 4)
    total_channels = 4 * sum(sizes)
    x_check = torch.randn(
        17, total_channels, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    torch.library.opcheck(
        fused_gdn_split_in_proj_op, (x_check, 128, 128, 4)
    )

    @torch.compile(fullgraph=True)
    def compiled_split(x: torch.Tensor):
        return fused_gdn_split_in_proj_op(x, 128, 128, 4)

    for num_tokens in (16, 135):
        x_ref = torch.randn(
            num_tokens,
            total_channels,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        x_cmp = x_ref.detach().clone().requires_grad_(True)
        torch._dynamo.mark_dynamic(x_cmp, 0)

        ref_outs = _split_grouped_in_proj(x_ref, sizes, 128)
        cmp_outs = compiled_split(x_cmp)
        for got, want in zip(cmp_outs, ref_outs, strict=True):
            assert torch.equal(got, want)

        grads = [torch.randn_like(out) for out in ref_outs]
        torch.autograd.backward(ref_outs, grads)
        torch.autograd.backward(cmp_outs, grads)
        assert torch.equal(x_cmp.grad, x_ref.grad)


def test_fused_split_grouped_in_proj_cuda_graph() -> None:
    torch.manual_seed(11)
    sizes = _split_sizes(128, 128, 4)
    x = torch.randn(16, 16 * sum(sizes), device="cuda", dtype=torch.bfloat16)
    warmup_stream = torch.cuda.Stream()
    with torch.cuda.stream(warmup_stream):
        fused_split_grouped_in_proj(x, 128, 128, 4)
    torch.cuda.current_stream().wait_stream(warmup_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused_split_grouped_in_proj(x, 128, 128, 4)

    x.normal_()
    graph.replay()
    expected = _split_grouped_in_proj(x, sizes, 128)
    for got, want in zip(captured, expected, strict=True):
        assert torch.equal(got, want)


def test_fused_split_grouped_in_proj_spmd_typecheck_plumbing(tmp_path: Path) -> None:
    import torch.distributed as dist

    was_init = dist.is_initialized()
    if not was_init:
        dist.init_process_group(
            "gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1
        )
    try:
        mesh = init_device_mesh("cuda", (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"))
        sizes = _split_sizes(128, 128, 3)
        x = torch.randn(
            8, 4 * sum(sizes), device="cuda", dtype=torch.bfloat16
        ).requires_grad_(True)
        tp_s1 = dense_activation_placement(tp=spmd.S(1), cp=spmd.S(0))
        with set_current_spmd_mesh(mesh), typecheck(local=False):
            spmd.assert_type(x, tp_s1)
            qkv, a, b, gate = fused_split_grouped_in_proj(x, 128, 128, 3)
            spmd.assert_type(qkv, tp_s1)
            spmd.assert_type(a, tp_s1)
            spmd.assert_type(b, tp_s1)
            spmd.assert_type(
                gate,
                {"dp": spmd.V, "cp": spmd.S(0), "tp": spmd.S(1)},
                partition_spec=spmd.PartitionSpec(("dp", "cp"), "tp", None),
            )
            (a.sum() + gate.sum()).backward()
            assert x.grad is not None
    finally:
        if not was_init:
            dist.destroy_process_group()


def test_override_replaces_every_gdn_and_matches_stock_gdn_bitwise() -> None:
    torch.manual_seed(17)
    stock_model = build_model_config("debugmodel", parallelism=ParallelismConfig())
    fused_model = build_model_config("debugmodel", parallelism=ParallelismConfig())
    apply_overrides(
        OverrideConfig(
            imports=[
                "torchtitan_recipes.overrides.fused_gdn_split_in_proj."
                "fused_gdn_split_in_proj"
            ]
        ),
        fused_model,
    )
    gdns = [gdn for _, gdn, *_ in fused_model.traverse(GDN.Config)]
    assert gdns and all(type(gdn) is FusedGDNSplitInProj.Config for gdn in gdns)

    # All GDN layers in debugmodel share identical shapes; verify the first layer.
    stock_gdn_cfg = next(gdn for _, gdn, *_ in stock_model.traverse(GDN.Config))
    fused_gdn_cfg = gdns[0]
    stock_gdn = stock_gdn_cfg.build().to(device="cuda", dtype=torch.bfloat16)
    fused_gdn = fused_gdn_cfg.build().to(device="cuda", dtype=torch.bfloat16)
    assert type(fused_gdn) is FusedGDNSplitInProj
    stock_gdn.init_states()
    fused_gdn.load_state_dict(stock_gdn.state_dict())

    x_stock = torch.randn(
        135,
        stock_gdn_cfg.in_proj.in_features,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    x_fused = x_stock.detach().clone().requires_grad_(True)
    y_stock = stock_gdn(x_stock)
    y_fused = fused_gdn(x_fused)
    assert torch.equal(y_fused, y_stock)

    grad_out = torch.randn_like(y_stock)
    y_stock.backward(grad_out)
    y_fused.backward(grad_out)
    assert torch.equal(x_fused.grad, x_stock.grad)
    assert torch.equal(fused_gdn.in_proj.weight.grad, stock_gdn.in_proj.weight.grad)
