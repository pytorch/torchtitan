# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parity unit tests for fused MoE Triton kernels and in-place online-softmax CE kernels.

Purpose and Design Rationale
----------------------------
Verifies bit-tight numerical parity between ``compiler/fused_moe_ops.py`` kernels (Triton
on CUDA, exact PyTorch fallback on CPU) and reference PyTorch autograd implementations:
1. ``fused_gated_act_fwd`` and ``fused_gated_act_bwd`` across SiLU, GELU (tanh), GELU (erf),
   and ReLU activations.
2. ``fused_gather_weighted_combine_fwd``, ``fused_gather_sum_bwd``, and
   ``fused_combine_bwd_prep`` against reference scatter-add autograd.
3. ``fused_ce_chunk_loss_sum`` and ``fused_ce_chunk_grad_inplace`` against FP32
   ``F.cross_entropy`` including ``ignore_index=-100`` rows.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.compiler.aot_blocks import (
    _make_ep_overlap_inductor_backend,
)
from torchtitan.distributed.execution_plan.compiler.fused_conv1d_ops import (
    fuse_causal_conv1d_graph,
    fused_causal_conv1d,
)
from torchtitan.distributed.execution_plan.compiler.fused_moe_ops import (
    compute_ep_block_permute_table,
    fused_ce_chunk_grad_inplace,
    fused_ce_chunk_loss_and_grad_inplace,
    fused_ce_chunk_loss_sum,
    fused_combine_bwd_prep,
    fused_dispatch_gather_and_inv_order,
    fused_ep_block_permute,
    fused_gated_act_bwd,
    fused_gated_act_bwd_with_act,
    fused_gated_act_fwd,
    fused_gather_sum_bwd,
    fused_gather_weighted_combine_fwd,
    fused_quantize_fp8_rowwise,
)
from torchtitan.distributed.execution_plan.parallel.ep import LocalGrouped3dExpertsShard
from torchtitan.distributed.execution_plan.parallel.ep_ops import get_ep_op_registry
from torchtitan.distributed.execution_plan.precision import (
    Fp8Linear,
    apply_selective_low_precision,
)
from torchtitan.distributed.execution_plan.compiler.kernel_registry import (
    chunked_linear_cross_entropy_fwd_bwd,
)


def _test_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


@pytest.mark.parametrize(
    "act_fn",
    [
        F.silu,
        nn.GELU(approximate="tanh"),
        nn.GELU(approximate="none"),
        F.relu,
    ],
)
def test_fused_gated_act_fwd_and_bwd_parity(act_fn) -> None:
    """Verify fused gated-activation forward and backward match PyTorch autograd."""
    dev = _test_device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.manual_seed(11)

    gate_up_ref = torch.randn(37, 2 * 130, device=dev, dtype=dtype, requires_grad=True)
    grad_act = torch.randn(37, 130, device=dev, dtype=dtype)

    g, u = gate_up_ref.chunk(2, dim=-1)
    act_ref = act_fn(g) * u
    act_ref.backward(grad_act)

    act_got = fused_gated_act_fwd(gate_up_ref.detach(), act_fn)
    grad_gu_got = fused_gated_act_bwd(gate_up_ref.detach(), grad_act, act_fn)

    assert torch.allclose(act_got, act_ref.detach(), atol=atol, rtol=atol)
    assert gate_up_ref.grad is not None
    assert torch.allclose(grad_gu_got, gate_up_ref.grad, atol=atol, rtol=atol)


def test_fused_gather_combine_and_bwd_prep_parity() -> None:
    """Verify atomic-free gather-combine fwd/bwd and combine-bwd prep match scatter autograd."""
    dev = _test_device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.manual_seed(23)

    num_tokens, top_k, dim = 29, 8, 96
    returned = torch.randn(num_tokens * top_k, dim, device=dev, dtype=dtype, requires_grad=True)
    topk_weights = F.softmax(torch.randn(num_tokens, top_k, device=dev, dtype=torch.float32), dim=-1).requires_grad_(True)
    send_order = torch.randperm(num_tokens * top_k, device=dev, dtype=torch.long)
    inv_order = torch.empty_like(send_order)
    inv_order.scatter_(0, send_order, torch.arange(send_order.numel(), device=dev, dtype=torch.long))
    inv_order_2d = inv_order.view(num_tokens, top_k)

    flat_tok_ids = torch.arange(num_tokens, device=dev, dtype=torch.long).unsqueeze(1).expand(num_tokens, top_k).reshape(-1)
    sorted_token_ids = flat_tok_ids.index_select(0, send_order)
    sorted_weights = topk_weights.reshape(-1).index_select(0, send_order)

    # Reference scatter-add forward + backward
    weighted_ref = returned * sorted_weights.to(dtype=dtype).unsqueeze(-1)
    out_ref = returned.new_zeros((num_tokens, dim))
    out_ref.index_add_(0, sorted_token_ids, weighted_ref)
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)

    # Fused kernels
    out_got = fused_gather_weighted_combine_fwd(returned.detach(), inv_order_2d, topk_weights.detach())
    assert torch.allclose(out_got, out_ref.detach(), atol=atol, rtol=atol)

    grad_ret_got, grad_sw_got = fused_combine_bwd_prep(
        grad_out,
        sorted_token_ids,
        sorted_weights.detach(),
        returned.detach(),
        topk_weights.dtype,
    )
    grad_fw = torch.empty_like(grad_sw_got)
    grad_fw.index_copy_(0, send_order, grad_sw_got)
    grad_tw_got = grad_fw.view_as(topk_weights)

    grad_ret_fused, grad_fw_fused = fused_combine_bwd_prep(
        grad_out,
        sorted_token_ids,
        sorted_weights.detach(),
        returned.detach(),
        topk_weights.dtype,
        send_order=send_order,
    )
    assert torch.allclose(grad_ret_fused, grad_ret_got, atol=atol, rtol=atol)
    assert torch.allclose(grad_fw_fused.view_as(topk_weights), grad_tw_got, atol=1e-5, rtol=1e-5)

    assert returned.grad is not None and topk_weights.grad is not None
    assert torch.allclose(grad_ret_got, returned.grad, atol=atol, rtol=atol)
    # `fused_combine_bwd_prep` accumulates the D-dim dot product in FP32 (more accurate
    # than BF16 autograd), so compare against the exact FP32 dot product.
    grad_sw_fp32_ref = (
        grad_out.float().index_select(0, sorted_token_ids) * returned.detach().float()
    ).sum(dim=-1)
    grad_tw_fp32_ref = torch.empty_like(grad_sw_fp32_ref)
    grad_tw_fp32_ref.index_copy_(0, send_order, grad_sw_fp32_ref)
    grad_tw_fp32_ref = grad_tw_fp32_ref.view_as(topk_weights)
    assert torch.allclose(grad_tw_got, grad_tw_fp32_ref, atol=1e-4, rtol=1e-4)

    # Gather-sum backward parity vs index_add_
    grad_x_ref = grad_ret_got.new_zeros((num_tokens, dim))
    grad_x_ref.index_add_(0, sorted_token_ids, grad_ret_got)
    grad_x_got = fused_gather_sum_bwd(grad_ret_got, inv_order_2d)
    assert torch.allclose(grad_x_got, grad_x_ref, atol=atol, rtol=atol)


def test_fused_ce_chunk_loss_and_inplace_grad_parity() -> None:
    """Verify in-place online-softmax CE chunk loss and gradient match FP32 F.cross_entropy."""
    dev = _test_device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.manual_seed(31)

    C, V = 17, 5003
    logits = torch.randn(C, V, device=dev, dtype=dtype, requires_grad=True)
    targets = torch.randint(0, V, (C,), device=dev, dtype=torch.long)
    targets[3] = -100
    targets[11] = -100
    valid = int((targets != -100).sum().item())

    loss_ref = F.cross_entropy(logits.float(), targets, ignore_index=-100, reduction="sum")
    (loss_ref / float(valid)).backward()

    loss_got = fused_ce_chunk_loss_sum(logits.detach(), targets, ignore_index=-100)
    assert torch.allclose(loss_got, loss_ref.detach(), atol=1e-2 if dtype == torch.bfloat16 else 1e-4, rtol=1e-3)

    scale = torch.tensor(1.0 / float(valid), dtype=torch.float32, device=dev)
    grad_got = fused_ce_chunk_grad_inplace(logits.detach().clone(), targets, scale, ignore_index=-100)
    assert logits.grad is not None
    assert torch.allclose(grad_got, logits.grad, atol=atol, rtol=atol)

    loss_single, grad_single = fused_ce_chunk_loss_and_grad_inplace(
        logits.detach().clone(), targets, scale, ignore_index=-100
    )
    assert torch.allclose(
        loss_single, loss_ref.detach(), atol=1e-2 if dtype == torch.bfloat16 else 1e-4, rtol=1e-3
    )
    assert torch.allclose(grad_single, logits.grad, atol=atol, rtol=atol)


def test_chunked_linear_cross_entropy_single_pass_fwd_bwd_parity() -> None:
    """Verify single-pass chunked LM-head + CE matches reference autograd loss and grads."""
    dev = _test_device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    atol = 3e-2 if dtype == torch.bfloat16 else 1e-4
    torch.manual_seed(41)

    B, S, D, V = 2, 13, 64, 1031
    hidden_ref = torch.randn(B, S, D, device=dev, dtype=dtype, requires_grad=True)
    weight_ref = torch.randn(V, D, device=dev, dtype=dtype, requires_grad=True)
    bias_ref = torch.randn(V, device=dev, dtype=dtype, requires_grad=True)
    targets = torch.randint(0, V, (B, S), device=dev, dtype=torch.long)
    targets[0, 2] = -100
    targets[1, 7] = -100

    logits_ref = F.linear(hidden_ref, weight_ref, bias_ref)
    loss_ref = F.cross_entropy(
        logits_ref.float().reshape(-1, V),
        targets.reshape(-1),
        ignore_index=-100,
    )
    (loss_ref * 0.25).backward()

    grad_out = torch.tensor(0.25, dtype=torch.float32, device=dev)
    loss_got, valid_cnt, grad_h, grad_w, grad_b = chunked_linear_cross_entropy_fwd_bwd(
        hidden_ref.detach(),
        weight_ref.detach(),
        targets,
        grad_out,
        bias=bias_ref.detach(),
        chunk_size=7,
        ignore_index=-100,
        need_grad_h=True,
        need_grad_w=True,
        need_grad_b=True,
    )
    assert valid_cnt == B * S - 2
    assert torch.allclose(loss_got, loss_ref.detach(), atol=atol, rtol=1e-3)
    assert grad_h is not None and hidden_ref.grad is not None
    assert grad_w is not None and weight_ref.grad is not None
    assert grad_b is not None and bias_ref.grad is not None
    assert torch.allclose(grad_h, hidden_ref.grad, atol=atol, rtol=atol)
    assert torch.allclose(grad_w, weight_ref.grad, atol=atol, rtol=atol)
    assert torch.allclose(grad_b, bias_ref.grad, atol=atol, rtol=atol)


@pytest.mark.parametrize("kernel_size", [3, 4])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_fused_causal_conv1d_fwd_bwd_parity(
    kernel_size: int,
    use_bias: bool,
    activation: str | None,
) -> None:
    """Verify fused Triton causal depthwise conv1d (+ bias + SiLU) matches PyTorch F.conv1d."""
    dev = _test_device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    atol = 3e-2 if dtype == torch.bfloat16 else 1e-4
    torch.manual_seed(53)

    B, D, S = 2, 37, 263
    x_ref = torch.randn(B, D, S, device=dev, dtype=dtype, requires_grad=True)
    w_ref = torch.randn(D, kernel_size, device=dev, dtype=dtype, requires_grad=True)
    b_ref = torch.randn(D, device=dev, dtype=dtype, requires_grad=True) if use_bias else None

    out_ref = F.conv1d(
        x_ref,
        w_ref.unsqueeze(1),
        bias=b_ref,
        padding=kernel_size - 1,
        groups=D,
    )[:, :, :S]
    if activation == "silu":
        out_ref = F.silu(out_ref)
    dy = torch.randn_like(out_ref)
    out_ref.backward(dy)

    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(True)
    b_got = b_ref.detach().clone().requires_grad_(True) if b_ref is not None else None
    out_got = fused_causal_conv1d(x_got, w_got, bias=b_got, activation=activation)
    out_got.backward(dy)

    assert torch.allclose(out_got, out_ref.detach(), atol=atol, rtol=atol)
    assert x_got.grad is not None and x_ref.grad is not None
    assert w_got.grad is not None and w_ref.grad is not None
    assert torch.allclose(x_got.grad, x_ref.grad, atol=atol, rtol=atol)
    dw_atol = 8e-2 if dtype == torch.bfloat16 else 1e-4
    assert torch.allclose(w_got.grad, w_ref.grad, atol=dw_atol, rtol=atol)
    if b_ref is not None:
        assert b_got is not None and b_got.grad is not None and b_ref.grad is not None
        assert torch.allclose(b_got.grad, b_ref.grad, atol=dw_atol, rtol=atol)


@pytest.mark.parametrize("idiom", ["crop_silu", "left_pad_nosilu", "hf_kwarg_conv1d_silu"])
def test_fx_fused_causal_conv1d_pass_and_compile_parity(idiom: str) -> None:
    """Verify FusedCausalConv1dPass rewrites all causal conv1d idioms with exact grad parity."""
    device = _test_device()
    torch.manual_seed(91 if idiom == "crop_silu" else (92 if idiom == "left_pad_nosilu" else 93))
    B, D, S, K = 2, 16, 64, 4

    class _CausalConvBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(
                D,
                D,
                kernel_size=K,
                padding=K - 1 if idiom != "left_pad_nosilu" else 0,
                groups=D,
                bias=(idiom != "left_pad_nosilu"),
            )
            self.act = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if idiom == "crop_silu":
                y = self.conv(x)[:, :, : x.shape[-1]]
                return F.silu(y)
            if idiom == "hf_kwarg_conv1d_silu":
                w_2d = self.conv.weight.squeeze(1)
                y = F.conv1d(
                    x.to(w_2d.dtype),
                    weight=w_2d.unsqueeze(1),
                    bias=self.conv.bias,
                    padding=K - 1,
                    groups=D,
                )[:, :, : x.shape[-1]]
                return self.act(y).to(x.dtype)
            x_pad = F.pad(x, (K - 1, 0))
            return self.conv(x_pad)

    mod_ref = _CausalConvBlock().to(device=device, dtype=torch.float32)
    mod_got = _CausalConvBlock().to(device=device, dtype=torch.float32)
    mod_got.load_state_dict(mod_ref.state_dict())

    fusion_counts: list[int] = []
    inner_backend = _make_ep_overlap_inductor_backend("AotInductorEager")

    def _recording_backend(gm: torch.fx.GraphModule, example_inputs: list[object]) -> object:
        fusion_counts.append(fuse_causal_conv1d_graph(gm))
        return inner_backend(gm, example_inputs)

    x_ref = torch.randn(B, D, S, device=device, dtype=torch.float32, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(B, D, S, device=device, dtype=torch.float32)

    out_ref = mod_ref(x_ref)
    out_ref.backward(dy)

    compiled = torch.compile(mod_got, backend=_recording_backend, fullgraph=True, dynamic=False)
    out_got = compiled(x_got)
    out_got.backward(dy)

    assert fusion_counts and fusion_counts[0] == 1, f"Expected 1 causal conv1d fusion, got {fusion_counts}"
    assert torch.allclose(out_got, out_ref, atol=1e-4, rtol=1e-4)
    assert x_got.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_got.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert mod_got.conv.weight.grad is not None and mod_ref.conv.weight.grad is not None
    assert torch.allclose(mod_got.conv.weight.grad, mod_ref.conv.weight.grad, atol=1e-4, rtol=1e-4)
    if mod_ref.conv.bias is not None:
        assert mod_got.conv.bias is not None
        assert mod_got.conv.bias.grad is not None and mod_ref.conv.bias.grad is not None
        assert torch.allclose(mod_got.conv.bias.grad, mod_ref.conv.bias.grad, atol=1e-4, rtol=1e-4)


def test_fused_gated_act_bwd_with_act_and_dispatch_gather_parity() -> None:
    """Verify fused_gated_act_bwd_with_act and fused_dispatch_gather_and_inv_order parity."""
    device = _test_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.manual_seed(101)

    gate_up = torch.randn(37, 256, device=device, dtype=dtype)
    grad_act = torch.randn(37, 128, device=device, dtype=dtype)
    grad_gu_ref = fused_gated_act_bwd(gate_up, grad_act, F.silu)
    act_ref = fused_gated_act_fwd(gate_up, F.silu)
    grad_gu_got, act_got = fused_gated_act_bwd_with_act(gate_up, grad_act, F.silu)
    assert torch.allclose(grad_gu_got, grad_gu_ref, atol=atol, rtol=atol)
    assert torch.allclose(act_got, act_ref, atol=atol, rtol=atol)

    num_tokens, top_k, dim = 48, 4, 192
    x = torch.randn(num_tokens, dim, device=device, dtype=dtype)
    w = torch.rand(num_tokens, top_k, device=device, dtype=torch.float32)
    send_order = torch.randperm(num_tokens * top_k, device=device, dtype=torch.long)

    inv_ref = torch.empty_like(send_order)
    inv_ref.scatter_(0, send_order, torch.arange(send_order.numel(), device=device))
    inv_ref_2d = inv_ref.view(num_tokens, top_k)
    tok_ref = torch.div(send_order, top_k, rounding_mode="floor")
    w_ref = w.reshape(-1).index_select(0, send_order)
    pay_ref = x.index_select(0, tok_ref)

    inv_got_2d, tok_got, w_got, pay_got = fused_dispatch_gather_and_inv_order(
        x, w, send_order, top_k
    )
    assert torch.equal(inv_got_2d, inv_ref_2d)
    assert torch.equal(tok_got, tok_ref)
    assert torch.equal(w_got, w_ref)
    assert torch.equal(pay_got, pay_ref)


def test_fused_ep_block_permute_roundtrip_parity() -> None:
    """Verify O(P*E) block-transpose permute matches repeat_interleave+argsort+index_copy_."""
    device = _test_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(102)

    ep_size, experts_per_rank, dim = 8, 16, 256
    # Include deliberate zero-count blocks to verify empty-slice handling.
    counts = torch.randint(0, 12, (ep_size, experts_per_rank), device=device, dtype=torch.int64)
    counts[0, 0] = 0
    counts[3, 7] = 0
    total_recv = int(counts.sum().item())
    recv_payload = torch.randn(total_recv, dim, device=device, dtype=dtype)

    # Reference: repeat_interleave + stable argsort + index_select + index_copy_
    local_id_grid = torch.arange(experts_per_rank, dtype=torch.int32, device=device).repeat(ep_size)
    recv_local_experts = torch.repeat_interleave(
        local_id_grid, counts.reshape(-1), output_size=total_recv
    )
    sort_order = torch.argsort(recv_local_experts, stable=True)
    routed_ref = recv_payload.index_select(0, sort_order)
    unsorted_ref = torch.empty_like(routed_ref)
    unsorted_ref.index_copy_(0, sort_order, routed_ref)

    src_starts, dst_starts, flat_counts, tok_per_local, offs_i32 = compute_ep_block_permute_table(
        counts, return_offs=True
    )
    routed_got = fused_ep_block_permute(recv_payload, src_starts, dst_starts, flat_counts)
    unsorted_got = fused_ep_block_permute(routed_got, dst_starts, src_starts, flat_counts)

    assert torch.equal(tok_per_local, counts.sum(dim=0))
    assert torch.equal(offs_i32, torch.cumsum(counts.sum(dim=0), dim=0, dtype=torch.int32))
    assert torch.equal(routed_got, routed_ref)
    assert torch.equal(unsorted_got, unsorted_ref)
    assert torch.equal(unsorted_got, recv_payload)

    # Also test non-power-of-2 (P, E) table dimensions for Triton padded-lane exactness.
    np_counts = torch.randint(0, 7, (3, 5), device=device, dtype=torch.int64)
    np_counts[1, 2] = 0
    s_np, d_np, f_np, t_np, o_np = compute_ep_block_permute_table(np_counts, return_offs=True)
    np_pay = torch.randn(int(np_counts.sum().item()), 64, device=device, dtype=dtype)
    np_rt = fused_ep_block_permute(fused_ep_block_permute(np_pay, s_np, d_np, f_np), d_np, s_np, f_np)
    assert torch.equal(t_np, np_counts.sum(dim=0))
    assert torch.equal(o_np, torch.cumsum(np_counts.sum(dim=0), dim=0, dtype=torch.int32))
    assert torch.equal(np_rt, np_pay)


def test_rowwise_fp8_quantizer_and_selective_fp8_linear_and_moe_experts() -> None:
    """Verify single-pass rowwise FP8 quantizer and opt-in FP8 linear + 3D MoE experts."""
    device = _test_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(2026)

    # 1. Rowwise quantizer parity for 2D (single-pass and >4096 loop-pass) and 3D weights.
    for shape in [(32, 256), (16, 5120), (8, 64, 128)]:
        x = torch.randn(shape, device=device, dtype=dtype) * 2.5
        xq, sx = fused_quantize_fp8_rowwise(x)
        assert xq.dtype == torch.float8_e4m3fn
        assert xq.shape == x.shape
        assert sx.dtype == torch.float32
        assert sx.shape == x.shape[:-1]
        deq = xq.float() * sx.unsqueeze(-1)
        rel_err = (deq - x.float()).abs().mean() / x.float().abs().mean().clamp_min(1e-6)
        assert float(rel_err.item()) < 0.06, f"FP8 rowwise dequant rel_err too high: {rel_err}"

    # 2. Selective opt-in FP8 across both nn.Linear and 3D MoE experts.
    class _HybridFp8Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False, device=device, dtype=dtype)
            self.experts = LocalGrouped3dExpertsShard(
                local_experts=4,
                num_experts=4,
                gate_up_proj=nn.Parameter(torch.randn(4, 128, 64, device=device, dtype=dtype) * 0.05),
                down_proj=nn.Parameter(torch.randn(4, 64, 64, device=device, dtype=dtype) * 0.05),
                act_fn=F.silu,
            )

        def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
            h = self.proj(x)
            return self.experts(h, topk_idx, topk_w)

    ref = _HybridFp8Block()
    dut = _HybridFp8Block()
    dut.load_state_dict(ref.state_dict())

    converted = apply_selective_low_precision(dut, ("proj", "experts"))
    assert "proj" in converted and "experts" in converted
    assert isinstance(dut.proj, Fp8Linear)
    assert getattr(dut.experts, "_execution_plan_low_precision", False) is True
    assert get_ep_op_registry().get_context(dut.experts._ep_ctx_id).use_fp8 is True

    x_ref = torch.randn(32, 64, device=device, dtype=dtype, requires_grad=True)
    x_dut = x_ref.detach().clone().requires_grad_(True)
    topk_idx = torch.randint(0, 4, (32, 2), device=device, dtype=torch.int64)
    topk_w = torch.softmax(torch.randn(32, 2, device=device, dtype=torch.float32), dim=-1)

    y_ref = ref(x_ref, topk_idx, topk_w)
    y_dut = dut(x_dut, topk_idx, topk_w)
    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_dut.backward(go)

    cos_y = F.cosine_similarity(y_dut.float().reshape(-1), y_ref.float().reshape(-1), dim=0)
    cos_gx = F.cosine_similarity(
        x_dut.grad.float().reshape(-1), x_ref.grad.float().reshape(-1), dim=0
    )
    cos_gw = F.cosine_similarity(
        dut.experts.down_proj.grad.float().reshape(-1),
        ref.experts.down_proj.grad.float().reshape(-1),
        dim=0,
    )
    assert float(cos_y.item()) > 0.99
    assert float(cos_gx.item()) > 0.99
    assert float(cos_gw.item()) > 0.99
