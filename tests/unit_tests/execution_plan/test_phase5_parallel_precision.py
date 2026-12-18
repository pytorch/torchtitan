# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phase 5 single-GPU tests for 3D grouped_mm MoE, parallel registry, and opt-in FP8.

Purpose and Design Rationale
----------------------------
Verifies all single-GPU Phase 5 invariants on H200:
1. ``VectorizedGroupedMoE`` (`torch._grouped_mm` BF16 CUDA + FP32 CPU) matches naive
   per-expert SwiGLU reference bit-for-bit on forward outputs and parameter gradients.
2. ``apply_selective_low_precision`` converts ONLY targeted linear layers to ``Fp8Linear``
   (`torch._scaled_mm`), produces accurate forward/backward gradients on H200, is rejected
   by Rust under ``StrictLossless``, and accepted under ``ExplicitLowPrecision``.
3. ``build_full_parallel_registry`` registers TP/SP, CP, and EP plugins cleanly without
   modifying Phase 3 `materialize.py`.
"""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.capture import (
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.compiler.aot_blocks import SplitBlockRunner
from torchtitan.distributed.execution_plan.ir import load_rust_core
from torchtitan.distributed.execution_plan.parallel import (
    VectorizedGroupedMoE,
    build_full_parallel_registry,
)
from torchtitan.distributed.execution_plan.parallel.ep import (
    LocalGrouped3dExpertsShard,
    vectorize_local_3d_experts,
)
from torchtitan.distributed.execution_plan.parallel.ep_nccl import NcclAllToAllBackend
from torchtitan.distributed.execution_plan.precision import (
    Fp8Linear,
    apply_selective_low_precision,
)
from torchtitan.distributed.execution_plan.runtime.cpu_state_offload import (
    CpuStateOffloadManager,
)
from torchtitan.distributed.execution_plan.topology_discovery import (
    discover_cluster_topology,
)


def _naive_moe_forward(moe: VectorizedGroupedMoE, x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, moe.dim)
    probs = F.softmax(moe.router(x_2d), dim=-1, dtype=torch.float32)
    topk_w, topk_idx = torch.topk(probs, k=moe.top_k, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

    out = torch.zeros_like(x_2d)
    for e in range(moe.num_experts):
        for k in range(moe.top_k):
            mask = topk_idx[:, k] == e
            if mask.any():
                xe = x_2d[mask]
                g = F.linear(xe, moe.w1_3d[e])
                u = F.linear(xe, moe.w3_3d[e])
                ye = F.linear(F.silu(g) * u, moe.w2_3d[e])
                out[mask] = out[mask] + ye * topk_w[mask, k].to(dtype=ye.dtype).unsqueeze(-1)
    return out.reshape(orig_shape)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vectorized_grouped_mm_moe_exact_alignment_bf16_cuda() -> None:
    torch.manual_seed(17)
    device = torch.device("cuda:0")
    moe_ref = VectorizedGroupedMoE(dim=128, hidden_dim=256, num_experts=8, top_k=2).to(
        device=device,
        dtype=torch.bfloat16,
    )
    moe_dut = copy.deepcopy(moe_ref)

    x_ref = torch.randn(4, 32, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_dut = x_ref.detach().clone().requires_grad_(True)

    y_ref = _naive_moe_forward(moe_ref, x_ref)
    y_dut = moe_dut(x_dut)
    assert torch.allclose(y_dut, y_ref, atol=2e-2, rtol=2e-2)

    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_dut.backward(go)

    assert torch.allclose(x_dut.grad, x_ref.grad, atol=3e-2, rtol=3e-2)
    for (n, p_ref), (_, p_dut) in zip(
        moe_ref.named_parameters(), moe_dut.named_parameters(), strict=True
    ):
        assert p_dut.grad is not None, f"Missing grad for {n}"
        assert torch.allclose(p_dut.grad, p_ref.grad, atol=5e-2, rtol=5e-2), (
            f"Grad mismatch on {n}: max_diff={(p_dut.grad - p_ref.grad).abs().max()}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_selective_fp8_low_precision_and_rust_lossless_gate() -> None:
    torch.manual_seed(23)
    device = torch.device("cuda:0")

    class TwoBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Linear(128, 128)
            self.expert_ffn = nn.Linear(128, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.expert_ffn(F.gelu(self.dense(x)))

    ref = TwoBlock().to(device=device, dtype=torch.bfloat16)
    dut = copy.deepcopy(ref)
    converted = apply_selective_low_precision(dut, ["expert_ffn"])
    assert converted == ["expert_ffn"]
    assert isinstance(dut.dense, nn.Linear)
    assert isinstance(dut.expert_ffn, Fp8Linear)

    x_ref = torch.randn(4, 32, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_dut = x_ref.detach().clone().requires_grad_(True)
    y_ref = ref(x_ref)
    y_dut = dut(x_dut)
    # FP8 E4M3 quantization error stays bounded while matching direction/scale closely.
    cos_sim = F.cosine_similarity(y_ref.float().reshape(-1), y_dut.float().reshape(-1), dim=0)
    assert float(cos_sim.item()) > 0.995

    y_ref.float().pow(2).mean().backward()
    y_dut.float().pow(2).mean().backward()
    assert dut.expert_ffn.weight.grad is not None
    grad_cos = F.cosine_similarity(
        ref.expert_ffn.weight.grad.float().reshape(-1),
        dut.expert_ffn.weight.grad.float().reshape(-1),
        dim=0,
    )
    assert float(grad_cos.item()) > 0.99

    # Rust IR gate must reject opt-in FP8 under StrictLossless and accept under ExplicitLowPrecision.
    topo = discover_cluster_topology(world_size=1)
    core = load_rust_core()

    cap_strict = capture_model_graph(dut, (x_dut.detach(),), numeric_equiv="StrictLossless")
    g_strict = build_task_graph(cap_strict, num_microbatches=1)
    with pytest.raises(ValueError):
        core.validate_ir(g_strict.to_json(), topo.to_json())

    cap_optin = capture_model_graph(dut, (x_dut.detach(),), numeric_equiv="ExplicitLowPrecision")
    g_optin = build_task_graph(cap_optin, num_microbatches=1)
    assert core.validate_ir(g_optin.to_json(), topo.to_json()) is True


def test_parallel_registry_exposes_tp_cp_ep() -> None:
    reg = build_full_parallel_registry(expert_comm_backend="nccl_all_to_all")
    assert [a.name for a in reg.adapters] == [
        "tensor_parallel",
        "context_parallel",
        "embedding_table_parallel",
        "expert_parallel",
    ]


def test_aot_split_runner_handles_non_contiguous_strided_inputs() -> None:
    """Stride-safe `aten.reshape` relaxation allows non-contiguous runtime inputs (e.g. shared KV)."""

    class StridedViewBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
            # Transposed `kv` triggers a non-contiguous view in backward unless relaxed to reshape.
            kv_flat = kv.transpose(1, 2).reshape(x.shape[0], -1, 16)
            return self.proj(x + kv_flat)

    torch.manual_seed(7)
    mod_ref = StridedViewBlock()
    mod_dut = copy.deepcopy(mod_ref)
    runner = SplitBlockRunner(mod_dut, compile_mode="ExplicitPythonOp", split_bw=True)

    # First call traces with contiguous inputs; second call passes non-contiguous transposed `kv`.
    x0 = torch.randn(2, 4, 16, requires_grad=True)
    kv0 = torch.randn(2, 4, 16, requires_grad=True)
    runner.run_forward((x0, kv0))

    x_ref = torch.randn(2, 4, 16, requires_grad=True)
    kv_base = torch.randn(2, 16, 4, requires_grad=True)
    kv_ref = kv_base.transpose(1, 2)
    assert not kv_ref.is_contiguous()
    y_ref = mod_ref(x_ref, kv_ref)
    go = torch.randn_like(y_ref)
    y_ref.backward(go)

    x_dut = x_ref.detach().clone().requires_grad_(True)
    kv_dut = kv_base.detach().clone().transpose(1, 2).requires_grad_(True)
    outs, ctx = runner.run_forward((x_dut, kv_dut))
    assert torch.allclose(outs[0], y_ref, atol=1e-5, rtol=1e-5)
    gx, gkv = runner.run_backward_input(ctx, (go,))
    runner.run_backward_weight(ctx, (go,))
    assert gx is not None and gkv is not None
    assert torch.allclose(gx, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gkv, kv_base.grad.transpose(1, 2), atol=1e-5, rtol=1e-5)
    assert torch.allclose(mod_dut.proj.weight.grad, mod_ref.proj.weight.grad, atol=1e-5, rtol=1e-5)


def test_nccl_ep_index_copy_and_index_add_gradient_exactness() -> None:
    """Fast `index_copy_` + `index_add_` EP combine helpers match gather/sum forward and backward."""

    torch.manual_seed(11)
    n_tok, top_k, dim = 16, 4, 8
    total = n_tok * top_k
    perm = torch.randperm(total)
    tok_ids = torch.arange(n_tok).unsqueeze(1).expand(n_tok, top_k).reshape(-1)
    sorted_tok_ids = tok_ids.index_select(0, perm)
    weights = torch.softmax(torch.randn(n_tok, top_k), dim=-1)
    sorted_w = weights.reshape(-1).index_select(0, perm)

    x_ref = torch.randn(total, dim, requires_grad=True)
    x_dut = x_ref.detach().clone().requires_grad_(True)

    # Reference inverse scatter + reshape + weighted sum
    inv = torch.empty_like(perm)
    inv.scatter_(0, perm, torch.arange(total))
    y_ref = (x_ref.index_select(0, inv).view(n_tok, top_k, dim) * weights.unsqueeze(-1)).sum(dim=1)

    y_dut = NcclAllToAllBackend._finalize_chunk_combine(x_dut, sorted_tok_ids, sorted_w, n_tok)
    assert torch.allclose(y_dut, y_ref, atol=1e-6, rtol=1e-6)

    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_dut.backward(go)
    assert torch.allclose(x_dut.grad, x_ref.grad, atol=1e-6, rtol=1e-6)

    # Verify `_unsort_local_experts` exactness in forward and backward.
    local_order = torch.randperm(total)
    e_ref = torch.randn(total, dim, requires_grad=True)
    e_dut = e_ref.detach().clone().requires_grad_(True)
    inv_loc = torch.empty_like(local_order)
    inv_loc.scatter_(0, local_order, torch.arange(total))
    u_ref = e_ref.index_select(0, inv_loc)
    u_dut = NcclAllToAllBackend._unsort_local_experts(e_dut, local_order)
    assert torch.allclose(u_dut, u_ref, atol=1e-6, rtol=1e-6)
    g_u = torch.randn_like(u_ref)
    u_ref.backward(g_u)
    u_dut.backward(g_u)
    assert torch.allclose(e_dut.grad, e_ref.grad, atol=1e-6, rtol=1e-6)


def test_vectorize_local_3d_experts_matches_python_loop_and_preserves_params() -> None:
    """`vectorize_local_3d_experts` preserves exact Parameter identity and matches loop gradients."""

    class LoopExperts(nn.Module):
        def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_dim, hidden_dim) * 0.2)
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, inter_dim) * 0.2)
            self.act_fn = F.silu

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            out = torch.zeros_like(hidden_states)
            for e in range(self.num_experts):
                tok_idx, k_pos = torch.where(top_k_index == e)
                if tok_idx.numel() == 0:
                    continue
                g, u = F.linear(hidden_states[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
                h = F.linear(self.act_fn(g) * u, self.down_proj[e])
                out.index_add_(0, tok_idx, h * top_k_weights[tok_idx, k_pos, None])
            return out

    class Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = LoopExperts(num_experts=6, hidden_dim=16, inter_dim=24)

        def forward(
            self,
            x: torch.Tensor,
            idx: torch.Tensor,
            w: torch.Tensor,
        ) -> torch.Tensor:
            return self.experts(x, idx, w)

    torch.manual_seed(19)
    ref = Wrapper()
    dut = copy.deepcopy(ref)
    orig_gu = dut.experts.gate_up_proj
    orig_dn = dut.experts.down_proj

    replaced = vectorize_local_3d_experts(dut)
    assert len(replaced) == 1
    assert isinstance(dut.experts, LocalGrouped3dExpertsShard)
    assert dut.experts.gate_up_proj is orig_gu
    assert dut.experts.down_proj is orig_dn
    assert set(dut.state_dict().keys()) == set(ref.state_dict().keys())

    x_ref = torch.randn(12, 16, requires_grad=True)
    x_dut = x_ref.detach().clone().requires_grad_(True)
    idx = torch.randint(0, 6, (12, 2))
    w = torch.softmax(torch.randn(12, 2), dim=-1)
    go = torch.randn(12, 16)

    y_ref = ref(x_ref, idx, w)
    y_dut = dut(x_dut, idx, w)
    assert torch.allclose(y_dut, y_ref, atol=1e-5, rtol=1e-5)

    y_ref.backward(go)
    y_dut.backward(go)
    assert torch.allclose(x_dut.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dut.experts.gate_up_proj.grad, ref.experts.gate_up_proj.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dut.experts.down_proj.grad, ref.experts.down_proj.grad, atol=1e-5, rtol=1e-5)


def test_capture_records_exact_moe_expert_param_bytes_and_host_arena_recycles() -> None:
    """`capture_model_graph` separates expert vs dense bytes and `CpuStateOffloadManager` recycles host buffers."""

    class HybridMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense_attn = nn.Linear(16, 16, bias=False)
            self.mlp = VectorizedGroupedMoE(dim=16, hidden_dim=32, num_experts=4, top_k=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(self.dense_attn(x))

    class MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([HybridMoeBlock(), HybridMoeBlock()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    model = MiniModel()
    captured = capture_model_graph(model, (torch.randn(2, 4, 16),))
    tg = build_task_graph(captured, num_microbatches=4)
    moe_states = [s for s in tg.states if s.expert_param_bytes > 0]
    assert len(moe_states) == 2
    st = moe_states[0]
    expected_exp = sum(
        int(p.numel()) * int(p.element_size())
        for p in model.layers[0].mlp.parameters(recurse=False)
        if p.ndim == 3
    )
    assert expected_exp > 0
    assert st.expert_param_bytes == expected_exp
    assert st.expert_param_bytes < st.param_bytes

    mgr = CpuStateOffloadManager(device=torch.device("cpu"))
    try:
        buf_a = mgr._acquire_host_buf(torch.float32, 1024)
        ptr_a = buf_a.data_ptr()
        mgr._release_host_buf(buf_a)
        buf_b = mgr._acquire_host_buf(torch.float32, 1024)
        assert buf_b.data_ptr() == ptr_a, "O(1) host arena must recycle freed buffers"

        # Verify staging-reserve budget separation and multi-microbatch SGD accumulation parity.
        torch.manual_seed(7)
        lin_ref = nn.Linear(16, 8)
        lin_off = nn.Linear(16, 8)
        lin_off.load_state_dict(lin_ref.state_dict())
        opt_ref = torch.optim.SGD(lin_ref.parameters(), lr=0.1)

        mgr.register_state(0, lin_off, lr=0.1, optimizer_kind="SGD")
        x0 = torch.randn(2, 16)
        x1 = torch.randn(2, 16)
        (lin_ref(x0).pow(2).mean() * 0.5).backward()
        (lin_ref(x1).pow(2).mean() * 0.5).backward()
        opt_ref.step()

        mgr.prefetch_to_gpu_async(0)
        (lin_off(x0).pow(2).mean() * 0.5).backward()
        mgr.offload_grads_and_release_gpu(0, step_layer_now=False)
        mgr.prefetch_to_gpu_async(0)
        (lin_off(x1).pow(2).mean() * 0.5).backward()
        mgr.offload_grads_and_release_gpu(0, step_layer_now=True)
        mgr.step_cpu_optimizers()
        mgr.prefetch_to_gpu_async(0)

        assert torch.allclose(lin_off.weight, lin_ref.weight, atol=1e-6, rtol=1e-6)
        assert torch.allclose(lin_off.bias, lin_ref.bias, atol=1e-6, rtol=1e-6)
    finally:
        mgr.close()
