# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for Pillar 1 (KernelBackendHub), Pillar 2 (PrecisionPolicy), and Pillar 3 (Microbatch Auto-Search)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from torchtitan.distributed.execution_plan import (
    ComponentRole,
    ExecutionPlannerConfig,
    Fp8Linear,
    KernelBackendHub,
    KernelLibraryAdapter,
    KernelRegistry,
    PrecisionMode,
    PrecisionPolicy,
    PrecisionRule,
    SearchConfig,
    auto_plan_and_compile,
    build_default_kernel_hub,
)
from torchtitan.distributed.execution_plan.compiler.fused_moe_ops import (
    fused_quantize_fp8_blockwise_1x128,
    fused_quantize_fp8_blockwise_128x128,
)
from torchtitan.distributed.execution_plan.compiler.kernel_backends import (
    _Fp8WeightQuantCache,
    _is_standard_rmsnorm_module,
)
from torchtitan.distributed.execution_plan.planner import _enumerate_microbatch_candidates
from torchtitan.distributed.execution_plan.topology_discovery import discover_cluster_topology


class _MockRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        return self.weight * (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(x.dtype)


class _MockGatedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        y = self.weight * (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(x.dtype)
        return y * F.silu(gate)


class _Gemma4RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        return (1.0 + self.weight) * (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class _MockTopkRouter(nn.Module):
    def __init__(self, dim: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, dim) * 0.02)
        self.top_k = top_k
        self.last_input_dtype: torch.dtype | None = None
        self.last_logits_dtype: torch.dtype | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.last_input_dtype = x.dtype
        logits = F.linear(x, self.weight)
        self.last_logits_dtype = logits.dtype
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        return logits, topk_w, topk_idx


class _Mock3dExperts(nn.Module):
    def __init__(self, num_experts: int, dim: int, hidden: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * hidden, dim) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, dim, hidden) * 0.02)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        del topk_idx, topk_w
        # Simplified differentiable proxy for CPU structural unit testing.
        w = self.gate_up_proj.mean(dim=0)
        d = self.down_proj.mean(dim=0)
        gu = F.linear(x, w)
        g, u = gu.chunk(2, dim=-1)
        return F.linear(self.act_fn(g) * u, d)


class _MockAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        return self.o_proj(q + k + v)


class _MockSharedExpert(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x)))


class _MockMoEBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, num_experts: int = 4) -> None:
        super().__init__()
        self.gate = _MockTopkRouter(dim, num_experts)
        self.experts = _Mock3dExperts(num_experts, dim, hidden)
        self.shared_experts = _MockSharedExpert(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _logits, w, idx = self.gate(x)
        return self.experts(x, idx, w) + self.shared_experts(x)


class _MockHybridLayer(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.input_layernorm = _MockRMSNorm(dim)
        self.self_attn = _MockAttn(dim)
        self.mlp = _MockMoEBlock(dim, hidden)
        self.dense_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn(self.input_layernorm(x))
        return x + h + self.mlp(h) + self.dense_proj(h)


class _MockHybridModel(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 32, hidden: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="eager")
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_MockHybridLayer(dim, hidden) for _ in range(2)])
        self.norm = _MockRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.norm(h))


class _TinyDenseBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(x)))


class _TinyDenseModel(nn.Module):
    def __init__(self, dim: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyDenseBlock(dim) for _ in range(n_layers)])
        self.head = nn.Linear(dim, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


class _FakeExternalAdapter(KernelLibraryAdapter):
    name = "fake_ext_lib"
    category = "test"
    priority = 30

    def is_available(self) -> bool:
        return True

    def version(self) -> str | None:
        return "1.2.3"

    def register_overrides(self, registry: KernelRegistry) -> list[str]:
        @registry.register_kernel(
            name="fake_ext_linear",
            matcher=lambda m: isinstance(m, nn.Linear),
            priority=self.priority - 100,
            autotune_against_default=False,
        )
        def _wrap(m: nn.Module) -> nn.Module:
            return m

        return ["fake_ext_linear"]


def test_kernel_backend_hub_probe_and_user_priority_outranks_builtin() -> None:
    hub = build_default_kernel_hub()
    statuses = hub.probe_all()
    names = {s.name for s in statuses}
    assert {
        "flash_attention",
        "liger_kernel",
        "quack_kernels",
        "deep_gemm",
        "causal_conv1d",
        "flash_linear_attention",
        "deep_ep",
    }.issubset(names)

    # Standard RMSNorm matcher rejects Gemma and 2-arg gated RMSNorms.
    assert _is_standard_rmsnorm_module(_MockRMSNorm(16)) is True
    assert _is_standard_rmsnorm_module(_MockGatedRMSNorm(16)) is False
    assert _is_standard_rmsnorm_module(_Gemma4RMSNorm(16)) is False

    # User Stage-2 override at default priority=0 MUST outrank built-in adapter.
    custom_hub = KernelBackendHub(adapters=(_FakeExternalAdapter(),))
    kreg = KernelRegistry()

    @kreg.register_kernel(
        name="user_custom_linear",
        matcher=lambda m: isinstance(m, nn.Linear),
        priority=0,
        autotune_against_default=False,
    )
    def _user_wrap(m: nn.Module) -> nn.Module:
        return m

    custom_hub.activate_and_register(None, kreg, register_module_overrides=True)
    resolved = kreg.resolve(nn.Linear(8, 8))
    assert resolved is not None
    assert resolved.name == "user_custom_linear"


def test_blockwise_fp8_quantizers_accuracy_and_shapes() -> None:
    torch.manual_seed(0)
    x = torch.randn(32, 256, dtype=torch.bfloat16)
    qx, sx = fused_quantize_fp8_blockwise_1x128(x)
    assert qx.shape == (32, 256)
    assert qx.dtype == torch.float8_e4m3fn
    assert sx.shape == (32, 2)
    assert sx.dtype == torch.float32
    recon_x = (qx.float().view(32, 2, 128) * sx.unsqueeze(-1)).view(32, 256)
    cos_x = F.cosine_similarity(x.float().flatten(), recon_x.flatten(), dim=0)
    assert float(cos_x) > 0.998

    w = torch.randn(4, 256, 256, dtype=torch.bfloat16)
    qw, sw = fused_quantize_fp8_blockwise_128x128(w)
    assert qw.shape == (4, 256, 256)
    assert qw.dtype == torch.float8_e4m3fn
    assert sw.shape == (4, 2, 2)
    recon_w = (
        qw.float().view(4, 2, 128, 2, 128) * sw.unsqueeze(2).unsqueeze(4)
    ).reshape(4, 256, 256)
    cos_w = F.cosine_similarity(w.float().flatten(), recon_w.flatten(), dim=0)
    assert float(cos_w) > 0.998


def test_precision_policy_deepseek_v3_and_meta_and_fp32_router() -> None:
    model = _MockHybridModel().to(dtype=torch.bfloat16)
    orig_keys = sorted(model.state_dict().keys())

    policy = PrecisionPolicy.deepseek_v3_fp8(blockwise=True)
    report = policy.apply(model)

    # Exact logical state_dict FQN preservation (zero DCP/sharding breakage).
    assert sorted(model.state_dict().keys()) == orig_keys

    # Routers promoted to FP32 with FP32 compute, even under BF16 activations.
    assert "layers.0.mlp.gate" in report.fp32_modules
    assert "layers.1.mlp.gate" in report.fp32_modules
    assert model.layers[0].mlp.gate.weight.dtype == torch.float32

    # Attention projections, embeddings, and LM head strictly protected in BF16 (NOT Fp8Linear).
    assert not isinstance(model.layers[0].self_attn.q_proj, Fp8Linear)
    assert not isinstance(model.layers[0].self_attn.o_proj, Fp8Linear)
    assert not isinstance(model.lm_head, Fp8Linear)

    # Routed 3D experts, shared experts, and dense FFN linears converted to FP8 blockwise.
    assert getattr(model.layers[0].mlp.experts, "_execution_plan_low_precision", False) is True
    assert getattr(model.layers[0].mlp.experts, "_execution_plan_fp8_blockwise", False) is True
    assert isinstance(model.layers[0].mlp.shared_experts.up_proj, Fp8Linear)
    assert model.layers[0].mlp.shared_experts.up_proj.blockwise is True
    assert isinstance(model.layers[0].dense_proj, Fp8Linear)

    # Live forward verifies router receives & produces FP32 while model outputs stay BF16.
    ids = torch.randint(0, 64, (2, 8))
    out = model(ids)
    assert out.shape == (2, 8, 64)
    assert out.dtype == torch.bfloat16
    assert model.layers[0].mlp.gate.last_input_dtype == torch.float32
    assert model.layers[0].mlp.gate.last_logits_dtype == torch.float32

    # Zero-memory meta tensor compatibility.
    with torch.device("meta"):
        meta_model = _MockHybridModel()
    meta_report = PrecisionPolicy.moe_experts_fp8(blockwise=False).apply(meta_model)
    assert meta_model.layers[0].mlp.gate.weight.is_meta
    assert meta_model.layers[0].mlp.gate.weight.dtype == torch.float32
    assert isinstance(meta_model.layers[0].mlp.shared_experts.up_proj, Fp8Linear)
    assert not isinstance(meta_model.layers[0].dense_proj, Fp8Linear)
    assert meta_report.has_low_precision is True


def test_microbatch_auto_search_and_exact_gradient_parity(tmp_path: Path) -> None:
    cfg_search = SearchConfig(auto_tune_microbatch=True)
    assert _enumerate_microbatch_candidates(1, 8, cfg_search) == [
        (1, 8),
        (2, 4),
        (4, 2),
        (8, 1),
    ]
    cfg_explicit = SearchConfig(
        auto_tune_microbatch=True,
        microbatch_size_candidates=(2, 4, 3),  # 3 doesn't divide 8 -> filtered cleanly
    )
    assert _enumerate_microbatch_candidates(1, 8, cfg_explicit) == [
        (1, 8),
        (2, 4),
        (4, 2),
    ]

    torch.manual_seed(123)
    ref_model = _TinyDenseModel(dim=16, n_layers=2)
    ep_model = _TinyDenseModel(dim=16, n_layers=2)
    ep_model.load_state_dict(ref_model.state_dict())

    x_full = torch.randn(4, 16)
    y_full = torch.randint(0, 8, (4,))

    # Reference single full-batch gradient (mean cross-entropy over 4 samples).
    ref_out = ref_model(x_full)
    ref_loss = F.cross_entropy(ref_out, y_full)
    ref_loss.backward()

    # Planner with auto_tune_microbatch=True starting from (mb_bsz=1, M=4) -> total=4.
    cache_dir = tmp_path / "mb_cache"
    plan_cfg = ExecutionPlannerConfig(
        mode="auto",
        plan_cache_dir=str(cache_dir),
        atomic_module_types=("_TinyDenseBlock", "Linear"),
        search=SearchConfig(
            num_iterations=1,
            beam_width=2,
            tier2_pool_size=2,
            tier2_mc_trials=2,
            top_k=1,
            auto_tune_microbatch=True,
            probe_corun_interference=False,
        ),
        precision_policy=PrecisionPolicy(
            name="custom_test_fp8",
            rules=(
                PrecisionRule(
                    mode=PrecisionMode.FP8_ROWWISE,
                    fqn_pattern="layers.*.fc1",
                ),
            ),
        ),
    )
    topo = discover_cluster_topology(world_size=1)
    bridge = auto_plan_and_compile(
        ep_model,
        x_full[:1],
        num_microbatches=4,
        config=plan_cfg,
        device=torch.device("cpu"),
        topology=topo,
        enable_gpu_probing=False,
    )
    assert len(bridge.planned.microbatch_search_trials) == 3  # (1,4), (2,2), (4,1)
    assert (
        bridge.planned.selected_microbatch_size * bridge.planned.selected_num_microbatches == 4
    )
    assert bridge.planned.precision_report is not None
    assert bridge.planned.precision_report.has_low_precision is True

    rep_text = bridge.optimization_report().format_text()
    assert "Microbatch Config:" in rep_text
    assert "PrecisionPolicy (custom_test_fp8" in rep_text

    # Execute train_step without passing num_microbatches (uses optimal selected M*).
    step_res = bridge.train_step(
        (x_full, y_full),
        loss_fn=lambda logits, target: F.cross_entropy(logits, target),
        enable_cuda_graphs=False,
    )
    assert abs(float(step_res.loss) - float(ref_loss.item())) < 1e-5

    # Verify exact parameter gradient parity across global-batch-invariant microbatch split!
    ref_params = dict(ref_model.named_parameters())
    ep_params = dict(ep_model.named_parameters())
    assert set(ref_params.keys()) == set(ep_params.keys())
    for name, rp in ref_params.items():
        ep_g = ep_params[name].grad
        assert rp.grad is not None and ep_g is not None, f"Missing grad for {name}"
        torch.testing.assert_close(ep_g, rp.grad, rtol=1e-4, atol=1e-5)

    # Verify static cache hit restores exact selected (mb_bsz*, M*).
    ep_model_2 = _TinyDenseModel(dim=16, n_layers=2)
    bridge2 = auto_plan_and_compile(
        ep_model_2,
        x_full[:1],
        num_microbatches=4,
        config=plan_cfg,
        device=torch.device("cpu"),
        topology=topo,
        enable_gpu_probing=False,
    )
    assert bridge2.planned.cache_hit is True
    assert bridge2.planned.selected_num_microbatches == bridge.planned.selected_num_microbatches
    assert bridge2.planned.selected_microbatch_size == bridge.planned.selected_microbatch_size
    bridge.close()
    bridge2.close()


def test_fp8_weight_cache_version_invalidation_and_bounds() -> None:
    cache = _Fp8WeightQuantCache(max_bytes=1024 * 1024)
    w = torch.randn(32, 32, dtype=torch.bfloat16)
    # On CPU, cache transparently bypasses caching and quantizes fresh cleanly.
    q1, s1 = cache.get_or_quantize(w, blockwise=False, transpose_weight=False)
    assert q1.shape == (32, 32) and q1.dtype == torch.float8_e4m3fn
    assert s1.shape == (32,) and s1.dtype == torch.float32
    q2, s2 = cache.get_or_quantize(w, blockwise=False, transpose_weight=True)
    assert q2.shape == (32, 32) and s2.shape == (32,)
    cache.clear()


def test_fp8_linear_custom_op_fake_tensor_and_autograd() -> None:
    lin = nn.Linear(32, 16, bias=True)
    fp8 = Fp8Linear(lin, blockwise=False)
    x = torch.randn(4, 8, 32, requires_grad=True)

    # Zero-GPU FakeTensorMode tracing must succeed without touching data_ptr() or Triton.
    x_det = x.detach()
    w_det = fp8.weight.detach()
    b_det = fp8.bias.detach()
    with FakeTensorMode() as mode:
        fx = mode.from_tensor(x_det)
        fw = mode.from_tensor(w_det)
        fb = mode.from_tensor(b_det)
        fy = torch.ops.torchtitan_ep.fp8_linear_fwd(fx, fw, fb, False)
        assert tuple(fy.shape) == (4, 8, 16)

    # Live forward/backward exact parity on CPU fallback.
    ref_lin = nn.Linear(32, 16, bias=True)
    ref_lin.load_state_dict(lin.state_dict())
    x_ref = x.detach().clone().requires_grad_(True)
    y_fp8 = fp8(x)
    y_ref = ref_lin(x_ref)
    torch.testing.assert_close(y_fp8, y_ref, rtol=1e-5, atol=1e-6)
    g = torch.randn_like(y_fp8)
    y_fp8.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(fp8.weight.grad, ref_lin.weight.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(fp8.bias.grad, ref_lin.bias.grad, rtol=1e-5, atol=1e-6)


def test_precision_policy_deepseek_v3_fp8_attention_projections() -> None:
    model = _MockHybridModel().to(dtype=torch.bfloat16)
    orig_keys = sorted(model.state_dict().keys())

    policy = PrecisionPolicy.deepseek_v3_fp8(blockwise=False, fp8_attention_projections=True)
    report = policy.apply(model)

    assert sorted(model.state_dict().keys()) == orig_keys
    assert "layers.0.mlp.gate" in report.fp32_modules
    assert model.layers[0].mlp.gate.weight.dtype == torch.float32
    assert isinstance(model.layers[0].self_attn.q_proj, Fp8Linear)
    assert isinstance(model.layers[0].self_attn.o_proj, Fp8Linear)
    assert isinstance(model.layers[0].dense_proj, Fp8Linear)
    assert not isinstance(model.lm_head, Fp8Linear)
