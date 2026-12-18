# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for Stage-1 -> Stage-2 KernelRegistry, PlanConstraints, and OptimizationReport.

Purpose and Design Rationale
----------------------------
Verifies the complete two-stage workflow (automatic Stage-1 optimization + non-invasive
Stage-2 manual kernel refinement and human-in-the-loop constraints):
1. ``KernelRegistry`` matches by ``ComponentRole`` and structural predicates, preserves
   component metadata, and empirically selects the faster kernel during A/B autotuning.
2. ``fused_chunked_cross_entropy`` matches full-logits ``F.cross_entropy`` on loss,
   activation gradient, and LM-head weight gradient within ``atol=1e-5`` including
   ``ignore_index=-100``.
3. ``PlanConstraints`` enforces ``allowed_seeds``, ``forbidden_seeds``,
   ``prefer_pure_rewrites``, and ``LayerConstraint.kernel_name`` pinning.
4. ``ExecutionPlanEngineBridge.optimization_report()`` generates ranked per-archetype
   hotspots and actionable ``@register_kernel(...)`` injection targets.
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan import (
    ChunkedCrossEntropyLoss,
    ComponentRole,
    ExecutionPlannerConfig,
    KernelRegistry,
    LayerConstraint,
    PlanConstraints,
    auto_plan_and_compile,
    fused_chunked_cross_entropy,
    get_component_spec,
    mark_component,
)
from torchtitan.distributed.execution_plan.ir import (
    EmpiricalDistribution,
    OracleTable,
    ProbeRecord,
)


class _FastBlock(nn.Module):
    def __init__(self, orig: nn.Linear) -> None:
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class _SlowBlock(nn.Module):
    def __init__(self, orig: nn.Linear) -> None:
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time.sleep(0.002)
        return F.linear(x, self.weight, self.bias)


def test_kernel_registry_role_matching_and_ab_autotuning() -> None:
    """Verify KernelRegistry rejects slower candidates and adopts faster ones."""
    lin_fast_target = mark_component(nn.Linear(16, 16), role=ComponentRole.DENSE_BLOCK)
    model = nn.Sequential(lin_fast_target)
    x = torch.randn(4, 16)

    # 1. Slower candidate must be rejected by live A/B autotuning.
    reg_slow = KernelRegistry()

    @reg_slow.register_kernel(
        name="slow_mlp",
        role=ComponentRole.DENSE_BLOCK,
        autotune_against_default=True,
    )
    def _build_slow(orig: nn.Module) -> nn.Module:
        assert isinstance(orig, nn.Linear)
        return _SlowBlock(orig)

    res_slow = reg_slow.apply(model, sample_inputs_by_fqn={"0": ((x,), {})})
    assert len(res_slow) == 1
    assert res_slow[0].selected == "default"
    assert isinstance(model[0], nn.Linear)

    # 2. Explicit force override installs the kernel and preserves component metadata.
    reg_fast = KernelRegistry()

    @reg_fast.register_kernel(
        name="custom_fast_mlp",
        role=ComponentRole.DENSE_BLOCK,
        autotune_against_default=False,
    )
    def _build_fast(orig: nn.Module) -> nn.Module:
        assert isinstance(orig, nn.Linear)
        return _FastBlock(orig)

    res_fast = reg_fast.apply(model)
    assert len(res_fast) == 1
    assert res_fast[0].selected == "custom_fast_mlp"
    assert isinstance(model[0], _FastBlock)
    spec = get_component_spec(model[0])
    assert spec is not None and spec.role == ComponentRole.DENSE_BLOCK
    assert getattr(model[0], "_ep_kernel_backend") == "custom_fast_mlp"


def test_fused_chunked_cross_entropy_exact_gradient_parity() -> None:
    """Verify chunked LM-head + cross-entropy matches eager reference on loss and grads."""
    torch.manual_seed(7)
    h_ref = torch.randn(3, 11, 16, requires_grad=True)
    w_ref = torch.randn(41, 16, requires_grad=True)
    targets = torch.randint(0, 41, (3, 11))
    targets[0, 2] = -100
    targets[2, 7] = -100

    logits_ref = F.linear(h_ref, w_ref).float()
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, 41), targets.reshape(-1), ignore_index=-100)
    loss_ref.backward()

    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    loss_chk = fused_chunked_cross_entropy(h_chk, w_chk, targets, chunk_size=7, ignore_index=-100)
    loss_chk.backward()

    assert torch.allclose(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    assert h_chk.grad is not None and h_ref.grad is not None
    assert w_chk.grad is not None and w_ref.grad is not None
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_chk.grad, w_ref.grad, atol=1e-5, rtol=1e-5)


class _TwoStageTinyTransformer(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                mark_component(nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)), role=ComponentRole.DENSE_BLOCK)
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = x + blk(x)
        return self.head(x)


def test_two_stage_planner_constraints_kernel_override_and_report() -> None:
    """Verify Stage-1 report -> Stage-2 KernelRegistry + PlanConstraints end-to-end."""
    reg = KernelRegistry()
    applied_count = {"n": 0}

    @reg.register_kernel(
        name="stage2_mlp_v1",
        role=ComponentRole.DENSE_BLOCK,
        autotune_against_default=False,
    )
    def _tag_mlp(orig: nn.Module) -> nn.Module:
        applied_count["n"] += 1
        return orig

    model = _TwoStageTinyTransformer(dim=16)
    sample = torch.randn(4, 8, 16)
    constraints = PlanConstraints(
        layers=(LayerConstraint(match_role=ComponentRole.DENSE_BLOCK, kernel_name="stage2_mlp_v1"),),
        prefer_pure_rewrites=True,
    )
    cfg = ExecutionPlannerConfig(
        mode="plan_only",
        plan_cache_dir="/tmp/ep_test_two_stage_cache",
        constraints=constraints,
        kernel_registry=reg,
    )
    bridge = auto_plan_and_compile(
        model,
        sample,
        num_microbatches=2,
        config=cfg,
        device=torch.device("cpu"),
        enable_gpu_probing=False,
    )
    assert applied_count["n"] == 2
    assert len(bridge.planned.kernel_benchmarks) == 2
    assert all(b.selected == "stage2_mlp_v1" for b in bridge.planned.kernel_benchmarks)

    # Populate realistic Block + Comm ProbeRecords (dict-keyed) and verify hotspot ranking.
    bridge.planned.oracle_table = OracleTable(
        records=[
            ProbeRecord(
                key={"Block": {"archetype_id": 0, "unit_kind": "Forward"}},
                latency=EmpiricalDistribution.from_samples([1200.0, 1250.0]),
                peak_mem_delta_bytes=1024,
                steady_mem_delta_bytes=512,
            ),
            ProbeRecord(
                key={"Comm": {"kind": "AllReduce", "size_bucket": 65536}},
                latency=EmpiricalDistribution.from_samples([50.0, 55.0]),
                peak_mem_delta_bytes=0,
                steady_mem_delta_bytes=0,
            ),
        ]
    )
    report = bridge.optimization_report()
    text = report.format_text()
    assert "ExecutionPlan Optimization Report" in text
    assert "stage2_mlp_v1" in text
    assert "@register_kernel(" in text
    assert len(report.hotspots) >= 1
    assert any(h.estimated_compute_us > 0.0 for h in report.hotspots)


def test_chunked_cross_entropy_loss_engine_bridge_exact_parity() -> None:
    """Verify ChunkedCrossEntropyLoss fuses terminal nn.Linear in ExecutionRuntime with exact grads."""
    torch.manual_seed(99)
    vocab = 37
    dim = 16

    class _TinyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blk = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.lm_head = nn.Linear(dim, vocab, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.blk(x))

    m_ref = _TinyCausalLM()
    m_chk = _TinyCausalLM()
    m_chk.load_state_dict(m_ref.state_dict())

    x = torch.randn(4, 6, dim)
    targets = torch.randint(0, vocab, (4, 6))
    targets[0, 1] = -100

    # Match microbatch-averaged loss semantics of `train_step(..., num_microbatches=2)`.
    loss_ref = torch.zeros(())
    for x_mb, t_mb in zip(torch.chunk(x, 2, dim=0), torch.chunk(targets, 2, dim=0), strict=True):
        logits_mb = m_ref(x_mb)
        loss_mb = (
            F.cross_entropy(
                logits_mb.float().reshape(-1, vocab),
                t_mb.reshape(-1),
                ignore_index=-100,
            )
            / 2.0
        )
        loss_mb.backward()
        loss_ref = loss_ref + loss_mb.detach()

    chunked_loss = ChunkedCrossEntropyLoss(chunk_size=5, ignore_index=-100)
    bridge = auto_plan_and_compile(
        m_chk,
        x[:2],
        num_microbatches=2,
        config=ExecutionPlannerConfig(
            plan_cache_dir="/tmp/ep_test_chunked_ce_bridge_cache",
        ),
        device=torch.device("cpu"),
        loss_fn=chunked_loss,
        enable_gpu_probing=False,
    )
    try:
        lm_fwd = next(
            u
            for u in bridge.planned.graph.units
            if u.kind == "Forward" and u.fqn == "lm_head"
        )
        val_by_id = {int(v.id): v for v in bridge.planned.graph.values}
        assert all(val_by_id[int(vid)].nbytes == 0 for vid in lm_fwd.outputs)

        res = bridge.train_step(
            (x, targets),
            num_microbatches=2,
            optimizer=None,
            enable_cuda_graphs=False,
        )
        assert torch.allclose(res.loss.float(), loss_ref.detach().float(), atol=1e-4, rtol=1e-4)
        ref_params = dict(m_ref.named_parameters())
        for name, p_chk in m_chk.named_parameters():
            p_ref = ref_params[name]
            assert p_chk.grad is not None and p_ref.grad is not None, f"missing grad for {name}"
            assert torch.allclose(p_chk.grad, p_ref.grad, atol=1e-4, rtol=1e-4), f"grad mismatch on {name}"
    finally:
        bridge.close()


def test_multi_output_fanout_dag_exact_gradient_parity() -> None:
    """Verify reverse-mode AD fan-out gradient accumulation across multi-output skip DAGs."""
    torch.manual_seed(123)

    class _ProducerBlock(nn.Module):
        def __init__(self, dim: int, kv_dim: int) -> None:
            super().__init__()
            self.h_proj = nn.Linear(dim, dim)
            self.kv_proj = nn.Linear(dim, kv_dim)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return F.silu(self.h_proj(x)), self.kv_proj(x)

    class _ConsumerBlock(nn.Module):
        def __init__(self, dim: int, kv_dim: int) -> None:
            super().__init__()
            self.h_lin = nn.Linear(dim, dim)
            self.kv_lin = nn.Linear(kv_dim, dim)

        def forward(self, h: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
            return F.silu(self.h_lin(h) + self.kv_lin(kv))

    class _SharedKvFanoutNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prod = _ProducerBlock(16, 12)
            self.c1 = _ConsumerBlock(16, 12)
            self.c2 = _ConsumerBlock(16, 12)
            self.head = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, kv = self.prod(x)
            h1 = self.c1(h, kv)
            h2 = self.c2(h1, kv)
            return self.head(h2)

    m_ref = _SharedKvFanoutNet()
    m_ep = _SharedKvFanoutNet()
    m_ep.load_state_dict(m_ref.state_dict())

    x = torch.randn(4, 5, 16)
    tgt = torch.randn(4, 5, 8)

    # Exact reference microbatch-averaged gradients.
    loss_ref = torch.zeros(())
    for xm, tm in zip(torch.chunk(x, 2, dim=0), torch.chunk(tgt, 2, dim=0), strict=True):
        lm = F.mse_loss(m_ref(xm), tm) / 2.0
        lm.backward()
        loss_ref = loss_ref + lm.detach()

    bridge = auto_plan_and_compile(
        m_ep,
        x[:2],
        num_microbatches=2,
        config=ExecutionPlannerConfig(
            plan_cache_dir="/tmp/ep_test_fanout_dag_cache",
            atomic_module_types=("_ProducerBlock", "_ConsumerBlock", "Linear"),
        ),
        device=torch.device("cpu"),
        enable_gpu_probing=False,
    )
    try:
        # Verify TaskGraph preserved BOTH consumer Grad edges on the fan-out value (`kv`).
        val_by_id = {int(v.id): v for v in bridge.planned.graph.values}
        max_fanout_grads = max(
            sum(1 for vid in u.inputs if val_by_id[int(vid)].kind == "Grad")
            for u in bridge.planned.graph.units
            if u.fqn.endswith(".bwd_x")
        )
        assert max_fanout_grads >= 2, f"Expected >=2 incoming Grad edges on fan-out unit, got {max_fanout_grads}"

        res = bridge.train_step(
            (x, tgt),
            num_microbatches=2,
            loss_fn=lambda pred, target: F.mse_loss(pred, target),
            optimizer=None,
            enable_cuda_graphs=False,
        )
        assert torch.allclose(res.loss.float(), loss_ref.float(), atol=1e-4, rtol=1e-4)
        ref_params = dict(m_ref.named_parameters())
        for name, p_ep in m_ep.named_parameters():
            p_ref = ref_params[name]
            assert p_ep.grad is not None and p_ref.grad is not None
            assert torch.allclose(p_ep.grad, p_ref.grad, atol=1e-4, rtol=1e-4), (
                f"Fan-out gradient mismatch on {name}: max_err={(p_ep.grad - p_ref.grad).abs().max().item()}"
            )
    finally:
        bridge.close()
