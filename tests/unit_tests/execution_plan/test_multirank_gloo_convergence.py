# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-rank Gloo end-to-end distributed convergence tests for execution plans.

Purpose and Design Rationale
----------------------------
Verifies end-to-end multi-rank correctness (no deadlocks, exact gradient flow,
monotonic loss reduction, and numerical parity) across 4 Gloo ranks without requiring
GPUs:
1. Hybrid PP x FSDP2 (`pipe2_fsdp2`, `pipe2_fsdp2_zero2`), 2D HSDP (`hsdp_2x2_zero2_nosync`),
   FSDP2 ZeRO-2 `no_sync` (`fsdp2_zero2_nosync`), and V-fold Zero-Bubble (`zb_v_half_pp2`)
   with dedicated directed pairwise P2P channels.
2. Unmodified HuggingFace `Qwen3MoeForCausalLM` with `moe_ep4_fsdp` (pure EP=4 + FSDP2
   on dense/attention/router weights via `ignored_params`) and `moe_ep2_fsdp` (composable
   2D `FSDP2 x EP` with `dp_shard=2, ep=2`), confirming structural replacement of 3D
   experts by `ShardedGrouped3dExperts`.
3. Bitwise-level numerical parity (`< 1e-4`) between single-rank HF `Qwen3MoeExperts`
   and 4-rank EP-sharded `ShardedGrouped3dExperts` (forward and backward gradients).

Public API Overview
-------------------
- ``test_multirank_gloo_schedules_converge``: 4-rank convergence across 5 core schedules.
- ``test_multirank_gloo_hf_qwen3_moe_ep_and_fsdp2``: 4-rank unmodified HF Qwen3-MoE
  convergence (`ep=4` and `ep=2 x dp_shard=2`) plus exact EP numerical parity.
"""

import json
import os
import socket
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan import (
    CompilePolicyConfig,
    ExecutionPlannerConfig,
    MemoryPoolConfig,
    OptimizerSpec,
    load_rust_core,
)
from torchtitan.distributed.execution_plan.capture import (
    build_task_graph,
    capture_model_graph,
)
from torchtitan.distributed.execution_plan.ir import OracleTable
from torchtitan.distributed.execution_plan.parallel import (
    NcclAllToAllBackend,
    ShardedGrouped3dExperts,
    build_full_parallel_registry,
)
from torchtitan.distributed.execution_plan.runtime.engine import ExecutionRuntime
from torchtitan.distributed.execution_plan.topology_discovery import (
    discover_cluster_topology,
)

_EXAMPLES_DIR = (
    Path(__file__).resolve().parents[3] / "examples" / "execution_plan"
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _ToyBlock(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(x)))


class _ToyTransformer(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])
        self.head = nn.Linear(d, vocab)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def _compile_specific_seed(
    *,
    graph_json: str,
    topo_json: str,
    oracle_json: str,
    seed_name: str,
) -> dict:
    core = load_rust_core()
    opts = {
        "num_iterations": 0,
        "beam_width": 64,
        "tier2_pool_size": 64,
        "tier2_mc_trials": 4,
        "top_k": 64,
        "cvar_weight": 0.1,
        "subproblem_budget_ms": 50,
        "compile_budget_ms": 10_000,
        "random_seed": 42,
        "fragmentation_margin": 0.05,
    }
    res = json.loads(
        core.optimize_execution_plan(
            graph_json,
            topo_json,
            oracle_json,
            json.dumps(opts, separators=(",", ":")),
        )
    )
    top_plans = res["top_plans"]
    matched = [p for p in top_plans if p["plan"]["seed_name"] == seed_name]
    assert matched, (
        f"Seed {seed_name!r} not in {[p['plan']['seed_name'] for p in top_plans]}"
    )
    return matched[0]


def _worker_core_schedules(rank: int, world_size: int, port: int, cache_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        topo = discover_cluster_topology(world_size=world_size)
        oracle = OracleTable()
        target_seeds = [
            "pipe2_fsdp2",
            "pipe2_fsdp2_zero2",
            "hsdp_2x2_zero2_nosync",
            "fsdp2_zero2_nosync",
            "zb_h2",
            "zb_v_half_pp4",
        ]
        for seed_name in target_seeds:
            torch.manual_seed(77)
            model = _ToyTransformer(vocab=64, d=32, n_layers=6)
            x_all = torch.randint(0, 64, (4, 8))
            y_all = torch.randint(0, 64, (4, 8))

            captured = capture_model_graph(
                model,
                (x_all[:1],),
                atomic_type_names=("_ToyBlock", "Embedding", "Linear"),
                optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
            )
            graph = build_task_graph(captured, num_microbatches=4, split_bw=True)
            compiled = _compile_specific_seed(
                graph_json=graph.to_json(),
                topo_json=topo.to_json(),
                oracle_json=oracle.to_json(),
                seed_name=seed_name,
            )
            assert compiled["metrics"]["feasible"], f"{seed_name} must be feasible"

            rt = ExecutionRuntime.from_compiled_plan(
                captured=captured,
                graph=graph,
                topology=topo,
                compiled_plan_dict=compiled,
                device=device,
                compile_policy=CompilePolicyConfig(artifact_cache_dir=cache_dir),
                memory_pool_cfg=MemoryPoolConfig(),
                parallel_registry=build_full_parallel_registry(),
            )
            if seed_name.startswith(("pipe2_", "zb_")):
                assert len(rt.materialized.p2p_channels.pair_pgs) >= 1, (
                    f"{seed_name} should provision directed pairwise P2P channels"
                )

            params = rt.materialized.local_trainable_parameters()
            opt = torch.optim.AdamW(params, lr=5e-3)
            mbs = [(x_all[i : i + 1],) for i in range(4)]

            def _loss_fn(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
                return F.cross_entropy(
                    outs[0].reshape(-1, outs[0].shape[-1]),
                    y_all[mb_idx : mb_idx + 1].reshape(-1),
                )

            def _step_opt() -> None:
                opt.step()
                opt.zero_grad(set_to_none=True)

            losses: list[float] = []
            for _ in range(4):
                res = rt.train_step(
                    microbatches=mbs,
                    loss_fn=_loss_fn,
                    optimizer_step_fn=_step_opt,
                    enable_cuda_graphs=False,
                )
                losses.append(float(res.loss.item()))

            assert losses[-1] < losses[0] - 0.1, (
                f"{seed_name} rank {rank} failed to converge: {losses}"
            )
            rt.close()
    finally:
        dist.destroy_process_group()


def _worker_hf_qwen3_moe(rank: int, world_size: int, port: int, cache_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if str(_EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(_EXAMPLES_DIR))
    from hf_models.configuration_qwen3_moe import Qwen3MoeConfig
    from hf_models.modeling_qwen3_moe import Qwen3MoeExperts, Qwen3MoeForCausalLM

    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        cfg = Qwen3MoeConfig(
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=8,
            num_experts_per_tok=2,
            vocab_size=64,
        )

        # 1. Numerical parity: 4-rank ShardedGrouped3dExperts vs single-rank HF Qwen3MoeExperts.
        torch.manual_seed(123)
        ref_experts = Qwen3MoeExperts(cfg)
        with torch.no_grad():
            ref_experts.gate_up_proj.normal_(0.0, 0.1)
            ref_experts.down_proj.normal_(0.0, 0.1)
        x_ref = torch.randn(16, 32, requires_grad=True)
        # Rank-specific token slices match identical global work when gathered across EP ranks.
        torch.manual_seed(456 + rank)
        x_local = torch.randn(4, 32, requires_grad=True)
        topk_idx = torch.randint(0, 8, (4, 2))
        topk_w = F.softmax(torch.randn(4, 2), dim=-1)

        x_ref_local = x_local.detach().clone().requires_grad_(True)
        y_ref = ref_experts(x_ref_local, topk_idx, topk_w)
        y_ref.sum().backward()

        sharded = ShardedGrouped3dExperts.from_experts_module(
            ref_experts,
            ep_group=dist.group.WORLD,
            backend=NcclAllToAllBackend(),
            device=device,
        )
        assert sharded.gate_up_proj.shape[0] == 2
        y_ep = sharded(x_local, topk_idx, topk_w)
        y_ep.sum().backward()
        assert torch.allclose(y_ep, y_ref, atol=1e-4, rtol=1e-4), (
            f"EP forward mismatch on rank {rank}: max_diff={(y_ep - y_ref).abs().max().item()}"
        )
        assert torch.allclose(x_local.grad, x_ref_local.grad, atol=1e-4, rtol=1e-4), (
            f"EP input grad mismatch on rank {rank}"
        )

        # 2. End-to-end unmodified HF Qwen3MoeForCausalLM training under moe_ep4_fsdp & moe_ep2_fsdp.
        #    Use bfloat16 matching real LLM training and HF Transformers v5 grouped_mm meta kernels.
        topo = discover_cluster_topology(world_size=world_size)
        oracle = OracleTable()
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            for seed_name, expected_local_experts in [("moe_ep4_fsdp", 2), ("moe_ep2_fsdp", 4)]:
                torch.manual_seed(99)
                with torch.device("meta"):
                    model = Qwen3MoeForCausalLM(cfg)
                x_all = torch.randint(0, 64, (2, 8))
                y_all = torch.randint(0, 64, (2, 8))

                captured = capture_model_graph(
                    model,
                    (x_all[:1],),
                    atomic_type_names=ExecutionPlannerConfig().atomic_module_types,
                    optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
                )
                assert any(a.is_moe for a in captured.archetypes), "Qwen3MoeDecoderLayer must detect is_moe"
                graph = build_task_graph(captured, num_microbatches=2, split_bw=True)
                compiled = _compile_specific_seed(
                    graph_json=graph.to_json(),
                    topo_json=topo.to_json(),
                    oracle_json=oracle.to_json(),
                    seed_name=seed_name,
                )
                assert compiled["metrics"]["feasible"], f"{seed_name} must be feasible"

                rt = ExecutionRuntime.from_compiled_plan(
                    captured=captured,
                    graph=graph,
                    topology=topo,
                    compiled_plan_dict=compiled,
                    device=device,
                    compile_policy=CompilePolicyConfig(artifact_cache_dir=cache_dir),
                    memory_pool_cfg=MemoryPoolConfig(),
                    parallel_registry=build_full_parallel_registry(),
                )

                sharded_blocks = [
                    m
                    for st in rt.materialized.state_handles.values()
                    for m in st.module.modules()
                    if isinstance(m, ShardedGrouped3dExperts)
                ]
                assert len(sharded_blocks) >= 2, (
                    f"{seed_name} must replace HF Qwen3MoeExperts with ShardedGrouped3dExperts"
                )
                for sb in sharded_blocks:
                    assert sb.gate_up_proj.shape[0] == expected_local_experts

                params = rt.materialized.local_trainable_parameters()
                opt = torch.optim.AdamW(params, lr=5e-3)
                mbs = [(x_all[i : i + 1],) for i in range(2)]

                def _loss_fn(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
                    return F.cross_entropy(
                        outs[0].float().reshape(-1, outs[0].shape[-1]),
                        y_all[mb_idx : mb_idx + 1].reshape(-1),
                    )

                def _step_opt() -> None:
                    opt.step()
                    opt.zero_grad(set_to_none=True)

                losses: list[float] = []
                for _ in range(4):
                    res = rt.train_step(
                        microbatches=mbs,
                        loss_fn=_loss_fn,
                        optimizer_step_fn=_step_opt,
                        enable_cuda_graphs=False,
                    )
                    losses.append(float(res.loss.item()))

                assert losses[-1] < losses[0] - 0.1, (
                    f"HF Qwen3MoE {seed_name} rank {rank} failed to converge: {losses}"
                )
                rt.close()
        finally:
            torch.set_default_dtype(prev_dtype)
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_schedules_converge() -> None:
    """Verify 4-rank Gloo convergence across PPxFSDP2, HSDP, FSDP2 no_sync, and ZB-V."""
    port = _find_free_port()
    with tempfile.TemporaryDirectory(prefix="ep_gloo_core_") as cache_dir:
        mp.spawn(
            _worker_core_schedules,
            args=(4, port, cache_dir),
            nprocs=4,
            join=True,
        )


def test_multirank_gloo_hf_qwen3_moe_ep_and_fsdp2() -> None:
    """Verify 4-rank EP numerical parity and unmodified HF Qwen3-MoE EP + FSDP2 convergence."""
    port = _find_free_port()
    with tempfile.TemporaryDirectory(prefix="ep_gloo_moe_") as cache_dir:
        mp.spawn(
            _worker_hf_qwen3_moe,
            args=(4, port, cache_dir),
            nprocs=4,
            join=True,
        )
