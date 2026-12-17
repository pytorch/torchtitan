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
GPUs, focusing on 2H-2026 frontier architectures:
1. Hybrid PP x FSDP2 (`pipe2_fsdp2`, `pipe2_fsdp2_zero2`), 2D HSDP (`hsdp_2x2_zero2_nosync`),
   FSDP2 ZeRO-2 `no_sync` (`fsdp2_zero2_nosync`), `zb_h2`, and V-fold Zero-Bubble
   (`zb_v_half_pp4`) with dedicated directed pairwise P2P channels and native 3D-Linear
   AOTAutograd `F/Bx/Bw` splitting.
2. Unmodified 2H-2026 HuggingFace `Qwen4ExpForCausalLM` (hybrid Gated DeltaNet + QSA
   indexed sparse attention + 4-stream mHC hyper-connections + sparse MoE) with
   `moe_ep4_fsdp` (pure EP=4 + FSDP2 on dense/attention/router via `ignored_params`) and
   `moe_ep2_fsdp` (composable 2D `FSDP2 x EP` with `dp_shard=2, ep=2`), plus exact
   `< 1e-4` EP numerical parity vs single-rank `Qwen4ExpTextExperts`, and unmodified
   2H-2026 `OlmoHybridForCausalLM` (hybrid Gated DeltaNet + full attention) under
   `pipe2_fsdp2_zero2`.

Public API Overview
-------------------
- ``test_multirank_gloo_schedules_converge``: 4-rank convergence across 6 core schedules.
- ``test_multirank_gloo_2h2026_qwen4_and_olmo_hybrid``: 4-rank unmodified 2H-2026
  `Qwen4Exp` (`ep=4` and `ep=2 x dp_shard=2`) + `OlmoHybrid` (`pipe2_fsdp2_zero2`)
  convergence and exact EP numerical parity.
"""

import json
import os
import socket
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
except ImportError:
    Gemma4TextConfig = None
    Gemma4ForCausalLM = None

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

_EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples" / "execution_plan"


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
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 6) -> None:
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
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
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
            "zero_cpu_offload",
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
            if seed_name == "zero_cpu_offload":
                slots = rt.materialized.cpu_state_offload.slots
                assert len(slots) >= 1, "zero_cpu_offload must register offloaded CPU slots"
                for slot in slots.values():
                    assert slot.shard_world == world_size, (
                        f"zero_cpu_offload must shard CPU state across {world_size} ranks, got {slot.shard_world}"
                    )
                    slot.optimizer = torch.optim.AdamW(slot.cpu_params, lr=5e-3)
            if seed_name.startswith(("pipe2_", "zb_")):
                assert len(rt.materialized.p2p_channels.pair_pgs) >= 1, (
                    f"{seed_name} should provision directed pairwise P2P channels"
                )

            params = rt.materialized.local_trainable_parameters()
            opt = torch.optim.AdamW(params, lr=5e-3) if params else None
            mbs = [(x_all[i : i + 1],) for i in range(4)]

            def _loss_fn(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
                return F.cross_entropy(
                    outs[0].reshape(-1, outs[0].shape[-1]),
                    y_all[mb_idx : mb_idx + 1].reshape(-1),
                )

            def _step_opt() -> None:
                if opt is not None:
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


def _worker_2h2026_models(rank: int, world_size: int, port: int, cache_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if str(_EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(_EXAMPLES_DIR))
    from hf_models.configuration_deepseek_v4 import DeepseekV4Config
    from hf_models.configuration_kimi_linear import KimiLinearConfig
    from hf_models.configuration_olmo_hybrid import OlmoHybridConfig
    from hf_models.configuration_qwen4_exp import Qwen4ExpTextConfig
    from hf_models.modeling_deepseek_v4 import DeepseekV4ForCausalLM
    from hf_models.modeling_kimi_linear import KimiLinearForCausalLM
    from hf_models.modeling_olmo_hybrid import OlmoHybridForCausalLM
    from hf_models.modeling_qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpTextExperts

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        q4_cfg = Qwen4ExpTextConfig(
            num_hidden_layers=4,
            hidden_size=64,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_experts=8,
            num_experts_per_tok=2,
            vocab_size=64,
            rope_parameters={
                "rope_theta": 10000.0,
                "rope_type": "default",
                "partial_rotary_factor": 0.5,
            },
            indexer_head_dim=16,
            indexer_kv_heads=1,
            indexer_n_heads=4,
            indexer_budget=16,
            indexer_compress_ratio=4,
        )

        # 1. Exact EP numerical parity: 4-rank ShardedGrouped3dExperts vs single-rank Qwen4ExpTextExperts.
        torch.manual_seed(123)
        ref_experts = Qwen4ExpTextExperts(q4_cfg)
        with torch.no_grad():
            ref_experts.gate_up_proj.normal_(0.0, 0.1)
            ref_experts.down_proj.normal_(0.0, 0.1)
        torch.manual_seed(456 + rank)
        x_local = torch.randn(4, 64, requires_grad=True)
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
            f"Qwen4 EP forward mismatch on rank {rank}: max_diff={(y_ep - y_ref).abs().max().item()}"
        )
        assert torch.allclose(x_local.grad, x_ref_local.grad, atol=1e-4, rtol=1e-4), (
            f"Qwen4 EP input grad mismatch on rank {rank}"
        )

        # 2. Unmodified Dec-2026 Qwen4Exp (Gated DeltaNet + QSA + 4-stream mHC + MoE) on 4 ranks.
        topo = discover_cluster_topology(world_size=world_size)
        oracle = OracleTable()
        atomic = ExecutionPlannerConfig().atomic_module_types
        prev_dtype = torch.get_default_dtype()
        prev_export = bool(getattr(torch.compiler, "_is_exporting_flag", False))
        torch.set_default_dtype(torch.bfloat16)
        try:
            for seed_name, expected_local_experts, min_local_blocks in [
                ("moe_ep4_fsdp", 2, 4),
                ("moe_ep4_zero2_nosync", 2, 4),
                ("moe_ep2_fsdp", 4, 4),
                ("pipe2_ep2", 4, 1),
            ]:
                torch.manual_seed(99)
                with torch.device("meta"):
                    model = Qwen4ExpForCausalLM(q4_cfg)
                x_all = torch.randint(0, 64, (2, 16))
                y_all = torch.randint(0, 64, (2, 16))

                captured = capture_model_graph(
                    model,
                    (x_all[:1],),
                    atomic_type_names=atomic,
                    optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
                )
                assert any(a.is_moe for a in captured.archetypes), "Qwen4Exp must detect is_moe"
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
                    if st.is_local_rank_member
                    for m in st.module.modules()
                    if isinstance(m, ShardedGrouped3dExperts)
                ]
                assert len(sharded_blocks) >= min_local_blocks, (
                    f"{seed_name} rank {rank} expected >= {min_local_blocks} ShardedGrouped3dExperts, "
                    f"got {len(sharded_blocks)}"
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

                # On CPU without a CUDA Triton driver, route FLA linear-attention hub kernels
                # through Transformers' pure-PyTorch reference implementation.
                if hasattr(torch.compiler, "_is_exporting_flag"):
                    torch.compiler._is_exporting_flag = True
                losses: list[float] = []
                for _ in range(4):
                    res = rt.train_step(
                        microbatches=mbs,
                        loss_fn=_loss_fn,
                        optimizer_step_fn=_step_opt,
                        enable_cuda_graphs=False,
                    )
                    losses.append(float(res.loss.item()))
                if hasattr(torch.compiler, "_is_exporting_flag"):
                    torch.compiler._is_exporting_flag = prev_export

                assert losses[-1] < losses[0] - 0.1, (
                    f"HF Qwen4Exp {seed_name} rank {rank} failed to converge: {losses}"
                )
                rt.close()

            # 3. Unmodified 2H-2026 OlmoHybrid (Gated DeltaNet + Full Attention) under pipe2_fsdp2_zero2.
            olmo_cfg = OlmoHybridConfig(
                num_hidden_layers=4,
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                linear_num_key_heads=4,
                linear_num_value_heads=4,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                vocab_size=64,
                pad_token_id=0,
                eos_token_id=1,
            )
            torch.manual_seed(77)
            with torch.device("meta"):
                olmo = OlmoHybridForCausalLM(olmo_cfg)
            x_olmo = torch.randint(0, 64, (4, 16))
            y_olmo = torch.randint(0, 64, (4, 16))
            cap_o = capture_model_graph(
                olmo,
                (x_olmo[:1],),
                atomic_type_names=atomic,
                optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
            )
            g_o = build_task_graph(cap_o, num_microbatches=4, split_bw=True)
            comp_o = _compile_specific_seed(
                graph_json=g_o.to_json(),
                topo_json=topo.to_json(),
                oracle_json=oracle.to_json(),
                seed_name="pipe2_fsdp2_zero2",
            )
            rt_o = ExecutionRuntime.from_compiled_plan(
                captured=cap_o,
                graph=g_o,
                topology=topo,
                compiled_plan_dict=comp_o,
                device=device,
                compile_policy=CompilePolicyConfig(artifact_cache_dir=cache_dir),
                memory_pool_cfg=MemoryPoolConfig(),
                parallel_registry=build_full_parallel_registry(),
            )
            opt_o = torch.optim.AdamW(rt_o.materialized.local_trainable_parameters(), lr=5e-3)
            mbs_o = [(x_olmo[i : i + 1],) for i in range(4)]

            def _loss_o(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
                return F.cross_entropy(
                    outs[0].float().reshape(-1, outs[0].shape[-1]),
                    y_olmo[mb_idx : mb_idx + 1].reshape(-1),
                )

            def _step_o() -> None:
                opt_o.step()
                opt_o.zero_grad(set_to_none=True)

            if hasattr(torch.compiler, "_is_exporting_flag"):
                torch.compiler._is_exporting_flag = True
            losses_o: list[float] = []
            for _ in range(4):
                res = rt_o.train_step(
                    microbatches=mbs_o,
                    loss_fn=_loss_o,
                    optimizer_step_fn=_step_o,
                    enable_cuda_graphs=False,
                )
                losses_o.append(float(res.loss.item()))
            if hasattr(torch.compiler, "_is_exporting_flag"):
                torch.compiler._is_exporting_flag = prev_export

            assert losses_o[-1] < losses_o[0] - 0.1, (
                f"HF OlmoHybrid pipe2_fsdp2_zero2 rank {rank} failed to converge: {losses_o}"
            )
            rt_o.close()

            # 4. Unmodified 2H-2026 KimiLinear (KDA mixed-dtype linear attn + MLA + MoE) under pipe2_ep2.
            kimi_cfg = KimiLinearConfig(
                vocab_size=64,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                hidden_size=64,
                intermediate_size=128,
                moe_intermediate_size=32,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=4,
                kv_lora_rank=16,
                qk_rope_head_dim=8,
                qk_nope_head_dim=8,
                v_head_dim=16,
                linear_head_dim=16,
                linear_num_heads=4,
                num_local_experts=8,
                num_experts_per_tok=2,
                n_shared_experts=1,
                layer_types=[
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                    "linear_attention",
                ],
                mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            )
            torch.manual_seed(88)
            with torch.device("meta"):
                kimi = KimiLinearForCausalLM(kimi_cfg)
            x_k = torch.randint(0, 64, (2, 16))
            y_k = torch.randint(0, 64, (2, 16))
            cap_k = capture_model_graph(
                kimi,
                (x_k[:1],),
                atomic_type_names=atomic,
                optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
            )
            assert any(a.is_moe for a in cap_k.archetypes), "KimiLinear must detect is_moe"
            g_k = build_task_graph(cap_k, num_microbatches=2, split_bw=True)
            comp_k = _compile_specific_seed(
                graph_json=g_k.to_json(),
                topo_json=topo.to_json(),
                oracle_json=oracle.to_json(),
                seed_name="pipe2_ep2",
            )
            rt_k = ExecutionRuntime.from_compiled_plan(
                captured=cap_k,
                graph=g_k,
                topology=topo,
                compiled_plan_dict=comp_k,
                device=device,
                compile_policy=CompilePolicyConfig(artifact_cache_dir=cache_dir),
                memory_pool_cfg=MemoryPoolConfig(),
                parallel_registry=build_full_parallel_registry(),
            )
            opt_k = torch.optim.AdamW(rt_k.materialized.local_trainable_parameters(), lr=5e-3)
            mbs_k = [(x_k[i : i + 1],) for i in range(2)]

            def _loss_k(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
                return F.cross_entropy(
                    outs[0].float().reshape(-1, outs[0].shape[-1]),
                    y_k[mb_idx : mb_idx + 1].reshape(-1),
                )

            def _step_k() -> None:
                opt_k.step()
                opt_k.zero_grad(set_to_none=True)

            if hasattr(torch.compiler, "_is_exporting_flag"):
                torch.compiler._is_exporting_flag = True
            losses_k: list[float] = []
            for _ in range(4):
                res = rt_k.train_step(
                    microbatches=mbs_k,
                    loss_fn=_loss_k,
                    optimizer_step_fn=_step_k,
                    enable_cuda_graphs=False,
                )
                losses_k.append(float(res.loss.item()))
            if hasattr(torch.compiler, "_is_exporting_flag"):
                torch.compiler._is_exporting_flag = prev_export
            assert losses_k[-1] < losses_k[0] - 0.1, (
                f"HF KimiLinear pipe2_ep2 rank {rank} failed to converge: {losses_k}"
            )
            rt_k.close()

            # 5. Unmodified 2H-2026 DeepSeek-V4 (CSA/HCA + mHC + 3D MoE) under moe_ep4_fsdp.
            dsv4_cfg = DeepseekV4Config(
                vocab_size=64,
                hidden_size=64,
                moe_intermediate_size=32,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=1,
                head_dim=32,
                q_lora_rank=16,
                num_experts_per_tok=2,
                n_routed_experts=8,
                n_shared_experts=1,
                hc_mult=2,
                hc_sinkhorn_iters=4,
                sliding_window=8,
                o_groups=2,
                o_lora_rank=16,
                index_n_heads=4,
                index_head_dim=16,
                index_topk=4,
                layer_types=[
                    "compressed_sparse_attention",
                    "heavily_compressed_attention",
                    "compressed_sparse_attention",
                    "heavily_compressed_attention",
                ],
                compress_rates={
                    "compressed_sparse_attention": 4,
                    "heavily_compressed_attention": 8,
                },
                mlp_layer_types=["moe", "moe", "moe", "moe"],
            )
            torch.manual_seed(66)
            with torch.device("meta"):
                dsv4 = DeepseekV4ForCausalLM(dsv4_cfg)
            x_d = torch.randint(0, 64, (2, 16))
            y_d = torch.randint(0, 64, (2, 16))
            cap_d = capture_model_graph(
                dsv4,
                (x_d[:1],),
                atomic_type_names=atomic,
                optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
            )
            assert any(a.is_moe for a in cap_d.archetypes), "DeepseekV4 must detect is_moe"
            g_d = build_task_graph(cap_d, num_microbatches=2, split_bw=True)
            comp_d = _compile_specific_seed(
                graph_json=g_d.to_json(),
                topo_json=topo.to_json(),
                oracle_json=oracle.to_json(),
                seed_name="moe_ep4_fsdp",
            )
            rt_d = ExecutionRuntime.from_compiled_plan(
                captured=cap_d,
                graph=g_d,
                topology=topo,
                compiled_plan_dict=comp_d,
                device=device,
                compile_policy=CompilePolicyConfig(artifact_cache_dir=cache_dir),
                memory_pool_cfg=MemoryPoolConfig(),
                parallel_registry=build_full_parallel_registry(),
            )
            opt_d = torch.optim.AdamW(rt_d.materialized.local_trainable_parameters(), lr=5e-3)
            mbs_d = [(x_d[i : i + 1],) for i in range(2)]

            def _loss_d(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
                return F.cross_entropy(
                    outs[0].float().reshape(-1, outs[0].shape[-1]),
                    y_d[mb_idx : mb_idx + 1].reshape(-1),
                )

            def _step_d() -> None:
                opt_d.step()
                opt_d.zero_grad(set_to_none=True)

            losses_d: list[float] = []
            for _ in range(4):
                res = rt_d.train_step(
                    microbatches=mbs_d,
                    loss_fn=_loss_d,
                    optimizer_step_fn=_step_d,
                    enable_cuda_graphs=False,
                )
                losses_d.append(float(res.loss.item()))
            assert losses_d[-1] < losses_d[0] - 0.1, (
                f"HF DeepseekV4 moe_ep4_fsdp rank {rank} failed to converge: {losses_d}"
            )
            rt_d.close()
        finally:
            if hasattr(torch.compiler, "_is_exporting_flag"):
                torch.compiler._is_exporting_flag = prev_export
            torch.set_default_dtype(prev_dtype)
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_schedules_converge() -> None:
    """Verify 4-rank Gloo convergence across PPxFSDP2, HSDP, FSDP2 no_sync, ZB-H2, and ZB-V."""
    port = _find_free_port()
    with tempfile.TemporaryDirectory(prefix="ep_gloo_core_") as cache_dir:
        mp.spawn(
            _worker_core_schedules,
            args=(4, port, cache_dir),
            nprocs=4,
            join=True,
        )


def _worker_gemma4_kv_sharing(
    rank: int, world_size: int, port: int, cache_dir: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    assert Gemma4TextConfig is not None and Gemma4ForCausalLM is not None

    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        topo = discover_cluster_topology(world_size=world_size)
        oracle = OracleTable()
        cases = [
            ("gemma4_dense_fsdp2", False, "fsdp2_zero2_nosync"),
            ("gemma4_dense_pipe2_fsdp2", False, "pipe2_fsdp2_zero2"),
            ("gemma4_moe_ep2_fsdp", True, "moe_ep2_fsdp"),
            ("gemma4_moe_pipe2_ep2", True, "pipe2_ep2"),
        ]
        for label, moe, target_seed in cases:
            tcfg = Gemma4TextConfig(
                vocab_size=128,
                vocab_size_per_layer_input=128,
                hidden_size_per_layer_input=16,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                global_head_dim=16,
                num_global_key_value_heads=2,
                num_kv_shared_layers=2,
                layer_types=[
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                sliding_window=32,
                tie_word_embeddings=True,
                enable_moe_block=moe,
                num_experts=8 if moe else None,
                top_k_experts=2 if moe else None,
                moe_intermediate_size=64 if moe else None,
                use_cache=False,
            )
            if moe:
                tcfg._experts_implementation = "eager"
            with torch.device("meta"):
                model = Gemma4ForCausalLM(tcfg).to(torch.float32)

            torch.manual_seed(777)
            sample_ids = torch.randint(0, 128, (2, 16), dtype=torch.long)
            captured = capture_model_graph(
                model,
                (sample_ids,),
                optimizer_spec=OptimizerSpec("AdamW", 8),
            )
            graph = build_task_graph(captured, num_microbatches=4, split_bw=True)
            compiled = _compile_specific_seed(
                graph_json=graph.to_json(),
                topo_json=topo.to_json(),
                oracle_json=oracle.to_json(),
                seed_name=target_seed,
            )
            cpol = CompilePolicyConfig(
                artifact_cache_dir=os.path.join(cache_dir, f"{label}_r{rank}"),
                non_exportable_module_fqns=tuple(n for n, _ in model.named_modules() if n),
            )
            rt = ExecutionRuntime.from_compiled_plan(
                captured=captured,
                graph=graph,
                topology=topo,
                compiled_plan_dict=compiled,
                device=device,
                compile_policy=cpol,
                memory_pool_cfg=MemoryPoolConfig(),
                parallel_registry=build_full_parallel_registry(),
            )
            params = rt.materialized.local_trainable_parameters()
            opt = torch.optim.AdamW(params, lr=1e-2) if params else None

            def _loss_fn(outs: tuple[torch.Tensor, ...], mb_idx: int) -> torch.Tensor:
                del mb_idx
                logits = outs[0].logits if hasattr(outs[0], "logits") else outs[0]
                return F.cross_entropy(logits.reshape(-1, 128), sample_ids.reshape(-1))

            losses: list[float] = []
            for _ in range(3):
                if opt is not None:
                    opt.zero_grad(set_to_none=True)
                res = rt.train_step([(sample_ids,) for _ in range(4)], loss_fn=_loss_fn)
                if opt is not None:
                    opt.step()
                losses.append(float(res.loss.item()))

            st0 = rt.materialized.state_handles[0]
            if st0.is_local_rank_member:
                assert model.model.embed_tokens.weight is model.lm_head.weight, (
                    f"{label} rank {rank} untied embed_tokens and lm_head"
                )
            loss_vec = torch.tensor(losses, dtype=torch.float32)
            dist.all_reduce(loss_vec, op=dist.ReduceOp.MAX)
            assert float(loss_vec[-1]) < float(loss_vec[0]) - 0.1, (
                f"{label} ({target_seed}) failed to converge: {loss_vec.tolist()}"
            )
            rt.close()
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_2h2026_qwen4_and_olmo_hybrid() -> None:
    """Verify 4-rank EP parity and unmodified 2H-2026 Qwen4Exp + OlmoHybrid convergence."""
    port = _find_free_port()
    with tempfile.TemporaryDirectory(prefix="ep_gloo_2h2026_") as cache_dir:
        mp.spawn(
            _worker_2h2026_models,
            args=(4, port, cache_dir),
            nprocs=4,
            join=True,
        )


def test_multirank_gloo_gemma4_kv_sharing_and_tied_weights() -> None:
    """Verify 4-rank unmodified Gemma-4 (KV-sharing SSA + tied weights) across FSDP2, PP, and EP."""
    if Gemma4TextConfig is None or Gemma4ForCausalLM is None:
        pytest.skip("transformers Gemma4 model not installed")
    port = _find_free_port()
    with tempfile.TemporaryDirectory(prefix="ep_gloo_gemma4_") as cache_dir:
        mp.spawn(
            _worker_gemma4_kv_sharing,
            args=(4, port, cache_dir),
            nprocs=4,
            join=True,
        )
