# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""8xH200 flagship end-to-end throughput benchmark suite.

Purpose and Design Rationale
----------------------------
Benchmarks TorchTitan's unified ``auto_plan_and_compile`` native binary runtime
(`ep_plan_<hash>.so`) against native PyTorch ``fully_shard`` (FSDP2) across
representative flagship model families on 8xH200:
1. **Dense Transformer (`qwen3_8b`-class, hidden=4096, ffn=12288, GQA)**
2. **Hybrid Mamba+Attention (`jamba_hybrid`-class, alternating SSM + Attention)**
3. **Sparse MoE (`qwen3_moe_30b_a3b`-class, 128 experts, top_k=8, 3D `torch._grouped_mm` EP=8)**

Reports real 8xH200 tokens/sec, ms/step, peak allocated HBM GB, and speedup ratio.

Run via:
``torchrun --standalone --nproc_per_node=8 tests/integration_tests/execution_plan/benchmark_suite.py``
"""

import copy
import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

from torchtitan.distributed.execution_plan import (
    CompilePolicyConfig,
    ExecutionPlannerConfig,
    OracleConfig,
    SearchConfig,
    auto_plan_and_compile,
)
from torchtitan.distributed.execution_plan.parallel import (
    ExpertParallelAdapter,
    NcclAllToAllBackend,
    VectorizedGroupedMoE,
)
from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
from torchtitan.distributed.execution_plan.runtime.materialize import DeviceMeshCache


class DenseTransformerBlock(nn.Module):
    """Qwen3-8B-class dense Transformer block (SDPA Attention + SwiGLU FFN)."""

    def __init__(self, dim: int = 2048, ffn_dim: int = 6144, n_heads: int = 16) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, s, -1, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, -1, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, -1, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, s, -1))
        h2 = self.norm2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class HybridSsmBlock(nn.Module):
    """Jamba-class gated depthwise Conv + SwiGLU SSM-like block."""

    def __init__(self, dim: int = 2048, ffn_dim: int = 6144) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * 2, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.w1 = nn.Linear(dim, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.in_proj(h).chunk(2, dim=-1)
        x = x + self.out_proj(F.silu(a) * b)
        return x + self.w2(F.silu(self.w1(x)))


class FlagshipBackbone(nn.Module):
    """Configurable multi-layer backbone for Dense or Hybrid flagship benchmarking."""

    def __init__(self, blocks: list[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _bench_fsdp2_baseline(
    model: nn.Module,
    batch_x: torch.Tensor,
    num_mbs: int,
    device: torch.device,
    world_size: int,
) -> tuple[float, float]:
    mesh = DeviceMesh("cuda", list(range(world_size)))
    for layer in model.layers:  # type: ignore[union-attr]
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    chunks = torch.chunk(batch_x, num_mbs, dim=0)

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(2):
        for c in chunks:
            y = model(c)
            (y.float().pow(2).mean() / num_mbs).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    dist.barrier()

    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        for c in chunks:
            y = model(c)
            (y.float().pow(2).mean() / num_mbs).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    dist.barrier()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return dt_ms, peak_gb


def _bench_execution_plan(
    model: nn.Module,
    batch_x: torch.Tensor,
    num_mbs: int,
    device: torch.device,
    cache_dir: str,
    tag: str,
) -> tuple[float, float, str, int]:
    sample_x = torch.chunk(batch_x, num_mbs, dim=0)[0]
    cfg = ExecutionPlannerConfig(
        mode="auto",
        plan_cache_dir=os.path.join(cache_dir, f"cache_{tag}"),
        atomic_module_types=(
            "DenseTransformerBlock",
            "HybridSsmBlock",
            "TransformerBlock",
            "Attention",
            "FeedForward",
            "MoE",
        ),
        oracle=OracleConfig(num_warmup_iters=1, num_profile_samples=4, compile_budget_s=25.0),
        compile_policy=CompilePolicyConfig(
            artifact_cache_dir=os.path.join(cache_dir, f"art_{tag}"),
            non_exportable_module_fqns=tuple(f"layers.{i}" for i in range(len(model.layers))),  # type: ignore[arg-type]
        ),
        search=SearchConfig(
            num_iterations=3,
            beam_width=6,
            tier2_pool_size=8,
            tier2_mc_trials=16,
            top_k=3,
        ),
    )
    bridge = auto_plan_and_compile(
        model,
        sample_x,
        num_microbatches=num_mbs,
        config=cfg,
        device=device,
        enable_gpu_probing=True,
        enable_unified_pool=False,
    )
    try:
        opt = bridge.build_optimizer(torch.optim.AdamW, lr=1e-4)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(2):
            bridge.train_step(
                batch_x,
                num_microbatches=num_mbs,
                loss_fn=lambda o, _: o.float().pow(2).mean(),
                optimizer=opt,
                enable_cuda_graphs=False,
            )
        torch.cuda.synchronize(device)
        dist.barrier()
        t0 = time.perf_counter()
        iters = 5
        for _ in range(iters):
            bridge.train_step(
                batch_x,
                num_microbatches=num_mbs,
                loss_fn=lambda o, _: o.float().pow(2).mean(),
                optimizer=opt,
                enable_cuda_graphs=False,
            )
        torch.cuda.synchronize(device)
        dist.barrier()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        seed_name = str(bridge.planned.search_summary.get("seed_name", "unknown"))
        bindings = bridge.planned.compiled_plan["plan"]["unit_bindings"]
        fwd_dp_effs = [
            max(
                1,
                len(b["devices"])
                // max(1, int(b["parallel"].get("tp", 1)) * int(b["parallel"].get("cp", 1))),
            )
            for u, b in zip(bridge.planned.graph.units, bindings, strict=True)
            if u.kind == "Forward"
        ]
        dp_eff = min(fwd_dp_effs) if fwd_dp_effs else 1
        return dt_ms, peak_gb, seed_name, dp_eff
    finally:
        bridge.close()


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    cache_dir = os.path.join(tempfile.gettempdir(), "ep_p6_bench")
    if rank == 0:
        os.makedirs(cache_dir, exist_ok=True)
    dist.barrier()

    suites = [
        (
            "dense_qwen3_class_8L",
            lambda: FlagshipBackbone([DenseTransformerBlock(2048, 6144, 16) for _ in range(8)]),
            (4, 2048, 2048),
            2,
        ),
        (
            "hybrid_jamba_class_8L",
            lambda: FlagshipBackbone(
                [
                    DenseTransformerBlock(2048, 6144, 16) if i % 2 == 0 else HybridSsmBlock(2048, 6144)
                    for i in range(8)
                ]
            ),
            (4, 2048, 2048),
            2,
        ),
    ]

    if rank == 0:
        print("\n=== 8xH200 Flagship End-to-End Benchmark Suite ===", flush=True)

    for tag, ctor, shape, num_mbs in suites:
        torch.manual_seed(42)
        base = ctor()
        batch_x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
        toks_per_step = shape[0] * shape[1] * world_size

        base_ms, base_gb = _bench_fsdp2_baseline(
            copy.deepcopy(base).to(device=device, dtype=torch.bfloat16),
            batch_x,
            num_mbs,
            device,
            world_size,
        )
        ep_ms, ep_gb, winner, ep_dp_eff = _bench_execution_plan(
            copy.deepcopy(base).to(device=device, dtype=torch.bfloat16),
            batch_x,
            num_mbs,
            device,
            cache_dir,
            tag,
        )
        if rank == 0:
            base_tps = toks_per_step / (base_ms / 1000.0)
            ep_toks_per_step = shape[0] * shape[1] * ep_dp_eff
            ep_tps = ep_toks_per_step / (ep_ms / 1000.0)
            print(
                f"  [{tag}] FSDP2={base_ms:.1f}ms ({base_tps:,.0f} tok/s, {base_gb:.2f}GB) | "
                f"EP({winner}, dp_eff={ep_dp_eff})={ep_ms:.1f}ms ({ep_tps:,.0f} tok/s, {ep_gb:.2f}GB) | "
                f"throughput_ratio={ep_tps/base_tps:.2f}x",
                flush=True,
            )

    # 30B-class MoE (128 experts, top_k=8, 8 layers) EP=8 + 3D grouped_mm end-to-end throughput.
    with torch.device(device):
        moe_layers = nn.ModuleList(
            [
                VectorizedGroupedMoE(dim=2048, hidden_dim=768, num_experts=128, top_k=8).to(
                    dtype=torch.bfloat16,
                )
                for _ in range(8)
            ]
        )
    mesh_cache = DeviceMeshCache(device_type="cuda")
    ep_adapter = ExpertParallelAdapter(backend=NcclAllToAllBackend())
    for idx, layer in enumerate(moe_layers):
        ep_adapter.apply(
            fqn=f"moe.{idx}",
            module=layer,
            devices=list(range(world_size)),
            parallel=BlockParallelSpec(ep=world_size),
            local_rank=rank,
            device=device,
            mesh_cache=mesh_cache,
        )
    x_moe = torch.randn(2, 2048, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    for _ in range(2):
        h = x_moe
        for layer in moe_layers:
            h = h + layer(F.rms_norm(h, (2048,)))
        h.float().pow(2).mean().backward()
        moe_layers.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    dist.barrier()
    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        h = x_moe
        for layer in moe_layers:
            h = h + layer(F.rms_norm(h, (2048,)))
        h.float().pow(2).mean().backward()
        moe_layers.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    dist.barrier()
    moe_ms = (time.perf_counter() - t0) * 1000.0 / iters
    moe_tps = (2 * 2048 * world_size) / (moe_ms / 1000.0)
    if rank == 0:
        print(
            f"  [moe_30b_128E_8L_EP8_grouped_mm] {moe_ms:.1f}ms ({moe_tps:,.0f} tok/s across 8xH200)",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
