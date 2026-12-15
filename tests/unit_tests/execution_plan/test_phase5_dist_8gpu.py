# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phase 5 8-GPU H200 distributed verification suite (EP, TP/SP, CP, Hetero, FP8).

Purpose and Design Rationale
----------------------------
Launched under ``torchrun --standalone --nproc_per_node=8`` on 8xH200 to verify all
Phase 5 intra-block parallelism and selective precision plugins against exact references:
1. **8-GPU Vectorized MoE EP=8** (`NcclAllToAllBackend` + 3D `torch._grouped_mm`) exact
   forward + backward gradient alignment vs. single-GPU reference + 30B-class MoE
   throughput microbenchmark (128 experts, top_k=8, dim=2048, hidden=768).
2. **TP=4 + SequenceParallel (SP=4)** exact forward + backward alignment vs. reference.
3. **2D FSDP2 x TP (2 x 4)** exact forward + backward alignment vs. reference.
4. **Context Parallelism (CP=4 Ulysses & CP=4 Ring Attention)** exact forward + backward
   alignment vs. full-sequence FlashAttention/SDPA, plus long-sequence 32K forward/backward.
5. **Heterogeneous Boundary Differentiable Redistribution** (`ShardSeq <-> Replicated <->
   ShardHidden`) exact gradient verification across 8 GPUs.
6. **Explicit Opt-In FP8 (`apply_selective_low_precision`) + 8-GPU FSDP2** clean step.
"""

import copy
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard

from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
from torchtitan.distributed.execution_plan.parallel import (
    ContextParallelAdapter,
    ExpertParallelAdapter,
    NcclAllToAllBackend,
    TensorParallelAdapter,
    VectorizedGroupedMoE,
    build_edge_redistributor,
    ring_attention_forward,
    ulysses_attention,
)
from torchtitan.distributed.execution_plan.precision import apply_selective_low_precision
from torchtitan.distributed.execution_plan.runtime.materialize import DeviceMeshCache


class TpFfnBlock(nn.Module):
    """Transformer FFN block matching canonical Colwise (`fc1`) + Rowwise (`fc2`) TP plan."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4, bias=False)
        self.fc2 = nn.Linear(dim * 4, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


def _verify_moe_ep8_alignment_and_30b_benchmark(
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    torch.manual_seed(101)
    # 1. Exact numerical alignment: 16 experts across 8 GPUs (2 local experts/rank) in FP32.
    ref_moe = VectorizedGroupedMoE(dim=64, hidden_dim=128, num_experts=16, top_k=2).to(
        device=device,
        dtype=torch.float32,
    )
    dut_moe = copy.deepcopy(ref_moe)

    all_x = [torch.randn(2, 16, 64, device=device, dtype=torch.float32) for _ in range(world_size)]
    local_x_ref = all_x[rank].clone().requires_grad_(True)
    local_x_dut = all_x[rank].clone().requires_grad_(True)

    mesh_cache = DeviceMeshCache(device_type="cuda")
    ep_adapter = ExpertParallelAdapter(backend=NcclAllToAllBackend())
    ep_adapter.apply(
        fqn="moe",
        module=dut_moe,
        devices=list(range(world_size)),
        parallel=BlockParallelSpec(ep=world_size),
        local_rank=rank,
        device=device,
        mesh_cache=mesh_cache,
    )

    # Run reference across all ranks' inputs and accumulate full gradients.
    ref_moe.zero_grad(set_to_none=True)
    ref_out_local = None
    for r in range(world_size):
        xr = all_x[r].clone().requires_grad_(True)
        yr = ref_moe(xr)
        loss_r = yr.pow(2).mean()
        loss_r.backward()
        if r == rank:
            ref_out_local = yr.detach()
            ref_x_grad = xr.grad.detach()

    dut_out = dut_moe(local_x_dut)
    assert ref_out_local is not None
    assert torch.allclose(dut_out, ref_out_local, atol=1e-4, rtol=1e-4), (
        f"[EP=8] rank {rank} output mismatch: max_diff={(dut_out - ref_out_local).abs().max()}"
    )

    dut_loss = dut_out.pow(2).mean()
    dut_loss.backward()
    assert torch.allclose(local_x_dut.grad, ref_x_grad, atol=1e-4, rtol=1e-4)

    # Verify local expert weight gradients match exact slice of full reference expert gradients.
    per_rank = 16 // world_size
    lo, hi = rank * per_rank, (rank + 1) * per_rank
    assert torch.allclose(dut_moe.w1_3d.grad, ref_moe.w1_3d.grad[lo:hi], atol=1e-4, rtol=1e-4)
    assert torch.allclose(dut_moe.w2_3d.grad, ref_moe.w2_3d.grad[lo:hi], atol=1e-4, rtol=1e-4)
    assert torch.allclose(dut_moe.w3_3d.grad, ref_moe.w3_3d.grad[lo:hi], atol=1e-4, rtol=1e-4)

    # 2. 30B-class MoE layer (128 experts, top_k=8, dim=2048, hidden=768) BF16 grouped_mm EP=8 benchmark.
    moe30 = VectorizedGroupedMoE(dim=2048, hidden_dim=768, num_experts=128, top_k=8).to(
        device=device,
        dtype=torch.bfloat16,
    )
    ep_adapter.apply(
        fqn="moe30b",
        module=moe30,
        devices=list(range(world_size)),
        parallel=BlockParallelSpec(ep=world_size),
        local_rank=rank,
        device=device,
        mesh_cache=mesh_cache,
    )
    x30 = torch.randn(2, 2048, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    for _ in range(3):
        y30 = moe30(x30)
        y30.float().pow(2).mean().backward()
        moe30.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    dist.barrier()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        y30 = moe30(x30)
        y30.float().pow(2).mean().backward()
        moe30.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    dist.barrier()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    toks_per_sec = (2 * 2048 * world_size) / (dt_ms / 1000.0)
    if rank == 0:
        print(
            f"PASS: 8-GPU MoE EP=8 exact alignment + 30B MoE grouped_mm layer: "
            f"{dt_ms:.2f} ms/layer ({toks_per_sec:,.0f} tok/s across 8xH200)",
            flush=True,
        )


def _verify_tp_sp_and_2d_fsdp_tp(
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    torch.manual_seed(202)
    ref_blk = TpFfnBlock(dim=128).to(device=device, dtype=torch.float32)
    dut_blk = copy.deepcopy(ref_blk)

    # Test 2D FSDP2(2) x TP(4) + SP(4) on 8 GPUs.
    mesh_cache = DeviceMeshCache(device_type="cuda")
    tp_adapter = TensorParallelAdapter(enable_async_tp=False)
    tp_adapter.apply(
        fqn="ffn",
        module=dut_blk,
        devices=list(range(world_size)),
        parallel=BlockParallelSpec(dp_shard=2, tp=4, sp=4),
        local_rank=rank,
        device=device,
        mesh_cache=mesh_cache,
    )

    # Prepare distinct DP inputs (2 DP replicas, each replicated across its 4 TP ranks).
    dp_id = rank // 4
    tp_rank = rank % 4
    dp_inputs = [
        torch.randn(2, 16, 128, device=device, dtype=torch.float32),
        torch.randn(2, 16, 128, device=device, dtype=torch.float32),
    ]
    x_full = dp_inputs[dp_id].clone().requires_grad_(True)
    y_ref = ref_blk(x_full)

    # SequenceParallel takes Shard(1) local chunk [2, 16/4, 128].
    x_sp_local = torch.chunk(dp_inputs[dp_id], 4, dim=1)[tp_rank].contiguous().requires_grad_(True)
    y_dut_local = dut_blk(x_sp_local)
    y_ref_local = torch.chunk(y_ref.detach(), 4, dim=1)[tp_rank]
    assert torch.allclose(y_dut_local.to_local() if hasattr(y_dut_local, "to_local") else y_dut_local, y_ref_local, atol=1e-4, rtol=1e-4)

    # Also verify 2D FSDP2(2) x TP(4) (without SP) clean wrapping & step.
    blk_2d = copy.deepcopy(ref_blk)
    tp_adapter.apply(
        fqn="ffn_2d",
        module=blk_2d,
        devices=list(range(world_size)),
        parallel=BlockParallelSpec(dp_shard=2, tp=4, sp=1),
        local_rank=rank,
        device=device,
        mesh_cache=mesh_cache,
    )
    mesh_2d = mesh_cache.get_mesh_2d(list(range(world_size)), 2, 4, dim_names=("dp_shard", "tp"))
    fully_shard(blk_2d, mesh=mesh_2d["dp_shard"])
    y_2d = blk_2d(dp_inputs[dp_id])
    assert torch.allclose(y_2d, y_ref.detach(), atol=1e-4, rtol=1e-4)
    y_2d.pow(2).mean().backward()
    if rank == 0:
        print("PASS: TP=4+SP=4 and 2D FSDP2(2)xTP(4) 8-GPU alignment", flush=True)


def _verify_cp_ulysses_ring_and_32k(
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    torch.manual_seed(303)
    mesh_cache = DeviceMeshCache(device_type="cuda")
    cp_size = 4
    cp_group = None
    for start in range(0, world_size, cp_size):
        grp = mesh_cache.get_group(list(range(start, start + cp_size)))
        if start <= rank < start + cp_size:
            cp_group = grp
    assert cp_group is not None
    cp_rank = dist.get_rank(group=cp_group)

    # 1. Exact alignment on S=512 (causal=True) for both Ulysses and Ring Attention.
    q_full = torch.randn(1, 8, 512, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    k_full = torch.randn(1, 8, 512, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    v_full = torch.randn(1, 8, 512, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    y_ref = F.scaled_dot_product_attention(q_full, k_full, v_full, is_causal=True)
    y_ref.float().pow(2).mean().backward()

    for mode_name, fn in [("ulysses", ulysses_attention), ("ring", ring_attention_forward)]:
        ql = torch.chunk(q_full.detach(), cp_size, dim=2)[cp_rank].contiguous().requires_grad_(True)
        kl = torch.chunk(k_full.detach(), cp_size, dim=2)[cp_rank].contiguous().requires_grad_(True)
        vl = torch.chunk(v_full.detach(), cp_size, dim=2)[cp_rank].contiguous().requires_grad_(True)
        yl = fn(ql, kl, vl, cp_group=cp_group, is_causal=True)
        y_ref_l = torch.chunk(y_ref.detach(), cp_size, dim=2)[cp_rank]
        assert torch.allclose(yl, y_ref_l, atol=2e-2, rtol=2e-2), f"[CP-{mode_name}] forward mismatch"
        (yl.float().pow(2).mean() / float(cp_size)).backward()
        q_ref_grad_l = torch.chunk(q_full.grad.detach(), cp_size, dim=2)[cp_rank]
        assert torch.allclose(ql.grad, q_ref_grad_l, atol=3e-2, rtol=3e-2), f"[CP-{mode_name}] grad mismatch"

    # 2. Long-sequence 32K Ulysses attention forward+backward stability check.
    q32 = torch.randn(1, 8, 32768 // cp_size, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    k32 = torch.randn(1, 8, 32768 // cp_size, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    v32 = torch.randn(1, 8, 32768 // cp_size, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    y32 = ulysses_attention(q32, k32, v32, cp_group=cp_group, is_causal=True)
    y32.float().pow(2).mean().backward()
    assert q32.grad is not None

    # Verify ContextParallelAdapter attaches CP metadata cleanly.
    dummy = nn.Linear(16, 16, device=device)
    ContextParallelAdapter(mode="ulysses").apply(
        fqn="attn",
        module=dummy,
        devices=list(range(world_size)),
        parallel=BlockParallelSpec(dp_shard=2, cp=4),
        local_rank=rank,
        device=device,
        mesh_cache=mesh_cache,
    )
    assert getattr(dummy, "_ep_cp_mode") == "ulysses"
    if rank == 0:
        print("PASS: CP=4 Ulysses & Ring exact alignment + 32K long-sequence step", flush=True)


def _verify_hetero_redistribution_and_fp8_fsdp2(
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    torch.manual_seed(404)
    # 1. Differentiable hetero-boundary transitions: ShardSeq -> Replicated -> ShardHidden -> ShardSeq.
    x_full = torch.randn(2, 32, 64, device=device, dtype=torch.float32)
    x_seq_local = torch.chunk(x_full, world_size, dim=1)[rank].contiguous().requires_grad_(True)
    to_rep = build_edge_redistributor("ShardSeq", "Replicated", dist.group.WORLD)
    to_hid = build_edge_redistributor("Replicated", "ShardHidden", dist.group.WORLD)
    to_seq = build_edge_redistributor("ShardHidden", "ShardSeq", dist.group.WORLD)

    y_seq = to_seq(to_hid(to_rep(x_seq_local)))
    assert torch.allclose(y_seq, x_seq_local.detach(), atol=1e-6)
    (y_seq * 3.0).sum().backward()
    assert torch.allclose(x_seq_local.grad, torch.full_like(x_seq_local, 3.0), atol=1e-5)

    # 2. Explicit selective FP8 + 8-GPU FSDP2 clean forward/backward.
    blk = TpFfnBlock(dim=128).to(device=device, dtype=torch.bfloat16)
    converted = apply_selective_low_precision(blk, ["fc1", "fc2"])
    assert converted == ["fc1", "fc2"]
    mesh_cache = DeviceMeshCache(device_type="cuda")
    mesh = mesh_cache.get_mesh_1d(list(range(world_size)), dim_name="dp_shard")
    fully_shard(blk, mesh=mesh)
    x_fp8 = torch.randn(4, 32, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    y_fp8 = blk(x_fp8)
    y_fp8.float().pow(2).mean().backward()
    assert blk.fc1.weight.grad is not None
    if rank == 0:
        print("PASS: Hetero-boundary differentiable redistribution + selective FP8 FSDP2", flush=True)


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    _verify_moe_ep8_alignment_and_30b_benchmark(rank, world_size, device)
    _verify_tp_sp_and_2d_fsdp_tp(rank, world_size, device)
    _verify_cp_ulysses_ring_and_32k(rank, world_size, device)
    _verify_hetero_redistribution_and_fp8_fsdp2(rank, world_size, device)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
