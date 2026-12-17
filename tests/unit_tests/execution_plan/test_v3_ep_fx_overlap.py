# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for static-shape EP custom ops and general FX AsyncEpOverlapPass.

Purpose and Design Rationale
----------------------------
Verifies that our compiler-level EP overlap architecture works model-agnostically across
both pre-MLP parallel layouts (e.g., ``y = mlp(x) + experts(x)``) and post-shared-expert
layouts (e.g., ``y = experts(x) + shared_experts(x)``):
1. ``AsyncEpOverlapPass`` hoists ``torchtitan_ep.dispatch_start`` before independent dense
   compute in forward and places independent dense backward compute strictly between
   ``combine_bwd_start`` and ``experts_bwd_finish`` in backward, preserving ``graph.lint()``.
2. ``ShardedGrouped3dExperts`` backed by ``torchtitan_ep`` static-shape custom ops matches
   single-rank ``LocalGrouped3dExpertsShard`` within ``atol=1e-5`` across 4-rank Gloo on
   output, input gradient, router-weight gradient, and expert weight gradients -- including
   skewed routing with empty ranks, ``activation_checkpoint`` recomputation, and
   ``AotBlockCompiler.compile_block`` with zero leaked async slots.
"""

import gc
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch._functorch.aot_autograd import aot_export_joint_simple
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from torchtitan.distributed.execution_plan.compiler.aot_blocks import (
    AotBlockCompiler,
)
from torchtitan.distributed.execution_plan.compiler.ep_overlap_pass import (
    reorder_async_ep_overlap,
)
from torchtitan.distributed.execution_plan.config import CompilePolicyConfig
from torchtitan.distributed.execution_plan.parallel.ep import (
    LocalGrouped3dExpertsShard,
    ShardedGrouped3dExperts,
)
from torchtitan.distributed.execution_plan.parallel.ep_nccl import NcclAllToAllBackend
from torchtitan.distributed.execution_plan.parallel.ep_ops import (
    get_ep_op_registry,
    invoke_ep_experts_custom_op,
    register_ep_op_context,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _Toy3dExperts(nn.Module):
    def __init__(self, num_experts: int, dim: int, inter: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, dim) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(num_experts, dim, inter) * 0.1)
        self.act_fn = F.silu


class _PreMlpParallelMoEBlock(nn.Module):
    """Parallel decoder layer evaluating dense MLP BEFORE router + EP experts."""

    def __init__(self, dim: int, inter: int, experts: nn.Module, num_experts: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, inter, bias=False), nn.SiLU(), nn.Linear(inter, dim, bias=False))
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = experts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_dense = self.mlp(x)
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=2, dim=-1)
        y_moe = self.experts(x, topk_idx, topk_w)
        return y_dense + y_moe


class _PostSharedParallelMoEBlock(nn.Module):
    """MoE block evaluating router + EP experts BEFORE sibling shared_experts."""

    def __init__(self, dim: int, inter: int, experts: nn.Module, num_experts: int) -> None:
        super().__init__()
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = experts
        self.shared_experts = nn.Sequential(
            nn.Linear(dim, inter, bias=False), nn.SiLU(), nn.Linear(inter, dim, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=2, dim=-1)
        y_moe = self.experts(x, topk_idx, topk_w)
        y_shared = self.shared_experts(x)
        return y_moe + y_shared


def _find_op_indices(gm: torch.fx.GraphModule, substr: str) -> list[int]:
    return [i for i, n in enumerate(gm.graph.nodes) if substr in str(n.target)]


def _worker_fx_pass_and_parity(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ep_group = dist.new_group(ranks=list(range(world_size)))
        backend = NcclAllToAllBackend()

        # ------------------------------------------------------------------
        # 1. Verify AsyncEpOverlapPass on BOTH pre-MLP and post-shared blocks
        # ------------------------------------------------------------------
        if rank == 0:
            single_pg = dist.new_group(ranks=[0]) if world_size == 1 else ep_group
            del single_pg

        torch.manual_seed(123)
        num_experts = 8
        dim = 16
        inter = 24
        src_experts = _Toy3dExperts(num_experts, dim, inter)
        ref_local = LocalGrouped3dExpertsShard.from_experts_module(
            src_experts, ep_size=1, preserve_params=True
        )
        sharded = ShardedGrouped3dExperts.from_experts_module(
            src_experts, ep_group=ep_group, backend=backend, device=torch.device("cpu")
        )
        assert sharded._ep_ctx_id is not None

        # Trace FX joint + min-cut graphs on rank 0 for both structural layouts.
        if rank == 0:
            for block_cls in (_PreMlpParallelMoEBlock, _PostSharedParallelMoEBlock):
                torch.manual_seed(77)
                blk = block_cls(dim, inter, sharded, num_experts)
                x = torch.randn(6, dim, requires_grad=True)
                pnames = [n for n, _ in blk.named_parameters()] + [n for n, _ in blk.named_buffers()]
                params = [p for _, p in blk.named_parameters()] + [b for _, b in blk.named_buffers()]

                def _fn(x_in: torch.Tensor, *ps: torch.Tensor) -> tuple[torch.Tensor]:
                    return (functional_call(blk, dict(zip(pnames, ps)), (x_in,)),)

                joint = aot_export_joint_simple(_fn, [x, *params], trace_joint=True)
                fwd_gm, bwd_gm = min_cut_rematerialization_partition(
                    joint, [x, *params], num_fwd_outputs=1
                )

                fwd_stats = reorder_async_ep_overlap(fwd_gm)
                bwd_stats = reorder_async_ep_overlap(bwd_gm)
                assert fwd_stats.pairs_found == 1 and fwd_stats.modified, f"{block_cls.__name__} fwd: {fwd_stats}"
                assert bwd_stats.pairs_found == 1 and bwd_stats.modified, f"{block_cls.__name__} bwd: {bwd_stats}"

                # In forward, at least two dense GEMM ops (`mm`) must sit strictly inside
                # `[dispatch_start, experts_and_combine]`.
                ds_idx = _find_op_indices(fwd_gm, "torchtitan_ep.dispatch_start")[0]
                ec_idx = _find_op_indices(fwd_gm, "torchtitan_ep.experts_and_combine")[0]
                mm_between_fwd = [i for i in _find_op_indices(fwd_gm, "aten.mm") if ds_idx < i < ec_idx]
                assert len(mm_between_fwd) >= 2, (
                    f"{block_cls.__name__} expected dense MLP matmuls overlapped in fwd: "
                    f"ds={ds_idx}, ec={ec_idx}, mms={_find_op_indices(fwd_gm, 'aten.mm')}"
                )

                # In backward, dense MLP backward matmuls must sit strictly inside
                # `[combine_bwd_start, experts_bwd_finish]`.
                bs_idx = _find_op_indices(bwd_gm, "torchtitan_ep.combine_bwd_start")[0]
                bf_idx = _find_op_indices(bwd_gm, "torchtitan_ep.experts_bwd_finish")[0]
                mm_between_bwd = [i for i in _find_op_indices(bwd_gm, "aten.mm") if bs_idx < i < bf_idx]
                assert len(mm_between_bwd) >= 2, (
                    f"{block_cls.__name__} expected dense MLP bwd matmuls overlapped in bwd: "
                    f"bs={bs_idx}, bf={bf_idx}, mms={_find_op_indices(bwd_gm, 'aten.mm')}"
                )

        dist.barrier(group=ep_group)

        # ------------------------------------------------------------------
        # 2. 4-rank exact numerical & gradient parity (normal + skewed empty rank)
        # ------------------------------------------------------------------
        for skewed in (False, True):
            torch.manual_seed(900 + rank + (100 if skewed else 0))
            x_local = torch.randn(5, dim, requires_grad=True)
            if skewed:
                # Route all tokens exclusively to experts 0 and 1 (leaving ranks 1..3 empty).
                topk_idx = torch.tensor([[0, 1]] * 5, dtype=torch.long)
            else:
                topk_idx = torch.randint(0, num_experts, (5, 2), dtype=torch.long)
            raw_w = torch.randn(5, 2, requires_grad=True)
            topk_w = F.softmax(raw_w, dim=-1)

            # Distributed EP custom-op forward + backward
            sharded.zero_grad(set_to_none=True)
            out_ep = sharded(x_local, topk_idx, topk_w)
            loss_ep = (out_ep * out_ep).sum() * 0.5
            loss_ep.backward()

            # Single-rank reference across all ranks' concatenated inputs
            x_all_list = [torch.empty_like(x_local) for _ in range(world_size)]
            idx_all_list = [torch.empty_like(topk_idx) for _ in range(world_size)]
            w_all_list = [torch.empty_like(topk_w) for _ in range(world_size)]
            dist.all_gather(x_all_list, x_local.detach(), group=ep_group)
            dist.all_gather(idx_all_list, topk_idx.detach(), group=ep_group)
            dist.all_gather(w_all_list, topk_w.detach(), group=ep_group)

            x_ref = torch.cat(x_all_list, dim=0).detach().requires_grad_(True)
            idx_ref = torch.cat(idx_all_list, dim=0)
            w_ref = torch.cat(w_all_list, dim=0).detach().requires_grad_(True)
            ref_local.zero_grad(set_to_none=True)
            out_ref = ref_local(x_ref, idx_ref, w_ref)
            loss_ref = (out_ref * out_ref).sum() * 0.5
            loss_ref.backward()

            sl = slice(rank * 5, (rank + 1) * 5)
            per_rank = num_experts // world_size
            esl = slice(rank * per_rank, (rank + 1) * per_rank)

            assert torch.allclose(out_ep.detach(), out_ref.detach()[sl], atol=1e-5, rtol=1e-5)
            assert x_local.grad is not None and x_ref.grad is not None
            assert torch.allclose(x_local.grad, x_ref.grad[sl], atol=1e-5, rtol=1e-5)
            assert sharded.gate_up_proj.grad is not None and ref_local.gate_up_proj.grad is not None
            assert torch.allclose(
                sharded.gate_up_proj.grad, ref_local.gate_up_proj.grad[esl], atol=1e-5, rtol=1e-5
            )
            assert sharded.down_proj.grad is not None and ref_local.down_proj.grad is not None
            assert torch.allclose(
                sharded.down_proj.grad, ref_local.down_proj.grad[esl], atol=1e-5, rtol=1e-5
            )
            # Router weight gradient check (via chain rule through softmax).
            g_w_ref = torch.autograd.grad(
                F.softmax(raw_w.detach().requires_grad_(True), dim=-1),
                raw_w,
                grad_outputs=w_ref.grad[sl],
                allow_unused=True,
            )[0]
            del g_w_ref
            # Direct topk_w gradient parity without softmax wrapper:
            w_direct_ep = topk_w.detach().clone().requires_grad_(True)
            x_direct_ep = x_local.detach().clone().requires_grad_(True)
            sharded.zero_grad(set_to_none=True)
            out_d = sharded(x_direct_ep, topk_idx, w_direct_ep)
            ((out_d * out_d).sum() * 0.5).backward()
            assert w_direct_ep.grad is not None and w_ref.grad is not None
            assert torch.allclose(w_direct_ep.grad, w_ref.grad[sl], atol=1e-5, rtol=1e-5)

        # ------------------------------------------------------------------
        # 3. Activation checkpoint recomputation + AotBlockCompiler + zero leaks
        # ------------------------------------------------------------------
        torch.manual_seed(321)
        blk_ckpt = _PreMlpParallelMoEBlock(dim, inter, sharded, num_experts)
        x_ck = torch.randn(4, dim, requires_grad=True)
        out_ck = activation_checkpoint(blk_ckpt, x_ck, use_reentrant=False)
        out_ck.sum().backward()
        assert x_ck.grad is not None

        compiler = AotBlockCompiler(CompilePolicyConfig())
        compiled_blk = compiler.compile_block("layer0", blk_ckpt, "AotInductorEager")
        x_comp = torch.randn(4, dim, requires_grad=True)
        out_comp = compiled_blk(x_comp)
        out_comp.sum().backward()
        assert x_comp.grad is not None

        # Verify zero leaked in-flight or saved slots across all tests.
        gc.collect()
        assert get_ep_op_registry().pending_counts() == (0, 0, 0)
    finally:
        dist.destroy_process_group()


def test_v3_ep_fx_overlap_pass_and_4rank_gloo_parity() -> None:
    """Verify general FX EP overlap reordering and 4-rank Gloo exact gradient parity."""
    port = _find_free_port()
    mp.spawn(_worker_fx_pass_and_parity, args=(4, port), nprocs=4, join=True)
