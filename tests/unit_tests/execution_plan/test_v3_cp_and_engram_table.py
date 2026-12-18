# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for O(S/CP) Ring/ZigZag Attention, GQA Ulysses, and ShardedSparseTable (Engram)."""

from __future__ import annotations

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.annotations import (
    ComponentRole,
    build_default_component_registry,
)
from torchtitan.distributed.execution_plan.parallel.embedding_tp import (
    EmbeddingTableParallelAdapter,
    ShardedSparseTable,
    row_shard_range,
)
from torchtitan.distributed.execution_plan.parallel.tp_cp import (
    ContextParallelAdapter,
    recurrent_linear_attention_cp_handoff,
    resolve_effective_cp_mode,
    ring_attention_forward,
    shard_microbatches_for_cp,
    ulysses_attention,
    zigzag_shard_sequence,
    zigzag_unshard_sequence,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _cp_and_table_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cp_group = dist.new_group(list(range(world_size)))
        torch.manual_seed(2026)

        # 1. GQA (8 Q heads, 2 KV heads) exact parity: ZigZag Ring Attention vs full SDPA.
        b, h_q, h_kv, seq, d = 2, 8, 2, 32, 16
        q_full = torch.randn(b, h_q, seq, d, dtype=torch.float32)
        k_full = torch.randn(b, h_kv, seq, d, dtype=torch.float32)
        v_full = torch.randn(b, h_kv, seq, d, dtype=torch.float32)
        go_full = torch.randn(b, h_q, seq, d, dtype=torch.float32)

        q_ref = q_full.clone().requires_grad_(True)
        k_ref = k_full.clone().requires_grad_(True)
        v_ref = v_full.clone().requires_grad_(True)
        out_ref = F.scaled_dot_product_attention(
            q_ref,
            k_ref.repeat_interleave(h_q // h_kv, dim=1),
            v_ref.repeat_interleave(h_q // h_kv, dim=1),
            is_causal=True,
        )
        out_ref.backward(go_full)

        # 1a. ZigZag Ring Attention (balanced causal blocks, zero [S, S] mask).
        q_zz = zigzag_shard_sequence(q_full, cp_rank=rank, cp_size=world_size, seq_dim=2).detach().requires_grad_(True)
        k_zz = zigzag_shard_sequence(k_full, cp_rank=rank, cp_size=world_size, seq_dim=2).detach().requires_grad_(True)
        v_zz = zigzag_shard_sequence(v_full, cp_rank=rank, cp_size=world_size, seq_dim=2).detach().requires_grad_(True)
        go_zz = zigzag_shard_sequence(go_full, cp_rank=rank, cp_size=world_size, seq_dim=2)

        out_zz = ring_attention_forward(
            q_zz, k_zz, v_zz, cp_group=cp_group, is_causal=True, zigzag=True
        )
        out_zz.backward(go_zz)

        gathered_out = [torch.empty_like(out_zz) for _ in range(world_size)]
        dist.all_gather(gathered_out, out_zz.detach(), group=cp_group)
        reconstructed_out = zigzag_unshard_sequence(gathered_out, seq_dim=2)
        torch.testing.assert_close(reconstructed_out, out_ref.detach(), rtol=1e-4, atol=1e-4)

        for local_g, ref_g in (
            (q_zz.grad, q_ref.grad),
            (k_zz.grad, k_ref.grad),
            (v_zz.grad, v_ref.grad),
        ):
            assert local_g is not None and ref_g is not None
            g_list = [torch.empty_like(local_g) for _ in range(world_size)]
            dist.all_gather(g_list, local_g.detach(), group=cp_group)
            full_g = zigzag_unshard_sequence(g_list, seq_dim=2)
            torch.testing.assert_close(full_g, ref_g.detach(), rtol=1e-4, atol=1e-4)

        # 1b. GQA-aware Ulysses Attention (H_kv=2 < cp_size=4!).
        s_local = seq // world_size
        q_u = q_full[:, :, rank * s_local : (rank + 1) * s_local, :].clone().requires_grad_(True)
        k_u = k_full[:, :, rank * s_local : (rank + 1) * s_local, :].clone().requires_grad_(True)
        v_u = v_full[:, :, rank * s_local : (rank + 1) * s_local, :].clone().requires_grad_(True)
        go_u = go_full[:, :, rank * s_local : (rank + 1) * s_local, :]
        out_u = ulysses_attention(q_u, k_u, v_u, cp_group=cp_group, is_causal=True)
        out_u.backward(go_u)
        torch.testing.assert_close(
            out_u.detach(),
            out_ref.detach()[:, :, rank * s_local : (rank + 1) * s_local, :],
            rtol=1e-4,
            atol=1e-4,
        )
        assert q_u.grad is not None and k_u.grad is not None and v_u.grad is not None
        torch.testing.assert_close(
            q_u.grad.detach(),
            q_ref.grad.detach()[:, :, rank * s_local : (rank + 1) * s_local, :],
            rtol=1e-4,
            atol=1e-4,
        )
        torch.testing.assert_close(
            k_u.grad.detach(),
            k_ref.grad.detach()[:, :, rank * s_local : (rank + 1) * s_local, :],
            rtol=1e-4,
            atol=1e-4,
        )

        # 2. O(1) Linear-Attention Recurrent CP State Handoff forward + backward parity.
        st_in = torch.full((2, 4, 8, 8), float(rank + 1), requires_grad=True)
        st_recv = recurrent_linear_attention_cp_handoff(st_in, cp_group=cp_group)
        expected_val = float(rank) if rank > 0 else 0.0
        torch.testing.assert_close(st_recv.detach(), torch.full_like(st_in, expected_val))
        st_recv.sum().backward()
        assert st_in.grad is not None
        expected_g = 1.0 if rank + 1 < world_size else 0.0
        torch.testing.assert_close(st_in.grad.detach(), torch.full_like(st_in, expected_g))

        # 3. ShardedSparseTable (Engram / LongCat N-gram pattern) exact forward + backward parity
        #    with unique-ID deduplication across ranks.
        total_rows, dim = 513, 24
        torch.manual_seed(99)
        ref_emb = nn.Embedding(total_rows, dim)
        # Generate Zipfian-like repeated IDs across ranks so dedup actively compresses traffic.
        all_ids = torch.randint(0, 64, (world_size, 4, 12)) * 7 % total_rows
        all_go = torch.randn(world_size, 4, 12, dim)

        ref_out = ref_emb(all_ids)
        ref_out.backward(all_go)
        assert ref_emb.weight.grad is not None

        sharded = ShardedSparseTable.from_module(
            ref_emb,
            table_group=cp_group,
            device=torch.device("cpu"),
            dedup_ids=True,
        )
        local_out = sharded(all_ids[rank], dtype=torch.float32)
        torch.testing.assert_close(local_out.detach(), ref_out.detach()[rank], rtol=1e-5, atol=1e-5)
        local_out.backward(all_go[rank])
        assert sharded.weight.grad is not None
        start, end = row_shard_range(total_rows, world_size, rank)
        torch.testing.assert_close(
            sharded.weight.grad.detach(),
            ref_emb.weight.grad.detach()[start:end],
            rtol=1e-5,
            atol=1e-5,
        )
    finally:
        dist.destroy_process_group()


def test_multirank_cp_zigzag_ring_gqa_ulysses_and_sharded_engram_table() -> None:
    port = _find_free_port()
    mp.spawn(_cp_and_table_worker, args=(4, port), nprocs=4, join=True)


def test_sparse_table_role_detection_and_cp_mode_validation() -> None:
    reg = build_default_component_registry()
    with torch.device("meta"):
        big_emb = nn.Embedding(113_636_352, 176)
        small_emb = nn.Embedding(32_000, 2048)

    big_spec = reg.resolve("engram.table", big_emb)
    small_spec = reg.resolve("embed_tokens", small_emb)
    assert big_spec is not None and big_spec.role == ComponentRole.SPARSE_TABLE
    assert small_spec is not None and small_spec.role == ComponentRole.EMBEDDING

    # Verify adapter mode validation accepts all CP strategies cleanly.
    for mode in ("auto", "ulysses", "ring", "zigzag_ring", "hybrid"):
        assert ContextParallelAdapter(mode=mode).mode == mode
    assert EmbeddingTableParallelAdapter().name == "embedding_table_parallel"

    # Verify deterministic CP mode resolution agrees on GQA vs MHA models.
    class _FakeGqaAttn(nn.Module):
        num_heads = 16
        num_kv_heads = 2

    class _FakeMhaAttn(nn.Module):
        num_heads = 8
        num_kv_heads = 8

    assert resolve_effective_cp_mode(_FakeGqaAttn(), cp_size=8, requested_mode="auto") == "zigzag_ring"
    assert resolve_effective_cp_mode(_FakeGqaAttn(), cp_size=32, requested_mode="auto") == "zigzag_ring"
    assert resolve_effective_cp_mode(_FakeMhaAttn(), cp_size=4, requested_mode="auto") == "ulysses"


def _e2e_cp_bridge_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cp_group = dist.new_group(list(range(world_size)))
        x = torch.arange(32).view(2, 16)
        tgt = torch.arange(32).view(2, 16)
        mbs, tgts = shard_microbatches_for_cp(
            [(x,)], [tgt], cp_group=cp_group, cp_mode="zigzag_ring"
        )
        assert mbs[0][0].shape == (2, 4)
        assert tgts[0].shape == (2, 4)
        gathered = [torch.empty_like(mbs[0][0]) for _ in range(world_size)]
        dist.all_gather(gathered, mbs[0][0], group=cp_group)
        torch.testing.assert_close(zigzag_unshard_sequence(gathered, seq_dim=1), x)
    finally:
        dist.destroy_process_group()


def test_cp_sequence_sharding_roundtrip() -> None:
    port = _find_free_port()
    mp.spawn(_e2e_cp_bridge_worker, args=(4, port), nprocs=4, join=True)
