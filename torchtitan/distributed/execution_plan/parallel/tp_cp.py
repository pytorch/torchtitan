# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Intra-block Tensor/Sequence Parallelism (TP/SP/Async-TP) and Context Parallelism (CP).

Purpose and Design Rationale
----------------------------
Provides two open-closed ``ParallelAdapter`` plugins consuming Phase 3's
``DeviceMeshCache`` without touching `materialize.py`, `engine.py`, or Rust core:
1. ``TensorParallelAdapter`` (`tp > 1`, optional `sp == tp` and `enable_async_tp`):
   Shards standard Transformer/MLP linear projections (`q_proj`, `k_proj`, `v_proj`,
   `wq`, `wk`, `wv`, `w1`, `w3`, `fc1`, `gate_proj`, `up_proj` as `ColwiseParallel`;
   `o_proj`, `wo`, `w2`, `fc2`, `down_proj` as `RowwiseParallel`, and RMSNorm/LayerNorm
   as `SequenceParallel` when `sp > 1`) using PyTorch's native ``parallelize_module``,
   optionally enabling symmetric-memory Async-TP micro-pipelining.
2. ``ContextParallelAdapter`` (`cp > 1`):
   Implements differentiable sequence-dimension sharding and DeepSpeed-Ulysses
   all-to-all sequence<->head redistribution (`ulysses_all_to_all`) plus Ring Attention
   KV block exchange (`ring_sdpa`) for ultra-long sequences (32K-128K+).

Academic Background and Formal Definitions
------------------------------------------
- **Megatron-LM TP + Sequence Parallelism**: Column-parallel first GEMM followed by
  row-parallel second GEMM eliminates intermediate activations communication; Sequence
  Parallelism replaces `AllReduce` with `ReduceScatter` + `AllGather` across norm/dropout
  layers, reducing activation memory linearly by `1 / TP`.
- **DeepSpeed-Ulysses & Ring Attention (CP)**: Partitions sequence length `S` into `S / CP`
  chunks per rank. Ulysses exchanges `(S/CP, H) <-> (S, H/CP)` via a single differentiable
  `AllToAll` before standard FlashAttention/SDPA; Ring Attention streams KV blocks around
  a ring overlapping P2P with online softmax FlashAttention.

Public API Overview
-------------------
- ``TensorParallelAdapter``: ``ParallelAdapter`` for `tp > 1`, `sp >= 1`, and Async-TP.
- ``ulysses_all_to_all(tensor, scatter_dim, gather_dim, cp_group)``: Differentiable
  Ulysses sequence<->head All-to-All primitive.
- ``ring_attention_forward(q, k, v, cp_group, is_causal)``: Exact differentiable Ring
  Attention over sequence-sharded Q/K/V chunks.
- ``ContextParallelAdapter``: ``ParallelAdapter`` activating Ulysses/Ring CP when `cp > 1`.

Example
-------
>>> from torchtitan.distributed.execution_plan.parallel.tp_cp import (
...     TensorParallelAdapter, ContextParallelAdapter,
... )
>>> TensorParallelAdapter().name, ContextParallelAdapter().name
('tensor_parallel', 'context_parallel')

References
----------
- Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using
  Model Parallelism," arXiv:1909.08053, 2019.
- Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models"
  (Sequence Parallelism), MLSys 2023.
- Jacobs et al., "DeepSpeed Ulysses: System Optimizations for Enabling Training of
  Extreme Long Sequence Transformer Models," arXiv:2309.14509, 2023.
- Liu et al., "Ring Attention with Blockwise Transformers for Near-Infinite Context,"
  ICLR 2024.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)
from torch.overrides import TorchFunctionMode

from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
from torchtitan.distributed.execution_plan.meta_init import (
    has_meta_tensors,
    materialize_meta_module_,
)
from torchtitan.distributed.execution_plan.runtime.redistribute import ulysses_all_to_all

if TYPE_CHECKING:
    from torchtitan.distributed.execution_plan.runtime.materialize import DeviceMeshCache

_COLWISE_LEAF_NAMES = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "wq",
        "wk",
        "wv",
        "w1",
        "w3",
        "fc1",
        "gate_proj",
        "up_proj",
    }
)
_ROWWISE_LEAF_NAMES = frozenset(
    {
        "o_proj",
        "wo",
        "w2",
        "fc2",
        "down_proj",
    }
)
_NORM_TYPES = (nn.LayerNorm,)


def ulysses_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cp_group: dist.ProcessGroup,
    is_causal: bool = False,
) -> torch.Tensor:
    """Execute exact GQA-aware DeepSpeed-Ulysses sequence-sharded attention on ``[B, H, S_local, D]``."""
    cp_size = dist.get_world_size(group=cp_group)
    if cp_size <= 1:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=is_causal,
            enable_gqa=(k.shape[1] != q.shape[1]),
        )
    h_q = int(q.shape[1])
    h_kv = int(k.shape[1])
    if h_q % cp_size != 0:
        raise ValueError(
            f"ulysses_attention requires num_q_heads ({h_q}) divisible by cp_size ({cp_size}). "
            "Use ring_attention_forward or hybrid_2d_cp_attention for cp_size > num_q_heads."
        )
    # Replicate GQA K/V heads only as needed so H_kv is divisible by cp_size.
    k_in = k
    v_in = v
    if h_kv % cp_size != 0:
        if cp_size % h_kv != 0:
            rep = h_q // h_kv
        else:
            rep = cp_size // h_kv
        k_in = k.repeat_interleave(rep, dim=1)
        v_in = v.repeat_interleave(rep, dim=1)

    # Switch [B, H, S/CP, D] -> [B, H/CP, S, D] across cp_group.
    q_full = ulysses_all_to_all(q, scatter_dim=1, gather_dim=2, cp_group=cp_group)
    k_full = ulysses_all_to_all(k_in, scatter_dim=1, gather_dim=2, cp_group=cp_group)
    v_full = ulysses_all_to_all(v_in, scatter_dim=1, gather_dim=2, cp_group=cp_group)
    attn_out = F.scaled_dot_product_attention(
        q_full,
        k_full,
        v_full,
        is_causal=is_causal,
        enable_gqa=(k_full.shape[1] != q_full.shape[1]),
    )
    # Switch [B, H/CP, S, D] -> [B, H, S/CP, D].
    return ulysses_all_to_all(attn_out, scatter_dim=2, gather_dim=1, cp_group=cp_group)


def zigzag_shard_sequence(
    tensor: torch.Tensor,
    *,
    cp_rank: int,
    cp_size: int,
    seq_dim: int = 1,
) -> torch.Tensor:
    """Partition ``tensor`` along ``seq_dim`` into balanced causal ZigZag chunks ``(r, 2*CP-1-r)``."""
    if cp_size <= 1:
        return tensor
    chunks = torch.chunk(tensor, 2 * cp_size, dim=seq_dim)
    return torch.cat((chunks[cp_rank], chunks[2 * cp_size - 1 - cp_rank]), dim=seq_dim).contiguous()


def zigzag_unshard_sequence(
    local_chunks: list[torch.Tensor],
    *,
    seq_dim: int = 1,
) -> torch.Tensor:
    """Reassemble full sequence order from per-rank ZigZag shards."""
    cp_size = len(local_chunks)
    if cp_size <= 1:
        return local_chunks[0]
    ordered: list[torch.Tensor | None] = [None] * (2 * cp_size)
    for r, chunk in enumerate(local_chunks):
        c0, c1 = torch.chunk(chunk, 2, dim=seq_dim)
        ordered[r] = c0
        ordered[2 * cp_size - 1 - r] = c1
    return torch.cat([c for c in ordered if c is not None], dim=seq_dim)


def resolve_effective_cp_mode(
    model: nn.Module | Any,
    *,
    cp_size: int,
    requested_mode: str = "auto",
) -> str:
    """Resolve ``requested_mode`` deterministically from ``model`` head geometry and ``cp_size``.

    Accepts either a single ``nn.Module`` or an iterable of ``nn.Module``s (e.g.
    ``captured.fqn_to_module.values()``) so input sequence sharding and attention
    interception always agree 100% on token layout.
    """
    if requested_mode != "auto" or cp_size <= 1:
        return requested_mode
    roots = [model] if isinstance(model, nn.Module) else list(model)
    min_h_q: int | None = None
    max_gqa_ratio = 1
    for root in roots:
        if not isinstance(root, nn.Module):
            continue
        for sub in root.modules():
            h_q = getattr(sub, "num_heads", getattr(sub, "num_attention_heads", None))
            h_kv = getattr(sub, "num_kv_heads", getattr(sub, "num_key_value_heads", h_q))
            if isinstance(h_q, int) and h_q > 0:
                min_h_q = h_q if min_h_q is None else min(min_h_q, h_q)
                if isinstance(h_kv, int) and h_kv > 0:
                    max_gqa_ratio = max(max_gqa_ratio, h_q // h_kv)
    if min_h_q is not None and (cp_size > min_h_q or (max_gqa_ratio >= 4 and cp_size >= 4)):
        return "zigzag_ring"
    if cp_size > 8 and cp_size % 8 == 0:
        return "hybrid"
    if min_h_q is not None and min_h_q % cp_size == 0:
        return "ulysses"
    return "zigzag_ring"


def _shard_tensor_for_cp(
    t: torch.Tensor,
    *,
    cp_rank: int,
    cp_size: int,
    cp_mode: str,
    seq_dim: int = 1,
) -> torch.Tensor:
    if cp_size <= 1 or t.ndim <= seq_dim:
        return t
    seq_len = int(t.shape[seq_dim])
    if cp_mode == "zigzag_ring":
        if seq_len % (2 * cp_size) == 0:
            return zigzag_shard_sequence(t, cp_rank=cp_rank, cp_size=cp_size, seq_dim=seq_dim)
        return torch.chunk(t, cp_size, dim=seq_dim)[cp_rank].contiguous()
    if cp_mode == "hybrid" and cp_size > 8 and cp_size % 8 == 0:
        u_size = 8
        r_size = cp_size // u_size
        r_rank = cp_rank // u_size
        u_rank = cp_rank % u_size
        if seq_len % (2 * cp_size) == 0:
            # Outer ring uses ZigZag (2 balanced halves); inner Ulysses chunks each half contiguously.
            ring_local = zigzag_shard_sequence(t, cp_rank=r_rank, cp_size=r_size, seq_dim=seq_dim)
            h0, h1 = torch.chunk(ring_local, 2, dim=seq_dim)
            u0 = torch.chunk(h0, u_size, dim=seq_dim)[u_rank]
            u1 = torch.chunk(h1, u_size, dim=seq_dim)[u_rank]
            return torch.cat((u0, u1), dim=seq_dim).contiguous()
    if seq_len % cp_size == 0:
        return torch.chunk(t, cp_size, dim=seq_dim)[cp_rank].contiguous()
    return t


def shard_microbatches_for_cp(
    microbatches: list[tuple[torch.Tensor, ...]],
    targets: list[Any],
    *,
    cp_group: dist.ProcessGroup | None,
    cp_mode: str,
    seq_dim: int = 1,
) -> tuple[list[tuple[torch.Tensor, ...]], list[Any]]:
    """Shard microbatch inputs and targets along ``seq_dim`` consistently with ``cp_mode``."""
    if cp_group is None:
        return microbatches, targets
    cp_size = dist.get_world_size(group=cp_group)
    if cp_size <= 1:
        return microbatches, targets
    cp_rank = dist.get_rank(group=cp_group)
    sharded_mbs = [
        tuple(
            _shard_tensor_for_cp(t, cp_rank=cp_rank, cp_size=cp_size, cp_mode=cp_mode, seq_dim=seq_dim)
            if isinstance(t, torch.Tensor)
            else t
            for t in mb
        )
        for mb in microbatches
    ]
    sharded_tgts = [
        _shard_tensor_for_cp(tgt, cp_rank=cp_rank, cp_size=cp_size, cp_mode=cp_mode, seq_dim=seq_dim)
        if isinstance(tgt, torch.Tensor)
        else tgt
        for tgt in targets
    ]
    return sharded_mbs, sharded_tgts


def cp_allreduce_loss(
    loss: torch.Tensor,
    cp_group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Average scalar ``loss`` across ``cp_group`` (for reporting; backward uses local loss)."""
    if cp_group is None or dist.get_world_size(group=cp_group) <= 1:
        return loss
    val = loss.detach().float().clone()
    dist.all_reduce(val, op=dist.ReduceOp.AVG, group=cp_group)
    return val


def _expand_gqa_kv(k: torch.Tensor, v: torch.Tensor, h_q: int) -> tuple[torch.Tensor, torch.Tensor]:
    h_kv = int(k.shape[1])
    if h_kv == h_q:
        return k, v
    rep = h_q // h_kv
    return k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)


def _reduce_gqa_dkv(
    dk_exp: torch.Tensor,
    dv_exp: torch.Tensor,
    h_kv: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_q = int(dk_exp.shape[1])
    if h_q == h_kv:
        return dk_exp, dv_exp
    rep = h_q // h_kv
    b, _, s, d = dk_exp.shape
    dk = dk_exp.view(b, h_kv, rep, s, d).sum(dim=2)
    dv = dv_exp.view(b, h_kv, rep, s, d).sum(dim=2)
    return dk, dv


def _sdpa_block_fwd_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute one attention block returning ``(out, lse_fp32)`` with zero ``[S, S]`` mask on CUDA."""
    h_q = int(q.shape[1])
    k_e, v_e = _expand_gqa_kv(k, v, h_q)
    if (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            q.contiguous(),
            k_e.contiguous(),
            v_e.contiguous(),
            dropout_p=0.0,
            is_causal=is_causal,
            return_debug_mask=False,
            scale=scale,
        )
        return res[0], res[1].float()

    # Exact reference online-softmax block for CPU / FP32 verification.
    qf = q.float()
    kf = k_e.float()
    vf = v_e.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if is_causal:
        sq, sk = int(q.shape[2]), int(k.shape[2])
        mask = torch.triu(
            torch.ones((sq, sk), dtype=torch.bool, device=q.device),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, vf).to(dtype=q.dtype)
    return out, lse


def _sdpa_block_bwd_exact(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_final: torch.Tensor,
    lse_final: torch.Tensor,
    *,
    is_causal: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact blockwise backward using global ``(out_final, lse_final)`` (Ring-FlashAttention)."""
    h_q = int(q.shape[1])
    h_kv = int(k.shape[1])
    k_e, v_e = _expand_gqa_kv(k, v, h_q)
    if (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention_backward")
    ):
        qc = q.contiguous()
        kc = k_e.contiguous()
        vc = v_e.contiguous()
        oc = out_final.contiguous()
        goc = grad_out.contiguous()
        lse_c = lse_final.contiguous()
        sq = int(qc.shape[2])
        sk = int(kc.shape[2])
        dq, dk_e, dv_e = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            goc,
            qc,
            kc,
            vc,
            oc,
            lse_c,
            None,
            None,
            sq,
            sk,
            0.0,
            is_causal,
            torch.empty(0, dtype=torch.uint8, device=q.device),
            torch.empty(0, dtype=torch.uint8, device=q.device),
            scale=scale,
        )
        dk, dv = _reduce_gqa_dkv(dk_e, dv_e, h_kv)
        return dq, dk, dv

    qf = q.float()
    kf = k_e.float()
    vf = v_e.float()
    gof = grad_out.float()
    of = out_final.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if is_causal:
        sq, sk = int(q.shape[2]), int(k.shape[2])
        mask = torch.triu(
            torch.ones((sq, sk), dtype=torch.bool, device=q.device),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.exp(scores - lse_final.unsqueeze(-1))
    delta = (gof * of).sum(dim=-1, keepdim=True)
    dv_e = torch.matmul(probs.transpose(-1, -2), gof)
    dp = torch.matmul(gof, vf.transpose(-1, -2))
    ds = probs * (dp - delta)
    dq = torch.matmul(ds, kf) * scale
    dk_e = torch.matmul(ds.transpose(-1, -2), qf) * scale
    dk, dv = _reduce_gqa_dkv(dk_e, dv_e, h_kv)
    return dq.to(dtype=q.dtype), dk.to(dtype=k.dtype), dv.to(dtype=v.dtype)


def _merge_online_softmax(
    out_acc: torch.Tensor | None,
    lse_acc: torch.Tensor | None,
    blk_out: torch.Tensor,
    blk_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if out_acc is None or lse_acc is None:
        return blk_out.float(), blk_lse.float()
    new_lse = torch.logaddexp(lse_acc, blk_lse)
    w_old = torch.exp(lse_acc - new_lse).unsqueeze(-1)
    w_new = torch.exp(blk_lse - new_lse).unsqueeze(-1)
    return out_acc * w_old + blk_out.float() * w_new, new_lse


def _ring_send_recv_pair(
    t0: torch.Tensor,
    t1: torch.Tensor,
    *,
    cp_group: dist.ProcessGroup,
    send_dst: int,
    recv_src: int,
) -> tuple[torch.Tensor, torch.Tensor, list[dist.Work]]:
    recv0 = torch.empty_like(t0)
    recv1 = torch.empty_like(t1)
    ops = [
        dist.P2POp(dist.isend, t0.contiguous(), send_dst, group=cp_group),
        dist.P2POp(dist.irecv, recv0, recv_src, group=cp_group),
        dist.P2POp(dist.isend, t1.contiguous(), send_dst, group=cp_group),
        dist.P2POp(dist.irecv, recv1, recv_src, group=cp_group),
    ]
    reqs = dist.batch_isend_irecv(ops)
    return recv0, recv1, reqs


class _RingOnlineAttentionFn(torch.autograd.Function):
    """True O(S/CP)-HBM Flash-Online-Softmax Ring & ZigZag Attention with P2P overlap.

    Rotates un-expanded GQA ``(K, V)`` tensors around ``cp_group`` so 8:1 GQA models
    communicate 8x less KV data than full-head Ulysses and never allocate an ``[S, S]`` mask.
    """

    @staticmethod
    def forward(
        ctx: Any,
        q_local: torch.Tensor,
        k_local: torch.Tensor,
        v_local: torch.Tensor,
        cp_group: dist.ProcessGroup,
        is_causal: bool,
        zigzag: bool,
    ) -> torch.Tensor:
        cp_size = dist.get_world_size(group=cp_group)
        cp_rank = dist.get_rank(group=cp_group)
        scale = 1.0 / math.sqrt(float(q_local.shape[-1]))

        if cp_size <= 1:
            out, lse = _sdpa_block_fwd_lse(
                q_local, k_local, v_local, is_causal=is_causal, scale=scale
            )
            ctx.save_for_backward(q_local, k_local, v_local, out, lse)
            ctx.cp_group = cp_group
            ctx.is_causal = is_causal
            ctx.zigzag = zigzag
            ctx.scale = scale
            return out

        group_ranks = dist.get_process_group_ranks(cp_group)
        send_dst = group_ranks[(cp_rank + 1) % cp_size]
        recv_src = group_ranks[(cp_rank - 1 + cp_size) % cp_size]

        k_cur = k_local.contiguous()
        v_cur = v_local.contiguous()
        q_c = q_local.contiguous()

        if zigzag and is_causal:
            q0, q1 = torch.chunk(q_c, 2, dim=2)
            out0: torch.Tensor | None = None
            lse0: torch.Tensor | None = None
            out1: torch.Tensor | None = None
            lse1: torch.Tensor | None = None
            q0_idx = cp_rank
            q1_idx = 2 * cp_size - 1 - cp_rank

            for step in range(cp_size):
                kv_rank = (cp_rank - step + cp_size) % cp_size
                if step + 1 < cp_size:
                    k_next, v_next, reqs = _ring_send_recv_pair(
                        k_cur, v_cur, cp_group=cp_group, send_dst=send_dst, recv_src=recv_src
                    )
                else:
                    k_next, v_next, reqs = k_cur, v_cur, []

                k0, k1 = torch.chunk(k_cur, 2, dim=2)
                v0, v1 = torch.chunk(v_cur, 2, dim=2)
                k0_idx = kv_rank
                k1_idx = 2 * cp_size - 1 - kv_rank

                for q_part, qi, is_second in ((q0, q0_idx, False), (q1, q1_idx, True)):
                    for k_part, v_part, ki in ((k0, v0, k0_idx), (k1, v1, k1_idx)):
                        if ki > qi:
                            continue
                        bo, bl = _sdpa_block_fwd_lse(
                            q_part,
                            k_part,
                            v_part,
                            is_causal=(ki == qi),
                            scale=scale,
                        )
                        if not is_second:
                            out0, lse0 = _merge_online_softmax(out0, lse0, bo, bl)
                        else:
                            out1, lse1 = _merge_online_softmax(out1, lse1, bo, bl)

                for req in reqs:
                    req.wait()
                k_cur, v_cur = k_next, v_next

            assert out0 is not None and out1 is not None and lse0 is not None and lse1 is not None
            out_final = torch.cat((out0, out1), dim=2).to(dtype=q_local.dtype)
            lse_final = torch.cat((lse0, lse1), dim=2)
        else:
            out_acc: torch.Tensor | None = None
            lse_acc: torch.Tensor | None = None
            for step in range(cp_size):
                kv_rank = (cp_rank - step + cp_size) % cp_size
                if step + 1 < cp_size:
                    k_next, v_next, reqs = _ring_send_recv_pair(
                        k_cur, v_cur, cp_group=cp_group, send_dst=send_dst, recv_src=recv_src
                    )
                else:
                    k_next, v_next, reqs = k_cur, v_cur, []

                if (not is_causal) or (kv_rank <= cp_rank):
                    bo, bl = _sdpa_block_fwd_lse(
                        q_c,
                        k_cur,
                        v_cur,
                        is_causal=(is_causal and kv_rank == cp_rank),
                        scale=scale,
                    )
                    out_acc, lse_acc = _merge_online_softmax(out_acc, lse_acc, bo, bl)

                for req in reqs:
                    req.wait()
                k_cur, v_cur = k_next, v_next

            assert out_acc is not None and lse_acc is not None
            out_final = out_acc.to(dtype=q_local.dtype)
            lse_final = lse_acc

        ctx.save_for_backward(q_c, k_local.contiguous(), v_local.contiguous(), out_final, lse_final)
        ctx.cp_group = cp_group
        ctx.is_causal = is_causal
        ctx.zigzag = zigzag
        ctx.scale = scale
        return out_final

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        q_c, k_local, v_local, out_final, lse_final = ctx.saved_tensors
        cp_group = ctx.cp_group
        is_causal = bool(ctx.is_causal)
        zigzag = bool(ctx.zigzag)
        scale = float(ctx.scale)
        cp_size = dist.get_world_size(group=cp_group)
        cp_rank = dist.get_rank(group=cp_group)
        go_c = grad_out.contiguous()

        if cp_size <= 1:
            dq, dk, dv = _sdpa_block_bwd_exact(
                go_c, q_c, k_local, v_local, out_final, lse_final, is_causal=is_causal, scale=scale
            )
            return dq, dk, dv, None, None, None

        group_ranks = dist.get_process_group_ranks(cp_group)
        send_dst = group_ranks[(cp_rank + 1) % cp_size]
        recv_src = group_ranks[(cp_rank - 1 + cp_size) % cp_size]

        dq_acc = torch.zeros_like(q_c, dtype=torch.float32)
        dk_ring = torch.zeros_like(k_local, dtype=torch.float32)
        dv_ring = torch.zeros_like(v_local, dtype=torch.float32)
        k_cur = k_local
        v_cur = v_local

        for step in range(cp_size):
            kv_rank = (cp_rank - step + cp_size) % cp_size
            if step + 1 < cp_size:
                k_next, v_next, kv_reqs = _ring_send_recv_pair(
                    k_cur, v_cur, cp_group=cp_group, send_dst=send_dst, recv_src=recv_src
                )
            else:
                k_next, v_next, kv_reqs = k_cur, v_cur, []

            if zigzag and is_causal:
                q0, q1 = torch.chunk(q_c, 2, dim=2)
                go0, go1 = torch.chunk(go_c, 2, dim=2)
                o0, o1 = torch.chunk(out_final, 2, dim=2)
                l0, l1 = torch.chunk(lse_final, 2, dim=2)
                k0, k1 = torch.chunk(k_cur, 2, dim=2)
                v0, v1 = torch.chunk(v_cur, 2, dim=2)
                dk0 = torch.zeros_like(k0, dtype=torch.float32)
                dk1 = torch.zeros_like(k1, dtype=torch.float32)
                dv0 = torch.zeros_like(v0, dtype=torch.float32)
                dv1 = torch.zeros_like(v1, dtype=torch.float32)
                dq0 = torch.zeros_like(q0, dtype=torch.float32)
                dq1 = torch.zeros_like(q1, dtype=torch.float32)
                q0_idx = cp_rank
                q1_idx = 2 * cp_size - 1 - cp_rank
                k0_idx = kv_rank
                k1_idx = 2 * cp_size - 1 - kv_rank

                for qp, gop, op, lp, qi, dq_t in (
                    (q0, go0, o0, l0, q0_idx, dq0),
                    (q1, go1, o1, l1, q1_idx, dq1),
                ):
                    for kp, vp, ki, dk_t, dv_t in (
                        (k0, v0, k0_idx, dk0, dv0),
                        (k1, v1, k1_idx, dk1, dv1),
                    ):
                        if ki > qi:
                            continue
                        bdq, bdk, bdv = _sdpa_block_bwd_exact(
                            gop,
                            qp,
                            kp,
                            vp,
                            op,
                            lp,
                            is_causal=(ki == qi),
                            scale=scale,
                        )
                        dq_t.add_(bdq.float())
                        dk_t.add_(bdk.float())
                        dv_t.add_(bdv.float())

                dq_acc.add_(torch.cat((dq0, dq1), dim=2))
                dk_ring.add_(torch.cat((dk0, dk1), dim=2))
                dv_ring.add_(torch.cat((dv0, dv1), dim=2))
            else:
                if (not is_causal) or (kv_rank <= cp_rank):
                    bdq, bdk, bdv = _sdpa_block_bwd_exact(
                        go_c,
                        q_c,
                        k_cur,
                        v_cur,
                        out_final,
                        lse_final,
                        is_causal=(is_causal and kv_rank == cp_rank),
                        scale=scale,
                    )
                    dq_acc.add_(bdq.float())
                    dk_ring.add_(bdk.float())
                    dv_ring.add_(bdv.float())

            for req in kv_reqs:
                req.wait()
            k_cur, v_cur = k_next, v_next

            # Rotate accumulated (dk_ring, dv_ring) alongside (k, v) so after `cp_size` hops
            # every rank holds the complete gradient for its own local `(k_local, v_local)`.
            dk_next, dv_next, dkv_reqs = _ring_send_recv_pair(
                dk_ring, dv_ring, cp_group=cp_group, send_dst=send_dst, recv_src=recv_src
            )
            for req in dkv_reqs:
                req.wait()
            dk_ring, dv_ring = dk_next, dv_next

        return (
            dq_acc.to(dtype=q_c.dtype),
            dk_ring.to(dtype=k_local.dtype),
            dv_ring.to(dtype=v_local.dtype),
            None,
            None,
            None,
        )


def ring_attention_forward(
    q_local: torch.Tensor,
    k_local: torch.Tensor,
    v_local: torch.Tensor,
    *,
    cp_group: dist.ProcessGroup,
    is_causal: bool = False,
    zigzag: bool = False,
) -> torch.Tensor:
    """True O(S/CP)-HBM differentiable Ring/ZigZag Attention on ``[B, H, S_local, D]``."""
    return _RingOnlineAttentionFn.apply(
        q_local,
        k_local,
        v_local,
        cp_group,
        bool(is_causal),
        bool(zigzag),
    )


def hybrid_2d_cp_attention(
    q_local: torch.Tensor,
    k_local: torch.Tensor,
    v_local: torch.Tensor,
    *,
    ulysses_group: dist.ProcessGroup | None,
    ring_group: dist.ProcessGroup | None,
    is_causal: bool = True,
    zigzag: bool = True,
) -> torch.Tensor:
    """2D Context Parallelism: intra-node Ulysses (NVLink) x inter-node ZigZag Ring (IB)."""
    u_size = dist.get_world_size(group=ulysses_group) if ulysses_group is not None else 1
    r_size = dist.get_world_size(group=ring_group) if ring_group is not None else 1
    if u_size <= 1 and r_size <= 1:
        return F.scaled_dot_product_attention(
            q_local,
            k_local,
            v_local,
            is_causal=is_causal,
            enable_gqa=(k_local.shape[1] != q_local.shape[1]),
        )
    if r_size <= 1 and ulysses_group is not None:
        return ulysses_attention(q_local, k_local, v_local, cp_group=ulysses_group, is_causal=is_causal)
    if u_size <= 1 and ring_group is not None:
        return ring_attention_forward(
            q_local, k_local, v_local, cp_group=ring_group, is_causal=is_causal, zigzag=zigzag
        )

    assert ulysses_group is not None and ring_group is not None
    h_q = int(q_local.shape[1])
    h_kv = int(k_local.shape[1])
    k_in = k_local
    v_in = v_local
    if h_kv % u_size != 0:
        rep = u_size // h_kv if u_size % h_kv == 0 else h_q // h_kv
        k_in = k_local.repeat_interleave(rep, dim=1)
        v_in = v_local.repeat_interleave(rep, dim=1)

    q_u = ulysses_all_to_all(q_local, scatter_dim=1, gather_dim=2, cp_group=ulysses_group)
    k_u = ulysses_all_to_all(k_in, scatter_dim=1, gather_dim=2, cp_group=ulysses_group)
    v_u = ulysses_all_to_all(v_in, scatter_dim=1, gather_dim=2, cp_group=ulysses_group)
    out_u = ring_attention_forward(
        q_u, k_u, v_u, cp_group=ring_group, is_causal=is_causal, zigzag=zigzag
    )
    return ulysses_all_to_all(out_u, scatter_dim=2, gather_dim=1, cp_group=ulysses_group)


class _PassStateP2pFn(torch.autograd.Function):
    """Differentiable O(1) recurrent-state handoff ``rank r -> rank r+1`` for Linear-Attention CP."""

    @staticmethod
    def forward(
        ctx: Any,
        final_state: torch.Tensor,
        cp_group: dist.ProcessGroup,
    ) -> torch.Tensor:
        cp_size = dist.get_world_size(group=cp_group)
        cp_rank = dist.get_rank(group=cp_group)
        ctx.cp_group = cp_group
        ctx.cp_size = cp_size
        ctx.cp_rank = cp_rank
        init_state = torch.zeros_like(final_state)
        if cp_size <= 1:
            return init_state
        group_ranks = dist.get_process_group_ranks(cp_group)
        ops: list[dist.P2POp] = []
        if cp_rank > 0:
            ops.append(dist.P2POp(dist.irecv, init_state, group_ranks[cp_rank - 1], group=cp_group))
        if cp_rank + 1 < cp_size:
            ops.append(
                dist.P2POp(
                    dist.isend, final_state.contiguous(), group_ranks[cp_rank + 1], group=cp_group
                )
            )
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        return init_state

    @staticmethod
    def backward(ctx: Any, grad_init: torch.Tensor) -> tuple[torch.Tensor, None]:
        cp_group = ctx.cp_group
        cp_size = int(ctx.cp_size)
        cp_rank = int(ctx.cp_rank)
        grad_final = torch.zeros_like(grad_init)
        if cp_size <= 1:
            return grad_final, None
        group_ranks = dist.get_process_group_ranks(cp_group)
        ops: list[dist.P2POp] = []
        if cp_rank + 1 < cp_size:
            ops.append(
                dist.P2POp(dist.irecv, grad_final, group_ranks[cp_rank + 1], group=cp_group)
            )
        if cp_rank > 0:
            ops.append(
                dist.P2POp(
                    dist.isend, grad_init.contiguous(), group_ranks[cp_rank - 1], group=cp_group
                )
            )
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        return grad_final, None


def recurrent_linear_attention_cp_handoff(
    final_state: torch.Tensor,
    *,
    cp_group: dist.ProcessGroup,
) -> torch.Tensor:
    """Pass O(1) ``[B, H, D, D]`` recurrent state between adjacent CP ranks (~2 MB vs GBs AllToAll)."""
    return _PassStateP2pFn.apply(final_state, cp_group)


class _ContextParallelSdpaMode(TorchFunctionMode):
    """Scoped ``TorchFunctionMode`` routing unmodified ``F.scaled_dot_product_attention`` via CP."""

    def __init__(
        self,
        *,
        cp_group: dist.ProcessGroup,
        mode: str,
        ulysses_group: dist.ProcessGroup | None = None,
        ring_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        self._cp_group = cp_group
        self._mode = mode
        self._ulysses_group = ulysses_group
        self._ring_group = ring_group
        self._active = False

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = kwargs or {}
        if (
            not self._active
            and func is F.scaled_dot_product_attention
            and len(args) >= 3
            and kw.get("attn_mask") is None
            and float(kw.get("dropout_p", 0.0)) == 0.0
        ):
            q, k, v = args[0], args[1], args[2]
            is_causal = bool(kw.get("is_causal", False))
            self._active = True
            try:
                cp_size = dist.get_world_size(group=self._cp_group)
                h_q = int(q.shape[1])
                h_kv = int(k.shape[1])
                eff_mode = self._mode
                if eff_mode == "auto":
                    # For heavy GQA (e.g. 16Q/2KV) or cp > H_q or multi-node CP, Ring/ZigZag
                    # communicates 8x less KV data than Ulysses and has no head-count ceiling.
                    if cp_size > h_q or (h_q // max(h_kv, 1) >= 4 and cp_size >= 4):
                        eff_mode = "zigzag_ring" if is_causal else "ring"
                    elif self._ulysses_group is not None and self._ring_group is not None:
                        eff_mode = "hybrid"
                    else:
                        eff_mode = "ulysses"
                if eff_mode == "ulysses" and h_q % cp_size == 0:
                    return ulysses_attention(q, k, v, cp_group=self._cp_group, is_causal=is_causal)
                if eff_mode == "hybrid" and self._ulysses_group is not None and self._ring_group is not None:
                    return hybrid_2d_cp_attention(
                        q,
                        k,
                        v,
                        ulysses_group=self._ulysses_group,
                        ring_group=self._ring_group,
                        is_causal=is_causal,
                        zigzag=is_causal,
                    )
                return ring_attention_forward(
                    q,
                    k,
                    v,
                    cp_group=self._cp_group,
                    is_causal=is_causal,
                    zigzag=(eff_mode == "zigzag_ring" and is_causal),
                )
            finally:
                self._active = False
        return func(*args, **kw)


class TensorParallelAdapter:
    """Open-Closed `ParallelAdapter` applying Megatron-LM TP/SP via `parallelize_module`."""

    name: str = "tensor_parallel"

    def __init__(self, *, enable_async_tp: bool = False) -> None:
        self.enable_async_tp = enable_async_tp

    def can_handle(self, parallel: BlockParallelSpec) -> bool:
        return parallel.tp > 1

    def apply(
        self,
        *,
        fqn: str,
        module: nn.Module,
        devices: list[int],
        parallel: BlockParallelSpec,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
    ) -> None:
        del fqn
        tp = parallel.tp
        use_sp = parallel.sp == tp and tp > 1
        if len(devices) % tp != 0:
            raise ValueError(f"Device count {len(devices)} must be divisible by tp={tp}.")

        if len(devices) > tp:
            outer = len(devices) // tp
            parent_mesh = mesh_cache.get_mesh_2d(
                devices,
                outer,
                tp,
                dim_names=("dp_shard", "tp"),
            )
            local_mesh = parent_mesh["tp"] if local_rank in devices else None
        else:
            mesh = mesh_cache.get_mesh_1d(devices, dim_name="tp")
            local_mesh = mesh if local_rank in devices else None

        if local_mesh is None:
            return

        all_linear_names = [
            sub_name
            for sub_name, sub_mod in module.named_modules()
            if sub_name and isinstance(sub_mod, nn.Linear)
        ]
        matched_linears = [
            sub_name
            for sub_name in all_linear_names
            if sub_name.rsplit(".", 1)[-1] in (_COLWISE_LEAF_NAMES | _ROWWISE_LEAF_NAMES)
        ]
        has_attn_proj = any(
            sub_name.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj", "wq", "wk", "wv")
            for sub_name in matched_linears
        )
        # Enable SequenceParallel on pure MLP blocks when every linear is covered;
        # for attention blocks with local head reshapes, use local-tensor Colwise/Rowwise TP
        # so arbitrary HuggingFace attention blocks shard cleanly without DTensor reshape traps.
        safe_sp = (
            use_sp
            and not has_attn_proj
            and len(all_linear_names) > 0
            and len(matched_linears) == len(all_linear_names)
        )

        _ATTN_PROJS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "wq", "wk", "wv", "wo"})

        # Identify attention/mixer submodules whose Q/K/V/O projections can safely be TP-sharded:
        # skip hybrid Conv1d/SSM/KDA mixers (depthwise Conv1d channels must match projection dim)
        # and GQA modules where `num_kv_heads < tp` or head counts are not divisible by `tp`.
        unsafe_tp_prefixes: set[str] = set()
        sharded_attn_owners: list[tuple[nn.Module, str, str]] = []
        for sub_name, sub_mod in module.named_modules():
            has_conv = any(isinstance(c, nn.Conv1d) for c in sub_mod.modules())
            has_qkv = any(
                hasattr(sub_mod, p) and isinstance(getattr(sub_mod, p), nn.Linear)
                for p in ("q_proj", "k_proj", "v_proj", "wq", "wk", "wv")
            )
            if not has_qkv:
                continue
            if has_conv:
                unsafe_tp_prefixes.add(sub_name)
                continue
            hq_attr = "num_heads" if hasattr(sub_mod, "num_heads") else ("num_attention_heads" if hasattr(sub_mod, "num_attention_heads") else "")
            hkv_attr = "num_kv_heads" if hasattr(sub_mod, "num_kv_heads") else ("num_key_value_heads" if hasattr(sub_mod, "num_key_value_heads") else hq_attr)
            hq = getattr(sub_mod, hq_attr, None) if hq_attr else None
            hkv = getattr(sub_mod, hkv_attr, None) if hkv_attr else None
            if (
                not isinstance(hq, int)
                or not isinstance(hkv, int)
                or hq % tp != 0
                or hkv % tp != 0
            ):
                unsafe_tp_prefixes.add(sub_name)
            else:
                sharded_attn_owners.append((sub_mod, hq_attr, hkv_attr))

        def _is_under_unsafe(name: str) -> bool:
            return any(
                (pref == "" and name.rsplit(".", 1)[-1] in _ATTN_PROJS)
                or name == pref
                or name.startswith(pref + ".")
                for pref in unsafe_tp_prefixes
            )

        plan: dict[str, Any] = {}
        for sub_name, sub_mod in module.named_modules():
            if not sub_name or _is_under_unsafe(sub_name):
                continue
            leaf = sub_name.rsplit(".", 1)[-1]
            if isinstance(sub_mod, nn.Linear):
                if leaf in _COLWISE_LEAF_NAMES:
                    plan[sub_name] = ColwiseParallel(
                        input_layouts=Shard(1) if safe_sp else Replicate(),
                        output_layouts=Shard(-1),
                        use_local_output=not safe_sp,
                    )
                elif leaf in _ROWWISE_LEAF_NAMES:
                    plan[sub_name] = RowwiseParallel(
                        input_layouts=Shard(-1),
                        output_layouts=Shard(1) if safe_sp else Replicate(),
                        use_local_output=not safe_sp,
                    )
            elif safe_sp and (
                isinstance(sub_mod, _NORM_TYPES) or type(sub_mod).__name__ == "RMSNorm"
            ):
                plan[sub_name] = SequenceParallel()

        if plan:
            if has_meta_tensors(module):
                materialize_meta_module_(module, device, seed=42)
            else:
                module.to(device=device)
            parallelize_module(module, local_mesh, plan)
            for attn_mod, hq_attr, hkv_attr in sharded_attn_owners:
                if hq_attr and hasattr(attn_mod, hq_attr):
                    setattr(attn_mod, hq_attr, int(getattr(attn_mod, hq_attr)) // tp)
                if hkv_attr and hkv_attr != hq_attr and hasattr(attn_mod, hkv_attr):
                    setattr(attn_mod, hkv_attr, int(getattr(attn_mod, hkv_attr)) // tp)
            if self.enable_async_tp:
                torch._inductor.config._micro_pipeline_tp = True


class ContextParallelAdapter:
    """Open-Closed `ParallelAdapter` binding CP groups (Ulysses / Ring / ZigZag / Hybrid) onto blocks."""

    name: str = "context_parallel"

    def __init__(self, *, mode: str = "auto") -> None:
        if mode not in ("auto", "ulysses", "ring", "zigzag_ring", "hybrid"):
            raise ValueError(
                f"Unsupported CP mode {mode!r}; expected 'auto', 'ulysses', 'ring', 'zigzag_ring', or 'hybrid'."
            )
        self.mode = mode

    def can_handle(self, parallel: BlockParallelSpec) -> bool:
        return parallel.cp > 1

    def resolve_mode(self, model: nn.Module, cp_size: int) -> str:
        """Resolve effective CP layout mode deterministically across ``model``."""
        return resolve_effective_cp_mode(model, cp_size=cp_size, requested_mode=self.mode)

    def apply(
        self,
        *,
        fqn: str,
        module: nn.Module,
        devices: list[int],
        parallel: BlockParallelSpec,
        local_rank: int,
        device: torch.device,
        mesh_cache: DeviceMeshCache,
    ) -> None:
        del fqn, device
        cp = parallel.cp
        if len(devices) % cp != 0:
            raise ValueError(f"Device count {len(devices)} must be divisible by cp={cp}.")

        local_pg: dist.ProcessGroup | None = None
        local_sub_ranks: list[int] = []
        raw_stride = int(getattr(module, "_ep_cp_stride", 1))
        stride = (
            raw_stride
            if (raw_stride > 1 and len(devices) % (cp * raw_stride) == 0)
            else (
                parallel.ep
                if (parallel.ep > 1 and len(devices) % (cp * parallel.ep) == 0)
                else 1
            )
        )
        block = cp * stride
        for base in range(0, len(devices), block):
            for off in range(stride):
                sub_ranks = [devices[base + k * stride + off] for k in range(cp)]
                pg = mesh_cache.get_group(sub_ranks)
                if local_rank in sub_ranks:
                    local_pg = pg
                    local_sub_ranks = list(sub_ranks)

        if local_pg is None:
            return

        # Optional 2D Ulysses (intra-node <=8) x Ring (inter-node) decomposition when cp > 8.
        ulysses_pg: dist.ProcessGroup | None = None
        ring_pg: dist.ProcessGroup | None = None
        if cp > 8 and cp % 8 == 0:
            u_size = 8
            r_size = cp // u_size
            for s in range(0, cp, u_size):
                u_ranks = local_sub_ranks[s : s + u_size]
                pg_u = mesh_cache.get_group(u_ranks)
                if local_rank in u_ranks:
                    ulysses_pg = pg_u
            for lane in range(u_size):
                r_ranks = [local_sub_ranks[r * u_size + lane] for r in range(r_size)]
                pg_r = mesh_cache.get_group(r_ranks)
                if local_rank in r_ranks:
                    ring_pg = pg_r

        # Attach CP group and mode directly onto module (and any attention children).
        eff_mode = getattr(module, "_ep_resolved_cp_mode", None) or resolve_effective_cp_mode(
            module, cp_size=cp, requested_mode=self.mode
        )
        setattr(module, "_ep_cp_group", local_pg)
        setattr(module, "_ep_cp_mode", eff_mode)
        setattr(module, "_ep_cp_ulysses_group", ulysses_pg)
        setattr(module, "_ep_cp_ring_group", ring_pg)

        handled_explicitly = False
        for sub in module.modules():
            if hasattr(sub, "set_context_parallel"):
                sub.set_context_parallel(local_pg, eff_mode)
                handled_explicitly = True

        # Zero-model-edit fallback: transparently route `F.scaled_dot_product_attention`
        # inside unmodified attention modules through Ulysses/Ring/ZigZag/Hybrid CP.
        if not handled_explicitly and not getattr(module, "_ep_cp_sdpa_hooked", False):
            orig_forward = module.forward
            cp_mode_ctx = _ContextParallelSdpaMode(
                cp_group=local_pg,
                mode=eff_mode,
                ulysses_group=ulysses_pg,
                ring_group=ring_pg,
            )

            def _cp_wrapped_forward(*args: Any, **kwargs: Any) -> Any:
                with cp_mode_ctx:
                    return orig_forward(*args, **kwargs)

            module.forward = _cp_wrapped_forward  # type: ignore[method-assign]
            setattr(module, "_ep_cp_sdpa_hooked", True)
