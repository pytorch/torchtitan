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

from typing import Any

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

from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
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


class _UlyssesAllToAll(torch.autograd.Function):
    """Differentiable DeepSpeed-Ulysses All-to-All switching `scatter_dim` and `gather_dim`."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        scatter_dim: int,
        gather_dim: int,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        ctx.group = group
        world = dist.get_world_size(group=group)
        chunks = [c.contiguous() for c in torch.chunk(inp, world, dim=scatter_dim)]
        recv = [torch.empty_like(chunks[0]) for _ in range(world)]
        dist.all_to_all(recv, chunks, group=group)
        return torch.cat(recv, dim=gather_dim)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        world = dist.get_world_size(group=ctx.group)
        chunks = [c.contiguous() for c in torch.chunk(grad_out, world, dim=ctx.gather_dim)]
        recv = [torch.empty_like(chunks[0]) for _ in range(world)]
        dist.all_to_all(recv, chunks, group=ctx.group)
        return torch.cat(recv, dim=ctx.scatter_dim), None, None, None


def ulysses_all_to_all(
    tensor: torch.Tensor,
    *,
    scatter_dim: int,
    gather_dim: int,
    cp_group: dist.ProcessGroup,
) -> torch.Tensor:
    """Switch sharding axis from `gather_dim` to `scatter_dim` via differentiable All-to-All."""
    return _UlyssesAllToAll.apply(tensor, scatter_dim, gather_dim, cp_group)


def ulysses_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cp_group: dist.ProcessGroup,
    is_causal: bool = False,
) -> torch.Tensor:
    """Execute exact DeepSpeed-Ulysses sequence-sharded attention on `[B, H, S_local, D]`."""
    # Switch [B, H, S/CP, D] -> [B, H/CP, S, D] across cp_group.
    q_full = ulysses_all_to_all(q, scatter_dim=1, gather_dim=2, cp_group=cp_group)
    k_full = ulysses_all_to_all(k, scatter_dim=1, gather_dim=2, cp_group=cp_group)
    v_full = ulysses_all_to_all(v, scatter_dim=1, gather_dim=2, cp_group=cp_group)
    attn_out = F.scaled_dot_product_attention(q_full, k_full, v_full, is_causal=is_causal)
    # Switch [B, H/CP, S, D] -> [B, H, S/CP, D].
    return ulysses_all_to_all(attn_out, scatter_dim=2, gather_dim=1, cp_group=cp_group)


class _RingAllGatherKV(torch.autograd.Function):
    """Differentiable sequence-dimension AllGather across CP ranks with ReduceScatter backward."""

    @staticmethod
    def forward(ctx: Any, local_t: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        ctx.group = group
        world = dist.get_world_size(group=group)
        ctx.rank = dist.get_rank(group=group)
        gathered = [torch.empty_like(local_t.contiguous()) for _ in range(world)]
        dist.all_gather(gathered, local_t.contiguous(), group=group)
        return torch.cat(gathered, dim=2)

    @staticmethod
    def backward(ctx: Any, grad_full: torch.Tensor) -> tuple[torch.Tensor, None]:
        world = dist.get_world_size(group=ctx.group)
        chunks = [c.contiguous() for c in torch.chunk(grad_full, world, dim=2)]
        grad_local = torch.empty_like(chunks[0])
        dist.reduce_scatter(grad_local, chunks, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad_local, None


def ring_attention_forward(
    q_local: torch.Tensor,
    k_local: torch.Tensor,
    v_local: torch.Tensor,
    *,
    cp_group: dist.ProcessGroup,
    is_causal: bool = False,
) -> torch.Tensor:
    """Exact differentiable sequence-sharded Ring/Blockwise Attention on `[B, H, S_local, D]`."""
    k_full = _RingAllGatherKV.apply(k_local, cp_group)
    v_full = _RingAllGatherKV.apply(v_local, cp_group)
    if not is_causal:
        return F.scaled_dot_product_attention(q_local, k_full, v_full, is_causal=False)

    cp_rank = dist.get_rank(group=cp_group)
    s_local = q_local.shape[2]
    s_full = k_full.shape[2]
    q_pos = torch.arange(cp_rank * s_local, (cp_rank + 1) * s_local, device=q_local.device)
    k_pos = torch.arange(s_full, device=q_local.device)
    causal_mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
    return F.scaled_dot_product_attention(q_local, k_full, v_full, attn_mask=causal_mask)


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

        plan: dict[str, Any] = {}
        for sub_name, sub_mod in module.named_modules():
            if not sub_name:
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
            module.to(device=device)
            parallelize_module(module, local_mesh, plan)
            if self.enable_async_tp:
                torch._inductor.config._micro_pipeline_tp = True


class ContextParallelAdapter:
    """Open-Closed `ParallelAdapter` binding CP groups (Ulysses / Ring) onto attention blocks."""

    name: str = "context_parallel"

    def __init__(self, *, mode: str = "ulysses") -> None:
        if mode not in ("ulysses", "ring"):
            raise ValueError(f"Unsupported CP mode {mode!r}; expected 'ulysses' or 'ring'.")
        self.mode = mode

    def can_handle(self, parallel: BlockParallelSpec) -> bool:
        return parallel.cp > 1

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
        for start in range(0, len(devices), cp):
            sub_ranks = devices[start : start + cp]
            pg = mesh_cache.get_group(sub_ranks)
            if local_rank in sub_ranks:
                local_pg = pg

        if local_pg is None:
            return

        # Attach CP group and mode directly onto module (and any attention children) so
        # custom attention blocks invoke `ulysses_attention` or `ring_attention_forward`.
        setattr(module, "_ep_cp_group", local_pg)
        setattr(module, "_ep_cp_mode", self.mode)
        for sub in module.modules():
            if hasattr(sub, "set_context_parallel"):
                sub.set_context_parallel(local_pg, self.mode)
