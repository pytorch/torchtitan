# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Vectorized 3D `torch._grouped_mm` MoE module and Open-Closed `ExpertParallelAdapter`.

Purpose and Design Rationale
----------------------------
Replaces slow Python per-expert loops (`for e in range(E): experts[e](...)`, which launch
`O(E)` tiny GEMM kernels and collapse GPU utilization on 30B+ MoE models) with a single
vectorized 3D stacked parameter representation (`w1_3d, w2_3d, w3_3d` of shape
`[E_local, out_dim, in_dim]`) executed via PyTorch's native fused grouped GEMM kernel
``torch._grouped_mm`` on H100/H200 Tensor Cores, paired with an open-closed
``ExpertCommBackend`` (`NcclAllToAllBackend` or explicit `DeepEpBackend`).

Plugs cleanly into Phase 3's ``ParallelAdapterRegistry`` via ``ExpertParallelAdapter``
with zero modifications to `materialize.py`, `engine.py`, or Rust core.

Academic Background and Formal Definitions
------------------------------------------
- **Grouped SwiGLU MoE Kernel (`torch._grouped_mm`)**: Given expert-major sorted tokens
  `X in R^{T x D}` with cumulative expert end offsets `offs in Z_+^{E_local}` and stacked
  SwiGLU weights `W_1, W_3 in R^{E_local x H x D}`, `W_2 in R^{E_local x D x H}`, the
  forward executes strictly three fused grouped GEMM launches for all `E_local` experts:
  `G = grouped_mm(X, W_1^T, offs)`, `U = grouped_mm(X, W_3^T, offs)`,
  `Y = grouped_mm(silu(G) * U, W_2^T, offs)`.

Public API Overview
-------------------
- ``ExpertCommBackend``: Protocol for pluggable EP communication backends (`dispatch`, `combine`).
- ``VectorizedGroupedMoE``: Standalone or EP-sharded SwiGLU MoE block backed by 3D stacked
  weights and ``torch._grouped_mm`` (CUDA BF16/FP16) or exact batched matmul (FP32/CPU).
  - ``shard_for_ep(ep_group, backend)``: Partition 3D expert weights across `ep_group`.
- ``ExpertParallelAdapter``: ``ParallelAdapter`` implementation activating EP when `ep > 1`.

Example
-------
>>> import torch
>>> from torchtitan.distributed.execution_plan.parallel.ep import VectorizedGroupedMoE
>>> moe = VectorizedGroupedMoE(dim=32, hidden_dim=64, num_experts=4, top_k=2)
>>> y = moe(torch.randn(2, 8, 32))
>>> tuple(y.shape)
(2, 8, 32)

References
----------
- Gale et al., "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts," MLSys 2023.
- DeepSeek-AI, "DeepSeek-V3 Technical Report," arXiv:2412.19437, 2024.
"""

from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
from torchtitan.distributed.execution_plan.runtime.materialize import DeviceMeshCache


class ExpertCommBackend(Protocol):
    """Open-Closed communication protocol for MoE Expert Parallelism."""

    name: str

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        num_experts: int,
        ep_group: dist.ProcessGroup,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Dispatch routed tokens across `ep_group` sorted by local expert."""
        ...

    def combine(self, expert_outputs: torch.Tensor, state: Any) -> torch.Tensor:
        """Combine expert outputs back to original tokens with router gating weights."""
        ...


def _grouped_linear(
    x: torch.Tensor,
    weight_3d: torch.Tensor,
    tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Compute grouped linear `x @ weight_3d[e].T` for expert-major sorted tokens `x`.

    Uses fused CUDA Tensor-Core `torch._grouped_mm` for BF16/FP16 on CUDA and exact
    vectorized per-group matmul for FP32 or CPU tensors.
    """
    if x.shape[0] == 0:
        # Preserve autograd connectivity to `x` and `weight_3d` so all EP ranks enter
        # backward AllToAll collectives in lockstep even when a rank receives zero tokens.
        zero_anchor = (x.sum() + weight_3d.sum()) * 0.0
        return x.new_zeros((0, weight_3d.shape[1])) + zero_anchor
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        offs = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        # torch._grouped_mm expects [T, K] x [E, K, N] -> transpose last two dims of [E, N, K].
        return torch._grouped_mm(x, weight_3d.transpose(1, 2), offs=offs)

    counts = tokens_per_expert.tolist()
    out_chunks: list[torch.Tensor] = []
    offset = 0
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        seg = x[offset : offset + cnt]
        out_chunks.append(F.linear(seg, weight_3d[e_idx]))
        offset += cnt
    return torch.cat(out_chunks, dim=0)


class VectorizedGroupedMoE(nn.Module):
    """3D stacked-weight SwiGLU MoE module supporting single-GPU and multi-GPU EP."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if num_experts <= 0 or top_k <= 0 or top_k > num_experts:
            raise ValueError(f"Invalid MoE config: num_experts={num_experts}, top_k={top_k}.")
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k

        self.router = nn.Linear(dim, num_experts, bias=False)
        scale = dim**-0.5
        self.w1_3d = nn.Parameter(torch.randn(num_experts, hidden_dim, dim) * scale)
        self.w3_3d = nn.Parameter(torch.randn(num_experts, hidden_dim, dim) * scale)
        self.w2_3d = nn.Parameter(torch.randn(num_experts, dim, hidden_dim) * scale)

        self._ep_group: dist.ProcessGroup | None = None
        self._ep_backend: ExpertCommBackend | None = None

    def shard_for_ep(
        self,
        *,
        ep_group: dist.ProcessGroup,
        backend: ExpertCommBackend,
    ) -> None:
        """Slice 3D expert weights to the local rank's shard and attach `backend`."""
        ep_size = dist.get_world_size(group=ep_group)
        ep_rank = dist.get_rank(group=ep_group)
        if self.num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by ep_size ({ep_size})."
            )
        per_rank = self.num_experts // ep_size
        lo = ep_rank * per_rank
        hi = lo + per_rank
        with torch.no_grad():
            self.w1_3d = nn.Parameter(self.w1_3d.data[lo:hi].contiguous())
            self.w3_3d = nn.Parameter(self.w3_3d.data[lo:hi].contiguous())
            self.w2_3d = nn.Parameter(self.w2_3d.data[lo:hi].contiguous())
        self._ep_group = ep_group
        self._ep_backend = backend

    def _run_local_experts(
        self,
        routed_x: torch.Tensor,
        tokens_per_expert: torch.Tensor,
    ) -> torch.Tensor:
        gate = _grouped_linear(routed_x, self.w1_3d, tokens_per_expert)
        up = _grouped_linear(routed_x, self.w3_3d, tokens_per_expert)
        act = F.silu(gate) * up
        return _grouped_linear(act, self.w2_3d, tokens_per_expert)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.dim)
        logits = self.router(x_2d)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_weights, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        if self._ep_group is not None and self._ep_backend is not None:
            routed_x, tokens_per_local, state = self._ep_backend.dispatch(
                x_2d,
                topk_indices,
                topk_weights,
                num_experts=self.num_experts,
                ep_group=self._ep_group,
            )
            expert_out = self._run_local_experts(routed_x, tokens_per_local)
            combined = self._ep_backend.combine(expert_out, state)
            return combined.reshape(orig_shape)

        # Single-device vectorized grouped GEMM path (exact bit-for-bit match with EP).
        num_tokens = x_2d.shape[0]
        flat_experts = topk_indices.reshape(-1)
        flat_toks = (
            torch.arange(num_tokens, device=x.device)
            .unsqueeze(1)
            .expand(num_tokens, self.top_k)
            .reshape(-1)
        )
        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts.index_select(0, order)
        sorted_x = x_2d.index_select(0, flat_toks.index_select(0, order))
        counts = torch.bincount(sorted_experts, minlength=self.num_experts)

        expert_out = self._run_local_experts(sorted_x, counts)
        inv = torch.empty_like(order)
        inv.scatter_(0, order, torch.arange(order.numel(), device=x.device))
        restored = expert_out.index_select(0, inv).view(num_tokens, self.top_k, self.dim)
        out = (restored * topk_weights.to(dtype=restored.dtype).unsqueeze(-1)).sum(dim=1)
        return out.reshape(orig_shape)


class ExpertParallelAdapter:
    """Open-Closed `ParallelAdapter` sharding `VectorizedGroupedMoE` modules when `ep > 1`."""

    name: str = "expert_parallel"

    def __init__(self, backend: ExpertCommBackend) -> None:
        self.backend = backend

    def can_handle(self, parallel: BlockParallelSpec) -> bool:
        return parallel.ep > 1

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
        ep = parallel.ep
        if len(devices) % ep != 0:
            raise ValueError(
                f"Device count {len(devices)} must be divisible by ep={ep}."
            )
        # Partition `devices` into contiguous EP groups of size `ep`.
        local_group: dist.ProcessGroup | None = None
        for start in range(0, len(devices), ep):
            sub_ranks = devices[start : start + ep]
            pg = mesh_cache.get_group(sub_ranks)
            if local_rank in sub_ranks:
                local_group = pg

        if local_group is None:
            return

        # Shard every VectorizedGroupedMoE found inside `module` (or `module` itself).
        targets: list[VectorizedGroupedMoE] = []
        if isinstance(module, VectorizedGroupedMoE):
            targets.append(module)
        else:
            for sub in module.modules():
                if isinstance(sub, VectorizedGroupedMoE):
                    targets.append(sub)
        for moe in targets:
            moe.to(device=device)
            moe.shard_for_ep(ep_group=local_group, backend=self.backend)
