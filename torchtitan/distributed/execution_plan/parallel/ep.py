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

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.annotations import (
    ComponentRole,
    get_component_spec,
)
from torchtitan.distributed.execution_plan.ir import BlockParallelSpec
from torchtitan.distributed.execution_plan.meta_init import (
    has_meta_tensors,
    materialize_meta_module_,
)

if TYPE_CHECKING:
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


_GATED_ACT_CACHE: dict[Any, Any] = {}


def _apply_gated_activation(gate_up: torch.Tensor, act_fn: Any) -> torch.Tensor:
    """Compute `act_fn(gate) * up` from fused `[T, 2H]` projection, Inductor-fused on CUDA."""
    if not gate_up.is_cuda or torch.compiler.is_compiling():
        gate, up = gate_up.chunk(2, dim=-1)
        return act_fn(gate) * up
    compiled = _GATED_ACT_CACHE.get(act_fn)
    if compiled is None:
        def _gated_act(t: torch.Tensor) -> torch.Tensor:
            g, u = t.chunk(2, dim=-1)
            return act_fn(g) * u

        compiled = torch.compile(_gated_act, backend="inductor", dynamic=True)
        _GATED_ACT_CACHE[act_fn] = compiled
    return compiled(gate_up)


def _grouped_linear(
    x: torch.Tensor,
    weight_3d: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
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
        if offs is None:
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
        device: torch.device | None = None,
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
        target_dev = device if device is not None else self.w1_3d.device
        with torch.no_grad():
            if self.w1_3d.is_meta:
                scale = self.dim**-0.5
                gen = torch.Generator(device="cpu").manual_seed(10007 + ep_rank)
                self.w1_3d = nn.Parameter(
                    torch.randn((per_rank, self.hidden_dim, self.dim), generator=gen, dtype=self.w1_3d.dtype)
                    .mul_(scale)
                    .to(device=target_dev)
                )
                self.w3_3d = nn.Parameter(
                    torch.randn((per_rank, self.hidden_dim, self.dim), generator=gen, dtype=self.w3_3d.dtype)
                    .mul_(scale)
                    .to(device=target_dev)
                )
                self.w2_3d = nn.Parameter(
                    torch.randn((per_rank, self.dim, self.hidden_dim), generator=gen, dtype=self.w2_3d.dtype)
                    .mul_(scale)
                    .to(device=target_dev)
                )
                if has_meta_tensors(self.router):
                    materialize_meta_module_(self.router, target_dev, seed=42)
            else:
                self.w1_3d = nn.Parameter(self.w1_3d.data[lo:hi].to(device=target_dev).contiguous())
                self.w3_3d = nn.Parameter(self.w3_3d.data[lo:hi].to(device=target_dev).contiguous())
                self.w2_3d = nn.Parameter(self.w2_3d.data[lo:hi].to(device=target_dev).contiguous())
                self.router.to(device=target_dev)
        self._ep_group = ep_group
        self._ep_backend = backend
        self._ep_sharded_experts = True
        self._ep_size = ep_size
        self._ep_sharded_expert_params = (self.w1_3d, self.w2_3d, self.w3_3d)

    def _run_local_experts(
        self,
        routed_x: torch.Tensor,
        tokens_per_expert: torch.Tensor,
    ) -> torch.Tensor:
        offs = (
            torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
            if (routed_x.is_cuda and routed_x.dtype in (torch.bfloat16, torch.float16))
            else None
        )
        gate = _grouped_linear(routed_x, self.w1_3d, tokens_per_expert, offs=offs)
        up = _grouped_linear(routed_x, self.w3_3d, tokens_per_expert, offs=offs)
        act = F.silu(gate) * up
        return _grouped_linear(act, self.w2_3d, tokens_per_expert, offs=offs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.dim)
        logits = self.router(x_2d)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_weights, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        if self._ep_group is not None and self._ep_backend is not None:
            run_pipelined = getattr(self._ep_backend, "run_pipelined", None)
            if run_pipelined is not None:
                combined = run_pipelined(
                    x_2d,
                    topk_indices,
                    topk_weights,
                    num_experts=self.num_experts,
                    ep_group=self._ep_group,
                    expert_fn=self._run_local_experts,
                )
                return combined.reshape(orig_shape)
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

        # Single-device vectorized grouped GEMM path (exact match with EP).
        num_tokens = x_2d.shape[0]
        flat_experts = topk_indices.reshape(-1)
        flat_toks = (
            torch.arange(num_tokens, dtype=torch.long, device=x.device)
            .unsqueeze(1)
            .expand(num_tokens, self.top_k)
            .reshape(-1)
        )
        order = torch.argsort(flat_experts.to(dtype=torch.int32), stable=False)
        sorted_toks = flat_toks.index_select(0, order)
        sorted_weights = topk_weights.reshape(-1).index_select(0, order)
        sorted_x = x_2d.index_select(0, sorted_toks)
        counts = torch.bincount(flat_experts, minlength=self.num_experts)

        expert_out = self._run_local_experts(sorted_x, counts)
        weighted = expert_out * sorted_weights.to(dtype=expert_out.dtype).unsqueeze(-1)
        out = expert_out.new_zeros((num_tokens, self.dim))
        out.index_add_(0, sorted_toks, weighted)
        return out.reshape(orig_shape)


class ShardedGrouped3dExperts(nn.Module):
    """EP-sharded vectorized 3D gated-MLP experts module replacing any standard 3D expert block.

    Structurally replaces any expert container exposing `(num_experts, gate_up_proj[E, 2H, D],
    down_proj[E, D, H], act_fn)` with a `1 / EP` sharded module executing `ExpertCommBackend`
    dispatch/combine and fused `torch._grouped_mm` Tensor-Core kernels.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        gate_up_proj: nn.Parameter,
        down_proj: nn.Parameter,
        act_fn: Any,
        ep_group: dist.ProcessGroup,
        backend: ExpertCommBackend,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.local_experts = int(gate_up_proj.shape[0])
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn
        self._ep_group = ep_group
        self._ep_backend = backend
        self._ep_sharded_experts = True
        self._ep_size = dist.get_world_size(group=ep_group)

    @classmethod
    def from_experts_module(
        cls,
        src_mod: nn.Module,
        *,
        ep_group: dist.ProcessGroup,
        backend: ExpertCommBackend,
        device: torch.device,
    ) -> "ShardedGrouped3dExperts":
        """Shard a 3D gated-MLP expert module (live or meta) onto `device` for `ep_group`."""
        gate_up = getattr(src_mod, "gate_up_proj")
        down = getattr(src_mod, "down_proj")
        num_experts = int(getattr(src_mod, "num_experts", gate_up.shape[0]))
        act_fn = getattr(src_mod, "act_fn", F.silu)
        ep_size = dist.get_world_size(group=ep_group)
        ep_rank = dist.get_rank(group=ep_group)
        if num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})."
            )
        per_rank = num_experts // ep_size
        lo = ep_rank * per_rank
        hi = lo + per_rank
        with torch.no_grad():
            if gate_up.is_meta or down.is_meta:
                hidden_dim = int(gate_up.shape[2])
                scale = (hidden_dim**-0.5) if hidden_dim > 0 else 0.02
                gen = torch.Generator(device="cpu").manual_seed(20011 + ep_rank)
                local_gate_up = nn.Parameter(
                    torch.randn(
                        (per_rank, int(gate_up.shape[1]), hidden_dim),
                        generator=gen,
                        dtype=gate_up.dtype,
                    )
                    .mul_(scale)
                    .to(device=device)
                )
                local_down = nn.Parameter(
                    torch.randn(
                        (per_rank, int(down.shape[1]), int(down.shape[2])),
                        generator=gen,
                        dtype=down.dtype,
                    )
                    .mul_(scale)
                    .to(device=device)
                )
            else:
                local_gate_up = nn.Parameter(
                    gate_up.data[lo:hi].to(device=device).contiguous()
                )
                local_down = nn.Parameter(down.data[lo:hi].to(device=device).contiguous())
        return cls(
            num_experts=num_experts,
            gate_up_proj=local_gate_up,
            down_proj=local_down,
            act_fn=act_fn,
            ep_group=ep_group,
            backend=backend,
        )

    def _run_local_experts(
        self,
        routed_x: torch.Tensor,
        tokens_per_local: torch.Tensor,
    ) -> torch.Tensor:
        offs = (
            torch.cumsum(tokens_per_local, dim=0, dtype=torch.int32)
            if (routed_x.is_cuda and routed_x.dtype in (torch.bfloat16, torch.float16))
            else None
        )
        gate_up = _grouped_linear(routed_x, self.gate_up_proj, tokens_per_local, offs=offs)
        act = _apply_gated_activation(gate_up, self.act_fn)
        return _grouped_linear(act, self.down_proj, tokens_per_local, offs=offs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        parallel_branch_fn: Any | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        run_pipelined = getattr(self._ep_backend, "run_pipelined", None)
        if run_pipelined is not None:
            return run_pipelined(
                hidden_states,
                top_k_index,
                top_k_weights,
                num_experts=self.num_experts,
                ep_group=self._ep_group,
                expert_fn=self._run_local_experts,
                parallel_branch_fn=parallel_branch_fn,
            )
        branch_out = parallel_branch_fn() if parallel_branch_fn is not None else None
        routed_x, tokens_per_local, state = self._ep_backend.dispatch(
            hidden_states,
            top_k_index,
            top_k_weights,
            num_experts=self.num_experts,
            ep_group=self._ep_group,
        )
        expert_out = self._run_local_experts(routed_x, tokens_per_local)
        combined = self._ep_backend.combine(expert_out, state)
        if branch_out is not None:
            return combined, branch_out
        return combined


def is_3d_gated_experts_module(mod: nn.Module) -> bool:
    """Structural check for standard 3D gated-MLP expert containers (`gate_up_proj`, `down_proj`)."""
    gate_up = getattr(mod, "gate_up_proj", None)
    down = getattr(mod, "down_proj", None)
    return (
        isinstance(gate_up, torch.Tensor)
        and isinstance(down, torch.Tensor)
        and gate_up.ndim == 3
        and down.ndim == 3
        and gate_up.shape[0] > 1
        and gate_up.shape[0] == down.shape[0]
        and gate_up.shape[1] == 2 * down.shape[2]
        and gate_up.shape[2] == down.shape[1]
    )


class LocalGrouped3dExpertsShard(nn.Module):
    """Vectorized local 3D `torch._grouped_mm` module for both `ep == 1` execution and EP probing.

    Replaces slow per-expert Python loops (`for expert_idx in expert_hit:`) with two fused
    `torch._grouped_mm` Tensor-Core kernels plus 32-bit radix routing and direct `index_add_`.
    When `preserve_params=True` (`ep_size == 1`), reuses the source module's exact `gate_up_proj`
    and `down_proj` `nn.Parameter` objects (preserving meta tensors, state_dict keys, sharded
    parameter engines, DDP, and CPU-offload compatibility with zero memory copy).
    """

    def __init__(
        self,
        *,
        local_experts: int,
        num_experts: int,
        gate_up_proj: nn.Parameter,
        down_proj: nn.Parameter,
        act_fn: Any,
    ) -> None:
        super().__init__()
        self.local_experts = int(local_experts)
        self.num_experts = int(num_experts)
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn

    @classmethod
    def from_experts_module(
        cls,
        src_mod: nn.Module,
        *,
        ep_size: int = 1,
        device: torch.device | None = None,
        preserve_params: bool = False,
    ) -> "LocalGrouped3dExpertsShard":
        gate_up = getattr(src_mod, "gate_up_proj")
        down = getattr(src_mod, "down_proj")
        num_experts = int(getattr(src_mod, "num_experts", gate_up.shape[0]))
        act_fn = getattr(src_mod, "act_fn", F.silu)
        ep = max(1, int(ep_size))
        per_rank = max(1, num_experts // ep)
        if ep == 1 and preserve_params:
            return cls(
                local_experts=num_experts,
                num_experts=num_experts,
                gate_up_proj=gate_up,
                down_proj=down,
                act_fn=act_fn,
            )
        target_dev = device if device is not None else gate_up.device
        with torch.no_grad():
            if gate_up.is_meta or down.is_meta:
                hidden_dim = int(gate_up.shape[2])
                scale = (hidden_dim**-0.5) if hidden_dim > 0 else 0.02
                gen = torch.Generator(device="cpu").manual_seed(30011)
                local_gate_up = nn.Parameter(
                    torch.randn(
                        (per_rank, int(gate_up.shape[1]), hidden_dim),
                        generator=gen,
                        dtype=gate_up.dtype,
                    )
                    .mul_(scale)
                    .to(device=target_dev)
                )
                local_down = nn.Parameter(
                    torch.randn(
                        (per_rank, int(down.shape[1]), int(down.shape[2])),
                        generator=gen,
                        dtype=down.dtype,
                    )
                    .mul_(scale)
                    .to(device=target_dev)
                )
            else:
                local_gate_up = nn.Parameter(
                    gate_up.data[:per_rank].to(device=target_dev).contiguous()
                )
                local_down = nn.Parameter(down.data[:per_rank].to(device=target_dev).contiguous())
        return cls(
            local_experts=per_rank,
            num_experts=num_experts,
            gate_up_proj=local_gate_up,
            down_proj=local_down,
            act_fn=act_fn,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, dim = hidden_states.shape
        top_k = top_k_index.shape[1]
        if self.local_experts < self.num_experts:
            local_idx = torch.remainder(top_k_index, self.local_experts).reshape(-1)
        else:
            local_idx = top_k_index.reshape(-1)
        flat_toks = (
            torch.arange(num_tokens, dtype=torch.long, device=hidden_states.device)
            .unsqueeze(1)
            .expand(num_tokens, top_k)
            .reshape(-1)
        )
        order = torch.argsort(local_idx.to(dtype=torch.int32), stable=False)
        sorted_toks = flat_toks.index_select(0, order)
        sorted_weights = top_k_weights.reshape(-1).index_select(0, order)
        sorted_x = hidden_states.index_select(0, sorted_toks)
        counts = torch.bincount(local_idx, minlength=self.local_experts)

        offs = (
            torch.cumsum(counts, dim=0, dtype=torch.int32)
            if (sorted_x.is_cuda and sorted_x.dtype in (torch.bfloat16, torch.float16))
            else None
        )
        gate_up = _grouped_linear(sorted_x, self.gate_up_proj, counts, offs=offs)
        act = _apply_gated_activation(gate_up, self.act_fn)
        expert_out = _grouped_linear(act, self.down_proj, counts, offs=offs)

        weighted = expert_out * sorted_weights.to(dtype=expert_out.dtype).unsqueeze(-1)
        out = expert_out.new_zeros((num_tokens, dim))
        out.index_add_(0, sorted_toks, weighted)
        return out


def vectorize_local_3d_experts(module: nn.Module) -> list[tuple[nn.Module, str, nn.Module]]:
    """Replace any unsharded Python-loop 3D gated expert submodules with `LocalGrouped3dExpertsShard`.

    Preserves exact `gate_up_proj` and `down_proj` parameter objects (and meta tensors) so
    downstream state handlers (`ShardedParameterEngine`, `DDP`, `CpuStateOffloadManager`) and checkpoints work
    identically while executing fused Tensor-Core `torch._grouped_mm` kernels.
    """
    replaced: list[tuple[nn.Module, str, nn.Module]] = []
    targets: list[tuple[nn.Module, str, nn.Module]] = []
    for parent in module.modules():
        for child_name, child_mod in parent.named_children():
            if (
                not isinstance(child_mod, (ShardedGrouped3dExperts, LocalGrouped3dExpertsShard))
                and is_3d_gated_experts_module(child_mod)
            ):
                targets.append((parent, child_name, child_mod))
    for parent, child_name, child_mod in targets:
        vec_mod = LocalGrouped3dExpertsShard.from_experts_module(
            child_mod,
            ep_size=1,
            preserve_params=True,
        )
        setattr(parent, child_name, vec_mod)
        replaced.append((parent, child_name, child_mod))
    return replaced


_is_3d_gated_experts_module = is_3d_gated_experts_module


def _install_shared_branch_ep_overlap(parent: nn.Module) -> bool:
    """Overlap a sibling dense shared-expert branch with async EP AllToAll dispatch.

    Applies generally to any MoE container with ``(gate, experts=ShardedGrouped3dExperts,
    shared_experts | shared_expert)`` (e.g. DeepSeek-V3/V4, Kimi-Linear, Mistral-4, Qwen4,
    GLM-5.3) without modifying parameter names, state_dict keys, or math semantics.
    """
    if getattr(parent, "_ep_shared_overlap_installed", False):
        return False
    experts = getattr(parent, "experts", None)
    gate = getattr(parent, "gate", None)
    if not isinstance(experts, ShardedGrouped3dExperts) or not isinstance(gate, nn.Module):
        return False
    shared_attr: str | None = None
    if isinstance(getattr(parent, "shared_experts", None), nn.Module):
        shared_attr = "shared_experts"
    elif isinstance(getattr(parent, "shared_expert", None), nn.Module):
        shared_attr = "shared_expert"
    if shared_attr is None:
        return False
    shared_gate = getattr(parent, "shared_expert_gate", None)
    if shared_gate is not None and not isinstance(shared_gate, nn.Module):
        return False

    orig_forward = parent.forward
    shared_mod: nn.Module = getattr(parent, shared_attr)
    # Compile the router and shared-expert branch with Inductor so entering the
    # `@torch.compiler.disable` async-EP boundary preserves full SwiGLU / router fusion
    # (zero extra unfused eager kernels).
    compiled_gate: Any | None = None
    compiled_shared: Any | None = None

    @torch.compiler.disable
    def _overlapped_moe_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        nonlocal compiled_gate, compiled_shared
        if not hidden_states.is_cuda:
            return orig_forward(hidden_states)
        if compiled_gate is None:
            compiled_gate = torch.compile(gate, backend="inductor", dynamic=False)
        if compiled_shared is None:
            if shared_attr == "shared_expert" and shared_gate is not None:
                def _gated_shared(x_2d: torch.Tensor) -> torch.Tensor:
                    return F.sigmoid(shared_gate(x_2d)) * shared_mod(x_2d)

                compiled_shared = torch.compile(_gated_shared, backend="inductor", dynamic=False)
            else:
                compiled_shared = torch.compile(shared_mod, backend="inductor", dynamic=False)

        orig_shape = hidden_states.shape
        h_2d = hidden_states.reshape(-1, orig_shape[-1])
        gate_out = compiled_gate(h_2d if shared_attr == "shared_expert" else hidden_states)
        if not isinstance(gate_out, tuple) or len(gate_out) < 3:
            return orig_forward(hidden_states)
        topk_weights, topk_indices = gate_out[1], gate_out[2]

        def _run_shared() -> torch.Tensor:
            if shared_attr == "shared_expert":
                return compiled_shared(h_2d).view(*orig_shape)
            return compiled_shared(hidden_states)

        res = experts(
            h_2d,
            topk_indices,
            topk_weights,
            parallel_branch_fn=_run_shared,
        )
        if isinstance(res, tuple):
            routed_out, shared_out = res
            return routed_out.view(*orig_shape) + shared_out
        return res.view(*orig_shape) + _run_shared()

    setattr(parent, "forward", _overlapped_moe_forward)
    setattr(parent, "_ep_shared_overlap_installed", True)
    return True


class ExpertParallelAdapter:
    """Open-Closed `ParallelAdapter` vectorizing local 3D MoE experts and sharding when `ep > 1`."""

    name: str = "expert_parallel"

    def __init__(self, backend: ExpertCommBackend) -> None:
        self.backend = backend

    def can_handle(self, parallel: BlockParallelSpec) -> bool:
        return parallel.ep > 1 or (
            parallel.tp <= 1 and parallel.sp <= 1 and parallel.cp <= 1
        )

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
        if ep <= 1:
            if local_rank in devices:
                vectorize_local_3d_experts(module)
            return
        if len(devices) % ep != 0:
            raise ValueError(
                f"Device count {len(devices)} must be divisible by ep={ep}."
            )
        # Partition `devices` into contiguous EP groups of size `ep`.
        local_group: dist.ProcessGroup | None = None
        for start in range(0, len(devices), ep):
            sub_ranks = devices[start : start + ep]
            pg = mesh_cache.get_group(sub_ranks, channel="default")
            if local_rank in sub_ranks:
                local_group = pg

        if local_group is None:
            return

        # 1. Shard every VectorizedGroupedMoE found inside `module` (or `module` itself).
        targets: list[VectorizedGroupedMoE] = []
        if isinstance(module, VectorizedGroupedMoE):
            targets.append(module)
        else:
            for sub in module.modules():
                if isinstance(sub, VectorizedGroupedMoE):
                    targets.append(sub)
        for moe in targets:
            moe.shard_for_ep(ep_group=local_group, backend=self.backend, device=device)

        # 2. Structurally replace any standard 3D gated-MLP experts container (e.g., Transformers v5
        #    3D `*Experts` modules) in-place with an EP-sharded `ShardedGrouped3dExperts`.
        replacements: list[tuple[nn.Module, str, nn.Module]] = []
        for parent in module.modules():
            for child_name, child_mod in parent.named_children():
                if isinstance(child_mod, ShardedGrouped3dExperts):
                    continue
                comp_spec = get_component_spec(child_mod)
                is_annotated_experts = (
                    comp_spec is not None and comp_spec.role == ComponentRole.MOE_EXPERTS
                )
                if _is_3d_gated_experts_module(child_mod) and (
                    is_annotated_experts or comp_spec is None
                ):
                    replacements.append((parent, child_name, child_mod))
        for parent, child_name, child_mod in replacements:
            sharded = ShardedGrouped3dExperts.from_experts_module(
                child_mod,
                ep_group=local_group,
                backend=self.backend,
                device=device,
            )
            setattr(parent, child_name, sharded)
            _install_shared_branch_ep_overlap(parent)
