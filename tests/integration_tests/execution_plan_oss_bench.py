# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Real open-source model H200 benchmark comparing execution_plan vs PyTorch baselines.

Models (exact published open-source parameter specifications):
  - ouro_1_4b:      Ouro-1.4B (R=4, 24L x 4 = 96 eff, d=2048, ffn=5504, V=49152, tied)
  - ouro_2_6b:      Ouro-2.6B (R=4, 48L x 4 = 192 eff, d=2048, ffn=5504, V=49152, tied)
  - huginn_3_5b_r4: Huginn-0125 3.5B (2 + 4x4 + 2 = 20 eff, d=5280, ffn=17920, 55H, V=65536, tied)
  - huginn_3_5b_r8: Huginn-0125 3.5B (2 + 4x8 + 2 = 36 eff, d=5280, ffn=17920, 55H, V=65536, tied)
  - qwen3_8b:       Qwen3-8B (36L dense, d=4096, ffn=12288, 32H/8KV, V=151936)

Fairness invariants applied identically to EVERY method:
  - Production FP32 master-weight AdamW optimizer (BF16 params + FP32 master/m/v),
  - Exact subgroup-matched 256 MiB bucketed ring AllReduce (`BucketedGradSync`) for
    replicated/shared weights across ranks (zero persistent full-model flat buffer),
  - Optional Torch Profiler trace dump on the final measured step.
"""

import argparse
import copy
import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.pipelining import PipelineStage
from torch.distributed.pipelining.schedules import (
    Schedule1F1B,
    ScheduleDualPipeV,
    ScheduleInterleaved1F1B,
    ScheduleZBVZeroBubble,
)
from torch.utils.checkpoint import checkpoint

from torchtitan.distributed.execution_plan import (
    BucketedGradSync,
    CalibrationConfig,
    ExecutionPlanner,
    ExecutionPlannerConfig,
    ExecutionRuntime,
    HybridTransport,
    LifecycleConfig,
    SearchEngineConfig,
    materialize_plan_model,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    vocab_size: int
    dim: int
    pre_layers: int
    core_layers: int
    post_layers: int
    loops: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_dim: int
    tie_embeddings: bool = True


SPECS: dict[str, ModelSpec] = {
    "ouro_1_4b": ModelSpec(
        name="ouro_1_4b",
        vocab_size=49152,
        dim=2048,
        pre_layers=0,
        core_layers=24,
        post_layers=0,
        loops=4,
        n_heads=16,
        n_kv_heads=16,
        head_dim=128,
        hidden_dim=5504,
        tie_embeddings=True,
    ),
    "ouro_2_6b": ModelSpec(
        name="ouro_2_6b",
        vocab_size=49152,
        dim=2048,
        pre_layers=0,
        core_layers=48,
        post_layers=0,
        loops=4,
        n_heads=16,
        n_kv_heads=16,
        head_dim=128,
        hidden_dim=5504,
        tie_embeddings=True,
    ),
    "huginn_3_5b_r4": ModelSpec(
        name="huginn_3_5b_r4",
        vocab_size=65536,
        dim=5280,
        pre_layers=2,
        core_layers=4,
        post_layers=2,
        loops=4,
        n_heads=55,
        n_kv_heads=55,
        head_dim=96,
        hidden_dim=17920,
        tie_embeddings=True,
    ),
    "huginn_3_5b_r8": ModelSpec(
        name="huginn_3_5b_r8",
        vocab_size=65536,
        dim=5280,
        pre_layers=2,
        core_layers=4,
        post_layers=2,
        loops=8,
        n_heads=55,
        n_kv_heads=55,
        head_dim=96,
        hidden_dim=17920,
        tie_embeddings=True,
    ),
    "qwen3_8b": ModelSpec(
        name="qwen3_8b",
        vocab_size=151936,
        dim=4096,
        pre_layers=0,
        core_layers=36,
        post_layers=0,
        loops=1,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        hidden_dim=12288,
        tie_embeddings=False,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class DecoderBlock(nn.Module):
    _is_atomic_exec_unit = True

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.n_heads = spec.n_heads
        self.n_kv_heads = spec.n_kv_heads
        self.head_dim = spec.head_dim
        self.norm1 = RMSNorm(spec.dim)
        self.wq = nn.Linear(spec.dim, spec.n_heads * spec.head_dim, bias=False)
        self.wk = nn.Linear(spec.dim, spec.n_kv_heads * spec.head_dim, bias=False)
        self.wv = nn.Linear(spec.dim, spec.n_kv_heads * spec.head_dim, bias=False)
        self.wo = nn.Linear(spec.n_heads * spec.head_dim, spec.dim, bias=False)
        self.norm2 = RMSNorm(spec.dim)
        self.w1 = nn.Linear(spec.dim, spec.hidden_dim, bias=False)
        self.w3 = nn.Linear(spec.dim, spec.hidden_dim, bias=False)
        self.w2 = nn.Linear(spec.hidden_dim, spec.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=(self.n_kv_heads != self.n_heads)
        )
        x = x + self.wo(attn.transpose(1, 2).contiguous().view(bsz, seqlen, -1))
        h2 = self.norm2(x)
        return x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))


class TokenEmbedUnit(nn.Module):
    _is_atomic_exec_unit = True

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.embed = nn.Embedding(spec.vocab_size, spec.dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embed(tokens)


class LMHeadUnit(nn.Module):
    _is_atomic_exec_unit = True

    def __init__(self, spec: ModelSpec, tied_weight: nn.Parameter | None) -> None:
        super().__init__()
        self.norm = RMSNorm(spec.dim)
        self.head = nn.Linear(spec.dim, spec.vocab_size, bias=False)
        if tied_weight is not None:
            self.head.weight = tied_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(x))


class UnifiedLM(nn.Module):
    def __init__(self, spec: ModelSpec, *, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.spec = spec
        self.use_checkpoint = use_checkpoint
        self.embed = TokenEmbedUnit(spec)
        self.pre = nn.ModuleList([DecoderBlock(spec) for _ in range(spec.pre_layers)])
        self.core = nn.ModuleList([DecoderBlock(spec) for _ in range(spec.core_layers)])
        self.post = nn.ModuleList([DecoderBlock(spec) for _ in range(spec.post_layers)])
        tied = self.embed.embed.weight if spec.tie_embeddings else None
        self.lm_head = LMHeadUnit(spec, tied)

    def _run_block(self, blk: nn.Module, h: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint:
            return checkpoint(blk, h, use_reentrant=False)
        return blk(h)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.embed(tokens)
        for blk in self.pre:
            h = self._run_block(blk, h)
        for _ in range(self.spec.loops):
            for blk in self.core:
                h = self._run_block(blk, h)
        for blk in self.post:
            h = self._run_block(blk, h)
        return self.lm_head(h)


class FP32MasterAdamW:
    """Production BF16-param + FP32-master/m/v fused AdamW optimizer."""

    def __init__(self, params: list[nn.Parameter], lr: float = 1e-4) -> None:
        unique: list[nn.Parameter] = []
        seen: set[int] = set()
        for p in params:
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                unique.append(p)
        self.bf16_params = unique
        self.master_params = [
            p.detach().float().clone().requires_grad_(True) for p in unique
        ]
        self.opt = (
            torch.optim.AdamW(self.master_params, lr=lr, fused=True)
            if self.master_params
            else None
        )

    def zero_grad(self) -> None:
        for p in self.bf16_params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        if self.opt is None:
            return
        for bp, mp in zip(self.bf16_params, self.master_params):
            if bp.grad is not None:
                mp.grad = bp.grad.float()
        self.opt.step()
        for bp, mp in zip(self.bf16_params, self.master_params):
            bp.copy_(mp)
        self.opt.zero_grad(set_to_none=True)


class SubgroupSharedGradSync:
    """Exact subgroup-matched 256 MiB bucketed AllReduce for replicated loop/tied weights."""

    def __init__(
        self,
        *,
        device: torch.device,
        rank: int,
        key_to_ranks: dict[str, tuple[int, ...]],
        local_key_to_copies: dict[str, list[list[nn.Parameter]]],
        bucket_mb: int = 256,
    ) -> None:
        self.rank = rank
        self.local_key_to_copies = local_key_to_copies
        self._group_syncs: list[tuple[BucketedGradSync, list[str]]] = []

        # Create process groups in deterministic global order across all ranks.
        ranks_to_keys: dict[tuple[int, ...], list[str]] = {}
        for key in sorted(key_to_ranks.keys()):
            r_tuple = key_to_ranks[key]
            if len(r_tuple) > 1:
                ranks_to_keys.setdefault(r_tuple, []).append(key)

        for r_tuple in sorted(ranks_to_keys.keys()):
            sub_pg = dist.new_group(ranks=list(r_tuple))
            if rank in r_tuple:
                self._group_syncs.append(
                    (BucketedGradSync(device, sub_pg, bucket_mb=bucket_mb), ranks_to_keys[r_tuple])
                )

    @torch.no_grad()
    def sync(self) -> None:
        # 1. Local reduction across multiple copies of the same logical layer on this rank.
        for copies in self.local_key_to_copies.values():
            if len(copies) <= 1:
                continue
            lead = copies[0]
            for other in copies[1:]:
                for p0, pj in zip(lead, other):
                    if pj.grad is not None:
                        if p0.grad is None:
                            p0.grad = pj.grad.clone()
                        else:
                            p0.grad.add_(pj.grad)

        # 2. Cross-rank 256 MiB bucketed AllReduce per exact participating rank subgroup.
        for syncer, keys in self._group_syncs:
            params: list[nn.Parameter] = []
            for key in keys:
                params.extend(self.local_key_to_copies[key][0])
            syncer.sync_parameters(params)

        # 3. Broadcast reduced gradient back to any additional local copies on this rank.
        for copies in self.local_key_to_copies.values():
            if len(copies) <= 1:
                continue
            lead = copies[0]
            for other in copies[1:]:
                for p0, pj in zip(lead, other):
                    if p0.grad is not None:
                        if pj.grad is None:
                            pj.grad = p0.grad.clone()
                        else:
                            pj.grad.copy_(p0.grad)


def _ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))


class _CompositeOptimizer:
    """Combines FSDP2 FP32-sharded AdamW with FP32MasterAdamW for any unsharded BF16 params."""

    def __init__(self, opts: list[Any]) -> None:
        self.opts = opts

    def zero_grad(self) -> None:
        for opt in self.opts:
            if isinstance(opt, FP32MasterAdamW):
                opt.zero_grad()
            else:
                opt.zero_grad(set_to_none=True)

    def step(self) -> None:
        for opt in self.opts:
            opt.step()


def _materialize_meta_model(mod: nn.Module, device: torch.device, dtype: torch.dtype | None) -> None:
    mod.to_empty(device=device)
    if dtype is not None:
        mod.to(dtype=dtype)
    with torch.no_grad():
        for p in mod.parameters():
            if p.is_floating_point():
                p.normal_(0.0, 0.02)
            else:
                p.zero_()
    mod.train()


class _StageChunk(nn.Module):
    def __init__(self, mods: list[nn.Module]) -> None:
        super().__init__()
        self.mods = nn.ModuleList(mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.mods:
            x = m(x)
        return x


def run_pytorch_ddp_baseline(
    spec: ModelSpec,
    *,
    seq_len: int,
    num_mbs: int,
    warmup: int,
    iters: int,
    device: torch.device,
    rank: int,
    world_size: int,
    trace_dir: Path | None,
) -> dict[str, Any]:
    """Run clean DP=P baseline with FP32 master AdamW + 256 MiB bucketed AllReduce."""
    if num_mbs % world_size != 0:
        return {"method": "pt_ddp", "status": "mbs_not_divisible"}
    with torch.device("meta"):
        model = UnifiedLM(spec)
    _materialize_meta_model(model, device, torch.bfloat16)

    pg = dist.group.WORLD
    assert pg is not None
    syncer = BucketedGradSync(device, pg, bucket_mb=256)
    params = list(model.parameters())
    opt = FP32MasterAdamW(params)

    local_mbs = num_mbs // world_size
    tokens = [torch.randint(0, spec.vocab_size, (1, seq_len), device=device) for _ in range(local_mbs)]
    targets = [torch.randint(0, spec.vocab_size, (1, seq_len), device=device) for _ in range(local_mbs)]

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    step_times_ms: list[float] = []

    for it in range(warmup + iters):
        opt.zero_grad() if isinstance(opt, FP32MasterAdamW) else opt.zero_grad(set_to_none=True)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        use_prof = trace_dir is not None and it == warmup + iters - 1
        if use_prof:
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            prof.__enter__()
        e0.record()
        for mb in range(local_mbs):
            loss = _ce_loss(model(tokens[mb]), targets[mb]) / num_mbs
            loss.backward()
        syncer.sync_parameters(params)
        opt.step()
        e1.record()
        if use_prof:
            prof.__exit__(None, None, None)
            trace_dir.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(
                str(trace_dir / f"{spec.name}_s{seq_len}_pt_ddp_r{rank}.json.gz")
            )
        torch.cuda.synchronize(device)
        if it >= warmup:
            step_times_ms.append(e0.elapsed_time(e1))

    peak_gib = torch.cuda.max_memory_allocated(device) / (1 << 30)
    peak_t = torch.tensor([peak_gib], device=device)
    dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
    med_ms = sorted(step_times_ms)[len(step_times_ms) // 2]
    tok_s = (num_mbs * seq_len) / (med_ms / 1000.0)
    return {
        "method": "pt_ddp",
        "status": "ok",
        "step_ms": round(med_ms, 2),
        "tok_s": round(tok_s, 1),
        "max_peak_gib": round(peak_t.item(), 2),
    }


def run_pytorch_fsdp2_baseline(
    spec: ModelSpec,
    *,
    recompute: bool,
    seq_len: int,
    num_mbs: int,
    warmup: int,
    iters: int,
    device: torch.device,
    rank: int,
    world_size: int,
    trace_dir: Path | None,
) -> dict[str, Any]:
    """Run official PyTorch 2.14 FSDP2 (`fully_shard`) with optional full block checkpointing."""
    method = "pt_fsdp2_recompute" if recompute else "pt_fsdp2"
    if num_mbs % world_size != 0:
        return {"method": method, "status": "mbs_not_divisible"}

    with torch.device("meta"):
        model = UnifiedLM(spec, use_checkpoint=recompute)

    mesh = init_device_mesh("cuda", (world_size,))
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
    )
    for blk in (*model.pre, *model.core, *model.post):
        fully_shard(blk, mesh=mesh, mp_policy=mp_policy)
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)
    _materialize_meta_model(model, device, None)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4, fused=True
    )

    local_mbs = num_mbs // world_size
    tokens = [torch.randint(0, spec.vocab_size, (1, seq_len), device=device) for _ in range(local_mbs)]
    targets = [torch.randint(0, spec.vocab_size, (1, seq_len), device=device) for _ in range(local_mbs)]

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    step_times_ms: list[float] = []

    for it in range(warmup + iters):
        opt.zero_grad(set_to_none=True)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        use_prof = trace_dir is not None and it == warmup + iters - 1
        if use_prof:
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            prof.__enter__()
        e0.record()
        for mb in range(local_mbs):
            loss = _ce_loss(model(tokens[mb]), targets[mb]) / num_mbs
            loss.backward()
        opt.step()
        e1.record()
        if use_prof:
            prof.__exit__(None, None, None)
            trace_dir.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(
                str(trace_dir / f"{spec.name}_s{seq_len}_{method}_r{rank}.json.gz")
            )
        torch.cuda.synchronize(device)
        if it >= warmup:
            step_times_ms.append(e0.elapsed_time(e1))

    peak_gib = torch.cuda.max_memory_allocated(device) / (1 << 30)
    peak_t = torch.tensor([peak_gib], device=device)
    dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
    med_ms = sorted(step_times_ms)[len(step_times_ms) // 2]
    tok_s = (num_mbs * seq_len) / (med_ms / 1000.0)
    return {
        "method": method,
        "status": "ok",
        "step_ms": round(med_ms, 2),
        "tok_s": round(tok_s, 1),
        "max_peak_gib": round(peak_t.item(), 2),
    }


def run_pytorch_pp_baseline(
    spec: ModelSpec,
    schedule_name: str,
    *,
    seq_len: int,
    num_mbs: int,
    warmup: int,
    iters: int,
    device: torch.device,
    rank: int,
    world_size: int,
    trace_dir: Path | None,
) -> dict[str, Any]:
    """Run official PyTorch 2.14 pipelining schedule with exact subgroup 256 MiB bucketed sync."""
    with torch.device("meta"):
        full = UnifiedLM(spec)

    seq_items: list[tuple[str, nn.Module]] = [("embed", full.embed)]
    for i, blk in enumerate(full.pre):
        seq_items.append((f"pre.{i}", blk))
    for _ in range(spec.loops):
        for i, blk in enumerate(full.core):
            seq_items.append((f"core.{i}", blk))
    for i, blk in enumerate(full.post):
        seq_items.append((f"post.{i}", blk))
    seq_items.append(("lm_head", full.lm_head))

    total_units = len(seq_items)
    is_two_chunk = schedule_name in ("pt_interleaved", "pt_dualpipev", "pt_zbv")
    num_stages = world_size * 2 if is_two_chunk else world_size
    if total_units < num_stages:
        return {"method": schedule_name, "status": "unsupported_stages"}

    bounds = [round(i * total_units / num_stages) for i in range(num_stages + 1)]

    def stages_for_rank(r: int) -> list[int]:
        if schedule_name in ("pt_dualpipev", "pt_zbv"):
            return [r, 2 * world_size - 1 - r]
        if schedule_name == "pt_interleaved":
            return [r, r + world_size]
        return [r]

    # Globally compute which ranks own copies of each logical parameter key.
    key_to_rank_set: dict[str, set[int]] = {}
    for r in range(world_size):
        for sid in stages_for_rank(r):
            for key, _m in seq_items[bounds[sid] : bounds[sid + 1]]:
                if key == "embed" and spec.tie_embeddings:
                    key_to_rank_set.setdefault("tied_emb", set()).add(r)
                elif key == "lm_head" and spec.tie_embeddings:
                    key_to_rank_set.setdefault("tied_emb", set()).add(r)
                elif key.startswith("core.") and spec.loops > 1:
                    key_to_rank_set.setdefault(key, set()).add(r)
    key_to_ranks = {k: tuple(sorted(v)) for k, v in key_to_rank_set.items()}

    stage_ids = stages_for_rank(rank)
    local_stages: list[PipelineStage] = []
    local_params: list[nn.Parameter] = []
    local_key_to_copies: dict[str, list[list[nn.Parameter]]] = {}

    for sid in stage_ids:
        sub_mods: list[nn.Module] = []
        sub_keys: list[str] = []
        for key, mod in seq_items[bounds[sid] : bounds[sid + 1]]:
            sub_mods.append(copy.deepcopy(mod))
            sub_keys.append(key)
        chunk = _StageChunk(sub_mods)
        _materialize_meta_model(chunk, device, torch.bfloat16)
        local_stages.append(PipelineStage(chunk, sid, num_stages, device))
        local_params.extend(list(chunk.parameters()))

        for key, m in zip(sub_keys, chunk.mods):
            if key == "embed" and spec.tie_embeddings:
                local_key_to_copies.setdefault("tied_emb", []).append([m.embed.weight])
            elif key == "lm_head" and spec.tie_embeddings:
                local_key_to_copies.setdefault("tied_emb", []).append([m.head.weight])
            elif key.startswith("core.") and spec.loops > 1:
                local_key_to_copies.setdefault(key, []).append(list(m.parameters()))

    loss_fn = lambda out, tgt: _ce_loss(out, tgt) / num_mbs
    if schedule_name == "pt_1f1b":
        sched = Schedule1F1B(local_stages[0], n_microbatches=num_mbs, loss_fn=loss_fn)
    elif schedule_name == "pt_interleaved":
        sched = ScheduleInterleaved1F1B(local_stages, n_microbatches=num_mbs, loss_fn=loss_fn)
    elif schedule_name == "pt_dualpipev":
        sched = ScheduleDualPipeV(local_stages, n_microbatches=num_mbs, loss_fn=loss_fn)
    elif schedule_name == "pt_zbv":
        sched = ScheduleZBVZeroBubble(local_stages, n_microbatches=num_mbs, loss_fn=loss_fn)
    else:
        raise ValueError(f"Unknown baseline schedule: {schedule_name}")

    shared_sync = SubgroupSharedGradSync(
        device=device,
        rank=rank,
        key_to_ranks=key_to_ranks,
        local_key_to_copies=local_key_to_copies,
        bucket_mb=256,
    )
    opt = FP32MasterAdamW(local_params)

    tokens = torch.randint(0, spec.vocab_size, (num_mbs, seq_len), device=device)
    targets = torch.randint(0, spec.vocab_size, (num_mbs, seq_len), device=device)
    has_first = 0 in stage_ids
    has_last = (num_stages - 1) in stage_ids

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    step_times_ms: list[float] = []

    for it in range(warmup + iters):
        opt.zero_grad() if isinstance(opt, FP32MasterAdamW) else opt.zero_grad(set_to_none=True)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        use_prof = trace_dir is not None and it == warmup + iters - 1
        if use_prof:
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            prof.__enter__()
        e0.record()
        if has_first and has_last:
            sched.step(tokens, target=targets)
        elif has_first:
            sched.step(tokens)
        elif has_last:
            sched.step(target=targets)
        else:
            sched.step()
        shared_sync.sync()
        opt.step()
        e1.record()
        if use_prof:
            prof.__exit__(None, None, None)
            trace_dir.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(
                str(trace_dir / f"{spec.name}_s{seq_len}_{schedule_name}_r{rank}.json.gz")
            )
        torch.cuda.synchronize(device)
        if it >= warmup:
            step_times_ms.append(e0.elapsed_time(e1))

    peak_gib = torch.cuda.max_memory_allocated(device) / (1 << 30)
    peak_t = torch.tensor([peak_gib], device=device)
    dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
    med_ms = sorted(step_times_ms)[len(step_times_ms) // 2]
    tok_s = (num_mbs * seq_len) / (med_ms / 1000.0)
    return {
        "method": schedule_name,
        "status": "ok",
        "step_ms": round(med_ms, 2),
        "tok_s": round(tok_s, 1),
        "max_peak_gib": round(peak_t.item(), 2),
    }


def run_execution_plan(
    spec: ModelSpec,
    *,
    seq_len: int,
    num_mbs: int,
    warmup: int,
    iters: int,
    device: torch.device,
    rank: int,
    world_size: int,
    trace_dir: Path | None,
) -> dict[str, Any]:
    """Run our unified execution_plan compiler + pruned runtime with FP32 master AdamW."""
    with torch.device("meta"):
        model = UnifiedLM(spec)
    # Capture and profile in exact BF16 training precision so latency & SavedCtx bytes match live runs.
    model.to(dtype=torch.bfloat16)
    sample_tokens = torch.empty((1, seq_len), dtype=torch.long, device="meta")

    cfg = ExecutionPlannerConfig(
        mode="auto",
        calibration=CalibrationConfig(
            num_warmup_iters=2,
            num_profile_samples=5,
            enable_contention_fingerprint=True,
            enable_cluster_micro_probe=False,
        ),
        lifecycle=LifecycleConfig(enable_bw_split=True, comm_bucket_mb=256),
        search=SearchEngineConfig(
            num_iterations=12,
            beam_width=16,
            tier2_pool_size=32,
            tier2_mc_trials=24,
            top_k=4,
        ),
    )

    planner = ExecutionPlanner(cfg)
    loss_fn = lambda y, t: _ce_loss(y, t) / num_mbs
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    captured, graph, hw, compiled_plan = planner.compile(
        model=model,
        sample_args=(sample_tokens,),
        num_microbatches=num_mbs,
        device=device,
        loss_fn=loss_fn,
    )
    t1.record()
    torch.cuda.synchronize(device)
    compile_s = t0.elapsed_time(t1) / 1000.0

    pg = dist.group.WORLD
    assert pg is not None
    gloo_group = dist.new_group(backend="gloo") if world_size > 1 else None
    meta_template = copy.deepcopy(model)
    mb_inputs = [
        torch.randint(0, spec.vocab_size, (1, seq_len), device=device) for _ in range(num_mbs)
    ]
    mb_targets = [
        torch.randint(0, spec.vocab_size, (1, seq_len), device=device) for _ in range(num_mbs)
    ]

    runtime: ExecutionRuntime | None = None
    opt: Any = None
    fsdp_fqns: list[str] = []
    oom_retries_used = 0
    max_retries = cfg.lifecycle.max_oom_retries

    for attempt in range(max_retries + 1):
        cand_model = copy.deepcopy(meta_template)
        _, cand_fsdp_fqns, fsdp_param_ids = materialize_plan_model(
            cand_model,
            captured,
            graph,
            compiled_plan,
            rank=rank,
            world_size=world_size,
            device=device,
        )
        mat_oom = False
        try:
            _materialize_meta_model(cand_model, device, None if cand_fsdp_fqns else torch.bfloat16)
            if cand_fsdp_fqns:
                fsdp_params = [
                    p for p in cand_model.parameters() if p.requires_grad and id(p) in fsdp_param_ids
                ]
                other_params = [
                    p for p in cand_model.parameters() if p.requires_grad and id(p) not in fsdp_param_ids
                ]
                opts: list[Any] = []
                if fsdp_params:
                    opts.append(torch.optim.AdamW(fsdp_params, lr=1e-4, fused=True))
                if other_params:
                    opts.append(FP32MasterAdamW(other_params))
                cand_opt: Any = _CompositeOptimizer(opts)
            else:
                cand_opt = FP32MasterAdamW(list(cand_model.parameters()))
            # Eagerly materialize lazy AdamW m/v states before the 1-step OOM gate so the
            # gate tests true steady-state HBM peak (params + m/v + grads + activations + loss).
            for p in cand_model.parameters():
                if p.requires_grad:
                    p.grad = torch.zeros_like(p)
            cand_opt.step()
            cand_opt.zero_grad()
        except torch.OutOfMemoryError:
            mat_oom = True
            cand_opt = None

        oom_ranks: list[int] = []
        if world_size > 1:
            mat_box: list[bool | None] = [None] * world_size
            dist.all_gather_object(mat_box, mat_oom, group=gloo_group)
            oom_ranks = [r for r, flag in enumerate(mat_box) if flag]
        elif mat_oom:
            oom_ranks = [0]

        if not oom_ranks:
            transport = HybridTransport(device, pg, cfg.transport, comm_bucket_mb=256)
            cand_rt = ExecutionRuntime(
                model=cand_model,
                captured=captured,
                task_graph=graph,
                compiled_plan=compiled_plan,
                transport=transport,
                loss_fn=loss_fn,
                device=device,
                rank=rank,
            )
            oom_ranks = cand_rt.probe_step_with_oom_gate(
                mb_inputs,
                mb_targets,
                gloo_group=gloo_group,
                post_step_fn=cand_opt.step,
            )
            if not oom_ranks:
                cand_opt.zero_grad()
                model = cand_model
                runtime = cand_rt
                opt = cand_opt
                fsdp_fqns = cand_fsdp_fqns
                oom_retries_used = attempt
                break
            cand_rt.close()

        del cand_model, cand_opt
        gc.collect()
        torch.cuda.empty_cache()
        if attempt >= max_retries:
            raise torch.OutOfMemoryError(
                f"ExecutionPlan OOM on ranks {oom_ranks} after {max_retries} backoff retries."
            )
        compiled_plan = planner.replan_after_oom(
            task_graph=graph,
            hw=hw,
            previous_plan=compiled_plan,
            oom_ranks=oom_ranks,
            attempt=attempt + 1,
            group=pg,
        )

    assert runtime is not None and opt is not None

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    step_times_ms: list[float] = []

    for it in range(warmup + iters):
        opt.zero_grad()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        use_prof = trace_dir is not None and it == warmup + iters - 1
        if use_prof:
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            prof.__enter__()
        e0.record()
        runtime.step(mb_inputs, mb_targets, enable_grad=True)
        opt.step()
        e1.record()
        if use_prof:
            prof.__exit__(None, None, None)
            trace_dir.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(
                str(trace_dir / f"{spec.name}_s{seq_len}_execution_plan_r{rank}.json.gz")
            )
        torch.cuda.synchronize(device)
        if it >= warmup:
            step_times_ms.append(e0.elapsed_time(e1))

    peak_gib = torch.cuda.max_memory_allocated(device) / (1 << 30)
    peak_t = torch.tensor([peak_gib], device=device)
    dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
    runtime.close()
    med_ms = sorted(step_times_ms)[len(step_times_ms) // 2]
    tok_s = (num_mbs * seq_len) / (med_ms / 1000.0)

    # Summarize compiled AutogradCtx ValuePolicies for transparent diagnostics.
    n_keep = 0
    n_recomp = 0
    n_host = 0
    for val in graph.values:
        if val.kind != "AutogradCtx":
            continue
        pol = compiled_plan["plan"]["value_policies"][val.id]
        if pol == "Keep":
            n_keep += 1
        elif pol == "Recompute":
            n_recomp += 1
        elif isinstance(pol, dict) and "HostOffload" in pol:
            n_host += 1

    return {
        "method": "execution_plan",
        "winner_seed": compiled_plan["plan"]["seed_name"],
        "fsdp_states": len(fsdp_fqns),
        "ctx_keep": n_keep,
        "ctx_recompute": n_recomp,
        "ctx_host_offload": n_host,
        "oom_retries": oom_retries_used,
        "compile_s": round(compile_s, 2),
        "status": "ok",
        "step_ms": round(med_ms, 2),
        "tok_s": round(tok_s, 1),
        "max_peak_gib": round(peak_t.item(), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(SPECS.keys()), required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "execution_plan",
            "pt_ddp",
            "pt_fsdp2",
            "pt_fsdp2_recompute",
            "pt_1f1b",
            "pt_interleaved",
            "pt_dualpipev",
            "pt_zbv",
        ],
    )
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--num-mbs", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--trace-dir", type=str, default=None)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    spec = SPECS[args.model]
    trace_dir = Path(args.trace_dir) if args.trace_dir else None

    for method in args.methods:
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
        try:
            if method == "execution_plan":
                res = run_execution_plan(
                    spec,
                    seq_len=args.seq_len,
                    num_mbs=args.num_mbs,
                    warmup=args.warmup,
                    iters=args.iters,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    trace_dir=trace_dir,
                )
            elif method == "pt_ddp":
                res = run_pytorch_ddp_baseline(
                    spec,
                    seq_len=args.seq_len,
                    num_mbs=args.num_mbs,
                    warmup=args.warmup,
                    iters=args.iters,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    trace_dir=trace_dir,
                )
            elif method in ("pt_fsdp2", "pt_fsdp2_recompute"):
                res = run_pytorch_fsdp2_baseline(
                    spec,
                    recompute=(method == "pt_fsdp2_recompute"),
                    seq_len=args.seq_len,
                    num_mbs=args.num_mbs,
                    warmup=args.warmup,
                    iters=args.iters,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    trace_dir=trace_dir,
                )
            else:
                res = run_pytorch_pp_baseline(
                    spec,
                    method,
                    seq_len=args.seq_len,
                    num_mbs=args.num_mbs,
                    warmup=args.warmup,
                    iters=args.iters,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    trace_dir=trace_dir,
                )
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            res = {"method": method, "status": "OOM"}
        if rank == 0:
            print(f"[BENCH P={world_size} {spec.name} S={args.seq_len}] {json.dumps(res)}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
