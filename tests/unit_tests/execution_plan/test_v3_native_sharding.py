# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-rank Gloo numerical parity and OOP runtime unit tests for V3 native sharding.

Purpose and Design Rationale
----------------------------
Proves exact numerical equivalence (loss, every individual parameter gradient within
``atol=1e-5``, and updated weights after ``AdamW.step()`` across multiple steps) between
our native timeline-driven ``ShardedParameterEngine`` (zero PyTorch FSDP2 dependency) and
a single-rank eager reference across all five core distributed modes on 4 CPU Gloo ranks:

1. 4-rank ZeRO-3 (``reshard_after_forward=True``, ``defer_grad_sync=False``, ``M=2``).
2. 4-rank ZeRO-2 + ``no_sync`` (``reshard_after_forward=False``, ``defer_grad_sync=True``, ``M=3``).
3. 4-rank 2D HSDP (``dp_replicate=2``, ``dp_shard=2``, ``M=2``).
4. 4-rank ZeRO-3 + Zero-Bubble ``SplitBlockRunner`` (``F`` / ``B_x`` / ``B_w`` split, ``M=2``).
5. Exact ``gather_full_state_dict`` / ``load_full_state_dict`` checkpoint roundtrip.

Also unit-tests the extracted runtime OOP modules: ``DirectionalP2pChannels`` and
``P2pTransferManager`` (multi-rank Gloo send/recv, bool conversion, grad aliases),
``ValueLivenessTracker``, and ``RuntimeDriftMonitor``.

Public API Overview
-------------------
- ``test_v3_native_sharding_zero3_parity``
- ``test_v3_native_sharding_zero2_nosync_parity``
- ``test_v3_native_sharding_hsdp_2d_parity``
- ``test_v3_native_sharding_zero3_zero_bubble_split_bw_parity``
- ``test_v3_native_sharding_state_dict_roundtrip``
- ``test_p2p_transfer_manager_multirank``
- ``test_value_liveness_tracker``
- ``test_runtime_drift_monitor``
"""

from dataclasses import dataclass
import os
import socket
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.distributed.execution_plan.compiler.aot_blocks import SplitBlockRunner
from torchtitan.distributed.execution_plan.runtime.drift import RuntimeDriftMonitor
from torchtitan.distributed.execution_plan.runtime.liveness import ValueLivenessTracker
from torchtitan.distributed.execution_plan.runtime.p2p import (
    DirectionalP2pChannels,
    P2pTransferManager,
)
from torchtitan.distributed.execution_plan.runtime.sharding import (
    ParameterShardGroup,
    ShardedParameterEngine,
)

_ATOL = 1e-5
_RTOL = 1e-5
_LR = 1e-2
_WD = 1e-2


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _init_gloo(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


class _ResidualMlpBlock(nn.Module):
    """Non-trivial residual MLP block with odd hidden size to test shard padding."""

    def __init__(self, dim: int = 17, hidden: int = 23) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.fc2(F.silu(self.fc1(h)))


class _MixedDtypeBlock(nn.Module):
    """Block mixing float32 primary weights with a float64 minority scale parameter."""

    def __init__(self, dim: int = 17, hidden: int = 23) -> None:
        super().__init__()
        self.mlp = _ResidualMlpBlock(dim=dim, hidden=hidden)
        self.fp64_scale = nn.Parameter(torch.ones(dim, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp(x)
        return h * self.fp64_scale.to(h.dtype)


class _StackedNet(nn.Module):
    """Multi-layer stack supporting layer-wise timeline execution."""

    def __init__(
        self,
        num_layers: int = 3,
        dim: int = 17,
        hidden: int = 23,
        mixed_dtype: bool = False,
    ) -> None:
        super().__init__()
        if mixed_dtype:
            self.blocks = nn.ModuleList(
                [_MixedDtypeBlock(dim=dim, hidden=hidden) for _ in range(num_layers)]
            )
        else:
            self.blocks = nn.ModuleList(
                [_ResidualMlpBlock(dim=dim, hidden=hidden) for _ in range(num_layers)]
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for block in self.blocks:
            h = block(h)
        return h


def _make_deterministic_batches(
    *,
    num_steps: int,
    world_size: int,
    num_microbatches: int,
    batch_size: int,
    dim: int,
    seed: int = 1234,
) -> list[list[list[tuple[torch.Tensor, torch.Tensor]]]]:
    """Generate identical deterministic ``[step][rank][mb] = (x, target)`` batches on all ranks."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    steps: list[list[list[tuple[torch.Tensor, torch.Tensor]]]] = []
    for _ in range(num_steps):
        per_rank: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        for _ in range(world_size):
            per_mb: list[tuple[torch.Tensor, torch.Tensor]] = []
            for _ in range(num_microbatches):
                x = torch.randn(batch_size, dim, generator=gen, dtype=torch.float32)
                target = torch.randn(batch_size, dim, generator=gen, dtype=torch.float32)
                per_mb.append((x, target))
            per_rank.append(per_mb)
        steps.append(per_rank)
    return steps


def _build_identical_model(
    *,
    num_layers: int = 3,
    dim: int = 17,
    hidden: int = 23,
    mixed_dtype: bool = False,
    seed: int = 42,
) -> _StackedNet:
    torch.manual_seed(seed)
    return _StackedNet(
        num_layers=num_layers,
        dim=dim,
        hidden=hidden,
        mixed_dtype=mixed_dtype,
    )


def _gather_engine_grads(engine: ShardedParameterEngine) -> dict[str, torch.Tensor]:
    """Collectively gather every logical parameter gradient from ``local_shard.grad``."""
    grads: dict[str, torch.Tensor] = {}
    for sid in sorted(engine.groups_by_state):
        for group in engine.groups_by_state[sid]:
            assert group.local_shard.grad is not None, (
                f"Expected non-None local_shard.grad for state {sid}."
            )
            if group.shard_size == 1:
                full_grad = group.local_shard.grad.detach()
            else:
                assert group.shard_group is not None
                full_grad = torch.empty(
                    group.padded_numel,
                    dtype=group.dtype,
                    device=group.device,
                )
                dist.all_gather_into_tensor(
                    full_grad,
                    group.local_shard.grad.detach().contiguous(),
                    group=group.shard_group,
                )
            for s in group.slices:
                grads[s.fqn] = full_grad[s.offset : s.offset + s.numel].view(s.shape).clone()
    return grads


def _run_eager_reference_step(
    ref_model: _StackedNet,
    ref_opt: torch.optim.Optimizer,
    step_batches: list[list[tuple[torch.Tensor, torch.Tensor]]],
) -> tuple[float, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Run one exact single-rank reference step over all ``world_size * M`` microbatches."""
    ref_opt.zero_grad()
    world_size = len(step_batches)
    num_mbs = len(step_batches[0])
    total_mbs = float(world_size * num_mbs)
    loss_acc = 0.0
    for rank_mbs in step_batches:
        for x, target in rank_mbs:
            out = ref_model(x)
            loss = F.mse_loss(out, target) / total_mbs
            loss.backward()
            loss_acc += float(loss.item())

    ref_grads = {
        name: param.grad.detach().clone()
        for name, param in ref_model.named_parameters()
        if param.grad is not None
    }
    ref_opt.step()
    ref_weights = {
        name: param.detach().clone()
        for name, param in ref_model.named_parameters()
    }
    return loss_acc, ref_grads, ref_weights


def _assert_all_params_resharded(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        assert param.numel() == 0, f"Expected resharded 0-element stub for {name}, got {param.shape}."


def _assert_numerical_parity(
    *,
    rank: int,
    step_idx: int,
    dist_loss: float,
    ref_loss: float,
    dist_grads: dict[str, torch.Tensor],
    ref_grads: dict[str, torch.Tensor],
    dist_weights: dict[str, torch.Tensor],
    ref_weights: dict[str, torch.Tensor],
) -> None:
    assert abs(dist_loss - ref_loss) <= _ATOL, (
        f"Rank {rank} step {step_idx} loss mismatch: dist={dist_loss} vs ref={ref_loss}"
    )
    assert set(dist_grads.keys()) == set(ref_grads.keys()), (
        f"Gradient key mismatch: {set(dist_grads.keys()) ^ set(ref_grads.keys())}"
    )
    for fqn, ref_g in ref_grads.items():
        got_g = dist_grads[fqn]
        assert torch.allclose(got_g, ref_g, atol=_ATOL, rtol=_RTOL), (
            f"Rank {rank} step {step_idx} grad mismatch for {fqn}: "
            f"max_diff={(got_g - ref_g).abs().max().item()}"
        )
    assert set(dist_weights.keys()) == set(ref_weights.keys())
    for fqn, ref_w in ref_weights.items():
        got_w = dist_weights[fqn]
        assert torch.allclose(got_w, ref_w, atol=_ATOL, rtol=_RTOL), (
            f"Rank {rank} step {step_idx} weight mismatch for {fqn}: "
            f"max_diff={(got_w - ref_w).abs().max().item()}"
        )


def _worker_standard_mode(
    rank: int,
    world_size: int,
    port: int,
    mode: str,
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        device = torch.device("cpu")
        if mode == "zero3":
            reshard_after_forward = True
            defer_grad_sync = False
            num_mbs = 2
            use_hsdp = False
            mixed_dtype = True
        elif mode == "zero2_nosync":
            reshard_after_forward = False
            defer_grad_sync = True
            num_mbs = 3
            use_hsdp = False
            mixed_dtype = False
        elif mode == "hsdp_2d":
            reshard_after_forward = True
            defer_grad_sync = False
            num_mbs = 2
            use_hsdp = True
            mixed_dtype = False
        else:
            raise ValueError(f"Unknown mode {mode!r}")

        num_steps = 2
        num_layers = 3
        dim = 17
        hidden = 23
        batches = _make_deterministic_batches(
            num_steps=num_steps,
            world_size=world_size,
            num_microbatches=num_mbs,
            batch_size=2,
            dim=dim,
        )

        ref_model = _build_identical_model(
            num_layers=num_layers,
            dim=dim,
            hidden=hidden,
            mixed_dtype=mixed_dtype,
        )
        ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=_LR, weight_decay=_WD)

        dist_model = _build_identical_model(
            num_layers=num_layers,
            dim=dim,
            hidden=hidden,
            mixed_dtype=mixed_dtype,
        )

        shard_group: dist.ProcessGroup
        dp_replicate_group: dist.ProcessGroup | None = None
        if use_hsdp:
            # 2D HSDP: dp_replicate=2, dp_shard=2 over 4 ranks:
            # shard groups: [0, 1], [2, 3]; replicate groups: [0, 2], [1, 3].
            sg0 = dist.new_group(ranks=[0, 1])
            sg1 = dist.new_group(ranks=[2, 3])
            rg0 = dist.new_group(ranks=[0, 2])
            rg1 = dist.new_group(ranks=[1, 3])
            shard_group = sg0 if rank in (0, 1) else sg1
            dp_replicate_group = rg0 if rank in (0, 2) else rg1
        else:
            shard_group = dist.group.WORLD

        engine = ShardedParameterEngine(device=device)
        for layer_idx, block in enumerate(dist_model.blocks):
            groups = ParameterShardGroup.from_module(
                state_id=layer_idx,
                module=block,
                device=device,
                stream_ctx=engine.stream_ctx,
                fqn_prefix=f"blocks.{layer_idx}",
                shard_group=shard_group,
                dp_replicate_group=dp_replicate_group,
                reshard_after_forward=reshard_after_forward,
                defer_grad_sync=defer_grad_sync,
            )
            if mixed_dtype:
                assert len(groups) == 2
            engine.register_state_groups(layer_idx, groups)

        _assert_all_params_resharded(dist_model)
        dist_opt = torch.optim.AdamW(engine.trainable_parameters(), lr=_LR, weight_decay=_WD)

        for step_idx in range(num_steps):
            ref_loss, ref_grads, ref_weights = _run_eager_reference_step(
                ref_model,
                ref_opt,
                batches[step_idx],
            )

            engine.zero_grad()
            local_loss_acc = 0.0
            rank_mbs = batches[step_idx][rank]

            # Forward + backward per microbatch (simulating timeline execution with lookahead prefetch).
            for mb_idx, (x, target) in enumerate(rank_mbs):
                is_last_mb = mb_idx == num_mbs - 1
                saved_inputs: list[torch.Tensor] = []
                saved_outputs: list[torch.Tensor] = []
                h = x
                engine.prefetch_state(0)
                for layer_idx, block in enumerate(dist_model.blocks):
                    if layer_idx + 1 < num_layers:
                        engine.prefetch_state(layer_idx + 1)
                    engine.ensure_state_unsharded(layer_idx)
                    h_leaf = h.detach().requires_grad_(True)
                    out = block(h_leaf)
                    saved_inputs.append(h_leaf)
                    saved_outputs.append(out)
                    h = out.detach()
                    engine.after_forward(layer_idx)
                    if reshard_after_forward:
                        _assert_all_params_resharded(block)

                loss_in = h.detach().requires_grad_(True)
                loss = F.mse_loss(loss_in, target) / float(num_mbs)
                local_loss_acc += float(loss.item())
                (grad_h,) = torch.autograd.grad(loss, (loss_in,))

                engine.prefetch_state(num_layers - 1)
                for layer_idx in reversed(range(num_layers)):
                    if layer_idx - 1 >= 0:
                        engine.prefetch_state(layer_idx - 1)
                    engine.ensure_state_unsharded(layer_idx)
                    torch.autograd.backward(saved_outputs[layer_idx], grad_tensors=grad_h)
                    grad_h = saved_inputs[layer_idx].grad
                    engine.after_backward(layer_idx, is_last_mb=is_last_mb)
                    if reshard_after_forward or is_last_mb:
                        _assert_all_params_resharded(dist_model.blocks[layer_idx])

            engine.finalize_step()
            _assert_all_params_resharded(dist_model)

            loss_tensor = torch.tensor([local_loss_acc], dtype=torch.float32)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            dist_loss = float(loss_tensor.item())
            dist_grads = _gather_engine_grads(engine)

            dist_opt.step()
            dist_weights = engine.gather_full_state_dict()

            _assert_numerical_parity(
                rank=rank,
                step_idx=step_idx,
                dist_loss=dist_loss,
                ref_loss=ref_loss,
                dist_grads=dist_grads,
                ref_grads=ref_grads,
                dist_weights=dist_weights,
                ref_weights=ref_weights,
            )
    finally:
        dist.destroy_process_group()


def _worker_zero_bubble_split_bw(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    """Mode 4: 4-rank ZeRO-3 + Zero-Bubble SplitBlockRunner (F / B_x / B_w split)."""
    _init_gloo(rank, world_size, port)
    try:
        device = torch.device("cpu")
        num_steps = 2
        num_layers = 3
        num_mbs = 2
        dim = 17
        hidden = 23

        batches = _make_deterministic_batches(
            num_steps=num_steps,
            world_size=world_size,
            num_microbatches=num_mbs,
            batch_size=2,
            dim=dim,
            seed=999,
        )

        ref_model = _build_identical_model(num_layers=num_layers, dim=dim, hidden=hidden)
        ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=_LR, weight_decay=_WD)

        dist_model = _build_identical_model(num_layers=num_layers, dim=dim, hidden=hidden)
        engine = ShardedParameterEngine(device=device)
        runners: list[SplitBlockRunner] = []
        for layer_idx, block in enumerate(dist_model.blocks):
            groups = ParameterShardGroup.from_module(
                state_id=layer_idx,
                module=block,
                device=device,
                stream_ctx=engine.stream_ctx,
                fqn_prefix=f"blocks.{layer_idx}",
                shard_group=dist.group.WORLD,
                reshard_after_forward=True,
                defer_grad_sync=False,
            )
            engine.register_state_groups(layer_idx, groups)
            runners.append(
                SplitBlockRunner(
                    block,
                    remat_mode="none",
                    compile_mode="ExplicitPythonOp",
                    split_bw=True,
                )
            )

        _assert_all_params_resharded(dist_model)
        dist_opt = torch.optim.AdamW(engine.trainable_parameters(), lr=_LR, weight_decay=_WD)

        for step_idx in range(num_steps):
            ref_loss, ref_grads, ref_weights = _run_eager_reference_step(
                ref_model,
                ref_opt,
                batches[step_idx],
            )

            engine.zero_grad()
            rank_mbs = batches[step_idx][rank]
            ctxs: dict[tuple[int, int], Any] = {}
            grad_outputs_by_layer_mb: dict[tuple[int, int], torch.Tensor] = {}
            local_loss_acc = 0.0

            # 1. Forward wave across all microbatches with immediate post-forward resharding.
            for mb_idx, (x, target) in enumerate(rank_mbs):
                h = x
                engine.prefetch_state(0)
                for layer_idx in range(num_layers):
                    if layer_idx + 1 < num_layers:
                        engine.prefetch_state(layer_idx + 1)
                    engine.ensure_state_unsharded(layer_idx)
                    outs, ctx = runners[layer_idx].run_forward((h,))
                    ctxs[(layer_idx, mb_idx)] = ctx
                    h = outs[0]
                    engine.after_forward(layer_idx)
                    _assert_all_params_resharded(dist_model.blocks[layer_idx])

                loss_in = h.detach().requires_grad_(True)
                loss = F.mse_loss(loss_in, target) / float(num_mbs)
                local_loss_acc += float(loss.item())
                (grad_top,) = torch.autograd.grad(loss, (loss_in,))
                grad_outputs_by_layer_mb[(num_layers - 1, mb_idx)] = grad_top

            # 2. Zero-Bubble split backward wave:
            #    Run ALL B_x (activation gradients) across microbatches first on the critical path,
            #    then run deferred B_w (weight gradients) followed by post-backward ReduceScatter.
            for layer_idx in reversed(range(num_layers)):
                engine.ensure_state_unsharded(layer_idx)
                for mb_idx in range(num_mbs):
                    go = grad_outputs_by_layer_mb[(layer_idx, mb_idx)]
                    grad_in = runners[layer_idx].run_backward_input(
                        ctxs[(layer_idx, mb_idx)],
                        (go,),
                    )
                    if layer_idx > 0:
                        assert grad_in[0] is not None
                        grad_outputs_by_layer_mb[(layer_idx - 1, mb_idx)] = grad_in[0]

                # Deferred B_w wave for this layer (verifying reshard + re-unshard between B_w calls).
                for mb_idx in range(num_mbs):
                    is_last_mb = mb_idx == num_mbs - 1
                    engine.ensure_state_unsharded(layer_idx)
                    go = grad_outputs_by_layer_mb[(layer_idx, mb_idx)]
                    runners[layer_idx].run_backward_weight(
                        ctxs[(layer_idx, mb_idx)],
                        (go,),
                    )
                    engine.after_backward(layer_idx, is_last_mb=is_last_mb)
                    _assert_all_params_resharded(dist_model.blocks[layer_idx])

            engine.finalize_step()
            _assert_all_params_resharded(dist_model)

            loss_tensor = torch.tensor([local_loss_acc], dtype=torch.float32)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            dist_loss = float(loss_tensor.item())
            dist_grads = _gather_engine_grads(engine)

            dist_opt.step()
            dist_weights = engine.gather_full_state_dict()

            _assert_numerical_parity(
                rank=rank,
                step_idx=step_idx,
                dist_loss=dist_loss,
                ref_loss=ref_loss,
                dist_grads=dist_grads,
                ref_grads=ref_grads,
                dist_weights=dist_weights,
                ref_weights=ref_weights,
            )
    finally:
        dist.destroy_process_group()


def _worker_state_dict_roundtrip(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    """Mode 5: Exact gather_full_state_dict / load_full_state_dict checkpoint roundtrip + weight tying."""
    _init_gloo(rank, world_size, port)
    try:
        device = torch.device("cpu")
        src_model = _build_identical_model(num_layers=2, dim=19, hidden=29, mixed_dtype=True, seed=77)
        # Also verify weight-tying parameter object identity preservation.
        tied_emb = nn.Embedding(31, 19)
        tied_head = nn.Linear(19, 31, bias=False)
        tied_head.weight = tied_emb.weight
        tied_pair = nn.ModuleList([tied_emb, tied_head])

        expected_sd: dict[str, torch.Tensor] = {}
        for idx, block in enumerate(src_model.blocks):
            for name, p in block.named_parameters():
                expected_sd[f"blocks.{idx}.{name}"] = p.detach().clone()
        expected_sd["tied.0.weight"] = tied_emb.weight.detach().clone()

        engine_a = ShardedParameterEngine(device=device)
        for idx, block in enumerate(src_model.blocks):
            engine_a.register_state_groups(
                idx,
                ParameterShardGroup.from_module(
                    state_id=idx,
                    module=block,
                    device=device,
                    stream_ctx=engine_a.stream_ctx,
                    fqn_prefix=f"blocks.{idx}",
                    shard_group=dist.group.WORLD,
                    reshard_after_forward=True,
                ),
            )
        engine_a.register_state_groups(
            99,
            ParameterShardGroup.from_module(
                state_id=99,
                module=tied_pair,
                device=device,
                stream_ctx=engine_a.stream_ctx,
                fqn_prefix="tied",
                shard_group=dist.group.WORLD,
                reshard_after_forward=True,
            ),
        )

        # Tied parameter identity must hold before unshard, during unshard, and after reshard.
        assert tied_head.weight is tied_emb.weight
        engine_a.ensure_state_unsharded(99)
        assert tied_head.weight is tied_emb.weight
        assert torch.equal(tied_head.weight.detach(), expected_sd["tied.0.weight"])
        engine_a.after_forward(99)
        assert tied_head.weight is tied_emb.weight
        assert tied_emb.weight.numel() == 0

        gathered_sd = engine_a.gather_full_state_dict()
        assert set(gathered_sd.keys()) == set(expected_sd.keys())
        for fqn, exp_tensor in expected_sd.items():
            assert torch.equal(gathered_sd[fqn], exp_tensor), f"Mismatch in gathered {fqn}."

        # Construct a fresh model with completely different random weights and load gathered_sd.
        dst_model = _build_identical_model(num_layers=2, dim=19, hidden=29, mixed_dtype=True, seed=9999)
        dst_tied_emb = nn.Embedding(31, 19)
        dst_tied_head = nn.Linear(19, 31, bias=False)
        dst_tied_head.weight = dst_tied_emb.weight
        dst_tied_pair = nn.ModuleList([dst_tied_emb, dst_tied_head])

        engine_b = ShardedParameterEngine(device=device)
        for idx, block in enumerate(dst_model.blocks):
            engine_b.register_state_groups(
                idx,
                ParameterShardGroup.from_module(
                    state_id=idx,
                    module=block,
                    device=device,
                    stream_ctx=engine_b.stream_ctx,
                    fqn_prefix=f"blocks.{idx}",
                    shard_group=dist.group.WORLD,
                    reshard_after_forward=True,
                ),
            )
        engine_b.register_state_groups(
            99,
            ParameterShardGroup.from_module(
                state_id=99,
                module=dst_tied_pair,
                device=device,
                stream_ctx=engine_b.stream_ctx,
                fqn_prefix="tied",
                shard_group=dist.group.WORLD,
                reshard_after_forward=True,
            ),
        )

        engine_b.load_full_state_dict(gathered_sd, strict=True)
        roundtrip_sd = engine_b.gather_full_state_dict()
        assert set(roundtrip_sd.keys()) == set(expected_sd.keys())
        for fqn, exp_tensor in expected_sd.items():
            assert torch.equal(roundtrip_sd[fqn], exp_tensor), f"Roundtrip mismatch for {fqn}."

        # Verify forward output equality after loading checkpoint.
        x = torch.randn(2, 19)
        for idx in range(len(src_model.blocks)):
            engine_a.ensure_state_unsharded(idx)
            engine_b.ensure_state_unsharded(idx)
        with torch.no_grad():
            y_a = src_model(x)
            y_b = dst_model(x)
        assert torch.allclose(y_a, y_b, atol=0.0, rtol=0.0)
    finally:
        dist.destroy_process_group()


def _worker_p2p_manager(rank: int, world_size: int, port: int) -> None:
    _init_gloo(rank, world_size, port)
    try:
        device = torch.device("cpu")
        pairs = {(0, 1), (1, 0)}
        channels = DirectionalP2pChannels(device=device, directed_p2p_pairs=pairs)
        mgr = P2pTransferManager(channels, device=device)

        values: dict[tuple[int | str, int], torch.Tensor] = {}
        payload_f32 = torch.arange(12, dtype=torch.float32).view(3, 4)
        payload_bool = torch.tensor([True, False, True, False], dtype=torch.bool)

        if rank == 0:
            mgr.send_tensor(payload_f32, src_rank=0, dst_rank=1)
            mgr.recv_tensor(
                key=(20, 0),
                shape=(4,),
                dtype=torch.bool,
                src_rank=1,
                dst_rank=0,
                alias_keys=[("grad_out_5", 0)],
            )
            assert mgr.has_pending_recv((20, 0))
            assert mgr.has_pending_recv(("grad_out_5", 0))
            recv_bool = mgr.wait_key(("grad_out_5", 0), values)
            assert recv_bool is not None
            assert recv_bool.dtype == torch.bool
            assert torch.equal(values[(20, 0)], payload_bool)
            assert torch.equal(values[("grad_out_5", 0)], payload_bool)
            assert not mgr.has_pending_recv((20, 0))
            mgr.drain_all(values)
            assert mgr.pending_send_count == 0
            assert mgr.pending_recv_count == 0
        elif rank == 1:
            mgr.recv_tensor(
                key=(10, 0),
                shape=(3, 4),
                dtype=torch.float32,
                src_rank=0,
                dst_rank=1,
            )
            mgr.send_tensor(payload_bool, src_rank=1, dst_rank=0)
            recv_f32 = mgr.wait_key((10, 0), values)
            assert recv_f32 is not None
            assert torch.equal(recv_f32, payload_f32)
            mgr.drain_all(values)
            assert mgr.pending_send_count == 0
            assert mgr.pending_recv_count == 0
    finally:
        dist.destroy_process_group()


def test_v3_native_sharding_zero3_parity() -> None:
    """Mode 1: 4-rank ZeRO-3 (reshard_after_forward=True, defer_grad_sync=False, M=2) + mixed dtype."""
    port = _find_free_port()
    mp.spawn(_worker_standard_mode, args=(4, port, "zero3"), nprocs=4, join=True)


def test_v3_native_sharding_zero2_nosync_parity() -> None:
    """Mode 2: 4-rank ZeRO-2 + no_sync (reshard_after_forward=False, defer_grad_sync=True, M=3)."""
    port = _find_free_port()
    mp.spawn(_worker_standard_mode, args=(4, port, "zero2_nosync"), nprocs=4, join=True)


def test_v3_native_sharding_hsdp_2d_parity() -> None:
    """Mode 3: 4-rank 2D HSDP (dp_replicate=2, dp_shard=2, M=2)."""
    port = _find_free_port()
    mp.spawn(_worker_standard_mode, args=(4, port, "hsdp_2d"), nprocs=4, join=True)


def test_v3_native_sharding_zero3_zero_bubble_split_bw_parity() -> None:
    """Mode 4: 4-rank ZeRO-3 + Zero-Bubble SplitBlockRunner (F / B_x / B_w split, M=2)."""
    port = _find_free_port()
    mp.spawn(_worker_zero_bubble_split_bw, args=(4, port), nprocs=4, join=True)


def test_v3_native_sharding_state_dict_roundtrip() -> None:
    """Mode 5: 4-rank exact gather_full_state_dict / load_full_state_dict + weight tying."""
    port = _find_free_port()
    mp.spawn(_worker_state_dict_roundtrip, args=(4, port), nprocs=4, join=True)


def test_p2p_transfer_manager_multirank() -> None:
    """Verify DirectionalP2pChannels and P2pTransferManager over 2 Gloo ranks."""
    port = _find_free_port()
    mp.spawn(_worker_p2p_manager, args=(2, port), nprocs=2, join=True)


@dataclass(slots=True)
class _FakeUnit:
    id: int
    kind: str
    inputs: list[int]
    outputs: list[int]
    paired_forward: int | None = None
    state_id: int | None = None


@dataclass(slots=True)
class _FakeValue:
    id: int
    name: str
    kind: str


def test_value_liveness_tracker() -> None:
    """Verify ValueLivenessTracker refcount building, reset, and immediate dead-value eviction."""
    units = {
        0: _FakeUnit(id=0, kind="Forward", inputs=[0], outputs=[1]),
        1: _FakeUnit(id=1, kind="Forward", inputs=[1], outputs=[2]),
        2: _FakeUnit(
            id=2,
            kind="BackwardCombined",
            inputs=[1],
            outputs=[3],
            paired_forward=1,
        ),
    }
    values_meta = {
        0: _FakeValue(id=0, name="x", kind="AuxInput"),
        1: _FakeValue(id=1, name="h1", kind="Activation"),
        2: _FakeValue(id=2, name="out", kind="Activation"),
        3: _FakeValue(id=3, name="grad_h1", kind="Grad"),
    }
    timeline = [
        {"op_id": 10, "devices": [0], "kind": {"ExecUnit": {"unit_id": 0, "microbatch": 0}}},
        {"op_id": 11, "devices": [0], "kind": {"ExecUnit": {"unit_id": 1, "microbatch": 0}}},
        {"op_id": 12, "devices": [0], "kind": {"ExecUnit": {"unit_id": 2, "microbatch": 0}}},
    ]

    tracker = ValueLivenessTracker()
    tracker.build_plan(
        timeline,
        rank=0,
        unit_by_id=units,
        value_by_id=values_meta,
        terminal_vids=[2],
    )
    assert tracker.initial_refcount[(0, 0)] == 1
    assert tracker.initial_refcount[(1, 0)] == 2
    assert tracker.initial_refcount[("grad_out_2", 0)] == 1

    live: dict[tuple[int | str, int], Any] = {
        (0, 0): "x_tensor",
        (1, 0): "h1_tensor",
        (2, 0): "out_tensor",
        ("grad_out_2", 0): "go2_tensor",
    }
    tracker.release_after_op(10, live)
    assert (0, 0) not in live
    assert (1, 0) in live

    tracker.release_after_op(11, live)
    assert (1, 0) in live
    assert (2, 0) not in live

    tracker.release_after_op(12, live)
    assert (1, 0) not in live
    assert ("grad_out_2", 0) not in live

    tracker.reset()
    assert tracker.remaining_uses[(1, 0)] == 2


def test_runtime_drift_monitor() -> None:
    """Verify RuntimeDriftMonitor EMA convergence, drift detection, history window, and reset."""
    mon = RuntimeDriftMonitor(
        expected_step_us=1000.0,
        drift_threshold=0.20,
        ema_alpha=0.5,
        min_steps=3,
        history_window=4,
    )
    assert mon.drifted is False
    assert mon.recent_step_times_us == []

    assert mon.observe(1000.0) is False
    assert mon.observe(1050.0) is False
    assert mon.observe(1020.0) is False
    assert mon.drifted is False

    # Inject sustained +50% slowdown.
    mon.observe(1500.0)
    assert mon.observe(1600.0) is True
    assert mon.drifted is True
    assert len(mon.recent_step_times_us) == 4
    assert mon.recent_step_times_us == [1050.0, 1020.0, 1500.0, 1600.0]

    mon.reset()
    assert mon.drifted is False
    assert mon.steps_observed == 0
    assert mon.recent_step_times_us == []


def test_parameter_shard_group_enforces_256_byte_alignment_and_zero_padding() -> None:
    """Every parameter view and rank shard must be 256-byte aligned with zeroed padding gaps."""

    class _OddScalarModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scalar = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
            self.small = nn.Parameter(torch.ones(13, dtype=torch.bfloat16))
            self.weight = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x @ self.weight) * self.scalar + self.small.sum()

    model = _OddScalarModel()
    engine = ShardedParameterEngine(device=torch.device("cpu"))
    groups = ParameterShardGroup.from_module(
        state_id=0,
        module=model,
        device=torch.device("cpu"),
        stream_ctx=engine.stream_ctx,
    )
    assert len(groups) == 1
    grp = groups[0]
    elem_bytes = torch.empty(0, dtype=torch.bfloat16).element_size()
    assert elem_bytes == 2
    for s in grp.slices:
        assert (s.offset * elem_bytes) % 256 == 0, f"{s.fqn} offset {s.offset} not 256B aligned"
    assert (grp.shard_numel * elem_bytes) % 256 == 0
    assert len(grp._padding_ranges) >= 2

    # Run forward/backward and verify padding gaps stay strictly zero in flat_grad.
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    loss = model(x).pow(2).mean()
    loss.backward()
    grp.post_backward_grad_sync(is_last_mb=True, reshard_now=False)
    grp.finalize_step_grads()
    assert grp.local_shard.grad is not None
    assert torch.isfinite(grp.local_shard.grad).all()
    for pad_start, pad_end in grp._padding_ranges:
        assert torch.all(grp.local_shard.grad[pad_start:pad_end] == 0)

