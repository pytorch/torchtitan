# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.components.optim.update_overlap import UpdateOverlap
from torchtitan.distributed.utils import get_local_tensor

_DIM = 512
_NUM_STEPS = 4
# About 10 ms of GPU time before each unit's update: long enough that a read
# that does not wait for an update sees the parameters from before it.
_SLEEP_CYCLES = 20_000_000


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(_DIM))
        self.layers = nn.ModuleDict(
            {str(i): nn.Sequential(nn.Linear(_DIM, _DIM), nn.ReLU()) for i in range(4)}
        )
        self.head = nn.Linear(_DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.scale
        for layer in self.layers.values():
            x = layer(x)
        return self.head(x)


def _optimizers(
    model: nn.Module,
    fraction: float,
    *,
    overlap: bool,
    persistent_gradients: bool = False,
) -> OptimizersContainer:
    config = OptimizersContainer.Config(
        optimizers=[
            # A second optimizer with its own lr, like the MoE router gate's.
            AdamW.Config(pattern=r"^head\.", lr=3e-3),
            AdamW.Config(pattern=r".*", lr=1e-2, moment_cpu_offload_fraction=fraction),
        ]
    )
    optimizers = config.build(model_parts=[model])
    if overlap:
        update_overlap = UpdateOverlap(
            model,
            optimizers.optimizers,
            persistent_gradients=persistent_gradients,
        )
        optimizers.update_overlap = update_overlap
        for optimizer in optimizers.optimizers:
            # Runs on the update stream, before each unit's update.
            optimizer.register_step_pre_hook(
                lambda *args: torch.cuda._sleep(_SLEEP_CYCLES)
            )
        # Delay the staging copies too, the write-back most, so a read that
        # does not wait for a copy sees stale moments, and a slot refilled
        # before its write-back loses them.
        for name, cycles in (
            ("_copy_in", _SLEEP_CYCLES),
            ("_copy_out", 4 * _SLEEP_CYCLES),
        ):
            copy = getattr(update_overlap, name)
            stream = getattr(update_overlap, f"{name.removeprefix('_')}_stream")

            def slow_copy(unit, copy=copy, stream=stream, cycles=cycles):
                with stream:
                    torch.cuda._sleep(cycles)
                copy(unit)

            setattr(update_overlap, name, slow_copy)
    return optimizers


def _tensors(state: dict) -> list[torch.Tensor]:
    return [get_local_tensor(v).cpu() for v in state.values() if torch.is_tensor(v)]


def _clip(model: nn.Module) -> None:
    # Delayed, so an update that does not wait for the clip reads the gradients
    # before it. Small enough that every step clips.
    torch.cuda._sleep(_SLEEP_CYCLES)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e-3)


def _train_step(model: nn.Module, optimizers: OptimizersContainer, x: torch.Tensor):
    output = model(x)
    output.square().mean().backward()
    _clip(model)
    optimizers.step()
    return output


def _check_bitwise_parity(build: Callable[[], nn.Module], fraction: float) -> None:
    """Train two copies, one with the update overlapped, and compare bitwise.

    Each unit's overlapped update first sleeps. A forward that does not wait
    for an update it reads, a state_dict that does not wait, or gradient memory
    reused before the update reads it, shows up as a mismatch.
    """
    reference, overlapped = build(), build()
    reference_optimizers = _optimizers(reference, fraction, overlap=False)
    optimizers = _optimizers(overlapped, fraction, overlap=True)
    torch.manual_seed(1)
    inputs = [torch.randn(64, _DIM, device="cuda") for _ in range(_NUM_STEPS)]
    for step, x in enumerate(inputs):
        expected = _train_step(reference, reference_optimizers, x)
        actual = _train_step(overlapped, optimizers, x)
        assert torch.equal(actual, expected), f"forward of step {step + 1}"
        optimizers.zero_grad()
        # Fill memory the dropped gradients may hand back to the current stream,
        # before the reference's gradients are freed.
        fillers = [
            torch.full_like(get_local_tensor(p), float("nan"))
            for p in overlapped.parameters()
        ]
        reference_optimizers.zero_grad()
        del fillers
    # The optimizers' state_dict waits on its own, before the model's.
    actual_tensors = _tensors(optimizers.state_dict())
    expected_tensors = _tensors(reference_optimizers.state_dict())
    for actual, expected in zip(actual_tensors, expected_tensors, strict=True):
        assert torch.equal(actual, expected), "optimizer state"
    for actual, expected in zip(
        _tensors(overlapped.state_dict()), _tensors(reference.state_dict()), strict=True
    ):
        assert torch.equal(actual, expected), "parameters"


def _copy(state: dict) -> dict:
    return {k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()}


def _check_load_waits(build: Callable[[], nn.Module], fraction: float) -> None:
    """A load must not be overwritten by an update that is still running."""
    model = build()
    optimizers = _optimizers(model, fraction, overlap=True)
    x = torch.randn(64, _DIM, device="cuda")
    _train_step(model, optimizers, x)
    optimizers.zero_grad()
    model_state = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer_state = _copy(optimizers.state_dict())
    # Each load runs while the next update is still sleeping on its stream.
    _train_step(model, optimizers, x)
    optimizers.zero_grad()
    model.load_state_dict(model_state)
    for actual, expected in zip(
        _tensors(model.state_dict()), _tensors(model_state), strict=True
    ):
        assert torch.equal(actual, expected), "parameters after load"
    _train_step(model, optimizers, x)
    optimizers.zero_grad()
    # A copy: loaded device tensors become the optimizer state, which later
    # updates write in place.
    optimizers.load_state_dict(_copy(optimizer_state))
    for actual, expected in zip(
        _tensors(optimizers.state_dict()), _tensors(optimizer_state), strict=True
    ):
        assert torch.equal(actual, expected), "optimizer state after load"

    # The next update reads the loaded moments, even when the load's copies
    # (from device tensors, so asynchronous) are still queued behind other work.
    # One more step first, so the moments differ from the state being loaded.
    _train_step(model, optimizers, x)
    optimizers.zero_grad()
    reference = build()
    reference_optimizers = _optimizers(reference, fraction, overlap=False)
    reference.load_state_dict(model_state)
    reference_optimizers.load_state_dict(_copy(optimizer_state))
    model.load_state_dict(model_state)
    on_device = {
        k: v.to("cuda", copy=True) if torch.is_tensor(v) else v
        for k, v in optimizer_state.items()
    }
    torch.cuda._sleep(4 * _SLEEP_CYCLES)
    optimizers.load_state_dict(on_device)
    for _ in range(2):
        expected = _train_step(reference, reference_optimizers, x)
        actual = _train_step(model, optimizers, x)
        assert torch.equal(actual, expected), "forward after load"
        reference_optimizers.zero_grad()
        optimizers.zero_grad()


def _check_graph_parity(fraction: float) -> None:
    """Replay a captured forward-backward, as per-group accelerator graphs do.

    The gradients persist across steps and are zeroed in place. The graph is
    captured before any update, and must wait for each unit's update on every
    replay; the in-place zero must not race with an update reading them.
    """
    reference, captured = _build(), _build()
    reference_optimizers = _optimizers(reference, fraction, overlap=False)
    optimizers = _optimizers(
        captured, fraction, overlap=True, persistent_gradients=True
    )
    torch.manual_seed(1)
    inputs = [torch.randn(64, _DIM, device="cuda") for _ in range(_NUM_STEPS + 1)]
    static_x = inputs[0].clone()

    def forward_backward() -> torch.Tensor:
        output = captured(static_x)
        output.square().mean().backward()
        return output

    # Warm up on a side stream, as capture requires, then clear the gradients.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        forward_backward()
    torch.cuda.current_stream().wait_stream(side)
    for optimizer in optimizers.optimizers:
        optimizer.zero_grad(set_to_none=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward_backward()

    for step, x in enumerate(inputs):
        reference_optimizers.zero_grad(set_to_none=False)
        expected = reference(x)
        expected.square().mean().backward()
        _clip(reference)
        reference_optimizers.step()

        optimizers.zero_grad(set_to_none=False)
        static_x.copy_(x)
        graph.replay()
        assert torch.equal(actual, expected), f"forward of step {step + 1}"
        _clip(captured)
        optimizers.step()
    for actual, expected in zip(
        _tensors(captured.state_dict()), _tensors(reference.state_dict()), strict=True
    ):
        assert torch.equal(actual, expected), "parameters"


def _build() -> nn.Module:
    torch.manual_seed(0)
    return _Model().cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_bitwise_parity(fraction: float) -> None:
    _check_bitwise_parity(_build, fraction)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_load_state_dict_waits(fraction: float) -> None:
    _check_load_waits(_build, fraction)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_bitwise_parity_with_cuda_graph(fraction: float) -> None:
    _check_graph_parity(fraction)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rejects_step_post_hooks() -> None:
    model = _build()
    optimizers = _optimizers(model, 0.0, overlap=True)
    optimizers.register_step_post_hook(lambda *args: None)
    model(torch.randn(2, _DIM, device="cuda")).sum().backward()
    with pytest.raises(ValueError, match="post-hooks"):
        optimizers.step()


def _adamw(params) -> AdamW:
    return AdamW(AdamW.Config(pattern=r".*"), params=list(params))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rejects_parameters_the_units_miss() -> None:
    model = _build()
    # Not stepped by any unit: it would silently never update.
    stray = nn.Parameter(torch.zeros(1, device="cuda"))
    with pytest.raises(ValueError, match="belong to the model"):
        UpdateOverlap(
            model,
            [_adamw([*model.parameters(), stray])],
            persistent_gradients=False,
        )
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cuda", (1,))
        # Without fully_shard on the root, no forward pre-hook orders the
        # head's all-gather after its update.
        fully_shard(model.head, mesh=mesh)
        with pytest.raises(ValueError, match="fully_shard on the model root"):
            UpdateOverlap(
                model, [_adamw(model.parameters())], persistent_gradients=False
            )
        # An FSDP-ignored parameter is in no unit.
        model = _build()
        fully_shard(model, mesh=mesh, ignored_params={model.scale})
        with pytest.raises(ValueError, match="scale is not: FSDP ignored_params"):
            UpdateOverlap(
                model, [_adamw(model.parameters())], persistent_gradients=False
            )
        # An explicit lm_head.unshard() (fsdp_partial_backwards) would skip the
        # wait if lm_head were a unit of its own.
        model = _build()
        model.lm_head = model.head
        fully_shard(model.lm_head, mesh=mesh)
        fully_shard(model, mesh=mesh)
        with pytest.raises(AssertionError, match="lm_head"):
            UpdateOverlap(
                model, [_adamw(model.parameters())], persistent_gradients=False
            )
    finally:
        dist.destroy_process_group()


class _LateRegistered(nn.Module):
    """``second`` is registered after ``first`` but its forward runs first."""

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(_DIM, _DIM)
        self.second = nn.Linear(_DIM, _DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.first(self.second(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_rejects_forward_out_of_registration_order() -> None:
    model = _LateRegistered().cuda()
    optimizers = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*")]
    ).build(model_parts=[model])
    optimizers.update_overlap = UpdateOverlap(
        model, optimizers.optimizers, persistent_gradients=False
    )
    # Run twice, as activation recompute would: only the first run counts.
    for _ in range(2):
        output = model(torch.randn(2, _DIM, device="cuda")).sum()
    output.backward()
    with pytest.raises(ValueError, match="ran second before first"):
        optimizers.step()


def _build_fsdp(mesh) -> nn.Module:
    model = _build()
    blocks = list(model.layers.values())
    for block in blocks:
        fully_shard(block, mesh=mesh)
    fully_shard(model.head, mesh=mesh)
    fully_shard(model, mesh=mesh)
    # Each block's pre-forward also all-gathers the next unit.
    for block, next_unit in zip(blocks, [*blocks[1:], model.head]):
        block.set_modules_to_forward_prefetch([next_unit])
    return model


@pytest.mark.multi_gpu
class TestUpdateOverlapFSDP(DTensorTestBase):
    device_type = "cuda"

    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    def test_bitwise_parity_with_forward_prefetch(self) -> None:
        mesh = self.build_device_mesh()
        _check_bitwise_parity(lambda: _build_fsdp(mesh), 1.0)
