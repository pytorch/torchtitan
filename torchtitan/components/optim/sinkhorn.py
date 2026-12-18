# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Momentum with Sinkhorn balancing for embedding-like matrices.

DeepSeek-V4.1 report, Section 2.5, Algorithm 1: the Nesterov momentum update
of an ``[M, N]`` matrix (M rows such as vocabulary entries, N hidden features)
is rescaled by alternating row and column L2 normalizations, so that every row
and column of the update has RMS close to 1. Like Muon, it keeps one momentum
buffer and no second moment.

M: matrix rows, N: hidden features.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from .optimizer import BaseOptimizer

if TYPE_CHECKING:
    from torchtitan.distributed.parallelism_context import ParallelismContext

# The V4.1 report's constants (Section 4.2.2): Muon's momentum and learning-rate
# correction, K = 11 normalization steps (odd, so the last one normalizes the
# rows), and the row-mask threshold tau and epsilon of Algorithm 1.
_MOMENTUM = 0.95
_LR_SCALE = 0.18
_NUM_ITERATIONS = 11
_MASK_THRESHOLD = 1e-3
_EPS = 1e-20


def _sum_groups(tensor: Tensor, dim: int) -> list[dist.ProcessGroup]:
    """Process groups of the mesh axes that shard ``dim`` of ``tensor``.

    Sums do not depend on row order, so strided shards (FSDP over TP) reduce
    like plain ones.
    """
    if not isinstance(tensor, DTensor):
        return []
    return [
        tensor.device_mesh.get_group(axis)
        for axis, placement in enumerate(tensor.placements)
        if isinstance(placement, (Shard, _StridedShard)) and placement.dim == dim
    ]


def _all_reduce_(tensor: Tensor, groups: list[dist.ProcessGroup]) -> Tensor:
    for group in groups:
        dist.all_reduce(tensor, group=group)
    return tensor


def _sinkhorn_balance(update: Tensor) -> Tensor:
    """Algorithm 1, lines 3-17, on the local shard of ``update``.

    Rows whose L2 norm is at most tau times the mean row norm are zeroed. The
    mean runs over all M rows, including any zero padding rows a row-sharded
    table carries. Returns ``sqrt(N) * U`` as a local FP32 tensor.

    TODO: each call issues about six blocking all-reduces; batch them across
    parameters if the optimizer step shows up in profiles.
    """
    num_rows, num_cols = update.shape
    # Row sums reduce over the features, column sums over the rows.
    row_groups, col_groups = _sum_groups(update, 1), _sum_groups(update, 0)
    u_MN = (update.to_local() if isinstance(update, DTensor) else update).float()

    row_norm_M = _all_reduce_(u_MN.square().sum(1), row_groups).sqrt()
    mean_row_norm = _all_reduce_(row_norm_M.sum(), col_groups) / num_rows
    keep_M = row_norm_M > _MASK_THRESHOLD * mean_row_norm
    for k in range(1, _NUM_ITERATIONS + 1):
        if k % 2:
            if k > 1:
                row_norm_M = _all_reduce_(u_MN.square().sum(1), row_groups).sqrt()
            u_MN = u_MN * (keep_M / (row_norm_M + _EPS))[:, None]
        else:
            col_norm_N = _all_reduce_(u_MN.square().sum(0), col_groups).sqrt()
            u_MN = u_MN / (col_norm_N + _EPS)
    return u_MN * math.sqrt(num_cols)


class SinkhornMomentum(BaseOptimizer):
    """Nesterov momentum with Sinkhorn balancing (DeepSeek-V4.1, Algorithm 1).

    Updates 2D parameters only, without weight decay. Parameters may be
    DTensors sharded over rows, features, or both; the balancing reduces each
    norm over the mesh axes that shard it, so no rank gathers a matrix.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float = 8e-4

    def __init__(
        self,
        config: Config,
        *,
        params: Iterable[dict[str, Any]] | Iterable[Tensor],
        parallelism_context: ParallelismContext | None = None,
    ) -> None:
        super().__init__(params, dict(lr=config.lr))
        for group in self.param_groups:
            for param in group["params"]:
                if param.ndim != 2:
                    raise ValueError(
                        "SinkhornMomentum updates 2D parameters only, got shape "
                        f"{tuple(param.shape)}."
                    )
                if isinstance(param, DTensor) and any(
                    type(placement) not in (Shard, _StridedShard, Replicate)
                    for placement in param.placements
                ):
                    raise ValueError(
                        "SinkhornMomentum requires Shard, _StridedShard, or "
                        f"Replicate placements, got {param.placements}."
                    )

    @torch.no_grad()
    def step(self, closure=None):  # pyrefly: ignore [bad-override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                buffer = state["momentum_buffer"]
                buffer.lerp_(param.grad, 1 - _MOMENTUM)
                delta_MN = _sinkhorn_balance(param.grad.lerp(buffer, _MOMENTUM))
                local = param.to_local() if isinstance(param, DTensor) else param
                local.add_(delta_MN.to(local.dtype), alpha=-group["lr"] * _LR_SCALE)
        return loss
