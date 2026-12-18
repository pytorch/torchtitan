# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Replicate, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optim import SinkhornMomentum
from torchtitan.components.optim.sinkhorn import (
    _EPS,
    _LR_SCALE,
    _MASK_THRESHOLD,
    _MOMENTUM,
    _NUM_ITERATIONS,
)

_CONFIG = SinkhornMomentum.Config(pattern=".*", lr=0.1)


def _gradients(num_rows=10, num_cols=6, steps=3):
    torch.manual_seed(0)
    grads = [torch.randn(num_rows, num_cols) for _ in range(steps)]
    for grad in grads:
        grad[3] = 0  # never-hit row: masked
        # Rarely-hit row, below tau times the mean row norm but above it times
        # one shard's partial mean: masked only if the mean reduces over shards.
        grad[7] *= 5e-4
    return grads


def _reference(weight, grads, lr):
    """Algorithm 1 of the DeepSeek-V4.1 report, in FP64."""
    weight, momentum = weight.double().clone(), torch.zeros_like(weight.double())
    beta, num_cols = _MOMENTUM, weight.shape[1]
    for grad in grads:
        grad = grad.double()
        momentum = beta * momentum + (1 - beta) * grad
        update = beta * momentum + (1 - beta) * grad
        rho = update.norm(dim=1)
        u = update * (rho > _MASK_THRESHOLD * rho.mean())[:, None]
        for k in range(1, _NUM_ITERATIONS + 1):
            dim = 1 if k % 2 else 0
            u = u / (u.norm(dim=dim, keepdim=True) + _EPS)
        weight -= lr * _LR_SCALE * math.sqrt(num_cols) * u
    return weight


def _train(weight, grads, config):
    param = torch.nn.Parameter(weight.clone())
    optimizer = SinkhornMomentum(config, params=[param])
    for grad in grads:
        param.grad = grad.clone()
        optimizer.step()
    return param.detach()


def test_matches_algorithm_1():
    weight, grads = torch.randn(10, 6), _gradients()
    trained = _train(weight, grads, _CONFIG)
    torch.testing.assert_close(
        trained, _reference(weight, grads, _CONFIG.lr).float(), rtol=0, atol=1e-6
    )
    # Masked rows never move.
    torch.testing.assert_close(trained[[3, 7]], weight[[3, 7]], rtol=0, atol=0)


class TestShardedSinkhornMomentum(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 4

    @property
    def device_type(self) -> str:
        return "cpu"

    @property
    def backend(self) -> str:
        return "gloo"

    @with_comms
    def test_sharded_updates_match_one_device(self):
        """A missing or extra norm reduction over a sharded axis changes the
        update; 10 rows over 4 ranks also leaves one shard ragged."""
        weight, grads = torch.randn(10, 6), _gradients()
        expected = _train(weight, grads, _CONFIG)
        for mesh_shape, placements in (
            ((4,), (Shard(0),)),
            ((4,), (Shard(1),)),
            ((2, 2), (Shard(0), Shard(1))),
            ((2, 2), (Shard(0), Replicate())),
        ):
            mesh = init_device_mesh("cpu", mesh_shape)
            param = torch.nn.Parameter(distribute_tensor(weight, mesh, placements))
            optimizer = SinkhornMomentum(_CONFIG, params=[param])
            for grad in grads:
                param.grad = distribute_tensor(grad, mesh, placements)
                optimizer.step()
            torch.testing.assert_close(
                param.detach().full_tensor(), expected, rtol=0, atol=1e-6
            )
