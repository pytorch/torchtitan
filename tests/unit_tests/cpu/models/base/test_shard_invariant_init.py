# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
import unittest

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_chunks
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.models.base.shard_invariant_init import (
    shard_invariant_init,
    shard_invariant_rng,
)

HAS_SHARD_OPS = hasattr(torch.ops.aten, "_philox_normal_shard_")

# (shape, initializer, sharding style)
INITS = {
    "wq": ((64, 32), functools.partial(nn.init.trunc_normal_, std=0.02), "col"),
    "wo": ((32, 64), functools.partial(nn.init.trunc_normal_, std=0.01), "row"),
    "out": (
        (96, 32),
        functools.partial(nn.init.trunc_normal_, std=0.2, a=-0.6, b=0.6),
        "col",
    ),
    "emb": ((96, 32), functools.partial(nn.init.normal_, std=1.0), "col"),
    "bias": ((40, 24), functools.partial(nn.init.uniform_, a=-0.1, b=0.1), "row"),
    "narrow": (
        (40, 24),
        functools.partial(nn.init.trunc_normal_, a=-0.2, b=0.2),
        "row",
    ),
    "xavier": ((40, 24), nn.init.xavier_uniform_, "col"),
    # Sizes that don't divide the mesh; 3 rows / 5 cols leave rank 5 empty.
    "uneven": ((33, 37), functools.partial(nn.init.trunc_normal_, std=0.02), "col"),
    "tiny": ((3, 5), functools.partial(nn.init.uniform_, a=-0.1, b=0.1), "row"),
    # Composite init over a stacked weight, like fused gate/up projections.
    "w13": (
        (2, 32, 24),
        lambda t: (nn.init.normal_(t[0]), nn.init.uniform_(t[1])),
        "stacked",
    ),
    "norm": ((32,), nn.init.ones_, "replicate"),
}


def build_model(make_param):
    model = nn.Module()
    for i in range(2):
        layer = nn.Module()
        for name, (shape, _, style) in INITS.items():
            layer.register_parameter(name, nn.Parameter(make_param(shape, style)))
        model.add_module(f"layers_{i}", layer)
    return model


def init_model(model, seed):
    with torch.no_grad(), shard_invariant_init(model, seed):
        for layer in model.children():
            for name, param in layer.named_parameters(recurse=False):
                with shard_invariant_rng(param):
                    INITS[name][1](param)


def placements(layout, style, ndim):
    if style == "replicate":
        return [Replicate()] * ndim
    if style == "stacked":
        # Stacked weights shard matrix rows so each rank keeps both projections.
        if layout == "fsdp_tp":
            return [_StridedShard(1, split_factor=4), Shard(1)]
        return [Shard(1)]
    if layout == "fsdp":
        return [Shard(0)]
    if layout == "tp":
        return [Shard(0) if style == "col" else Shard(1)]
    # FSDP over TP: colwise params become strided on dim 0.
    if style == "col":
        return [_StridedShard(0, split_factor=4), Shard(0)]
    return [Shard(0), Shard(1)]


@unittest.skipUnless(HAS_SHARD_OPS, "requires torch.func._random shard ops")
class TestShardInvariantInit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dist.init_process_group("fake", store=FakeStore(), rank=5, world_size=8)

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()

    def test_matches_unsharded_init(self):
        reference = build_model(lambda shape, style: torch.empty(shape))
        init_model(reference, seed=1234)
        expected = dict(reference.named_parameters())
        for layout, mesh_shape in (("fsdp", (8,)), ("tp", (8,)), ("fsdp_tp", (2, 4))):
            mesh = init_device_mesh("cpu", mesh_shape)

            def make_param(shape, style):
                pl = placements(layout, style, mesh.ndim)
                local_shape, *_ = compute_local_shape_and_chunks(shape, mesh, pl)
                stride = torch.empty(shape, device="meta").stride()
                local = torch.empty(local_shape)
                size = torch.Size(shape)
                return DTensor.from_local(
                    local, mesh, pl, shape=size, stride=stride, run_check=False
                )

            model = build_model(make_param)
            init_model(model, seed=1234)
            for fqn, param in model.named_parameters():
                (
                    _,
                    global_offsets,
                    local_offsets,
                    sizes,
                ) = compute_local_shape_and_chunks(param.shape, mesh, param.placements)
                for g, l, s in zip(global_offsets, local_offsets, sizes):
                    local = param.to_local()[
                        tuple(slice(o, o + n) for o, n in zip(l, s))
                    ]
                    full = expected[fqn][tuple(slice(o, o + n) for o, n in zip(g, s))]
                    msg = f"{layout} {fqn} {param.placements}"
                    self.assertTrue(torch.equal(local, full), msg)

    def test_seed_and_fqn_select_values(self):
        a = build_model(lambda shape, style: torch.empty(shape))
        b = build_model(lambda shape, style: torch.empty(shape))
        init_model(a, seed=1234)
        init_model(b, seed=99)
        self.assertFalse(torch.equal(a.layers_0.wq, b.layers_0.wq))
        self.assertFalse(torch.equal(a.layers_0.wq, a.layers_1.wq))

    def test_truncation_bounds(self):
        model = build_model(lambda shape, style: torch.empty(shape))
        init_model(model, seed=1234)
        self.assertTrue(bool((model.layers_0.out.abs() <= 0.6).all()))
        self.assertTrue(bool((model.layers_0.narrow.abs() <= 0.2).all()))

    def test_random_factories(self):
        model = nn.Module()
        model.register_parameter("w", nn.Parameter(torch.empty(4, 4)))
        with torch.no_grad(), shard_invariant_init(model, seed=0):
            with shard_invariant_rng(model.w):
                rand = torch.rand(4, 4, dtype=torch.float64)
                randn = torch.randn(4, 4, dtype=torch.float64)
            with shard_invariant_rng(model.w):
                uniform = torch.empty(4, 4, dtype=torch.float64).uniform_()
                normal = torch.empty(4, 4, dtype=torch.float64).normal_()
        self.assertTrue(torch.equal(rand, uniform))
        self.assertTrue(torch.equal(randn, normal))

    def test_tag_separates_draws(self):
        model = nn.Module()
        model.register_parameter("w", nn.Parameter(torch.empty(4, 4)))
        draws = []
        with torch.no_grad(), shard_invariant_init(model, seed=0):
            for tag in ("", "buffers", "buffers"):
                with shard_invariant_rng(model.w, tag=tag):
                    draws.append(torch.randn(4, 4))
        untagged, tagged, tagged_again = draws
        self.assertFalse(torch.equal(untagged, tagged))
        self.assertTrue(torch.equal(tagged, tagged_again))

    def test_unsupported_draws(self):
        model = nn.Module()
        model.register_parameter("w", nn.Parameter(torch.empty(4, 4)))
        with torch.no_grad(), shard_invariant_init(model, seed=0):
            with self.assertRaisesRegex(ValueError, "outside a parameter"):
                model.w.normal_()
            with shard_invariant_rng(model.w):
                with self.assertRaisesRegex(ValueError, "supports only"):
                    model.w.bernoulli_()
                with self.assertRaisesRegex(ValueError, "generator"):
                    model.w.normal_(generator=torch.Generator())


if __name__ == "__main__":
    unittest.main()
