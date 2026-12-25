# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Joint graph scheduling for independent feed-forward branches."""

import pytest
import torch
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.graph_trainer.comm_overlap_pass import comm_overlap_pass
from torchtitan.experiments.graph_trainer.configs import (
    CommOverlapConfig,
    GraphTrainerCompileConfig,
)


def _schedule(gm, enabled=True, limit=256):
    config = CommOverlapConfig(enabled=True, parallel_ffn=enabled, max_scan_nodes=limit)
    return comm_overlap_pass(
        gm, compile_config=GraphTrainerCompileConfig(comm_overlap=config)
    )


def _joint(device="cpu"):
    def branch(x, w1, w2):
        return x + F.gelu(F.layer_norm(x, (16,)) @ w1) @ w2

    def train_step(x, y, a, b, c, d):
        combined = torch.cat((x, y))
        img, txt = combined.split([5, 3])
        merged = torch.cat((branch(img, a, b), branch(txt, c, d)))
        loss = merged.square().sum()
        return (loss, merged, *torch.autograd.grad(loss, (x, y, a, b, c, d)))

    args = tuple(
        torch.randn(*shape, device=device, requires_grad=True)
        for shape in [(5, 16), (3, 16)] + [(16, 32), (32, 16)] * 2
    )
    return make_fx(train_step)(*args), args


def test_joint_graph_preserves_loss_outputs_and_gradients():
    gm, args = _joint()
    code = gm.code
    assert _schedule(gm, enabled=False).code == code
    assert _schedule(gm, limit=5).code == code
    with torch.no_grad():
        expected = gm(*args)
        _schedule(gm)
        assert gm.meta["parallel_ffn"] == 2
        gm.graph.eliminate_dead_code()
        gm.recompile()
        torch.testing.assert_close(gm(*args), expected, rtol=0, atol=0)


@pytest.mark.parametrize("barrier", ["dependent", "random", "mutation", "inductor"])
def test_do_not_schedule_across_dependencies_or_effects(barrier):
    def forward(x, y, w):
        first = F.gelu(x @ w) @ w
        if barrier == "dependent":
            y = first
        if barrier == "random":
            y = y + torch.rand_like(y)
        if barrier == "mutation":
            y.add_(1)
        return first, F.gelu(y @ w) @ w

    gm = make_fx(forward)(*torch.randn(3, 8, 8).unbind())
    if barrier == "inductor":
        node = next(
            n for n in gm.graph.nodes if n.target is torch.ops.aten.gelu.default
        )
        node.meta["custom"] = {"compile_with_inductor": {}}
    code = gm.code
    assert _schedule(gm).code == code
    assert gm.meta["parallel_ffn"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_graph_replay_with_new_inputs():
    gm, args = _joint("cuda")
    updated = tuple(torch.randn_like(x) for x in args)
    with torch.no_grad():
        expected = gm(*updated)
        _schedule(gm)
        assert gm.meta["parallel_ffn"] == 2
        main = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            gm(*args)
            for branch in gm.children():
                assert branch.side is not None
                assert branch.side != stream
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = gm(*args)
            for x, new in zip(args, updated, strict=True):
                x.copy_(new)
            graph.replay()
            torch.testing.assert_close(outputs, expected, rtol=0, atol=0)
        main.wait_stream(stream)
