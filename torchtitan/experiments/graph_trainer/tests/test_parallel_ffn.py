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


def _schedule(gm, enabled=True, limit=256, streams=4):
    config = CommOverlapConfig(
        enabled=True,
        parallel_ffn=enabled,
        max_scan_nodes=limit,
        max_ffn_streams=streams,
    )
    return comm_overlap_pass(
        gm, compile_config=GraphTrainerCompileConfig(comm_overlap=config)
    )


def _joint(device="cpu", count=2):
    lengths = list(range(3, 3 + count))

    def train_step(*args):
        tokens = torch.cat(args[:count])
        chunks = tokens.split(lengths)
        outputs = []
        for i, x in enumerate(chunks):
            w1, w2 = args[count + 2 * i : count + 2 * i + 2]
            activation = F.gelu if i % 2 == 0 else F.silu
            outputs.append(x + activation(F.layer_norm(x, (16,)) @ w1) @ w2)
        merged = torch.cat(outputs[::-1])
        loss = merged.square().sum()
        return (loss, merged, *torch.autograd.grad(loss, args))

    shapes = [(n, 16) for n in lengths] + [(16, 32), (32, 16)] * count
    args = tuple(
        torch.randn(*shape, device=device, requires_grad=True) for shape in shapes
    )
    return make_fx(train_step)(*args), args


@pytest.mark.parametrize("count, limit", [(2, 4), (3, 4), (4, 4), (5, 3), (5, 5)])
def test_joint_graph_preserves_loss_outputs_and_gradients(count, limit):
    gm, args = _joint(count=count)
    code = gm.code
    assert _schedule(gm, enabled=False).code == code
    assert _schedule(gm, limit=5).code == code
    with torch.no_grad():
        expected = gm(*args)
        _schedule(gm, streams=limit)
        assert gm.meta["parallel_ffn"] == 2
        assert [len(m.groups) for m in gm.children()] == [min(count, limit)] * 2
        gm.graph.eliminate_dead_code()
        gm.recompile()
        torch.testing.assert_close(gm(*args), expected, rtol=0, atol=0)


def test_image_audio_and_text_ffns_before_fusion():
    def joint(image, audio, tokens, *params):
        patches = F.conv2d(image, params[0], stride=4).flatten(2).transpose(1, 2)
        frames = F.conv1d(audio, params[1], stride=2).transpose(1, 2)
        words = F.embedding(tokens, params[2])
        states = torch.cat((patches, frames, words), dim=1).split([4, 5, 7], dim=1)
        outputs = []
        for i, x in enumerate(states):
            w1, w2 = params[3 + 2 * i : 5 + 2 * i]
            outputs.append(F.gelu(x @ w1) @ w2)
        pooled = torch.cat(outputs, dim=1).mean(1)
        loss = pooled.square().sum()
        return (loss, pooled, *torch.autograd.grad(loss, params))

    inputs = (torch.randn(2, 3, 8, 8), torch.randn(2, 8, 12), torch.randint(64, (2, 7)))
    shapes = [(16, 3, 4, 4), (16, 8, 3), (64, 16)] + [(16, 32), (32, 16)] * 3
    params = tuple(torch.randn(*shape, requires_grad=True) for shape in shapes)
    gm = make_fx(joint)(*inputs, *params)
    with torch.no_grad():
        expected = gm(*inputs, *params)
        _schedule(gm)
        assert [len(m.groups) for m in gm.children()] == [3, 3]
        torch.testing.assert_close(gm(*inputs, *params), expected, rtol=0, atol=0)


def test_connected_branches_share_a_stream():
    def forward(x, y, w):
        def ffn(z):
            return F.gelu(z @ w) @ w

        first = ffn(x)
        return ffn(first), ffn(y), first

    inputs = torch.randn(3, 8, 8).unbind()
    gm = make_fx(forward)(*inputs)
    expected = gm(*inputs)
    _schedule(gm)
    assert [len(m.groups) for m in gm.children()] == [2]
    torch.testing.assert_close(gm(*inputs), expected, rtol=0, atol=0)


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
@pytest.mark.parametrize("count, limit", [(2, 4), (3, 4), (4, 4), (5, 3)])
def test_graph_replay_with_new_inputs(count, limit):
    gm, args = _joint("cuda", count=count)
    updated = tuple(torch.randn_like(x) for x in args)
    with torch.no_grad():
        expected = gm(*updated)
        _schedule(gm, streams=limit)
        assert gm.meta["parallel_ffn"] == 2
        main = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            gm(*args)
            for branch in gm.children():
                streams = [stream, *branch.side_streams]
                assert len({s.cuda_stream for s in streams}) == min(count, limit)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = gm(*args)
            for x, new in zip(args, updated, strict=True):
                x.copy_(new)
            graph.replay()
            torch.testing.assert_close(outputs, expected, rtol=0, atol=0)
        main.wait_stream(stream)
