# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU scheduling tests; an interpreter substitutes identity communication."""

import copy
import operator
from unittest.mock import patch

import pytest
import torch
from torch import fx

pytest.importorskip("deep_ep")
pytest.importorskip("torch_remat")
import torchtitan.distributed.deepep.deepep  # noqa: F401
from torchtitan.experiments.graph_trainer.deepep_backward_overlap_pass import (
    deepep_backward_overlap_pass,
)
from torchtitan.experiments.graph_trainer.deepep_overlap_pass import (
    _call_target,
    deepep_overlap_pass,
)
from torchtitan.experiments.graph_trainer.ep_pass_utils import ordered_nodes


def _opaque(x):
    return x


def _build_backward_graph(*, effects=False, barrier=None, pair=True):
    graph = fx.Graph()
    x = graph.placeholder("x")
    weight = graph.placeholder("weight")
    grad = graph.placeholder("grad")
    handle = graph.placeholder("handle")
    token = graph.placeholder("token")
    handle.meta["val"] = torch.zeros(1, dtype=torch.int64)
    token.meta["val"] = torch.empty(0)

    def communication(op, args):
        nonlocal token
        if not effects:
            return graph.call_function(op, args)
        call = graph.call_function(
            torch.ops.higher_order.with_effects, (token, op, *args)
        )
        token = graph.call_function(operator.getitem, (call, 0))
        token.meta["val"] = torch.empty(0)
        return call

    combine = communication(torch.ops.deepep.combine_bwd.default, (grad, handle, 4))
    recv_grad = (
        graph.call_function(operator.getitem, (combine, 1)) if effects else combine
    )
    x_t = graph.call_function(torch.ops.aten.t.default, (x,))
    wgrad = graph.call_function(torch.ops.aten.mm.default, (x_t, recv_grad))
    fence = None
    if barrier == "mutation":
        alias = graph.call_function(torch.ops.aten.alias.default, (x,))
        fence = graph.call_function(torch.ops.aten.add_.Scalar, (alias, 1))
    elif barrier == "random":
        fence = graph.call_function(torch.ops.aten.rand_like.default, (x,))
    elif barrier == "collective":
        fence = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, (x,)
        )
    elif barrier == "opaque":
        fence = graph.call_function(_opaque, (x,))
    weight_t = graph.call_function(torch.ops.aten.t.default, (weight,))
    dgrad = graph.call_function(torch.ops.aten.mm.default, (recv_grad, weight_t))
    scores = graph.call_function(torch.ops.aten.sum.dim_IntList, (recv_grad, [1], True))
    dispatch_handle = handle
    if not pair:
        dispatch_handle = graph.call_function(torch.ops.aten.clone.default, (handle,))
    dispatch = communication(
        torch.ops.deepep.dispatch_bwd.default,
        (dgrad, scores, dispatch_handle, 4, 1, torch.float32),
    )
    offset = int(effects)
    dx = graph.call_function(operator.getitem, (dispatch, offset))
    ds = graph.call_function(operator.getitem, (dispatch, offset + 1))
    next_communication = communication(
        torch.ops.deepep.combine_bwd.default, (dx, handle, 4)
    )
    graph.output((dx, ds, wgrad, next_communication))
    dispatch.meta["val"] = ((torch.empty(0),) if effects else ()) + (
        torch.empty(4, 8),
        torch.empty(4, 1),
    )
    for node in graph.nodes:
        node.meta["autograd_backward"] = True
    gm = fx.GraphModule(torch.nn.Module(), graph)
    return gm, {
        "combine": combine,
        "wgrad": wgrad,
        "dgrad": dgrad,
        "scores": scores,
        "dispatch": dispatch,
        "fence": fence,
        "next_communication": next_communication,
    }


class _CommunicationInterpreter(fx.Interpreter):
    """Execute real compute and replace communication with a one-rank identity."""

    def __init__(self, gm):
        super().__init__(gm)
        self.pending = None
        self.events = []

    def call_function(self, target, args, kwargs):
        if target is torch.ops.higher_order.with_effects:
            token, op, *op_args = args
            result = self.call_function(op, tuple(op_args), kwargs)
            return (
                token.clone(),
                *(result if isinstance(result, tuple) else (result,)),
            )
        if target is torch.ops.deepep.launch_dispatch.default:
            assert self.pending is None
            self.pending = tuple(x.clone() for x in args[:3])
            return torch.zeros(1, dtype=torch.int64)
        if target is torch.ops.deepep.wait_dispatch.default:
            assert self.pending is not None
            data, self.pending = self.pending, None
            return *data, torch.tensor([4]), args[3]
        if target is torch.ops.deepep.combine.default:
            assert self.pending is None
            return args[0].clone()
        if target is torch.ops.deepep.combine_bwd.default:
            assert self.pending is None, "DeepEP buffer reused before wait"
            return args[0].clone()
        if target is torch.ops.deepep.dispatch_bwd.default:
            return args[0].clone(), args[1].clone()
        if target is torch.ops.deepep.launch_dispatch_bwd.default:
            assert self.pending is None
            self.events.append("launch")
            self.pending = args[0].clone(), args[1].clone()
            return torch.zeros(1, dtype=torch.int64)
        if target is torch.ops.deepep.wait_dispatch_bwd.default:
            self.events.append("wait")
            assert self.pending is not None
            result, self.pending = self.pending, None
            return result
        if target is torch.ops.aten.mm.default:
            self.events.append("mm")
        return super().call_function(target, args, kwargs)


@pytest.mark.parametrize("effects", [False, True])
def test_weight_gradient_moves_after_launch_with_exact_compute(effects):
    gm, nodes = _build_backward_graph(effects=effects)
    baseline = copy.deepcopy(gm)
    torch.manual_seed(42)
    x = torch.randn(4, 8, requires_grad=True)
    weight = torch.randn(8, 8, requires_grad=True)
    grad = torch.randn(4, 8)
    (x @ weight).backward(grad)
    args = (
        x.detach(),
        weight.detach(),
        grad,
        torch.zeros(1, dtype=torch.int64),
        torch.empty(0),
    )
    expected = _CommunicationInterpreter(baseline).run(*args)

    deepep_backward_overlap_pass(gm)
    interpreter = _CommunicationInterpreter(gm)
    actual = interpreter.run(*args)
    for before, after in zip(expected[:3], actual[:3], strict=True):
        assert torch.equal(before, after)
    assert torch.equal(actual[0], x.grad)
    assert torch.equal(actual[2], weight.grad)
    assert interpreter.events == ["mm", "launch", "mm", "wait"]
    assert interpreter.pending is None

    order = ordered_nodes(gm)
    launch = next(
        n
        for n in gm.graph.nodes
        if _call_target(n) is torch.ops.deepep.launch_dispatch_bwd.default
    )
    assert order[nodes["dgrad"]] < order[launch]
    assert order[nodes["scores"]] < order[launch]
    assert order[launch] < order[nodes["wgrad"]] < order[nodes["dispatch"]]
    assert order[nodes["dispatch"]] < order[nodes["next_communication"]]
    assert launch.meta["autograd_backward"]
    if effects:
        assert launch.meta["val"][1].shape == (1,)
        next_token = nodes["next_communication"].args[0]
        assert next_token.args == (nodes["dispatch"], 0)
    else:
        assert launch.meta["val"].shape == (1,)
    record = gm.meta["deepep_backward_overlap"][0]
    assert "aten.mm.default" in record.filler_targets
    assert record.num_filler == 2  # transpose plus weight-gradient GEMM


@pytest.mark.parametrize("barrier", ["mutation", "random", "collective", "opaque"])
def test_weight_gradient_does_not_cross_barrier(barrier):
    gm, _ = _build_backward_graph(barrier=barrier)
    before = gm.code
    deepep_backward_overlap_pass(gm)
    assert gm.code == before
    assert gm.meta["deepep_backward_overlap"] == []


def test_view_only_suffix_stays_unsplit():
    gm, nodes = _build_backward_graph(barrier="mutation")
    with gm.graph.inserting_before(nodes["dispatch"]):
        unused_view = gm.graph.call_function(
            torch.ops.aten.t.default, (nodes["wgrad"],)
        )
    output = next(n for n in gm.graph.nodes if n.op == "output")
    output.args = ((*output.args[0], unused_view),)
    gm.recompile()
    before = gm.code
    deepep_backward_overlap_pass(gm)
    assert gm.code == before
    assert gm.meta["deepep_backward_overlap"] == []


def test_split_without_scheduling_preserves_compute_order():
    gm, nodes = _build_backward_graph()
    before = list(gm.graph.nodes)
    deepep_backward_overlap_pass(gm, schedule_compute=False)
    assert [node for node in gm.graph.nodes if node in before] == before
    assert gm.meta["deepep_backward_overlap"][0].num_filler == 0
    assert nodes["dispatch"].prev.target is torch.ops.deepep.launch_dispatch_bwd.default


def test_unmatched_handle_is_unchanged(caplog):
    gm, _ = _build_backward_graph(pair=False)
    before = gm.code
    deepep_backward_overlap_pass(gm)
    assert gm.code == before
    assert gm.meta["deepep_backward_overlap"] == []
    assert "no matching combine_bwd" in caplog.text


def test_repeated_pass_does_not_split_again():
    gm, _ = _build_backward_graph(effects=True)
    deepep_backward_overlap_pass(gm)
    before = gm.code
    deepep_backward_overlap_pass(gm)
    assert gm.code == before


@pytest.mark.parametrize("effects", [False, True])
def test_interleaved_independent_chain_keeps_its_order(effects):
    gm, nodes = _build_backward_graph(effects=effects)
    graph = gm.graph
    wait = nodes["dispatch"]
    with graph.inserting_before(wait):
        extra = graph.call_function(torch.ops.aten.neg.default, (nodes["wgrad"],))
    output = next(n for n in graph.nodes if n.op == "output")
    output.args = ((*output.args[0], extra),)
    gm.recompile()
    deepep_backward_overlap_pass(gm)
    record = gm.meta["deepep_backward_overlap"][0]
    order = ordered_nodes(gm)
    launch = next(n for n in graph.nodes if n.name == record.launch)
    assert order[launch] < order[nodes["wgrad"]] < order[extra] < order[wait]
    assert record.num_filler == 3


def _joint_graph(*, effects, layers=2):
    """Stack MoE handles in forward order and consume them in reverse."""
    graph = fx.Graph()
    call = graph.call_function
    x, idx, scores, weight, token = (
        graph.placeholder(name) for name in ("x", "idx", "scores", "weight", "token")
    )
    ep = torch.ops.deepep
    mm = torch.ops.aten.mm.default

    def exchange(op, *args):
        nonlocal token
        if not effects:
            return call(op, args)
        out = call(torch.ops.higher_order.with_effects, (token, op, *args))
        token = call(operator.getitem, (out, 0))
        return out

    def single(out):
        return call(operator.getitem, (out, 1)) if effects else out

    handles = []
    shared = []
    for _ in range(layers):
        pending = single(exchange(ep.launch_dispatch.default, x, idx, scores, 8, 4))
        wait = exchange(ep.wait_dispatch.default, x, idx, scores, pending, 2)
        recv = call(operator.getitem, (wait, int(effects)))
        handle = call(operator.getitem, (wait, 4 + int(effects)))
        handle.meta["val"] = torch.zeros(1, dtype=torch.int64)
        handles.append(handle)
        routed = call(mm, (recv, weight))
        combined = single(exchange(ep.combine.default, routed, handle, True, 4))
        shared.append(call(mm, (x, weight)))
        x = call(torch.ops.aten.add.Tensor, (combined, shared[-1]))

    grad = x
    wgrads = []
    for handle in reversed(handles):
        recv = single(exchange(ep.combine_bwd.default, grad, handle, 4))
        wgrads.append(call(mm, (weight, recv)))
        dx = call(mm, (recv, weight))
        dispatch = exchange(
            ep.dispatch_bwd.default, dx, scores, handle, 4, 1, torch.float32
        )
        dispatch.meta["autograd_backward"] = True
        grad = call(operator.getitem, (dispatch, int(effects)))
    graph.output((x, grad, *wgrads, token))
    return fx.GraphModule(torch.nn.Module(), graph), shared, wgrads


@pytest.mark.parametrize("effects", [False, True])
@pytest.mark.parametrize(
    "forward,backward", [(False, False), (True, False), (False, True), (True, True)]
)
def test_joint_deepep_schedule(effects, forward, backward):
    gm, shared, wgrads = _joint_graph(effects=effects)
    args = (
        torch.randn(4, 4),
        torch.zeros(4, 1, dtype=torch.int64),
        torch.rand(4, 1),
        torch.randn(4, 4),
        torch.empty(0),
    )
    reference = _CommunicationInterpreter(gm).run(*args)
    with patch.object(gm, "recompile", wraps=gm.recompile) as recompile:
        deepep_overlap_pass(gm, args, forward=forward, backward=backward)
        assert recompile.call_count == int(forward or backward)
    gm.graph.lint()
    runner = _CommunicationInterpreter(gm)
    torch.testing.assert_close(runner.run(*args), reference, rtol=0, atol=0)
    assert runner.pending is None

    positions = {n.name: i for i, n in enumerate(gm.graph.nodes)}
    for enabled, key, work in (
        (forward, "deepep_dispatch_overlap", shared),
        (backward, "deepep_backward_overlap", wgrads),
    ):
        if not enabled:
            assert key not in gm.meta
            continue
        for record, node in zip(gm.meta[key], work, strict=True):
            assert record.num_filler == 1
            assert (
                positions[record.launch] < positions[node.name] < positions[record.wait]
            )
    before = gm.code
    deepep_overlap_pass(gm, forward=forward, backward=backward)
    assert gm.code == before
