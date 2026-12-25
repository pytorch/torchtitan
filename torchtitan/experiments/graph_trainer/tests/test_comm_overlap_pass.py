# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Functional collective scheduling on model-independent FX graphs."""

import pytest
import torch
from torch import fx

from torchtitan.experiments.graph_trainer.comm_overlap_pass import (
    comm_overlap_pass,
    validate_comm_overlap_config,
)
from torchtitan.experiments.graph_trainer.configs import (
    CommOverlapConfig,
    GraphTrainerCompileConfig,
)

aten = torch.ops.aten
c10d = torch.ops._c10d_functional


def _config(**options):
    return GraphTrainerCompileConfig(
        comm_overlap=CommOverlapConfig(enabled=True, **options)
    )


def _graph(kind="all_reduce", barrier=None):
    graph = fx.Graph()
    x, w = graph.placeholder("x"), graph.placeholder("w")
    call = graph.call_function
    before = call(aten.mm.default, (x, w))
    arg = call(aten.relu.default, (x,))
    if barrier:
        call(barrier, (w,))
    extra = {
        "all_reduce": ("sum", "0"),
        "all_gather_into_tensor": (2, "0"),
        "reduce_scatter_tensor": ("sum", 2, "0"),
        "all_to_all_single": (None, None, "0"),
    }
    launch = call(getattr(c10d, kind).default, (arg, *extra[kind]))
    wait = call(c10d.wait_tensor.default, (launch,))
    first = call(aten.mul.Tensor, (wait, wait))
    second = call(aten.relu.default, (first,))
    if barrier:
        call(barrier, (w,))
    wt = call(aten.t.default, (w,))
    after = call(aten.mm.default, (wt, x))
    graph.output((before, second, after))
    return fx.GraphModule(torch.nn.Module(), graph), launch, wait, before, after


class _LocalCollective(fx.Interpreter):
    def call_function(self, target, args, kwargs):
        if target in (c10d.wait_tensor.default, c10d.all_reduce.default):
            return args[0]
        return super().call_function(target, args, kwargs)


@pytest.mark.parametrize(
    "kind",
    [
        "all_reduce",
        "all_gather_into_tensor",
        "reduce_scatter_tensor",
        "all_to_all_single",
    ],
)
@pytest.mark.parametrize("strategy", ["sink_wait", "hoist_launch", "both"])
def test_communication_windows(kind, strategy):
    gm, launch, wait, before, after = _graph(kind)
    config = _config(strategy=strategy)
    args = (torch.randn(4, 4), torch.randn(4, 4))
    if kind == "all_reduce":
        expected = _LocalCollective(gm).run(*args)
    comm_overlap_pass(gm, compile_config=config)
    gm.graph.lint()
    assert launch.args[0] < launch < wait < next(iter(wait.users))
    assert (launch < before < wait) == (strategy != "sink_wait")
    assert (launch < after < wait) == (strategy != "hoist_launch")
    assert len(gm.meta["comm_overlap"]) == 1
    assert gm.meta["comm_overlap"][0].op == kind
    if kind == "all_reduce":
        actual = _LocalCollective(gm).run(*args)
        for ref, result in zip(expected, actual, strict=True):
            assert torch.equal(ref, result)
    code = gm.code
    comm_overlap_pass(gm, compile_config=config)
    assert gm.code == code


@pytest.mark.parametrize(
    "barrier",
    [aten.relu_.default, aten.rand_like.default, c10d.wait_tensor.default, torch.neg],
)
def test_non_movable_nodes_are_fences(barrier):
    gm, *_ = _graph(barrier=barrier)
    original = gm.code
    comm_overlap_pass(gm, compile_config=_config(strategy="both"))
    assert gm.code == original
    assert not gm.meta["comm_overlap"]


def test_shared_launch_output_is_not_rescheduled():
    gm, launch, wait, *_ = _graph()
    with gm.graph.inserting_after(wait):
        gm.graph.call_function(c10d.wait_tensor.default, (launch,))
    gm.recompile()
    original = gm.code
    comm_overlap_pass(gm, compile_config=_config())
    assert gm.code == original


def test_existing_work_retains_its_inputs():
    gm, launch, wait, before, after = _graph()
    with gm.graph.inserting_before(wait):
        inside = gm.graph.call_function(aten.relu.default, (before,))
    comm_overlap_pass(gm, compile_config=_config(strategy="both"))
    gm.graph.lint()
    assert before < launch < inside < after < wait


def test_target_filter_and_search_limit():
    gm, _, wait, _, after = _graph()
    original = gm.code
    for config in (_config(ops=["reduce_scatter_tensor"]), _config(max_scan_nodes=2)):
        comm_overlap_pass(gm, compile_config=config)
        assert gm.code == original
    comm_overlap_pass(gm, compile_config=_config())
    assert after < wait


@pytest.mark.parametrize(
    "option",
    [
        {"strategy": "bad"},
        {"max_scan_nodes": 0},
        {"ops": ["unknown"]},
        {"parallel_ffn": True, "max_ffn_streams": 1},
    ],
)
def test_invalid_config(option):
    with pytest.raises(ValueError, match="comm_overlap"):
        validate_comm_overlap_config(_config(**option).comm_overlap)
