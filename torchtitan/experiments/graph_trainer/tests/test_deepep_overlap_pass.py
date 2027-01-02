# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the DeepEP dispatch overlap scheduling pass.

Synthetic FX graphs and symbolic traces use the registered DeepEP ops without
executing communication.
"""

import operator
from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
from torch.fx.experimental.proxy_tensor import make_fx

pytest.importorskip("deep_ep")
from torchtitan.distributed.deepep import deepep
from torchtitan.experiments.graph_trainer.deepep_overlap_pass import (
    deepep_dispatch_overlap_pass,
    deepep_overlap_pass,
)
from torchtitan.experiments.graph_trainer.ep_pass_utils import ordered_nodes


def _build_moe_layer_graph(
    *, mutate_input: bool = False
) -> tuple[fx.GraphModule, dict]:
    """A forward MoE layer in eager order: dispatch, routed experts, combine, shared."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    topk_idx = graph.placeholder("topk_idx")
    topk_scores = graph.placeholder("topk_scores")
    w_routed = graph.placeholder("w_routed")
    w_shared = graph.placeholder("w_shared")
    launch = graph.call_function(
        torch.ops.deepep.launch_dispatch.default, (x, topk_idx, topk_scores, 8, 128)
    )
    wait = graph.call_function(
        torch.ops.deepep.wait_dispatch.default, (x, topk_idx, topk_scores, launch, 2)
    )
    recv_x = graph.call_function(operator.getitem, (wait, 0))
    handle_id = graph.call_function(operator.getitem, (wait, 4))
    routed = graph.call_function(torch.ops.aten.mm.default, (recv_x, w_routed))
    combine = graph.call_function(
        torch.ops.deepep.combine.default, (routed, handle_id, True, 128)
    )
    mutation = None
    if mutate_input:
        mutation = graph.call_function(torch.ops.aten.add_.Scalar, (x, 1))
    shared = graph.call_function(torch.ops.aten.mm.default, (x, w_shared))
    out = graph.call_function(torch.ops.aten.add.Tensor, (combine, shared))
    graph.output(out)
    gm = fx.GraphModule(torch.nn.Module(), graph)
    names = dict(
        launch=launch,
        wait=wait,
        routed=routed,
        combine=combine,
        shared=shared,
        out=out,
        mutation=mutation,
    )
    return gm, names


def test_shared_experts_move_between_launch_and_wait():
    gm, n = _build_moe_layer_graph()
    before = ordered_nodes(gm)
    assert before[n["combine"]] < before[n["shared"]]

    gm = deepep_dispatch_overlap_pass(gm)

    after = ordered_nodes(gm)
    assert after[n["launch"]] < after[n["shared"]] < after[n["wait"]]
    assert after[n["wait"]] < after[n["routed"]] < after[n["combine"]] < after[n["out"]]
    records = gm.meta["deepep_dispatch_overlap"]
    assert len(records) == 1
    assert records[0].num_filler == 1
    assert records[0].filler_targets == ("aten.mm.default",)
    assert len(list(gm.graph.nodes)) == len(before)


def _insert_unpermute(gm, n):
    graph = gm.graph
    with graph.inserting_before(n["combine"]):
        size = graph.call_function(torch.ops.aten.sym_size.int, (n["routed"], 0))
        dest = graph.call_function(torch.ops.aten.zeros.default, ([size, 4],))
        scatter = graph.call_function(
            torch.ops.aten.scatter_add_.default,
            (dest, 0, n["launch"].args[1], n["routed"]),
        )
    n["combine"].replace_input_with(n["routed"], scatter)
    return dest, scatter


def test_shared_branch_crosses_private_unpermute_without_moving_the_write():
    gm, n = _build_moe_layer_graph()
    dest, scatter = _insert_unpermute(gm, n)
    with gm.graph.inserting_before(n["out"]):
        act = gm.graph.call_function(torch.ops.aten.silu.default, (n["shared"],))
        proj = gm.graph.call_function(
            torch.ops.aten.mm.default, (act, n["shared"].args[1])
        )
    n["out"].replace_input_with(n["shared"], proj)
    before = list(gm.graph.nodes)
    deepep_dispatch_overlap_pass(gm)
    gm.graph.lint()
    after = list(gm.graph.nodes)
    branch = [n["shared"], act, proj]
    assert after[after.index(n["launch"]) + 1 : after.index(n["wait"])] == branch
    assert [x for x in after if x not in branch] == [
        x for x in before if x not in branch
    ]
    assert after.index(n["wait"]) < after.index(dest) < after.index(scatter)
    assert gm.meta["deepep_dispatch_overlap"][0].num_filler == 3


@pytest.mark.parametrize(
    "case",
    ["private", "extra_cast_user", "other_dtype", "unrelated_index", "shared_view"],
)
def test_private_scatter_with_static_buffer_cast_and_view(case):
    gm, n = _build_moe_layer_graph()
    graph = gm.graph
    aten = torch.ops.aten
    with graph.inserting_before(n["combine"]):
        index = graph.call_function(operator.getitem, (n["wait"], 1))
        if case == "unrelated_index":
            index = n["launch"].args[1]
        dest = graph.call_function(aten.zeros.default, ([128, 4],))
        scatter = graph.call_function(
            aten.scatter_add_.default, (dest, 0, index, n["routed"])
        )
        dtype = torch.float16 if case == "other_dtype" else torch.bfloat16
        cast = graph.call_function(aten._to_copy.default, (scatter,), {"dtype": dtype})
        if case == "extra_cast_user":
            graph.call_function(aten.alias.default, (cast,))
    n["combine"].replace_input_with(n["routed"], cast)
    with graph.inserting_after(n["combine"]):
        view = graph.call_function(aten.view.default, (n["combine"], [1, -1, 4]))
    n["out"].replace_input_with(n["combine"], view)
    if case == "shared_view":
        with graph.inserting_before(n["out"]):
            graph.call_function(aten.alias.default, (view,))

    deepep_dispatch_overlap_pass(gm)
    graph.lint()
    order = ordered_nodes(gm)
    assert order[n["wait"]] < order[scatter] < order[cast] < order[n["combine"]]
    assert order[n["combine"]] < order[view] < order[n["out"]]
    if case == "private":
        assert order[n["launch"]] < order[n["shared"]] < order[n["wait"]]
    else:
        assert order[view] < order[n["shared"]]


@pytest.mark.parametrize("case", ["external", "alias", "extra_user", "other_write"])
def test_scatter_is_a_barrier_without_a_private_unpermute(case):
    gm, n = _build_moe_layer_graph()
    dest, scatter = _insert_unpermute(gm, n)
    with gm.graph.inserting_before(scatter):
        if case == "external":
            scatter.replace_input_with(dest, n["launch"].args[0])
        elif case == "alias":
            view = gm.graph.call_function(torch.ops.aten.alias.default, (dest,))
            scatter.replace_input_with(dest, view)
        elif case == "extra_user":
            gm.graph.call_function(torch.ops.aten.alias.default, (dest,))
        else:
            gm.graph.call_function(torch.ops.aten.zero_.default, (n["routed"],))
    before = list(gm.graph.nodes)
    deepep_dispatch_overlap_pass(gm)
    assert list(gm.graph.nodes) == before
    assert gm.meta["deepep_dispatch_overlap"][0].num_filler == 0


def test_filler_does_not_cross_a_mutation_of_its_input():
    gm, n = _build_moe_layer_graph(mutate_input=True)
    before = ordered_nodes(gm)

    gm = deepep_dispatch_overlap_pass(gm)

    after = ordered_nodes(gm)
    assert [after[node] for node in n.values()] == [before[node] for node in n.values()]
    records = gm.meta["deepep_dispatch_overlap"]
    assert records[0].num_filler == 0


@pytest.mark.parametrize(
    ("target", "args"),
    [
        (torch.ops.aten.rand_like.default, ()),
        (torch.ops.aten.zero_.default, ()),
        (torch.ops._c10d_functional.all_reduce.default, ("sum", "group")),
    ],
)
def test_filler_does_not_cross_side_effects(target, args):
    gm, n = _build_moe_layer_graph()
    with gm.graph.inserting_before(n["shared"]):
        gm.graph.call_function(target, (n["routed"], *args))
    before = list(gm.graph.nodes)
    deepep_dispatch_overlap_pass(gm)
    assert list(gm.graph.nodes) == before
    assert gm.meta["deepep_dispatch_overlap"][0].num_filler == 0


def test_backward_waits_are_ignored():
    gm, n = _build_moe_layer_graph()
    n["wait"].meta["autograd_backward"] = True
    before = ordered_nodes(gm)

    gm = deepep_dispatch_overlap_pass(gm)

    assert ordered_nodes(gm) == before
    assert gm.meta["deepep_dispatch_overlap"] == []


@pytest.mark.parametrize("do_expand", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_trace_training_layout_through_joint_pass(monkeypatch, do_expand, split):
    monkeypatch.setattr(deepep, "_buffer", SimpleNamespace(num_max_tokens_per_rank=8))

    def step(x, indices, scores, weight, shared):
        recv, _, picks, state = deepep.dispatch_tokens(
            x,
            indices,
            scores,
            2,
            4,
            num_tokens_per_rank=8,
            remat_region_name="test.dispatch",
            recompute=False,
            cuda_graph_compatible=True,  # Grad-enabled training still uses exact counts.
            do_expand=do_expand,
            split_launch_wait=split,
        )
        routed = (recv @ weight) * picks.unsqueeze(1)
        y = deepep.combine_tokens(routed, state) + x @ shared
        return torch.autograd.grad(y.sum(), (x, scores, weight, shared))

    gm = make_fx(step, tracing_mode="symbolic")(
        torch.randn(8, 16, requires_grad=True),
        torch.zeros(8, 2, dtype=torch.long),
        torch.randn(8, 2, requires_grad=True),
        torch.randn(16, 16, requires_grad=True),
        torch.randn(16, 16, requires_grad=True),
    )
    deepep_overlap_pass(gm)
    gm.graph.lint()
    targets = {n.target for n in gm.graph.nodes}
    assert (torch.ops.aten.scatter_add_.default in targets) is not do_expand
    forward = gm.meta["deepep_dispatch_overlap"]
    assert len(forward) == int(split)
    if split:
        assert "aten.mm.default" in forward[0].filler_targets
    (backward,) = gm.meta["deepep_backward_overlap"]
    assert "aten.mm.default" in backward.filler_targets
