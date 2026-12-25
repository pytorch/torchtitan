# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Run two independent feed-forward branches on the caller and a CUDA side stream."""

import operator

import torch
from torch import fx, nn

# Closed list of pointwise, linear, normalization and view operations. Never
# partition through communication, device copies, random ops or opaque calls.
_ATEN = torch.ops.aten
_LEGAL = {
    _ATEN.add.Tensor,
    _ATEN.add.Scalar,
    _ATEN.mul.Tensor,
    _ATEN.mul.Scalar,
    _ATEN.t.default,
    _ATEN.view.default,
    _ATEN._unsafe_view.default,
    _ATEN.transpose.int,
    _ATEN.detach.default,
    _ATEN.clone.default,
    _ATEN.expand.default,
    _ATEN.sum.dim_IntList,
    _ATEN.native_layer_norm.default,
    _ATEN.native_layer_norm_backward.default,
    _ATEN.mm.default,
    _ATEN.addmm.default,
    _ATEN.gelu.default,
    _ATEN.gelu_backward.default,
}


def _eligible(node: fx.Node) -> bool:
    if (
        node.op != "call_function"
        or node.meta.get("custom", {}).get("compile_with_inductor") is not None
    ):
        return False
    if node.target is operator.getitem:
        source = node.args[0]
        return isinstance(source, fx.Node) and source.target in (
            _ATEN.native_layer_norm.default,
            _ATEN.native_layer_norm_backward.default,
        )
    return node.target in _LEGAL and not node.is_impure()


def _branches(nodes: list[fx.Node]) -> list[list[fx.Node]]:
    """Find disconnected components within one bounded pure region."""
    remaining = set(nodes)
    branches = []
    for seed in nodes:
        if seed not in remaining:
            continue
        component = set()
        work = [seed]
        while work:
            node = work.pop()
            if node not in remaining:
                continue
            remaining.remove(node)
            component.add(node)
            work.extend(node.all_input_nodes)
            work.extend(node.users)
        if (
            not any(
                n.target in (_ATEN.gelu.default, _ATEN.gelu_backward.default)
                for n in component
            )
            or sum(
                n.target in (_ATEN.mm.default, _ATEN.addmm.default) for n in component
            )
            < 2
        ):
            # E.g. a weight gradient can use the same upstream gradient
            # without reading either branch. Leave it on the caller stream.
            continue
        if len(branches) == 2:
            return []
        branches.append([n for n in nodes if n in component])
    return branches if len(branches) == 2 else []


class _ParallelFFN(nn.Module):
    """One call keeps both the fork and join live under dead code elimination."""

    def __init__(self, left: fx.GraphModule, right: fx.GraphModule):
        super().__init__()
        self.left = left
        self.right = right
        self.side: torch.cuda.Stream | None = None

    def forward(self, a, b):
        device = a[0].device
        if (
            device.type != "cuda"
            or torch.is_grad_enabled()
            or any(t.device != device for t in (*a, *b))
            or (self.side is not None and self.side.device != device)
        ):
            return self.left(*a) + self.right(*b)
        with torch.cuda.device(device):
            main = torch.cuda.current_stream()
            if self.side is None:
                # GraphTrainer warms up before capture. Never allocate a new
                # stream inside a capture without that warmup.
                if torch.cuda.is_current_stream_capturing():
                    return self.left(*a) + self.right(*b)
                self.side = torch.cuda.Stream(device=device)
            side = self.side
            side.wait_stream(main)
            try:
                with torch.cuda.stream(side):
                    left = self.left(*a)
                right = self.right(*b)
            finally:
                # The arguments stay alive until all side reads are ordered
                # before the next allocation on the caller stream.
                main.wait_stream(side)
            for tensor in left:
                tensor.record_stream(main)
            return left + right


def _extract(nodes: list[fx.Node]):
    graph = fx.Graph()
    refs = {}
    inputs = []
    outputs = []
    members = set(nodes)
    for node in nodes:
        for arg in node.all_input_nodes:
            if arg not in refs:
                refs[arg] = graph.placeholder(arg.name)
                inputs.append(arg)
        refs[node] = graph.node_copy(node, refs.__getitem__)
        if any(user not in members for user in node.users):
            outputs.append(node)
    graph.output(tuple(refs[node] for node in outputs))
    return fx.GraphModule({}, graph), tuple(inputs), outputs


def _replace(gm: fx.GraphModule, nodes: list[fx.Node]) -> bool:
    branches = _branches(nodes)
    if not branches:
        return False
    selected = set(branches[0]) | set(branches[1])
    nodes = [node for node in nodes if node in selected]
    (left, a, x), (right, b, y) = map(_extract, branches)
    if not a or not b or not x or not y:
        return False
    values = [
        getattr(gm, n.target, None)
        if n.op == "get_attr" and isinstance(n.target, str)
        else n.meta.get("val")
        for n in (*a, *b, *x, *y)
    ]
    if any(not isinstance(t, torch.Tensor) for t in values):
        return False
    if len({t.device for t in values}) != 1:
        return False

    graph = gm.graph
    name = f"_parallel_ffn_{nodes[0].name}"
    if hasattr(gm, name):
        return False
    gm.add_module(name, _ParallelFFN(left, right))
    with graph.inserting_before(nodes[-1]):
        pair = graph.call_module(name, (a, b))
        pair.meta["val"] = tuple(n.meta["val"] for n in x + y)
        for i, old in enumerate(x + y):
            result = graph.call_function(operator.getitem, (pair, i))
            result.meta = old.meta.copy()
            old.replace_all_uses_with(result)
    for node in reversed(nodes):
        graph.erase_node(node)
    return True


def schedule_parallel_ffn(gm: fx.GraphModule, max_scan_nodes: int) -> None:
    """Replace only complete, bounded regions. All other FX order is kept."""
    region = []
    count = 0
    for node in list(gm.graph.nodes):
        if node.op == "get_attr":
            continue
        if _eligible(node):
            region.append(node)
            continue
        if 6 <= len(region) <= max_scan_nodes and _replace(gm, region):
            count += 1
        region = []
    gm.meta["parallel_ffn"] = count
    if count:
        gm.graph.lint()
        gm.recompile()
