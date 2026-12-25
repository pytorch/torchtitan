# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Schedule independent feed-forward branches on a bounded number of CUDA streams."""

import operator

import torch
from torch import fx, nn

# Closed list of pointwise, linear, normalization and view operations. Never
# partition through communication, device copies, random ops or opaque calls.
_ATEN = torch.ops.aten
_ACTIVATIONS = {
    _ATEN.gelu.default,
    _ATEN.gelu_backward.default,
    _ATEN.silu.default,
    _ATEN.silu_backward.default,
}
_LEGAL = _ACTIVATIONS | {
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
        gemms = sum(
            n.target in (_ATEN.mm.default, _ATEN.addmm.default) for n in component
        )
        if gemms < 2 or not any(n.target in _ACTIVATIONS for n in component):
            # E.g. a weight gradient can use the same upstream gradient
            # without reading either branch. Leave it on the caller stream.
            continue
        branches.append([n for n in nodes if n in component])
    return branches if len(branches) >= 2 else []


class _ParallelFFN(nn.Module):
    """One call keeps both the fork and join live under dead code elimination."""

    def __init__(self, groups: list[fx.GraphModule]):
        super().__init__()
        self.groups = nn.ModuleList(groups)
        self.side_streams: tuple[torch.cuda.Stream, ...] = ()

    def _serial(self, args):
        return tuple(
            output
            for group, inputs in zip(self.groups, args, strict=True)
            for output in group(*inputs)
        )

    def forward(self, *args):
        device = args[0][0].device
        if (
            device.type != "cuda"
            or torch.is_grad_enabled()
            or any(t.device != device for inputs in args for t in inputs)
            or any(stream.device != device for stream in self.side_streams)
        ):
            return self._serial(args)
        with torch.cuda.device(device):
            main = torch.cuda.current_stream()
            if not self.side_streams:
                # Allocate on warmup only. Capture without a warmup stays serial.
                if torch.cuda.is_current_stream_capturing():
                    return self._serial(args)
                self.side_streams = tuple(
                    torch.cuda.Stream(device=device)
                    for _ in range(len(self.groups) - 1)
                )
            outputs = []
            for stream in self.side_streams:
                stream.wait_stream(main)
            try:
                for i, stream in enumerate(self.side_streams):
                    with torch.cuda.stream(stream):
                        outputs.extend(self.groups[i](*args[i]))
                main_outputs = self.groups[-1](*args[-1])
            finally:
                # Keep inputs alive until all side reads are ordered before
                # their storage can be reused on the caller stream.
                for stream in self.side_streams:
                    main.wait_stream(stream)
            for tensor in outputs:
                tensor.record_stream(main)
            return (*outputs, *main_outputs)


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


def _replace(gm: fx.GraphModule, nodes: list[fx.Node], max_streams: int) -> bool:
    branches = _branches(nodes)
    if not branches:
        return False
    # Assign whole connected components to streams. Any overflow runs
    # serially on its assigned stream, preserving all dependencies.
    groups: list[list[fx.Node]] = [[] for _ in range(min(max_streams, len(branches)))]
    for i, branch in enumerate(branches):
        groups[i % len(groups)].extend(branch)
    selected = {n for group in groups for n in group}
    nodes = [n for n in nodes if n in selected]
    modules = []
    inputs = []
    outputs = []
    for group in groups:
        module, args, results = _extract(group)
        if not args or not results:
            return False
        modules.append(module)
        inputs.append(args)
        outputs.extend(results)
    boundary = [node for args in inputs for node in args] + outputs
    values = [
        getattr(gm, n.target, None)
        if n.op == "get_attr" and isinstance(n.target, str)
        else n.meta.get("val")
        for n in boundary
    ]
    if any(not isinstance(t, torch.Tensor) for t in values):
        return False
    if len({t.device for t in values}) != 1:
        return False

    graph = gm.graph
    name = f"_parallel_ffn_{nodes[0].name}"
    if hasattr(gm, name):
        return False
    gm.add_module(name, _ParallelFFN(modules))
    with graph.inserting_before(nodes[-1]):
        call = graph.call_module(name, tuple(inputs))
        call.meta["val"] = tuple(n.meta["val"] for n in outputs)
        for i, old in enumerate(outputs):
            result = graph.call_function(operator.getitem, (call, i))
            result.meta = old.meta.copy()
            old.replace_all_uses_with(result)
    for node in reversed(nodes):
        graph.erase_node(node)
    return True


def schedule_parallel_ffn(
    gm: fx.GraphModule, max_scan_nodes: int, max_streams: int
) -> None:
    """Replace only complete, bounded regions. All other FX order is kept."""
    region = []
    count = 0
    for node in list(gm.graph.nodes):
        if node.op == "get_attr":
            continue
        if _eligible(node):
            region.append(node)
            continue
        if 6 <= len(region) <= max_scan_nodes and _replace(gm, region, max_streams):
            count += 1
        region = []
    gm.meta["parallel_ffn"] = count
    if count:
        gm.graph.lint()
        gm.recompile()
