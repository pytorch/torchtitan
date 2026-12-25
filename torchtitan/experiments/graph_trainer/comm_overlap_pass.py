# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Schedule independent FX work inside communication windows.

Adapters own matching, buffer lifetime and effect tokens. Scheduling only
depends on data dependencies, purity and the order of nodes in the graph.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import fx

if TYPE_CHECKING:
    from torchtitan.experiments.graph_trainer.configs import (
        CommOverlapConfig,
        GraphTrainerCompileConfig,
    )

logger = logging.getLogger(__name__)

# Do not infer purity from the namespace alone. In particular, other
# collectives, RNG, copies into existing storage and opaque calls are fences.
_PURE_ATEN = frozenset(
    [
        "mm",
        "bmm",
        "addmm",
        "_grouped_mm",
        "matmul",
        "linear",
        "t",
        "transpose",
        "view",
        "reshape",
        "permute",
        "detach",
        "alias",
        "slice",
        "select",
        "expand",
        "squeeze",
        "unsqueeze",
        "split",
        "split_with_sizes",
        "chunk",
        "cat",
        "stack",
        "contiguous",
        "clone",
        "add",
        "sub",
        "mul",
        "div",
        "neg",
        "sum",
        "mean",
        "silu",
        "silu_backward",
        "relu",
        "sigmoid",
        "gelu",
        "gelu_backward",
        "rsqrt",
        "pow",
        "where",
        "to",
        "_to_copy",
        "index_select",
        "gather",
        "unsqueeze_copy",
        "view_as",
        "expand_as",
        "flatten",
        "narrow",
        "square",
        "unbind",
        "ne",
        "index",
        "sort",
        "arange",
        "repeat_interleave",
        "cumsum",
        "_fused_rms_norm",
        "linalg_vector_norm",
        "clamp_min",
        "reciprocal",
        "bitwise_not",
    ]
)
_C10D = torch.ops._c10d_functional
_COLLECTIVES = {
    "all_reduce": _C10D.all_reduce.default,
    "all_gather_into_tensor": _C10D.all_gather_into_tensor.default,
    "reduce_scatter_tensor": _C10D.reduce_scatter_tensor.default,
    "all_to_all_single": _C10D.all_to_all_single.default,
}


@dataclass(frozen=True)
class CommOverlapRecord:
    op: str
    launch: str
    wait: str
    from_before: tuple[str, ...]
    from_after: tuple[str, ...]


def _is_pure(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    target = node.target
    if target is operator.getitem:
        source, index = node.args
        return (
            isinstance(index, int)
            and isinstance(source, fx.Node)
            and (
                isinstance(source.meta.get("val"), (tuple, list))
                or source.target is torch.ops.higher_order.with_effects
                or source.target
                in (
                    torch.ops.aten.split.Tensor,
                    torch.ops.aten.unbind.int,
                    torch.ops.aten.sort.stable,
                    torch.ops.aten._fused_rms_norm.default,
                )
            )
        )
    return (
        isinstance(target, torch._ops.OpOverload)
        and target.namespace == "aten"
        and target._schema.name.split("::")[-1] in _PURE_ATEN
        and not target._schema.is_mutable
        and not node.is_impure()
        and torch.Tag.nondeterministic_seeded not in target.tags
    )


def _independent_work(
    launch: fx.Node,
    wait: fx.Node,
    config: CommOverlapConfig,
) -> tuple[list[fx.Node], list[fx.Node]]:
    """Plan a stable partition. An unsplit op is its own launch and wait."""
    before: list[fx.Node] = []
    after: list[fx.Node] = []
    needed = set(launch.all_input_nodes) | set(wait.all_input_nodes)
    node = wait
    while node is not launch:
        node = node.prev
        if node is launch:
            break
        if not _is_pure(node):
            return [], []
        needed.update(node.all_input_nodes)

    if config.strategy in ("hoist_launch", "both"):
        node = launch.prev
        for _ in range(config.max_scan_nodes):
            if not _is_pure(node):
                break
            if node in needed:
                needed.update(node.all_input_nodes)
            else:
                before.append(node)
            node = node.prev
        before.reverse()

    if config.strategy in ("sink_wait", "both"):
        blocked = {launch, wait}
        node = wait.next
        for _ in range(config.max_scan_nodes):
            if not _is_pure(node):
                break
            if blocked.intersection(node.all_input_nodes):
                blocked.add(node)
            else:
                after.append(node)
            node = node.next
    return before, after


def validate_comm_overlap_config(config: CommOverlapConfig) -> None:
    if config.strategy not in ("sink_wait", "hoist_launch", "both"):
        raise ValueError(f"Unknown compile.comm_overlap.strategy: {config.strategy!r}")
    if config.max_scan_nodes < 1:
        raise ValueError("compile.comm_overlap.max_scan_nodes must be positive")
    if config.parallel_ffn and config.max_ffn_streams < 2:
        raise ValueError("compile.comm_overlap.max_ffn_streams must be at least 2")
    unknown = set(config.ops) - _COLLECTIVES.keys() - {"deepep_combine_bwd"}
    if unknown:
        raise ValueError(f"Unknown compile.comm_overlap.ops: {sorted(unknown)}")


def _schedule_windows(gm: fx.GraphModule, config: CommOverlapConfig) -> None:
    from torchtitan.experiments.graph_trainer.deepep_backward_overlap_pass import (
        split_combine_backward,
    )
    from torchtitan.experiments.graph_trainer.deepep_overlap_pass import (
        _call_target,
        _deepep_op,
    )

    collectives = {op: name for name, op in _COLLECTIVES.items() if name in config.ops}
    combine_bwd = (
        _deepep_op("combine_bwd") if "deepep_combine_bwd" in config.ops else None
    )
    records = []
    for wait in list(gm.graph.nodes):
        if wait.op != "call_function":
            continue
        if wait.target is _C10D.wait_tensor.default:
            launch = wait.args[0] if wait.args else wait.kwargs.get("tensor")
            # Only direct, single-use, out-of-place collectives. A view or
            # another consumer could otherwise observe unfinished storage.
            if not isinstance(launch, fx.Node) or len(launch.users) != 1:
                continue
            if not isinstance(launch.target, torch._ops.OpOverload):
                continue
            op = collectives.get(launch.target)
            if op is None:
                continue
        elif combine_bwd is not None and _call_target(wait) is combine_bwd:
            op = "deepep_combine_bwd"
            launch = wait
        else:
            continue

        before, after = _independent_work(launch, wait, config)
        if not any(
            isinstance(n.target, torch._ops.OpOverload)
            and not n.target._schema.returns[0].alias_info
            for n in (*before, *after)
        ):
            continue
        if launch is wait:
            launch = split_combine_backward(gm, wait)
        for node in reversed(before):
            launch.append(node)
        for node in after:
            wait.prepend(node)
        records.append(
            CommOverlapRecord(
                op=op,
                launch=launch.name,
                wait=wait.name,
                from_before=tuple(n.name for n in before),
                from_after=tuple(n.name for n in after),
            )
        )
    if records:
        gm.graph.lint()
        gm.recompile()
    gm.meta["comm_overlap"] = records
    logger.info("Scheduled independent work in %d communication windows", len(records))


def comm_overlap_pass(
    gm: fx.GraphModule,
    example_inputs: tuple | None = None,
    *,
    compile_config: GraphTrainerCompileConfig,
) -> fx.GraphModule:
    """One pipeline entry for legacy DeepEP schedules and generic windows."""
    from torchtitan.experiments.graph_trainer.deepep_backward_overlap_pass import (
        deepep_backward_overlap_pass,
    )
    from torchtitan.experiments.graph_trainer.deepep_overlap_pass import (
        deepep_dispatch_overlap_pass,
    )

    disabled = compile_config.disable_passes
    if (
        compile_config.deepep_dispatch_overlap
        and "deepep_dispatch_overlap_pass" not in disabled
    ):
        gm = deepep_dispatch_overlap_pass(gm, example_inputs)
    if (
        compile_config.deepep_backward_overlap
        and "deepep_backward_overlap_pass" not in disabled
    ):
        gm = deepep_backward_overlap_pass(gm, example_inputs)
    if compile_config.comm_overlap.enabled:
        config = compile_config.comm_overlap
        _schedule_windows(gm, config)
        if config.parallel_ffn:
            from torchtitan.experiments.graph_trainer.parallel_ffn import (
                schedule_parallel_ffn,
            )

            schedule_parallel_ffn(gm, config.max_scan_nodes, config.max_ffn_streams)
    return gm
