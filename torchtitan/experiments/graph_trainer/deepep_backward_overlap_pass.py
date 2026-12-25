# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Overlap the dispatch backward's combine with independent backward compute.

Within one handle's combine-backward / dispatch-backward interval, retain the
dependency closure of the activation and routing-score gradients before the
communication launch. Move the remaining pure compute after that launch and
before its wait. This exposes weight-gradient work without changing derivatives
or creating a second in-flight DeepEP exchange.

Only the suffix after the last side effect is reordered. Mutations, random
operators, collectives, offload operations, and opaque calls are barriers. The
existing ordered-effect chain becomes incoming token -> launch -> wait, so a
later communication cannot reuse DeepEP's buffer before the wait.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass

import torch
from torch import fx

from torchtitan.experiments.graph_trainer.deepep_overlap_pass import (
    _call_target,
    _deepep_op,
    _is_movable,
    _op_args,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeepEPBackwardOverlapRecord:
    combine_backward: str
    launch: str
    wait: str
    num_filler: int
    filler_targets: tuple[str, ...]


def _independent_suffix_nodes(combine: fx.Node, wait: fx.Node) -> list[fx.Node]:
    """Find independent work in one reverse walk up to the last barrier.

    FX graphs are topologically ordered. A dependency found while scanning
    backwards must precede the current node, so no traversal outside the
    movable suffix is necessary.
    """
    needed = set(wait.all_input_nodes)
    filler = []
    node = wait.prev
    while node is not combine and _is_movable(node):
        if node in needed:
            needed.update(node.all_input_nodes)
        else:
            filler.append(node)
        node = node.prev
    filler.reverse()
    return filler


def _set_new_metadata(node: fx.Node, source: fx.Node, value) -> None:
    node.meta = {
        key: val
        for key, val in source.meta.items()
        if key not in {"val", "tensor_meta", "unbacked_bindings"}
    }
    if "val" in source.meta:
        node.meta["val"] = value


def _split_dispatch_backward(gm: fx.GraphModule, wait: fx.Node) -> fx.Node:
    """Keep the original node's output convention while inserting a launch."""
    grad_recv_x, grad_recv_scores, handle_id, num_tokens, num_topk, dtype = _op_args(
        wait
    )
    launch_op = _deepep_op("launch_dispatch_bwd")
    wait_op = _deepep_op("wait_dispatch_bwd")
    assert launch_op is not None and wait_op is not None
    return _split_backward(
        gm,
        wait,
        launch_op,
        wait_op,
        (grad_recv_x, grad_recv_scores, handle_id),
        (num_tokens, num_topk, dtype),
    )


def split_combine_backward(gm: fx.GraphModule, wait: fx.Node) -> fx.Node:
    """Expose the cached gradient dispatch only for a nonempty window."""
    grad, handle_id, rows = _op_args(wait)
    launch_op = _deepep_op("launch_combine_bwd")
    wait_op = _deepep_op("wait_combine_bwd")
    assert launch_op is not None and wait_op is not None
    return _split_backward(gm, wait, launch_op, wait_op, (grad, handle_id), (rows,))


def _split_backward(
    gm: fx.GraphModule,
    wait: fx.Node,
    launch_op: torch._ops.OpOverload,
    wait_op: torch._ops.OpOverload,
    launch_args: tuple,
    sizes: tuple,
) -> fx.Node:
    """Keep the effect token chain and original wait output metadata intact."""
    grad, handle_id = launch_args[0], launch_args[-1]
    handle_value = handle_id.meta.get("val")
    pending_value = (
        handle_value.new_empty((1,), dtype=torch.int64, device="cpu")
        if isinstance(handle_value, torch.Tensor)
        else None
    )
    with gm.graph.inserting_before(wait):
        if wait.target is torch.ops.higher_order.with_effects:
            token = wait.args[0]
            assert isinstance(token, fx.Node)
            launch = gm.graph.call_function(
                torch.ops.higher_order.with_effects, (token, launch_op, *launch_args)
            )
            _set_new_metadata(launch, wait, (token.meta.get("val"), pending_value))
            next_token = gm.graph.call_function(operator.getitem, (launch, 0))
            _set_new_metadata(next_token, wait, token.meta.get("val"))
            pending = gm.graph.call_function(operator.getitem, (launch, 1))
            _set_new_metadata(pending, wait, pending_value)
            wait.args = (next_token, wait_op, grad, pending, *sizes)
        else:
            launch = gm.graph.call_function(launch_op, launch_args)
            _set_new_metadata(launch, wait, pending_value)
            wait.target = wait_op
            wait.args = (grad, launch, *sizes)
    return launch


def deepep_backward_overlap_pass(
    gm: fx.GraphModule,
    example_inputs: tuple | None = None,
    *,
    schedule_compute: bool = True,
) -> fx.GraphModule:
    """Split backward combine and schedule independent compute before its wait.

    ``schedule_compute=False`` splits launch/wait in place for controlled
    comparisons of the asynchronous API separately from the reordering.
    """
    del example_inputs
    dispatch_bwd = _deepep_op("dispatch_bwd")
    combine_bwd = _deepep_op("combine_bwd")
    if dispatch_bwd is None or combine_bwd is None:
        logger.warning("deepep_backward_overlap: DeepEP ops are not registered")
        return gm

    records: list[DeepEPBackwardOverlapRecord] = []
    combines: dict[fx.Node, fx.Node] = {}
    for wait in list(gm.graph.nodes):
        target = _call_target(wait)
        if target is combine_bwd:
            combines[_op_args(wait)[1]] = wait
            continue
        if target is not dispatch_bwd:
            continue
        handle = _op_args(wait)[2]
        combine = combines.get(handle)
        if combine is None:
            logger.warning(
                "deepep_backward_overlap: no matching combine_bwd for %s",
                wait.name,
            )
            continue
        filler = _independent_suffix_nodes(combine, wait) if schedule_compute else []
        launch = _split_dispatch_backward(gm, wait)
        # The dependency chain already precedes launch. Only move the filler.
        for node in filler:
            wait.prepend(node)
        records.append(
            DeepEPBackwardOverlapRecord(
                combine_backward=combine.name,
                launch=launch.name,
                wait=wait.name,
                num_filler=len(filler),
                filler_targets=tuple(sorted({str(node.target) for node in filler})),
            )
        )
    gm.graph.lint()
    gm.recompile()
    gm.meta["deepep_backward_overlap"] = records
    logger.info(
        "deepep_backward_overlap: split %d combine(s), moved %d compute node(s)",
        len(records),
        sum(record.num_filler for record in records),
    )
    return gm
