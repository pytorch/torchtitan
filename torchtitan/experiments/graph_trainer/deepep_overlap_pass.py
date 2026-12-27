# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Schedule independent MoE work between a DeepEP dispatch launch and its wait.

Enabling ``compile.deepep_dispatch_overlap`` configures the DeepEP token
dispatcher to give the traced step a ``deepep.launch_dispatch`` node and a
``deepep.wait_dispatch`` node per MoE layer. The launch returns once communication
is queued; the wait blocks the host until the receive counts arrive and then
materializes the received tokens.
Eager code runs the two back to back, so the GPU idles during the host wait.

This pass moves forward work that does not depend on the wait -- in the common
MoE layout the shared experts, which eager code computes after the combine -- in
front of the wait, directly after the launch. The GPU then runs that work while
the dispatch is in flight. It is a scheduler only: no node is added, removed, or
changed, and all other nodes retain their relative order.

Contract
========
For each forward ``wait_dispatch`` node W with launch node L:

* the window is the graph order between L and the first consumer of the output
  of the ``deepep.combine`` node fed by W (the end of the MoE layer);
* filler comes after W, does not depend on W, has no side
  effect (no mutating schema, no DeepEP op, no effect token), and whose inputs
  are either before L or filler themselves, so it is computable before W;
* we stop at mutations except for the private scatter that unpermutes routed
  tokens for the matched combine. Random ops, opaque calls and unrelated
  collectives remain barriers;
* the new order keeps L, then the filler, then W; all other nodes keep their
  relative order.

Backward is untouched: the dispatch backward is one ``dispatch_bwd`` op. The
two-chunk ``ep_overlap`` pass is unrelated; DeepEP's single communication buffer
cannot hold two in-flight dispatches, which is why this pass only sinks waits.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass

import torch
import torch.fx as fx

from torchtitan.experiments.graph_trainer.common_utils import _is_backward_node
from torchtitan.experiments.graph_trainer.ep_pass_utils import ordered_nodes

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeepEPOverlapRecord:
    """What the pass did for one dispatch wait, kept in ``gm.meta``."""

    launch: str
    wait: str
    combine: str
    num_filler: int
    filler_targets: tuple[str, ...]


def _deepep_op(name: str):
    """Return the default overload of a ``deepep::`` op, or None when unregistered."""
    try:
        return getattr(torch.ops.deepep, name).default
    except (AttributeError, RuntimeError):
        return None


def _call_target(node: fx.Node):
    """Return the op a call node runs, looking through ``with_effects``."""
    if node.op != "call_function":
        return None
    if node.target is torch.ops.higher_order.with_effects:
        return node.args[1]
    return node.target


def _op_args(node: fx.Node) -> tuple:
    """Return the op arguments of a call node, looking through ``with_effects``."""
    if node.target is torch.ops.higher_order.with_effects:
        return tuple(node.args[2:])
    return tuple(node.args)


def _value_producer(node: fx.Node) -> fx.Node:
    """Return the call node behind a ``getitem`` of a multi-output op."""
    if node.op == "call_function" and node.target is operator.getitem:
        producer = node.args[0]
        if isinstance(producer, fx.Node):
            return producer
    return node


def _value_users(node: fx.Node) -> list[fx.Node]:
    """Return the consumers of a node's values, looking through tuple unpacking."""
    users: list[fx.Node] = []
    for user in node.users:
        if user.op == "call_function" and user.target is operator.getitem:
            if node.target is torch.ops.higher_order.with_effects and user.args[1] == 0:
                # The effect token is plumbing, not a value.
                continue
            users.extend(user.users)
        else:
            users.append(user)
    return users


def _descendants(node: fx.Node) -> set[fx.Node]:
    result: set[fx.Node] = set()
    stack = list(node.users)
    while stack:
        current = stack.pop()
        if current in result:
            continue
        result.add(current)
        stack.extend(current.users)
    return result


def _is_movable(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target in (
        operator.getitem,
        operator.add,
        operator.sub,
        operator.mul,
        operator.floordiv,
        operator.mod,
        operator.neg,
    ):
        return True
    target = node.target
    return (
        isinstance(target, torch._ops.OpOverload)
        and target.namespace in {"aten", "prims"}
        and not target._schema.is_mutable
        and not node.is_impure()
        and torch.Tag.nondeterministic_seeded not in target.tags
    )


def _is_private_unpermute(
    node: fx.Node, combine: fx.Node, wait_descendants: set[fx.Node]
) -> bool:
    """Recognize the private accumulator in DeepEP's _unpermute_tokens."""
    if (
        node.op != "call_function"
        or node.target is not torch.ops.aten.scatter_add_.default
        or len(node.args) != 4
        or len(node.users) != 1
        or _op_args(combine)[:1] != (node,)
    ):
        return False
    dest, dim, index, src = node.args
    return (
        dim == 0
        and isinstance(dest, fx.Node)
        and dest.op == "call_function"
        and dest.target is torch.ops.aten.zeros.default
        and dest in wait_descendants
        and len(dest.users) == 1
        and dest is not index
        and dest is not src
    )


def _collect_filler(
    window: list[fx.Node],
    *,
    launch: fx.Node,
    wait: fx.Node,
    combine: fx.Node,
    wait_descendants: set[fx.Node],
    order: dict[fx.Node, int],
) -> list[fx.Node]:
    filler: list[fx.Node] = []
    filler_set: set[fx.Node] = set()
    launch_order = order[launch]
    for node in window:
        if order[node] <= order[wait] or node is combine:
            continue
        if _is_backward_node(node):
            break
        if not _is_movable(node):
            # The fresh buffer cannot alias a shared-expert input. Leave its
            # write after wait and keep looking for independent shared work.
            if _is_private_unpermute(node, combine, wait_descendants):
                continue
            break
        if node in wait_descendants:
            continue
        inputs = node.all_input_nodes
        if any(order[inp] > launch_order and inp not in filler_set for inp in inputs):
            continue
        filler.append(node)
        filler_set.add(node)
    return filler


def deepep_dispatch_overlap_pass(
    gm: fx.GraphModule, example_inputs: tuple | None = None
) -> fx.GraphModule:
    """Move wait-independent MoE work between each DeepEP dispatch launch and wait."""
    del example_inputs
    launch_op = _deepep_op("launch_dispatch")
    wait_op = _deepep_op("wait_dispatch")
    combine_op = _deepep_op("combine")
    if launch_op is None or wait_op is None or combine_op is None:
        logger.info("deepep_dispatch_overlap: DeepEP ops are not registered, skipping")
        return gm

    order = ordered_nodes(gm)
    nodes = list(gm.graph.nodes)
    records: list[DeepEPOverlapRecord] = []
    expected: list[tuple[fx.Node, list[fx.Node], fx.Node]] = []
    for wait in nodes:
        if _call_target(wait) is not wait_op or _is_backward_node(wait):
            continue
        launch = _value_producer(_op_args(wait)[3])
        if _call_target(launch) is not launch_op:
            raise ValueError(
                f"deepep_dispatch_overlap: {wait.name} does not consume a "
                f"deepep.launch_dispatch result (got {launch.name})"
            )
        wait_descendants = _descendants(wait)
        combines = [n for n in wait_descendants if _call_target(n) is combine_op]
        if not combines:
            raise ValueError(
                f"deepep_dispatch_overlap: no deepep.combine depends on {wait.name}"
            )
        combine = min(combines, key=order.__getitem__)
        consumers = _value_users(combine)
        if not consumers:
            raise ValueError(f"deepep_dispatch_overlap: {combine.name} has no consumer")
        stop = min(order[n] for n in consumers)
        window = [n for n in nodes if order[launch] < order[n] < stop]
        filler = _collect_filler(
            window,
            launch=launch,
            wait=wait,
            combine=combine,
            wait_descendants=wait_descendants,
            order=order,
        )
        records.append(
            DeepEPOverlapRecord(
                launch=launch.name,
                wait=wait.name,
                combine=combine.name,
                num_filler=len(filler),
                filler_targets=tuple(sorted({str(n.target) for n in filler})),
            )
        )
        if not filler:
            continue
        for node in filler:
            wait.prepend(node)
        expected.append((launch, filler, wait))

    gm.meta["deepep_dispatch_overlap"] = records
    if not expected:
        logger.info(
            "deepep_dispatch_overlap: %d dispatch wait(s), nothing to move",
            len(records),
        )
        return gm

    gm.graph.lint()
    gm.recompile()
    new_order = ordered_nodes(gm)
    for launch, filler, wait in expected:
        first = min(new_order[n] for n in filler)
        last = max(new_order[n] for n in filler)
        if not (new_order[launch] < first and last < new_order[wait]):
            raise ValueError(
                "deepep_dispatch_overlap failed to place filler between "
                f"{launch.name} and {wait.name}"
            )
    logger.info(
        "deepep_dispatch_overlap: moved %d node(s) before %d of %d dispatch wait(s)",
        sum(len(filler) for _, filler, _ in expected),
        len(expected),
        len(records),
    )
    return gm
