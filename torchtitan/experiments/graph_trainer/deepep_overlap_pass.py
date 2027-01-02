# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Schedule forward and backward DeepEP windows on the joint FX graph.

The two exchanges have opposite dependence directions. Forward dispatch
already has a launch and wait. Walk forward from the wait, leaving its
consumers in place. Backward combine is still synchronous. Walk backward
from that call, leaving its input producers before the new launch. In both
directions the remaining pure work runs between launch and wait.

Match and plan on the original graph. Keep effect tokens, handle identity
and the single in-flight exchange order intact. The graph uses one compute
stream and DeepEP's own communication stream.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass

import torch
from torch import fx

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


@dataclass(frozen=True)
class DeepEPBackwardOverlapRecord:
    combine_backward: str
    launch: str
    wait: str
    num_filler: int
    filler_targets: tuple[str, ...]


@dataclass(frozen=True)
class _Window:
    """A missing launch denotes an unsplit backward combine."""

    wait: fx.Node
    combine: fx.Node
    launch: fx.Node | None = None
    private_write: fx.Node | None = None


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
    # A single-use view only reshapes the combine output. It stays after the
    # wait, but independent work can still precede its first real consumer.
    while (
        len(users) == 1
        and users[0].target is torch.ops.aten.view.default
        and len(users[0].users) == 1
    ):
        users = list(users[0].users)
    return users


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


def _private_unpermute(
    combine: fx.Node, wait_descendants: set[fx.Node]
) -> fx.Node | None:
    """Find the private scatter feeding combine, possibly through a BF16 cast."""
    node = _op_args(combine)[0]
    if isinstance(node, fx.Node) and node.target is torch.ops.aten._to_copy.default:
        if (
            len(node.users) != 1
            or len(node.args) != 1
            or node.kwargs != {"dtype": torch.bfloat16}
        ):
            return None
        node = node.args[0]
    if (
        not isinstance(node, fx.Node)
        or node.op != "call_function"
        or node.target is not torch.ops.aten.scatter_add_.default
        or len(node.args) != 4
        or len(node.users) != 1
    ):
        return None
    dest, dim, index, src = node.args
    if (
        dim != 0
        or not isinstance(dest, fx.Node)
        or dest.op != "call_function"
        or dest.target is not torch.ops.aten.zeros.default
        or len(dest.users) != 1
        or dest is index
        or dest is src
    ):
        return None
    # A fixed-size accumulator can be allocated before wait. In that case
    # require both the routed rows and their indices to come from this wait.
    if dest not in wait_descendants and not (
        dest.args
        and isinstance(dest.args[0], (list, tuple))
        and all(type(size) is int and size >= 0 for size in dest.args[0])
        and isinstance(index, fx.Node)
        and index in wait_descendants
        and isinstance(src, fx.Node)
        and src in wait_descendants
    ):
        return None
    return node


def _set_new_metadata(node: fx.Node, source: fx.Node, value) -> None:
    node.meta = {
        key: val
        for key, val in source.meta.items()
        if key not in {"val", "tensor_meta", "unbacked_bindings"}
    }
    if "val" in source.meta:
        node.meta["val"] = value


def _has_compute(nodes: list[fx.Node]) -> bool:
    """Return True if any movable node allocates or computes rather than only aliasing."""
    return any(
        isinstance(node.target, torch._ops.OpOverload)
        and bool(node.target._schema.returns)
        and not node.target._schema.returns[0].alias_info
        for node in nodes
    )


def _split_dispatch_backward(gm: fx.GraphModule, wait: fx.Node) -> fx.Node:
    """Keep the original node's output convention while inserting a launch."""
    grad_recv_x, grad_recv_scores, handle_id, num_tokens, num_topk, dtype = _op_args(
        wait
    )
    launch_op = _deepep_op("launch_dispatch_bwd")
    wait_op = _deepep_op("wait_dispatch_bwd")
    assert launch_op is not None and wait_op is not None
    handle_value = handle_id.meta.get("val")
    pending_value = (
        handle_value.new_empty((1,), dtype=torch.int64, device="cpu")
        if isinstance(handle_value, torch.Tensor)
        else None
    )
    launch_args = (grad_recv_x, grad_recv_scores, handle_id)
    sizes = (num_tokens, num_topk, dtype)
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
            wait.args = (next_token, wait_op, grad_recv_x, pending, *sizes)
        else:
            launch = gm.graph.call_function(launch_op, launch_args)
            _set_new_metadata(launch, wait, pending_value)
            wait.target = wait_op
            wait.args = (grad_recv_x, launch, *sizes)
    return launch


def _forward_window(nodes: list[fx.Node], index: int, launch_op, combine_op) -> _Window:
    wait = nodes[index]
    launch = _value_producer(_op_args(wait)[3])
    if _call_target(launch) is not launch_op:
        raise ValueError(
            f"deepep_dispatch_overlap: {wait.name} does not consume a "
            f"deepep.launch_dispatch result (got {launch.name})"
        )

    # Stop at the first reachable combine instead of visiting every subsequent
    # layer and the entire backward graph for each forward dispatch.
    reachable = {wait}
    for pos in range(index + 1, len(nodes)):
        node = nodes[pos]
        if reachable.isdisjoint(node.all_input_nodes):
            continue
        if _call_target(node) is combine_op:
            private_write = _private_unpermute(node, reachable)
            return _Window(wait, node, launch, private_write)
        reachable.add(node)
    raise ValueError(
        f"deepep_dispatch_overlap: no deepep.combine depends on {wait.name}"
    )


def _windows(nodes: list[fx.Node], *, forward: bool, backward: bool) -> list[_Window]:
    launch_op = _deepep_op("launch_dispatch")
    wait_op = _deepep_op("wait_dispatch")
    combine_op = _deepep_op("combine")
    dispatch_bwd = _deepep_op("dispatch_bwd")
    combine_bwd = _deepep_op("combine_bwd")
    if forward and (launch_op is None or wait_op is None or combine_op is None):
        logger.info("DeepEP forward ops are not registered, skipping forward overlap")
        forward = False
    if backward and (dispatch_bwd is None or combine_bwd is None):
        logger.warning(
            "DeepEP backward ops are not registered, skipping backward overlap"
        )
        backward = False

    windows: list[_Window] = []
    combines: dict[fx.Node, fx.Node] = {}
    for index, node in enumerate(nodes):
        target = _call_target(node)
        if forward and target is wait_op and not _is_backward_node(node):
            windows.append(_forward_window(nodes, index, launch_op, combine_op))
        elif backward and target is combine_bwd:
            combines[_op_args(node)[1]] = node
        elif backward and target is dispatch_bwd:
            combine = combines.get(_op_args(node)[2])
            if combine is None:
                logger.warning(
                    "deepep_backward_overlap: no matching combine_bwd for %s", node.name
                )
                continue
            windows.append(_Window(node, combine))
    return windows


def _plan_window(
    window: _Window, nodes: list[fx.Node], order: dict[fx.Node, int]
) -> list[fx.Node]:
    """Propagate the dependency closure outwards from the communication."""
    wait = order[window.wait]
    if window.launch is None:
        # Only the pure suffix after the last barrier may move past launch.
        positions = range(wait - 1, order[window.combine], -1)
        blocked = {window.wait}
    else:
        consumers = _value_users(window.combine)
        if not consumers:
            raise ValueError(
                f"deepep_dispatch_overlap: {window.combine.name} has no consumer"
            )
        positions = range(wait + 1, min(order[user] for user in consumers))
        # Work that needs inputs produced inside the existing launch/wait
        # interval must stay after the wait, just like its direct consumers.
        blocked = set(nodes[order[window.launch] + 1 : wait + 1])

    filler = []
    for pos in positions:
        node = nodes[pos]
        if window.launch is not None and _is_backward_node(node):
            break
        if node is window.combine or node is window.private_write:
            # Cross only the matched combine and its proven private scatter.
            # Neither the write nor its consumers can move.
            blocked.add(node)
            continue
        if not _is_movable(node):
            break
        edges = node.users if window.launch is None else node.all_input_nodes
        if blocked.isdisjoint(edges):
            filler.append(node)
        else:
            blocked.add(node)
    if window.launch is None:
        filler.reverse()
    return filler


def deepep_overlap_pass(
    gm: fx.GraphModule,
    example_inputs: tuple | None = None,
    *,
    forward: bool = True,
    backward: bool = True,
    schedule_backward_compute: bool = True,
) -> fx.GraphModule:
    """Plan both directions together, then apply the schedule and recompile once."""
    del example_inputs
    if not forward and not backward:
        return gm
    order = ordered_nodes(gm)
    nodes = list(order)
    plans: list[tuple[_Window, list[fx.Node]]] = []
    for window in _windows(nodes, forward=forward, backward=backward):
        if window.launch is None and not schedule_backward_compute:
            plans.append((window, []))
            continue
        filler = _plan_window(window, nodes, order)
        if window.launch is None and not _has_compute(filler):
            continue
        plans.append((window, filler))

    forward_records: list[DeepEPOverlapRecord] = []
    backward_records: list[DeepEPBackwardOverlapRecord] = []
    changed: list[tuple[fx.Node, list[fx.Node], fx.Node]] = []
    for window, filler in plans:
        wait = window.wait
        launch = window.launch
        targets = tuple(sorted({str(n.target) for n in filler}))
        if launch is None:
            launch = _split_dispatch_backward(gm, wait)
            backward_records.append(
                DeepEPBackwardOverlapRecord(
                    window.combine.name, launch.name, wait.name, len(filler), targets
                )
            )
        else:
            forward_records.append(
                DeepEPOverlapRecord(
                    launch.name, wait.name, window.combine.name, len(filler), targets
                )
            )
            if not filler:
                continue
        for node in filler:
            wait.prepend(node)
        changed.append((launch, filler, wait))

    if changed:
        gm.graph.lint()
        final = ordered_nodes(gm)
        for launch, filler, wait in changed:
            if not all(final[launch] < final[n] < final[wait] for n in filler):
                raise ValueError(
                    f"deepep_overlap failed to place work between {launch.name} and {wait.name}"
                )
        gm.recompile()
    if forward:
        gm.meta["deepep_dispatch_overlap"] = forward_records
    if backward:
        gm.meta["deepep_backward_overlap"] = backward_records
    logger.info(
        "deepep_overlap: %d forward waits, %d backward splits, %d moved nodes",
        len(forward_records),
        len(backward_records),
        sum(len(filler) for _, filler, _ in changed),
    )
    return gm


def deepep_dispatch_overlap_pass(
    gm: fx.GraphModule, example_inputs: tuple | None = None
) -> fx.GraphModule:
    """Schedule only forward dispatch on graphs with pre-split exchanges."""
    return deepep_overlap_pass(gm, example_inputs, forward=True, backward=False)


def deepep_backward_overlap_pass(
    gm: fx.GraphModule,
    example_inputs: tuple | None = None,
    *,
    schedule_compute: bool = True,
) -> fx.GraphModule:
    """Schedule only backward combine, or split in place for an API-only control."""
    return deepep_overlap_pass(
        gm,
        example_inputs,
        forward=False,
        backward=True,
        schedule_backward_compute=schedule_compute,
    )
