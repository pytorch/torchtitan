# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helpers for extracting regions that an FSDP strategy annotated in a graph."""

from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from typing import Any

import torch.fx as fx


def set_flat_graph_outputs(graph: fx.Graph, outputs: Sequence[fx.Node]) -> None:
    """Install graph-local flat outputs and align their output metadata.

    Flat outputs have no tensor-subclass descriptors. Changing args alone
    would leave descriptors, stack traces, and existing values out of sync.

    INPUT:
        weight = ...
        scratch = ...
        output(weight, scratch)  # Two entries in each output metadata sequence.

    OUTPUT for outputs=[weight]:
        weight = ...
        scratch = ...
        output(weight)           # Metadata now describes one output.
    """
    values = tuple(outputs)
    output_node = graph.find_nodes(op="output")[0]
    output_node.args = (values,)
    output_node.meta["desc"] = [None] * len(values)
    output_node.meta["output_stack_traces"] = [
        node.meta.get("stack_trace") for node in values
    ]
    if "val" in output_node.meta:
        output_node.meta["val"] = tuple(node.meta.get("val") for node in values)


def remove_region_side_effect_outputs(
    outputs_and_descs: Iterable[tuple[Any, Any]],
    *,
    side_effect_output_names: Collection[str],
    region_node_names: Collection[str],
) -> list[tuple[Any, Any]]:
    """Remove requested side-effect occurrences owned by an extracted region.

    Remove matching occurrences from the right, preserving the order and
    descriptors of retained outputs. One FX node can also be a user output.

    INPUT with side_effect_output_names=[copied.name]:
        computed = ...
        copied = copy_(...)
        output(computed, copied, copied)  # Last occurrence preserves the effect.

    OUTPUT:
        computed = ...
        copied = copy_(...)
        output(computed, copied)          # Keep the user-visible occurrence.
    """
    remaining_effects = Counter(side_effect_output_names)
    retained = []
    for output, desc in reversed(list(outputs_and_descs)):
        if (
            isinstance(output, fx.Node)
            and remaining_effects[output.name]
            and output.name in region_node_names
        ):
            remaining_effects[output.name] -= 1
        else:
            retained.append((output, desc))
    retained.reverse()
    return retained


def has_users_outside_region(node: fx.Node, region_nodes: Collection[fx.Node]) -> bool:
    """Return whether an FX value user is outside ``region_nodes``."""
    return any(user not in region_nodes for user in node.users)


def eliminate_dead_code_with_region_effects(
    graph: fx.Graph, *, region_node_names: Collection[str]
) -> None:
    """Run FX DCE, retaining required effects from the supplied region.

    Impure call_function nodes in the region and all other impure node types
    remain DCE roots. Live value dependencies are kept normally.
    """
    graph.eliminate_dead_code(
        is_impure_node=lambda node: (
            node.op != "call_function" or node.name in region_node_names
        )
        and node.is_impure()
    )
