# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Helpers for reasoning about tensor storage and schema-declared FX mutations."""

from collections.abc import Hashable, Iterable, Mapping, Set
from typing import Any, TypeVar

import torch
import torch.fx as fx
import torch.utils._pytree as pytree

_Identity = TypeVar("_Identity", bound=Hashable)


def tensor_storages(graph: fx.Graph) -> dict[fx.Node, frozenset[torch.UntypedStorage]]:
    """Map each node to the tensor storages in its existing value metadata."""
    return {
        node: frozenset(
            value.untyped_storage()
            for value in pytree.tree_leaves(node.meta.get("val"))
            if isinstance(value, torch.Tensor)
        )
        for node in graph.nodes
    }


def tensor_aliases(
    graph: fx.Graph,
) -> dict[fx.Node, set[fx.Node | torch.UntypedStorage]]:
    """Identify aliases by value storage and schema-declared view bases."""
    storages = tensor_storages(graph)
    aliases: dict[fx.Node, set[fx.Node | torch.UntypedStorage]] = {}
    for node in graph.nodes:
        base = base_tensor_for_mutation_target(node)
        aliases[node] = {base} | storages[node]
        if base is not node:
            aliases[node] |= aliases[base]
    return aliases


def mutation_write_sets(
    graph: fx.Graph, aliases: Mapping[fx.Node, Set[_Identity]]
) -> dict[fx.Node, set[_Identity]]:
    """Map each node to the supplied identities written by mutable arguments."""
    return {
        node: set().union(*(aliases[target] for target in mutation_target_nodes(node)))
        for node in graph.nodes
    }


def mutation_ordering_deps(graph: fx.Graph) -> dict[fx.Node, set[fx.Node]]:
    """Preserve original read/write order when FX value edges omit mutations.

    For example, ``copy_(buffer, source); mm(x, view(buffer))`` needs an
    ordering edge from the copy to the matrix multiply. A later write must
    also wait for preceding reads, including reads through other aliases.
    """
    # A buffer write may return None, leaving no value edge to its readers.
    # Preserve reads and writes through aliases in their original order.
    aliases = tensor_aliases(graph)
    writes = mutation_write_sets(graph, aliases)
    written_aliases = set().union(*writes.values())
    if not written_aliases:
        return {}
    last_writer: dict[fx.Node | torch.UntypedStorage, fx.Node] = {}
    readers: dict[fx.Node | torch.UntypedStorage, set[fx.Node]] = {}
    deps: dict[fx.Node, set[fx.Node]] = {}
    for node in graph.nodes:
        reads = (
            set().union(*(aliases[value] for value in node.all_input_nodes))
            & written_aliases
        )
        node_deps = set()
        for identity in reads | writes[node]:
            if identity in last_writer:
                node_deps.add(last_writer[identity])
        for identity in writes[node]:
            node_deps.update(readers.pop(identity, ()))
            last_writer[identity] = node
        for identity in reads - writes[node]:
            readers.setdefault(identity, set()).add(node)
        if node_deps:
            deps[node] = node_deps
    return deps


def _schema_and_bound_arguments(
    node: fx.Node,
) -> tuple[Any | None, dict[str, object]]:
    if node.op != "call_function":
        return None, {}
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return None, {}
    bound_arguments: dict[str, object] = {
        str(argument.name): value
        for argument, value in zip(schema.arguments, node.args)
    }
    bound_arguments.update(node.kwargs)
    return schema, bound_arguments


def is_mutation_node(node: fx.Node) -> bool:
    """Return whether ``node`` writes to a schema argument.

    Example::

        Input::
            node: add.out(x, y, out=buffer)

        ->

        Result::
            True
    """

    schema, _ = _schema_and_bound_arguments(node)
    if schema is None:
        return False
    return any(
        argument.alias_info is not None and argument.alias_info.is_write
        for argument in schema.arguments
    )


def mutation_arguments(node: fx.Node) -> dict[str, object]:
    """Return the schema argument names and values written by ``node``.

    Example::

        Input::
            node: add.out(x, y, out=buffer)

        ->

        Result::
            {"out": buffer}
    """

    schema, bound_arguments = _schema_and_bound_arguments(node)
    if schema is None:
        return {}
    return {
        str(argument.name): bound_arguments[str(argument.name)]
        for argument in schema.arguments
        if argument.alias_info is not None
        and argument.alias_info.is_write
        and str(argument.name) in bound_arguments
    }


def replace_mutation_argument(
    node: fx.Node,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    argument_name: str,
    value: object,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Replace a writable argument while preserving its original call binding.

    Example::

        Input::
            node: add.out(x, y, out=buffer)
            args: (x, y)
            kwargs: {"out": buffer}
            argument_name: "out"
            value: previous_add_out

        ->

        Result::
            args: (x, y)
            kwargs: {"out": previous_add_out}
    """

    assert argument_name in mutation_arguments(node)
    if argument_name in node.kwargs:
        kwargs = dict(kwargs)
        kwargs[argument_name] = value
        return args, kwargs

    schema, _ = _schema_and_bound_arguments(node)
    assert schema is not None
    argument_index = next(
        index
        for index, argument in enumerate(schema.arguments)
        if str(argument.name) == argument_name
    )
    assert argument_index < len(args)
    args = tuple(
        value if index == argument_index else arg for index, arg in enumerate(args)
    )
    return args, kwargs


def mutation_target_nodes(node: fx.Node) -> list[fx.Node]:
    """Return FX nodes contained in the schema arguments written by ``node``.

    Example::

        Input::
            node: amp_foreach([x, y], found_inf, inv_scale)

        ->

        Result::
            [x, y, found_inf]
    """

    targets: list[fx.Node] = []
    for value in mutation_arguments(node).values():
        targets.extend(
            leaf for leaf in pytree.tree_leaves(value) if isinstance(leaf, fx.Node)
        )
    return list(dict.fromkeys(targets))


def base_tensor_for_mutation_target(node: fx.Node) -> fx.Node:
    """Return the alias base reached by following schema-declared view aliases.

    Example::

        Input::
            output_view = view(output, [-1])
            node: output_view

        ->

        Result::
            output
    """

    while (
        node.op == "call_function"
        and hasattr(node.target, "is_view")
        and node.target.is_view
    ):
        schema, bound_arguments = _schema_and_bound_arguments(node)
        if schema is None or len(schema.returns) != 1:
            break
        return_alias = schema.returns[0].alias_info
        if return_alias is None:
            break
        return_aliases = set(return_alias.before_set) | set(return_alias.after_set)
        alias_sources: list[fx.Node] = []
        for argument in schema.arguments:
            argument_alias = argument.alias_info
            if argument_alias is None:
                continue
            argument_aliases = set(argument_alias.before_set) | set(
                argument_alias.after_set
            )
            if return_aliases.isdisjoint(argument_aliases):
                continue
            alias_sources.extend(
                leaf
                for leaf in pytree.tree_leaves(bound_arguments.get(argument.name, ()))
                if isinstance(leaf, fx.Node)
            )
        alias_sources = list(dict.fromkeys(alias_sources))
        if len(alias_sources) != 1:
            break
        node = alias_sources[0]
    return node


def mutation_target_bases(node: fx.Node) -> list[fx.Node]:
    """Return alias bases of writable arguments in target order, including duplicates."""
    return [
        base_tensor_for_mutation_target(target)
        for target in mutation_target_nodes(node)
    ]


def mutation_deps(graph: fx.Graph) -> dict[fx.Node, list[fx.Node]]:
    """Map each mutated alias base to its mutation nodes in graph order.

    Example::

        Input::
            buffer = empty(...)
            add_out = add.out(x, y, out=buffer)
            result = cos(buffer)

        ->

        Result::
            {buffer: [add_out]}
    """

    mutation_deps: dict[fx.Node, list[fx.Node]] = {}
    for node in graph.nodes:
        for base in mutation_target_bases(node):
            mutation_deps.setdefault(base, []).append(node)
    return mutation_deps


def node_closure_with_mutations(
    values: Iterable[object], *, backward: bool
) -> set[fx.Node]:
    """Return roots, value dependencies, and one region's writes before each read.

    The forward callable runs the writers that autograd did not tag, and the backward
    callable runs the tagged ones. A writer of the other region is skipped: its
    effect reaches this region as the value it wrote.

    INPUT: values=[result], backward=False
        source = placeholder("source")
        buffer = empty(...)
        alias = view(buffer, ...)
        write = _foreach_copy_([alias], [source])  # Returns None; no edge to result.
        result = sin(alias)                      # Requested root reads the buffer.
        later_write = zero_(buffer)              # After the read; excluded.
        unrelated = cos(source)                  # No dependency path; excluded.

    OUTPUT: closure members shown in graph order; returned as a set.
        source = placeholder("source")           # Needed by the included write.
        buffer = empty(...)
        alias = view(buffer, ...)
        write = _foreach_copy_([alias], [source])  # Included through buffer aliasing.
        result = sin(alias)

    Roots are read at graph end; dependencies are read at their users.
    """
    roots = [value for value in values if isinstance(value, fx.Node)]
    if not roots:
        return set()
    graph = roots[0].graph
    node_positions = {node: index for index, node in enumerate(graph.nodes)}
    writers_by_base = mutation_deps(graph)
    graph_end_position = len(node_positions)
    pending_reads = [(root, graph_end_position) for root in roots]
    visited_reads = set()
    closure = set()
    while pending_reads:
        node, read_position = pending_reads.pop()
        if (node, read_position) in visited_reads:
            continue
        visited_reads.add((node, read_position))
        # Include this callable's writes that happened before the read.
        # Writes from the other callable arrive through the tensor passed between
        # forward and backward; pulling them in here would execute them again.
        for writer in writers_by_base.get(base_tensor_for_mutation_target(node), ()):
            if node_positions[writer] < read_position and (
                bool(writer.meta.get("autograd_backward", False)) == backward
            ):
                pending_reads.append((writer, node_positions[writer]))
        if node not in closure:
            closure.add(node)
            pending_reads.extend(
                (dependency, node_positions[node])
                for dependency in node.all_input_nodes
            )
    return closure
