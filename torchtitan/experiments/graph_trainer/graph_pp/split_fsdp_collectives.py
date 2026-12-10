# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
from copy import deepcopy
from typing import Literal

import torch
import torch.fx as fx
import torch.utils._pytree as pytree
from torch._functorch.partitioners import _extract_graph_with_inputs_outputs
from torch.fx._lazy_graph_module import _make_graph_module

from torchtitan.experiments.graph_trainer.common_utils import (
    PARAMETER_GRADIENT_FQNS_META,
)
from torchtitan.experiments.graph_trainer.debug_utils import tlparse_log_graph_pass
from torchtitan.experiments.graph_trainer.fsdp_patterns import (
    is_all_gather_into_tensor,
    is_reduce_grad_collective,
)
from torchtitan.experiments.graph_trainer.graph_pp.region_utils import (
    eliminate_dead_code_with_region_effects,
    remove_region_side_effect_outputs,
    set_flat_graph_outputs,
)
from torchtitan.experiments.graph_trainer.graph_pp.utils import (
    allow_fx_graph_extraction_of_side_effectful_ops,
    graph_outputs,
    output_names,
    placeholder_names,
    unique_in_order,
)
from torchtitan.experiments.graph_trainer.mutation_utils import (
    is_mutation_node,
    mutation_ordering_deps,
    mutation_write_sets,
    tensor_storages,
)


FSDPExtractionMode = Literal["keep", "cut", "split"]
"""How an FSDP extractor treats the collectives it matches.

- ``keep``: leave them in the compute graph; the input graph is returned.
- ``cut``: remove them from the compute graph only; the collective module is
  ``None``.
- ``split``: remove them from the compute graph and return them as a separate
  collective module.
"""


@dataclasses.dataclass(frozen=True, slots=True)
class FSDPGraphRegions:
    """Strategy-owned unshard and reduce-grad regions of a traced graph.

    Per-output membership prevents peer buckets sharing a buffer from owning
    each other's storage effects. The selected strategy supplies ownership
    independently of the shared extraction algorithm.
    """

    unshard_node_names: frozenset[str]
    unshard_output_names: tuple[str, ...]
    reduce_grad_node_names: frozenset[str]
    reduce_grad_inputs: tuple[tuple[str, str], ...]
    reduce_grad_output_regions: tuple[tuple[str, frozenset[str]], ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class FSDPUnshardExtraction:
    """Graph extraction result for FSDP unshard collectives.

    Attributes:
        unshard_module (fx.GraphModule | None): Graph that turns flat
            parameter inputs into unsharded parameter values, or ``None`` when
            the input graph has no FSDP unshard collective.
        compute_module (fx.GraphModule): Input graph with FSDP unshard
            collectives removed.
        unshard_flat_param_indices (tuple[int, ...]): Flat parameter indices
            consumed by ``unshard_module``.
        unshard_output_names (tuple[str, ...]): ``unshard_module`` output
            names.
        compute_input_names (tuple[str, ...]): ``compute_module``
            placeholder names.
        compute_flat_input_indices (tuple[int, ...]): Flat traced input indices
            for non-parameter inputs still consumed by ``compute_module``.
        num_compute_param_inputs (int): Number of leading ``compute_module``
            inputs supplied by ``unshard_module``.
        compute_output_names (tuple[str, ...]): ``compute_module`` output
            names.
    """

    unshard_module: fx.GraphModule | None
    compute_module: fx.GraphModule
    unshard_flat_param_indices: tuple[int, ...]
    unshard_output_names: tuple[str, ...]
    compute_input_names: tuple[str, ...]
    compute_flat_input_indices: tuple[int, ...]
    num_compute_param_inputs: int
    compute_output_names: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class FSDPReduceGradExtraction:
    """Graph extraction result for FSDP/DDP/HSDP gradient reduction.

    Attributes:
        compute_module (fx.GraphModule): Input graph with reduce-grad
            epilogues removed from parameter-gradient outputs.
        reduce_grad_module (fx.GraphModule | None): Graph that performs
            reduce-grad epilogues for parameter gradients, or ``None`` when
            no epilogue is extracted.
        compute_output_names (tuple[str, ...]): ``compute_module`` output
            names.
        reduce_grad_input_names (tuple[str, ...]): ``reduce_grad_module``
            placeholder names, or empty when ``reduce_grad_module`` is
            ``None``.
        reduction_node_names (frozenset[str]): Nodes owned by the reduction
            epilogue, including when extraction is disabled.
    """

    compute_module: fx.GraphModule
    reduce_grad_module: fx.GraphModule | None
    compute_output_names: tuple[str, ...]
    reduce_grad_input_names: tuple[str, ...]
    reduction_node_names: frozenset[str] = frozenset()


def _copy_parameter_gradient_fqns(source: fx.Node, target: fx.Node) -> None:
    source_fqns = source.meta.get("custom", {}).get(PARAMETER_GRADIENT_FQNS_META, ())
    if not source_fqns:
        return
    target_custom = target.meta.setdefault("custom", {})
    target_fqns = target_custom.get(PARAMETER_GRADIENT_FQNS_META, ())
    if not isinstance(source_fqns, tuple) or not isinstance(target_fqns, tuple):
        raise RuntimeError("Parameter-gradient metadata must be a tuple of FQNs")
    target_custom[PARAMETER_GRADIENT_FQNS_META] = tuple(
        dict.fromkeys((*target_fqns, *source_fqns))
    )


def remove_fsdp_reduction_tail(
    fw_module: fx.GraphModule,
    *,
    reduction_node_names: frozenset[str],
) -> None:
    """Remove backward FSDP reduction nodes copied into the forward graph."""
    if not reduction_node_names:
        return
    # FX preserves mutation-only tails during DCE. The backward graph owns
    # these reduction nodes, so remove dead forward copies before recompiling.
    for node in reversed(list(fw_module.graph.nodes)):
        if node.name in reduction_node_names and not node.users:
            fw_module.graph.erase_node(node)
    fw_module.graph.lint()
    fw_module.recompile()


def _remove_dead_all_gather_launches(graph: fx.Graph) -> None:
    """Remove all-gather branches whose waits were excluded from a subgraph."""
    removable_inputs = set()
    for node in reversed(list(graph.nodes)):
        is_all_gather = is_all_gather_into_tensor(node) or (
            node.op == "call_function"
            and node.target
            == torch.ops._c10d_functional.all_gather_into_tensor_out.default
        )
        if not is_all_gather or node.users:
            continue
        pending = list(node.all_input_nodes)
        while pending:
            input_node = pending.pop()
            if input_node.op == "placeholder" or input_node in removable_inputs:
                continue
            removable_inputs.add(input_node)
            pending.extend(input_node.all_input_nodes)
        graph.erase_node(node)
    for node in reversed(list(graph.nodes)):
        if node in removable_inputs and not node.users:
            graph.erase_node(node)


def _parameter_inputs_needed_after_boundary(
    outputs: tuple[object, ...],
    *,
    boundary_outputs: list[object],
    param_inputs: list[fx.Node],
) -> list[fx.Node]:
    """Find parameter inputs reached without crossing an extracted boundary."""

    boundary_nodes = {
        output for output in boundary_outputs if isinstance(output, fx.Node)
    }
    needed_placeholders: set[fx.Node] = set()
    pending = [output for output in outputs if isinstance(output, fx.Node)]
    visited: set[fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in visited or node in boundary_nodes:
            continue
        visited.add(node)
        if node.op == "placeholder":
            needed_placeholders.add(node)
            continue
        pending.extend(node.all_input_nodes)

    return [
        param_input
        for param_input in param_inputs
        if param_input in needed_placeholders and param_input not in boundary_nodes
    ]


def extract_fsdp_unshard_graph(
    graph_module: fx.GraphModule,
    *,
    num_params: int,
    input_names: tuple[str, ...],
    flat_input_indices: tuple[int, ...],
    side_effect_output_names: tuple[str, ...] = (),
    mode: FSDPExtractionMode = "split",
    regions: FSDPGraphRegions,
) -> FSDPUnshardExtraction:
    """Extract FSDP parameter all-gather chains from a graph.

    Contract:
      unshard(param_shards_and_replicated_params)
        -> unsharded_param_values

      compute(unsharded_param_values, preserved_param_shards, remaining_inputs)
        -> original_outputs

    Flat traced inputs are ordered as params, buffers, then user inputs. Any
    placeholder whose flat input index is less than ``num_params`` is a
    parameter input. Inputs with an all-gather/wait/view chain become unsharded
    values. Replicated or otherwise non-sharded params pass through the unshard
    graph so ``compute`` still receives one value per original parameter input.
    Parameter shards still needed beyond the extracted boundary also pass
    through. This supports both forward-only and joint forward/backward graphs.
    If no all-gather chain exists, extraction is a no-op.

    Args:
        graph_module (fx.GraphModule): Graph containing FSDP unshard chains.
        num_params (int): Number of flat traced inputs that are parameters.
        input_names (tuple[str, ...]): Input graph placeholder names.
        flat_input_indices (tuple[int, ...]): Flat traced input index for each
            graph placeholder.
        side_effect_output_names (tuple[str, ...]): Mutation outputs that may
            move into the unshard graph.
        mode (FSDPExtractionMode): ``keep`` returns the input graph,
            ``cut`` removes the all-gather chains from the compute graph, and
            ``split`` also returns them as ``unshard_module``.

    Returns:
        FSDPUnshardExtraction: Extracted modules and calling-convention
            metadata.

    Raises:
        ValueError: If the provided input metadata does not match the graph
            placeholders.
    """
    if num_params < 0:
        raise ValueError(f"num_params must be non-negative, got {num_params}")

    graph = deepcopy(graph_module.graph)
    placeholders = graph.find_nodes(op="placeholder")
    if len(input_names) != len(placeholders):
        raise ValueError(
            "Input names must match placeholder count: "
            f"{len(input_names)} != {len(placeholders)}"
        )
    if len(flat_input_indices) != len(placeholders):
        raise ValueError(
            "Flat input indices must match placeholder count: "
            f"{len(flat_input_indices)} != {len(placeholders)}"
        )
    if tuple(node.name for node in placeholders) != input_names:
        raise ValueError(
            "Input names must match graph placeholders: "
            f"expected {tuple(node.name for node in placeholders)}, "
            f"got {input_names}"
        )
    invalid_indices = sorted(index for index in flat_input_indices if index < 0)
    if invalid_indices:
        raise ValueError(
            "Flat input indices must be non-negative: " f"{invalid_indices}"
        )
    if mode == "keep":
        return FSDPUnshardExtraction(
            unshard_module=None,
            compute_module=graph_module,
            unshard_flat_param_indices=(),
            unshard_output_names=(),
            compute_input_names=input_names,
            compute_flat_input_indices=flat_input_indices,
            num_compute_param_inputs=0,
            compute_output_names=output_names(graph_module),
        )

    param_inputs: list[fx.Node] = []
    param_flat_indices: list[int] = []
    remaining_inputs: list[fx.Node] = []
    remaining_flat_input_indices: list[int] = []
    for node, flat_index in zip(placeholders, flat_input_indices, strict=True):
        if flat_index < num_params:
            param_inputs.append(node)
            param_flat_indices.append(flat_index)
        else:
            remaining_inputs.append(node)
            remaining_flat_input_indices.append(flat_index)

    nodes_by_name = {node.name: node for node in graph.nodes}
    unshard_outputs = [nodes_by_name[name] for name in regions.unshard_output_names]
    found_collective = bool(unshard_outputs)

    if not found_collective:
        tlparse_log_graph_pass(graph_module, graph_name="fsdp_compute_no_unshard")
        return FSDPUnshardExtraction(
            unshard_module=None,
            compute_module=graph_module,
            unshard_flat_param_indices=(),
            unshard_output_names=(),
            compute_input_names=input_names,
            compute_flat_input_indices=flat_input_indices,
            num_compute_param_inputs=0,
            compute_output_names=output_names(graph_module),
        )

    all_outputs = graph_outputs(graph)
    output_node = graph.find_nodes(op="output")[0]
    graph_output_descs = pytree.arg_tree_leaves(
        output_node.meta.get("desc", [None] * len(all_outputs))
    )
    unshard_output_descs = [None] * len(unshard_outputs)

    with allow_fx_graph_extraction_of_side_effectful_ops(
        {
            torch.ops._c10d_functional.wait_tensor,
            torch.ops._c10d_functional.wait_tensor.default,
        }
    ):
        # Annotated regions: effects that the unshard graph keeps run once,
        # and parameters that compute no longer reads leave its boundary.
        unshard_graph = _extract_graph_with_inputs_outputs(
            graph,
            param_inputs,
            unshard_outputs,
            unshard_output_descs,
            "unshard",
            ignore_must_be_in_fw_bw=True,
        )
        unshard_node_names = regions.unshard_node_names
        compute_outputs_and_descs = remove_region_side_effect_outputs(
            zip(all_outputs, graph_output_descs, strict=True),
            side_effect_output_names=side_effect_output_names,
            region_node_names=unshard_node_names,
        )
        retained_outputs = [output for output, _ in compute_outputs_and_descs]
        unshard_outputs = [
            output
            for output in unshard_outputs
            if output in retained_outputs
            or any(
                user.op != "output" and user.name not in unshard_node_names
                for user in output.users
            )
        ]
        passthrough_param_inputs = _parameter_inputs_needed_after_boundary(
            tuple(retained_outputs),
            boundary_outputs=unshard_outputs,
            param_inputs=param_inputs,
        )
        compute_param_inputs = [*unshard_outputs, *passthrough_param_inputs]
        unshard_nodes_by_name = {node.name: node for node in unshard_graph.nodes}
        unshard_graph_outputs = tuple(
            unshard_nodes_by_name[node.name] for node in compute_param_inputs
        )
        set_flat_graph_outputs(unshard_graph, unshard_graph_outputs)
        eliminate_dead_code_with_region_effects(
            unshard_graph, region_node_names=unshard_node_names
        )
        unshard_graph.lint()
        compute_graph = _extract_graph_with_inputs_outputs(
            graph,
            compute_param_inputs + remaining_inputs,
            [output for output, _ in compute_outputs_and_descs],
            [desc for _, desc in compute_outputs_and_descs],
            "compute_no_unshard",
            ignore_must_be_in_fw_bw=True,
        )
        compute_graph.eliminate_dead_code(
            is_impure_node=lambda node: not (
                node.op == "call_function" and node.name in unshard_node_names
            )
            and node.is_impure()
        )

    # The unshard graph's outputs are compute_param_inputs, under the same names.
    unshard_output_names = tuple(node.name for node in compute_param_inputs)
    unshard_module: fx.GraphModule | None = None
    if mode == "split":
        # Extraction preserves mutation-only backward prefetch launches. They
        # have no wait in the unshard graph and must not run as part of UNSHARD.
        _remove_dead_all_gather_launches(unshard_graph)
        unshard_graph.lint()
        unshard_module = _make_graph_module(graph_module, unshard_graph)
        tlparse_log_graph_pass(unshard_module, graph_name="fsdp_unshard")
    compute_module = _make_graph_module(graph_module, compute_graph)
    tlparse_log_graph_pass(compute_module, graph_name="fsdp_compute_no_unshard")
    return FSDPUnshardExtraction(
        unshard_module=unshard_module,
        compute_module=compute_module,
        unshard_flat_param_indices=tuple(param_flat_indices),
        unshard_output_names=unshard_output_names,
        compute_input_names=placeholder_names(compute_module),
        compute_flat_input_indices=tuple(remaining_flat_input_indices),
        num_compute_param_inputs=len(unshard_output_names),
        compute_output_names=output_names(compute_module),
    )


def _snapshot_deferred_transport_input(
    outputs: list[fx.Node],
    frontier: fx.Node,
    *,
    other_frontiers: frozenset[fx.Node],
    region_node_names: frozenset[str],
    all_region_node_names: frozenset[str],
    effect_deps: dict[fx.Node, set[fx.Node]],
    storages: dict[fx.Node, frozenset[torch.UntypedStorage]],
    writes: dict[fx.Node, set[torch.UntypedStorage]],
    node_order: dict[fx.Node, int],
) -> fx.Node:
    """Preserve a communication-free transport's read before later overwrites."""
    owned: set[fx.Node] = set()
    pending = list(outputs)
    while pending:
        node = pending.pop()
        if node is frontier or node in owned:
            continue
        owned.add(node)
        pending.extend(node.all_input_nodes)
    if any(is_reduce_grad_collective(node) for node in owned):
        return frontier
    pending = [
        dependency
        for node in owned
        for dependency in effect_deps.get(node, ())
        if dependency.name in all_region_node_names
    ]
    while pending:
        node = pending.pop()
        if node is frontier or node in owned:
            continue
        if node.name in all_region_node_names and node.name not in region_node_names:
            raise ValueError(
                "Cannot defer FSDP transport whose storage effects "
                "depend on another gradient region."
            )
        if node in other_frontiers or (
            node.op in ("placeholder", "get_attr")
            and isinstance(node.meta.get("val"), torch.Tensor)
        ):
            raise ValueError(
                "Cannot defer FSDP transport whose storage effects "
                "depend on another gradient input."
            )
        owned.add(node)
        pending.extend(node.all_input_nodes)
        pending.extend(
            dependency
            for dependency in effect_deps.get(node, ())
            if dependency.name in all_region_node_names
        )
    if any(is_reduce_grad_collective(node) for node in owned):
        return frontier
    owned_storages = (
        set().union(*(storages[node] for node in owned)) - storages[frontier]
    )
    if any(
        written & owned_storages
        for node, written in writes.items()
        if node not in owned
    ):
        raise ValueError(
            "Cannot defer communication-free FSDP transport whose output "
            "storage is written outside its region."
        )
    outgoing = {
        node
        for node, dependencies in effect_deps.items()
        if node not in owned and node.op != "output" and dependencies & owned
    }
    if not outgoing:
        return frontier
    if any(is_mutation_node(node) for node in owned):
        raise ValueError(
            "Cannot defer communication-free FSDP transport whose writes "
            "are observed outside its region."
        )
    readers = {
        node
        for node in owned
        if any(
            storages[argument] & storages[frontier] for argument in node.all_input_nodes
        )
    }
    assert readers, "Transport must read its frontier storage"
    if any(
        node_order[node] < max(node_order[reader] for reader in readers)
        for node in outgoing
    ):
        raise ValueError(
            "Cannot defer communication-free FSDP transport across "
            "an intervening input-storage write."
        )
    first_consumer = min(
        (node for node in frontier.users if node in owned), key=node_order.__getitem__
    )
    # A deferred cast must see the value its original execution would read.
    # Snapshot at that read point before a later write overwrites the buffer.
    with frontier.graph.inserting_before(first_consumer):
        snapshot = frontier.graph.call_function(
            torch.ops.aten.clone.default, (frontier,)
        )
        snapshot.meta = deepcopy(frontier.meta)
        snapshot.meta["custom"] = {}
        snapshot.meta["val"] = frontier.meta["val"].clone()
    for node in owned:
        node.replace_input_with(frontier, snapshot)
    return snapshot


def extract_fsdp_reduce_grad_graph(
    graph_module: fx.GraphModule,
    *,
    num_param_grads: int,
    param_grad_output_start: int = 0,
    mode: FSDPExtractionMode = "split",
    regions: FSDPGraphRegions,
) -> FSDPReduceGradExtraction:
    """Extract FSDP/DDP/HSDP reduce-grad epilogues from a graph.

    Contract:
      compute(original_inputs)
        -> leading_outputs, reduce_grad_inputs, trailing_outputs

      reduce_grad(unique_reduce_grad_inputs)
        -> original_param_grad_outputs

    Parameter-gradient outputs begin at ``param_grad_output_start``, permitting
    both backward-only graphs and joint graphs with leading outputs such as
    loss. Parameter-gradient slots that do not end in a
    reduce-scatter/all-reduce chain or an annotated communication-free
    transport are kept in place, including ``None`` slots for unused or
    non-differentiable params. This preserves the one-output-per-param-grad
    calling convention.

    NOTE: The pre-reduce dtype cast remains in ``compute``. This matches
    eager FSDP accumulation with gradient sync disabled, where local grads are
    accumulated in the reduce dtype and reduced once later.

    Args:
        graph_module (fx.GraphModule): Graph containing parameter-gradient
            outputs.
        num_param_grads (int): Number of parameter-gradient output slots.
        param_grad_output_start (int): Index of the first parameter-gradient
            output. Defaults to zero for backward-only graphs.
        mode (FSDPExtractionMode): ``keep`` returns the input graph (still
            reporting ``reduction_node_names``), ``cut`` removes the reduction
            chains from the compute graph, and ``split`` also returns them as
            ``reduce_grad_module``.

    Returns:
        FSDPReduceGradExtraction: Extracted modules and
            calling-convention metadata.

    Raises:
        ValueError: If the parameter-gradient output range is invalid.
    """
    if num_param_grads < 0:
        raise ValueError(f"num_param_grads must be non-negative, got {num_param_grads}")
    if param_grad_output_start < 0:
        raise ValueError(
            "param_grad_output_start must be non-negative, got "
            f"{param_grad_output_start}"
        )

    graph = deepcopy(graph_module.graph)
    placeholders = graph.find_nodes(op="placeholder")
    all_outputs = graph_outputs(graph)
    param_grad_output_end = param_grad_output_start + num_param_grads
    if param_grad_output_end > len(all_outputs):
        if param_grad_output_start == 0:
            raise ValueError(
                "num_param_grads cannot exceed backward output count: "
                f"{num_param_grads} > {len(all_outputs)}"
            )
        raise ValueError(
            "Parameter-gradient output range exceeds graph output count: "
            f"[{param_grad_output_start}, {param_grad_output_end}) with "
            f"{len(all_outputs)} outputs"
        )
    leading_outputs = all_outputs[:param_grad_output_start]
    grad_outputs = all_outputs[param_grad_output_start:param_grad_output_end]
    trailing_outputs = all_outputs[param_grad_output_end:]
    output_node = graph.find_nodes(op="output")[0]
    output_descs = pytree.arg_tree_leaves(
        output_node.meta.get("desc", [None] * len(all_outputs))
    )
    leading_output_descs = output_descs[:param_grad_output_start]
    grad_output_descs = output_descs[param_grad_output_start:param_grad_output_end]
    trailing_output_descs = output_descs[param_grad_output_end:]

    reduce_grad_inputs = []
    reduction_outputs = []
    found_collective = False
    nodes_by_name = {node.name: node for node in graph.nodes}
    annotated_inputs = dict(regions.reduce_grad_inputs)
    output_regions = dict(regions.reduce_grad_output_regions)
    transport_inputs = [
        (
            nodes_by_name[annotated_inputs[output.name]]
            if isinstance(output, fx.Node) and output.name in annotated_inputs
            else None
        )
        for output in grad_outputs
    ]
    effect_deps = mutation_ordering_deps(graph)
    storages = tensor_storages(graph)
    writes = mutation_write_sets(graph, storages)
    node_order = {node: index for index, node in enumerate(graph.nodes)}
    snapshots: dict[tuple[fx.Node, fx.Node | frozenset[str]], fx.Node] = {}
    group_keys = [
        (frontier, output_regions.get(output.name, output))
        if frontier is not None and isinstance(output, fx.Node)
        else None
        for output, frontier in zip(grad_outputs, transport_inputs, strict=True)
    ]
    if mode != "keep":
        output_groups: dict[
            tuple[fx.Node, fx.Node | frozenset[str]], list[fx.Node]
        ] = {}
        for output, key in zip(grad_outputs, group_keys, strict=True):
            if key is not None:
                assert isinstance(output, fx.Node)
                output_groups.setdefault(key, []).append(output)
        frontiers = frozenset(
            transport for transport in transport_inputs if transport is not None
        )
        for key, outputs in output_groups.items():
            frontier, owner = key
            snapshots[key] = _snapshot_deferred_transport_input(
                outputs,
                frontier,
                other_frontiers=frontiers - {frontier},
                region_node_names=(
                    owner
                    if isinstance(owner, frozenset)
                    else regions.reduce_grad_node_names
                ),
                all_region_node_names=regions.reduce_grad_node_names,
                effect_deps=effect_deps,
                storages=storages,
                writes=writes,
                node_order=node_order,
            )
    for grad_output, reduce_grad_input, key in zip(
        grad_outputs, transport_inputs, group_keys, strict=True
    ):
        if reduce_grad_input is not None:
            assert isinstance(grad_output, fx.Node)
            assert key is not None
            reduce_grad_input = snapshots.get(key, reduce_grad_input)
            # For example, before extraction of fsdp reduce grad chain:
            #
            #   cast_grad = grad.to(reduce_dtype)
            #   chunks = torch.split(cast_grad, ...)
            #   padded = torch.nn.functional.pad(chunks[-1], ...)
            #   packed_grad = torch.cat((*chunks[:-1], padded))
            #   grad_output = wait_tensor(reduce_scatter_tensor(packed_grad, ...))
            #   grad_output.meta["parameter_gradient_fqns"] = ("weight",)
            #
            # Everything after cast_grad is extracted, to be executed only once.
            # Copy meta parameter_gradient_fqns for further wgrad fusion matching.
            #
            #   cast_grad.meta["parameter_gradient_fqns"] = ("weight",)
            _copy_parameter_gradient_fqns(grad_output, reduce_grad_input)
            found_collective = True
            reduction_outputs.append((grad_output, frozenset((reduce_grad_input,))))
            reduce_grad_inputs.append(reduce_grad_input)
        else:
            reduce_grad_inputs.append(grad_output)

    if not found_collective:
        tlparse_log_graph_pass(graph_module, graph_name="fsdp_compute_no_reduce_grad")
        return FSDPReduceGradExtraction(
            compute_module=graph_module,
            reduce_grad_module=None,
            compute_output_names=output_names(graph_module),
            reduce_grad_input_names=(),
            reduction_node_names=regions.reduce_grad_node_names,
        )

    reduction_node_names = set(regions.reduce_grad_node_names)
    for grad_output, boundaries in reduction_outputs:
        pending = [grad_output]
        while pending:
            node = pending.pop()
            if not isinstance(node, fx.Node) or node in boundaries:
                continue
            if node.name in reduction_node_names:
                continue
            reduction_node_names.add(node.name)
            pending.extend(node.all_input_nodes)

    if mode == "keep":
        return FSDPReduceGradExtraction(
            compute_module=graph_module,
            reduce_grad_module=None,
            compute_output_names=output_names(graph_module),
            reduce_grad_input_names=(),
            reduction_node_names=frozenset(reduction_node_names),
        )

    _remove_dead_all_gather_launches(graph)
    graph.eliminate_dead_code()
    graph.lint()
    unique_reduce_grad_inputs = unique_in_order(
        input_node
        for input_node in reduce_grad_inputs
        if isinstance(input_node, fx.Node)
    )
    compute_grad_output_descs = [None] * len(reduce_grad_inputs)
    with allow_fx_graph_extraction_of_side_effectful_ops(
        {
            torch.ops._c10d_functional.wait_tensor,
            torch.ops._c10d_functional.wait_tensor.default,
        }
    ):
        compute_graph = _extract_graph_with_inputs_outputs(
            graph,
            placeholders,
            [*leading_outputs, *reduce_grad_inputs, *trailing_outputs],
            [
                *leading_output_descs,
                *compute_grad_output_descs,
                *trailing_output_descs,
            ],
            "compute_no_reduce_grad",
            ignore_must_be_in_fw_bw=True,
        )
        reduce_grad_graph = (
            _extract_graph_with_inputs_outputs(
                graph,
                unique_reduce_grad_inputs,
                list(grad_outputs),
                grad_output_descs,
                "reduce_grad",
                ignore_must_be_in_fw_bw=True,
            )
            if mode == "split"
            else None
        )
        if reduce_grad_graph is not None:
            eliminate_dead_code_with_region_effects(
                reduce_grad_graph, region_node_names=reduction_node_names
            )

    # FX preserves mutation-only tails during DCE. Remove the reduction tail
    # after its inputs become explicit outputs of the backward graph.
    for node in reversed(list(compute_graph.nodes)):
        if node.name in reduction_node_names and not node.users:
            compute_graph.erase_node(node)
    _remove_dead_all_gather_launches(compute_graph)
    compute_graph.lint()

    compute_module = _make_graph_module(graph_module, compute_graph)
    tlparse_log_graph_pass(compute_module, graph_name="fsdp_compute_no_reduce_grad")
    reduce_grad_module: fx.GraphModule | None = None
    if reduce_grad_graph is not None:
        reduce_grad_module = _make_graph_module(graph_module, reduce_grad_graph)
        tlparse_log_graph_pass(reduce_grad_module, graph_name="fsdp_reduce_grad")
    return FSDPReduceGradExtraction(
        compute_module=compute_module,
        reduce_grad_module=reduce_grad_module,
        compute_output_names=output_names(compute_module),
        # The reduction graph's placeholders are the unique reduction inputs.
        reduce_grad_input_names=tuple(node.name for node in unique_reduce_grad_inputs),
        reduction_node_names=frozenset(reduction_node_names),
    )
