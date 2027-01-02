# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FX passes that schedule, deduplicate and recompute FlexShard's bucket collectives.

flex_shard annotates every traced unshard and reduce-grad node with ``custom``
metadata: its call ID, parameter FQNs and mesh axes. Collective targets identify
unshards and reductions; call IDs keep interleaved bucket programs together. This module derives three groupings from them:

- A bucket region is the run of nodes that unshards or reduces one bucket
  (``_collect_bucket_regions``). Dedupe, scheduling and GraphPP extraction reuse
  or move whole regions.
- A recompute region is an unshard region that SAC replays in backward as a unit
  (``RECOMPUTE_REGION``, set by ``mark_flex_shard_unshard_recompute_regions_pass``).
- A finish write is a view of a finished gradient bucket. It joins that bucket's
  reduce-grad region.
"""

import copy
import logging
import operator
from collections import defaultdict
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence, Set
from itertools import pairwise
from typing import Literal, TypeVar

import torch
import torch.fx as fx
from flex_shard import (
    FSDP_CALL_ID_META,
    FSDP_MESH_AXIS_NAMES_META,
    FSDP_PARAM_FQNS_META,
)
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import _is_cacheable_effect, CheckpointPolicy

from torchtitan.experiments.graph_trainer.common_utils import (
    _is_backward_node,
    RECOMPUTE_REGION,
)
from torchtitan.experiments.graph_trainer.fsdp_patterns import (
    is_all_gather_into_tensor,
    is_all_reduce,
    is_reduce_grad_collective,
    is_reduce_scatter_tensor,
    is_wait_tensor,
)
from torchtitan.experiments.graph_trainer.graph_pp.split_fsdp_collectives import (
    FSDPGraphRegions,
)
from torchtitan.experiments.graph_trainer.graph_pp.utils import graph_outputs
from torchtitan.experiments.graph_trainer.mutation_utils import (
    base_tensor_for_mutation_target,
    mutation_target_nodes,
    mutation_write_sets,
    tensor_aliases,
    tensor_storages,
)

logger = logging.getLogger(__name__)

_Identity = TypeVar("_Identity", bound=Hashable)


def _has_users_outside_region(node: fx.Node, region_nodes: Collection[fx.Node]) -> bool:
    """Return whether an FX value user is outside ``region_nodes``."""
    return any(user not in region_nodes for user in node.users)


def _try_move_nodes(
    nodes: Sequence[fx.Node],
    anchor: fx.Node,
    *,
    reads: Mapping[fx.Node, Set[_Identity]],
    writes: Mapping[fx.Node, Set[_Identity]],
    before: bool,
) -> bool:
    """Move ``nodes`` (nonempty, in graph order) right before or after ``anchor``.

    Return False, leaving the graph unchanged, when FX edges or the alias-aware
    ``reads``/``writes`` maps forbid the move.
    """
    graph_nodes = tuple(anchor.graph.nodes)
    positions = {node: index for index, node in enumerate(graph_nodes)}
    moving = set(nodes)
    moving_reads = set().union(*(reads[node] for node in nodes))
    moving_writes = set().union(*(writes[node] for node in nodes))
    first = min(positions[anchor], *(positions[node] for node in nodes))
    last = max(positions[anchor], *(positions[node] for node in nodes))
    # FX value edges miss dependencies through aliases. Crossing a write
    # could change an input; crossing a read could expose an unfinished output:
    #   weight = buffer.view(...)  # Shares storage with buffer.
    #   copy_(buffer, source)      # Cannot cross linear(x, weight).
    if any(
        moving_writes & (reads[node] | writes[node]) or writes[node] & moving_reads
        for node in graph_nodes[first : last + 1]
        if node not in moving
    ):
        return False
    if before:
        if any(
            positions[dependency] >= positions[anchor]
            for node in nodes
            for dependency in node.all_input_nodes
            if dependency not in moving
        ):
            return False
        for node in nodes:
            anchor.prepend(node)
    else:
        if any(
            positions[user] <= positions[anchor]
            for node in nodes
            for user in node.users
            if user not in moving
        ):
            return False
        for node in reversed(nodes):
            anchor.append(node)
    return True


def _region_inputs(region: Collection[fx.Node]) -> set[fx.Node]:
    """Set of inputs of region nodes output the region."""
    own = set(region)
    return {
        dependency
        for node in region
        for dependency in node.all_input_nodes
        if dependency not in own
    }


def _collect_bucket_regions(
    graph: fx.Graph,
) -> defaultdict[tuple[Literal["unshard", "reduce_grad"], bool], list[list[fx.Node]]]:
    """Group complete bucket calls, including discontiguous scheduled pieces.

    Forward and backward share call IDs. Existing recompute/chunk ownership
    separates replayed unshards from reductions and from other chunk copies.
    """
    occurrences = defaultdict(list)
    positions = {node: index for index, node in enumerate(graph.nodes)}
    for node in graph.nodes:
        meta = node.meta.get("custom", {})
        if node.op in ("placeholder", "output"):
            continue
        missing = {
            FSDP_CALL_ID_META,
            FSDP_PARAM_FQNS_META,
            FSDP_MESH_AXIS_NAMES_META,
        }.difference(meta)
        if missing and (
            FSDP_CALL_ID_META in meta
            or is_all_gather_into_tensor(node)
            or is_reduce_grad_collective(node)
        ):
            raise ValueError(
                f"FlexShard node {node.name} is missing annotations: {sorted(missing)}"
            )
        if FSDP_CALL_ID_META not in meta:
            continue
        key = (
            meta[FSDP_CALL_ID_META],
            tuple(meta[FSDP_PARAM_FQNS_META]),
            tuple(meta[FSDP_MESH_AXIS_NAMES_META]),
            node.meta.get("autograd_backward", False),
            node.meta.get(RECOMPUTE_REGION)
            if node.meta.get("autograd_backward", False)
            else None,
            node.meta.get("chunk_id", meta.get("chunk_id")),
        )
        occurrences[key].append(node)
    buckets = defaultdict(list)
    reduction_outputs = {}
    for key, region in occurrences.items():
        gathers = [node for node in region if is_all_gather_into_tensor(node)]
        reductions = [node for node in region if is_reduce_grad_collective(node)]
        if gathers and reductions:
            raise ValueError(f"FlexShard call {key[0]} mixes unshard and reduction")
        if gathers:
            action = "unshard"
        elif reductions:
            action = "reduce_grad"
        elif not key[3] or key[4] is not None:
            action = "unshard"
        else:
            # A 1-rank bucket reduces its gradients without a collective.
            action = "reduce_grad"
        buckets[action, key[3]].append(region)
        if reductions:
            first_reduction = min(positions[node] for node in reductions)
            reduction_outputs.update(
                (node, region) for node in region if positions[node] >= first_reduction
            )
    # Autograd may create alias views outside the backward annotation scope.
    # Inherit only from completed reduction values, never from packed inputs.
    for node in graph.nodes:
        meta = node.meta.get("custom", {})
        if FSDP_CALL_ID_META in meta:
            continue
        base = base_tensor_for_mutation_target(node)
        if base is node or base not in reduction_outputs:
            continue
        region = reduction_outputs[base]
        node.meta["custom"] = {**copy.deepcopy(base.meta["custom"]), **meta}
        for key in ("autograd_backward", RECOMPUTE_REGION, "chunk_id"):
            if key in base.meta:
                node.meta[key] = base.meta[key]
        region.append(node)
        reduction_outputs[node] = region
    for regions in buckets.values():
        for region in regions:
            region.sort(key=positions.__getitem__)
    return buckets


def _replay_blocker(
    region: Sequence[fx.Node],
    *,
    nodes: Sequence[fx.Node],
    positions: Mapping[fx.Node, int],
    storages: Mapping[fx.Node, Set[torch.UntypedStorage]],
    writes: Mapping[fx.Node, Set[torch.UntypedStorage]],
) -> str | None:
    """Why SAC cannot replay ``region`` in backward as one group, or None."""
    if any(
        _is_cacheable_effect(node.target)
        or (
            getattr(node.target, "_schema", None) is None
            and node.target is not operator.getitem
        )
        for node in region
    ):
        return "it has an effectful op or an op without a schema"
    owned = set(region)
    outputs = [
        node
        for node in region
        if storages[node] and _has_users_outside_region(node, owned)
    ]
    input_storages = set().union(*(storages[node] for node in _region_inputs(region)))
    output_storages = set().union(*(storages[node] for node in outputs))
    if not outputs:
        return "it has no tensor output"
    if output_storages & input_storages:
        return "its outputs share storage with its inputs"
    if any(writes[node] & input_storages for node in region):
        return "it writes into its inputs"
    if any(
        writes[node] & output_storages
        or (positions[node] > positions[region[-1]] and writes[node] & input_storages)
        for node in nodes
        if node not in owned
    ):
        return "other nodes write into its outputs or, later, its inputs"
    if any(
        not storages[node]
        or any(
            not isinstance(value, torch.Tensor)
            for value in tree_leaves(node.meta.get("val"))
        )
        for node in outputs
    ):
        return "an output is not a tensor"
    return None


def mark_flex_shard_unshard_recompute_regions_pass(
    gm: fx.GraphModule,
    example_inputs: tuple | None = None,
    *,
    policy_fn: Callable[[fx.Node], CheckpointPolicy],
    strict: bool = False,
) -> fx.GraphModule:
    """Mark fresh-storage unshards so SAC replays their initialization together.

    A transformer block's unshard that SAC cannot replay as a group stays
    unmarked, and its buffers stay saved for backward. That costs memory but not
    correctness, unless ``strict`` asks for the buffers to be resharded, in which
    case it raises.

    INPUT:
        gather          # Fetch parameter shards.
        buffer          # Allocate fresh full-parameter storage.
        view(buffer)    # Create a parameter view before its storage is filled.
        copy_(buffer)   # Initialize storage; FX value edges can omit this write.
        forward(view)
        backward(view)

    OUTPUT after SAC:
        gather
        buffer
        view(buffer)
        copy_(buffer)
        forward(view)
        gather_bwd      # Replay the complete marked group.
        buffer_bwd      # Allocate separate backward storage.
        view(buffer_bwd)
        copy_(buffer_bwd)
        backward(view_bwd)
    """
    del example_inputs
    for module in list(gm.modules()):
        if not isinstance(module, fx.GraphModule):
            continue
        nodes = list(module.graph.nodes)
        positions = {node: index for index, node in enumerate(nodes)}
        storages = tensor_storages(module.graph)
        writes = mutation_write_sets(module.graph, storages)
        regions = _collect_bucket_regions(module.graph).get(("unshard", False), ())
        blockers = []
        for index, region in enumerate(regions):
            names = region[0].meta["custom"][FSDP_PARAM_FQNS_META]
            region = [node for node in region if node.op == "call_function"]
            owners = {tuple(name.split(".")[:2]) for name in names}
            if len(owners) != 1:
                continue
            owner = next(iter(owners))
            if len(owner) != 2 or owner[0] != "layers" or not owner[1].isdigit():
                continue
            policy_nodes = []
            for node in region:
                policy_node = copy.copy(node)
                policy_node.meta = dict(
                    node.meta,
                    custom=dict(node.meta["custom"], module_fqn=".".join(owner)),
                )
                policy_nodes.append(policy_node)
            if any(
                policy_fn(node) is CheckpointPolicy.MUST_SAVE
                for node in (*policy_nodes, *region)
            ):
                continue
            blocker = _replay_blocker(
                region,
                nodes=nodes,
                positions=positions,
                storages=storages,
                writes=writes,
            )
            if blocker is not None:
                label = names[0] + (
                    f" and {len(names) - 1} more" if len(names) > 1 else ""
                )
                blockers.append(f"{label} ({blocker})")
                continue
            # Default SAC follows value edges, but mutations like copy_ does not have the edge.
            # We must preserve all mutations. For that we add recompute_region meta,
            # to identify the nodes that have to be remat together with activation node.
            #
            # Example:
            # gathered = all_gather(shard)        # Fetch this bucket's shards.
            # ready = wait_tensor(gathered)       # Complete communication.
            # buffer = empty_like(ready)          # Allocate fresh storage.
            # weight = view(buffer)               # Expose a parameter view.
            # copy_(buffer, ready)                # Fill storage; no value user.
            #
            # Buffer initialization nodes get recompute_region=index.
            owned = set(region)
            for node in region:
                if not storages[node] and _has_users_outside_region(node, owned):
                    continue
                node.meta[RECOMPUTE_REGION] = index
                node.meta["custom"] = dict(
                    node.meta["custom"], module_fqn=".".join(owner)
                )
        if blockers and strict:
            raise ValueError(
                "SAC cannot replay the unshard of these blocks in backward, so they "
                "cannot be resharded after forward. Set "
                "parallelism.storage_sharding.reshard_after_forward='never' to keep them saved: "
                + "; ".join(blockers)
            )
        module.graph.lint()
        module.recompile()
    return gm


def buffers_written_in_forward(gm: fx.GraphModule) -> set[fx.Node]:
    """Buffers that forward in-place ops outside a recompute region write.

    Remat could recreate such a buffer without the write. Backward must reuse
    the saved value:

        buffer = zeros_like(x)               # Saved: holds the written values.
        target = view(buffer, [2, 2])        # Saved: aliases the same storage.
        _foreach_copy_([target], [source])   # Writer; no value edge to a user.
        forward = sin(buffer)                # Reads the initialized buffer.
        backward = mul(forward, x)           # Remat must reuse the saved buffer.
    """
    buffers = set()
    for node in gm.graph.nodes:
        if (
            _is_backward_node(node)
            or not isinstance(node.target, torch._ops.OpOverload)
            or not node.target._schema.is_mutable
            or node.meta.get(RECOMPUTE_REGION) is not None
        ):
            continue
        for target in mutation_target_nodes(node):
            buffers.update((target, base_tensor_for_mutation_target(target)))
    return buffers


def flex_shard_save_nodes(
    gm: fx.GraphModule, *, reshard_after_forward: bool
) -> set[fx.Node]:
    """The nodes SAC must save besides its policy.

    Those are the buffers that forward in-place ops write and, when FSDP does not
    reshard after forward, the unshards that microbatches reuse.
    """
    save = buffers_written_in_forward(gm)
    if not reshard_after_forward:
        save.update(
            node
            for (action, _), regions in _collect_bucket_regions(gm.graph).items()
            if action == "unshard"
            for region in regions
            for node in region
        )
    return save


def _unshard_region_signature(
    region: Sequence[fx.Node],
    *,
    storages: Mapping[fx.Node, Set[torch.UntypedStorage]],
    storage_versions: Mapping[torch.UntypedStorage, int],
) -> Hashable:
    """Describe an unshard program, its input versions, and bucket/chunk metadata.

    Internal nodes use region positions; external inputs use node identity and
    storage write counts. Different internal names can describe the same program.

    INPUT:
        p = placeholder("p")
        gather0 = all_gather(p)     # Region 0.
        ready0 = wait_tensor(gather0)
        gather1 = all_gather(p)     # Region 1 with identical bucket metadata.
        ready1 = wait_tensor(gather1)

    OUTPUT:
        signature0 == signature1   # Same program and unchanged input storage.

    A copy_ to p between the regions changes its version and prevents matching.
    """
    chunk_keys = (
        "chunk_id",
        "chunked_region_fqn",
        "chunked_region_is_backward",
        "chunked_region_producer",
        "chunked_region_role",
    )
    indices = {value: index for index, value in enumerate(region)}

    def _key(value) -> Hashable:
        if isinstance(value, fx.Node):
            if value in indices:
                return ("owned", indices[value])
            return (
                "input",
                value,
                tuple(sorted(storage_versions[storage] for storage in storages[value])),
            )
        if isinstance(value, (tuple, list)):
            return (type(value), tuple(_key(item) for item in value))
        if isinstance(value, dict):
            return tuple((name, _key(item)) for name, item in value.items())
        return value

    return tuple(
        (
            value.op,
            value.target,
            _key(value.args),
            _key(value.kwargs),
            tuple(value.meta.get("custom", {}).get(FSDP_PARAM_FQNS_META, ())),
            tuple(value.meta["custom"][FSDP_MESH_AXIS_NAMES_META]),
            tuple(
                value.meta.get(name, value.meta["custom"].get(name))
                for name in chunk_keys
            ),
        )
        for value in region
    )


def deduplicate_flex_shard_unshard_pass(
    gm: fx.GraphModule, example_inputs: tuple | None = None
) -> fx.GraphModule:
    """FlexShard counterpart of ``deduplicate_fsdp_unshard_chains_pass``.

    Reuse equivalent annotated bucket programs while preserving storage mutations.
    """
    del example_inputs
    for module in gm.modules():
        if not isinstance(module, fx.GraphModule):
            continue
        graph = module.graph
        storages = tensor_storages(graph)
        writes = mutation_write_sets(graph, storages)
        regions = _collect_bucket_regions(graph).get(("unshard", False), [])
        starts = {region[0]: region for region in regions}
        storage_versions = defaultdict(int)
        canonical = {}
        removable = set()
        for node in tuple(graph.nodes):
            if node in starts:
                region = starts[node]
                owned = set(region)
                inputs = _region_inputs(region)
                input_storages = set().union(*(storages[value] for value in inputs))
                region_storages = set().union(*(storages[value] for value in region))
                fresh_storages = region_storages - input_storages
                # Precompiled graphs read an opaque object with get_attr in each region.
                safe = all(
                    (
                        value.op == "get_attr"
                        or getattr(value.target, "_schema", None) is not None
                        or value.target is operator.getitem
                    )
                    and not (writes[value] & input_storages)
                    for value in region
                ) and not any(
                    written & fresh_storages
                    for value, written in writes.items()
                    if value not in owned
                )
                if safe:
                    signature = _unshard_region_signature(
                        region, storages=storages, storage_versions=storage_versions
                    )
                    previous = canonical.setdefault(signature, region)
                    if previous is not region:
                        for duplicate, original in zip(region, previous, strict=True):
                            for user in tuple(duplicate.users):
                                if user not in owned:
                                    user.replace_input_with(duplicate, original)
                        removable.update(region)
            for storage in writes[node]:
                storage_versions[storage] += 1
        if removable:
            graph.eliminate_dead_code(
                is_impure_node=lambda value: value not in removable
                and value.is_impure()
            )
            graph.lint()
            module.recompile()
            logger.info("Removed %s duplicate FlexShard unshard nodes", len(removable))
    return gm


def _reduce_grad_transport_region(
    region: Sequence[fx.Node],
    *,
    aliases: Mapping[fx.Node, Set[Hashable]],
    writes: Mapping[fx.Node, Set[Hashable]],
) -> set[fx.Node]:
    """Keep packing in compute; extract scaling, communication and unpacking.

    Copy-in initializes the packed storage through mutations, so value edges
    alone cannot find the cut. Receive buffers may be allocated before launch,
    and pre-divides of packed storage must remain after microbatch accumulation.
    A 1-rank bucket has no collective: its transport is everything after the
    copy-in, extracted only when it casts to the parameters' gradient dtype.
    """
    launches = [node for node in region if is_reduce_grad_collective(node)]
    assert len(launches) <= 1, "Expected at most one reduction per FlexShard bucket"
    own = set(region)

    def ancestors(seeds):
        result, pending = set(), list(seeds)
        while pending:
            node = pending.pop()
            if node in result or node not in own:
                continue
            result.add(node)
            pending.extend(node.all_input_nodes)
        return result

    if not launches:
        transport = own - ancestors(
            node
            for node in region
            if writes[node]
            and any(
                aliases[value] - writes[node]
                for value in node.all_input_nodes
                if isinstance(value.meta.get("val"), torch.Tensor)
            )
        )
        # Microbatches accumulate in the reduce dtype before these casts. Without
        # them, the unpacked views stay in compute and accumulate there.
        if any(node.target is torch.ops.aten._to_copy.default for node in transport):
            return transport
        return set()
    launch = launches[0]
    input_ancestors = ancestors([launch.args[0]])
    input_aliases = set().union(*(aliases[node] for node in input_ancestors))
    before_launch = region[: region.index(launch)]
    packers = [
        node
        for node in before_launch
        if writes[node] & input_aliases
        and any(
            aliases[value] - writes[node]
            for value in node.all_input_nodes
            if isinstance(value.meta.get("val"), torch.Tensor)
        )
    ]
    prefix = set()
    packed_writes = set()
    if packers:
        packed_aliases = set().union(
            *(writes[node] & input_aliases for node in packers)
        )
        packed_writes = {
            node for node in before_launch if writes[node] & packed_aliases
        }
        last_packer = max(region.index(node) for node in packers)
        prefix = ancestors(
            node for node in packed_writes if region.index(node) <= last_packer
        )
    seeds = [*region[region.index(launch) :], *(packed_writes - prefix)]
    transport, pending = set(), seeds
    while pending:
        node = pending.pop()
        if node in transport or node in prefix or node not in own:
            continue
        transport.add(node)
        pending.extend(node.all_input_nodes)
    return transport


def get_flex_shard_graph_regions(
    gm: fx.GraphModule,
    *,
    param_input_names: tuple[str, ...] | None = None,
    param_grad_outputs: tuple[object, ...] | None = None,
    include_reduce_grad_inputs: bool = True,
) -> FSDPGraphRegions:
    """Find bucket regions, validating the requested extraction boundaries.

    ``param_input_names=None`` leaves unshard eligibility unchecked (keep mode).
    ``include_reduce_grad_inputs=False`` identifies reduction ownership without
    requiring an extractable packed-input boundary.
    """
    unshard_nodes = set()
    reduce_regions = []
    aliases = tensor_aliases(gm.graph)
    writes = mutation_write_sets(gm.graph, aliases)
    for (action, backward), regions in _collect_bucket_regions(gm.graph).items():
        for region in regions:
            if action == "unshard" and not backward:
                if param_input_names is not None:
                    pending = list(_region_inputs(region))
                    visited = set()
                    input_names = set()
                    while pending:
                        node = pending.pop()
                        if node in visited:
                            continue
                        visited.add(node)
                        if node.op == "placeholder":
                            input_names.add(node.name)
                        else:
                            pending.extend(node.all_input_nodes)
                    # A bucket can only be extracted as a whole from its inputs.
                    if not input_names or not input_names <= set(param_input_names):
                        bucket = region[0].meta["custom"][FSDP_PARAM_FQNS_META]
                        raise ValueError(
                            f"FlexShard unshard bucket {bucket} requires parameter "
                            f"inputs only, got {tuple(sorted(input_names))}"
                        )
                unshard_nodes.update(region)
            elif action == "reduce_grad":
                reduce_regions.append(
                    _reduce_grad_transport_region(
                        region, aliases=aliases, writes=writes
                    )
                )
    unshard_outputs = tuple(
        node.name
        for node in gm.graph.nodes
        if node in unshard_nodes
        and isinstance(node.meta.get("val"), torch.Tensor)
        and _has_users_outside_region(node, unshard_nodes)
    )
    packed_inputs = {}
    region_by_node = {}
    for key, region in enumerate(reduce_regions):
        if not region:
            continue
        region_by_node.update((node, key) for node in region)
        if not include_reduce_grad_inputs:
            continue
        inputs = {
            dependency
            for dependency in _region_inputs(region)
            if isinstance(dependency.meta.get("val"), torch.Tensor)
        }
        if len(inputs) != 1:
            raise ValueError(
                f"FlexShard gradient bucket {key} requires one packed input, "
                f"got {tuple(node.name for node in inputs)}"
            )
        packed_inputs[key] = next(iter(inputs))
    output_owners = []
    blocked_owners = set()
    selected_outputs = (
        graph_outputs(gm.graph) if param_grad_outputs is None else param_grad_outputs
    )
    for output in selected_outputs:
        if not isinstance(output, fx.Node):
            continue
        pending = [output]
        visited = set()
        owners = set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            if node in region_by_node:
                owners.add(region_by_node[node])
            else:
                pending.extend(node.all_input_nodes)
        output_owners.append((output, owners))
        if len(owners) > 1:
            if include_reduce_grad_inputs:
                # Chunked loss can reduce the same head separately per chunk.
                # Summing those reduced grads has no single packed-input boundary.
                raise ValueError(
                    f"FlexShard gradient output {output.name} depends on multiple "
                    f"reduction buckets {tuple(sorted(owners))}; cannot extract "
                    "one packed input"
                )
            blocked_owners.update(owners)
    grad_inputs = []
    extracted_owners = set()
    for output, owners in output_owners:
        if len(owners) == 1 and not owners & blocked_owners:
            owner = next(iter(owners))
            if include_reduce_grad_inputs:
                grad_inputs.append((output.name, packed_inputs[owner].name))
            extracted_owners.add(owner)
    return FSDPGraphRegions(
        unshard_node_names=frozenset(node.name for node in unshard_nodes),
        unshard_output_names=unshard_outputs,
        reduce_grad_node_names=frozenset(
            node.name
            for node, owner in region_by_node.items()
            if owner in extracted_owners
        ),
        reduce_grad_inputs=tuple(grad_inputs),
    )


def flex_shard_fsdp_scheduling(
    gm: fx.GraphModule,
    example_inputs: tuple | None = None,
    *,
    bucket_all_gathers: bool = True,
    bucket_reduce_scatters: bool = True,
    bucket_all_reduces: bool = True,
) -> fx.GraphModule:
    """Prefetch one bucket's all-gather and delay one bucket's reduce-scatter wait.

    ``bucket_all_gathers`` enables parameter prefetch;
    ``bucket_reduce_scatters`` and ``bucket_all_reduces`` enable delaying
    gradient-reduction waits.
    Disable a type when its collectives will be extracted and scheduled separately.

    All-gather prefetch. Each move must preserve data dependencies.

    INPUT:
        prepare0        # Allocate and fill bucket 0's communication buffers.
        all_gather0     # Launch bucket 0's all-gather.
        wait0           # Wait for bucket 0's parameters.
        unpack0         # Assemble bucket 0's full parameters.
        compute0        # Run the layer using bucket 0.
        prepare1        # Prepare bucket 1's buffers.
        all_gather1     # Launch bucket 1's all-gather.
        wait1           # Wait for bucket 1's parameters.
        unpack1         # Assemble bucket 1's full parameters.

    OUTPUT:
        prepare0
        all_gather0
        prepare1        # Move preparation together with its launch.
        all_gather1     # Prefetch before bucket 0's wait.
        wait0
        unpack0
        compute0        # Bucket 1's all-gather can overlap this compute.
        wait1
        unpack1

    Reduce-scatter wait delay:

    INPUT:
        pack0           # Pack bucket 0's gradients.
        reduce_scatter0 # Launch bucket 0's gradient reduction.
        wait0           # Wait for bucket 0's reduced gradients.
        unpack0         # Produce bucket 0's local gradient shards.
        backward1       # Compute bucket 1's gradients.
        pack1           # Pack bucket 1's gradients.
        reduce_scatter1 # Launch bucket 1's gradient reduction.
        wait1           # Wait for bucket 1's reduced gradients.
        unpack1         # Produce bucket 1's local gradient shards.

    OUTPUT:
        pack0
        reduce_scatter0
        backward1       # Bucket 0's reduce-scatter can overlap this compute.
        pack1
        reduce_scatter1
        wait0           # Delay until after bucket 1's launch.
        unpack0         # Move unpacking and final gradient casts with its wait.
        wait1
        unpack1
    """

    collective_predicates = {}
    if bucket_all_gathers:
        collective_predicates["unshard"] = is_all_gather_into_tensor
    if bucket_reduce_scatters or bucket_all_reduces:
        collective_predicates["reduce_grad"] = lambda node: (
            bucket_reduce_scatters and is_reduce_scatter_tensor(node)
        ) or (bucket_all_reduces and is_all_reduce(node))

    for module in gm.modules():
        if not isinstance(module, fx.GraphModule):
            continue
        aliases = tensor_aliases(module.graph)
        reads = {
            node: set().union(*(aliases[value] for value in node.all_input_nodes))
            for node in module.graph.nodes
        }
        writes = mutation_write_sets(module.graph, aliases)
        buckets = _collect_bucket_regions(module.graph)
        for (action, _), regions in buckets.items():
            if action not in collective_predicates:
                continue
            launch_wait_pairs = []
            for region in regions:
                launches = [
                    node for node in region if collective_predicates[action](node)
                ]
                if not launches:
                    continue  # Singleton meshes do not communicate.
                assert (
                    len(launches) == 1
                ), "Expected one collective per FlexShard region"
                launch = launches[0]
                waits = [
                    node
                    for node in region
                    if is_wait_tensor(node) and node.args[0] is launch
                ]
                assert len(waits) == 1, "Expected one wait per FlexShard collective"
                wait = waits[0]
                launch_wait_pairs.append(
                    (
                        region[: region.index(launch) + 1],
                        wait,
                        region[region.index(wait) :],
                    )
                )

            for (_, previous_wait, previous_finish), (prepare, _, _) in pairwise(
                launch_wait_pairs
            ):
                if action == "unshard":
                    _try_move_nodes(
                        prepare, previous_wait, reads=reads, writes=writes, before=True
                    )
                else:
                    _try_move_nodes(
                        previous_finish,
                        prepare[-1],
                        reads=reads,
                        writes=writes,
                        before=False,
                    )
        module.graph.lint()
        module.recompile()
    return gm
