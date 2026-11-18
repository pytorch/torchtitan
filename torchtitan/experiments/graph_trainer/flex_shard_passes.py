# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FX passes that schedule, deduplicate and recompute FlexShard's bucket collectives."""

import copy
import logging
import operator
from collections import defaultdict
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence, Set
from itertools import pairwise
from typing import Literal, TypeVar

import torch
import torch.fx as fx
import torch.utils._pytree as pytree
from flex_shard import (
    FLEX_SHARD_META_ACTION,
    FLEX_SHARD_META_MESH_AXIS_NAMES,
    FLEX_SHARD_META_PARAM_FQNS,
    FLEX_SHARD_META_PHASE,
)
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import _is_cacheable_effect, CheckpointPolicy

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import (
    get_fsdp_reshard_after_forward_policy,
)
from torchtitan.experiments.graph_trainer.common_utils import (
    _is_backward_node,
    RECOMPUTE_REGION,
)
from torchtitan.experiments.graph_trainer.fsdp_patterns import (
    is_all_gather_into_tensor,
    is_reduce_grad_collective,
    is_reduce_scatter_tensor,
    is_wait_tensor,
)
from torchtitan.experiments.graph_trainer.graph_pp.split_fsdp_collectives import (
    FSDPGraphRegions,
)
from torchtitan.experiments.graph_trainer.graph_pp.utils import (
    graph_outputs,
    has_users_outside_region,
)
from torchtitan.experiments.graph_trainer.mutation_utils import (
    base_tensor_for_mutation_target,
    mutation_target_nodes,
)

logger = logging.getLogger(__name__)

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


def mutation_write_sets(
    graph: fx.Graph, aliases: Mapping[fx.Node, Set[_Identity]]
) -> dict[fx.Node, set[_Identity]]:
    """Map each node to the supplied identities written by mutable arguments."""
    return {
        node: set().union(*(aliases[target] for target in mutation_target_nodes(node)))
        for node in graph.nodes
    }


def can_swap_a_and_b_read_write_check(
    *,
    reads_a: Set[_Identity],
    writes_a: Set[_Identity],
    reads_b: Set[_Identity],
    writes_b: Set[_Identity],
) -> bool:
    """Return whether A and B can swap without read/write conflicts."""
    # weight = buffer.view(...)  # Shares storage with buffer.
    # copy_(buffer, source)      # A writes that storage.
    # linear(x, weight)          # B reads it, so A and B cannot swap.
    return not (writes_a & (reads_b | writes_b) or writes_b & reads_a)


def _try_move_nodes(
    nodes: Sequence[fx.Node],
    anchor: fx.Node,
    *,
    reads: Mapping[fx.Node, Set[_Identity]],
    writes: Mapping[fx.Node, Set[_Identity]],
    before: bool,
) -> bool:
    graph_nodes = tuple(anchor.graph.nodes)
    positions = {node: index for index, node in enumerate(graph_nodes)}
    moving = set(nodes)
    moving_reads = set().union(*(reads[node] for node in nodes))
    moving_writes = set().union(*(writes[node] for node in nodes))
    first = min(positions[anchor], *(positions[node] for node in nodes))
    last = max(positions[anchor], *(positions[node] for node in nodes))
    # FX value edges miss dependencies through aliases. Crossing a write
    # could change an input; crossing a read could expose an unfinished output.
    if not all(
        can_swap_a_and_b_read_write_check(
            reads_a=moving_reads,
            writes_a=moving_writes,
            reads_b=reads[node],
            writes_b=writes[node],
        )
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


def try_move_nodes_before(
    nodes: Sequence[fx.Node],
    anchor: fx.Node,
    *,
    reads: Mapping[fx.Node, Set[_Identity]],
    writes: Mapping[fx.Node, Set[_Identity]],
) -> bool:
    """Hoist a node group before anchor while preserving its internal order.

    Nodes must be nonempty, in graph order, and after anchor in the same graph.
    Return False without graph changes if FX or supplied mutation dependencies
    block the move. Read/write maps stay valid; node positions refresh per call.

    INPUT:
        wait0
        compute0
        prepare1
        launch1

    OUTPUT when movement is allowed:
        prepare1  # Move the full preparation group with its launch.
        launch1
        wait0
        compute0
    """
    return _try_move_nodes(nodes, anchor, reads=reads, writes=writes, before=True)


def try_move_nodes_after(
    nodes: Sequence[fx.Node],
    anchor: fx.Node,
    *,
    reads: Mapping[fx.Node, Set[_Identity]],
    writes: Mapping[fx.Node, Set[_Identity]],
) -> bool:
    """Sink a node group after anchor while preserving its internal order.

    Nodes must be nonempty, in graph order, and before anchor in the same graph.
    Return False without graph changes if FX or supplied mutation dependencies
    block the move. Read/write maps stay valid; node positions refresh per call.

    INPUT:
        launch0
        wait0
        unpack0
        backward1
        launch1

    OUTPUT when movement is allowed:
        launch0
        backward1
        launch1
        wait0    # Delay completion together with its output assembly.
        unpack0
    """
    return _try_move_nodes(nodes, anchor, reads=reads, writes=writes, before=False)


def _region_inputs(region: Collection[fx.Node]) -> set[fx.Node]:
    """Set of inputs of region nodes output the region."""
    own = set(region)
    return {
        dependency
        for node in region
        for dependency in node.all_input_nodes
        if dependency not in own
    }


def _annotate_reduce_grad_finish_writes(graph: fx.Graph) -> None:
    """Annotate the nodes that use a reduce-grad bucket's finished gradients.

    Their metadata is the bucket's, so they stay in its region.
    """
    for node in graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        meta = node.meta.get("custom", {})
        if FLEX_SHARD_META_ACTION in meta:
            continue
        base_meta = base_tensor_for_mutation_target(node).meta.get("custom", {})
        if (
            base_meta.get(FLEX_SHARD_META_ACTION) == "reduce_grad"
            and base_meta.get(FLEX_SHARD_META_PHASE) == "finish"
        ):
            node.meta["custom"] = {**copy.deepcopy(base_meta), **meta}


def _collect_bucket_regions(
    graph: fx.Graph,
) -> defaultdict[tuple[Literal["unshard", "reduce_grad"], bool], list[list[fx.Node]]]:
    """
    Collect bucket regions based on fx nodes custom meta, propagated from flex_shard.
    """
    buckets = defaultdict(list)
    region_key = None
    phase = None
    for node in graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        meta = node.meta.get("custom", {})
        action = meta.get(FLEX_SHARD_META_ACTION)
        if action not in ("unshard", "reduce_grad"):
            region_key = None
            continue
        key = (
            action,
            meta[FLEX_SHARD_META_PARAM_FQNS],
            meta[FLEX_SHARD_META_MESH_AXIS_NAMES],
            node.meta.get("autograd_backward", False),
        )
        next_phase = meta[FLEX_SHARD_META_PHASE]
        # A new prepare phase also separates consecutive uses of one bucket.
        if key != region_key or (
            phase in ("execute", "finish") and next_phase == "prepare"
        ):
            region = []
            buckets[action, key[-1]].append(region)
        region.append(node)
        region_key, phase = key, next_phase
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
        if storages[node] and has_users_outside_region(node, owned)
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
    unreplayable: Literal["ignore", "warn", "raise"] = "warn",
) -> fx.GraphModule:
    """Mark fresh-storage unshards so SAC replays their initialization together.

    A transformer block's unshard that SAC cannot replay as a group stays
    unmarked; ``forward_mutation_buffers`` then keeps its buffers saved, which
    costs memory but not correctness. ``unreplayable`` says whether to ignore
    such a block, log a warning about it, or raise.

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
            names = region[0].meta["custom"][FLEX_SHARD_META_PARAM_FQNS]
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
                if not storages[node] and has_users_outside_region(node, owned):
                    continue
                node.meta[RECOMPUTE_REGION] = index
                node.meta["custom"] = dict(
                    node.meta["custom"], module_fqn=".".join(owner)
                )
        if blockers and unreplayable != "ignore":
            message = (
                "SAC cannot replay the unshard of these blocks as a group, so "
                "their unsharded parameters stay saved for backward: "
                + "; ".join(blockers)
            )
            if unreplayable == "raise":
                raise ValueError(message)
            logger.warning("FlexShard: %s", message)
        module.graph.lint()
        module.recompile()
    return gm


def forward_mutation_buffers(gm: fx.GraphModule) -> set[fx.Node]:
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


def prepare_flex_shard_recompute(
    gm: fx.GraphModule,
    *,
    policy_fn: Callable[[fx.Node], CheckpointPolicy] | None,
    parallelism: ParallelismConfig,
) -> set[fx.Node]:
    """Mark fresh unshards; return the nodes SAC must save besides its policy.

    Those are the buffers that forward in-place ops write and, when FSDP does not
    reshard after forward, the unshards that microbatches reuse. A policy without
    a per-node ``policy_fn``, like min-cut, gets the saves only: its unshards stay
    unmarked, so their buffers stay saved.
    """
    reshard_after_forward = get_fsdp_reshard_after_forward_policy(
        parallelism.fsdp_reshard_after_forward,
        pp_enabled=parallelism.pipeline_parallel_degree > 1,
    )
    if not reshard_after_forward:
        unreplayable = "ignore"
    elif parallelism.fsdp_reshard_after_forward == "always":
        unreplayable = "raise"
    else:
        unreplayable = "warn"
    if policy_fn is not None:
        mark_flex_shard_unshard_recompute_regions_pass(
            gm, policy_fn=policy_fn, unreplayable=unreplayable
        )
    save = forward_mutation_buffers(gm)
    if not reshard_after_forward:
        save.update(
            node
            for node in gm.graph.nodes
            if node.meta.get("custom", {}).get(FLEX_SHARD_META_ACTION) == "unshard"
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
            tuple(value.meta.get("custom", {}).get(FLEX_SHARD_META_PARAM_FQNS, ())),
            tuple(value.meta["custom"][FLEX_SHARD_META_MESH_AXIS_NAMES]),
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
                safe = all(
                    (
                        getattr(value.target, "_schema", None) is not None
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


def get_flex_shard_graph_regions(
    gm: fx.GraphModule, *, include_reduce_grad_inputs: bool = True
) -> FSDPGraphRegions:
    unshard_nodes = set()
    reduce_regions = []
    _annotate_reduce_grad_finish_writes(gm.graph)
    for (action, backward), regions in _collect_bucket_regions(gm.graph).items():
        for region in regions:
            if action == "unshard" and not backward:
                unshard_nodes.update(region)
            elif action == "reduce_grad":
                reduce_regions.append(
                    {
                        node
                        for node in region
                        if node.meta["custom"][FLEX_SHARD_META_PHASE] != "prepare"
                    }
                )
    unshard_outputs = tuple(
        node.name
        for node in gm.graph.nodes
        if node in unshard_nodes
        and isinstance(node.meta.get("val"), torch.Tensor)
        and has_users_outside_region(node, unshard_nodes)
    )
    if not include_reduce_grad_inputs:
        return FSDPGraphRegions(
            unshard_node_names=frozenset(node.name for node in unshard_nodes),
            unshard_output_names=unshard_outputs,
            reduce_grad_node_names=frozenset(
                node.name for region in reduce_regions for node in region
            ),
            reduce_grad_inputs=(),
        )
    packed_inputs = {}
    region_by_node = {}
    for key, region in enumerate(reduce_regions):
        if not any(is_reduce_grad_collective(node) for node in region):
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
        region_by_node.update((node, key) for node in region)
    output_owners = []
    blocked_owners = set()
    for output in graph_outputs(gm.graph):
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
            blocked_owners.update(owners)
    grad_inputs = []
    extracted_owners = set()
    for output, owners in output_owners:
        if len(owners) == 1 and not owners & blocked_owners:
            owner = next(iter(owners))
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
    schedule_all_gathers: bool = True,
    schedule_reduce_scatters: bool = True,
) -> fx.GraphModule:
    """Prefetch one bucket's all-gather and delay one bucket's reduce-scatter wait.

    ``schedule_all_gathers`` enables parameter prefetch;
    ``schedule_reduce_scatters`` enables delaying gradient-reduction waits.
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
    if schedule_all_gathers:
        collective_predicates["unshard"] = is_all_gather_into_tensor
    if schedule_reduce_scatters:
        collective_predicates["reduce_grad"] = is_reduce_scatter_tensor

    for module in gm.modules():
        if not isinstance(module, fx.GraphModule):
            continue
        storages = tensor_storages(module.graph)
        aliases: dict[fx.Node, set[fx.Node | torch.UntypedStorage]] = {}
        for node in module.graph.nodes:
            base = base_tensor_for_mutation_target(node)
            aliases[node] = {base} | storages[node]
            if base is not node:
                aliases[node] |= aliases[base]
        reads = {
            node: set().union(*(aliases[value] for value in node.all_input_nodes))
            for node in module.graph.nodes
        }
        writes = mutation_write_sets(module.graph, aliases)
        _annotate_reduce_grad_finish_writes(module.graph)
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
                    try_move_nodes_before(
                        prepare, previous_wait, reads=reads, writes=writes
                    )
                else:
                    try_move_nodes_after(
                        previous_finish, prepare[-1], reads=reads, writes=writes
                    )
        module.graph.lint()
        module.recompile()
    return gm
