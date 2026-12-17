# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""General FX graph reordering pass overlapping async Expert Parallelism with sibling compute.

Purpose and Design Rationale
----------------------------
Provides a model-agnostic, mathematically verified FX DAG scheduling pass that discovers
asynchronous Expert Parallelism (EP) collective pairs:

- Forward:  ``(torchtitan_ep.dispatch_start, torchtitan_ep.experts_and_combine)``
- Backward: ``(torchtitan_ep.combine_bwd_start, torchtitan_ep.experts_bwd_finish)``

and maximizes communication-computation overlap by placing every data-independent pure
compute subgraph (such as a parallel dense MLP branch or shared-expert MLP branch, in
either forward or backward) strictly inside the ``[start_node, finish_node]`` window:

1. **Pre-Window Hoist**: If pure compute nodes independent of ``start_node`` precede
   ``start_node`` (for example, a decoder layer that evaluates a parallel dense ``mlp``
   before ``router`` + ``experts``), ``start_node`` and its minimal transitive ancestor
   cone after the last side-effect barrier are hoisted immediately before the first
   independent node.
2. **Post-Window Pull**: Pure compute nodes appearing after ``finish_node`` that do not
   depend on ``finish_node`` and whose inputs are already available before ``finish_node``
   (for example, a ``shared_experts`` branch summed after routed experts, or backward
   dense-MLP gradients emitted after ``experts_bwd_finish``) are pulled immediately
   before ``finish_node``.

Because both transformations preserve transitive SSA closure and never cross mutating
or collective barriers, topological validity is unconditionally preserved and verified
via ``gm.graph.lint()``.

Public API Overview
-------------------
- ``OverlapPassStats``: Summary counts of hoisted/pulled nodes for telemetry and testing.
- ``AsyncEpOverlapPass``: Reusable OOP FX graph pass applying pre-window hoisting and
  post-window pulling across all async EP pairs in a ``GraphModule``.
- ``reorder_async_ep_overlap``: Functional entry point applying ``AsyncEpOverlapPass``
  in-place to ``gm`` and returning ``OverlapPassStats``.
"""

from collections import deque
from dataclasses import dataclass
from typing import Any

import torch
import torch.fx as fx


@dataclass(frozen=True, slots=True)
class OverlapPassStats:
    """Statistics reported by ``AsyncEpOverlapPass`` on one FX ``GraphModule``."""

    pairs_found: int = 0
    nodes_hoisted_before_indep: int = 0
    nodes_pulled_into_window: int = 0

    @property
    def modified(self) -> bool:
        return self.nodes_hoisted_before_indep > 0 or self.nodes_pulled_into_window > 0


def _ep_pair_targets() -> tuple[tuple[Any, Any], ...]:
    ns = getattr(torch.ops, "torchtitan_ep", None)
    if ns is None:
        return ()
    pairs: list[tuple[Any, Any]] = []
    if hasattr(ns, "dispatch_start") and hasattr(ns, "experts_and_combine"):
        pairs.append((ns.dispatch_start.default, ns.experts_and_combine.default))
    if hasattr(ns, "combine_bwd_start") and hasattr(ns, "experts_bwd_finish"):
        pairs.append((ns.combine_bwd_start.default, ns.experts_bwd_finish.default))
    return tuple(pairs)


def _is_pure_reorderable_node(node: fx.Node, ep_targets: frozenset[Any]) -> bool:
    """Return True iff ``node`` has no side effects, mutations, or collective ordering constraints."""
    if node.op in ("placeholder", "get_attr", "output"):
        return False
    target = node.target
    if target in ep_targets:
        return False
    if isinstance(target, torch._ops.OpOverload):
        name = str(target)
        if "c10d" in name or "torchtitan_ep" in name or "_functional_collectives" in name:
            return False
        schema = getattr(target, "_schema", None)
        if schema is not None and bool(getattr(schema, "is_mutable", False)):
            return False
        return True
    tname = getattr(target, "__name__", str(target))
    if "c10d" in tname or "torchtitan_ep" in tname or "all_reduce" in tname or "all_to_all" in tname:
        return False
    if node.op == "call_method" and isinstance(target, str) and target.endswith("_") and not target.startswith("__"):
        return False
    return True


def _collect_ancestors(root: fx.Node) -> set[fx.Node]:
    anc: set[fx.Node] = set()
    queue: deque[fx.Node] = deque(root.all_input_nodes)
    while queue:
        cur = queue.popleft()
        if cur in anc:
            continue
        anc.add(cur)
        for inp in cur.all_input_nodes:
            if inp not in anc:
                queue.append(inp)
    return anc


def _collect_descendants(root: fx.Node) -> set[fx.Node]:
    desc: set[fx.Node] = set()
    queue: deque[fx.Node] = deque(root.users.keys())
    while queue:
        cur = queue.popleft()
        if cur in desc:
            continue
        desc.add(cur)
        for usr in cur.users:
            if usr not in desc:
                queue.append(usr)
    return desc


class AsyncEpOverlapPass:
    """Model-agnostic FX DAG pass maximizing compute overlap inside async EP windows."""

    def __call__(self, gm: fx.GraphModule) -> OverlapPassStats:
        return self.run(gm)

    def run(self, gm: fx.GraphModule) -> OverlapPassStats:
        """Reorder pure independent compute subgraphs into ``[start, finish]`` EP windows."""
        pair_targets = _ep_pair_targets()
        if not pair_targets:
            return OverlapPassStats()
        start_to_finish = dict(pair_targets)
        all_ep_targets = frozenset(t for pair in pair_targets for t in pair)

        pairs: list[tuple[fx.Node, fx.Node]] = []
        for node in gm.graph.nodes:
            if node.op == "call_function" and node.target in start_to_finish:
                expected_finish = start_to_finish[node.target]
                for user in node.users:
                    if (
                        user.op == "call_function"
                        and user.target == expected_finish
                        and len(user.args) > 0
                        and user.args[0] is node
                    ):
                        pairs.append((node, user))
                        break

        if not pairs:
            return OverlapPassStats()

        hoisted_total = 0
        pulled_total = 0

        for start_node, finish_node in pairs:
            # --- Phase 1: Hoist `start_node` (+ its unshared ancestors) before independent
            # pure compute nodes that precede `start_node` after the last side-effect barrier.
            nodes = list(gm.graph.nodes)
            pos = {n: i for i, n in enumerate(nodes)}
            s_idx = pos[start_node]
            anc_start = _collect_ancestors(start_node)

            # Find last non-pure barrier strictly before `start_node`.
            barrier_idx = -1
            for i in range(s_idx - 1, -1, -1):
                cand = nodes[i]
                if cand.op in ("placeholder", "get_attr"):
                    continue
                if not _is_pure_reorderable_node(cand, all_ep_targets):
                    barrier_idx = i
                    break

            first_indep: fx.Node | None = None
            for i in range(barrier_idx + 1, s_idx):
                cand = nodes[i]
                if cand.op in ("placeholder", "get_attr"):
                    continue
                if cand not in anc_start:
                    first_indep = cand
                    break

            if first_indep is not None:
                first_idx = pos[first_indep]
                to_hoist = [
                    n
                    for n in nodes[first_idx : s_idx + 1]
                    if (n in anc_start and n.op not in ("placeholder", "get_attr")) or n is start_node
                ]
                for n in to_hoist:
                    first_indep.prepend(n)
                hoisted_total += len(to_hoist)

            # --- Phase 2: Pull independent pure compute nodes after `finish_node` into the
            # `[start_node, finish_node]` window before the first side-effect barrier after finish.
            nodes = list(gm.graph.nodes)
            pos = {n: i for i, n in enumerate(nodes)}
            f_idx = pos[finish_node]
            desc_finish = _collect_descendants(finish_node)
            before_finish: set[fx.Node] = set(nodes[:f_idx])

            for cand in nodes[f_idx + 1 :]:
                if cand.op == "output":
                    break
                if cand.op in ("placeholder", "get_attr"):
                    continue
                if not _is_pure_reorderable_node(cand, all_ep_targets):
                    # Stop pulling past any side-effecting or collective barrier.
                    break
                if cand in desc_finish:
                    continue
                if all(inp in before_finish for inp in cand.all_input_nodes):
                    finish_node.prepend(cand)
                    before_finish.add(cand)
                    pulled_total += 1

        if hoisted_total > 0 or pulled_total > 0:
            gm.graph.lint()
            gm.recompile()

        return OverlapPassStats(
            pairs_found=len(pairs),
            nodes_hoisted_before_indep=hoisted_total,
            nodes_pulled_into_window=pulled_total,
        )


_DEFAULT_EP_OVERLAP_PASS = AsyncEpOverlapPass()


def reorder_async_ep_overlap(gm: fx.GraphModule) -> OverlapPassStats:
    """Apply the default ``AsyncEpOverlapPass`` in-place to ``gm``."""
    return _DEFAULT_EP_OVERLAP_PASS.run(gm)
