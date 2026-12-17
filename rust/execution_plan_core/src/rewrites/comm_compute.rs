// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Communication-computation commutation and overlap rewrite rule (`CommComputeCommutationRewrite`).
//!
//! # Purpose and Design Rationale
//! Implements algebraic commutation rewrites inspired by Unity and Centauri that transform
//! an existing [`PlanState`] to hide collective and P2P communication latency behind compute:
//! 1. **Prefetch Hoisting**: Advances `StateResidency::prefetch_distance` (`0 -> 1 -> 2 -> 3`)
//!    for sharded or CPU-offloaded states so AllGather / H2D unsharding initiates earlier.
//! 2. **Redundant Forward Reshard Elimination / Recovery**: Disables `reshard_after_forward`
//!    (ZeRO-3 -> ZeRO-2) on bottleneck or all sharded states when HBM permits to eliminate
//!    repeated backward AllGathers, or re-enables `reshard_after_forward` under
//!    `BottleneckKind::MemoryExceeded` to reclaim GPU HBM.
//! 3. **Deferred Gradient Synchronization (`no_sync`)**: Enables `defer_grad_sync` across
//!    microbatches when `graph.wave.num_microbatches > 1` so ReduceScatter runs once per step
//!    instead of once per microbatch.
//! 4. **Overlap Window Widening**: Activates `defer_backward_weight` with
//!    `SlackInsertionPolicy::InFlightLookaheadGuard` on pipelined plans and switches congested
//!    collective edges to topology-aware algorithms (`Hierarchical`, `Ring`,
//!    `TwoDimHierAllToAll`).
//!
//! # Public API Overview
//! - [`CommComputeCommutationRewrite`]: Implements [`crate::traits::GraphRewriteRule`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::rewrites::comm_compute::CommComputeCommutationRewrite;
//! use execution_plan_core::traits::GraphRewriteRule;
//!
//! assert_eq!(CommComputeCommutationRewrite.name(), "comm_compute_commutation");
//! assert!(CommComputeCommutationRewrite.priority() > 0);
//! ```
//!
//! # References
//! - Unger et al., "Unity: Accelerating DNN Training Through Joint Optimization of Algebraic
//!   Transformations and Parallelization," OSDI 2022.
//! - Chen et al., "Centauri: Enabling Efficient Scheduling for Communication-Computation
//!   Overlap in Large Model Training via Communication Partitioning," ASPLOS 2024.

use crate::ir::plan::{BottleneckKind, BottleneckReport, PlanState, SlackInsertionPolicy};
use crate::ir::probe::OracleTable;
use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
use crate::ir::TaskGraph;
use crate::traits::GraphRewriteRule;
use std::collections::BTreeSet;

/// Unity/Centauri-style communication-computation overlap rewrite rule.
#[derive(Debug, Default, Clone, Copy)]
pub struct CommComputeCommutationRewrite;

impl GraphRewriteRule for CommComputeCommutationRewrite {
    fn name(&self) -> &'static str {
        "comm_compute_commutation"
    }

    fn priority(&self) -> u32 {
        80
    }

    fn rewrite(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        let has_collective_state = plan
            .state_residencies
            .iter()
            .any(|r| r.has_fsdp_collective() || r.cpu_offload);

        // 1. Hoist prefetch distance for collective / CPU-offloaded states.
        if has_collective_state {
            for target_dist in [1u32, 2u32, 3u32] {
                let mut changed = false;
                let mut cand = plan.clone();
                for res in &mut cand.state_residencies {
                    if (res.has_fsdp_collective() || res.cpu_offload)
                        && res.prefetch_distance < target_dist
                    {
                        res.prefetch_distance = target_dist;
                        changed = true;
                    }
                }
                if changed {
                    cand.seed_name = format!("{}+prefetch{target_dist}", plan.seed_name);
                    out.push(cand);
                }
            }
        }

        // 2. Eliminate redundant forward reshards (ZeRO-3 -> ZeRO-2) or restore under OOM.
        if bottleneck.kind == BottleneckKind::MemoryExceeded {
            let mut changed = false;
            let mut cand = plan.clone();
            for res in &mut cand.state_residencies {
                if res.has_fsdp_collective() && !res.reshard_after_forward {
                    res.reshard_after_forward = true;
                    changed = true;
                }
            }
            if changed {
                cand.seed_name = format!("{}+reshard_on", plan.seed_name);
                out.push(cand);
            }
        } else {
            // Selective elimination on critical units first.
            if !bottleneck.critical_unit_ids.is_empty() {
                let crit_states: BTreeSet<u32> = bottleneck
                    .critical_unit_ids
                    .iter()
                    .filter_map(|&uid| graph.units.get(uid as usize).and_then(|u| u.state_id))
                    .collect();
                let mut changed = false;
                let mut cand = plan.clone();
                for res in &mut cand.state_residencies {
                    if crit_states.contains(&res.state_id)
                        && res.has_fsdp_collective()
                        && res.reshard_after_forward
                    {
                        res.reshard_after_forward = false;
                        changed = true;
                    }
                }
                if changed {
                    cand.seed_name = format!("{}+crit_no_reshard", plan.seed_name);
                    out.push(cand);
                }
            }

            // Global elimination across all sharded states when memory headroom permits.
            let mut changed = false;
            let mut cand = plan.clone();
            for res in &mut cand.state_residencies {
                if res.has_fsdp_collective() && res.reshard_after_forward {
                    res.reshard_after_forward = false;
                    changed = true;
                }
            }
            if changed {
                cand.seed_name = format!("{}+zero2_no_reshard", plan.seed_name);
                out.push(cand);
            }
        }

        // 3. Defer gradient synchronization (`no_sync`) across microbatches when M > 1.
        if graph.wave.num_microbatches > 1 && bottleneck.kind != BottleneckKind::MemoryExceeded {
            let mut changed = false;
            let mut cand = plan.clone();
            for res in &mut cand.state_residencies {
                if res.has_fsdp_collective() && !res.defer_grad_sync {
                    res.defer_grad_sync = true;
                    changed = true;
                }
            }
            if changed {
                cand.seed_name = format!("{}+defer_grad_sync", plan.seed_name);
                out.push(cand);
            }
        } else if bottleneck.kind == BottleneckKind::MemoryExceeded {
            // Under OOM, disable `defer_grad_sync` to release full-size unsharded gradient buffers.
            let mut changed = false;
            let mut cand = plan.clone();
            for res in &mut cand.state_residencies {
                if res.defer_grad_sync {
                    res.defer_grad_sync = false;
                    changed = true;
                }
            }
            if changed {
                cand.seed_name = format!("{}+sync_grad_oom", plan.seed_name);
                out.push(cand);
            }
        }

        // 4. Widen overlap windows: enable non-work-conserving B_w hiding and collective routing.
        let stage_groups: BTreeSet<&[u32]> = plan
            .unit_bindings
            .iter()
            .map(|b| b.devices.as_slice())
            .collect();
        let is_pipelined = stage_groups.len() > 1;
        if is_pipelined
            && (!plan.schedule.defer_backward_weight
                || plan.schedule.slack_insertion_policy
                    != SlackInsertionPolicy::InFlightLookaheadGuard)
        {
            let mut cand = plan.clone();
            cand.schedule.defer_backward_weight = true;
            cand.schedule.slack_insertion_policy = SlackInsertionPolicy::InFlightLookaheadGuard;
            cand.seed_name = format!("{}+overlap_bw", plan.seed_name);
            out.push(cand);
        }

        if matches!(
            bottleneck.kind,
            BottleneckKind::CommunicationExposed | BottleneckKind::LinkCongestion
        ) {
            let has_ep = plan.unit_bindings.iter().any(|b| b.parallel.ep > 1);
            let preferred_alg = if has_ep {
                CollectiveAlgorithm::TwoDimHierAllToAll
            } else {
                CollectiveAlgorithm::Hierarchical
            };
            if !plan.edge_layouts.is_empty()
                && plan.edge_layouts.iter().any(|e| e.comm_alg != preferred_alg)
            {
                let mut cand = plan.clone();
                for edge in &mut cand.edge_layouts {
                    edge.comm_alg = preferred_alg;
                }
                cand.seed_name = format!("{}+comm_alg", plan.seed_name);
                out.push(cand);
            }
        }

        out
    }
}
