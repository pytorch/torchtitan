// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Targeted critical-path stall and exposed-communication eliminator (`StallEliminatorSolver`).
//!
//! # Purpose and Design Rationale
//! Directly attacks `BottleneckKind::CommunicationExposed` and `BottleneckKind::LinkCongestion`
//! by switching collective algorithms on congested edges (`Ring` / `Tree` / `Hierarchical` /
//! `RailAllToAll`), toggling `reshard_after_forward` on sharded states (ZeRO-3 <-> ZeRO-2
//! trade-off when HBM headroom permits), and enabling `staggered_optimizer` overlap.
//!
//! # Academic Background and Formal Definitions
//! - **Communication-Computation Overlap Maximization**: Exposed communication
//!   `T_exposed = sum_{c in CP} max(0, end(c) - max(start(c), end(prev_compute)))` can be
//!   eliminated either by reducing collective volume (`ZeRO-3 -> ZeRO-2` eliminating second
//!   AllGather), routing collectives across less-congested topology trees (`Hierarchical`),
//!   or widening overlap windows via staggered optimizer updates.
//!
//! # Public API Overview
//! - [`StallEliminatorSolver`]: [`SubproblemSolver`] eliminating exposed communication
//!   stalls along the critical path.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::stall_eliminator::StallEliminatorSolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! assert_eq!(StallEliminatorSolver.name(), "stall_eliminator");
//! ```
//!
//! # References
//! - Chen et al., "Centauri: Enabling Efficient Scheduling for Communication-Computation
//!   Overlap in Large Model Training via Communication Partitioning," ASPLOS 2024.
//! - Zhao et al., "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel,"
//!   VLDB 2023.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BottleneckReport, PlanState};
use crate::ir::probe::OracleTable;
use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
use crate::ir::TaskGraph;
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Targeted exposed-communication and link-congestion stall eliminator.
#[derive(Debug, Default, Clone, Copy)]
pub struct StallEliminatorSolver;

impl SubproblemSolver for StallEliminatorSolver {
    fn name(&self) -> &'static str {
        "stall_eliminator"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
        fragmentation_margin: f64,
        time_budget_ms: u64,
    ) -> Option<PlanState> {
        let start = Instant::now();
        let base_eval = evaluate_tier1(graph, topology, oracle, plan, fragmentation_margin);
        if !base_eval.metrics.feasible {
            return None;
        }
        let mut best_us = base_eval.metrics.deterministic_step_us;
        let mut best_plan: Option<PlanState> = None;

        let mut candidates: Vec<PlanState> = Vec::new();

        // 1. Toggle FSDP2 reshard_after_forward (ZeRO-3 -> ZeRO-2 eliminates backward AllGather).
        if plan.state_residencies.iter().any(|s| s.reshard_after_forward) {
            let mut c = plan.clone();
            for s in &mut c.state_residencies {
                s.reshard_after_forward = false;
            }
            candidates.push(c);
        }

        // 2. Defer gradient ReduceScatter until the final microbatch when M > 1.
        if graph.wave.num_microbatches > 1
            && plan
                .state_residencies
                .iter()
                .any(|s| !s.cpu_offload && s.has_fsdp_collective() && !s.defer_grad_sync)
        {
            let mut c = plan.clone();
            for s in &mut c.state_residencies {
                if !s.cpu_offload && s.has_fsdp_collective() {
                    s.defer_grad_sync = true;
                }
            }
            candidates.push(c);
        }

        // 3. Widen async AllGather / PCIe H2D prefetch lookahead window (`1 -> 2`).
        if plan
            .state_residencies
            .iter()
            .any(|s| (s.cpu_offload || s.has_fsdp_collective()) && s.prefetch_distance < 2)
        {
            let mut c = plan.clone();
            for s in &mut c.state_residencies {
                if s.cpu_offload || s.has_fsdp_collective() {
                    s.prefetch_distance = 2;
                }
            }
            candidates.push(c);
        }

        // 3b. Joint ZeRO-2 + no-sync + 2-layer prefetch bundle when HBM headroom permits,
        //     eliminating both backward AllGather and intermediate-microbatch ReduceScatter in one jump.
        if plan.state_residencies.iter().any(|s| {
            !s.cpu_offload
                && s.has_fsdp_collective()
                && (s.reshard_after_forward
                    || (graph.wave.num_microbatches > 1 && !s.defer_grad_sync)
                    || s.prefetch_distance < 2)
        }) {
            let mut c = plan.clone();
            for s in &mut c.state_residencies {
                if !s.cpu_offload && s.has_fsdp_collective() {
                    s.reshard_after_forward = false;
                    if graph.wave.num_microbatches > 1 {
                        s.defer_grad_sync = true;
                    }
                    s.prefetch_distance = s.prefetch_distance.max(2);
                }
            }
            candidates.push(c.clone());

            // 3c. When HBM is too tight for ZeRO-2 + Keep activations simultaneously, also evaluate
            //     trading activation Keep -> Recompute to unlock ZeRO-2 + no-sync communication savings.
            if c.value_lifecycles
                .iter()
                .any(|lc| matches!(lc, crate::ir::plan::ValueLifecycle::Keep))
            {
                let mut c_remat = c.clone();
                for lc in &mut c_remat.value_lifecycles {
                    if matches!(lc, crate::ir::plan::ValueLifecycle::Keep) {
                        *lc = crate::ir::plan::ValueLifecycle::Recompute;
                    }
                }
                candidates.push(c_remat);
            }

            // 3d. ZeRO-3 + no-sync + Recompute: keeps reshard_after_forward=true to fit large
            //     100B+ MoE models in HBM while deferring ReduceScatter across all M microbatches.
            if graph.wave.num_microbatches > 1
                && plan.value_lifecycles
                    .iter()
                    .any(|lc| matches!(lc, crate::ir::plan::ValueLifecycle::Keep))
            {
                let mut c_z3_nosync = plan.clone();
                for s in &mut c_z3_nosync.state_residencies {
                    if !s.cpu_offload && s.has_fsdp_collective() {
                        s.reshard_after_forward = true;
                        s.defer_grad_sync = true;
                        s.prefetch_distance = s.prefetch_distance.max(2);
                    }
                }
                for lc in &mut c_z3_nosync.value_lifecycles {
                    if matches!(lc, crate::ir::plan::ValueLifecycle::Keep) {
                        *lc = crate::ir::plan::ValueLifecycle::Recompute;
                    }
                }
                candidates.push(c_z3_nosync);
            }
        }

        // 4. Sweep discrete collective algorithms across all edges to route around Spine congestion.
        for alg in [
            CollectiveAlgorithm::Hierarchical,
            CollectiveAlgorithm::Tree,
            CollectiveAlgorithm::Ring,
            CollectiveAlgorithm::TwoDimHierAllToAll,
        ] {
            let mut c = plan.clone();
            for e in &mut c.edge_layouts {
                e.comm_alg = alg;
            }
            candidates.push(c);
        }

        // 5. Toggle staggered optimizer overlap.
        let mut c_opt = plan.clone();
        c_opt.schedule.staggered_optimizer = !c_opt.schedule.staggered_optimizer;
        candidates.push(c_opt);

        for cand in candidates {
            if start.elapsed().as_millis() as u64 >= time_budget_ms {
                break;
            }
            let ev = evaluate_tier1(graph, topology, oracle, &cand, fragmentation_margin);
            if ev.metrics.feasible && ev.metrics.deterministic_step_us + 1e-3 < best_us {
                best_us = ev.metrics.deterministic_step_us;
                best_plan = Some(cand);
            }
        }

        // 6. Continuous O(log N) HBM-budgeted partial ZeRO-2 (`reshard_after_forward = false`) and
        //    partial `no_sync` (`defer_grad_sync = true`): when global conversion exceeds HBM,
        //    bisect the exact largest feasible prefix of FSDP states (smallest footprint first)
        //    so every GiB of spare HBM directly eliminates AllGather / ReduceScatter traffic.
        let bisect_max_feasible_prefix = |base: &PlanState,
                                          sids: &[usize],
                                          apply: &dyn Fn(&mut PlanState, &[usize])|
         -> Option<(PlanState, f64)> {
            if sids.is_empty() || start.elapsed().as_millis() as u64 >= time_budget_ms {
                return None;
            }
            // Fast check: try the full list first.
            let mut full = base.clone();
            apply(&mut full, sids);
            let full_ev = evaluate_tier1(graph, topology, oracle, &full, fragmentation_margin);
            if full_ev.metrics.feasible {
                return Some((full, full_ev.metrics.deterministic_step_us));
            }
            // Binary search largest feasible prefix `k* in [0, sids.len() - 1]`.
            let mut lo: usize = 0;
            let mut hi: usize = sids.len();
            let mut best_local: Option<(PlanState, f64)> = None;
            while lo + 1 < hi && (start.elapsed().as_millis() as u64) < time_budget_ms {
                let mid = lo + (hi - lo) / 2;
                let mut probe = base.clone();
                apply(&mut probe, &sids[..mid]);
                let ev = evaluate_tier1(graph, topology, oracle, &probe, fragmentation_margin);
                if ev.metrics.feasible {
                    best_local = Some((probe, ev.metrics.deterministic_step_us));
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            best_local
        };

        // 6a. Partial ZeRO-2 (`reshard_after_forward = false`) on maximal feasible FSDP subset.
        if (start.elapsed().as_millis() as u64) < time_budget_ms {
            let base = best_plan.as_ref().unwrap_or(plan).clone();
            let mut z3_sids: Vec<usize> = (0..base.state_residencies.len())
                .filter(|&sid| {
                    let s = &base.state_residencies[sid];
                    !s.cpu_offload && s.has_fsdp_collective() && s.reshard_after_forward
                })
                .collect();
            z3_sids.sort_by_key(|&sid| {
                let st = &graph.states[sid];
                st.param_bytes.saturating_sub(st.expert_param_bytes)
            });
            if let Some((cand, step_us)) = bisect_max_feasible_prefix(&base, &z3_sids, &|p, sl| {
                for &sid in sl {
                    p.state_residencies[sid].reshard_after_forward = false;
                }
            }) {
                if step_us + 1e-3 < best_us {
                    best_us = step_us;
                    best_plan = Some(cand);
                }
            }
        }

        // 6b. Partial `no_sync` (`defer_grad_sync = true`) on maximal feasible FSDP subset.
        if graph.wave.num_microbatches > 1
            && (start.elapsed().as_millis() as u64) < time_budget_ms
        {
            let base = best_plan.as_ref().unwrap_or(plan).clone();
            let mut sync_sids: Vec<usize> = (0..base.state_residencies.len())
                .filter(|&sid| {
                    let s = &base.state_residencies[sid];
                    !s.cpu_offload && s.has_fsdp_collective() && !s.defer_grad_sync
                })
                .collect();
            sync_sids.sort_by_key(|&sid| graph.states[sid].grad_bytes);
            if let Some((cand, step_us)) =
                bisect_max_feasible_prefix(&base, &sync_sids, &|p, sl| {
                    for &sid in sl {
                        p.state_residencies[sid].defer_grad_sync = true;
                    }
                })
            {
                if step_us + 1e-3 < best_us {
                    best_plan = Some(cand);
                }
            }
        }

        best_plan
    }
}
