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

        // 3e. Greedy per-layer HBM-budgeted `defer_grad_sync = true`: when global no-sync exceeds
        //     HBM without recompute, defer ReduceScatter on as many FSDP states as headroom permits.
        if graph.wave.num_microbatches > 1
            && plan
                .state_residencies
                .iter()
                .any(|s| !s.cpu_offload && s.has_fsdp_collective() && !s.defer_grad_sync)
        {
            let mut partial = plan.clone();
            let mut changed = false;
            for sid in 0..partial.state_residencies.len() {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let s = &partial.state_residencies[sid];
                if s.cpu_offload || !s.has_fsdp_collective() || s.defer_grad_sync {
                    continue;
                }
                partial.state_residencies[sid].defer_grad_sync = true;
                let ev =
                    evaluate_tier1(graph, topology, oracle, &partial, fragmentation_margin);
                if ev.metrics.feasible {
                    changed = true;
                } else {
                    partial.state_residencies[sid].defer_grad_sync = false;
                }
            }
            if changed {
                candidates.push(partial);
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
        best_plan
    }
}
