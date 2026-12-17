// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Critical-path window rescheduler (`CriticalWindowSolver`).
//!
//! # Purpose and Design Rationale
//! Optimizes `plan.schedule` (`unit_priority`, `max_active_microbatches`, and
//! `defer_backward_weight`) by elevating dispatch priorities of critical-path units
//! identified in [`BottleneckReport`] while testing microbatch admission windows to
//! shrink pipeline startup/cooldown bubbles without violating memory limits.
//!
//! # Academic Background and Formal Definitions
//! - **List Scheduling with Critical-Path Priority**: Elevating ready operations along the
//!   longest weighted dependency chain (critical path `CP(G)`) minimizes makespan under
//!   finite device concurrency constraints (Graham's list-scheduling bound).
//!
//! # Public API Overview
//! - [`CriticalWindowSolver`]: [`SubproblemSolver`] optimizing schedule priorities and
//!   in-flight microbatch admission caps.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::critical_window::CriticalWindowSolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! assert_eq!(CriticalWindowSolver.name(), "critical_window");
//! ```
//!
//! # References
//! - Graham, "Bounds on Multiprocessing Timing Anomalies," SIAM Journal on Applied
//!   Mathematics, 1969.
//! - Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters
//!   Using Megatron-LM," SC 2021.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BottleneckReport, PlanState};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{ExecUnitKind, TaskGraph};
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Critical-path priority and microbatch admission window rescheduler.
#[derive(Debug, Default, Clone, Copy)]
pub struct CriticalWindowSolver;

impl SubproblemSolver for CriticalWindowSolver {
    fn name(&self) -> &'static str {
        "critical_window"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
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

        let n_units = graph.units.len();
        let mut candidates: Vec<PlanState> = Vec::new();

        // Candidate 1: Boost critical-path units and BackwardInput over Forward.
        let mut c1 = plan.clone();
        for &uid in &bottleneck.critical_unit_ids {
            if (uid as usize) < n_units {
                c1.schedule.unit_priority[uid as usize] += 100;
            }
        }
        for (i, u) in graph.units.iter().enumerate() {
            if u.kind == ExecUnitKind::BackwardInput {
                c1.schedule.unit_priority[i] += 50;
            }
        }
        candidates.push(c1);

        // Candidate 2: Breadth-first priority (Forward layers prioritized over backward).
        let mut c2 = plan.clone();
        for (i, u) in graph.units.iter().enumerate() {
            c2.schedule.unit_priority[i] = match u.kind {
                ExecUnitKind::Forward | ExecUnitKind::Glue => (n_units as i32) * 2 - u.layer_id as i32,
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => u.layer_id as i32,
                ExecUnitKind::BackwardWeight => -(n_units as i32) + u.layer_id as i32,
                ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => {
                    -2 * (n_units as i32) + u.layer_id as i32
                }
            };
        }
        candidates.push(c2);

        // Candidate 3..5: Sweep max_active_microbatches around current value.
        let cur_cap = plan.schedule.max_active_microbatches.max(1);
        for cap in [1, cur_cap / 2, cur_cap.saturating_mul(2), graph.wave.num_microbatches] {
            if cap >= 1 && cap != cur_cap {
                let mut c = plan.clone();
                c.schedule.max_active_microbatches = cap;
                candidates.push(c);
            }
        }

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
