// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Large Neighborhood Search (LNS) local destroy-and-repair solver (`LnsWindowSolver`).
//!
//! # Purpose and Design Rationale
//! Escapes local optima where single-layer placement or single-edge lifecycle edits fail
//! by destroying a contiguous window of layers centered on `bottleneck.critical_device`
//! (re-assigning their device bindings and lifecycles jointly) and repairing the window
//! toward the lightest loaded device in the same high-bandwidth topology domain.
//!
//! # Academic Background and Formal Definitions
//! - **Adaptive Large Neighborhood Search (ALNS)**: Iteratively applies a destroy operator
//!   `d(x)` removing a structured subset of decisions (here a contiguous layer window on
//!   the critical stage) followed by a repair operator `r(.)` reconstructing feasible
//!   assignments that improve the makespan objective.
//!
//! # Public API Overview
//! - [`LnsWindowSolver`]: [`SubproblemSolver`] executing budgeted destroy-and-repair over
//!   critical-stage layer windows.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::lns_window::LnsWindowSolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! assert_eq!(LnsWindowSolver.name(), "lns_window");
//! ```
//!
//! # References
//! - Ropke and Pisinger, "An Adaptive Large Neighborhood Search Heuristic for the Pickup
//!   and Delivery Problem with Time Windows," Transportation Science, 2006.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BottleneckReport, PlanState};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::TaskGraph;
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Contiguous layer-window destroy-and-repair LNS subproblem solver.
#[derive(Debug, Default, Clone, Copy)]
pub struct LnsWindowSolver;

impl SubproblemSolver for LnsWindowSolver {
    fn name(&self) -> &'static str {
        "lns_window"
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
        let crit_dev = bottleneck.critical_device;
        let light_dev = bottleneck.lightest_device;
        if crit_dev == light_dev {
            return None;
        }
        let base_eval = evaluate_tier1(graph, topology, oracle, plan, fragmentation_margin);
        if !base_eval.metrics.feasible {
            return None;
        }
        let mut best_us = base_eval.metrics.deterministic_step_us;
        let mut best_plan: Option<PlanState> = None;

        // Collect all layers whose single-device binding lives on `crit_dev`.
        let mut crit_layers: Vec<u32> = graph
            .units
            .iter()
            .enumerate()
            .filter_map(|(uid, u)| {
                let b = &plan.unit_bindings[uid];
                (b.devices.len() == 1 && b.devices[0] == crit_dev).then_some(u.layer_id)
            })
            .collect();
        crit_layers.sort_unstable();
        crit_layers.dedup();
        if crit_layers.len() < 2 {
            return None;
        }

        // Try migrating boundary windows of size 1 or 2 from crit_dev -> light_dev.
        let windows: Vec<Vec<u32>> = vec![
            vec![*crit_layers.first().unwrap()],
            vec![*crit_layers.last().unwrap()],
            crit_layers.iter().take(2).copied().collect(),
            crit_layers.iter().rev().take(2).copied().collect(),
        ];

        for win in windows {
            if start.elapsed().as_millis() as u64 >= time_budget_ms {
                break;
            }
            let mut cand = plan.clone();
            for (uid, u) in graph.units.iter().enumerate() {
                if win.contains(&u.layer_id) && cand.unit_bindings[uid].devices == vec![crit_dev] {
                    cand.unit_bindings[uid].devices = vec![light_dev];
                    if let Some(sid) = u.state_id {
                        if cand.state_residencies[sid as usize].devices == vec![crit_dev] {
                            cand.state_residencies[sid as usize].devices = vec![light_dev];
                        }
                    }
                }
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
