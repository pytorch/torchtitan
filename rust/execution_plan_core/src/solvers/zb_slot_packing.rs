// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Zero-Bubble `B_w` slot-packing solver (`ZbSlotPackingSolver`).
//!
//! # Purpose and Design Rationale
//! Exploits the decoupling between activation gradients (`BackwardInput`, `B_x`) and
//! weight gradients (`BackwardWeight`, `B_w`) by packing `B_w` executions into idle
//! pipeline bubbles (`defer_backward_weight = true`, lowest priority on `B_w`, highest
//! priority on `B_x` along the reverse pipeline path) while tuning `max_active_microbatches`
//! to keep unified-pool peak memory strictly within GPU HBM limits.
//!
//! # Academic Background and Formal Definitions
//! - **Zero-Bubble Pipeline Scheduling (`ZB-H1` / `ZB-H2` / `ZB-V`)**: Separating `B` into
//!   `B_x` (required by upstream stage `s-1`) and `B_w` (strictly local to stage `s`) allows
//!   `B_w` units to fill the `P - 1` cooldown/warmup bubble slots, reducing pipeline bubble
//!   fraction toward zero when `T(B_w) >= T_bubble / (P - 1)`.
//!
//! # Public API Overview
//! - [`ZbSlotPackingSolver`]: [`SubproblemSolver`] packing `BackwardWeight` units into
//!   pipeline bubbles under memory verification.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::zb_slot_packing::ZbSlotPackingSolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! assert_eq!(ZbSlotPackingSolver.name(), "zb_slot_packing");
//! ```
//!
//! # References
//! - Qi et al., "Zero Bubble Pipeline Parallelism," ICLR 2024.
//! - Qi et al., "Pipeline Parallelism with Controllable Memory," NeurIPS 2024.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BottleneckReport, PlanState};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{ExecUnitKind, TaskGraph};
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Zero-Bubble `B_w` bubble-filling and priority-packing solver.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZbSlotPackingSolver;

impl SubproblemSolver for ZbSlotPackingSolver {
    fn name(&self) -> &'static str {
        "zb_slot_packing"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
        time_budget_ms: u64,
    ) -> Option<PlanState> {
        let start = Instant::now();
        let has_bw = graph
            .units
            .iter()
            .any(|u| u.kind == ExecUnitKind::BackwardWeight);
        if !has_bw {
            return None;
        }
        let base_eval = evaluate_tier1(graph, topology, oracle, plan, 0.05);
        if !base_eval.metrics.feasible {
            return None;
        }
        let mut best_us = base_eval.metrics.deterministic_step_us;
        let mut best_plan: Option<PlanState> = None;

        let n = graph.units.len() as i32;
        for defer_bw in [true, false] {
            for bw_bias in [-2 * n, -n, 0] {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let mut cand = plan.clone();
                cand.schedule.defer_backward_weight = defer_bw;
                for (i, u) in graph.units.iter().enumerate() {
                    cand.schedule.unit_priority[i] = match u.kind {
                        ExecUnitKind::BackwardInput => 3 * n + u.layer_id as i32,
                        ExecUnitKind::Forward | ExecUnitKind::Glue => 2 * n - u.layer_id as i32,
                        ExecUnitKind::BackwardCombined => n + u.layer_id as i32,
                        ExecUnitKind::BackwardWeight => bw_bias + u.layer_id as i32,
                        ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => {
                            bw_bias - n + u.layer_id as i32
                        }
                    };
                }
                let ev = evaluate_tier1(graph, topology, oracle, &cand, 0.05);
                if ev.metrics.feasible && ev.metrics.deterministic_step_us + 1e-3 < best_us {
                    best_us = ev.metrics.deterministic_step_us;
                    best_plan = Some(cand);
                }
            }
        }
        best_plan
    }
}
