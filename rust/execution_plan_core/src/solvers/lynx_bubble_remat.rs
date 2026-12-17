// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Lynx bubble-overlapping activation rematerialization solver (`LynxBubbleRematSolver`).
//!
//! # Purpose and Design Rationale
//! Converts expensive activation `Keep` or `HostOffload` edges on memory-pressured pipeline
//! stages into `ValueLifecycle::BubbleRemat { mode }` so recomputation is absorbed inside
//! free pipeline idle slots (bubbles) instead of expanding the critical path.
//!
//! # Academic Background and Formal Definitions
//! - **Bubble-Overlapping Rematerialization (Lynx)**: When stage `s` experiences idle
//!   pipeline bubble duration `T_bubble(s) > 0`, scheduling selective recomputation of
//!   footprint `M_saved(e)` with compute cost `T_remat(e) <= T_bubble(s)` yields strictly
//!   zero increase in end-to-end step makespan while lowering peak HBM memory.
//!
//! # Public API Overview
//! - [`LynxBubbleRematSolver`]: [`SubproblemSolver`] converting activations on stages with
//!   positive bubble fraction to `BubbleRemat`.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::lynx_bubble_remat::LynxBubbleRematSolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! assert_eq!(LynxBubbleRematSolver.name(), "lynx_bubble_remat");
//! ```
//!
//! # References
//! - "Lynx: Enabling Efficient Training of Large Language Models by Overlapping Activation
//!   Recomputation with Pipeline Bubbles," MLSys / arXiv 2025.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BottleneckReport, PlanState, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{TaskGraph, ValueKind};
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Bubble-overlapping activation rematerialization solver (Lynx).
#[derive(Debug, Default, Clone, Copy)]
pub struct LynxBubbleRematSolver;

impl SubproblemSolver for LynxBubbleRematSolver {
    fn name(&self) -> &'static str {
        "lynx_bubble_remat"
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
        if bottleneck.bubble_fraction < 0.02 && bottleneck.memory_peak_bytes < bottleneck.memory_limit_bytes {
            return None;
        }
        let base_eval = evaluate_tier1(graph, topology, oracle, plan, fragmentation_margin);
        let base_us = if base_eval.metrics.feasible {
            base_eval.metrics.deterministic_step_us
        } else {
            f64::INFINITY
        };

        let mut best_plan: Option<PlanState> = None;
        let mut best_us = base_us;
        let peak_dev = bottleneck.memory_peak_device;

        for mode in ["attn_only", "ffn_only", "full"] {
            if start.elapsed().as_millis() as u64 >= time_budget_ms {
                break;
            }
            let mut cand = plan.clone();
            let mut changed = false;
            for (vid, val) in graph.values.iter().enumerate() {
                if val.kind != ValueKind::Transient || val.nbytes == 0 {
                    continue;
                }
                let Some(prod) = val.producer else { continue };
                if !cand.unit_bindings[prod as usize].devices.contains(&peak_dev) {
                    continue;
                }
                if !matches!(cand.value_lifecycles[vid], ValueLifecycle::BubbleRemat { .. }) {
                    cand.value_lifecycles[vid] = ValueLifecycle::BubbleRemat {
                        mode: mode.to_string(),
                    };
                    changed = true;
                }
            }
            if !changed {
                continue;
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
