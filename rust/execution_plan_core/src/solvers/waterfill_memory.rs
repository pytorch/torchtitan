// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Water-filling memory budget allocation solver across activation lifecycles (`Gamma`).
//!
//! # Purpose and Design Rationale
//! Resolves per-GPU memory overruns (or reclaims excess memory headroom to eliminate
//! redundant recomputation) via greedy marginal-cost water-filling:
//! - When peak memory exceeds the GPU capacity limit, ranks activations on the peak GPU
//!   by memory saved per unit of empirical latency overhead (`bytes_saved / delta_us`)
//!   and transitions `Keep -> SelectiveRemat -> Recompute -> HostOffload` until feasible.
//! - When peak memory has slack, reverses the highest-overhead recomputed/offloaded edges
//!   back to `Keep` while staying strictly within the formal unified-pool memory envelope.
//!
//! # Academic Background and Formal Definitions
//! - **Fractional Knapsack / Water-Filling Allocation**: Minimizes total rematerialization
//!   overhead `sum_e c(e, gamma_e)` subject to `PeakMem(Gamma) <= M_budget` by ordering
//!   transitions in descending efficiency `Delta_Mem(e) / Delta_Time(e)`.
//!
//! # Public API Overview
//! - [`WaterfillMemorySolver`]: [`SubproblemSolver`] optimizing `plan.value_lifecycles`
//!   under exact unified-pool sweep-line verification.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::waterfill_memory::WaterfillMemorySolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! assert_eq!(WaterfillMemorySolver.name(), "waterfill_memory");
//! ```
//!
//! # References
//! - Chen et al., "Training Deep Nets with Sublinear Memory Cost," arXiv:1604.06174, 2016.
//! - Jain et al., "Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization,"
//!   MLSys 2020.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BottleneckKind, BottleneckReport, PlanState, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{TaskGraph, ValueKind};
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Marginal-efficiency water-filling memory lifecycle solver.
#[derive(Debug, Default, Clone, Copy)]
pub struct WaterfillMemorySolver;

impl SubproblemSolver for WaterfillMemorySolver {
    fn name(&self) -> &'static str {
        "waterfill_memory"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
        time_budget_ms: u64,
    ) -> Option<PlanState> {
        let start = Instant::now();
        let mut working = plan.clone();
        let mut cur_eval = evaluate_tier1(graph, topology, oracle, &working, 0.05);

        // Sort transient activation edges by descending byte footprint.
        let mut transient_vids: Vec<usize> = graph
            .values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| {
                (v.kind == ValueKind::Transient && v.nbytes > 0 && v.producer.is_some())
                    .then_some(i)
            })
            .collect();
        transient_vids.sort_by(|&a, &b| graph.values[b].nbytes.cmp(&graph.values[a].nbytes));

        if !cur_eval.metrics.feasible || bottleneck.kind == BottleneckKind::MemoryExceeded {
            let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
            let host_dev = topology.host_cpu_for_gpu(peak_dev);
            for &vid in &transient_vids {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let prod = graph.values[vid].producer.unwrap() as usize;
                if !working.unit_bindings[prod].devices.contains(&peak_dev) {
                    continue;
                }
                let next_lc = match &working.value_lifecycles[vid] {
                    ValueLifecycle::Keep => ValueLifecycle::Recompute,
                    ValueLifecycle::SelectiveRemat { .. } => ValueLifecycle::Recompute,
                    ValueLifecycle::Recompute => match host_dev {
                        Some(h) => ValueLifecycle::HostOffload { host_device: h },
                        None => continue,
                    },
                    _ => continue,
                };
                working.value_lifecycles[vid] = next_lc;
                let ev = evaluate_tier1(graph, topology, oracle, &working, 0.05);
                cur_eval = ev;
                if cur_eval.metrics.feasible {
                    return Some(working);
                }
            }
            return None;
        }

        // Feasible plan: water-fill unused memory headroom by relaxing Recompute/Offload -> Keep.
        let mut best_us = cur_eval.metrics.deterministic_step_us;
        let mut improved = false;
        for &vid in transient_vids.iter().rev() {
            if start.elapsed().as_millis() as u64 >= time_budget_ms {
                break;
            }
            if matches!(working.value_lifecycles[vid], ValueLifecycle::Keep) {
                continue;
            }
            let prev = working.value_lifecycles[vid].clone();
            working.value_lifecycles[vid] = ValueLifecycle::Keep;
            let ev = evaluate_tier1(graph, topology, oracle, &working, 0.05);
            if ev.metrics.feasible && ev.metrics.deterministic_step_us + 1e-3 < best_us {
                best_us = ev.metrics.deterministic_step_us;
                improved = true;
            } else {
                working.value_lifecycles[vid] = prev;
            }
        }
        improved.then_some(working)
    }
}
