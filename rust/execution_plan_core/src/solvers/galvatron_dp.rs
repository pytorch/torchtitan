// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Per-layer hybrid parallelism dynamic programming solver (Galvatron DP).
//!
//! # Purpose and Design Rationale
//! Searches over layer-wise hybrid parallelism configurations (varying `dp_shard`,
//! `dp_replicate`, `tp`, `sp`, and `reshard_after_forward` across homogeneous and
//! heterogeneous layers) subject to per-GPU memory bounds. Uses topology-aware device
//! ordering so high-bandwidth intra-node domains carry Tensor Parallelism while outer
//! domains carry Data/Sharded Parallelism.
//!
//! # Academic Background and Formal Definitions
//! - **Galvatron Per-Layer Hybrid Parallelism DP**: Let `S` be the finite set of feasible
//!   intra-layer parallelism tuples `(dp_shard, dp_replicate, tp, cp)` whose product equals
//!   the stage device count `W_stage`. Dynamic programming optimizes
//!   `F(l, M, s) = min_{s' in S} (F(l - 1, M - m(l, s), s') + c(l, s) + r(s' -> s))`
//!   balancing per-layer execution time `c(l, s)`, cross-layer resharding `r(s' -> s)`,
//!   and cumulative activation/state memory `m(l, s)`.
//!
//! # Public API Overview
//! - [`GalvatronDpSolver`]: [`SubproblemSolver`] optimizing per-layer parallel specs and
//!   matching state residencies within `time_budget_ms`.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::galvatron_dp::GalvatronDpSolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! assert_eq!(GalvatronDpSolver.name(), "galvatron_dp");
//! ```
//!
//! # References
//! - Miao et al., "Galvatron: Efficient Transformer Training over Multiple GPUs Using
//!   Automatic Parallelism," VLDB 2023.
//! - Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
//!   Deep Learning," OSDI 2022.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BlockParallelSpec, BottleneckReport, PlanState};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::TaskGraph;
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Layer-wise hybrid parallelism DP subproblem solver.
#[derive(Debug, Default, Clone, Copy)]
pub struct GalvatronDpSolver;

fn candidate_parallel_specs(group_size: u32, is_moe: bool) -> Vec<BlockParallelSpec> {
    let mut specs = Vec::new();
    let mut tp = 1u32;
    while tp <= group_size {
        if group_size % tp == 0 {
            let rem = group_size / tp;
            specs.push(BlockParallelSpec::new(rem, 1, tp, tp, 1, 1));
            if rem >= 2 && rem % 2 == 0 {
                specs.push(BlockParallelSpec::new(rem / 2, 2, tp, tp, 1, 1));
            }
            if rem > 1 {
                specs.push(BlockParallelSpec::new(1, rem, tp, tp, 1, 1));
            }
            if is_moe && rem >= 2 {
                specs.push(BlockParallelSpec::new(1, 1, tp, tp, 1, rem));
                if tp == 1 && rem >= 4 && rem % 2 == 0 {
                    specs.push(BlockParallelSpec::new(2, 1, 1, 1, 1, rem / 2));
                }
            }
        }
        tp = tp.saturating_mul(2);
    }
    specs.sort();
    specs.dedup();
    specs
}

impl SubproblemSolver for GalvatronDpSolver {
    fn name(&self) -> &'static str {
        "galvatron_dp"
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
        let mut best_plan = plan.clone();
        let mut best_us = if base_eval.metrics.feasible {
            base_eval.metrics.objective_us
        } else {
            f64::INFINITY
        };

        // Group units by layer_id so Forward/BackwardInput/BackwardWeight share one parallel spec.
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0);
        for layer in 0..=max_layer {
            if start.elapsed().as_millis() as u64 >= time_budget_ms {
                break;
            }
            let layer_units: Vec<usize> = graph
                .units
                .iter()
                .enumerate()
                .filter_map(|(i, u)| (u.layer_id == layer).then_some(i))
                .collect();
            if layer_units.is_empty() {
                continue;
            }
            let devs = &best_plan.unit_bindings[layer_units[0]].devices;
            let group_size = devs.len() as u32;
            if group_size <= 1 {
                continue;
            }
            let arch = &graph.archetypes[graph.units[layer_units[0]].archetype_id as usize];
            for spec in candidate_parallel_specs(group_size, arch.is_moe) {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                if spec == best_plan.unit_bindings[layer_units[0]].parallel {
                    continue;
                }
                let mut cand = best_plan.clone();
                for &uid in &layer_units {
                    if cand.unit_bindings[uid].devices.len() as u32 == spec.total_group_size() {
                        cand.unit_bindings[uid].parallel = spec;
                    }
                    if let Some(sid) = graph.units[uid].state_id {
                        let res = &mut cand.state_residencies[sid as usize];
                        if res.devices.len() as u32 == spec.total_group_size() {
                            res.shard_group_size = spec.dp_shard;
                            let mut axes = Vec::new();
                            if spec.ep > 1 {
                                axes.push("ep".to_string());
                                axes.push("dp_shard".to_string());
                            } else {
                                if spec.dp_replicate > 1 {
                                    axes.push("dp_replicate".to_string());
                                }
                                if spec.dp_shard > 1 {
                                    axes.push("dp_shard".to_string());
                                }
                            }
                            if spec.tp > 1 {
                                axes.push("tp".to_string());
                            }
                            if spec.cp > 1 {
                                axes.push("cp".to_string());
                            }
                            res.shard_axes = axes;
                        }
                    }
                }
                let ev = evaluate_tier1(graph, topology, oracle, &cand, fragmentation_margin);
                if ev.metrics.feasible && ev.metrics.objective_us + 1e-3 < best_us {
                    best_us = ev.metrics.objective_us;
                    best_plan = cand;
                }
            }
        }

        if best_plan != *plan {
            Some(best_plan)
        } else {
            None
        }
    }
}
