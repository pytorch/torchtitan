// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Schedule, overlap, prefetch, and bubble-filling neighborhood moves (5 `MoveOperator`s).
//!
//! # Purpose and Design Rationale
//! Explores multi-engine scheduling (`Sigma`), collective algorithm routing, block compile
//! modes, and Zero-Bubble `B_w` packing:
//! 1. [`ScheduleTuningMove`]: Adjusts `max_active_microbatches` and boosts critical unit
//!    priorities.
//! 2. [`CommOverlapTierMove`]: Rotates collective algorithms (`Ring`, `Tree`, `Hierarchical`,
//!    `RailAllToAll`) across edges traversing congested links.
//! 3. [`PrefetchGranularityMove`]: Toggles block compile modes (`AotInductorCudaGraph` <->
//!    `AotInductorEager`) and per-layer `reshard_after_forward` granularity.
//! 4. [`BubbleFillBwMove`]: Toggles `defer_backward_weight` and re-weights `BackwardWeight`
//!    priorities to fill pipeline bubbles.
//! 5. [`MicrobatchWaveOrderMove`]: Switches forward-first vs. backward-first tie-breaking
//!    and toggles `staggered_optimizer`.
//!
//! # Public API Overview
//! - [`ScheduleTuningMove`], [`CommOverlapTierMove`], [`PrefetchGranularityMove`],
//!   [`BubbleFillBwMove`], [`MicrobatchWaveOrderMove`]: All implement
//!   [`crate::traits::MoveOperator`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::moves::schedule_overlap::BubbleFillBwMove;
//! use execution_plan_core::traits::MoveOperator;
//!
//! assert_eq!(BubbleFillBwMove.name(), "bubble_fill_bw");
//! ```
//!
//! # References
//! - Qi et al., "Zero Bubble Pipeline Parallelism," ICLR 2024.
//! - Chen et al., "Centauri: Enabling Efficient Scheduling for Communication-Computation
//!   Overlap in Large Model Training via Communication Partitioning," ASPLOS 2024.

use crate::ir::plan::{BlockCompileMode, BottleneckReport, PlanState, SlackInsertionPolicy};
use crate::ir::probe::OracleTable;
use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
use crate::ir::{ExecUnitKind, TaskGraph};
use crate::traits::MoveOperator;

/// Tunes `max_active_microbatches` and critical-path dispatch priority.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScheduleTuningMove;

impl MoveOperator for ScheduleTuningMove {
    fn name(&self) -> &'static str {
        "schedule_tuning"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        let distinct_stage_groups: std::collections::BTreeSet<&[u32]> = plan
            .unit_bindings
            .iter()
            .map(|b| b.devices.as_slice())
            .collect();
        let is_pipelined = distinct_stage_groups.len() > 1;
        let cur = plan.schedule.max_active_microbatches.max(1);
        if is_pipelined {
            for next_cap in [
                cur.saturating_sub(1).max(1),
                (cur + 1).min(graph.wave.num_microbatches.max(1)),
            ] {
                if next_cap != cur {
                    let mut c = plan.clone();
                    c.schedule.max_active_microbatches = next_cap;
                    out.push(c);
                }
            }
        } else if cur > 1 {
            // Single-stage data-parallel plans gain zero concurrency from cap > 1 while multiplying
            // peak activation memory linearly; offer immediate reduction back to cap = 1.
            let mut c = plan.clone();
            c.schedule.max_active_microbatches = 1;
            out.push(c);
        }
        for slope in [0i32, 64, 256, 100_000] {
            if plan.schedule.mb_priority_slope != slope {
                let mut c = plan.clone();
                c.schedule.mb_priority_slope = slope;
                out.push(c);
            }
        }
        for policy in [
            SlackInsertionPolicy::InFlightLookaheadGuard,
            SlackInsertionPolicy::ReadyCriticalGuard,
            SlackInsertionPolicy::WorkConserving,
        ] {
            if plan.schedule.slack_insertion_policy != policy {
                let mut c = plan.clone();
                c.schedule.slack_insertion_policy = policy;
                if policy != SlackInsertionPolicy::WorkConserving {
                    c.schedule.defer_backward_weight = true;
                }
                out.push(c);
            }
        }
        if !bottleneck.critical_unit_ids.is_empty() {
            let mut c = plan.clone();
            for &uid in &bottleneck.critical_unit_ids {
                if (uid as usize) < c.schedule.unit_priority.len() {
                    c.schedule.unit_priority[uid as usize] += 25;
                }
            }
            out.push(c);
        }
        out
    }
}

/// Switches collective algorithms (`Ring`, `Tree`, `Hierarchical`, `RailAllToAll`) to relieve link congestion.
#[derive(Debug, Default, Clone, Copy)]
pub struct CommOverlapTierMove;

impl MoveOperator for CommOverlapTierMove {
    fn name(&self) -> &'static str {
        "comm_overlap_tier"
    }

    fn propose(
        &self,
        _graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        for alg in [
            CollectiveAlgorithm::Hierarchical,
            CollectiveAlgorithm::Ring,
            CollectiveAlgorithm::Tree,
            CollectiveAlgorithm::TwoDimHierAllToAll,
        ] {
            if plan.edge_layouts.iter().all(|e| e.comm_alg == alg) {
                continue;
            }
            let mut c = plan.clone();
            for e in &mut c.edge_layouts {
                e.comm_alg = alg;
            }
            out.push(c);
        }
        out
    }
}

/// Adjusts block compile mode and per-layer resharding prefetch granularity.
#[derive(Debug, Default, Clone, Copy)]
pub struct PrefetchGranularityMove;

impl MoveOperator for PrefetchGranularityMove {
    fn name(&self) -> &'static str {
        "prefetch_granularity"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        // Variant 1: Toggle alternating layer reshard_after_forward (partial ZeRO-2/ZeRO-3 hybrid).
        if plan.state_residencies.len() >= 2
            && plan.state_residencies.iter().any(|s| s.is_sharded_collective())
        {
            let mut c = plan.clone();
            for (idx, s) in c.state_residencies.iter_mut().enumerate() {
                if s.is_sharded_collective() {
                    s.reshard_after_forward = idx % 2 == 0;
                }
            }
            out.push(c);
        }
        // Variant 1b: Tune async cross-layer weight prefetch distance `{0, 1, 2}` for sharded/offloaded states.
        if plan
            .state_residencies
            .iter()
            .any(|s| s.is_sharded_collective() || s.cpu_offload)
        {
            for dist in [0u32, 1u32, 2u32] {
                let already = plan
                    .state_residencies
                    .iter()
                    .filter(|s| s.is_sharded_collective() || s.cpu_offload)
                    .all(|s| s.prefetch_distance == dist);
                if !already {
                    let mut c = plan.clone();
                    for s in &mut c.state_residencies {
                        if s.is_sharded_collective() || s.cpu_offload {
                            s.prefetch_distance = dist;
                        }
                    }
                    out.push(c);
                }
            }
        }
        // Variant 2: Explore compile mode globally (`AotInductorEager`, `AotInductorCudaGraph`, `ExplicitPythonOp`).
        for target_mode in [
            BlockCompileMode::AotInductorEager,
            BlockCompileMode::AotInductorCudaGraph,
            BlockCompileMode::ExplicitPythonOp,
        ] {
            let mut c2 = plan.clone();
            let mut changed = false;
            for (uid, b) in c2.unit_bindings.iter_mut().enumerate() {
                if !graph.units[uid].non_exportable && graph.units[uid].kind != ExecUnitKind::Glue {
                    if b.compile_mode != target_mode {
                        b.compile_mode = target_mode;
                        changed = true;
                    }
                }
            }
            if changed {
                out.push(c2);
            }
        }
        out
    }
}

/// Packs `BackwardWeight` (`B_w`) executions into idle pipeline bubbles.
#[derive(Debug, Default, Clone, Copy)]
pub struct BubbleFillBwMove;

impl MoveOperator for BubbleFillBwMove {
    fn name(&self) -> &'static str {
        "bubble_fill_bw"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        if !graph
            .units
            .iter()
            .any(|u| u.kind == ExecUnitKind::BackwardWeight)
        {
            return Vec::new();
        }
        let mut c = plan.clone();
        c.schedule.defer_backward_weight = !c.schedule.defer_backward_weight;
        let n = graph.units.len() as i32;
        for (i, u) in graph.units.iter().enumerate() {
            if u.kind == ExecUnitKind::BackwardWeight {
                c.schedule.unit_priority[i] = if c.schedule.defer_backward_weight {
                    -n + u.layer_id as i32
                } else {
                    n + u.layer_id as i32
                };
            }
        }
        vec![c]
    }
}

/// Switches forward-first vs. backward-first microbatch wave order and staggered optimizer.
#[derive(Debug, Default, Clone, Copy)]
pub struct MicrobatchWaveOrderMove;

impl MoveOperator for MicrobatchWaveOrderMove {
    fn name(&self) -> &'static str {
        "microbatch_wave_order"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        let n = graph.units.len() as i32;
        let mut bwd_first = plan.clone();
        for (i, u) in graph.units.iter().enumerate() {
            bwd_first.schedule.unit_priority[i] = match u.kind {
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => 2 * n + u.layer_id as i32,
                ExecUnitKind::Forward | ExecUnitKind::Glue => n - u.layer_id as i32,
                ExecUnitKind::BackwardWeight => -n + u.layer_id as i32,
                ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => -2 * n + u.layer_id as i32,
            };
        }
        out.push(bwd_first);

        let mut staggered = plan.clone();
        staggered.schedule.staggered_optimizer = !staggered.schedule.staggered_optimizer;
        out.push(staggered);
        out
    }
}
