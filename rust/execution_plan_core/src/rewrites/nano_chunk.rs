// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Domino-style nano-batch and micro-chunk splitting rewrite rule (`NanoBatchChunkSplitRewrite`).
//!
//! # Purpose and Design Rationale
//! Implements fine-grained micro-chunk and nano-batch schedule rewrites over micro-chunkable
//! subgraphs (units with `can_split_bw` or MoE archetypes) to increase compute-communication
//! overlap and control peak activation memory:
//! 1. **Wave Admission Tuning**: Adjusts `ScheduleSpec::max_active_microbatches` across
//!    nano-batch concurrency levels (expanding on pipelined schedules with bubble/comm stalls,
//!    or contracting under `BottleneckKind::MemoryExceeded` and single-stage data parallelism).
//! 2. **Fine-Grained Microbatch Slope & Dual-Stream Interleaving**: Mutates `mb_priority_slope`
//!    and interleaves dispatch priorities across micro-chunkable dense/MoE subgraphs so
//!    backward weight compute (`B_w`) overlaps with AllToAll, P2P, and FSDP collectives.
//! 3. **Memory-Guided Selective Rematerialization**: Under `BottleneckKind::MemoryExceeded`,
//!    applies `SelectiveRemat` or `Recompute` onto the heaviest micro-chunkable transient
//!    activation values to restore feasibility without sacrificing intra-block parallelism.
//!
//! # Public API Overview
//! - [`NanoBatchChunkSplitRewrite`]: Implements [`crate::traits::GraphRewriteRule`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::rewrites::nano_chunk::NanoBatchChunkSplitRewrite;
//! use execution_plan_core::traits::GraphRewriteRule;
//!
//! assert_eq!(NanoBatchChunkSplitRewrite.name(), "nano_batch_chunk_split");
//! assert!(NanoBatchChunkSplitRewrite.priority() > 0);
//! ```
//!
//! # References
//! - Wang et al., "Domino: Eliminating Communication in LLM Training via Generic Tensor
//!   Slicing and Overlapping," arXiv:2409.15241, 2024.
//! - DeepSeek-AI, "DeepSeek-V3 Technical Report" (DualPipe nano-batch chunk overlap),
//!   arXiv:2412.19437, 2024.

use crate::ir::plan::{
    BottleneckKind, BottleneckReport, PlanState, SlackInsertionPolicy, ValueLifecycle,
};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{ExecUnitKind, TaskGraph, ValueKind};
use crate::traits::GraphRewriteRule;
use std::collections::BTreeSet;

/// Domino-style nano-batch / micro-chunk splitting rewrite rule.
#[derive(Debug, Default, Clone, Copy)]
pub struct NanoBatchChunkSplitRewrite;

fn is_micro_chunkable_unit(graph: &TaskGraph, uid: usize) -> bool {
    let unit = &graph.units[uid];
    let arch = &graph.archetypes[unit.archetype_id as usize];
    unit.can_split_bw || arch.is_moe
}

impl GraphRewriteRule for NanoBatchChunkSplitRewrite {
    fn name(&self) -> &'static str {
        "nano_batch_chunk_split"
    }

    fn priority(&self) -> u32 {
        70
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
        let has_chunkable = (0..graph.units.len()).any(|uid| is_micro_chunkable_unit(graph, uid));
        if !has_chunkable {
            return out;
        }

        let stage_groups: BTreeSet<&[u32]> = plan
            .unit_bindings
            .iter()
            .map(|b| b.devices.as_slice())
            .collect();
        let num_stages = stage_groups.len().max(1);
        let num_mbs = graph.wave.num_microbatches.max(1);
        let cur_active = plan.schedule.max_active_microbatches.max(1);

        // 1. Adjust `max_active_microbatches` for nano-batch wave overlap or OOM relief.
        if num_stages > 1 {
            let targets = if bottleneck.kind == BottleneckKind::MemoryExceeded {
                vec![(cur_active / 2).max(1), num_stages as u32]
            } else {
                vec![
                    (num_stages as u32).min(num_mbs),
                    (num_stages as u32 * 2).min(num_mbs),
                    num_mbs,
                ]
            };
            let mut tried = BTreeSet::new();
            for cap in targets {
                let cap = cap.clamp(1, num_mbs);
                if cap != cur_active && tried.insert(cap) {
                    let mut cand = plan.clone();
                    cand.schedule.max_active_microbatches = cap;
                    cand.seed_name = format!("{}+nano_cap{cap}", plan.seed_name);
                    out.push(cand);
                }
            }
        } else if cur_active > 1 {
            // Single-stage data-parallel execution minimizes activation memory at cap = 1.
            let mut cand = plan.clone();
            cand.schedule.max_active_microbatches = 1;
            cand.seed_name = format!("{}+nano_cap1", plan.seed_name);
            out.push(cand);
        }

        // 2. Split backward into B_x / B_w nano-chunks and tune wave priority slope.
        let has_split_bw_units = graph
            .units
            .iter()
            .any(|u| u.kind == ExecUnitKind::BackwardWeight);
        if has_split_bw_units && num_stages > 1 {
            for (slope, policy) in [
                (64i32, SlackInsertionPolicy::InFlightLookaheadGuard),
                (256i32, SlackInsertionPolicy::InFlightLookaheadGuard),
                (0i32, SlackInsertionPolicy::ReadyCriticalGuard),
            ] {
                if plan.schedule.mb_priority_slope != slope
                    || !plan.schedule.defer_backward_weight
                    || plan.schedule.slack_insertion_policy != policy
                {
                    let mut cand = plan.clone();
                    cand.schedule.defer_backward_weight = true;
                    cand.schedule.mb_priority_slope = slope;
                    cand.schedule.slack_insertion_policy = policy;
                    // Prioritize BackwardInput ahead of Forward on micro-chunkable subgraphs
                    // while pushing BackwardWeight into overlap slack windows.
                    for (uid, unit) in graph.units.iter().enumerate() {
                        if !is_micro_chunkable_unit(graph, uid) {
                            continue;
                        }
                        let lid = unit.layer_id as i32;
                        cand.schedule.unit_priority[uid] = match unit.kind {
                            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                                92_000 + lid * 8
                            }
                            ExecUnitKind::Forward | ExecUnitKind::Glue => 42_000 - lid * 8,
                            ExecUnitKind::BackwardWeight => -24_000 + lid * 8,
                            ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => {
                                -40_000 + lid * 8
                            }
                        };
                    }
                    cand.seed_name = format!("{}+nano_wave{slope}", plan.seed_name);
                    out.push(cand);
                }
            }
        }

        // 3. Under MemoryExceeded, rematerialize the heaviest micro-chunkable transient values.
        if bottleneck.kind == BottleneckKind::MemoryExceeded {
            let mut heavy_vals: Vec<(u64, usize, String)> = Vec::new();
            for (vid, val) in graph.values.iter().enumerate() {
                if val.kind != ValueKind::Transient {
                    continue;
                }
                if !matches!(plan.value_lifecycles[vid], ValueLifecycle::Keep) {
                    continue;
                }
                let Some(prod) = val.producer else {
                    continue;
                };
                let p_idx = prod as usize;
                if p_idx >= graph.units.len() || !is_micro_chunkable_unit(graph, p_idx) {
                    continue;
                }
                let arch = graph.archetype_for_unit(prod);
                let remat_mode = arch
                    .remat_modes
                    .iter()
                    .find(|m| m.as_str() != "none" && m.as_str() != "full")
                    .cloned()
                    .unwrap_or_else(|| "full".to_string());
                heavy_vals.push((val.nbytes, vid, remat_mode));
            }
            heavy_vals.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            if !heavy_vals.is_empty() {
                let half_count = heavy_vals.len().div_ceil(2);
                let mut cand = plan.clone();
                for &(_, vid, ref mode) in heavy_vals.iter().take(half_count) {
                    cand.value_lifecycles[vid] = if mode == "full" {
                        ValueLifecycle::Recompute
                    } else {
                        ValueLifecycle::SelectiveRemat { mode: mode.clone() }
                    };
                }
                cand.seed_name = format!("{}+nano_remat", plan.seed_name);
                out.push(cand);
            }
        }

        out
    }
}
