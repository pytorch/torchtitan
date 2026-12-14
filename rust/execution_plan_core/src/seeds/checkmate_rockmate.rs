// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Checkmate / Rockmate / Selective Activation Checkpointing (SAC) Pareto-ranked
//! rematerialization seeds.
//!
//! Ranks every `AutogradCtx` value by memory-saving efficiency `saved_bytes / recompute_us`
//! (highest bytes saved per microsecond of recomputation first) and emits seeds targeting
//! 20%, 40%, 60%, and 80% activation memory-savings budgets, plus a combined `sac_plus_fsdp`
//! seed pairing `ShardedFsdp` parameter residency with top-30% byte/us SAC recomputation.

use crate::ir::{HardwareProfile, TaskGraph, ValueKind};
use crate::plan::{PlanState, StateLayout, ValuePolicy};
use crate::seeds::contiguous_1f1b::{balanced_layer_assignment, build_pp_plan};
use crate::traits::SeedGenerator;

pub struct CheckmateSacSeed;

/// One `AutogradCtx` value ranked by Pareto memory-per-compute-cost efficiency.
#[derive(Debug, Clone, Copy)]
struct SacCandidate {
    vid: usize,
    nbytes: u64,
    bytes_per_us: f64,
    loop_iter: u32,
    layer_id: u32,
    microbatch: u32,
}

/// Rank all `AutogradCtx` values descending by `saved_bytes / recompute_us`.
/// Ties break toward earlier loop iterations, earlier layers, and earlier microbatches
/// (longest 1F1B in-flight lifespan) for maximal peak HBM reduction.
fn rank_ctx_by_efficiency(graph: &TaskGraph) -> Vec<SacCandidate> {
    let mut cands = Vec::new();
    for (vid, val) in graph.values.iter().enumerate() {
        if val.kind != ValueKind::AutogradCtx || val.nbytes == 0 || val.consumers.is_empty() {
            continue;
        }
        let Some(prod_uid) = val.producer else {
            continue;
        };
        let pu = prod_uid as usize;
        if pu >= graph.units.len() {
            continue;
        }
        let recompute_us = graph.unit_profile(prod_uid).gpu_latency.center_us.max(1e-6);
        let bytes_per_us = (val.nbytes as f64) / recompute_us;
        let u = &graph.units[pu];
        cands.push(SacCandidate {
            vid,
            nbytes: val.nbytes,
            bytes_per_us,
            loop_iter: u.loop_iter,
            layer_id: u.layer_id,
            microbatch: u.microbatch,
        });
    }

    cands.sort_by(|a, b| {
        b.bytes_per_us
            .total_cmp(&a.bytes_per_us)
            .then_with(|| a.loop_iter.cmp(&b.loop_iter))
            .then_with(|| a.layer_id.cmp(&b.layer_id))
            .then_with(|| a.microbatch.cmp(&b.microbatch))
            .then_with(|| b.nbytes.cmp(&a.nbytes))
            .then_with(|| a.vid.cmp(&b.vid))
    });
    cands
}

/// Mark highest-efficiency `AutogradCtx` values as `ValuePolicy::Recompute` until at least
/// `budget_pct` percent of total `AutogradCtx` bytes are rematerialized.
fn apply_sac_budget(
    plan: &mut PlanState,
    ranked: &[SacCandidate],
    total_ctx_bytes: u64,
    budget_pct: u64,
) -> usize {
    if ranked.is_empty() || total_ctx_bytes == 0 || budget_pct == 0 {
        return 0;
    }
    let target_bytes = total_ctx_bytes.saturating_mul(budget_pct).div_ceil(100);
    let mut saved_acc = 0u64;
    let mut count = 0usize;
    for c in ranked {
        plan.value_policies[c.vid] = ValuePolicy::Recompute;
        saved_acc = saved_acc.saturating_add(c.nbytes);
        count += 1;
        if saved_acc >= target_bytes {
            break;
        }
    }
    count
}

impl SeedGenerator for CheckmateSacSeed {
    fn name(&self) -> &'static str {
        "checkmate_sac"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        if graph.units.is_empty() || graph.values.is_empty() {
            return Vec::new();
        }
        let gpus = hw.gpu_devices();
        if gpus.is_empty() {
            return Vec::new();
        }

        let ranked = rank_ctx_by_efficiency(graph);
        if ranked.is_empty() {
            return Vec::new();
        }
        let total_ctx_bytes: u64 = ranked
            .iter()
            .fold(0u64, |acc, c| acc.saturating_add(c.nbytes));
        if total_ctx_bytes == 0 {
            return Vec::new();
        }

        let contig = balanced_layer_assignment(graph, &gpus, false);
        let cap = (gpus.len() as u32).min(graph.num_microbatches.max(1));
        let base = build_pp_plan(graph, hw, &contig, "sac_base", cap, true);

        let mut out = Vec::new();

        // Pareto-ranked SAC seeds targeting 20%, 40%, 60%, and 80% memory-savings budgets.
        for &(budget_pct, label) in &[
            (20u64, "checkmate_sac_20pct"),
            (40u64, "checkmate_sac_40pct"),
            (60u64, "checkmate_sac_60pct"),
            (80u64, "checkmate_sac_80pct"),
        ] {
            let mut plan = base.clone();
            plan.seed_name = label.to_string();
            let marked = apply_sac_budget(&mut plan, &ranked, total_ctx_bytes, budget_pct);
            if marked > 0 {
                let duplicate = out
                    .last()
                    .map(|prev: &PlanState| prev.value_policies == plan.value_policies)
                    .unwrap_or(false);
                if !duplicate {
                    out.push(plan);
                }
            }
        }

        // Combined `sac_plus_fsdp`: ShardedFsdp parameter residency + top-30% byte/us SAC.
        if gpus.len() >= 2 && graph.states.iter().any(|s| s.can_shard_fsdp) {
            let mut plan = base;
            plan.seed_name = "sac_plus_fsdp".to_string();
            for (idx, state) in graph.states.iter().enumerate() {
                if state.can_shard_fsdp {
                    plan.state_homes[idx].layout = StateLayout::ShardedFsdp;
                    plan.state_homes[idx].devices = gpus.clone();
                }
            }
            apply_sac_budget(&mut plan, &ranked, total_ctx_bytes, 30);
            out.push(plan);
        }

        out
    }
}
