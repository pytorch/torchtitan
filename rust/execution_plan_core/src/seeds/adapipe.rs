// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! AdaPipe (ASPLOS'24) two-level dynamic programming seed generator.
//!
//! Jointly selects heterogeneous contiguous pipeline stage boundaries and per-stage
//! activation recomputation levels (`{0%, 25%, 50%, 75%, 100%}`) in `O(L^2 * P * R)`
//! time to minimize maximum stage compute load subject to per-device usable HBM limits
//! (`dev.usable_mem_bytes()`), then maps the DP optimum to a valid `PlanState` respecting
//! shared `StateId` and `AutogradCtx` co-location.

use crate::ir::{DeviceId, ExecUnitKind, HardwareProfile, StateId, TaskGraph, ValueKind};
use crate::plan::{PlanState, ValuePolicy};
use crate::seeds::contiguous_1f1b::build_pp_plan;
use crate::traits::SeedGenerator;

pub struct AdaPipeSeed;

const RECOMPUTE_LEVELS: [u32; 5] = [0, 25, 50, 75, 100];

/// Exact per-layer compute, recomputation, activation, workspace, and state summary.
struct LayerStats {
    base_us: Vec<f64>,
    recompute_us: Vec<f64>,
    ctx_bytes_per_mb: Vec<u64>,
    transient_bytes_per_mb: Vec<u64>,
    max_ws_bytes: Vec<u64>,
    state_ids: Vec<Vec<StateId>>,
    primary_state: Vec<Option<StateId>>,
    state_total_bytes: Vec<u64>,
}

fn collect_layer_stats(graph: &TaskGraph) -> LayerStats {
    let num_layers = (graph.num_layers as usize).max(1);
    let num_mbs = graph.num_microbatches.max(1) as u64;

    let mut base_us = vec![0.0f64; num_layers];
    let mut recompute_us = vec![0.0f64; num_layers];
    let mut ctx_total_bytes = vec![0u64; num_layers];
    let mut transient_total_bytes = vec![0u64; num_layers];
    let mut max_ws_bytes = vec![0u64; num_layers];
    let mut state_ids: Vec<Vec<StateId>> = vec![Vec::new(); num_layers];
    let mut primary_state: Vec<Option<StateId>> = vec![None; num_layers];

    for u in &graph.units {
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let prof = graph.unit_profile(u.id);
        base_us[lid] += prof.gpu_latency.center_us.max(0.0);
        let ws = prof.workspace_p99_bytes.max(prof.workspace_bytes);
        if ws > max_ws_bytes[lid] {
            max_ws_bytes[lid] = ws;
        }
        if let Some(sid) = u.state_id {
            if primary_state[lid].is_none() {
                primary_state[lid] = Some(sid);
            }
            if !state_ids[lid].contains(&sid) {
                state_ids[lid].push(sid);
            }
        }
    }

    for v in &graph.values {
        if v.nbytes == 0 {
            continue;
        }
        let Some(prod_uid) = v.producer else {
            continue;
        };
        let pu = prod_uid as usize;
        if pu >= graph.units.len() {
            continue;
        }
        let lid = (graph.units[pu].layer_id as usize).min(num_layers - 1);
        match v.kind {
            ValueKind::AutogradCtx => {
                ctx_total_bytes[lid] = ctx_total_bytes[lid].saturating_add(v.nbytes);
                recompute_us[lid] += graph.unit_profile(prod_uid).gpu_latency.center_us.max(0.0);
            }
            ValueKind::Transient => {
                transient_total_bytes[lid] = transient_total_bytes[lid].saturating_add(v.nbytes);
            }
            ValueKind::State => {}
        }
    }

    let ctx_bytes_per_mb: Vec<u64> = ctx_total_bytes
        .iter()
        .map(|&b| b.div_ceil(num_mbs))
        .collect();
    let transient_bytes_per_mb: Vec<u64> = transient_total_bytes
        .iter()
        .map(|&b| b.div_ceil(num_mbs))
        .collect();
    let state_total_bytes: Vec<u64> = graph
        .states
        .iter()
        .map(|s| {
            s.param_bytes
                .saturating_add(s.grad_bytes)
                .saturating_add(s.opt_bytes)
        })
        .collect();

    LayerStats {
        base_us,
        recompute_us,
        ctx_bytes_per_mb,
        transient_bytes_per_mb,
        max_ws_bytes,
        state_ids,
        primary_state,
        state_total_bytes,
    }
}

/// DP solution: contiguous layer boundaries `splits[s]..splits[s+1]` and per-stage recompute %.
struct DpSolution {
    /// Length `eff_p + 1`, with `splits[0] = 0` and `splits[eff_p] = num_layers`.
    splits: Vec<usize>,
    /// Length `eff_p`, chosen recompute percentage in `{0, 25, 50, 75, 100}` per stage.
    recomp_pct: Vec<u32>,
}

/// Solve the AdaPipe O(L^2 * P * R_levels) DP minimizing maximum stage load under
/// `mem_scale * dev.usable_mem_bytes()` per GPU.
fn solve_adapipe_dp(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    stats: &LayerStats,
    mem_scale: f64,
) -> Option<DpSolution> {
    let num_layers = (graph.num_layers as usize).max(1);
    let eff_p = gpus.len().min(num_layers);
    if eff_p == 0 {
        return None;
    }

    let num_mbs = graph.num_microbatches.max(1) as usize;
    let cap = eff_p.min(num_mbs);

    // dp[s][j] = min max-stage-load partitioning layers 0..j across stages 0..=s.
    let mut dp = vec![vec![f64::INFINITY; num_layers + 1]; eff_p];
    let mut prev_split = vec![vec![0usize; num_layers + 1]; eff_p];
    let mut chosen_recomp = vec![vec![0u32; num_layers + 1]; eff_p];

    let num_states = stats.state_total_bytes.len();
    let mut state_stamp = vec![0u32; num_states];
    let mut stamp = 0u32;

    for s in 0..eff_p {
        let dev = &hw.devices[gpus[s] as usize];
        let mem_limit = ((dev.usable_mem_bytes() as f64) * mem_scale) as u64;
        let in_flight = cap.saturating_sub(s).max(1) as u64;

        let i_min = if s == 0 { 0 } else { s };
        let i_max = if s == 0 {
            0
        } else {
            num_layers.saturating_sub(eff_p - s)
        };
        let j_upper = num_layers.saturating_sub(eff_p - 1 - s);

        for i in i_min..=i_max {
            let prefix_load = if s == 0 { 0.0 } else { dp[s - 1][i] };
            if !prefix_load.is_finite() {
                continue;
            }

            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                state_stamp.fill(0);
                stamp = 1;
            }

            let mut state_bytes = 0u64;
            let mut stage_base_us = 0.0f64;
            let mut stage_recomp_us = 0.0f64;
            let mut stage_ctx_per_mb = 0u64;
            let mut stage_max_ws = 0u64;
            let mut stage_max_trans = 0u64;
            let mut stage_max_ctx_layer = 0u64;

            for j in (i + 1)..=j_upper {
                let l = j - 1;
                for &sid in &stats.state_ids[l] {
                    let si = sid as usize;
                    if si < num_states && state_stamp[si] != stamp {
                        state_stamp[si] = stamp;
                        state_bytes = state_bytes.saturating_add(stats.state_total_bytes[si]);
                    }
                }
                stage_base_us += stats.base_us[l];
                stage_recomp_us += stats.recompute_us[l];
                stage_ctx_per_mb = stage_ctx_per_mb.saturating_add(stats.ctx_bytes_per_mb[l]);
                stage_max_ws = stage_max_ws.max(stats.max_ws_bytes[l]);
                stage_max_trans = stage_max_trans.max(stats.transient_bytes_per_mb[l]);
                stage_max_ctx_layer = stage_max_ctx_layer.max(stats.ctx_bytes_per_mb[l]);

                // Pick lowest-compute feasible recompute level in {0, 25, 50, 75, 100}.
                let mut best_for_span: Option<(f64, u32)> = None;
                for &r_pct in &RECOMPUTE_LEVELS {
                    let keep_frac = (100 - r_pct) as f64 / 100.0;
                    let retained_ctx = ((stage_ctx_per_mb as f64) * keep_frac).ceil() as u64;
                    let act_peak = retained_ctx.saturating_mul(in_flight);
                    let working_ctx = if r_pct > 0 { stage_max_ctx_layer } else { 0 };
                    let est_peak = state_bytes
                        .saturating_add(act_peak)
                        .saturating_add(working_ctx)
                        .saturating_add(stage_max_trans)
                        .saturating_add(stage_max_ws);

                    if est_peak <= mem_limit {
                        let recomp_frac = (r_pct as f64) / 100.0;
                        let stage_load = stage_base_us + recomp_frac * stage_recomp_us;
                        best_for_span = Some((stage_load, r_pct));
                        break;
                    }
                }

                if let Some((stage_load, r_pct)) = best_for_span {
                    let cand = prefix_load.max(stage_load);
                    if cand < dp[s][j] {
                        dp[s][j] = cand;
                        prev_split[s][j] = i;
                        chosen_recomp[s][j] = r_pct;
                    }
                }
            }
        }
    }

    if !dp[eff_p - 1][num_layers].is_finite() {
        return None;
    }

    let mut splits = vec![0usize; eff_p + 1];
    let mut recomp_pct = vec![0u32; eff_p];
    let mut cur_j = num_layers;
    splits[eff_p] = num_layers;
    for s in (0..eff_p).rev() {
        recomp_pct[s] = chosen_recomp[s][cur_j];
        let i = prev_split[s][cur_j];
        splits[s] = i;
        cur_j = i;
    }

    Some(DpSolution { splits, recomp_pct })
}

/// Map an AdaPipe DP solution to a valid `PlanState`, honoring shared `StateId` and
/// `AutogradCtx` co-location constraints.
fn materialize_dp_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    stats: &LayerStats,
    sol: &DpSolution,
    seed_name: &str,
) -> PlanState {
    let num_layers = (graph.num_layers as usize).max(1);
    let eff_p = sol.recomp_pct.len();
    let mut layer_dev = vec![gpus[0]; num_layers];

    for s in 0..eff_p {
        let start = sol.splits[s];
        let end = sol.splits[s + 1].min(num_layers);
        for d in &mut layer_dev[start..end] {
            *d = gpus[s];
        }
    }

    // Co-locate layers sharing a physical StateId (looped cores / tied weights).
    let mut state_owner: Vec<Option<DeviceId>> = vec![None; graph.states.len()];
    for l in 0..num_layers {
        if let Some(sid) = stats.primary_state[l] {
            let si = sid as usize;
            if si < state_owner.len() {
                if let Some(owner) = state_owner[si] {
                    layer_dev[l] = owner;
                } else {
                    state_owner[si] = Some(layer_dev[l]);
                }
            }
        }
    }

    let cap = (eff_p as u32).min(graph.num_microbatches.max(1));
    let mut plan = build_pp_plan(graph, hw, &layer_dev, seed_name, cap, true);

    // Apply each stage's DP-chosen recomputation fraction to AutogradCtx values on that GPU,
    // prioritizing highest bytes-per-microsecond efficiency and longest lifespan first.
    let mut dev_recomp_pct = vec![0u32; hw.devices.len()];
    for s in 0..eff_p {
        dev_recomp_pct[gpus[s] as usize] = sol.recomp_pct[s];
    }

    let mut per_dev_ctx: Vec<Vec<(usize, f64, u32, u32, u32)>> = vec![Vec::new(); hw.devices.len()];
    for (vid, val) in graph.values.iter().enumerate() {
        if val.kind != ValueKind::AutogradCtx || val.nbytes == 0 {
            continue;
        }
        let Some(prod_uid) = val.producer else {
            continue;
        };
        let pu = prod_uid as usize;
        if pu >= graph.units.len() {
            continue;
        }
        let d = plan.primary_device(prod_uid) as usize;
        let recomp_us = graph.unit_profile(prod_uid).gpu_latency.center_us.max(1e-6);
        let eff = (val.nbytes as f64) / recomp_us;
        let u = &graph.units[pu];
        per_dev_ctx[d].push((vid, eff, u.loop_iter, u.layer_id, u.microbatch));
    }

    for (d, list) in per_dev_ctx.iter_mut().enumerate() {
        let pct = dev_recomp_pct[d];
        if pct == 0 || list.is_empty() {
            continue;
        }
        list.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
                .then_with(|| a.0.cmp(&b.0))
        });
        let count = (list.len().saturating_mul(pct as usize)).div_ceil(100);
        for &(vid, _, _, _, _) in list.iter().take(count) {
            plan.value_policies[vid] = ValuePolicy::Recompute;
        }
    }

    // Defensive check: if any AutogradCtx has a backward consumer not co-located with its
    // producer (e.g., if paired_forward was omitted in the graph), force Recompute so
    // verify_static_constraints is strictly satisfied.
    for (vid, val) in graph.values.iter().enumerate() {
        if val.kind != ValueKind::AutogradCtx
            || plan.value_policies[vid] == ValuePolicy::Recompute
        {
            continue;
        }
        if let Some(prod_uid) = val.producer {
            let pu = prod_uid as usize;
            if pu >= plan.unit_devices.len() {
                continue;
            }
            let prod_devs = &plan.unit_devices[pu];
            for &cons_uid in &val.consumers {
                let cu = cons_uid as usize;
                if cu < graph.units.len()
                    && matches!(
                        graph.units[cu].kind,
                        ExecUnitKind::BackwardInput
                            | ExecUnitKind::BackwardWeight
                            | ExecUnitKind::BackwardCombined
                    )
                    && &plan.unit_devices[cu] != prod_devs
                {
                    plan.value_policies[vid] = ValuePolicy::Recompute;
                    break;
                }
            }
        }
    }

    plan
}

impl SeedGenerator for AdaPipeSeed {
    fn name(&self) -> &'static str {
        "adapipe"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        if graph.units.is_empty() {
            return Vec::new();
        }
        let gpus = hw.gpu_devices();
        if gpus.is_empty() {
            return Vec::new();
        }

        let stats = collect_layer_stats(graph);
        let mut out = Vec::new();

        if let Some(sol) = solve_adapipe_dp(graph, hw, &gpus, &stats, 1.0) {
            out.push(materialize_dp_plan(
                graph,
                hw,
                &gpus,
                &stats,
                &sol,
                "adapipe_dp_opt",
            ));
        }

        // Also solve under an 85% headroom budget to accommodate p99 workspace spikes.
        if let Some(sol_safe) = solve_adapipe_dp(graph, hw, &gpus, &stats, 0.85) {
            let safe_plan = materialize_dp_plan(
                graph,
                hw,
                &gpus,
                &stats,
                &sol_safe,
                "adapipe_dp_safe",
            );
            let duplicate = out.last().is_some_and(|prev| {
                prev.unit_devices == safe_plan.unit_devices
                    && prev.value_policies == safe_plan.value_policies
            });
            if !duplicate {
                out.push(safe_plan);
            }
        }

        out
    }
}
