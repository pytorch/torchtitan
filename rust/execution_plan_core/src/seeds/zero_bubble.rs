// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Zero-Bubble pipeline seed generator (ZB-H1, ZB-H2, and Controllable-Memory V-shape).
//!
//! Emits:
//! - `zb_h1`: 1F1B memory budget (`max_active_microbatches = P`) with aggressive `B_w` deferral.
//! - `zb_h2`: relaxed memory budget (`max_active_microbatches = 2P`) for near-zero bubbles.
//! - `zb_v_min`, `zb_v_half`, `zb_v_full`: V-folded 2-chunk placement (`0..P-1, P-1..0`) with
//!   distinct chunk-0 vs chunk-1 building-block priorities and calibrated admission caps
//!   (`P`, `3P/2`, `2P`).

use crate::ir::{
    DeviceId, ExecUnitKind, HardwareProfile, InterconnectDomain, MeshSpec, TaskGraph, ValueKind,
};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::traits::SeedGenerator;

/// Priority profile for ZB-V chunk-0 vs chunk-1 building blocks.
#[derive(Clone, Copy)]
enum ZbVMode {
    /// Minimum activation memory: drain B_0 and B_1 aggressively before advancing F_1/F_0.
    Min,
    /// Half-memory V-schedule: prioritize apex turnaround B_1 -> B_0 -> F_1 -> F_0.
    Half,
    /// Full-memory V-schedule: keep both V-branches saturated with B_1 -> F_1 -> B_0 -> F_0.
    Full,
}

/// Bind `mesh.size` distinct GPU devices anchored at `primary`, honoring `SameNodeNvlink`.
fn bind_mesh_devices(
    primary: DeviceId,
    mesh: MeshSpec,
    gpus: &[DeviceId],
    hw: &HardwareProfile,
) -> Option<Vec<DeviceId>> {
    let needed = mesh.size as usize;
    if needed == 0 || needed > gpus.len() {
        return None;
    }
    if needed == 1 {
        return Some(vec![primary]);
    }
    let primary_node = hw.devices[primary as usize].node_id;
    let mut devs = Vec::with_capacity(needed);
    devs.push(primary);
    for &g in gpus {
        if devs.len() == needed {
            break;
        }
        if g != primary && hw.devices[g as usize].node_id == primary_node {
            devs.push(g);
        }
    }
    if devs.len() < needed {
        if mesh.domain == InterconnectDomain::SameNodeNvlink {
            for &cand in gpus {
                let node = hw.devices[cand as usize].node_id;
                let node_gpus: Vec<DeviceId> = gpus
                    .iter()
                    .copied()
                    .filter(|&g| hw.devices[g as usize].node_id == node)
                    .take(needed)
                    .collect();
                if node_gpus.len() == needed {
                    return Some(node_gpus);
                }
            }
            return None;
        }
        for &g in gpus {
            if devs.len() == needed {
                break;
            }
            if !devs.contains(&g) {
                devs.push(g);
            }
        }
    }
    if devs.len() == needed {
        Some(devs)
    } else {
        None
    }
}

/// Compute balanced contiguous layer placement across GPUs (respecting single-resident state sharing).
fn contiguous_layer_assignment(graph: &TaskGraph, gpus: &[DeviceId]) -> Vec<DeviceId> {
    let num_layers = (graph.num_layers as usize).max(1);
    let p = gpus.len().max(1);
    if p == 1 {
        return vec![gpus[0]; num_layers];
    }

    let mut layer_cost = vec![0.0f64; num_layers];
    let mut layer_state: Vec<Option<u32>> = vec![None; num_layers];
    for u in &graph.units {
        if !matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            let lid = (u.layer_id as usize).min(num_layers - 1);
            layer_cost[lid] += graph.unit_profile(u.id).gpu_latency.center_us;
            if u.state_id.is_some() && layer_state[lid].is_none() {
                layer_state[lid] = u.state_id;
            }
        }
    }

    let total: f64 = layer_cost.iter().sum();
    let target = (total / (p as f64)).max(1e-6);
    let mut assign = vec![gpus[0]; num_layers];
    let mut acc = 0.0f64;
    let mut stage = 0usize;
    for l in 0..num_layers {
        assign[l] = gpus[stage];
        acc += layer_cost[l];
        let remaining_layers = num_layers - 1 - l;
        let remaining_stages = p - 1 - stage;
        if remaining_stages > 0 {
            let must_advance = remaining_layers <= remaining_stages;
            if must_advance || acc >= target * ((stage + 1) as f64) {
                stage += 1;
            }
        }
    }

    // Co-locate layers sharing a physical StateId when possible.
    let mut state_owner: Vec<Option<DeviceId>> = vec![None; graph.states.len()];
    for l in 0..num_layers {
        if let Some(sid) = layer_state[l] {
            if let Some(owner) = state_owner[sid as usize] {
                assign[l] = owner;
            } else {
                state_owner[sid as usize] = Some(assign[l]);
            }
        }
    }
    assign
}

/// Compute V-folded 2-chunk placement (`0..P-1` for chunk 0, `P-1..0` for chunk 1).
/// Returns `(layer_to_gpu, split_half)` where `[0..split_half)` is chunk 0 and `[split_half..L)` is chunk 1.
fn v_folded_assignment(graph: &TaskGraph, gpus: &[DeviceId]) -> (Vec<DeviceId>, usize) {
    let num_layers = (graph.num_layers as usize).max(1);
    let p = gpus.len();

    let mut layer_cost = vec![0.0f64; num_layers];
    for u in &graph.units {
        if !matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            let lid = (u.layer_id as usize).min(num_layers - 1);
            layer_cost[lid] += graph.unit_profile(u.id).gpu_latency.center_us;
        }
    }

    // Choose split point `half` balancing total cost between chunk 0 and chunk 1,
    // ensuring at least `p` layers in each chunk.
    let total_cost: f64 = layer_cost.iter().sum();
    let mut prefix = 0.0f64;
    let mut best_half = num_layers / 2;
    let mut best_diff = f64::INFINITY;
    for l in 0..num_layers {
        prefix += layer_cost[l];
        let cand_half = l + 1;
        if cand_half >= p && num_layers - cand_half >= p {
            let diff = (2.0 * prefix - total_cost).abs();
            if diff < best_diff {
                best_diff = diff;
                best_half = cand_half;
            }
        }
    }

    let mut assign = vec![gpus[0]; num_layers];
    let mut rank_cost = vec![0.0f64; p];

    // Chunk 0: [0 .. best_half) going 0 -> P-1.
    let chunk0_total: f64 = layer_cost[..best_half].iter().sum();
    let target0 = (chunk0_total / (p as f64)).max(1e-6);
    let mut acc = 0.0f64;
    let mut stage = 0usize;
    for l in 0..best_half {
        assign[l] = gpus[stage];
        rank_cost[stage] += layer_cost[l];
        acc += layer_cost[l];
        let rem_layers = best_half - 1 - l;
        let rem_stages = p - 1 - stage;
        if rem_stages > 0 && (rem_layers <= rem_stages || acc >= target0 * ((stage + 1) as f64)) {
            stage += 1;
        }
    }

    // Chunk 1: [best_half .. num_layers) going P-1 -> 0, balancing combined rank cost.
    let target_combined = (total_cost / (p as f64)).max(1e-6);
    let mut rev_stage = p - 1;
    let mut running_total = 0.0f64;
    let mut completed_ranks = 0usize;
    for l in best_half..num_layers {
        assign[l] = gpus[rev_stage];
        rank_cost[rev_stage] += layer_cost[l];
        let rem_layers = num_layers - 1 - l;
        let rem_stages = rev_stage;
        if rem_stages > 0 {
            let must_advance = rem_layers <= rem_stages;
            let cur_cum = running_total + rank_cost[rev_stage];
            let target_cum = target_combined * ((completed_ranks + 1) as f64);
            if must_advance || cur_cum >= target_cum {
                running_total += rank_cost[rev_stage];
                completed_ranks += 1;
                rev_stage -= 1;
            }
        }
    }

    (assign, best_half)
}

/// Assemble a complete Zero-Bubble `PlanState` given layer assignment and priority function.
fn assemble_zb_plan<F>(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    layer_dev: &[DeviceId],
    seed_name: &str,
    max_active_mbs: u32,
    prio_fn: F,
) -> Option<PlanState>
where
    F: Fn(&crate::ir::ExecUnit) -> i32,
{
    let num_layers = layer_dev.len().max(1);
    let mut unit_devices: Vec<Vec<DeviceId>> = vec![Vec::new(); graph.units.len()];
    let mut unit_priority = vec![0i32; graph.units.len()];
    let mut state_first_dev: Vec<Option<DeviceId>> = vec![None; graph.states.len()];

    for u in &graph.units {
        if matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            continue;
        }
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let devs = bind_mesh_devices(layer_dev[lid], u.mesh, gpus, hw)?;
        if let Some(sid) = u.state_id {
            if state_first_dev[sid as usize].is_none() {
                state_first_dev[sid as usize] = Some(devs[0]);
            }
        }
        unit_devices[u.id as usize] = devs;
        unit_priority[u.id as usize] = prio_fn(u);
    }

    // Enforce AutogradCtx co-location for Forward/Backward pairs.
    for u in &graph.units {
        if let Some(pf) = u.paired_forward {
            if unit_devices[pf as usize].len() == u.mesh.size as usize {
                unit_devices[u.id as usize] = unit_devices[pf as usize].clone();
            }
        }
    }
    for val in &graph.values {
        if val.kind == ValueKind::AutogradCtx {
            if let Some(prod_uid) = val.producer {
                let prod_devs = unit_devices[prod_uid as usize].clone();
                for &cons_uid in &val.consumers {
                    let cons = &graph.units[cons_uid as usize];
                    if matches!(
                        cons.kind,
                        ExecUnitKind::BackwardInput
                            | ExecUnitKind::BackwardWeight
                            | ExecUnitKind::BackwardCombined
                    ) && cons.mesh.size as usize == prod_devs.len()
                    {
                        unit_devices[cons_uid as usize] = prod_devs.clone();
                    }
                }
            }
        }
    }

    // Place Reduce and OptimizerStep on each state's primary owner GPU.
    for u in &graph.units {
        if !matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            continue;
        }
        let primary = u
            .state_id
            .and_then(|sid| state_first_dev[sid as usize])
            .unwrap_or_else(|| {
                let lid = (u.layer_id as usize).min(num_layers - 1);
                layer_dev[lid]
            });
        unit_devices[u.id as usize] = bind_mesh_devices(primary, u.mesh, gpus, hw)?;
        unit_priority[u.id as usize] = prio_fn(u);
    }

    let mut state_homes = Vec::with_capacity(graph.states.len());
    for state in &graph.states {
        let mut users: Vec<DeviceId> = Vec::new();
        for u in &graph.units {
            if u.state_id == Some(state.id) {
                for &d in &unit_devices[u.id as usize] {
                    if !users.contains(&d) {
                        users.push(d);
                    }
                }
            }
        }
        if users.is_empty() {
            users.push(gpus[0]);
        }
        let layout = if users.len() == 1 {
            StateLayout::SingleResident
        } else if state.can_shard_fsdp {
            StateLayout::ShardedFsdp
        } else {
            StateLayout::ReplicatedDdp
        };
        state_homes.push(StateHome {
            state_id: state.id,
            layout,
            devices: users,
        });
    }

    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies: vec![ValuePolicy::Keep; graph.values.len()],
        unit_priority,
        max_active_microbatches: max_active_mbs,
        defer_backward_weight: true,
    })
}

pub struct ZeroBubbleSeed;

impl SeedGenerator for ZeroBubbleSeed {
    fn name(&self) -> &'static str {
        "zero_bubble"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        if gpus.is_empty() {
            return Vec::new();
        }
        let p = gpus.len() as u32;
        let m = graph.num_microbatches.max(1);
        let num_layers = (graph.num_layers as usize).max(1);
        let mut out = Vec::new();

        // 1. ZB-H1 and ZB-H2 on balanced contiguous placement.
        let contig = contiguous_layer_assignment(graph, &gpus);
        let cap_h1 = p.min(m);
        let cap_h2 = (2 * p).min(m);

        // High-priority B_x (never stall upstream activation gradients), mid-priority F,
        // low-priority deferred B_w (oldest microbatch first to fill bubbles).
        let zb_h_prio = |u: &crate::ir::ExecUnit| -> i32 {
            let lid = u.layer_id as i32;
            let mb = u.microbatch as i32;
            match u.kind {
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                    300_000 + lid * 100 - mb * 20
                }
                ExecUnitKind::Forward | ExecUnitKind::FusedGang => 50_000 + lid * 100 - mb * 50,
                ExecUnitKind::BackwardWeight => 5_000 - mb * 20 - lid * 5,
                ExecUnitKind::Reduce => 1_000,
                ExecUnitKind::OptimizerStep => 0,
            }
        };

        if let Some(plan) = assemble_zb_plan(graph, hw, &gpus, &contig, "zb_h1", cap_h1, zb_h_prio)
        {
            out.push(plan);
        }
        if let Some(plan) = assemble_zb_plan(graph, hw, &gpus, &contig, "zb_h2", cap_h2, zb_h_prio)
        {
            out.push(plan);
        }

        // 2. NeurIPS'24 Controllable-Memory V-shape variants (zb_v_min, zb_v_half, zb_v_full).
        if gpus.len() >= 2 && num_layers >= 2 * gpus.len() {
            let (v_dev, half) = v_folded_assignment(graph, &gpus);
            let half_i = half as i32;
            let total_i = num_layers as i32;

            let v_configs = [
                ("zb_v_min", ZbVMode::Min, p.min(m)),
                ("zb_v_half", ZbVMode::Half, ((3 * p) / 2).max(p).min(m)),
                ("zb_v_full", ZbVMode::Full, (2 * p).min(m)),
            ];

            for (label, mode, cap) in v_configs {
                let prio_fn = |u: &crate::ir::ExecUnit| -> i32 {
                    let lid = u.layer_id as i32;
                    let mb = u.microbatch as i32;
                    let is_chunk1 = (u.layer_id as usize) >= half;
                    let local_fwd_prog = if is_chunk1 { lid - half_i } else { lid };
                    let local_bwd_prog = if is_chunk1 {
                        (total_i - 1 - lid).max(0)
                    } else {
                        (half_i - 1 - lid).max(0)
                    };

                    match (u.kind, is_chunk1, mode) {
                        // V-Min: B_0 > B_1 > F_1 > F_0 (free activations as early as possible).
                        (ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined, false, ZbVMode::Min) => {
                            400_000 + local_bwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined, true, ZbVMode::Min) => {
                            300_000 + local_bwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::Forward | ExecUnitKind::FusedGang, true, ZbVMode::Min) => {
                            150_000 + local_fwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::Forward | ExecUnitKind::FusedGang, false, ZbVMode::Min) => {
                            50_000 + local_fwd_prog * 40 - mb * 100
                        }

                        // V-Half: B_1 > B_0 > F_1 > F_0 (rapid apex turnaround at half 1F1B memory).
                        (ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined, true, ZbVMode::Half) => {
                            400_000 + local_bwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined, false, ZbVMode::Half) => {
                            300_000 + local_bwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::Forward | ExecUnitKind::FusedGang, true, ZbVMode::Half) => {
                            180_000 + local_fwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::Forward | ExecUnitKind::FusedGang, false, ZbVMode::Half) => {
                            60_000 + local_fwd_prog * 40 - mb * 100
                        }

                        // V-Full: B_1 > F_1 > B_0 > F_0 (keep both V-branches saturated).
                        (ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined, true, ZbVMode::Full) => {
                            400_000 + local_bwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::Forward | ExecUnitKind::FusedGang, true, ZbVMode::Full) => {
                            320_000 + local_fwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined, false, ZbVMode::Full) => {
                            220_000 + local_bwd_prog * 40 - mb * 100
                        }
                        (ExecUnitKind::Forward | ExecUnitKind::FusedGang, false, ZbVMode::Full) => {
                            80_000 + local_fwd_prog * 40 - mb * 100
                        }

                        // Deferred B_w: chunk 0 slightly ahead of chunk 1 for prompt gradient release.
                        (ExecUnitKind::BackwardWeight, false, _) => 6_000 - mb * 20 - lid * 2,
                        (ExecUnitKind::BackwardWeight, true, _) => 5_000 - mb * 20 - lid * 2,
                        (ExecUnitKind::Reduce, _, _) => 1_000,
                        (ExecUnitKind::OptimizerStep, _, _) => 0,
                    }
                };

                if let Some(plan) =
                    assemble_zb_plan(graph, hw, &gpus, &v_dev, label, cap, prio_fn)
                {
                    out.push(plan);
                }
            }
        }

        out
    }
}
