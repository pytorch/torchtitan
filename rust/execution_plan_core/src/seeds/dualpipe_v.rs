// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! DualPipeV V-shape folded bidirectional pipeline seed generator.
//!
//! Pairs head layers `[0 .. half)` moving `0 -> P-1` with tail layers `[half .. L)` moving
//! `P-1 -> 0` so head embedding and tail coda/LM-head share GPU 0. Bidirectional interleaved
//! F/B priorities overlap chunk-0 forward with chunk-1 backward on opposite ends while
//! deferring `B_w` to fill bubbles. Tied weights between layer 0 and layer `L-1` stay
//! naturally co-located on GPU 0 as `SingleResident` with zero cross-rank duplication.

use crate::ir::{
    DeviceId, ExecUnitKind, HardwareProfile, InterconnectDomain, MeshSpec, TaskGraph, ValueKind,
};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::traits::SeedGenerator;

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

/// Compute DualPipeV V-shape folded layer placement across `active_gpus`.
///
/// Guarantees:
/// - Chunk 0 `[0 .. half)` traverses `0 -> eff_p - 1` with layer `0` on `active_gpus[0]`.
/// - Chunk 1 `[half .. L)` traverses `eff_p - 1 -> 0` with layer `L - 1` on `active_gpus[0]`.
/// - Combined chunk-0 + chunk-1 compute is balanced across all `eff_p` ranks.
fn dualpipe_v_assignment(graph: &TaskGraph, active_gpus: &[DeviceId]) -> (Vec<DeviceId>, usize) {
    let num_layers = (graph.num_layers as usize).max(1);
    let p = active_gpus.len();

    let mut layer_cost = vec![0.0f64; num_layers];
    for u in &graph.units {
        if !matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            let lid = (u.layer_id as usize).min(num_layers - 1);
            layer_cost[lid] += graph.unit_profile(u.id).gpu_latency.center_us;
        }
    }

    // Select split `half` in [p ..= num_layers - p] balancing compute between forward and return halves.
    let total_cost: f64 = layer_cost.iter().sum();
    let mut prefix = 0.0f64;
    let mut half = num_layers / 2;
    let mut best_diff = f64::INFINITY;
    for l in 0..num_layers {
        prefix += layer_cost[l];
        let cand = l + 1;
        if cand >= p && num_layers - cand >= p {
            let diff = (2.0 * prefix - total_cost).abs();
            if diff < best_diff {
                best_diff = diff;
                half = cand;
            }
        }
    }

    let mut assign = vec![active_gpus[0]; num_layers];
    let mut rank_cost = vec![0.0f64; p];

    // Chunk 0: [0 .. half) going 0 -> p-1.
    let c0_total: f64 = layer_cost[..half].iter().sum();
    let target0 = (c0_total / (p as f64)).max(1e-6);
    let mut acc = 0.0f64;
    let mut stage = 0usize;
    for l in 0..half {
        assign[l] = active_gpus[stage];
        rank_cost[stage] += layer_cost[l];
        acc += layer_cost[l];
        let rem_layers = half - 1 - l;
        let rem_stages = p - 1 - stage;
        if rem_stages > 0 && (rem_layers <= rem_stages || acc >= target0 * ((stage + 1) as f64)) {
            stage += 1;
        }
    }

    // Chunk 1: [half .. num_layers) going p-1 -> 0, balancing combined rank load.
    // Because rank 0 already carries layer 0 (embedding) and will carry layer L-1 (coda),
    // accounting for chunk-0 load shifts interior blocks to balance all ranks evenly.
    let target_combined = (total_cost / (p as f64)).max(1e-6);
    let mut rev_stage = p - 1;
    let mut completed_cost = 0.0f64;
    let mut completed_ranks = 0usize;
    for l in half..num_layers {
        assign[l] = active_gpus[rev_stage];
        rank_cost[rev_stage] += layer_cost[l];
        let rem_layers = num_layers - 1 - l;
        let rem_stages = rev_stage;
        if rem_stages > 0 {
            let must_advance = rem_layers <= rem_stages;
            let cur_cum = completed_cost + rank_cost[rev_stage];
            let target_cum = target_combined * ((completed_ranks + 1) as f64);
            if must_advance || cur_cum >= target_cum {
                completed_cost += rank_cost[rev_stage];
                completed_ranks += 1;
                rev_stage -= 1;
            }
        }
    }

    // Guarantee head (layer 0) and tail (layer L-1) share GPU 0 for tied-weight locality.
    assign[0] = active_gpus[0];
    assign[num_layers - 1] = active_gpus[0];

    (assign, half)
}

#[derive(Clone, Copy)]
enum DualPipeVProfile {
    /// Bidirectional interleaved steady state overlapping F_0 with B_1 and F_1 with B_0.
    BidirectionalTight,
    /// Wider admission window for maximum bidirectional overlap when M > 2P.
    BidirectionalWide,
    /// Tight-memory DualPipeV draining B_0 early to cap peak activation footprint.
    MemoryTight,
}

fn build_dualpipe_v_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    all_gpus: &[DeviceId],
    layer_dev: &[DeviceId],
    half: usize,
    seed_name: &str,
    max_active_mbs: u32,
    profile: DualPipeVProfile,
) -> Option<PlanState> {
    let num_layers = layer_dev.len().max(1);
    let half_i = half as i32;
    let total_i = num_layers as i32;

    let mut unit_devices: Vec<Vec<DeviceId>> = vec![Vec::new(); graph.units.len()];
    let mut unit_priority = vec![0i32; graph.units.len()];
    let mut state_first_dev: Vec<Option<DeviceId>> = vec![None; graph.states.len()];

    for u in &graph.units {
        if matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            continue;
        }
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let devs = bind_mesh_devices(layer_dev[lid], u.mesh, all_gpus, hw)?;
        if let Some(sid) = u.state_id {
            if state_first_dev[sid as usize].is_none() {
                state_first_dev[sid as usize] = Some(devs[0]);
            }
        }
        unit_devices[u.id as usize] = devs;

        let is_chunk1 = lid >= half;
        let lid_i = u.layer_id as i32;
        let mb_i = u.microbatch as i32;
        let fwd_prog = if is_chunk1 { lid_i - half_i } else { lid_i };
        let bwd_prog = if is_chunk1 {
            (total_i - 1 - lid_i).max(0)
        } else {
            (half_i - 1 - lid_i).max(0)
        };

        // Bidirectional interleaved F/B priorities:
        // Direction + (0 -> P-1): F_0 and B_1
        // Direction - (P-1 -> 0): F_1 and B_0
        unit_priority[u.id as usize] = match (u.kind, is_chunk1, profile) {
            (
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined,
                true,
                DualPipeVProfile::BidirectionalTight,
            ) => 220_000 + bwd_prog * 40 - mb_i * 120,
            (
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined,
                false,
                DualPipeVProfile::BidirectionalTight,
            ) => 200_000 + bwd_prog * 40 - mb_i * 120,
            (
                ExecUnitKind::Forward | ExecUnitKind::FusedGang,
                true,
                DualPipeVProfile::BidirectionalTight,
            ) => 160_000 + fwd_prog * 40 - mb_i * 120,
            (
                ExecUnitKind::Forward | ExecUnitKind::FusedGang,
                false,
                DualPipeVProfile::BidirectionalTight,
            ) => 110_000 + fwd_prog * 40 - mb_i * 120,

            (
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined,
                true,
                DualPipeVProfile::BidirectionalWide,
            ) => 240_000 + bwd_prog * 50 - mb_i * 100,
            (
                ExecUnitKind::Forward | ExecUnitKind::FusedGang,
                true,
                DualPipeVProfile::BidirectionalWide,
            ) => 210_000 + fwd_prog * 50 - mb_i * 100,
            (
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined,
                false,
                DualPipeVProfile::BidirectionalWide,
            ) => 190_000 + bwd_prog * 50 - mb_i * 100,
            (
                ExecUnitKind::Forward | ExecUnitKind::FusedGang,
                false,
                DualPipeVProfile::BidirectionalWide,
            ) => 120_000 + fwd_prog * 50 - mb_i * 100,

            (
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined,
                false,
                DualPipeVProfile::MemoryTight,
            ) => 260_000 + bwd_prog * 40 - mb_i * 120,
            (
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined,
                true,
                DualPipeVProfile::MemoryTight,
            ) => 220_000 + bwd_prog * 40 - mb_i * 120,
            (
                ExecUnitKind::Forward | ExecUnitKind::FusedGang,
                true,
                DualPipeVProfile::MemoryTight,
            ) => 150_000 + fwd_prog * 40 - mb_i * 120,
            (
                ExecUnitKind::Forward | ExecUnitKind::FusedGang,
                false,
                DualPipeVProfile::MemoryTight,
            ) => 80_000 + fwd_prog * 40 - mb_i * 120,

            // Deferred B_w fills bidirectional pipeline bubbles.
            (ExecUnitKind::BackwardWeight, false, _) => 10_500 - mb_i * 20 - lid_i * 2,
            (ExecUnitKind::BackwardWeight, true, _) => 10_000 - mb_i * 20 - lid_i * 2,
            (ExecUnitKind::Reduce, _, _) => 1_000,
            (ExecUnitKind::OptimizerStep, _, _) => 0,
        };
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

    // Place Reduce and OptimizerStep on each state's primary owner GPU (keeps tied weights on GPU 0).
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
        unit_devices[u.id as usize] = bind_mesh_devices(primary, u.mesh, all_gpus, hw)?;
        unit_priority[u.id as usize] = match u.kind {
            ExecUnitKind::Reduce => 1_000,
            _ => 0,
        };
    }

    // Derive StateHomes: tied layer 0 / layer L-1 weights share GPU 0 as SingleResident.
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
            users.push(all_gpus[0]);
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

pub struct DualPipeVSeed;

impl SeedGenerator for DualPipeVSeed {
    fn name(&self) -> &'static str {
        "dualpipe_v"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        let p = gpus.len();
        let num_layers = graph.num_layers as usize;
        if p < 2 || num_layers < 4 {
            return Vec::new();
        }
        // Fold across all P GPUs when L >= 2P; otherwise fold cleanly across floor(L/2) GPUs.
        let eff_p = p.min(num_layers / 2);
        if eff_p < 2 {
            return Vec::new();
        }
        let active_gpus = &gpus[..eff_p];
        let (layer_dev, half) = dualpipe_v_assignment(graph, active_gpus);

        let m = graph.num_microbatches.max(1);
        let eff_p_u32 = eff_p as u32;
        let cap_mem = eff_p_u32.min(m);
        let cap_tight = (2 * eff_p_u32).min(m);
        let cap_wide = (2 * eff_p_u32 + 2).min(m);

        let mut out = Vec::new();
        if let Some(plan) = build_dualpipe_v_plan(
            graph,
            hw,
            &gpus,
            &layer_dev,
            half,
            "dualpipe_v_tight",
            cap_tight,
            DualPipeVProfile::BidirectionalTight,
        ) {
            out.push(plan);
        }
        if let Some(plan) = build_dualpipe_v_plan(
            graph,
            hw,
            &gpus,
            &layer_dev,
            half,
            "dualpipe_v_wide",
            cap_wide,
            DualPipeVProfile::BidirectionalWide,
        ) {
            out.push(plan);
        }
        if let Some(plan) = build_dualpipe_v_plan(
            graph,
            hw,
            &gpus,
            &layer_dev,
            half,
            "dualpipe_v_mem_min",
            cap_mem,
            DualPipeVProfile::MemoryTight,
        ) {
            out.push(plan);
        }
        out
    }
}
