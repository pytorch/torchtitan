// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Loop-PP cyclic depth-recurrent pipeline seed generator (arXiv:2611.30581).
//!
//! Assigns each unique physical `StateId` to a single owner GPU (`SingleResident`, 1x physical
//! weight storage with zero duplication) and routes all loop iterations `loop_iter = 0..R-1`
//! of that state to its owner GPU. Emits both:
//! - `loop_pp_canonical`: prelude/coda on edge ranks, core states evenly striped across GPUs,
//!   with loop-depth-aware 1F1B priorities.
//! - `loop_pp_balanced`: load-balanced placement folding prelude and coda onto the lightest
//!   core GPUs so non-loop stages are not left idle `(R-1)/R`, with both `defer_backward_weight`
//!   disabled and enabled.

use crate::ir::{
    DeviceId, ExecUnitKind, HardwareProfile, InterconnectDomain, MeshSpec, TaskGraph, ValueKind,
};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::traits::SeedGenerator;

/// Per-state structural summary extracted from the `TaskGraph`.
struct StateInfo {
    state_id: usize,
    is_core: bool,
    first_layer: u32,
    compute_us: f64,
    has_forward: bool,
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

/// Analyze physical states to separate looped core states (`loop_iter > 0`) from prelude and coda.
fn analyze_states(graph: &TaskGraph) -> (Vec<StateInfo>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let num_states = graph.states.len();
    let mut infos: Vec<StateInfo> = (0..num_states)
        .map(|sid| StateInfo {
            state_id: sid,
            is_core: false,
            first_layer: u32::MAX,
            compute_us: 0.0,
            has_forward: false,
        })
        .collect();

    for u in &graph.units {
        if let Some(sid) = u.state_id {
            let info = &mut infos[sid as usize];
            info.compute_us += graph.unit_profile(u.id).gpu_latency.center_us;
            if matches!(u.kind, ExecUnitKind::Forward | ExecUnitKind::FusedGang) {
                info.has_forward = true;
                if u.layer_id < info.first_layer {
                    info.first_layer = u.layer_id;
                }
                if u.loop_iter > 0 {
                    info.is_core = true;
                }
            }
        }
    }

    let mut core_states: Vec<usize> = infos
        .iter()
        .filter(|s| s.is_core)
        .map(|s| s.state_id)
        .collect();
    core_states.sort_by_key(|&sid| (infos[sid].first_layer, sid));

    let min_core_layer = core_states
        .first()
        .map(|&sid| infos[sid].first_layer)
        .unwrap_or(u32::MAX);

    let mut prelude_states = Vec::new();
    let mut coda_states = Vec::new();
    for s in &infos {
        if s.is_core || !s.has_forward {
            continue;
        }
        if s.first_layer < min_core_layer {
            prelude_states.push(s.state_id);
        } else {
            coda_states.push(s.state_id);
        }
    }
    prelude_states.sort_by_key(|&sid| (infos[sid].first_layer, sid));
    coda_states.sort_by_key(|&sid| (infos[sid].first_layer, sid));

    (infos, prelude_states, core_states, coda_states)
}

/// Canonical Loop-PP placement: prelude on entry rank, coda on exit rank, core states evenly striped.
fn canonical_state_owners(
    num_states: usize,
    prelude: &[usize],
    core: &[usize],
    coda: &[usize],
    gpus: &[DeviceId],
) -> Vec<DeviceId> {
    let p = gpus.len();
    let mut owners = vec![gpus[0]; num_states];
    if p == 1 {
        return owners;
    }

    let k = core.len();
    let has_prelude = !prelude.is_empty();
    let has_coda = !coda.is_empty();
    let edge_slots = usize::from(has_prelude) + usize::from(has_coda);

    for &sid in prelude {
        owners[sid] = gpus[0];
    }
    for &sid in coda {
        owners[sid] = gpus[p - 1];
    }

    if k + edge_slots <= p && edge_slots > 0 {
        // Dedicated interior ranks for core states when P has enough GPUs for separate edges.
        let core_start = usize::from(has_prelude);
        for (i, &sid) in core.iter().enumerate() {
            owners[sid] = gpus[(core_start + i).min(p - 1)];
        }
    } else {
        // Evenly stripe core states across all P GPUs in contiguous blocks.
        for (i, &sid) in core.iter().enumerate() {
            let rank = ((i * p) / k.max(1)).min(p - 1);
            owners[sid] = gpus[rank];
        }
    }

    owners
}

/// Balanced Loop-PP placement: partition core states across active GPUs by compute cost, then
/// fold prelude and coda onto the lightest core GPUs so non-loop stages are never idle `(R-1)/R`.
fn balanced_state_owners(
    infos: &[StateInfo],
    prelude: &[usize],
    core: &[usize],
    coda: &[usize],
    gpus: &[DeviceId],
) -> Vec<DeviceId> {
    let p = gpus.len();
    let mut owners = vec![gpus[0]; infos.len()];
    if p == 1 || core.is_empty() {
        return owners;
    }

    // Use at most `core.len()` GPUs so every active GPU participates in all `R` loop iterations.
    let eff_p = p.min(core.len());
    let core_total: f64 = core.iter().map(|&sid| infos[sid].compute_us).sum();
    let target = (core_total / (eff_p as f64)).max(1e-6);

    let mut gpu_load = vec![0.0f64; eff_p];
    let mut acc = 0.0f64;
    let mut rank = 0usize;
    for (i, &sid) in core.iter().enumerate() {
        owners[sid] = gpus[rank];
        let cost = infos[sid].compute_us;
        gpu_load[rank] += cost;
        acc += cost;

        let rem_states = core.len() - 1 - i;
        let rem_ranks = eff_p - 1 - rank;
        if rem_ranks > 0 && (rem_states <= rem_ranks || acc >= target * ((rank + 1) as f64)) {
            rank += 1;
        }
    }

    // Fold prelude onto the lightest core GPU (breaking ties toward entry rank 0).
    for &sid in prelude {
        let mut best_rank = 0usize;
        for r in 1..eff_p {
            if gpu_load[r] + 1e-6 < gpu_load[best_rank] {
                best_rank = r;
            }
        }
        owners[sid] = gpus[best_rank];
        gpu_load[best_rank] += infos[sid].compute_us;
    }

    // Fold coda onto the lightest core GPU (breaking ties toward exit rank `eff_p - 1`).
    for &sid in coda {
        let mut best_rank = eff_p - 1;
        for r in (0..eff_p).rev() {
            if gpu_load[r] + 1e-6 < gpu_load[best_rank] {
                best_rank = r;
            }
        }
        owners[sid] = gpus[best_rank];
        gpu_load[best_rank] += infos[sid].compute_us;
    }

    owners
}

/// Build a Loop-PP `PlanState` with 1x `SingleResident` weight storage and loop-depth-aware 1F1B priorities.
fn build_loop_pp_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    state_owners: &[DeviceId],
    seed_name: &str,
    defer_bw: bool,
) -> Option<PlanState> {
    let mut unit_devices: Vec<Vec<DeviceId>> = vec![Vec::new(); graph.units.len()];
    let mut unit_priority = vec![0i32; graph.units.len()];

    // Assign every unit referencing a physical StateId directly to that state's owner GPU.
    for u in &graph.units {
        let primary = u
            .state_id
            .and_then(|sid| state_owners.get(sid as usize).copied())
            .unwrap_or(gpus[0]);
        unit_devices[u.id as usize] = bind_mesh_devices(primary, u.mesh, gpus, hw)?;

        // Loop-depth-aware 1F1B priorities: advance deeper loop iterations before starting new microbatches.
        let iter_i = u.loop_iter as i32;
        let lid_i = u.layer_id as i32;
        let mb_i = u.microbatch as i32;
        unit_priority[u.id as usize] = match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                200_000 + iter_i * 3_000 + lid_i * 20 - mb_i * 50
            }
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                20_000 + iter_i * 3_000 + lid_i * 20 - mb_i * 80
            }
            ExecUnitKind::BackwardWeight => 5_000 + iter_i * 200 + lid_i * 10 - mb_i,
            ExecUnitKind::Reduce => 1_000,
            ExecUnitKind::OptimizerStep => 0,
        };
    }

    // Enforce AutogradCtx co-location for paired Forward/Backward units.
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

    // Construct StateHomes guaranteeing SingleResident (1x storage, zero duplication) for single-GPU units.
    let mut active_gpus: Vec<DeviceId> = Vec::new();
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
            users.push(state_owners[state.id as usize]);
        }
        for &d in &users {
            if !active_gpus.contains(&d) {
                active_gpus.push(d);
            }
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

    let m = graph.num_microbatches.max(1);
    let cap = (active_gpus.len().max(1) as u32).min(m);

    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies: vec![ValuePolicy::Keep; graph.values.len()],
        unit_priority,
        max_active_microbatches: cap,
        defer_backward_weight: defer_bw,
    })
}

pub struct LoopPPSeed;

impl SeedGenerator for LoopPPSeed {
    fn name(&self) -> &'static str {
        "loop_pp"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        if gpus.is_empty() || graph.states.is_empty() {
            return Vec::new();
        }

        let (infos, prelude, core, coda) = analyze_states(graph);
        if core.is_empty() {
            // Non-loop model: Loop-PP applies only to depth-recurrent graphs with loop_iter > 0.
            return Vec::new();
        }

        let mut out = Vec::new();

        // (a) Canonical Loop-PP: prelude/coda on edge ranks, core states evenly striped across GPUs.
        let canon_owners = canonical_state_owners(infos.len(), &prelude, &core, &coda, &gpus);
        if let Some(plan) =
            build_loop_pp_plan(graph, hw, &gpus, &canon_owners, "loop_pp_canonical", true)
        {
            out.push(plan);
        }

        // (b) Balanced Loop-PP: fold prelude+coda onto lightest core GPUs (both B_w modes).
        let bal_owners = balanced_state_owners(&infos, &prelude, &core, &coda, &gpus);
        if let Some(plan) = build_loop_pp_plan(
            graph,
            hw,
            &gpus,
            &bal_owners,
            "loop_pp_balanced_nobw",
            false,
        ) {
            out.push(plan);
        }
        if let Some(plan) =
            build_loop_pp_plan(graph, hw, &gpus, &bal_owners, "loop_pp_balanced_bw", true)
        {
            out.push(plan);
        }

        out
    }
}
