// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! SeaPipe / Breadth-First Pipeline Parallelism (BF-PP) and Seq1F1B seed generator.
//!
//! Orders microbatch waves breadth-first by `(wave_idx, layer_id, mb_in_wave)` rather than
//! depth-first so consecutive microbatches reuse freshly gathered FSDP weights before
//! resharding, paired with contiguous and V-folded placements and memory-bounded
//! `max_active_microbatches`.

use crate::ir::{
    DeviceId, ExecUnitKind, HardwareProfile, InterconnectDomain, TaskGraph, ValueKind,
};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::seeds::contiguous_1f1b::balanced_layer_assignment;
use crate::traits::SeedGenerator;

pub struct BreadthFirstPPSeed;

/// Build per-layer GPU groups for contiguous or V-folded placements, gracefully expanding
/// across all P GPUs when `num_layers < P`.
fn build_layer_groups(graph: &TaskGraph, gpus: &[DeviceId], v_fold: bool) -> Vec<Vec<DeviceId>> {
    let num_layers = (graph.num_layers as usize).max(1);
    let p = gpus.len().max(1);
    if p == 1 {
        return vec![vec![gpus[0]]; num_layers];
    }

    if !v_fold && num_layers < p {
        let mut layer_cost = vec![0.0f64; num_layers];
        for u in &graph.units {
            if !matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
                let lid = (u.layer_id as usize).min(num_layers - 1);
                layer_cost[lid] += graph.unit_profile(u.id).gpu_latency.center_us.max(1e-3);
            }
        }
        for c in &mut layer_cost {
            if *c <= 0.0 {
                *c = 1.0;
            }
        }
        let mut counts = vec![1usize; num_layers];
        let mut rem = p - num_layers;
        while rem > 0 {
            let mut best_l = 0usize;
            let mut best_load = -1.0f64;
            for l in 0..num_layers {
                let load = layer_cost[l] / (counts[l] as f64);
                if load > best_load {
                    best_load = load;
                    best_l = l;
                }
            }
            counts[best_l] += 1;
            rem -= 1;
        }
        let mut groups = Vec::with_capacity(num_layers);
        let mut cursor = 0usize;
        for &cnt in &counts {
            let end = (cursor + cnt).min(p);
            groups.push(gpus[cursor..end].to_vec());
            cursor = end;
        }
        return groups;
    }

    let assign = balanced_layer_assignment(graph, gpus, v_fold);
    assign.into_iter().map(|d| vec![d]).collect()
}

/// Select `mesh_size` distinct GPU devices honoring `domain` and preferring `group`.
fn select_gang_devices(
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    group: &[DeviceId],
    rot_offset: usize,
    mesh_size: usize,
    domain: InterconnectDomain,
) -> Option<Vec<DeviceId>> {
    if mesh_size == 0 || mesh_size > gpus.len() {
        return None;
    }
    let glen = group.len();
    if mesh_size == 1 {
        let dev = if glen > 0 {
            group[rot_offset % glen]
        } else {
            gpus[0]
        };
        return Some(vec![dev]);
    }

    let mut pref: Vec<DeviceId> = Vec::with_capacity(glen);
    for i in 0..glen {
        let d = group[(rot_offset + i) % glen];
        if !pref.contains(&d) {
            pref.push(d);
        }
    }

    if domain == InterconnectDomain::SameNodeNvlink {
        let mut candidate_nodes: Vec<u32> = Vec::new();
        for &d in pref.iter().chain(gpus.iter()) {
            let nid = hw.devices[d as usize].node_id;
            if !candidate_nodes.contains(&nid) {
                candidate_nodes.push(nid);
            }
        }
        for nid in candidate_nodes {
            let mut devs = Vec::with_capacity(mesh_size);
            for &d in pref.iter().chain(gpus.iter()) {
                if hw.devices[d as usize].node_id == nid && !devs.contains(&d) {
                    devs.push(d);
                    if devs.len() == mesh_size {
                        return Some(devs);
                    }
                }
            }
        }
        return None;
    }

    let anchor_node = pref
        .first()
        .or_else(|| gpus.first())
        .map(|&d| hw.devices[d as usize].node_id)
        .unwrap_or(0);
    let mut devs = Vec::with_capacity(mesh_size);
    for &d in pref.iter().chain(gpus.iter()) {
        if hw.devices[d as usize].node_id == anchor_node && !devs.contains(&d) {
            devs.push(d);
            if devs.len() == mesh_size {
                return Some(devs);
            }
        }
    }
    for &d in pref.iter().chain(gpus.iter()) {
        if !devs.contains(&d) {
            devs.push(d);
            if devs.len() == mesh_size {
                return Some(devs);
            }
        }
    }
    None
}

/// Build a Breadth-First PP or Seq1F1B `PlanState`.
fn build_bfpp_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    layer_groups: &[Vec<DeviceId>],
    max_active_mbs: u32,
    defer_bw: bool,
    seq1f1b_drain_first: bool,
    seed_name: &str,
) -> Option<PlanState> {
    let num_layers = (graph.num_layers as usize).max(1);
    let wave_size = (max_active_mbs as usize).max(1);

    let mut unit_devices = Vec::with_capacity(graph.units.len());
    let mut unit_priority = Vec::with_capacity(graph.units.len());

    // Strict lexicographical (wave_idx, layer_id, mb_in_wave) strides computed safely in i64.
    let mb_span = (wave_size as i64).clamp(1, 1024) + 2;
    let layer_span = (num_layers as i64).clamp(1, 2048);
    let layer_stride = mb_span;
    let wave_stride = (layer_span * layer_stride * 2 + 1024).min(10_000_000);

    for u in &graph.units {
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let group = &layer_groups[lid];
        let msz = u.mesh.size as usize;
        let rot = match u.kind {
            ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => 0,
            _ => (u.microbatch as usize).saturating_mul(msz.max(1)),
        };
        let devs = select_gang_devices(hw, gpus, group, rot, msz, u.mesh.domain)?;
        unit_devices.push(devs);

        let mb = u.microbatch as usize;
        let wave_idx = (mb / wave_size) as i64;
        let mb_in_wave = (mb % wave_size) as i64;
        let l_i64 = (u.layer_id as i64).min(layer_span);

        // Breadth-first wave ordering:
        // - Forward: smaller layer_id executes across all mb_in_wave before advancing to layer_id+1
        //   so consecutive microbatches reuse freshly gathered FSDP weights before resharding.
        // - Backward: larger layer_id executes across all mb_in_wave before stepping to layer_id-1.
        // - Seq1F1B places all Backward waves in a higher base band than Forward waves to enforce
        //   tight memory-bounded draining.
        let (bwd_base, fwd_base) = if seq1f1b_drain_first {
            (500_000_000i64, 300_000_000i64)
        } else {
            (400_000_000i64, 350_000_000i64)
        };

        let prio_i64 = match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                bwd_base - wave_idx * wave_stride + l_i64 * layer_stride - mb_in_wave
            }
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                fwd_base - wave_idx * wave_stride - l_i64 * layer_stride - mb_in_wave
            }
            ExecUnitKind::BackwardWeight => {
                if defer_bw {
                    100_000_000 - wave_idx * (wave_stride / 2).max(1) + l_i64 * layer_stride
                        - mb_in_wave
                } else {
                    // Immediate B_w right beside B_x on the same layer to reuse gathered weights.
                    bwd_base - 1 - wave_idx * wave_stride + l_i64 * layer_stride - mb_in_wave
                }
            }
            ExecUnitKind::Reduce => 10_000 - l_i64,
            ExecUnitKind::OptimizerStep => 0,
        };
        unit_priority.push(prio_i64.clamp(i32::MIN as i64 / 2, i32::MAX as i64 / 2) as i32);
    }

    // Enforce paired_forward co-location.
    for u in &graph.units {
        if let Some(pf) = u.paired_forward {
            let pf_idx = pf as usize;
            if pf_idx < unit_devices.len() && unit_devices[pf_idx].len() == u.mesh.size as usize {
                unit_devices[u.id as usize] = unit_devices[pf_idx].clone();
            }
        }
    }

    // Enforce AutogradCtx co-location for all backward consumers.
    let mut value_policies = vec![ValuePolicy::Keep; graph.values.len()];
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
                    ) {
                        if prod_devs.len() == cons.mesh.size as usize {
                            unit_devices[cons_uid as usize] = prod_devs.clone();
                        } else {
                            value_policies[val.id as usize] = ValuePolicy::Recompute;
                        }
                    }
                }
            }
        }
    }

    // Build StateHomes matching devices touching each StateId (ShardedFsdp when > 1 GPU).
    let mut state_homes = Vec::with_capacity(graph.states.len());
    for state in &graph.states {
        let mut owners: Vec<DeviceId> = Vec::new();
        for u in &graph.units {
            if u.state_id == Some(state.id) && !matches!(u.kind, ExecUnitKind::OptimizerStep) {
                for &d in &unit_devices[u.id as usize] {
                    if !owners.contains(&d) {
                        owners.push(d);
                    }
                }
            }
        }
        if owners.is_empty() {
            for u in &graph.units {
                if u.state_id == Some(state.id) {
                    for &d in &unit_devices[u.id as usize] {
                        if !owners.contains(&d) {
                            owners.push(d);
                        }
                    }
                }
            }
        }
        if owners.is_empty() {
            owners.push(gpus[0]);
        }
        let layout = if owners.len() == 1 {
            StateLayout::SingleResident
        } else if state.can_shard_fsdp {
            StateLayout::ShardedFsdp
        } else {
            StateLayout::ReplicatedDdp
        };
        state_homes.push(StateHome {
            state_id: state.id,
            layout,
            devices: owners,
        });
    }

    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies,
        unit_priority,
        max_active_microbatches: max_active_mbs,
        defer_backward_weight: defer_bw,
    })
}

impl SeedGenerator for BreadthFirstPPSeed {
    fn name(&self) -> &'static str {
        "breadth_first_pp"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        if gpus.is_empty() || graph.units.is_empty() {
            return Vec::new();
        }
        let p = gpus.len() as u32;
        let m = graph.num_microbatches.max(1);
        let cap_tight = p.min(m).max(1);
        let cap_wide = (2 * p).min(m).max(1);
        let cap_mem = p.div_ceil(2).min(m).max(1);

        let mut out = Vec::new();
        let contig_groups = build_layer_groups(graph, &gpus, false);

        // 1. Contiguous BF-PP with tight memory-bounded wave (deferred B_w).
        if let Some(plan) = build_bfpp_plan(
            graph,
            hw,
            &gpus,
            &contig_groups,
            cap_tight,
            true,
            false,
            "bfpp_contig_tight",
        ) {
            out.push(plan);
        }

        // 2. Contiguous BF-PP with wide FSDP weight-reuse wave (in-band B_w).
        if cap_wide > 1 || p > 1 {
            if let Some(plan) = build_bfpp_plan(
                graph,
                hw,
                &gpus,
                &contig_groups,
                cap_wide,
                false,
                false,
                "bfpp_contig_wide",
            ) {
                out.push(plan);
            }
        }

        // 3. Seq1F1B memory-bounded drain-first wave schedule.
        if let Some(plan) = build_bfpp_plan(
            graph,
            hw,
            &gpus,
            &contig_groups,
            cap_mem,
            true,
            true,
            "seq1f1b_contig_membound",
        ) {
            out.push(plan);
        }

        // 4. V-folded BF-PP variants when num_layers >= 2P.
        if gpus.len() >= 2 && (graph.num_layers as usize) >= 2 * gpus.len() {
            let vfold_groups = build_layer_groups(graph, &gpus, true);
            if let Some(plan) = build_bfpp_plan(
                graph,
                hw,
                &gpus,
                &vfold_groups,
                cap_tight,
                true,
                false,
                "bfpp_vfold_tight",
            ) {
                out.push(plan);
            }
            if let Some(plan) = build_bfpp_plan(
                graph,
                hw,
                &gpus,
                &vfold_groups,
                cap_wide,
                false,
                false,
                "bfpp_vfold_wide",
            ) {
                out.push(plan);
            }
        }

        out
    }
}
