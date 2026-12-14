// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! MoE and communication-overlap dual seed generator combining:
//! (a) Lancet / Centauri dual-wave overlap scheduling: detects high-latency, high-jitter, or
//!     multi-GPU gang (`mesh.size > 1`) layers and interleaves their priorities against
//!     deferred `BackwardWeight` and non-bottleneck Forward units across dual microbatch waves
//!     (`mb % 2`) to hide collective/all-to-all communication latency;
//! (b) TawPipe / Janus weight-passing dual seed: when total activation bytes exceed parameter
//!     bytes, keeps each microbatch strictly GPU-local (`mb % P`) while streaming sharded
//!     parameters (`StateLayout::ShardedFsdp`, `defer_backward_weight = false`) with
//!     breadth-first layer priority so all ranks hit each layer together for coalesced AllGather.

use crate::ir::{
    DeviceId, ExecUnitKind, HardwareProfile, InterconnectDomain, TaskGraph, ValueKind,
};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::traits::SeedGenerator;

pub struct MoeOverlapDualSeed;

/// Identify high-latency, high-jitter, or multi-device gang layers.
fn detect_heavy_layers(graph: &TaskGraph) -> Vec<bool> {
    let num_layers = (graph.num_layers as usize).max(1);
    let mut layer_lat_sum = vec![0.0f64; num_layers];
    let mut layer_unit_cnt = vec![0usize; num_layers];
    let mut has_gang = vec![false; num_layers];
    let mut max_jitter_ratio = vec![1.0f64; num_layers];

    for u in &graph.units {
        if matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            continue;
        }
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let prof = graph.unit_profile(u.id);
        let center = prof.gpu_latency.center_us.max(1e-6);
        layer_lat_sum[lid] += center;
        layer_unit_cnt[lid] += 1;
        if u.mesh.size > 1 || u.kind == ExecUnitKind::FusedGang {
            has_gang[lid] = true;
        }
        let jitter = prof.gpu_latency.p90_us / center;
        if jitter > max_jitter_ratio[lid] {
            max_jitter_ratio[lid] = jitter;
        }
    }

    let mut layer_avg = vec![0.0f64; num_layers];
    let mut total_avg = 0.0f64;
    let mut active_layers = 0usize;
    for l in 0..num_layers {
        if layer_unit_cnt[l] > 0 {
            layer_avg[l] = layer_lat_sum[l] / (layer_unit_cnt[l] as f64);
            total_avg += layer_avg[l];
            active_layers += 1;
        }
    }
    let overall_avg = if active_layers > 0 {
        total_avg / (active_layers as f64)
    } else {
        0.0
    };

    let mut heavy = vec![false; num_layers];
    let mut any_heavy = false;
    for l in 0..num_layers {
        if has_gang[l]
            || (overall_avg > 0.0 && layer_avg[l] > 1.25 * overall_avg)
            || max_jitter_ratio[l] > 1.20
        {
            heavy[l] = true;
            any_heavy = true;
        }
    }

    // For completely uniform dense graphs, mark odd layers so dual-wave interleaving remains active.
    if !any_heavy {
        for (l, flag) in heavy.iter_mut().enumerate() {
            *flag = l % 2 == 1;
        }
    }
    heavy
}

/// Balanced per-layer GPU group assignment handling prime P and `num_layers < P`.
fn balanced_layer_groups(graph: &TaskGraph, gpus: &[DeviceId]) -> Vec<Vec<DeviceId>> {
    let num_layers = (graph.num_layers as usize).max(1);
    let p = gpus.len().max(1);
    if p == 1 {
        return vec![vec![gpus[0]]; num_layers];
    }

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

    if num_layers < p {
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

    let total: f64 = layer_cost.iter().sum();
    let target = (total / (p as f64)).max(1e-6);
    let mut groups = vec![vec![gpus[0]]; num_layers];
    let mut acc = 0.0f64;
    let mut cur_stage = 0usize;
    for l in 0..num_layers {
        groups[l] = vec![gpus[cur_stage]];
        acc += layer_cost[l];
        let remaining_layers = num_layers.saturating_sub(l + 1);
        let remaining_stages = p.saturating_sub(cur_stage + 1);
        if remaining_stages > 0
            && (acc >= target * ((cur_stage + 1) as f64) || remaining_layers <= remaining_stages)
        {
            cur_stage += 1;
        }
    }
    groups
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

/// Enforce paired_forward and AutogradCtx co-location and construct valid StateHomes.
fn finalize_plan(
    graph: &TaskGraph,
    gpus: &[DeviceId],
    mut unit_devices: Vec<Vec<DeviceId>>,
    unit_priority: Vec<i32>,
    prefer_fsdp: bool,
    max_active_microbatches: u32,
    defer_backward_weight: bool,
    seed_name: &str,
) -> PlanState {
    for u in &graph.units {
        if let Some(pf) = u.paired_forward {
            let pf_idx = pf as usize;
            if pf_idx < unit_devices.len() && unit_devices[pf_idx].len() == u.mesh.size as usize {
                unit_devices[u.id as usize] = unit_devices[pf_idx].clone();
            }
        }
    }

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
        } else if prefer_fsdp && state.can_shard_fsdp {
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

    PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies,
        unit_priority,
        max_active_microbatches,
        defer_backward_weight,
    }
}

/// Family (a): Lancet / Centauri dual-wave (`mb % 2`) overlap seed.
fn build_lancet_centauri_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    layer_groups: &[Vec<DeviceId>],
    heavy_layers: &[bool],
    defer_bw: bool,
    seed_name: &str,
) -> Option<PlanState> {
    let num_layers = (graph.num_layers as usize).max(1);
    let m = graph.num_microbatches.max(1);
    let p = gpus.len() as u32;

    let mut unit_devices = Vec::with_capacity(graph.units.len());
    let mut unit_priority = Vec::with_capacity(graph.units.len());

    let layer_span = (num_layers as i64).clamp(1, 2048);
    let wave_stride = (layer_span * 16 + 1024).min(2_000_000);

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

        let is_heavy = heavy_layers[lid] || u.mesh.size > 1 || u.kind == ExecUnitKind::FusedGang;
        let wave_pair = (u.microbatch / 2) as i64;
        let wave_parity = (u.microbatch % 2) as i64; // 0 or 1 dual-wave interleaving
        let l_i64 = (u.layer_id as i64).min(layer_span);

        // Interleave heavy/gang layers of wave_parity=0 with non-bottleneck Forward and B_w
        // of sibling wave_parity=1 within the same wave_pair to maximize comm-compute overlap.
        let prio_i64 = match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                let heavy_bias = if is_heavy { 400 } else { 0 };
                let parity_bias = if is_heavy {
                    -wave_parity * 200
                } else {
                    wave_parity * 200
                };
                400_000_000 - wave_pair * wave_stride + l_i64 * 16 + heavy_bias + parity_bias
            }
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                if is_heavy {
                    // Kick off high-latency / gang Forward early on even parity so its comm overlaps
                    // with odd-parity non-bottleneck Forward and B_w.
                    300_000_000 - wave_pair * wave_stride + l_i64 * 16 + 300 - wave_parity * 250
                } else {
                    // Boost odd-parity non-bottleneck Forward to run concurrently with even-parity heavy ops.
                    300_000_000 - wave_pair * wave_stride + l_i64 * 16 - 100 + wave_parity * 250
                }
            }
            ExecUnitKind::BackwardWeight => {
                if defer_bw {
                    // Deferred B_w prioritized by wave_pair and complementary parity to fill comm bubbles.
                    100_000_000 - wave_pair * (wave_stride / 2).max(1) + l_i64 * 8
                        + wave_parity * 150
                } else {
                    // In-band B_w positioned right between heavy and non-bottleneck Forward in the wave.
                    300_000_000 - wave_pair * wave_stride + l_i64 * 16 + 50 + wave_parity * 200
                }
            }
            ExecUnitKind::Reduce => 10_000 - l_i64,
            ExecUnitKind::OptimizerStep => 0,
        };
        unit_priority.push(prio_i64.clamp(i32::MIN as i64 / 2, i32::MAX as i64 / 2) as i32);
    }

    let cap = (2 * p).min(m).max(2u32.min(m)).max(1);
    Some(finalize_plan(
        graph,
        gpus,
        unit_devices,
        unit_priority,
        true,
        cap,
        defer_bw,
        seed_name,
    ))
}

/// Family (b): TawPipe / Janus weight-passing dual seed.
///
/// Keeps every microbatch strictly local to GPU `mb % P` and streams sharded weights via
/// `StateLayout::ShardedFsdp` with `defer_backward_weight = false` and breadth-first layer
/// priority so all ranks hit the same layer simultaneously for coalesced AllGather.
fn build_tawpipe_janus_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    seed_name: &str,
) -> Option<PlanState> {
    let p = gpus.len();
    if p <= 1 {
        return None;
    }
    let num_layers = (graph.num_layers as usize).max(1);
    let m = graph.num_microbatches.max(1) as usize;

    let mut unit_devices = Vec::with_capacity(graph.units.len());
    let mut unit_priority = Vec::with_capacity(graph.units.len());

    let p_i64 = (p as i64).max(1);
    let layer_stride = (p_i64 + 2).min(512);
    let wave_stride = ((num_layers as i64) * layer_stride * 2 + 1024).min(5_000_000);

    for u in &graph.units {
        let mb = u.microbatch as usize;
        let local_rank = mb % p;
        let anchor = gpus[local_rank];
        let msz = u.mesh.size as usize;
        let rot = match u.kind {
            ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => 0,
            _ => local_rank,
        };
        let devs = select_gang_devices(hw, gpus, &[anchor], rot, msz, u.mesh.domain)?;
        unit_devices.push(devs);

        let wave = (mb / p) as i64;
        let rank_i64 = local_rank as i64;
        let l_i64 = (u.layer_id as i64).min(num_layers as i64);

        // Wave-major breadth-first priority: all P ranks complete wave w (Forward then Backward)
        // in lockstep before starting wave w+1 so peak activations stay at 1 microbatch/GPU.
        let wave_base = 300_000_000 - wave * (wave_stride.max(10_000_000));
        let prio_i64 = match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                wave_base + 5_000_000 + l_i64 * layer_stride - rank_i64
            }
            ExecUnitKind::BackwardWeight => {
                wave_base + 4_999_000 + l_i64 * layer_stride - rank_i64
            }
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                wave_base - l_i64 * layer_stride - rank_i64
            }
            ExecUnitKind::Reduce => 10_000 - l_i64,
            ExecUnitKind::OptimizerStep => 0,
        };
        unit_priority.push(prio_i64.clamp(i32::MIN as i64 / 2, i32::MAX as i64 / 2) as i32);
    }

    let cap = (p as u32).min(m as u32).max(1);
    Some(finalize_plan(
        graph,
        gpus,
        unit_devices,
        unit_priority,
        true,
        cap,
        false,
        seed_name,
    ))
}

impl SeedGenerator for MoeOverlapDualSeed {
    fn name(&self) -> &'static str {
        "moe_lancet_centauri"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        if gpus.is_empty() || graph.units.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();

        // Family (a): Lancet / Centauri dual-wave overlap seeds.
        let heavy_layers = detect_heavy_layers(graph);
        let layer_groups = balanced_layer_groups(graph, &gpus);

        if let Some(plan) = build_lancet_centauri_plan(
            graph,
            hw,
            &gpus,
            &layer_groups,
            &heavy_layers,
            true,
            "lancet_centauri_dualwave_defer_bw",
        ) {
            out.push(plan);
        }
        if gpus.len() > 1 || graph.num_microbatches > 1 {
            if let Some(plan) = build_lancet_centauri_plan(
                graph,
                hw,
                &gpus,
                &layer_groups,
                &heavy_layers,
                false,
                "lancet_centauri_dualwave_inband_bw",
            ) {
                out.push(plan);
            }
        }

        // Family (b): TawPipe / Janus weight-passing dual seed when activation bytes > param bytes.
        let total_param_bytes: u64 = graph
            .states
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.param_bytes));
        let total_act_bytes: u64 = graph
            .values
            .iter()
            .filter(|v| matches!(v.kind, ValueKind::Transient | ValueKind::AutogradCtx))
            .fold(0u64, |acc, v| acc.saturating_add(v.nbytes));

        if gpus.len() > 1 && total_act_bytes > total_param_bytes {
            if let Some(plan) =
                build_tawpipe_janus_plan(graph, hw, &gpus, "tawpipe_janus_weight_passing")
            {
                out.push(plan);
            }
        }

        out
    }
}
