// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Tessel (HPCA'24)-inspired periodic repetend scheduling seed for arbitrary DAGs and prime P.
//!
//! Computes an exact minimax load-balanced placement (including prime-P partitions and
//! multi-GPU layer expansion when `num_layers < P`), then derives a periodic steady-state
//! priority schedule parameterized by relative phase offsets `(layer_id, mb % period)` for
//! periods `T = P` and `T = 2P`, cleanly separating warmup injection, steady-state alternating
//! F/B repetend execution, and cooldown drain.

use crate::ir::{
    DeviceId, ExecUnitKind, HardwareProfile, InterconnectDomain, TaskGraph, ValueKind,
};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::traits::SeedGenerator;

pub struct TesselPeriodicSeed;

/// Per-layer placement record: assigned GPU group and logical pipeline stage index.
struct LayerPlacement {
    layer_groups: Vec<Vec<DeviceId>>,
    layer_stage: Vec<usize>,
    num_stages: usize,
}

/// Exact 1D minimax contiguous partition of `costs[0..n]` into `k` non-empty segments (`1 <= k <= n`).
fn exact_minimax_partition(costs: &[f64], k: usize) -> Vec<(usize, usize)> {
    let n = costs.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let eff_k = k.min(n);
    if eff_k == 1 {
        return vec![(0, n)];
    }

    let mut prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + costs[i].max(0.0);
    }

    let eps = 1e-9f64;
    // dp[s][e] = (min_max_seg_cost, tiebreak_sum_of_squares) for s segments covering 0..e.
    let mut dp = vec![vec![(f64::INFINITY, f64::INFINITY); n + 1]; eff_k + 1];
    let mut split = vec![vec![0usize; n + 1]; eff_k + 1];
    dp[0][0] = (0.0, 0.0);

    for s in 1..=eff_k {
        for e in s..=n {
            let mut best = (f64::INFINITY, f64::INFINITY);
            let mut best_m = s - 1;
            for m in (s - 1)..e {
                let prev = dp[s - 1][m];
                if !prev.0.is_finite() {
                    continue;
                }
                let seg = prefix[e] - prefix[m];
                let cand_max = prev.0.max(seg);
                let cand_sq = prev.1 + seg * seg;
                if cand_max + eps < best.0
                    || ((cand_max - best.0).abs() <= eps && cand_sq + eps < best.1)
                {
                    best = (cand_max, cand_sq);
                    best_m = m;
                }
            }
            dp[s][e] = best;
            split[s][e] = best_m;
        }
    }

    let mut segs = Vec::with_capacity(eff_k);
    let mut cur_e = n;
    for s in (1..=eff_k).rev() {
        let start = split[s][cur_e];
        segs.push((start, cur_e));
        cur_e = start;
    }
    segs.reverse();
    segs
}

/// Compute an optimal load-balanced placement for arbitrary (including prime) P.
fn build_load_balanced_placement(
    graph: &TaskGraph,
    gpus: &[DeviceId],
    v_fold: bool,
) -> LayerPlacement {
    let num_layers = (graph.num_layers as usize).max(1);
    let p = gpus.len().max(1);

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

    if p == 1 {
        return LayerPlacement {
            layer_groups: vec![vec![gpus[0]]; num_layers],
            layer_stage: vec![0; num_layers],
            num_stages: 1,
        };
    }

    // When num_layers < P (e.g., compact or looped models on prime P=7), allocate GPUs across
    // layers by greedy minimax load division so every GPU participates.
    if num_layers < p {
        let mut counts = vec![1usize; num_layers];
        let mut remaining = p - num_layers;
        while remaining > 0 {
            let mut heaviest = 0usize;
            let mut best_load = -1.0f64;
            for l in 0..num_layers {
                let load = layer_cost[l] / (counts[l] as f64);
                if load > best_load {
                    best_load = load;
                    heaviest = l;
                }
            }
            counts[heaviest] += 1;
            remaining -= 1;
        }

        let mut layer_groups = Vec::with_capacity(num_layers);
        let mut layer_stage = Vec::with_capacity(num_layers);
        let mut cursor = 0usize;
        for (l, &cnt) in counts.iter().enumerate() {
            let end = (cursor + cnt).min(p);
            layer_groups.push(gpus[cursor..end].to_vec());
            layer_stage.push(l);
            cursor = end;
        }
        return LayerPlacement {
            layer_groups,
            layer_stage,
            num_stages: num_layers,
        };
    }

    let mut layer_groups = vec![vec![gpus[0]]; num_layers];
    let mut layer_stage = vec![0usize; num_layers];

    if v_fold && num_layers >= 2 * p {
        let half = num_layers / 2;
        let first_segs = exact_minimax_partition(&layer_cost[..half], p);
        for (stage_idx, &(s, e)) in first_segs.iter().enumerate() {
            let g = gpus[stage_idx];
            for l in s..e {
                layer_groups[l] = vec![g];
                layer_stage[l] = stage_idx;
            }
        }
        let second_segs = exact_minimax_partition(&layer_cost[half..], p);
        for (offset, &(s, e)) in second_segs.iter().enumerate() {
            let stage_idx = p - 1 - offset;
            let g = gpus[stage_idx];
            for l in (half + s)..(half + e) {
                layer_groups[l] = vec![g];
                layer_stage[l] = stage_idx;
            }
        }
    } else {
        let segs = exact_minimax_partition(&layer_cost, p);
        for (stage_idx, &(s, e)) in segs.iter().enumerate() {
            let g = gpus[stage_idx];
            for l in s..e {
                layer_groups[l] = vec![g];
                layer_stage[l] = stage_idx;
            }
        }
    }

    LayerPlacement {
        layer_groups,
        layer_stage,
        num_stages: p,
    }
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

/// Build a Tessel periodic repetend `PlanState` for a given period `T` and placement.
fn build_tessel_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    placement: &LayerPlacement,
    period: usize,
    defer_bw: bool,
    seed_name: &str,
) -> Option<PlanState> {
    let num_layers = (graph.num_layers as usize).max(1);
    let num_stages = placement.num_stages.max(1);
    let m = (graph.num_microbatches as usize).max(1);
    let eff_period = period.max(1);

    let mut unit_devices: Vec<Vec<DeviceId>> = Vec::with_capacity(graph.units.len());
    let mut unit_priority: Vec<i32> = Vec::with_capacity(graph.units.len());

    // Dynamic strides in i64 to keep strict phase ordering without integer overflow.
    let layer_span = (num_layers as i64).clamp(1, 2048);
    let slot_stride = layer_span + 4;
    let wave_stride = ((eff_period as i64) * slot_stride + 64).min(2_000_000);

    for u in &graph.units {
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let group = &placement.layer_groups[lid];
        let stage = placement.layer_stage[lid];
        let msz = u.mesh.size as usize;
        let rot = match u.kind {
            ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => 0,
            _ => (u.microbatch as usize).saturating_mul(msz.max(1)),
        };
        let devs = select_gang_devices(hw, gpus, group, rot, msz, u.mesh.domain)?;
        unit_devices.push(devs);

        let mb = u.microbatch as usize;
        // Per-stage warmup injection count and cooldown drain boundary.
        let stage_depth_from_tail = num_stages.saturating_sub(1).saturating_sub(stage);
        let warmup_limit = if eff_period > num_stages {
            (stage_depth_from_tail.saturating_add(num_stages)).min(m)
        } else {
            stage_depth_from_tail.min(m)
        };
        let cooldown_start = m.saturating_sub(stage_depth_from_tail + 1);

        // Periodic repetend coordinates: wave index and stage-shifted phase offset (layer_id, mb % T).
        let wave = (mb / eff_period) as i64;
        let phase = mb % eff_period;
        let rel_phase = ((phase + stage) % eff_period) as i64;
        let l_i64 = (u.layer_id as i64).min(layer_span);
        let inv_l_i64 = layer_span.saturating_sub(l_i64);

        let prio_i64 = match u.kind {
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                if mb < warmup_limit {
                    // Phase 1: Warmup injection (fill pipeline front-to-back rapidly).
                    500_000_000 - (mb as i64) * slot_stride - inv_l_i64
                } else {
                    // Phase 2: Steady-state periodic Forward half-slot in repetend tile.
                    // Interleaves cleanly with steady-state BackwardInput of the same wave.
                    300_000_000 - wave * wave_stride - rel_phase * slot_stride + l_i64
                }
            }
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                if mb >= cooldown_start {
                    // Phase 3: Cooldown drain (deepest-stage-first tail drain).
                    200_000_000 - (mb as i64) * slot_stride + l_i64
                } else {
                    // Phase 2: Steady-state periodic Backward half-slot (leads next F in tile).
                    300_000_000
                        + (slot_stride / 2).max(1)
                        - wave * wave_stride
                        - rel_phase * slot_stride
                        + l_i64
                }
            }
            ExecUnitKind::BackwardWeight => {
                if defer_bw {
                    // Deferred B_w packed into repetend bubbles ordered by periodic wave & phase.
                    100_000_000 - wave * (wave_stride / 2).max(1) - rel_phase * 16 + l_i64
                } else {
                    // In-band B_w paired inside the steady-state repetend right behind B_x.
                    299_000_000 - wave * wave_stride - rel_phase * slot_stride + l_i64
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

    // Assign StateHomes covering every non-OptimizerStep device touching each state.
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

    let cap = (eff_period as u32).min(m as u32).max(1);
    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies,
        unit_priority,
        max_active_microbatches: cap,
        defer_backward_weight: defer_bw,
    })
}

impl SeedGenerator for TesselPeriodicSeed {
    fn name(&self) -> &'static str {
        "tessel_periodic"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        if gpus.is_empty() || graph.units.is_empty() {
            return Vec::new();
        }
        let p = gpus.len();
        let num_layers = (graph.num_layers as usize).max(1);
        let mut out = Vec::new();

        let contig = build_load_balanced_placement(graph, &gpus, false);

        // 1. Period T = P contiguous load-balanced repetend (deferred B_w).
        if let Some(plan) = build_tessel_plan(
            graph,
            hw,
            &gpus,
            &contig,
            p,
            true,
            "tessel_periodic_tp_contig",
        ) {
            out.push(plan);
        }

        // 2. Period T = 2P contiguous load-balanced repetend (deferred B_w).
        if p > 1 || graph.num_microbatches > 1 {
            if let Some(plan) = build_tessel_plan(
                graph,
                hw,
                &gpus,
                &contig,
                2 * p,
                true,
                "tessel_periodic_t2p_contig",
            ) {
                out.push(plan);
            }
        }

        // 3. Period T = 2P contiguous with in-band B_w inside the repetend tile.
        if p > 1 {
            if let Some(plan) = build_tessel_plan(
                graph,
                hw,
                &gpus,
                &contig,
                2 * p,
                false,
                "tessel_periodic_t2p_inband",
            ) {
                out.push(plan);
            }
        }

        // 4. Period T = P V-folded minimax repetend when num_layers >= 2P.
        if p >= 2 && num_layers >= 2 * p {
            let vfold = build_load_balanced_placement(graph, &gpus, true);
            if let Some(plan) = build_tessel_plan(
                graph,
                hw,
                &gpus,
                &vfold,
                p,
                true,
                "tessel_periodic_tp_vfold",
            ) {
                out.push(plan);
            }
        }

        out
    }
}
