// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Alpa / Galvatron / Metis / Mist-inspired dynamic programming seed over `(layer_end, devices_used)`
//! supporting heterogeneous device-group sizes (including prime-P splits such as 2+2+3 or 1+2+2+2).
//!
//! Heavy layers or stage groups receive multi-GPU DP/FSDP sub-groups while lighter layers receive
//! single GPUs, minimizing `max_stage_cost` across partitions while respecting `paired_forward`
//! co-location and `StateLayout` constraints.

use crate::ir::{
    DeviceId, ExecUnitKind, HardwareProfile, InterconnectDomain, TaskGraph, ValueKind,
};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::traits::SeedGenerator;

pub struct AlpaMistDpSeed;

/// One contiguous stage produced by the DP partitioner: layers `[l_start..l_end)` on `num_gpus` GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StageSlice {
    l_start: usize,
    l_end: usize,
    num_gpus: usize,
}

/// Aggregated per-block statistics used for O(1) DP stage cost queries.
struct LayerStats {
    block_ranges: Vec<(usize, usize)>,
    prefix_compute: Vec<f64>,
    prefix_param_bytes: Vec<u64>,
    prefix_grad_bytes: Vec<u64>,
    block_min_mesh: Vec<usize>,
    max_gpus_per_node: usize,
    min_usable_hbm: u64,
}

impl LayerStats {
    fn build(graph: &TaskGraph, hw: &HardwareProfile, gpus: &[DeviceId]) -> Self {
        let num_layers = (graph.num_layers as usize).max(1);
        let mut layer_compute = vec![0.0f64; num_layers];
        let mut layer_min_mesh = vec![1usize; num_layers];
        let mut layer_states: Vec<Vec<u32>> = vec![Vec::new(); num_layers];

        for u in &graph.units {
            let lid = (u.layer_id as usize).min(num_layers - 1);
            if !matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
                layer_compute[lid] += graph.unit_profile(u.id).gpu_latency.center_us;
            }
            let msz = (u.mesh.size as usize).max(1);
            if msz > layer_min_mesh[lid] {
                layer_min_mesh[lid] = msz;
            }
            if let Some(sid) = u.state_id {
                if !layer_states[lid].contains(&sid) {
                    layer_states[lid].push(sid);
                }
            }
        }

        // Attribute each StateSpec's bytes once to the first layer referencing it to avoid double counting.
        let mut seen_state = vec![false; graph.states.len()];
        let mut layer_param = vec![0u64; num_layers];
        let mut layer_grad = vec![0u64; num_layers];
        for l in 0..num_layers {
            for &sid in &layer_states[l] {
                let idx = sid as usize;
                if idx < graph.states.len() && !seen_state[idx] {
                    seen_state[idx] = true;
                    layer_param[l] = layer_param[l].saturating_add(graph.states[idx].param_bytes);
                    layer_grad[l] = layer_grad[l].saturating_add(graph.states[idx].grad_bytes);
                }
            }
        }

        // Coarsen into <= 64 blocks only for very deep graphs with large clusters to keep DP sub-ms.
        let p = gpus.len().max(1);
        let target_blocks = if num_layers > 64 && num_layers * p > 1024 {
            64
        } else {
            num_layers
        };
        let mut block_ranges = Vec::with_capacity(target_blocks);
        for b in 0..target_blocks {
            let s = (b * num_layers) / target_blocks;
            let e = ((b + 1) * num_layers) / target_blocks;
            if s < e {
                block_ranges.push((s, e));
            }
        }

        let nb = block_ranges.len();
        let mut prefix_compute = vec![0.0f64; nb + 1];
        let mut prefix_param_bytes = vec![0u64; nb + 1];
        let mut prefix_grad_bytes = vec![0u64; nb + 1];
        let mut block_min_mesh = vec![1usize; nb];

        for (b, &(s, e)) in block_ranges.iter().enumerate() {
            let mut c = 0.0f64;
            let mut pb = 0u64;
            let mut gb = 0u64;
            let mut mm = 1usize;
            for l in s..e {
                c += layer_compute[l];
                pb = pb.saturating_add(layer_param[l]);
                gb = gb.saturating_add(layer_grad[l]);
                if layer_min_mesh[l] > mm {
                    mm = layer_min_mesh[l];
                }
            }
            prefix_compute[b + 1] = prefix_compute[b] + c;
            prefix_param_bytes[b + 1] = prefix_param_bytes[b].saturating_add(pb);
            prefix_grad_bytes[b + 1] = prefix_grad_bytes[b].saturating_add(gb);
            block_min_mesh[b] = mm;
        }

        // Compute max GPUs on any single node and minimum usable HBM across GPUs.
        let mut max_gpus_per_node = 1usize;
        let mut min_usable_hbm = u64::MAX;
        for &g in gpus {
            let dev = &hw.devices[g as usize];
            min_usable_hbm = min_usable_hbm.min(dev.usable_mem_bytes());
            let node = dev.node_id;
            let cnt = gpus
                .iter()
                .filter(|&&other| hw.devices[other as usize].node_id == node)
                .count();
            if cnt > max_gpus_per_node {
                max_gpus_per_node = cnt;
            }
        }
        if min_usable_hbm == u64::MAX {
            min_usable_hbm = 1;
        }

        Self {
            block_ranges,
            prefix_compute,
            prefix_param_bytes,
            prefix_grad_bytes,
            block_min_mesh,
            max_gpus_per_node,
            min_usable_hbm,
        }
    }

    fn stage_cost(
        &self,
        hw: &HardwareProfile,
        num_microbatches: usize,
        b_start: usize,
        b_end: usize,
        g: usize,
        min_mesh: usize,
        prefer_fsdp: bool,
    ) -> f64 {
        let raw_compute = (self.prefix_compute[b_end] - self.prefix_compute[b_start]).max(0.0);
        let param_bytes = self.prefix_param_bytes[b_end].saturating_sub(self.prefix_param_bytes[b_start]);
        let grad_bytes = self.prefix_grad_bytes[b_end].saturating_sub(self.prefix_grad_bytes[b_start]);

        // Effective data-parallel concurrency within the g-GPU sub-group.
        let eff_dp = (g / min_mesh.max(1)).max(1);
        let m = num_microbatches.max(1);
        let max_mbs_per_rank = m.div_ceil(eff_dp);
        let compute_us = raw_compute * (max_mbs_per_rank as f64) / (m as f64);

        // Intra-stage collective overhead when g > 1.
        let comm_us = if g > 1 {
            let link = if g <= self.max_gpus_per_node {
                &hw.nvlink_collective
            } else {
                &hw.rdma_collective
            };
            let factor = ((g - 1) as f64) / (g as f64);
            if prefer_fsdp {
                let ag_bytes = ((param_bytes as f64) * factor) as u64;
                let rs_bytes = ((grad_bytes as f64) * factor) as u64;
                // FSDP AllGather prefetches overlap partially with compute; ReduceScatter runs once.
                0.35 * link.transfer_us(ag_bytes) * (max_mbs_per_rank as f64).min(4.0)
                    + 0.50 * link.transfer_us(rs_bytes)
            } else {
                let ar_bytes = (2.0 * (grad_bytes as f64) * factor) as u64;
                let base_ar = 0.60 * link.transfer_us(ar_bytes);
                // Penalize DDP replication if static replicated state alone exceeds GPU HBM.
                let static_state_bytes = param_bytes
                    .saturating_add(grad_bytes)
                    .saturating_add(param_bytes.saturating_mul(2));
                if static_state_bytes > self.min_usable_hbm {
                    base_ar + compute_us * 2.0 + 1e6
                } else {
                    base_ar
                }
            }
        } else {
            0.0
        };

        // Small inter-stage P2P boundary term when starting a new stage.
        let p2p_tiebreak = if b_start > 0 {
            hw.nvlink_p2p.latency_us * 0.25
        } else {
            0.0
        };

        compute_us + comm_us + p2p_tiebreak
    }
}

/// Run Alpa/Mist DP over `(block_end, devices_used)` with optional stage-count cap.
///
/// When `max_stages` is `Some(s_cap)`, DP tracks `(stage_count, block_end, devices_used)`
/// to discover heterogeneous multi-GPU sub-groupings (e.g., `2+2+3` or `1+2+2+2` on prime `P=7`).
fn solve_hetero_dp(
    stats: &LayerStats,
    hw: &HardwareProfile,
    num_gpus: usize,
    num_microbatches: usize,
    prefer_fsdp: bool,
    max_stages: Option<usize>,
) -> Vec<StageSlice> {
    let nb = stats.block_ranges.len();
    if nb == 0 || num_gpus == 0 {
        return Vec::new();
    }
    if num_gpus == 1 || nb == 1 {
        let (_, l_end) = stats.block_ranges[nb - 1];
        return vec![StageSlice {
            l_start: 0,
            l_end,
            num_gpus,
        }];
    }

    // Precompute range max_mesh for O(1) lookup.
    let mut range_mesh = vec![vec![1usize; nb + 1]; nb];
    for s in 0..nb {
        let mut mm = 1usize;
        for e in (s + 1)..=nb {
            if stats.block_min_mesh[e - 1] > mm {
                mm = stats.block_min_mesh[e - 1];
            }
            range_mesh[s][e] = mm;
        }
    }

    let eps = 1e-9f64;

    if let Some(s_cap_raw) = max_stages {
        let s_cap = s_cap_raw.clamp(1, nb.min(num_gpus));
        // dp[s][b][d] = (min_max_stage_cost, tiebreak_sum_cost)
        let mut dp = vec![vec![vec![(f64::INFINITY, f64::INFINITY); num_gpus + 1]; nb + 1]; s_cap + 1];
        let mut parent: Vec<Vec<Vec<Option<(usize, usize)>>>> =
            vec![vec![vec![None; num_gpus + 1]; nb + 1]; s_cap + 1];
        dp[0][0][0] = (0.0, 0.0);

        for s in 1..=s_cap {
            for b_end in s..=nb {
                for d_used in s..=num_gpus {
                    let mut best = (f64::INFINITY, f64::INFINITY);
                    let mut best_par = None;
                    for b_start in (s - 1)..b_end {
                        let min_g = range_mesh[b_start][b_end].min(num_gpus);
                        let max_g = d_used.saturating_sub(s - 1);
                        if min_g > max_g {
                            continue;
                        }
                        for g in min_g..=max_g {
                            let prev = dp[s - 1][b_start][d_used - g];
                            if !prev.0.is_finite() {
                                continue;
                            }
                            let sc = stats.stage_cost(
                                hw,
                                num_microbatches,
                                b_start,
                                b_end,
                                g,
                                min_g,
                                prefer_fsdp,
                            );
                            let cand_max = prev.0.max(sc);
                            let cand_sum = prev.1 + sc;
                            if cand_max + eps < best.0
                                || ((cand_max - best.0).abs() <= eps && cand_sum + eps < best.1)
                            {
                                best = (cand_max, cand_sum);
                                best_par = Some((b_start, g));
                            }
                        }
                    }
                    dp[s][b_end][d_used] = best;
                    parent[s][b_end][d_used] = best_par;
                }
            }
        }

        // Pick best stage count s in 1..=s_cap using all num_gpus.
        let mut best_s = None;
        let mut best_val = (f64::INFINITY, f64::INFINITY);
        for s in 1..=s_cap {
            let v = dp[s][nb][num_gpus];
            if v.0.is_finite()
                && (v.0 + eps < best_val.0
                    || ((v.0 - best_val.0).abs() <= eps && v.1 + eps < best_val.1))
            {
                best_val = v;
                best_s = Some(s);
            }
        }

        if let Some(mut cur_s) = best_s {
            let mut slices = Vec::with_capacity(cur_s);
            let mut cur_b = nb;
            let mut cur_d = num_gpus;
            while cur_s > 0 {
                if let Some((b_start, g)) = parent[cur_s][cur_b][cur_d] {
                    let l_start = stats.block_ranges[b_start].0;
                    let l_end = stats.block_ranges[cur_b - 1].1;
                    slices.push(StageSlice {
                        l_start,
                        l_end,
                        num_gpus: g,
                    });
                    cur_b = b_start;
                    cur_d -= g;
                    cur_s -= 1;
                } else {
                    break;
                }
            }
            slices.reverse();
            if !slices.is_empty() {
                return slices;
            }
        }
    }

    // Unconstrained 2D DP: dp[b_end][d_used] = (min_max_stage_cost, tiebreak_sum_cost).
    let mut dp = vec![vec![(f64::INFINITY, f64::INFINITY); num_gpus + 1]; nb + 1];
    let mut parent: Vec<Vec<Option<(usize, usize)>>> = vec![vec![None; num_gpus + 1]; nb + 1];
    dp[0][0] = (0.0, 0.0);

    for b_end in 1..=nb {
        for d_used in 1..=num_gpus {
            let mut best = (f64::INFINITY, f64::INFINITY);
            let mut best_par = None;
            for b_start in 0..b_end {
                let min_g = range_mesh[b_start][b_end].min(num_gpus);
                if min_g > d_used {
                    continue;
                }
                for g in min_g..=d_used {
                    let prev = dp[b_start][d_used - g];
                    if !prev.0.is_finite() {
                        continue;
                    }
                    let sc = stats.stage_cost(
                        hw,
                        num_microbatches,
                        b_start,
                        b_end,
                        g,
                        min_g,
                        prefer_fsdp,
                    );
                    let cand_max = prev.0.max(sc);
                    let cand_sum = prev.1 + sc;
                    if cand_max + eps < best.0
                        || ((cand_max - best.0).abs() <= eps && cand_sum + eps < best.1)
                    {
                        best = (cand_max, cand_sum);
                        best_par = Some((b_start, g));
                    }
                }
            }
            dp[b_end][d_used] = best;
            parent[b_end][d_used] = best_par;
        }
    }

    // Prefer using all num_gpus; fall back to highest finite d_used if constrained by gang size.
    let mut best_d = num_gpus;
    if !dp[nb][best_d].0.is_finite() {
        for d in (1..num_gpus).rev() {
            if dp[nb][d].0.is_finite() {
                best_d = d;
                break;
            }
        }
    }

    let mut slices = Vec::new();
    let mut cur_b = nb;
    let mut cur_d = best_d;
    while cur_b > 0 {
        if let Some((b_start, g)) = parent[cur_b][cur_d] {
            let l_start = stats.block_ranges[b_start].0;
            let l_end = stats.block_ranges[cur_b - 1].1;
            slices.push(StageSlice {
                l_start,
                l_end,
                num_gpus: g,
            });
            cur_b = b_start;
            cur_d -= g;
        } else {
            let l_end = stats.block_ranges[cur_b - 1].1;
            slices.push(StageSlice {
                l_start: 0,
                l_end,
                num_gpus: cur_d.max(1),
            });
            break;
        }
    }
    slices.reverse();
    slices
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

    // Build rotated preference list starting from `group[rot_offset % glen]`.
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
            let mut devs: Vec<DeviceId> = Vec::with_capacity(mesh_size);
            for &d in &pref {
                if hw.devices[d as usize].node_id == nid && !devs.contains(&d) {
                    devs.push(d);
                    if devs.len() == mesh_size {
                        return Some(devs);
                    }
                }
            }
            for &d in gpus {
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
    let mut devs: Vec<DeviceId> = Vec::with_capacity(mesh_size);
    for &d in &pref {
        if hw.devices[d as usize].node_id == anchor_node && !devs.contains(&d) {
            devs.push(d);
            if devs.len() == mesh_size {
                return Some(devs);
            }
        }
    }
    for &d in &pref {
        if !devs.contains(&d) {
            devs.push(d);
            if devs.len() == mesh_size {
                return Some(devs);
            }
        }
    }
    for &d in gpus {
        if hw.devices[d as usize].node_id == anchor_node && !devs.contains(&d) {
            devs.push(d);
            if devs.len() == mesh_size {
                return Some(devs);
            }
        }
    }
    for &d in gpus {
        if !devs.contains(&d) {
            devs.push(d);
            if devs.len() == mesh_size {
                return Some(devs);
            }
        }
    }
    None
}

/// Materialize a complete, verified `PlanState` from heterogeneous DP stage slices.
fn build_plan_from_slices(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    slices: &[StageSlice],
    prefer_fsdp: bool,
    seed_name: &str,
) -> Option<PlanState> {
    if slices.is_empty() || gpus.is_empty() {
        return None;
    }
    let num_layers = (graph.num_layers as usize).max(1);
    let mut layer_group: Vec<Vec<DeviceId>> = vec![vec![gpus[0]]; num_layers];

    let mut cursor = 0usize;
    for slice in slices {
        let end_cursor = (cursor + slice.num_gpus).min(gpus.len());
        let group: Vec<DeviceId> = if cursor < end_cursor {
            gpus[cursor..end_cursor].to_vec()
        } else {
            vec![gpus[gpus.len() - 1]]
        };
        cursor = end_cursor;
        let l_end = slice.l_end.min(num_layers);
        for l in slice.l_start.min(num_layers)..l_end {
            layer_group[l] = group.clone();
        }
    }

    let mut unit_devices: Vec<Vec<DeviceId>> = Vec::with_capacity(graph.units.len());
    let mut unit_priority: Vec<i32> = Vec::with_capacity(graph.units.len());

    let m = (graph.num_microbatches as i64).max(1);
    let layer_stride = (m + 1).clamp(2, 1024);

    for u in &graph.units {
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let group = &layer_group[lid];
        let msz = u.mesh.size as usize;
        let rot = match u.kind {
            ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => 0,
            _ => (u.microbatch as usize).saturating_mul(msz.max(1)),
        };
        let devs = select_gang_devices(hw, gpus, group, rot, msz, u.mesh.domain)?;
        unit_devices.push(devs);

        let l_i64 = u.layer_id as i64;
        let mb_i64 = u.microbatch as i64;
        let prio_i64 = match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                200_000 + l_i64 * layer_stride - mb_i64
            }
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                50_000 + l_i64 * layer_stride - mb_i64 * 2
            }
            ExecUnitKind::BackwardWeight => 20_000 + l_i64 * 16 - mb_i64,
            ExecUnitKind::Reduce => 5_000 - l_i64,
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

    // Assign StateHomes: SingleResident for 1-GPU stages, ShardedFsdp/ReplicatedDdp for multi-GPU groups.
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

    let max_group_size = slices.iter().map(|s| s.num_gpus).max().unwrap_or(1) as u32;
    let num_stages = slices.len().max(1) as u32;
    let cap = (num_stages.saturating_mul(max_group_size))
        .max(gpus.len() as u32)
        .min(graph.num_microbatches.max(1));

    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies,
        unit_priority,
        max_active_microbatches: cap,
        defer_backward_weight: true,
    })
}

impl SeedGenerator for AlpaMistDpSeed {
    fn name(&self) -> &'static str {
        "alpa_mist_dp"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        if gpus.is_empty() || graph.units.is_empty() {
            return Vec::new();
        }
        let p = gpus.len();
        let m = graph.num_microbatches.max(1) as usize;
        let stats = LayerStats::build(graph, hw, &gpus);

        let mut out: Vec<PlanState> = Vec::new();

        let mut push_unique = |plan: PlanState| {
            let duplicate = out.iter().any(|existing| {
                existing.unit_devices == plan.unit_devices
                    && existing.state_homes == plan.state_homes
            });
            if !duplicate {
                out.push(plan);
            }
        };

        // 1. Unconstrained heterogeneous DP with ShardedFsdp for multi-GPU sub-groups.
        let slices_fsdp = solve_hetero_dp(&stats, hw, p, m, true, None);
        if let Some(plan) =
            build_plan_from_slices(graph, hw, &gpus, &slices_fsdp, true, "alpa_mist_dp_fsdp")
        {
            push_unique(plan);
        }

        // 2. Unconstrained heterogeneous DP with ReplicatedDdp for multi-GPU sub-groups.
        if p > 1 {
            let slices_ddp = solve_hetero_dp(&stats, hw, p, m, false, None);
            if let Some(plan) =
                build_plan_from_slices(graph, hw, &gpus, &slices_ddp, false, "alpa_mist_dp_ddp")
            {
                push_unique(plan);
            }
        }

        // 3. Stage-capped heterogeneous DP forcing multi-GPU sub-groups (e.g., 2+2+3 or 1+2+2+2 on P=7).
        if p >= 3 && stats.block_ranges.len() >= 2 {
            let hetero_stage_cap = p.div_ceil(2).max(2).min(stats.block_ranges.len());
            let hetero_fsdp =
                solve_hetero_dp(&stats, hw, p, m, true, Some(hetero_stage_cap));
            if let Some(plan) = build_plan_from_slices(
                graph,
                hw,
                &gpus,
                &hetero_fsdp,
                true,
                "alpa_mist_dp_hetero_fsdp",
            ) {
                push_unique(plan);
            }

            let hetero_ddp =
                solve_hetero_dp(&stats, hw, p, m, false, Some(hetero_stage_cap));
            if let Some(plan) = build_plan_from_slices(
                graph,
                hw,
                &gpus,
                &hetero_ddp,
                false,
                "alpa_mist_dp_hetero_ddp",
            ) {
                push_unique(plan);
            }
        }

        out
    }
}
