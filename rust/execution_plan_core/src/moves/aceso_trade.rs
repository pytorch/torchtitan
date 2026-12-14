// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Aceso-style (EuroSys'24) multi-hop resource-trading move operator.
//!
//! Guides coupled placement, state-residency, and topology transformations directly
//! from the evaluator's `BottleneckReport`:
//! - `ComputeImbalance`: coupled heavy/light layer swap across `(critical_device, lightest_device)`
//!   and partial microbatch replication (hybrid DP) on the hottest bottleneck state/layer.
//! - `CommunicationExposed`: co-location of highest-traffic adjacent layers across a cut boundary
//!   and remapping of multi-GPU gang ExecUnits (`mesh.size > 1`) onto same-node NVLink GPUs.
//! - `MemoryExceeded`: coupled move shifting a heavy layer off `memory_peak_device` while
//!   simultaneously toggling its `StateHome` to `ShardedFsdp` or `CpuOffload` when permitted.

use crate::ir::{
    DeviceId, DeviceKind, ExecUnitKind, HardwareProfile, StateId, TaskGraph, ValueKind,
};
use crate::plan::{BottleneckKind, BottleneckReport, PlanState, StateLayout, ValuePolicy};
use crate::traits::MoveOperator;
use crate::verify::verify_static_constraints;
use std::collections::{BTreeMap, HashSet};

pub struct AcesoResourceTradeMove;

#[inline]
fn is_valid_gpu(hw: &HardwareProfile, dev: DeviceId) -> bool {
    (dev as usize) < hw.devices.len() && hw.devices[dev as usize].kind == DeviceKind::Gpu
}

/// Synchronize paired backward units and non-recomputed AutogradCtx consumers so every
/// Forward/Backward pair remains co-located under `verify_static_constraints`.
fn sync_colocated_backwards(graph: &TaskGraph, plan: &mut PlanState) {
    for u in &graph.units {
        if let Some(pf) = u.paired_forward {
            if graph.units[pf as usize].mesh.size == u.mesh.size {
                plan.unit_devices[u.id as usize] = plan.unit_devices[pf as usize].clone();
            }
        }
    }
    for val in &graph.values {
        if val.kind != ValueKind::AutogradCtx
            || plan.value_policies[val.id as usize] == ValuePolicy::Recompute
        {
            continue;
        }
        let Some(prod_uid) = val.producer else {
            continue;
        };
        let prod_mesh = graph.units[prod_uid as usize].mesh.size;
        for &cons_uid in &val.consumers {
            let cons = &graph.units[cons_uid as usize];
            if matches!(
                cons.kind,
                ExecUnitKind::BackwardInput
                    | ExecUnitKind::BackwardWeight
                    | ExecUnitKind::BackwardCombined
            ) && cons.mesh.size == prod_mesh
            {
                plan.unit_devices[cons_uid as usize] = plan.unit_devices[prod_uid as usize].clone();
            }
        }
    }
}

/// Collect all distinct GPU devices currently executing non-optimizer compute units for `sid`.
fn state_gpu_owners(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    sid: StateId,
) -> Vec<DeviceId> {
    let mut owners = Vec::new();
    for u in &graph.units {
        if u.state_id == Some(sid)
            && !matches!(u.kind, ExecUnitKind::OptimizerStep | ExecUnitKind::Reduce)
        {
            for &d in &plan.unit_devices[u.id as usize] {
                if is_valid_gpu(hw, d) && !owners.contains(&d) {
                    owners.push(d);
                }
            }
        }
    }
    if owners.is_empty() {
        for u in &graph.units {
            if u.state_id == Some(sid) {
                for &d in &plan.unit_devices[u.id as usize] {
                    if is_valid_gpu(hw, d) && !owners.contains(&d) {
                        owners.push(d);
                    }
                }
            }
        }
    }
    owners.sort_unstable();
    owners
}

/// Update `StateHome` residency coherently after placement changes (preserving explicit `CpuOffload`).
fn sync_state_home(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &mut PlanState,
    sid: StateId,
    prefer_fsdp: bool,
) {
    if plan.state_homes[sid as usize].layout == StateLayout::CpuOffload {
        return;
    }
    let owners = state_gpu_owners(graph, hw, plan, sid);
    if owners.is_empty() {
        return;
    }
    let sh = &mut plan.state_homes[sid as usize];
    sh.devices = owners;
    if sh.devices.len() == 1 {
        sh.layout = StateLayout::SingleResident;
    } else if prefer_fsdp && graph.states[sid as usize].can_shard_fsdp {
        sh.layout = StateLayout::ShardedFsdp;
    } else {
        sh.layout = StateLayout::ReplicatedDdp;
    }

    // Keep single-device Reduce units co-located with one of the state's owning GPUs.
    let anchor = plan.state_homes[sid as usize].devices[0];
    for u in &graph.units {
        if u.state_id == Some(sid)
            && u.kind == ExecUnitKind::Reduce
            && u.mesh.size == 1
            && !plan.state_homes[sid as usize]
                .devices
                .contains(&plan.primary_device(u.id))
        {
            plan.unit_devices[u.id as usize] = vec![anchor];
        }
    }
}

fn push_if_valid(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    original: &PlanState,
    cand: PlanState,
    out: &mut Vec<PlanState>,
) {
    if cand != *original && verify_static_constraints(graph, hw, &cand).is_ok() {
        out.push(cand);
    }
}

/// ComputeImbalance handler:
/// (a) coupled swap of a heavy layer on `critical_device` with a lighter layer on `lightest_device`;
/// (b) partial microbatch split (hybrid DP) of the hottest state/layer across `(critical_device, lightest_device)`.
fn propose_compute_imbalance(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    bottleneck: &BottleneckReport,
    out: &mut Vec<PlanState>,
) {
    let src = bottleneck.critical_device;
    let dst = bottleneck.lightest_device;
    if src == dst || !is_valid_gpu(hw, src) || !is_valid_gpu(hw, dst) {
        return;
    }

    // Aggregate per-layer compute cost on `src` and `dst` for single-device Forward layers.
    let mut src_has_fwd: HashSet<u32> = HashSet::new();
    let mut dst_has_fwd: HashSet<u32> = HashSet::new();
    let mut src_layer_cost: BTreeMap<u32, f64> = BTreeMap::new();
    let mut dst_layer_cost: BTreeMap<u32, f64> = BTreeMap::new();
    for u in &graph.units {
        if u.mesh.size != 1
            || matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep)
        {
            continue;
        }
        let dev = plan.primary_device(u.id);
        let lat = graph.unit_profile(u.id).gpu_latency.center_us;
        if dev == src {
            if u.kind == ExecUnitKind::Forward {
                src_has_fwd.insert(u.layer_id);
            }
            *src_layer_cost.entry(u.layer_id).or_insert(0.0) += lat;
        } else if dev == dst {
            if u.kind == ExecUnitKind::Forward {
                dst_has_fwd.insert(u.layer_id);
            }
            *dst_layer_cost.entry(u.layer_id).or_insert(0.0) += lat;
        }
    }

    let crit_layers: HashSet<u32> = bottleneck
        .critical_unit_ids
        .iter()
        .filter_map(|&uid| graph.units.get(uid as usize))
        .filter(|u| u.mesh.size == 1 && plan.primary_device(u.id) == src)
        .map(|u| u.layer_id)
        .collect();

    // (a) Coupled swap of heavy layer on `src` with lighter layer on `dst`.
    let heavy_opt = src_has_fwd
        .iter()
        .map(|&l| (l, *src_layer_cost.get(&l).unwrap_or(&0.0), crit_layers.contains(&l)))
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)).then_with(|| b.0.cmp(&a.0)));
    let light_opt = dst_has_fwd
        .iter()
        .map(|&l| (l, *dst_layer_cost.get(&l).unwrap_or(&0.0), crit_layers.contains(&l)))
        .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)).then_with(|| a.0.cmp(&b.0)));

    if let (Some((heavy_l, heavy_c, heavy_crit)), Some((light_l, light_c, light_crit))) =
        (heavy_opt, light_opt)
    {
        if heavy_l != light_l && (heavy_c > light_c + 1e-6 || (heavy_crit && !light_crit)) {
            let mut next = plan.clone();
            let mut touched_states: Vec<StateId> = Vec::new();
            for u in &graph.units {
                if u.mesh.size != 1 || u.kind != ExecUnitKind::Forward {
                    continue;
                }
                let dev = plan.primary_device(u.id);
                if u.layer_id == heavy_l && dev == src {
                    next.unit_devices[u.id as usize] = vec![dst];
                    if let Some(sid) = u.state_id {
                        if !touched_states.contains(&sid) {
                            touched_states.push(sid);
                        }
                    }
                } else if u.layer_id == light_l && dev == dst {
                    next.unit_devices[u.id as usize] = vec![src];
                    if let Some(sid) = u.state_id {
                        if !touched_states.contains(&sid) {
                            touched_states.push(sid);
                        }
                    }
                }
            }
            sync_colocated_backwards(graph, &mut next);
            for sid in touched_states {
                sync_state_home(graph, hw, &mut next, sid, true);
            }
            push_if_valid(graph, hw, plan, next, out);
        }
    }

    // (b) Split bottleneck layer/state microbatches across `(src, dst)` (partial hybrid DP).
    // Rank states executing single-device Forward units on `src` with >= 2 distinct microbatches.
    let mut state_mbs: BTreeMap<StateId, Vec<u32>> = BTreeMap::new();
    let mut state_cost: BTreeMap<StateId, f64> = BTreeMap::new();
    let mut layer_mbs: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for u in &graph.units {
        if u.mesh.size == 1 && u.kind == ExecUnitKind::Forward && plan.primary_device(u.id) == src {
            let lat = graph.unit_profile(u.id).gpu_latency.center_us;
            let lm = layer_mbs.entry(u.layer_id).or_default();
            if !lm.contains(&u.microbatch) {
                lm.push(u.microbatch);
            }
            if let Some(sid) = u.state_id {
                let sm = state_mbs.entry(sid).or_default();
                if !sm.contains(&u.microbatch) {
                    sm.push(u.microbatch);
                }
                *state_cost.entry(sid).or_insert(0.0) += lat;
            }
        }
    }

    let hottest_state = state_mbs
        .iter()
        .filter(|(_, mbs)| mbs.len() >= 2)
        .max_by(|(sa, _), (sb, _)| {
            let ca = state_cost.get(sa).copied().unwrap_or(0.0);
            let cb = state_cost.get(sb).copied().unwrap_or(0.0);
            ca.total_cmp(&cb).then_with(|| sb.cmp(sa))
        })
        .map(|(&sid, mbs)| (sid, mbs.clone()));

    enum SplitTarget {
        State(StateId, Vec<u32>),
        Layer(u32, Vec<u32>),
    }

    let split_target = if let Some((sid, mut mbs)) = hottest_state {
        mbs.sort_unstable();
        Some(SplitTarget::State(sid, mbs))
    } else {
        layer_mbs
            .iter()
            .filter(|(_, mbs)| mbs.len() >= 2)
            .max_by(|(la, _), (lb, _)| {
                let ca = src_layer_cost.get(la).copied().unwrap_or(0.0);
                let cb = src_layer_cost.get(lb).copied().unwrap_or(0.0);
                ca.total_cmp(&cb).then_with(|| lb.cmp(la))
            })
            .map(|(&lid, mbs)| {
                let mut sorted = mbs.clone();
                sorted.sort_unstable();
                SplitTarget::Layer(lid, sorted)
            })
    };

    if let Some(target) = split_target {
        let mut base_split = plan.clone();
        let mut touched_states: Vec<StateId> = Vec::new();
        match target {
            SplitTarget::State(sid, mbs) => {
                let split_set: HashSet<u32> = mbs[mbs.len() / 2..].iter().copied().collect();
                for u in &graph.units {
                    if u.mesh.size == 1
                        && u.kind == ExecUnitKind::Forward
                        && u.state_id == Some(sid)
                        && plan.primary_device(u.id) == src
                        && split_set.contains(&u.microbatch)
                    {
                        base_split.unit_devices[u.id as usize] = vec![dst];
                    }
                }
                touched_states.push(sid);
            }
            SplitTarget::Layer(lid, mbs) => {
                let split_set: HashSet<u32> = mbs[mbs.len() / 2..].iter().copied().collect();
                for u in &graph.units {
                    if u.mesh.size == 1
                        && u.kind == ExecUnitKind::Forward
                        && u.layer_id == lid
                        && plan.primary_device(u.id) == src
                        && split_set.contains(&u.microbatch)
                    {
                        base_split.unit_devices[u.id as usize] = vec![dst];
                        if let Some(sid) = u.state_id {
                            if !touched_states.contains(&sid) {
                                touched_states.push(sid);
                            }
                        }
                    }
                }
            }
        }
        sync_colocated_backwards(graph, &mut base_split);

        // Variant 1: ShardedFsdp on touched replicated states (when permitted).
        let can_any_fsdp = touched_states
            .iter()
            .any(|&sid| graph.states[sid as usize].can_shard_fsdp);
        if can_any_fsdp {
            let mut fsdp_cand = base_split.clone();
            for &sid in &touched_states {
                if fsdp_cand.state_homes[sid as usize].layout == StateLayout::CpuOffload {
                    fsdp_cand.state_homes[sid as usize].layout = StateLayout::ReplicatedDdp;
                }
                sync_state_home(graph, hw, &mut fsdp_cand, sid, true);
            }
            push_if_valid(graph, hw, plan, fsdp_cand, out);
        }

        // Variant 2: ReplicatedDdp on touched replicated states.
        let mut ddp_cand = base_split;
        for &sid in &touched_states {
            if ddp_cand.state_homes[sid as usize].layout == StateLayout::CpuOffload {
                ddp_cand.state_homes[sid as usize].layout = StateLayout::ReplicatedDdp;
            }
            sync_state_home(graph, hw, &mut ddp_cand, sid, false);
        }
        push_if_valid(graph, hw, plan, ddp_cand, out);
    }
}

/// CommunicationExposed handler:
/// (a) co-locate two adjacent communicating layers across a cut boundary onto the same GPU;
/// (b) remap any multi-GPU gang ExecUnit (`mesh.size > 1`) onto same-node NVLink GPUs.
fn propose_comm_exposed(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    bottleneck: &BottleneckReport,
    out: &mut Vec<PlanState>,
) {
    // (a) Identify highest-cost cut boundary between adjacent single-device layers.
    let mut cut_us: BTreeMap<(u32, u32, DeviceId, DeviceId), f64> = BTreeMap::new();
    for val in &graph.values {
        if val.kind == ValueKind::State || val.nbytes == 0 {
            continue;
        }
        let Some(p_uid) = val.producer else {
            continue;
        };
        let p_unit = &graph.units[p_uid as usize];
        if p_unit.mesh.size != 1
            || matches!(p_unit.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep)
        {
            continue;
        }
        let p_dev = plan.primary_device(p_uid);
        if !is_valid_gpu(hw, p_dev) {
            continue;
        }
        for &c_uid in &val.consumers {
            let c_unit = &graph.units[c_uid as usize];
            if c_unit.mesh.size != 1
                || matches!(c_unit.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep)
            {
                continue;
            }
            let c_dev = plan.primary_device(c_uid);
            if c_dev == p_dev || !is_valid_gpu(hw, c_dev) || p_unit.layer_id == c_unit.layer_id {
                continue;
            }
            let xfer = hw.p2p_link(p_dev, c_dev).transfer_us(val.nbytes);
            *cut_us
                .entry((p_unit.layer_id, c_unit.layer_id, p_dev, c_dev))
                .or_insert(0.0) += xfer;
        }
    }

    if let Some((&(layer_a, layer_b, dev_a, dev_b), _)) =
        cut_us.iter().max_by(|a, b| a.1.total_cmp(b.1))
    {
        // Direction 1: co-locate `layer_a` onto `dev_b`.
        {
            let mut next = plan.clone();
            let mut touched: Vec<StateId> = Vec::new();
            for u in &graph.units {
                if u.mesh.size == 1
                    && u.kind == ExecUnitKind::Forward
                    && u.layer_id == layer_a
                    && plan.primary_device(u.id) == dev_a
                {
                    next.unit_devices[u.id as usize] = vec![dev_b];
                    if let Some(sid) = u.state_id {
                        if !touched.contains(&sid) {
                            touched.push(sid);
                        }
                    }
                }
            }
            sync_colocated_backwards(graph, &mut next);
            for sid in touched {
                sync_state_home(graph, hw, &mut next, sid, true);
            }
            push_if_valid(graph, hw, plan, next, out);
        }

        // Direction 2: co-locate `layer_b` onto `dev_a`.
        {
            let mut next = plan.clone();
            let mut touched: Vec<StateId> = Vec::new();
            for u in &graph.units {
                if u.mesh.size == 1
                    && u.kind == ExecUnitKind::Forward
                    && u.layer_id == layer_b
                    && plan.primary_device(u.id) == dev_b
                {
                    next.unit_devices[u.id as usize] = vec![dev_a];
                    if let Some(sid) = u.state_id {
                        if !touched.contains(&sid) {
                            touched.push(sid);
                        }
                    }
                }
            }
            sync_colocated_backwards(graph, &mut next);
            for sid in touched {
                sync_state_home(graph, hw, &mut next, sid, true);
            }
            push_if_valid(graph, hw, plan, next, out);
        }
    }

    // (b) Remap multi-GPU gang ExecUnits (`mesh.size > 1`) onto same-node NVLink GPUs.
    let mut node_gpus: BTreeMap<u32, Vec<DeviceId>> = BTreeMap::new();
    for dev in &hw.devices {
        if dev.kind == DeviceKind::Gpu {
            node_gpus.entry(dev.node_id).or_default().push(dev.id);
        }
    }
    if node_gpus.is_empty() {
        return;
    }

    let pick_same_node_gang = |size: usize, preferred_node: Option<u32>| -> Option<Vec<DeviceId>> {
        if let Some(nid) = preferred_node {
            if let Some(gpus) = node_gpus.get(&nid) {
                if gpus.len() >= size {
                    return Some(gpus[..size].to_vec());
                }
            }
        }
        if is_valid_gpu(hw, bottleneck.lightest_device) {
            let ln = hw.devices[bottleneck.lightest_device as usize].node_id;
            if let Some(gpus) = node_gpus.get(&ln) {
                if gpus.len() >= size {
                    let mut chosen = Vec::with_capacity(size);
                    chosen.push(bottleneck.lightest_device);
                    for &g in gpus {
                        if chosen.len() == size {
                            break;
                        }
                        if g != bottleneck.lightest_device {
                            chosen.push(g);
                        }
                    }
                    return Some(chosen);
                }
            }
        }
        node_gpus
            .values()
            .find(|gpus| gpus.len() >= size)
            .map(|gpus| gpus[..size].to_vec())
    };

    let mut next_cross = plan.clone();
    let mut cross_changed = false;
    let mut cross_states: Vec<StateId> = Vec::new();

    let mut next_neighbor = plan.clone();
    let mut neighbor_changed = false;
    let mut neighbor_states: Vec<StateId> = Vec::new();

    for u in &graph.units {
        if u.mesh.size <= 1 || u.paired_forward.is_some() {
            continue;
        }
        let devs = &plan.unit_devices[u.id as usize];
        if devs.is_empty() {
            continue;
        }
        let node0 = hw.devices[devs[0] as usize].node_id;
        let is_same_node = devs.iter().all(|&d| hw.devices[d as usize].node_id == node0);

        if !is_same_node {
            if let Some(new_gang) = pick_same_node_gang(u.mesh.size as usize, Some(node0)) {
                next_cross.unit_devices[u.id as usize] = new_gang;
                cross_changed = true;
                if let Some(sid) = u.state_id {
                    if !cross_states.contains(&sid) {
                        cross_states.push(sid);
                    }
                }
            }
        } else {
            // If already same-node, check if inputs arrive from a different node and relocate there.
            let mut remote_node_bytes: BTreeMap<u32, u64> = BTreeMap::new();
            for &vid in &u.inputs {
                let val = &graph.values[vid as usize];
                if val.nbytes == 0 || val.kind == ValueKind::State {
                    continue;
                }
                if let Some(p_uid) = val.producer {
                    let p_dev = plan.primary_device(p_uid);
                    if is_valid_gpu(hw, p_dev) {
                        let pn = hw.devices[p_dev as usize].node_id;
                        if pn != node0 {
                            *remote_node_bytes.entry(pn).or_insert(0) += val.nbytes;
                        }
                    }
                }
            }
            if let Some((&target_node, _)) = remote_node_bytes.iter().max_by_key(|(_, &b)| b) {
                if let Some(gpus) = node_gpus.get(&target_node) {
                    if gpus.len() >= u.mesh.size as usize {
                        next_neighbor.unit_devices[u.id as usize] =
                            gpus[..u.mesh.size as usize].to_vec();
                        neighbor_changed = true;
                        if let Some(sid) = u.state_id {
                            if !neighbor_states.contains(&sid) {
                                neighbor_states.push(sid);
                            }
                        }
                    }
                }
            }
        }
    }

    if cross_changed {
        sync_colocated_backwards(graph, &mut next_cross);
        for sid in cross_states {
            sync_state_home(graph, hw, &mut next_cross, sid, true);
        }
        push_if_valid(graph, hw, plan, next_cross, out);
    }
    if neighbor_changed {
        sync_colocated_backwards(graph, &mut next_neighbor);
        for sid in neighbor_states {
            sync_state_home(graph, hw, &mut next_neighbor, sid, true);
        }
        push_if_valid(graph, hw, plan, next_neighbor, out);
    }
}

/// MemoryExceeded handler:
/// coupled move that simultaneously shifts a heavy layer off `memory_peak_device` AND toggles
/// its `StateHome` to `ShardedFsdp` or `CpuOffload` when allowed.
fn propose_memory_exceeded(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    bottleneck: &BottleneckReport,
    out: &mut Vec<PlanState>,
) {
    let peak_dev = bottleneck.memory_peak_device;
    if !is_valid_gpu(hw, peak_dev) {
        return;
    }

    let gpus = hw.gpu_devices();
    let peak_node = hw.devices[peak_dev as usize].node_id;

    // Pick destination GPU distinct from `peak_dev`: prefer lightest_device, then same-node GPU.
    let dst_gpu: Option<DeviceId> = if bottleneck.lightest_device != peak_dev
        && is_valid_gpu(hw, bottleneck.lightest_device)
    {
        Some(bottleneck.lightest_device)
    } else {
        gpus.iter()
            .copied()
            .find(|&g| g != peak_dev && hw.same_node(peak_dev, g))
            .or_else(|| gpus.iter().copied().find(|&g| g != peak_dev))
    };

    // Estimate memory footprint per single-device Forward layer on `peak_dev`.
    let mut layer_act_bytes: BTreeMap<u32, u64> = BTreeMap::new();
    let mut layer_states: BTreeMap<u32, Vec<StateId>> = BTreeMap::new();
    for u in &graph.units {
        if u.mesh.size == 1
            && u.kind == ExecUnitKind::Forward
            && plan.primary_device(u.id) == peak_dev
        {
            let entry = layer_act_bytes.entry(u.layer_id).or_insert(0);
            for &vid in &u.outputs {
                let v = &graph.values[vid as usize];
                if v.kind == ValueKind::AutogradCtx && plan.value_policies[vid as usize] == ValuePolicy::Keep {
                    *entry = entry.saturating_add(v.p99_nbytes.max(v.nbytes));
                }
            }
            if let Some(sid) = u.state_id {
                let slist = layer_states.entry(u.layer_id).or_default();
                if !slist.contains(&sid) {
                    slist.push(sid);
                }
            }
        }
    }

    let target_layer = layer_act_bytes
        .iter()
        .max_by_key(|(&lid, &act_b)| {
            let state_b: u64 = layer_states
                .get(&lid)
                .map(|sids| {
                    sids.iter()
                        .map(|&sid| {
                            let s = &graph.states[sid as usize];
                            s.param_bytes
                                .saturating_add(s.grad_bytes)
                                .saturating_add(s.opt_bytes)
                        })
                        .sum()
                })
                .unwrap_or(0);
            act_b.saturating_add(state_b)
        })
        .map(|(&lid, _)| lid);

    let mut base_shifted = plan.clone();
    let mut touched_states: Vec<StateId> = Vec::new();
    if let (Some(lid), Some(dst)) = (target_layer, dst_gpu) {
        for u in &graph.units {
            if u.mesh.size == 1
                && u.kind == ExecUnitKind::Forward
                && u.layer_id == lid
                && plan.primary_device(u.id) == peak_dev
            {
                base_shifted.unit_devices[u.id as usize] = vec![dst];
                if let Some(sid) = u.state_id {
                    if !touched_states.contains(&sid) {
                        touched_states.push(sid);
                    }
                }
            }
        }
        sync_colocated_backwards(graph, &mut base_shifted);
    }

    // If no layer state was found, pick the largest state currently resident on `peak_dev`.
    if touched_states.is_empty() {
        if let Some((sid, _)) = graph
            .states
            .iter()
            .enumerate()
            .filter(|(sid, _)| plan.state_homes[*sid].devices.contains(&peak_dev))
            .max_by_key(|(_, s)| {
                s.param_bytes
                    .saturating_add(s.grad_bytes)
                    .saturating_add(s.opt_bytes)
            })
        {
            touched_states.push(sid as StateId);
        }
    }

    // Coupled candidate 1: shift layer off `peak_dev` + toggle its StateHome(s) to ShardedFsdp.
    if gpus.len() > 1 {
        let mut fsdp_cand = base_shifted.clone();
        let mut toggled = false;
        for &sid in &touched_states {
            if graph.states[sid as usize].can_shard_fsdp {
                fsdp_cand.state_homes[sid as usize].layout = StateLayout::ShardedFsdp;
                fsdp_cand.state_homes[sid as usize].devices = gpus.clone();
                toggled = true;
            } else {
                sync_state_home(graph, hw, &mut fsdp_cand, sid, true);
            }
        }
        if toggled || target_layer.is_some() {
            push_if_valid(graph, hw, plan, fsdp_cand, out);
        }
    }

    // Coupled candidate 2: shift layer off `peak_dev` + toggle its StateHome(s) to CpuOffload.
    let host_cpu = hw.host_cpu_for_node(peak_node).or_else(|| {
        hw.devices
            .iter()
            .find(|d| d.kind == DeviceKind::Cpu)
            .map(|d| d.id)
    });
    if let Some(cpu) = host_cpu {
        let mut cpu_cand = base_shifted;
        let mut toggled = false;
        for &sid in &touched_states {
            if graph.states[sid as usize].can_offload_cpu {
                cpu_cand.state_homes[sid as usize].layout = StateLayout::CpuOffload;
                cpu_cand.state_homes[sid as usize].devices = vec![cpu];
                for u in &graph.units {
                    if u.state_id == Some(sid)
                        && u.kind == ExecUnitKind::OptimizerStep
                        && u.allow_cpu
                        && u.mesh.size == 1
                    {
                        cpu_cand.unit_devices[u.id as usize] = vec![cpu];
                    }
                }
                toggled = true;
            } else {
                sync_state_home(graph, hw, &mut cpu_cand, sid, true);
            }
        }
        if toggled {
            push_if_valid(graph, hw, plan, cpu_cand, out);
        }
    }
}

impl MoveOperator for AcesoResourceTradeMove {
    fn name(&self) -> &'static str {
        "aceso_resource_trade"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        if graph.units.is_empty() || hw.devices.is_empty() || plan.validate_shape(graph).is_err() {
            return Vec::new();
        }
        let mut out = Vec::new();
        match bottleneck.kind {
            BottleneckKind::ComputeImbalance => {
                propose_compute_imbalance(graph, hw, plan, bottleneck, &mut out);
            }
            BottleneckKind::CommunicationExposed => {
                propose_comm_exposed(graph, hw, plan, bottleneck, &mut out);
            }
            BottleneckKind::MemoryExceeded => {
                propose_memory_exceeded(graph, hw, plan, bottleneck, &mut out);
            }
            BottleneckKind::BubbleStraggler => {}
        }
        out
    }
}
