// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Communication-overlap and memory-offload tier move operator.
//!
//! Optimizes offload transport tiers and overlap ordering:
//! 1. Promotes slow PCIe `HostOffload` values to faster same-node NVLink `PeerOffload`
//!    onto `lightest_device` when `lightest_device` has memory headroom.
//! 2. Demotes overloaded `PeerOffload` values back to `HostOffload` or `Recompute`
//!    when the target peer GPU is memory-constrained.
//! 3. Reorders `BackwardWeight` priorities relative to `Forward` on communication-exposed
//!    ranks to overlap `B_w` compute with P2P / collective waits.

use crate::ir::{DeviceId, DeviceKind, ExecUnitKind, HardwareProfile, TaskGraph, ValueKind};
use crate::plan::{BottleneckKind, BottleneckReport, PlanState, StateLayout, ValuePolicy};
use crate::traits::MoveOperator;
use crate::verify::verify_static_constraints;

pub struct CommOverlapTierMove;

#[inline]
fn is_valid_gpu(hw: &HardwareProfile, dev: DeviceId) -> bool {
    (dev as usize) < hw.devices.len() && hw.devices[dev as usize].kind == DeviceKind::Gpu
}

/// Fast conservative estimate of resident memory bytes per device for tier promotion/demotion.
fn estimate_device_resident_bytes(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
) -> Vec<u64> {
    let mut bytes = vec![0u64; hw.devices.len()];

    for (sid, state) in graph.states.iter().enumerate() {
        let home = &plan.state_homes[sid];
        let k = home.devices.len().max(1) as u64;
        let total_state = state
            .param_bytes
            .saturating_add(state.grad_bytes)
            .saturating_add(state.opt_bytes);
        let per_dev = match home.layout {
            StateLayout::SingleResident | StateLayout::ReplicatedDdp => total_state,
            StateLayout::ShardedFsdp | StateLayout::CpuOffload => total_state.div_ceil(k),
        };
        for &d in &home.devices {
            if (d as usize) < bytes.len() {
                bytes[d as usize] = bytes[d as usize].saturating_add(per_dev);
            }
        }
    }

    let num_mbs = graph.num_microbatches.max(1) as f64;
    let active_scale = if plan.max_active_microbatches > 0 {
        ((plan.max_active_microbatches as f64) / num_mbs).clamp(0.1, 1.0)
    } else {
        1.0
    };

    for (vid, val) in graph.values.iter().enumerate() {
        if val.kind == ValueKind::State {
            continue;
        }
        let nb = val.p99_nbytes.max(val.nbytes);
        if nb == 0 {
            continue;
        }
        match plan.value_policies[vid] {
            ValuePolicy::PeerOffload { peer_device } => {
                if (peer_device as usize) < bytes.len() {
                    bytes[peer_device as usize] = bytes[peer_device as usize].saturating_add(nb);
                }
            }
            ValuePolicy::Keep if val.kind == ValueKind::AutogradCtx => {
                if let Some(prod) = val.producer {
                    let prod_dev = plan.primary_device(prod) as usize;
                    if prod_dev < bytes.len() {
                        let scaled = ((nb as f64) * active_scale) as u64;
                        bytes[prod_dev] = bytes[prod_dev].saturating_add(scaled);
                    }
                }
            }
            _ => {}
        }
    }

    bytes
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

impl MoveOperator for CommOverlapTierMove {
    fn name(&self) -> &'static str {
        "comm_overlap_tier"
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
        let num_devs = hw.devices.len();
        let est_bytes = estimate_device_resident_bytes(graph, hw, plan);
        let peak_dev = bottleneck.memory_peak_device;
        let peak_ratio = (bottleneck.memory_peak_bytes as f64)
            / (bottleneck.memory_limit_bytes.max(1) as f64);

        // 1. Promote slow PCIe HostOffload -> faster same-node NVLink PeerOffload onto `lightest_device`.
        let lightest = bottleneck.lightest_device;
        if is_valid_gpu(hw, lightest) {
            let soft_cap = ((hw.devices[lightest as usize].usable_mem_bytes() as f64) * 0.85) as u64;
            let lightest_used = if peak_dev == lightest {
                bottleneck.memory_peak_bytes.max(est_bytes[lightest as usize])
            } else {
                est_bytes[lightest as usize]
            };
            let allow_promote = peak_dev != lightest
                || (bottleneck.kind != BottleneckKind::MemoryExceeded && peak_ratio < 0.85);
            let mut headroom = if allow_promote {
                soft_cap.saturating_sub(lightest_used)
            } else {
                0
            };

            if headroom > 0 {
                let mut host_offloaded: Vec<(usize, u64)> = graph
                    .values
                    .iter()
                    .enumerate()
                    .filter_map(|(vid, val)| {
                        if !matches!(plan.value_policies[vid], ValuePolicy::HostOffload { .. }) {
                            return None;
                        }
                        let nb = val.p99_nbytes.max(val.nbytes);
                        if nb == 0 {
                            return None;
                        }
                        let prod_uid = val.producer?;
                        let prod_dev = plan.primary_device(prod_uid);
                        if prod_dev == lightest
                            || !is_valid_gpu(hw, prod_dev)
                            || !hw.same_node(prod_dev, lightest)
                        {
                            return None;
                        }
                        Some((vid, nb))
                    })
                    .collect();
                host_offloaded.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                if !host_offloaded.is_empty() {
                    let batch_k = (host_offloaded.len() / 2).clamp(1, 8);
                    let mut next = plan.clone();
                    let mut promoted = 0usize;
                    for (vid, nb) in host_offloaded {
                        if promoted >= batch_k {
                            break;
                        }
                        if nb <= headroom {
                            next.value_policies[vid] = ValuePolicy::PeerOffload {
                                peer_device: lightest,
                            };
                            headroom = headroom.saturating_sub(nb);
                            promoted += 1;
                        }
                    }
                    if promoted > 0 {
                        push_if_valid(graph, hw, plan, next, &mut out);
                    }
                }
            }
        }

        // 2. Demote overloaded PeerOffload back to HostOffload or Recompute when peer GPU is tight.
        let mut constrained_gpu = vec![false; num_devs];
        for d in 0..num_devs {
            if hw.devices[d].kind != DeviceKind::Gpu {
                continue;
            }
            let soft_cap = ((hw.devices[d].usable_mem_bytes() as f64) * 0.85) as u64;
            if est_bytes[d] > soft_cap {
                constrained_gpu[d] = true;
            }
        }
        if (peak_dev as usize) < num_devs
            && (bottleneck.kind == BottleneckKind::MemoryExceeded || peak_ratio > 0.85)
        {
            constrained_gpu[peak_dev as usize] = true;
        }

        let mut overloaded_peer: Vec<(usize, u64, DeviceId, DeviceId)> = graph
            .values
            .iter()
            .enumerate()
            .filter_map(|(vid, val)| {
                let ValuePolicy::PeerOffload { peer_device } = plan.value_policies[vid] else {
                    return None;
                };
                if (peer_device as usize) >= num_devs || !constrained_gpu[peer_device as usize] {
                    return None;
                }
                let nb = val.p99_nbytes.max(val.nbytes);
                let prod_dev = val
                    .producer
                    .map(|p| plan.primary_device(p))
                    .unwrap_or(peer_device);
                Some((vid, nb, prod_dev, peer_device))
            })
            .collect();
        overloaded_peer.sort_by(|a, b| {
            (b.3 == peak_dev)
                .cmp(&(a.3 == peak_dev))
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });

        if !overloaded_peer.is_empty() {
            let batch_k = (overloaded_peer.len() / 2).clamp(1, 8);

            // 2a. Demote overloaded PeerOffload -> HostOffload.
            let mut host_cand = plan.clone();
            let mut host_changed = false;
            for &(vid, _, prod_dev, peer_dev) in overloaded_peer.iter().take(batch_k) {
                let cpu = hw
                    .host_cpu_for_node(hw.devices[prod_dev as usize].node_id)
                    .or_else(|| hw.host_cpu_for_node(hw.devices[peer_dev as usize].node_id));
                if let Some(host_device) = cpu {
                    host_cand.value_policies[vid] = ValuePolicy::HostOffload { host_device };
                    host_changed = true;
                }
            }
            if host_changed {
                push_if_valid(graph, hw, plan, host_cand, &mut out);
            }

            // 2b. Demote overloaded PeerOffload AutogradCtx -> Recompute.
            let mut recomp_cand = plan.clone();
            let mut recomp_changed = false;
            for &(vid, _, _, _) in overloaded_peer.iter().take(batch_k) {
                if graph.values[vid].kind == ValueKind::AutogradCtx {
                    recomp_cand.value_policies[vid] = ValuePolicy::Recompute;
                    recomp_changed = true;
                }
            }
            if recomp_changed {
                push_if_valid(graph, hw, plan, recomp_cand, &mut out);
            }
        }

        // 3. Reorder BackwardWeight priorities relative to Forward on communication-exposed ranks
        //    to overlap B_w compute with P2P / collective waits.
        let mut comm_exposed_rank = vec![false; num_devs];
        for val in &graph.values {
            if val.kind == ValueKind::State || val.nbytes == 0 {
                continue;
            }
            let Some(p_uid) = val.producer else {
                continue;
            };
            let p_dev = plan.primary_device(p_uid);
            for &c_uid in &val.consumers {
                let c_dev = plan.primary_device(c_uid);
                if p_dev != c_dev {
                    if is_valid_gpu(hw, p_dev) {
                        comm_exposed_rank[p_dev as usize] = true;
                    }
                    if is_valid_gpu(hw, c_dev) {
                        comm_exposed_rank[c_dev as usize] = true;
                    }
                }
            }
        }
        for sh in &plan.state_homes {
            if sh.devices.len() > 1
                && matches!(
                    sh.layout,
                    StateLayout::ShardedFsdp | StateLayout::ReplicatedDdp
                )
            {
                for &d in &sh.devices {
                    if is_valid_gpu(hw, d) {
                        comm_exposed_rank[d as usize] = true;
                    }
                }
            }
        }
        if (bottleneck.kind == BottleneckKind::CommunicationExposed
            || bottleneck.exposed_comm_us > 0.0)
            && is_valid_gpu(hw, bottleneck.critical_device)
        {
            comm_exposed_rank[bottleneck.critical_device as usize] = true;
        }

        let mut max_fwd_prio = vec![i32::MIN; num_devs];
        let mut min_fwd_prio = vec![i32::MAX; num_devs];
        let mut has_fwd_on_rank = vec![false; num_devs];
        let mut bw_units_on_exposed: Vec<(usize, usize, u32)> = Vec::new();

        for u in &graph.units {
            let d = plan.primary_device(u.id) as usize;
            if d >= num_devs || !comm_exposed_rank[d] {
                continue;
            }
            match u.kind {
                ExecUnitKind::Forward => {
                    let p = plan.unit_priority[u.id as usize];
                    max_fwd_prio[d] = max_fwd_prio[d].max(p);
                    min_fwd_prio[d] = min_fwd_prio[d].min(p);
                    has_fwd_on_rank[d] = true;
                }
                ExecUnitKind::BackwardWeight => {
                    bw_units_on_exposed.push((u.id as usize, d, u.microbatch));
                }
                _ => {}
            }
        }

        if !bw_units_on_exposed.is_empty() {
            // 3a. Promote B_w ahead of Forward on comm-exposed ranks to hide P2P/collective stalls.
            let mut promote_bw = plan.clone();
            promote_bw.defer_backward_weight = false;
            for &(uid, d, mb) in &bw_units_on_exposed {
                if has_fwd_on_rank[d] {
                    promote_bw.unit_priority[uid] = max_fwd_prio[d]
                        .saturating_add(1_000)
                        .saturating_sub((mb as i32).saturating_mul(16));
                }
            }
            push_if_valid(graph, hw, plan, promote_bw, &mut out);

            // 3b. Interleave B_w between early and late Forward microbatches on comm-exposed ranks.
            let mut interleave_bw = plan.clone();
            interleave_bw.defer_backward_weight = false;
            for &(uid, d, mb) in &bw_units_on_exposed {
                if has_fwd_on_rank[d] {
                    let mid = min_fwd_prio[d]
                        .saturating_add((max_fwd_prio[d].saturating_sub(min_fwd_prio[d])) / 2);
                    interleave_bw.unit_priority[uid] =
                        mid.saturating_sub((mb as i32).saturating_mul(32));
                }
            }
            push_if_valid(graph, hw, plan, interleave_bw, &mut out);
        }

        out
    }
}
