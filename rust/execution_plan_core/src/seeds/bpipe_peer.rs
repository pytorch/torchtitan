// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! BPipe-style NVLink Peer-GPU activation memory balancing seeds.
//!
//! Pairs early-stage memory-heavy GPUs (`idx < P / 2`) with opposite-end surplus-HBM
//! GPUs (`P - 1 - idx`) within the same NVLink node (`hw.same_node`), transferring
//! longest-lifespan `AutogradCtx` values over high-bandwidth NVLink P2P via
//! `ValuePolicy::PeerOffload`. Emits `bpipe_peer_30pct` and `bpipe_peer_50pct`.

use crate::ir::{DeviceId, HardwareProfile, TaskGraph, ValueKind};
use crate::plan::{PlanState, StateLayout, ValuePolicy};
use crate::seeds::contiguous_1f1b::{balanced_layer_assignment, build_pp_plan};
use crate::traits::SeedGenerator;

pub struct BPipePeerOffloadSeed;

/// Candidate `AutogradCtx` value eligible for NVLink peer-GPU offloading.
#[derive(Debug, Clone, Copy)]
struct PeerCandidate {
    vid: usize,
    peer_dev: DeviceId,
    nbytes: u64,
    score: u64,
    layer_id: u32,
    loop_iter: u32,
    microbatch: u32,
}

/// Build an early-stage -> opposite-end surplus-HBM peer map strictly within NVLink nodes.
///
/// For single-node pipelines, stage `idx < P / 2` pairs directly with `P - 1 - idx`.
/// For multi-node clusters where `gpus[idx]` and `gpus[P - 1 - idx]` reside on different
/// nodes, pairs early-half GPUs within each node with opposite-end GPUs on the same node.
fn build_same_node_peer_map(hw: &HardwareProfile, gpus: &[DeviceId]) -> Vec<Option<DeviceId>> {
    let mut peer_of = vec![None; hw.devices.len()];
    let p = gpus.len();
    if p < 2 {
        return peer_of;
    }

    // First attempt direct global opposite-end pairing when both endpoints share a node.
    let mut all_global_same_node = true;
    for idx in 0..(p / 2) {
        let early = gpus[idx];
        let late = gpus[p - 1 - idx];
        if early != late && hw.same_node(early, late) {
            peer_of[early as usize] = Some(late);
        } else {
            all_global_same_node = false;
        }
    }
    if all_global_same_node {
        return peer_of;
    }

    // Multi-node cluster: pair early-half GPUs with opposite-end GPUs inside each node.
    peer_of.fill(None);
    let mut visited_nodes: Vec<u32> = Vec::new();
    for &g in gpus {
        let nid = hw.devices[g as usize].node_id;
        if visited_nodes.contains(&nid) {
            continue;
        }
        visited_nodes.push(nid);
        let node_gpus: Vec<DeviceId> = gpus
            .iter()
            .copied()
            .filter(|&d| hw.devices[d as usize].node_id == nid)
            .collect();
        let k = node_gpus.len();
        for i in 0..(k / 2) {
            let early = node_gpus[i];
            let late = node_gpus[k - 1 - i];
            if early != late && hw.same_node(early, late) {
                peer_of[early as usize] = Some(late);
            }
        }
    }
    peer_of
}

/// Estimate surplus HBM available on each GPU for receiving peer-offloaded activations.
fn estimate_peer_surplus_bytes(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    gpus: &[DeviceId],
) -> Vec<u64> {
    let num_devs = hw.devices.len();
    let mut static_bytes = vec![0u64; num_devs];

    for (sid, state) in graph.states.iter().enumerate() {
        let home = &plan.state_homes[sid];
        let k = home.devices.len().max(1) as u64;
        let state_total = state
            .param_bytes
            .saturating_add(state.grad_bytes)
            .saturating_add(state.opt_bytes);
        match home.layout {
            StateLayout::SingleResident | StateLayout::ReplicatedDdp => {
                for &d in &home.devices {
                    static_bytes[d as usize] = static_bytes[d as usize].saturating_add(state_total);
                }
            }
            StateLayout::ShardedFsdp | StateLayout::CpuOffload => {
                let shard = state_total.div_ceil(k);
                for &d in &home.devices {
                    static_bytes[d as usize] = static_bytes[d as usize].saturating_add(shard);
                }
            }
        }
    }

    // Estimate each GPU's own peak in-flight AutogradCtx bytes under 1F1B.
    let mut total_ctx_per_dev = vec![0u64; num_devs];
    for val in &graph.values {
        if val.kind == ValueKind::AutogradCtx && val.nbytes > 0 {
            if let Some(prod) = val.producer {
                let d = plan.primary_device(prod) as usize;
                if d < num_devs {
                    total_ctx_per_dev[d] = total_ctx_per_dev[d].saturating_add(val.nbytes);
                }
            }
        }
    }

    let p = gpus.len();
    let num_mbs = graph.num_microbatches.max(1) as u64;
    let cap = (plan.max_active_microbatches.max(1) as usize).min(num_mbs as usize);
    let mut stage_idx_of = vec![0usize; num_devs];
    for (idx, &g) in gpus.iter().enumerate() {
        stage_idx_of[g as usize] = idx;
    }

    let mut surplus = vec![0u64; num_devs];
    for &g in gpus {
        let gi = g as usize;
        let usable = hw.devices[gi].usable_mem_bytes();
        let stage_idx = stage_idx_of[gi].min(p.saturating_sub(1));
        let in_flight = cap.saturating_sub(stage_idx).max(1) as u64;
        let per_mb_ctx = total_ctx_per_dev[gi].div_ceil(num_mbs);
        let own_act_est = per_mb_ctx.saturating_mul(in_flight);
        let reserved = static_bytes[gi].saturating_add(own_act_est);
        surplus[gi] = usable.saturating_sub(reserved);
    }
    surplus
}

/// Rank all `AutogradCtx` values residing on paired early-stage GPUs by lifespan * bytes.
fn rank_early_stage_ctx(
    graph: &TaskGraph,
    plan: &PlanState,
    peer_of: &[Option<DeviceId>],
) -> Vec<PeerCandidate> {
    let num_layers = graph.num_layers.max(1) as u64;
    let num_mbs = graph.num_microbatches.max(1) as u64;
    let max_loop = graph
        .units
        .iter()
        .map(|u| u.loop_iter)
        .max()
        .unwrap_or(0) as u64
        + 1;

    let mut cands = Vec::new();
    for (vid, val) in graph.values.iter().enumerate() {
        if val.kind != ValueKind::AutogradCtx || val.nbytes == 0 || val.consumers.is_empty() {
            continue;
        }
        let Some(prod_uid) = val.producer else {
            continue;
        };
        let pu = prod_uid as usize;
        if pu >= graph.units.len() {
            continue;
        }
        let src = plan.primary_device(prod_uid);
        let Some(peer_dev) = peer_of[src as usize] else {
            continue;
        };
        let u = &graph.units[pu];
        let inv_layer = num_layers.saturating_sub(u.layer_id as u64) + 1;
        let inv_loop = max_loop.saturating_sub(u.loop_iter as u64) + 1;
        let inv_mb = num_mbs.saturating_sub(u.microbatch as u64) + 1;
        let lifespan_weight = inv_layer
            .saturating_mul(inv_loop)
            .saturating_mul(inv_mb);
        let score = val.nbytes.saturating_mul(lifespan_weight);

        cands.push(PeerCandidate {
            vid,
            peer_dev,
            nbytes: val.nbytes,
            score,
            layer_id: u.layer_id,
            loop_iter: u.loop_iter,
            microbatch: u.microbatch,
        });
    }

    cands.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.loop_iter.cmp(&b.loop_iter))
            .then_with(|| a.layer_id.cmp(&b.layer_id))
            .then_with(|| a.microbatch.cmp(&b.microbatch))
            .then_with(|| a.vid.cmp(&b.vid))
    });
    cands
}

impl SeedGenerator for BPipePeerOffloadSeed {
    fn name(&self) -> &'static str {
        "bpipe_peer"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        if !hw.allow_peer_offload || graph.units.is_empty() || graph.values.is_empty() {
            return Vec::new();
        }
        let gpus = hw.gpu_devices();
        if gpus.len() < 2 {
            return Vec::new();
        }

        let peer_of = build_same_node_peer_map(hw, &gpus);
        if peer_of.iter().all(|p| p.is_none()) {
            return Vec::new();
        }

        let contig = balanced_layer_assignment(graph, &gpus, false);
        let cap = (gpus.len() as u32).min(graph.num_microbatches.max(1));
        let base = build_pp_plan(graph, hw, &contig, "bpipe_base", cap, true);

        let ranked = rank_early_stage_ctx(graph, &base, &peer_of);
        if ranked.is_empty() {
            return Vec::new();
        }

        let peer_surplus = estimate_peer_surplus_bytes(graph, hw, &base, &gpus);
        let mut out = Vec::new();

        for &(pct, label) in &[(30usize, "bpipe_peer_30pct"), (50usize, "bpipe_peer_50pct")] {
            let mut plan = base.clone();
            plan.seed_name = label.to_string();
            let target_count = (ranked.len().saturating_mul(pct)).div_ceil(100).max(1);
            let mut peer_used = vec![0u64; hw.devices.len()];
            let mut placed = 0usize;

            for c in &ranked {
                if placed >= target_count {
                    break;
                }
                let pi = c.peer_dev as usize;
                // Respect peer GPU's estimated surplus HBM when surplus is non-zero.
                if peer_surplus[pi] > 0
                    && peer_used[pi].saturating_add(c.nbytes) > peer_surplus[pi]
                {
                    continue;
                }
                peer_used[pi] = peer_used[pi].saturating_add(c.nbytes);
                plan.value_policies[c.vid] = ValuePolicy::PeerOffload {
                    peer_device: c.peer_dev,
                };
                placed += 1;
            }

            if placed > 0 {
                let duplicate = out
                    .last()
                    .map(|prev: &PlanState| prev.value_policies == plan.value_policies)
                    .unwrap_or(false);
                if !duplicate {
                    out.push(plan);
                }
            }
        }

        out
    }
}
