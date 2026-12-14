// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Lifespan-ranked selective memory seeds: Selective Recompute, NVLink Peer-GPU Offload,
//! and PCIe Host Offload over AutogradCtx values.

use crate::ir::{HardwareProfile, TaskGraph, ValueKind};
use crate::plan::{PlanState, ValuePolicy};
use crate::seeds::contiguous_1f1b::{balanced_layer_assignment, build_pp_plan};
use crate::traits::SeedGenerator;

pub struct SelectiveMemorySeed;

/// Rank AutogradCtx values by estimated lifespan (earlier layers & earlier microbatches live longest)
/// multiplied by byte size.
fn ranked_ctx_values(graph: &TaskGraph) -> Vec<usize> {
    let mut cands: Vec<(usize, u64)> = graph
        .values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.kind == ValueKind::AutogradCtx && v.nbytes > 0)
        .map(|(vid, v)| {
            let depth_weight = if let Some(p) = v.producer {
                let u = &graph.units[p as usize];
                let inv_layer = graph.num_layers.saturating_sub(u.layer_id) as u64 + 1;
                let inv_mb = graph.num_microbatches.saturating_sub(u.microbatch) as u64 + 1;
                inv_layer * inv_mb
            } else {
                1
            };
            (vid, v.nbytes.saturating_mul(depth_weight))
        })
        .collect();
    cands.sort_by(|a, b| b.1.cmp(&a.1));
    cands.into_iter().map(|(vid, _)| vid).collect()
}

impl SeedGenerator for SelectiveMemorySeed {
    fn name(&self) -> &'static str {
        "selective_memory"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        if gpus.is_empty() {
            return Vec::new();
        }
        let ranked = ranked_ctx_values(graph);
        if ranked.is_empty() {
            return Vec::new();
        }

        let contig = balanced_layer_assignment(graph, &gpus, false);
        let cap = (gpus.len() as u32).min(graph.num_microbatches.max(1));
        let base = build_pp_plan(graph, hw, &contig, "mem_base", cap, true);

        let mut out = Vec::new();

        // 1. Selective Recompute (top 50% and 100% longest-lifespan AutogradCtx).
        for &(frac_pct, label) in &[(50usize, "recompute_half"), (100usize, "recompute_full")] {
            let mut plan = base.clone();
            plan.seed_name = label.to_string();
            let count = (ranked.len() * frac_pct).div_ceil(100);
            for &vid in ranked.iter().take(count) {
                plan.value_policies[vid] = ValuePolicy::Recompute;
            }
            out.push(plan);
        }

        // 2. NVLink Peer-GPU Offload (top 35% longest-lifespan contexts offloaded to opposite-end GPU).
        if gpus.len() >= 2 {
            let mut peer_plan = base.clone();
            peer_plan.seed_name = "peer_gpu_offload_35pct".to_string();
            let count = (ranked.len() * 35).div_ceil(100);
            for &vid in ranked.iter().take(count) {
                if let Some(prod) = graph.values[vid].producer {
                    let src = peer_plan.primary_device(prod);
                    let src_node = hw.devices[src as usize].node_id;
                    // Prefer same-node opposite-rank GPU (highest surplus HBM in 1F1B).
                    if let Some(&peer) = gpus
                        .iter()
                        .rev()
                        .find(|&&g| g != src && hw.devices[g as usize].node_id == src_node)
                    {
                        peer_plan.value_policies[vid] = ValuePolicy::PeerOffload { peer_device: peer };
                    }
                }
            }
            out.push(peer_plan);
        }

        // 3. Selective Host CPU Offload (PipeOffload-style top 50% longest-lifespan contexts).
        let mut host_plan = base.clone();
        host_plan.seed_name = "host_offload_half".to_string();
        let count = (ranked.len() * 50).div_ceil(100);
        let mut any_host = false;
        for &vid in ranked.iter().take(count) {
            if let Some(prod) = graph.values[vid].producer {
                let src = host_plan.primary_device(prod);
                let node_id = hw.devices[src as usize].node_id;
                if let Some(cpu_dev) = hw.host_cpu_for_node(node_id) {
                    host_plan.value_policies[vid] = ValuePolicy::HostOffload {
                        host_device: cpu_dev,
                    };
                    any_host = true;
                }
            }
        }
        if any_host {
            out.push(host_plan);
        }

        out
    }
}
