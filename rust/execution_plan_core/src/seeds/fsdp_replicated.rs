// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Data-parallel FSDP2/ZeRO-3, DDP, Hybrid PPxDP/FSDP, and CPU-offloaded Optimizer seeds.
//!
//! Particularly effective for small-layer-count looped models (K_core < P) where pure
//! zero-duplication PP leaves GPUs idle: hybrid DP x PP replicates or shards shared loop
//! weights across DP groups to achieve 100% GPU utilization.

use crate::ir::{DeviceId, ExecUnitKind, HardwareProfile, TaskGraph, ValueKind};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::seeds::contiguous_1f1b::balanced_layer_assignment;
use crate::traits::SeedGenerator;

pub struct FsdpReplicatedSeed;

fn build_hybrid_dp_pp(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    dp_degree: usize,
    layout: StateLayout,
    cpu_opt: bool,
    seed_name: &str,
) -> Option<PlanState> {
    let gpus = hw.gpu_devices();
    let p = gpus.len();
    if dp_degree == 0 || p % dp_degree != 0 {
        return None;
    }
    let pp_degree = p / dp_degree;
    let first_group: Vec<DeviceId> = gpus[..pp_degree].to_vec();
    let base_layer_dev = balanced_layer_assignment(graph, &first_group, false);
    let num_layers = base_layer_dev.len().max(1);

    let mut unit_devices = Vec::with_capacity(graph.units.len());
    let mut unit_priority = Vec::with_capacity(graph.units.len());

    for u in &graph.units {
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let stage_idx = first_group
            .iter()
            .position(|&g| g == base_layer_dev[lid])
            .unwrap_or(0);
        let dp_rank = (u.microbatch as usize) % dp_degree;
        let primary = if cpu_opt && u.kind == ExecUnitKind::OptimizerStep && u.allow_cpu {
            let gpu_d = gpus[dp_rank * pp_degree + stage_idx];
            let node_id = hw.devices[gpu_d as usize].node_id;
            hw.host_cpu_for_node(node_id).unwrap_or(gpu_d)
        } else {
            gpus[dp_rank * pp_degree + stage_idx]
        };
        unit_devices.push(vec![primary]);

        let prio = match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                100_000 + (u.layer_id as i32) * 100 - (u.microbatch as i32)
            }
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                10_000 + (u.layer_id as i32) * 100 - (u.microbatch as i32) * 10
            }
            ExecUnitKind::BackwardWeight => 5_000 + (u.layer_id as i32) * 10,
            ExecUnitKind::Reduce => 1_000,
            ExecUnitKind::OptimizerStep => 0,
        };
        unit_priority.push(prio);
    }

    // Enforce AutogradCtx co-location for paired Forward/Backward units.
    for u in &graph.units {
        if let Some(pf) = u.paired_forward {
            unit_devices[u.id as usize] = unit_devices[pf as usize].clone();
        }
    }

    let mut state_homes = Vec::with_capacity(graph.states.len());
    for state in &graph.states {
        let mut owners: Vec<DeviceId> = Vec::new();
        for u in &graph.units {
            if u.state_id == Some(state.id)
                && !matches!(u.kind, ExecUnitKind::OptimizerStep)
            {
                let d = unit_devices[u.id as usize][0];
                if !owners.contains(&d) {
                    owners.push(d);
                }
            }
        }
        if owners.is_empty() {
            owners.push(gpus[0]);
        }
        let chosen_layout = if cpu_opt && state.can_offload_cpu {
            let node0 = hw.devices[owners[0] as usize].node_id;
            if let Some(cpu_dev) = hw.host_cpu_for_node(node0) {
                owners = vec![cpu_dev];
                StateLayout::CpuOffload
            } else {
                StateLayout::SingleResident
            }
        } else if owners.len() == 1 {
            StateLayout::SingleResident
        } else if layout == StateLayout::ShardedFsdp && state.can_shard_fsdp {
            StateLayout::ShardedFsdp
        } else {
            StateLayout::ReplicatedDdp
        };
        state_homes.push(StateHome {
            state_id: state.id,
            layout: chosen_layout,
            devices: owners,
        });
    }

    let cap = (pp_degree as u32 * dp_degree as u32).min(graph.num_microbatches.max(1));
    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies: vec![ValuePolicy::Keep; graph.values.len()],
        unit_priority,
        max_active_microbatches: cap,
        defer_backward_weight: pp_degree > 1,
    })
}

fn apply_fsdp_activation_policies(
    base: &PlanState,
    graph: &TaskGraph,
    hw: &HardwareProfile,
    out: &mut Vec<PlanState>,
) {
    // Collect per-layer AutogradCtx ValueIds sorted by (layer_id, id) for strided selection.
    let mut ctx_by_layer: Vec<(u32, usize)> = Vec::new();
    for (vid, val) in graph.values.iter().enumerate() {
        if val.kind != ValueKind::AutogradCtx || val.nbytes == 0 {
            continue;
        }
        if let Some(prod_uid) = val.producer {
            let lid = graph.units[prod_uid as usize].layer_id;
            // Skip tiny terminal/embedding layers (keep focus on heavy transformer blocks).
            if lid > 0 && lid + 1 < graph.num_layers {
                ctx_by_layer.push((lid, vid));
            }
        }
    }
    if ctx_by_layer.is_empty() {
        return;
    }

    // Selective recomputation sweeps (25%, 50%, 75%, 100% of transformer blocks).
    for (label, num, den) in [
        ("fsdp2_recompute_25", 1u32, 4u32),
        ("fsdp2_recompute_50", 1u32, 2u32),
        ("fsdp2_recompute_75", 3u32, 4u32),
        ("fsdp2_recompute_full", 1u32, 1u32),
    ] {
        let mut p = base.clone();
        p.seed_name = label.to_string();
        for &(lid, vid) in &ctx_by_layer {
            if (lid % den) < num {
                p.value_policies[vid] = ValuePolicy::Recompute;
            }
        }
        out.push(p);
    }

    // Selective PipeOffload (Host CPU PCIe offload) and Hybrid Offload + Recompute seeds.
    let gpus = hw.gpu_devices();
    let has_host = !gpus.is_empty()
        && hw
            .host_cpu_for_node(hw.devices[gpus[0] as usize].node_id)
            .is_some();
    if has_host {
        for (label, num, den) in [
            ("fsdp2_pipe_offload_25", 1u32, 4u32),
            ("fsdp2_pipe_offload_50", 1u32, 2u32),
            ("fsdp2_pipe_offload_full", 1u32, 1u32),
        ] {
            let mut p = base.clone();
            p.seed_name = label.to_string();
            for &(lid, vid) in &ctx_by_layer {
                if (lid % den) < num {
                    let prod_dev = p.primary_device(graph.values[vid].producer.unwrap_or(0));
                    let node_id = hw.devices[prod_dev as usize].node_id;
                    if let Some(cpu_dev) = hw.host_cpu_for_node(node_id) {
                        p.value_policies[vid] = ValuePolicy::HostOffload {
                            host_device: cpu_dev,
                        };
                    }
                }
            }
            out.push(p);
        }

        // Hybrid: offload 25% of blocks (overlapping PCIe DMA with compute) + recompute 50% of blocks.
        let mut hyb = base.clone();
        hyb.seed_name = "fsdp2_hybrid_offload25_recomp50".to_string();
        for &(lid, vid) in &ctx_by_layer {
            match lid % 4 {
                0 => {
                    let prod_dev = hyb.primary_device(graph.values[vid].producer.unwrap_or(0));
                    let node_id = hw.devices[prod_dev as usize].node_id;
                    if let Some(cpu_dev) = hw.host_cpu_for_node(node_id) {
                        hyb.value_policies[vid] = ValuePolicy::HostOffload {
                            host_device: cpu_dev,
                        };
                    }
                }
                1 | 2 => {
                    hyb.value_policies[vid] = ValuePolicy::Recompute;
                }
                _ => {}
            }
        }
        out.push(hyb);
    }
}

impl SeedGenerator for FsdpReplicatedSeed {
    fn name(&self) -> &'static str {
        "fsdp_replicated"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        let p = gpus.len();
        if p <= 1 {
            return Vec::new();
        }
        let mut out = Vec::new();

        // Pure FSDP2 (dp = P, pp = 1), memory-compressed FSDP2 variants, and pure DDP.
        if let Some(plan) = build_hybrid_dp_pp(graph, hw, p, StateLayout::ShardedFsdp, false, "fsdp2_full") {
            apply_fsdp_activation_policies(&plan, graph, hw, &mut out);
            out.push(plan);
        }
        if let Some(plan) = build_hybrid_dp_pp(graph, hw, p, StateLayout::ReplicatedDdp, false, "ddp_full") {
            out.push(plan);
        }
        if hw.allow_cpu_state_offload
            && hw.host_cpu_for_node(hw.devices[gpus[0] as usize].node_id).is_some()
        {
            if let Some(plan) = build_hybrid_dp_pp(graph, hw, p, StateLayout::ShardedFsdp, true, "zero_offload_cpu") {
                out.push(plan);
            }
        }

        // Hybrid DP x PP seeds for all nontrivial divisors of P (critical for looped models with K_core < P).
        for dp in 2..p {
            if p % dp == 0 {
                let pp = p / dp;
                if let Some(plan) = build_hybrid_dp_pp(
                    graph,
                    hw,
                    dp,
                    StateLayout::ShardedFsdp,
                    false,
                    &format!("hybrid_dp{dp}_pp{pp}_fsdp"),
                ) {
                    out.push(plan);
                }
                if let Some(plan) = build_hybrid_dp_pp(
                    graph,
                    hw,
                    dp,
                    StateLayout::ReplicatedDdp,
                    false,
                    &format!("hybrid_dp{dp}_pp{pp}_ddp"),
                ) {
                    out.push(plan);
                }
            }
        }
        out
    }
}
