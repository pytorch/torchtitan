// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Balanced contiguous and V-folded pipeline seeds with deepest-stage-first 1F1B priorities
//! and loop/tied-weight StateId co-location.

use crate::ir::{DeviceId, ExecUnitKind, HardwareProfile, TaskGraph};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::traits::SeedGenerator;

/// Assign each unique layer/state group to a GPU device balancing total Forward+Backward compute.
pub fn balanced_layer_assignment(
    graph: &TaskGraph,
    gpus: &[DeviceId],
    v_fold: bool,
) -> Vec<DeviceId> {
    let num_layers = (graph.num_layers as usize).max(1);
    let p = gpus.len().max(1);
    if p == 1 {
        return vec![gpus[0]; num_layers];
    }

    // Aggregate per-layer compute cost across all microbatches and loop visits.
    let mut layer_cost = vec![0.0f64; num_layers];
    let mut layer_state: Vec<Option<u32>> = vec![None; num_layers];
    for u in &graph.units {
        let lid = (u.layer_id as usize).min(num_layers - 1);
        layer_cost[lid] += graph.unit_profile(u.id).gpu_latency.center_us;
        if u.state_id.is_some() && layer_state[lid].is_none() {
            layer_state[lid] = u.state_id;
        }
    }

    // Group layers sharing a physical StateId (e.g., tied embedding/lm_head or looped core)
    // when building single-resident non-replicated placement.
    let mut assign = vec![gpus[0]; num_layers];
    if v_fold && num_layers >= 2 * p {
        // V-shape folded order: 0,1,...,P-1,P-1,...,1,0 so head and tail share GPU 0.
        let half = num_layers / 2;
        let first_half_total: f64 = layer_cost[..half].iter().sum();
        let second_half_total: f64 = layer_cost[half..].iter().sum();
        let target_a = (first_half_total / (p as f64)).max(1e-6);
        let target_b = (second_half_total / (p as f64)).max(1e-6);

        let mut acc = 0.0;
        let mut cur_stage = 0usize;
        for l in 0..half {
            assign[l] = gpus[cur_stage];
            acc += layer_cost[l];
            if cur_stage + 1 < p && acc >= target_a * ((cur_stage + 1) as f64) {
                cur_stage += 1;
            }
        }
        acc = 0.0;
        cur_stage = p - 1;
        for l in half..num_layers {
            assign[l] = gpus[cur_stage];
            acc += layer_cost[l];
            let done_stages = p - cur_stage;
            if cur_stage > 0 && acc >= target_b * (done_stages as f64) {
                cur_stage -= 1;
            }
        }
    } else {
        // Greedy balanced contiguous partition.
        let total: f64 = layer_cost.iter().sum();
        let target = (total / (p as f64)).max(1e-6);
        let mut acc = 0.0;
        let mut cur_stage = 0usize;
        for l in 0..num_layers {
            assign[l] = gpus[cur_stage];
            acc += layer_cost[l];
            if cur_stage + 1 < p && acc >= target * ((cur_stage + 1) as f64) {
                cur_stage += 1;
            }
        }
    }

    // Enforce co-location for tied/shared StateIds under SingleResident placement.
    let mut state_owner: Vec<Option<DeviceId>> = vec![None; graph.states.len()];
    for l in 0..num_layers {
        if let Some(sid) = layer_state[l] {
            if let Some(owner) = state_owner[sid as usize] {
                assign[l] = owner;
            } else {
                state_owner[sid as usize] = Some(assign[l]);
            }
        }
    }

    assign
}

/// Build a complete `PlanState` from a per-layer device map.
pub fn build_pp_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    layer_dev: &[DeviceId],
    seed_name: &str,
    max_active_mbs: u32,
    defer_bw: bool,
) -> PlanState {
    let gpus = hw.gpu_devices();
    let num_layers = layer_dev.len().max(1);
    let mut unit_devices = Vec::with_capacity(graph.units.len());
    let mut unit_priority = Vec::with_capacity(graph.units.len());

    // First assign Forward/Reduce/Opt devices from layer_dev.
    for u in &graph.units {
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let primary = layer_dev[lid];
        let mut devs = Vec::with_capacity(u.mesh.size as usize);
        devs.push(primary);
        if u.mesh.size > 1 {
            let primary_node = hw.devices[primary as usize].node_id;
            for &g in &gpus {
                if devs.len() == u.mesh.size as usize {
                    break;
                }
                if g != primary && hw.devices[g as usize].node_id == primary_node {
                    devs.push(g);
                }
            }
            for &g in &gpus {
                if devs.len() == u.mesh.size as usize {
                    break;
                }
                if !devs.contains(&g) {
                    devs.push(g);
                }
            }
        }
        unit_devices.push(devs);

        // Deepest-stage-first backward priority and earliest-microbatch continuation priority.
        let prio = match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                100_000 + (u.layer_id as i32) * 100 - (u.microbatch as i32)
            }
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                10_000 + (u.layer_id as i32) * 100 - (u.microbatch as i32) * 10
            }
            ExecUnitKind::BackwardWeight => {
                5_000 + (u.layer_id as i32) * 10 - (u.microbatch as i32)
            }
            ExecUnitKind::Reduce => 1_000,
            ExecUnitKind::OptimizerStep => 0,
        };
        unit_priority.push(prio);
    }

    // Ensure Backward units match their paired Forward devices to satisfy AutogradCtx locality.
    for u in &graph.units {
        if let Some(pf) = u.paired_forward {
            unit_devices[u.id as usize] = unit_devices[pf as usize].clone();
        }
    }

    // Assign StateHomes matching devices that touch each StateId.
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
            users.push(gpus[0]);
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

    PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies: vec![ValuePolicy::Keep; graph.values.len()],
        unit_priority,
        max_active_microbatches: max_active_mbs,
        defer_backward_weight: defer_bw,
    }
}

pub struct Contiguous1F1BSeed;

impl SeedGenerator for Contiguous1F1BSeed {
    fn name(&self) -> &'static str {
        "contiguous_1f1b"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        if gpus.is_empty() {
            return Vec::new();
        }
        let p = gpus.len() as u32;
        let m = graph.num_microbatches.max(1);
        let mut out = Vec::new();

        let contig = balanced_layer_assignment(graph, &gpus, false);
        let cap_tight = p.min(m);
        let cap_wide = (2 * p).min(m);

        out.push(build_pp_plan(
            graph,
            hw,
            &contig,
            "1f1b_contig_tight",
            cap_tight,
            true,
        ));
        out.push(build_pp_plan(
            graph,
            hw,
            &contig,
            "1f1b_contig_wide",
            cap_wide,
            true,
        ));
        out.push(build_pp_plan(
            graph,
            hw,
            &contig,
            "1f1b_contig_nobw",
            cap_tight,
            false,
        ));

        if (graph.num_layers as usize) >= 2 * gpus.len() {
            let vfold = balanced_layer_assignment(graph, &gpus, true);
            out.push(build_pp_plan(
                graph,
                hw,
                &vfold,
                "1f1b_vfold_bw",
                cap_tight,
                true,
            ));
        }

        out
    }
}
