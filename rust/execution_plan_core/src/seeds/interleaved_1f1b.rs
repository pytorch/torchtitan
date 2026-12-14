// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Interleaved 1F1B pipeline seed generator (Megatron-LM virtual stages).
//!
//! Assigns layers into `V * P` compute-balanced contiguous chunks and maps them cyclically
//! across `P` GPUs for `V in {2, 3, 4}` when `num_layers >= V * P`. Priorities enforce
//! deepest-virtual-stage-first 1F1B scheduling with both deferred and non-deferred `B_w`.

use crate::ir::{
    DeviceId, ExecUnitKind, HardwareProfile, InterconnectDomain, MeshSpec, TaskGraph, ValueKind,
};
use crate::plan::{PlanState, StateHome, StateLayout, ValuePolicy};
use crate::traits::SeedGenerator;

/// Partition `num_layers` into `num_chunks` non-empty contiguous chunks balanced by compute cost.
/// Returns `(layer_to_chunk, layer_to_gpu, layer_to_vstage)` for cyclic virtual-stage placement.
fn cyclic_virtual_stage_assignment(
    graph: &TaskGraph,
    gpus: &[DeviceId],
    v_stages: usize,
) -> (Vec<DeviceId>, Vec<usize>) {
    let p = gpus.len();
    let num_layers = (graph.num_layers as usize).max(1);
    let total_chunks = v_stages * p;

    let mut layer_cost = vec![0.0f64; num_layers];
    for u in &graph.units {
        if !matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            let lid = (u.layer_id as usize).min(num_layers - 1);
            layer_cost[lid] += graph.unit_profile(u.id).gpu_latency.center_us;
        }
    }
    let total_cost: f64 = layer_cost.iter().sum();
    let target = (total_cost / (total_chunks as f64)).max(1e-6);

    let mut layer_dev = vec![gpus[0]; num_layers];
    let mut layer_vstage = vec![0usize; num_layers];

    let mut acc = 0.0f64;
    let mut chunk = 0usize;
    for l in 0..num_layers {
        let gpu_idx = chunk % p;
        let vstage = chunk / p;
        layer_dev[l] = gpus[gpu_idx];
        layer_vstage[l] = vstage;
        acc += layer_cost[l];

        let remaining_layers = num_layers - 1 - l;
        let remaining_chunks = total_chunks - 1 - chunk;
        if remaining_chunks > 0 {
            let must_advance = remaining_layers <= remaining_chunks;
            let reached_target = acc >= target * ((chunk + 1) as f64);
            if must_advance || reached_target {
                chunk += 1;
            }
        }
    }

    (layer_dev, layer_vstage)
}

/// Bind `mesh.size` distinct GPU devices anchored at `primary`, honoring `SameNodeNvlink`.
fn bind_mesh_devices(
    primary: DeviceId,
    mesh: MeshSpec,
    gpus: &[DeviceId],
    hw: &HardwareProfile,
) -> Option<Vec<DeviceId>> {
    let needed = mesh.size as usize;
    if needed == 0 || needed > gpus.len() {
        return None;
    }
    if needed == 1 {
        return Some(vec![primary]);
    }
    let primary_node = hw.devices[primary as usize].node_id;
    let mut devs = Vec::with_capacity(needed);
    devs.push(primary);
    for &g in gpus {
        if devs.len() == needed {
            break;
        }
        if g != primary && hw.devices[g as usize].node_id == primary_node {
            devs.push(g);
        }
    }
    if devs.len() < needed {
        if mesh.domain == InterconnectDomain::SameNodeNvlink {
            for &cand in gpus {
                let node = hw.devices[cand as usize].node_id;
                let node_gpus: Vec<DeviceId> = gpus
                    .iter()
                    .copied()
                    .filter(|&g| hw.devices[g as usize].node_id == node)
                    .take(needed)
                    .collect();
                if node_gpus.len() == needed {
                    return Some(node_gpus);
                }
            }
            return None;
        }
        for &g in gpus {
            if devs.len() == needed {
                break;
            }
            if !devs.contains(&g) {
                devs.push(g);
            }
        }
    }
    if devs.len() == needed {
        Some(devs)
    } else {
        None
    }
}

/// Build an Interleaved 1F1B `PlanState` from per-layer device and virtual-stage maps.
fn build_interleaved_plan(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    gpus: &[DeviceId],
    layer_dev: &[DeviceId],
    layer_vstage: &[usize],
    seed_name: &str,
    max_active_mbs: u32,
    defer_bw: bool,
) -> Option<PlanState> {
    let num_layers = layer_dev.len().max(1);
    let mut unit_devices: Vec<Vec<DeviceId>> = vec![Vec::new(); graph.units.len()];
    let mut unit_priority = vec![0i32; graph.units.len()];
    let mut state_first_dev: Vec<Option<DeviceId>> = vec![None; graph.states.len()];

    // Pass 1: assign compute units (Forward, Backward, FusedGang) from cyclic virtual stages.
    for u in &graph.units {
        if matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            continue;
        }
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let primary = layer_dev[lid];
        let devs = bind_mesh_devices(primary, u.mesh, gpus, hw)?;
        if let Some(sid) = u.state_id {
            if state_first_dev[sid as usize].is_none() {
                state_first_dev[sid as usize] = Some(devs[0]);
            }
        }
        unit_devices[u.id as usize] = devs;

        // Deepest-virtual-stage-first 1F1B priorities.
        let vs = layer_vstage[lid] as i32;
        let lid_i = u.layer_id as i32;
        let mb_i = u.microbatch as i32;
        unit_priority[u.id as usize] = match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                200_000 + vs * 2_000 + lid_i * 20 - mb_i * 5
            }
            ExecUnitKind::Forward | ExecUnitKind::FusedGang => {
                20_000 + vs * 2_000 + lid_i * 20 - mb_i * 50
            }
            ExecUnitKind::BackwardWeight => 5_000 + vs * 200 + lid_i * 10 - mb_i,
            ExecUnitKind::Reduce => 1_000,
            ExecUnitKind::OptimizerStep => 0,
        };
    }

    // Enforce AutogradCtx co-location for paired Forward/Backward units.
    for u in &graph.units {
        if let Some(pf) = u.paired_forward {
            if unit_devices[pf as usize].len() == u.mesh.size as usize {
                unit_devices[u.id as usize] = unit_devices[pf as usize].clone();
            }
        }
    }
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
                    ) && cons.mesh.size as usize == prod_devs.len()
                    {
                        unit_devices[cons_uid as usize] = prod_devs.clone();
                    }
                }
            }
        }
    }

    // Pass 2: place Reduce and OptimizerStep on each state's primary owner GPU.
    for u in &graph.units {
        if !matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            continue;
        }
        let primary = u
            .state_id
            .and_then(|sid| state_first_dev[sid as usize])
            .unwrap_or_else(|| {
                let lid = (u.layer_id as usize).min(num_layers - 1);
                layer_dev[lid]
            });
        unit_devices[u.id as usize] = bind_mesh_devices(primary, u.mesh, gpus, hw)?;
        unit_priority[u.id as usize] = match u.kind {
            ExecUnitKind::Reduce => 1_000,
            _ => 0,
        };
    }

    // Derive StateHomes: SingleResident when co-located, ShardedFsdp/ReplicatedDdp when spanning ranks.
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

    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_devices,
        state_homes,
        value_policies: vec![ValuePolicy::Keep; graph.values.len()],
        unit_priority,
        max_active_microbatches: max_active_mbs,
        defer_backward_weight: defer_bw,
    })
}

pub struct Interleaved1F1BSeed;

impl SeedGenerator for Interleaved1F1BSeed {
    fn name(&self) -> &'static str {
        "interleaved_1f1b"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        let gpus = hw.gpu_devices();
        let p = gpus.len();
        if p < 2 {
            return Vec::new();
        }
        let num_layers = graph.num_layers as usize;
        let m = graph.num_microbatches.max(1);
        let cap = (p as u32).min(m);

        let mut out = Vec::new();
        for v in [2usize, 3, 4] {
            if num_layers < v * p {
                continue;
            }
            let (layer_dev, layer_vstage) = cyclic_virtual_stage_assignment(graph, &gpus, v);
            if let Some(plan) = build_interleaved_plan(
                graph,
                hw,
                &gpus,
                &layer_dev,
                &layer_vstage,
                &format!("interleaved_1f1b_v{v}_bw"),
                cap,
                true,
            ) {
                out.push(plan);
            }
            if let Some(plan) = build_interleaved_plan(
                graph,
                hw,
                &gpus,
                &layer_dev,
                &layer_vstage,
                &format!("interleaved_1f1b_v{v}_nobw"),
                cap,
                false,
            ) {
                out.push(plan);
            }
        }
        out
    }
}
