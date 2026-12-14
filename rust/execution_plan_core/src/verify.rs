// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Formal verification passes for Level-2 execution plans:
//! 1. Topology & locality verification (MeshSpec domain constraints, AutogradCtx co-location,
//!    CPU device eligibility, and step-boundary StateHome conservation).
//! 2. Augmented Progress Graph (G_prog) O(|V|+|E|) acyclicity check guaranteeing deadlock-free
//!    asynchronous execution before any plan is dispatched to the cluster.
//! 3. O(|V| log |V|) sweep-line 5-component instantaneous memory envelope checker.

use crate::ir::{
    DeviceId, DeviceKind, ExecUnitKind, HardwareProfile, InterconnectDomain, MemoryBreakdown,
    PlanError, TaskGraph, ValueKind,
};
use crate::plan::{OpKind, PlanState, ScheduledOp, StateLayout, ValuePolicy};

/// Validate static structural, topology, autograd locality, and boundary state constraints.
pub fn verify_static_constraints(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
) -> Result<(), PlanError> {
    plan.validate_shape(graph)?;
    let num_devices = hw.devices.len();

    // 1. Validate ExecUnit device bindings and MeshSpec interconnect domain constraints.
    for unit in &graph.units {
        let devs = &plan.unit_devices[unit.id as usize];
        if devs.len() != unit.mesh.size as usize {
            return Err(PlanError::InvalidPlan(format!(
                "ExecUnit {} requires {} devices, got {}",
                unit.id,
                unit.mesh.size,
                devs.len()
            )));
        }
        for &d in devs {
            if (d as usize) >= num_devices {
                return Err(PlanError::InvalidPlan(format!(
                    "ExecUnit {} bound to out-of-range device {d}",
                    unit.id
                )));
            }
            if hw.devices[d as usize].kind == DeviceKind::Cpu && !unit.allow_cpu {
                return Err(PlanError::InvalidPlan(format!(
                    "ExecUnit {} ({:?}) cannot execute on CPU device {d}",
                    unit.id, unit.kind
                )));
            }
        }
        // Check distinctness for gang units.
        if devs.len() > 1 {
            for i in 0..devs.len() {
                for j in (i + 1)..devs.len() {
                    if devs[i] == devs[j] {
                        return Err(PlanError::InvalidPlan(format!(
                            "ExecUnit {} gang binding contains duplicate device {}",
                            unit.id, devs[i]
                        )));
                    }
                }
            }
            if unit.mesh.domain == InterconnectDomain::SameNodeNvlink {
                let node0 = hw.devices[devs[0] as usize].node_id;
                if !devs
                    .iter()
                    .all(|&d| hw.devices[d as usize].node_id == node0)
                {
                    return Err(PlanError::InvalidPlan(format!(
                        "ExecUnit {} requires SameNodeNvlink domain, got cross-node devices {:?}",
                        unit.id, devs
                    )));
                }
            }
        }
    }

    // 2. Validate StateHome boundary conservation and layout constraints.
    for (idx, state) in graph.states.iter().enumerate() {
        let home = &plan.state_homes[idx];
        if home.state_id != state.id {
            return Err(PlanError::BoundaryStateViolation(format!(
                "state_homes[{idx}] has mismatched state_id {}",
                home.state_id
            )));
        }
        if home.devices.is_empty() {
            return Err(PlanError::BoundaryStateViolation(format!(
                "state {} ({}) has empty home device list",
                state.id, state.name
            )));
        }
        for &d in &home.devices {
            if (d as usize) >= num_devices {
                return Err(PlanError::BoundaryStateViolation(format!(
                    "state {} references out-of-range device {d}",
                    state.id
                )));
            }
        }
        match home.layout {
            StateLayout::SingleResident => {
                if home.devices.len() != 1 {
                    return Err(PlanError::BoundaryStateViolation(format!(
                        "SingleResident state {} must have exactly 1 home device",
                        state.id
                    )));
                }
            }
            StateLayout::ShardedFsdp => {
                if !state.can_shard_fsdp {
                    return Err(PlanError::BoundaryStateViolation(format!(
                        "state {} does not permit ShardedFsdp layout",
                        state.id
                    )));
                }
                if home.devices.len() < 2 {
                    return Err(PlanError::BoundaryStateViolation(format!(
                        "ShardedFsdp state {} requires at least 2 devices",
                        state.id
                    )));
                }
            }
            StateLayout::CpuOffload => {
                if !hw.allow_cpu_state_offload {
                    return Err(PlanError::BoundaryStateViolation(format!(
                        "state {} requests CpuOffload but runtime has allow_cpu_state_offload=false",
                        state.id
                    )));
                }
                if !state.can_offload_cpu {
                    return Err(PlanError::BoundaryStateViolation(format!(
                        "state {} does not permit CpuOffload layout",
                        state.id
                    )));
                }
                if !home
                    .devices
                    .iter()
                    .all(|&d| hw.devices[d as usize].kind == DeviceKind::Cpu)
                {
                    return Err(PlanError::BoundaryStateViolation(format!(
                        "CpuOffload state {} must reside on Cpu devices",
                        state.id
                    )));
                }
            }
            StateLayout::ReplicatedDdp => {}
        }
    }

    // 2b. Enforce State-Unit Residency Conservation & FSDP2 Collective Lockstep Invariant:
    // - Every GPU executing a non-OptimizerStep unit referencing `state_id` must belong to
    //   `state_homes[sid].devices` (unless CpuOffload).
    // - For ShardedFsdp states, every rank in `home.devices` must execute the exact same count
    //   of Forward units referencing `state_id` so lockstep AllGather collectives never deadlock.
    let mut fsdp_fwd_counts: Vec<Vec<u32>> = vec![Vec::new(); graph.states.len()];
    for (sid, home) in plan.state_homes.iter().enumerate() {
        if home.layout == StateLayout::ShardedFsdp {
            fsdp_fwd_counts[sid] = vec![0u32; home.devices.len()];
        }
    }
    for unit in &graph.units {
        if matches!(unit.kind, ExecUnitKind::OptimizerStep | ExecUnitKind::Reduce) {
            continue;
        }
        let Some(sid) = unit.state_id else {
            continue;
        };
        let home = &plan.state_homes[sid as usize];
        if home.layout == StateLayout::CpuOffload {
            continue;
        }
        for &d in &plan.unit_devices[unit.id as usize] {
            if hw.devices[d as usize].kind == DeviceKind::Gpu {
                let Some(pos) = home.devices.iter().position(|&hd| hd == d) else {
                    return Err(PlanError::BoundaryStateViolation(format!(
                        "ExecUnit {} executes state {} on GPU {d}, which is absent from state_homes[{}].devices {:?}",
                        unit.id, sid, sid, home.devices
                    )));
                };
                if home.layout == StateLayout::ShardedFsdp
                    && matches!(unit.kind, ExecUnitKind::Forward | ExecUnitKind::FusedGang)
                {
                    fsdp_fwd_counts[sid as usize][pos] += 1;
                }
            }
        }
    }
    for (sid, counts) in fsdp_fwd_counts.iter().enumerate() {
        if let Some(&first) = counts.first() {
            if counts.iter().any(|&c| c != first) {
                return Err(PlanError::DeadlockDetected(format!(
                    "ShardedFsdp state {} has asymmetric forward execution counts {:?} across home devices {:?}",
                    sid, counts, plan.state_homes[sid].devices
                )));
            }
        }
    }

    // 3. Validate ValuePolicy & AutogradCtx co-location constraint.
    for val in &graph.values {
        let pol = plan.value_policies[val.id as usize];
        match pol {
            ValuePolicy::HostOffload { host_device } => {
                if (host_device as usize) >= num_devices
                    || hw.devices[host_device as usize].kind != DeviceKind::Cpu
                {
                    return Err(PlanError::InvalidPlan(format!(
                        "Value {} HostOffload target {host_device} is not a valid Cpu device",
                        val.id
                    )));
                }
            }
            ValuePolicy::PeerOffload { peer_device } => {
                if !hw.allow_peer_offload {
                    return Err(PlanError::InvalidPlan(format!(
                        "Value {} requests PeerOffload but runtime has allow_peer_offload=false",
                        val.id
                    )));
                }
                if (peer_device as usize) >= num_devices
                    || hw.devices[peer_device as usize].kind != DeviceKind::Gpu
                {
                    return Err(PlanError::InvalidPlan(format!(
                        "Value {} PeerOffload target {peer_device} is not a valid Gpu device",
                        val.id
                    )));
                }
            }
            ValuePolicy::Keep | ValuePolicy::Recompute => {}
        }

        // PyTorch Autograd constraint: non-recomputed AutogradCtx must have direct
        // backward consumer(s) co-located on the same device as the forward producer.
        if val.kind == ValueKind::AutogradCtx && pol != ValuePolicy::Recompute {
            if let Some(prod_uid) = val.producer {
                let prod_devs = &plan.unit_devices[prod_uid as usize];
                for &cons_uid in &val.consumers {
                    let cons_unit = &graph.units[cons_uid as usize];
                    if matches!(
                        cons_unit.kind,
                        ExecUnitKind::BackwardInput
                            | ExecUnitKind::BackwardWeight
                            | ExecUnitKind::BackwardCombined
                    ) {
                        let cons_devs = &plan.unit_devices[cons_uid as usize];
                        if prod_devs != cons_devs {
                            return Err(PlanError::InvalidPlan(format!(
                                "AutogradCtx value {} requires co-located Forward ({prod_uid} on {:?}) and Backward ({cons_uid} on {:?}) unless policy is Recompute",
                                val.id, prod_devs, cons_devs
                            )));
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// O(|V|+|E|) Augmented Progress Graph (G_prog) acyclicity verifier.
///
/// Combines explicit data/communication dependency edges (`op.deps`) with per-(device, engine)
/// serialized dispatch order edges and verifies the combined graph is strictly acyclic.
pub fn verify_progress_graph_deadlock_free(ops: &[ScheduledOp]) -> Result<(), PlanError> {
    let n = ops.len();
    if n == 0 {
        return Ok(());
    }
    let mut indeg = vec![0u32; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    // 1. Explicit data and synchronization dependencies.
    for (idx, op) in ops.iter().enumerate() {
        for &dep in &op.deps {
            let d = dep as usize;
            if d >= n {
                return Err(PlanError::InvalidPlan(format!(
                    "ScheduledOp {idx} has out-of-range dependency {dep}"
                )));
            }
            adj[d].push(idx);
            indeg[idx] += 1;
        }
    }

    // 2. Per-(device, engine) stream order edges (sorted by start_us, op_id).
    let mut stream_entries: Vec<((DeviceId, u8), f64, usize)> = Vec::with_capacity(n * 2);
    for (idx, op) in ops.iter().enumerate() {
        let eng_tag = op.engine as u8;
        for &dev in &op.devices {
            stream_entries.push(((dev, eng_tag), op.start_us, idx));
        }
    }
    stream_entries.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for w in stream_entries.windows(2) {
        if w[0].0 == w[1].0 && w[0].2 != w[1].2 {
            let u = w[0].2;
            let v = w[1].2;
            adj[u].push(v);
            indeg[v] += 1;
        }
    }

    // 3. Kahn topological pass.
    let mut stack: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut visited = 0usize;
    while let Some(u) = stack.pop() {
        visited += 1;
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                stack.push(v);
            }
        }
    }
    if visited != n {
        return Err(PlanError::DeadlockDetected(format!(
            "G_prog cycle detected across scheduled operations ({visited}/{n} resolved)"
        )));
    }
    Ok(())
}

/// Event in the O(|V| log |V|) sweep-line instantaneous memory envelope checker.
#[derive(Debug, Clone, Copy)]
pub struct MemoryEvent {
    pub time_us: f64,
    /// +1 for allocation (processed before frees at exact same timestamp to capture conservative peaks),
    /// -1 for deallocation.
    pub delta_act: i64,
    pub delta_temp: i64,
    pub delta_param_working: i64,
    pub delta_grad: i64,
}

/// Compute exact 5-component peak instantaneous memory per device via sweep-line integration.
pub fn compute_memory_envelope(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    ops: &[ScheduledOp],
    use_p99: bool,
) -> (Vec<u64>, Vec<MemoryBreakdown>) {
    let num_devices = hw.devices.len();
    let mut base_breakdown = vec![MemoryBreakdown::default(); num_devices];

    // 1. Static persistent state residency (parameters, optimizer state, persistent gradient shards).
    for (sid, state) in graph.states.iter().enumerate() {
        let home = &plan.state_homes[sid];
        let k = home.devices.len().max(1) as u64;
        match home.layout {
            StateLayout::SingleResident => {
                let d = home.devices[0] as usize;
                base_breakdown[d].param_bytes += state.param_bytes;
                base_breakdown[d].opt_bytes += state.opt_bytes;
                base_breakdown[d].grad_bytes += state.grad_bytes;
            }
            StateLayout::ShardedFsdp => {
                let p_shard = state.param_bytes.div_ceil(k);
                let o_shard = state.opt_bytes.div_ceil(k);
                let g_shard = state.grad_bytes.div_ceil(k);
                for &dev in &home.devices {
                    let d = dev as usize;
                    base_breakdown[d].param_bytes += p_shard;
                    base_breakdown[d].opt_bytes += o_shard;
                    base_breakdown[d].grad_bytes += g_shard;
                }
            }
            StateLayout::ReplicatedDdp => {
                for &dev in &home.devices {
                    let d = dev as usize;
                    base_breakdown[d].param_bytes += state.param_bytes;
                    base_breakdown[d].opt_bytes += state.opt_bytes;
                    base_breakdown[d].grad_bytes += state.grad_bytes;
                }
            }
            StateLayout::CpuOffload => {
                let p_shard = state.param_bytes.div_ceil(k);
                let o_shard = state.opt_bytes.div_ceil(k);
                let g_shard = state.grad_bytes.div_ceil(k);
                for &dev in &home.devices {
                    let d = dev as usize;
                    base_breakdown[d].param_bytes += p_shard;
                    base_breakdown[d].opt_bytes += o_shard;
                    base_breakdown[d].grad_bytes += g_shard;
                }
            }
        }
    }

    // Add persistent bounded communication bucket (e.g., 256 MiB ring AllReduce bucket) on GPUs
    // whenever any state is sharded or replicated across >1 device.
    let has_collective_state = plan.state_homes.iter().any(|h| {
        matches!(h.layout, StateLayout::ShardedFsdp | StateLayout::ReplicatedDdp)
            && h.devices.len() > 1
    });
    if has_collective_state {
        for (d, dev) in hw.devices.iter().enumerate() {
            if dev.kind == DeviceKind::Gpu {
                base_breakdown[d].temp_workspace_bytes += hw.comm_bucket_bytes;
            }
        }
    }

    // 2. Map unit execution intervals (primary non-recompute pass) to track exact Value lifetimes.
    let num_units = graph.units.len();
    let mut unit_start = vec![f64::INFINITY; num_units];
    let mut unit_end = vec![0.0f64; num_units];
    let mut events_per_dev: Vec<Vec<MemoryEvent>> = vec![Vec::new(); num_devices];

    for op in ops {
        match &op.kind {
            OpKind::ExecUnit {
                unit_id,
                is_recompute,
            } => {
                let uid = *unit_id as usize;
                if !is_recompute {
                    unit_start[uid] = unit_start[uid].min(op.start_us);
                    unit_end[uid] = unit_end[uid].max(op.end_us);
                }
                let prof = graph.unit_profile(*unit_id);
                let ws = if use_p99 {
                    prof.workspace_p99_bytes.max(prof.workspace_bytes)
                } else {
                    prof.workspace_bytes
                } as i64;
                // Temporary working unsharded parameter buffer for FSDP/CPU-offloaded states.
                let working_param = if let Some(sid) = graph.units[uid].state_id {
                    let home = &plan.state_homes[sid as usize];
                    match home.layout {
                        StateLayout::ShardedFsdp | StateLayout::CpuOffload => {
                            graph.states[sid as usize].param_bytes as i64
                        }
                        _ => 0,
                    }
                } else {
                    0
                };
                if ws > 0 || working_param > 0 {
                    for &dev in &op.devices {
                        let evs = &mut events_per_dev[dev as usize];
                        evs.push(MemoryEvent {
                            time_us: op.start_us,
                            delta_act: 0,
                            delta_temp: ws,
                            delta_param_working: working_param,
                            delta_grad: 0,
                        });
                        evs.push(MemoryEvent {
                            time_us: op.end_us,
                            delta_act: 0,
                            delta_temp: -ws,
                            delta_param_working: -working_param,
                            delta_grad: 0,
                        });
                    }
                }
                // Recomputed saved context lives transiently from recompute start through consumer end.
                if *is_recompute {
                    let ctx_bytes = prof.saved_ctx_bytes as i64;
                    if ctx_bytes > 0 {
                        for &dev in &op.devices {
                            let evs = &mut events_per_dev[dev as usize];
                            evs.push(MemoryEvent {
                                time_us: op.start_us,
                                delta_act: ctx_bytes,
                                delta_temp: 0,
                                delta_param_working: 0,
                                delta_grad: 0,
                            });
                            evs.push(MemoryEvent {
                                time_us: op.end_us,
                                delta_act: -ctx_bytes,
                                delta_temp: 0,
                                delta_param_working: 0,
                                delta_grad: 0,
                            });
                        }
                    }
                }
            }
            OpKind::Comm {
                nbytes,
                src_devices,
                dst_devices,
                ..
            } => {
                // Active communication staging buffer lives during comm interval.
                let nb = *nbytes as i64;
                if nb > 0 {
                    for &dev in src_devices.iter().chain(dst_devices.iter()) {
                        let evs = &mut events_per_dev[dev as usize];
                        evs.push(MemoryEvent {
                            time_us: op.start_us,
                            delta_act: 0,
                            delta_temp: nb,
                            delta_param_working: 0,
                            delta_grad: 0,
                        });
                        evs.push(MemoryEvent {
                            time_us: op.end_us,
                            delta_act: 0,
                            delta_temp: -nb,
                            delta_param_working: 0,
                            delta_grad: 0,
                        });
                    }
                }
            }
        }
    }

    // 3. Value liveness intervals according to ValuePolicy (Keep, Recompute, HostOffload, PeerOffload).
    for val in &graph.values {
        if val.kind == ValueKind::State {
            continue;
        }
        let Some(prod_uid) = val.producer else {
            continue;
        };
        let t_birth = unit_start[prod_uid as usize];
        if !t_birth.is_finite() {
            continue;
        }
        let mut t_death = unit_end[prod_uid as usize];
        for &cid in &val.consumers {
            t_death = t_death.max(unit_end[cid as usize]);
        }
        let nb = if use_p99 {
            val.p99_nbytes.max(val.nbytes)
        } else {
            val.nbytes
        } as i64;
        if nb == 0 {
            continue;
        }
        let prod_dev = plan.primary_device(prod_uid);
        match plan.value_policies[val.id as usize] {
            ValuePolicy::Keep => {
                let evs = &mut events_per_dev[prod_dev as usize];
                evs.push(MemoryEvent {
                    time_us: t_birth,
                    delta_act: nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                evs.push(MemoryEvent {
                    time_us: t_death,
                    delta_act: -nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
            }
            ValuePolicy::Recompute => {
                // Only live during producer execution; regenerated transiently before backward.
                let t_prod_end = unit_end[prod_uid as usize];
                let evs = &mut events_per_dev[prod_dev as usize];
                evs.push(MemoryEvent {
                    time_us: t_birth,
                    delta_act: nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                evs.push(MemoryEvent {
                    time_us: t_prod_end,
                    delta_act: -nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
            }
            ValuePolicy::HostOffload { host_device } => {
                // Live on GPU during production & final consumption; stored on Host CPU in between.
                let t_prod_end = unit_end[prod_uid as usize];
                let first_cons_start = val
                    .consumers
                    .iter()
                    .map(|&c| unit_start[c as usize])
                    .fold(t_death, f64::min);
                let gpu_evs = &mut events_per_dev[prod_dev as usize];
                gpu_evs.push(MemoryEvent {
                    time_us: t_birth,
                    delta_act: nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                gpu_evs.push(MemoryEvent {
                    time_us: t_prod_end,
                    delta_act: -nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                gpu_evs.push(MemoryEvent {
                    time_us: first_cons_start,
                    delta_act: nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                gpu_evs.push(MemoryEvent {
                    time_us: t_death,
                    delta_act: -nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                let host_evs = &mut events_per_dev[host_device as usize];
                host_evs.push(MemoryEvent {
                    time_us: t_prod_end,
                    delta_act: nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                host_evs.push(MemoryEvent {
                    time_us: t_death,
                    delta_act: -nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
            }
            ValuePolicy::PeerOffload { peer_device } => {
                let t_prod_end = unit_end[prod_uid as usize];
                let first_cons_start = val
                    .consumers
                    .iter()
                    .map(|&c| unit_start[c as usize])
                    .fold(t_death, f64::min);
                let gpu_evs = &mut events_per_dev[prod_dev as usize];
                gpu_evs.push(MemoryEvent {
                    time_us: t_birth,
                    delta_act: nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                gpu_evs.push(MemoryEvent {
                    time_us: t_prod_end,
                    delta_act: -nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                gpu_evs.push(MemoryEvent {
                    time_us: first_cons_start,
                    delta_act: nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                gpu_evs.push(MemoryEvent {
                    time_us: t_death,
                    delta_act: -nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                let peer_evs = &mut events_per_dev[peer_device as usize];
                peer_evs.push(MemoryEvent {
                    time_us: t_prod_end,
                    delta_act: nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
                peer_evs.push(MemoryEvent {
                    time_us: t_death,
                    delta_act: -nb,
                    delta_temp: 0,
                    delta_param_working: 0,
                    delta_grad: 0,
                });
            }
        }
    }

    // 4. Sweep-line peak integration per device.
    let mut peak_totals = vec![0u64; num_devices];
    let mut peak_breakdowns = base_breakdown.clone();

    for d in 0..num_devices {
        let evs = &mut events_per_dev[d];
        // Sort by time; process allocations before deallocations at identical timestamps.
        evs.sort_by(|a, b| {
            a.time_us.total_cmp(&b.time_us).then_with(|| {
                let a_pos = (a.delta_act + a.delta_temp + a.delta_param_working + a.delta_grad) > 0;
                let b_pos = (b.delta_act + b.delta_temp + b.delta_param_working + b.delta_grad) > 0;
                b_pos.cmp(&a_pos)
            })
        });

        let mut cur_param = base_breakdown[d].param_bytes as i64;
        let mut cur_grad = base_breakdown[d].grad_bytes as i64;
        let cur_opt = base_breakdown[d].opt_bytes as i64;
        let mut cur_act = base_breakdown[d].activation_bytes as i64;
        let mut cur_temp = base_breakdown[d].temp_workspace_bytes as i64;

        let mut best_bd = base_breakdown[d];
        let mut best_tot = best_bd.total();

        for ev in evs.iter() {
            cur_param += ev.delta_param_working;
            cur_grad += ev.delta_grad;
            cur_act += ev.delta_act;
            cur_temp += ev.delta_temp;

            let bd = MemoryBreakdown {
                param_bytes: cur_param.max(0) as u64,
                grad_bytes: cur_grad.max(0) as u64,
                opt_bytes: cur_opt.max(0) as u64,
                activation_bytes: cur_act.max(0) as u64,
                temp_workspace_bytes: cur_temp.max(0) as u64,
            };
            let tot = bd.total();
            if tot > best_tot {
                best_tot = tot;
                best_bd = bd;
            }
        }
        peak_totals[d] = best_tot;
        peak_breakdowns[d] = best_bd;
    }

    (peak_totals, peak_breakdowns)
}
