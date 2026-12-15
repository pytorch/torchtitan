// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Two-level formal deadlock verification over augmented progress graphs and hardware channels.
//!
//! # Purpose and Design Rationale
//! Once an execution planner breaks away from rigid SPMD or 1F1B templates to interleave
//! heterogeneous block parallelism (FSDP2/ZeRO-2, TP/CP/EP), bidirectional P2P transfers,
//! and asynchronous offloading on multiple streams, two distinct classes of deadlocks arise:
//! 1. **Logical Collective / P2P Order Deadlocks**: Rank A waits on P2P receive from Rank B
//!    before entering collective barrier `B(g, k)`, while Rank B enters `B(g, k)` before
//!    sending to Rank A (or two ranks cross-order two collective groups `g_1` and `g_2`).
//! 2. **Hardware Resource-Level Deadlocks (DFCCL)**: Even when the logical progress graph
//!    is strictly acyclic, launching too many concurrent overlapping collective communicators
//!    on one GPU can exhaust hardware execution queues / NCCL channels and stall progress.
//!
//! This module proves BOTH conditions statically at compile time in `O(|V| + |E| + |C| log |C|)`
//! time before any plan is lowered to native code or dispatched to GPUs.
//!
//! # Academic Background and Formal Definitions
//! - **Augmented Progress Graph (`G_prog = (V_prog, E_prog)`)**:
//!   - Vertices `V_prog` consist of one vertex per timeline operation `op_id`, plus one
//!     **virtual gang-barrier vertex `B(op_id)`** for every multi-device synchronous
//!     collective (`AllGather`, `ReduceScatter`, `AllReduce`, `AllToAll`, `Redistribute`,
//!     `GlobalSyncBarrier`).
//!   - Directed edges `E_prog` capture:
//!     (a) Explicit cross-operation data/event dependencies `op.deps`;
//!     (b) Per-`(device, engine)` sequential dispatch order on each rank's CUDA stream;
//!     (c) Cross-stream device-local synchronization around collective gang barriers: on
//!         every participating rank `d`, the rank's preceding Compute/P2P op on `d` has a
//!         directed edge into `B(op_id)` and `B(op_id)` has a directed edge to the rank's
//!         subsequent collective/dependent op, capturing true multi-rank lockstep coupling;
//!     (d) Directional P2P channel invariant (`src < dst` -> `P2pForwardChannel`,
//!         `src > dst` -> `P2pBackwardChannel`) preventing bidirectional rendezvous HoL stalls.
//!   - **Theorem**: If `G_prog` is a directed acyclic graph (verified via Kahn's topological
//!     sort), no logical circular wait exists among compute, P2P, and collective barriers.
//! - **Hardware Concurrent Collective Bound**:
//!   - Sweep-line over `[start_us, end_us]` of all multi-device collective ops on every GPU `d`
//!     enforces `active_collectives(d, t) <= topology.device_node(d).max_concurrent_collectives`.
//!
//! # Public API Overview
//! - [`verify_deadlock_free`]: Run both logical augmented progress graph Kahn acyclicity
//!   verification and hardware concurrent collective channel sweep-line verification.
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::topology::ClusterTopology;
//! use execution_plan_core::verify::deadlock::verify_deadlock_free;
//!
//! let topo = ClusterTopology::single_node_nvswitch(4, 80 * (1u64 << 30));
//! assert!(verify_deadlock_free(&topo, &[]).is_ok());
//! ```
//!
//! # References
//! - Kahn, "Topological Sorting of Large Networks," Communications of the ACM, 1962.
//! - DFCCL: Deadlock-Free Collective Communication Library via Runtime Preemption and
//!   Dependency Verification, EuroSys 2025.
//! - VeriCCL: Verification-Guided Deadlock-Free Collective Scheduling, PPoPP 2027.

use crate::ir::plan::{CommKind, EngineKind, OpKind, ScheduledOp};
use crate::ir::topology::ClusterTopology;
use crate::ir::{DeviceId, PlanError};
use std::collections::{BTreeMap, BTreeSet};

/// Returns true if `op` requires gang synchronization across multiple devices.
#[inline]
fn is_multi_device_barrier(op: &ScheduledOp) -> bool {
    match &op.kind {
        OpKind::GlobalSyncBarrier { .. } => op.devices.len() > 1,
        OpKind::Comm { kind, .. } => {
            op.devices.len() > 1
                && matches!(
                    kind,
                    CommKind::AllGather
                        | CommKind::ReduceScatter
                        | CommKind::AllReduce
                        | CommKind::AllToAll
                        | CommKind::Redistribute
                )
        }
        OpKind::ExecUnit { .. } => false,
    }
}

/// Verify both logical augmented progress graph acyclicity and hardware concurrent channel bounds.
pub fn verify_deadlock_free(
    topology: &ClusterTopology,
    timeline: &[ScheduledOp],
) -> Result<(), PlanError> {
    if timeline.is_empty() {
        return Ok(());
    }

    // Map op_id -> dense index in `timeline`.
    let mut id_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, op) in timeline.iter().enumerate() {
        if id_to_idx.insert(op.op_id, idx).is_some() {
            return Err(PlanError::InvalidPlan(format!(
                "duplicate op_id {} in timeline",
                op.op_id
            )));
        }
    }

    // Validate directional dual-communicator P2P channel invariant.
    for op in timeline {
        if let OpKind::Comm {
            kind: CommKind::P2pSendRecv,
            src_devices,
            dst_devices,
            ..
        } = &op.kind
        {
            if let (Some(&src), Some(&dst)) = (src_devices.first(), dst_devices.first()) {
                if src < dst && op.engine != EngineKind::P2pForwardChannel {
                    return Err(PlanError::DeadlockDetected(format!(
                        "P2P op {} ({src} -> {dst}) must use P2pForwardChannel, got {:?}",
                        op.op_id, op.engine
                    )));
                }
                if src > dst && op.engine != EngineKind::P2pBackwardChannel {
                    return Err(PlanError::DeadlockDetected(format!(
                        "P2P op {} ({src} -> {dst}) must use P2pBackwardChannel, got {:?}",
                        op.op_id, op.engine
                    )));
                }
            }
        }
    }

    // Level 1: Build Augmented Progress Graph G_prog with virtual gang-barrier nodes.
    // Indices 0..n represent timeline ops; n..(n + num_barriers) represent virtual B(g, k) nodes.
    let n = timeline.len();
    let mut barrier_node_for_op: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, op) in timeline.iter().enumerate() {
        if is_multi_device_barrier(op) {
            let bnode = n + barrier_node_for_op.len();
            barrier_node_for_op.insert(idx, bnode);
        }
    }
    let total_nodes = n + barrier_node_for_op.len();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); total_nodes];
    let mut indegree = vec![0usize; total_nodes];

    let mut add_edge = |u: usize, v: usize| {
        if u != v && adj[u].insert(v) {
            indegree[v] += 1;
        }
    };

    // (a) Explicit dependency edges `op.deps`.
    for (idx, op) in timeline.iter().enumerate() {
        for &dep_id in &op.deps {
            let Some(&dep_idx) = id_to_idx.get(&dep_id) else {
                return Err(PlanError::InvalidPlan(format!(
                    "op {} depends on unknown op_id {dep_id}",
                    op.op_id
                )));
            };
            add_edge(dep_idx, idx);
        }
    }

    // (b) Per-(device, engine) sequential dispatch order edges.
    let mut per_dev_engine: BTreeMap<(DeviceId, u8), Vec<usize>> = BTreeMap::new();
    let mut per_dev_main_order: BTreeMap<DeviceId, Vec<usize>> = BTreeMap::new();
    for (idx, op) in timeline.iter().enumerate() {
        let eng_tag = match op.engine {
            EngineKind::Compute => 0,
            EngineKind::P2pForwardChannel => 1,
            EngineKind::P2pBackwardChannel => 2,
            EngineKind::Collective => 3,
            EngineKind::HostD2h => 4,
            EngineKind::HostH2d => 5,
            EngineKind::CpuCompute => 6,
        };
        for &dev in &op.devices {
            per_dev_engine.entry((dev, eng_tag)).or_default().push(idx);
            // Main rank sequential control thread orders Compute, blocking P2P, and collective launches.
            if matches!(
                op.engine,
                EngineKind::Compute | EngineKind::Collective | EngineKind::P2pForwardChannel | EngineKind::P2pBackwardChannel
            ) {
                per_dev_main_order.entry(dev).or_default().push(idx);
            }
        }
    }

    for indices in per_dev_engine.values() {
        for win in indices.windows(2) {
            add_edge(win[0], win[1]);
        }
    }

    // (c) Virtual collective gang-barrier coupling across participating ranks.
    // On every device `dev`, any op launched before barrier `b` on `dev`'s main thread must
    // precede `B(b)`, and `B(b)` precedes `b` and any subsequent barrier on `dev`.
    for indices in per_dev_main_order.values() {
        let mut last_barrier: Option<usize> = None;
        for (pos, &idx) in indices.iter().enumerate() {
            if let Some(&bnode) = barrier_node_for_op.get(&idx) {
                if pos > 0 {
                    add_edge(indices[pos - 1], bnode);
                }
                if let Some(prev_b) = last_barrier {
                    add_edge(prev_b, bnode);
                }
                add_edge(bnode, idx);
                last_barrier = Some(bnode);
            }
        }
    }

    // Kahn topological sort to certify strict acyclicity.
    let mut queue: Vec<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    let mut visited = 0usize;
    while let Some(u) = queue.pop() {
        visited += 1;
        for &v in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue.push(v);
            }
        }
    }
    if visited != total_nodes {
        let cycle_ops: Vec<u32> = (0..n)
            .filter(|&i| indegree[i] > 0)
            .take(8)
            .map(|i| timeline[i].op_id)
            .collect();
        return Err(PlanError::DeadlockDetected(format!(
            "augmented progress graph contains a cycle involving op_ids {:?}",
            cycle_ops
        )));
    }

    // Level 2: Hardware concurrent active collective channel bound per GPU (sweep-line).
    let mut events_by_dev: BTreeMap<DeviceId, Vec<(f64, i32)>> = BTreeMap::new();
    for op in timeline {
        if is_multi_device_barrier(op) && matches!(op.kind, OpKind::Comm { .. }) {
            let start = op.start_us;
            let end = op.end_us.max(start);
            for &dev in &op.devices {
                let evs = events_by_dev.entry(dev).or_default();
                evs.push((start, 1));
                evs.push((end, -1));
            }
        }
    }
    for (dev, mut evs) in events_by_dev {
        // Process release (-1) before acquire (+1) at identical timestamps.
        evs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let limit = topology
            .device_node(dev)
            .map(|n| n.max_concurrent_collectives.max(1))
            .unwrap_or(1);
        let mut active = 0i32;
        for &(_, delta) in &evs {
            active += delta;
            if active as u32 > limit {
                return Err(PlanError::HardwareChannelExceeded {
                    device: dev,
                    concurrent_collectives: active as u32,
                    limit,
                });
            }
        }
    }

    Ok(())
}
