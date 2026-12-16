// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Memory-lifecycle and resource-trade neighborhood moves (3 `MoveOperator`s).
//!
//! # Purpose and Design Rationale
//! Implements bottleneck-guided moves over persistent state residency `Pi` and intra-step
//! activation lifecycle `Gamma`:
//! 1. [`BottleneckMemoryMove`]: Escalates or relaxes activation lifecycles (`Keep`,
//!    `SelectiveRemat`, `Recompute`, `HostOffload`, `PeerOffload`) on the memory-peak GPU.
//! 2. [`ScheduleDrivenBoundaryOffloadMove`]: Applies `HostOffload` or `PeerOffload`
//!    specifically to pipeline stage boundary activations with the longest in-flight span.
//! 3. [`AcesoResourceTradeMove`]: Performs joint cross-dimensional memory-compute trade-offs
//!    (`FSDP2 ZeRO-3 <-> ZeRO-2`, `cpu_offload` toggle paired with activation `Keep`).
//!
//! # Public API Overview
//! - [`BottleneckMemoryMove`], [`ScheduleDrivenBoundaryOffloadMove`],
//!   [`AcesoResourceTradeMove`]: All implement [`crate::traits::MoveOperator`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::moves::memory_lifecycle::AcesoResourceTradeMove;
//! use execution_plan_core::traits::MoveOperator;
//!
//! assert_eq!(AcesoResourceTradeMove.name(), "aceso_resource_trade");
//! ```
//!
//! # References
//! - Liu et al., "Aceso: Efficient Parallel DNN Training through Iterative Bottleneck
//!   Alleviation," EuroSys 2024.
//! - Kim et al., "BPipe: Memory-Balanced Pipeline Parallelism for Training Large Language
//!   Models," ICML 2023.

use crate::ir::plan::{BottleneckKind, BottleneckReport, PlanState, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{TaskGraph, ValueKind};
use crate::traits::MoveOperator;

/// Adjusts activation lifecycles on the peak-memory GPU based on memory headroom.
#[derive(Debug, Default, Clone, Copy)]
pub struct BottleneckMemoryMove;

impl MoveOperator for BottleneckMemoryMove {
    fn name(&self) -> &'static str {
        "bottleneck_memory"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let peak_dev = bottleneck.memory_peak_device;
        let mut out = Vec::new();
        let target_vid = graph
            .values
            .iter()
            .enumerate()
            .filter(|(_, v)| v.kind == ValueKind::Transient && v.nbytes > 0 && v.producer.is_some())
            .filter(|(_, v)| {
                plan.unit_bindings[v.producer.unwrap() as usize]
                    .devices
                    .contains(&peak_dev)
            })
            .max_by_key(|(_, v)| v.nbytes)
            .map(|(i, _)| i);

        let Some(vid) = target_vid else {
            return out;
        };

        if bottleneck.kind == BottleneckKind::MemoryExceeded
            || bottleneck.memory_peak_bytes * 10 > bottleneck.memory_limit_bytes * 9
        {
            for lc in [
                ValueLifecycle::SelectiveRemat {
                    mode: "attn_only".to_string(),
                },
                ValueLifecycle::Recompute,
            ] {
                if plan.value_lifecycles[vid] != lc {
                    let mut c = plan.clone();
                    c.value_lifecycles[vid] = lc;
                    out.push(c);
                }
            }
            if let Some(host_dev) = topology.host_cpu_for_gpu(peak_dev) {
                let mut c = plan.clone();
                c.value_lifecycles[vid] = ValueLifecycle::HostOffload {
                    host_device: host_dev,
                };
                out.push(c);
            }
        } else {
            // Relax any recomputed or offloaded activation back to Keep to improve throughput.
            if let Some((r_vid, _)) = plan
                .value_lifecycles
                .iter()
                .enumerate()
                .find(|(_, lc)| !matches!(lc, ValueLifecycle::Keep))
            {
                let mut c = plan.clone();
                c.value_lifecycles[r_vid] = ValueLifecycle::Keep;
                out.push(c);
            }
        }
        out
    }
}

/// Offloads long-lived stage boundary activations via HostOffload or BPipe PeerOffload.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScheduleDrivenBoundaryOffloadMove;

impl MoveOperator for ScheduleDrivenBoundaryOffloadMove {
    fn name(&self) -> &'static str {
        "schedule_driven_boundary_offload"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        let peer_dev = bottleneck.lightest_device;
        for (vid, val) in graph.values.iter().enumerate() {
            let (Some(p), Some(&c)) = (val.producer, val.consumers.first()) else {
                continue;
            };
            if val.kind != ValueKind::Transient || val.nbytes == 0 {
                continue;
            }
            let p_dev = plan.unit_bindings[p as usize].devices[0];
            let c_dev = plan.unit_bindings[c as usize].devices[0];
            if p_dev != c_dev {
                if let Some(host_dev) = topology.host_cpu_for_gpu(p_dev) {
                    let mut h = plan.clone();
                    h.value_lifecycles[vid] = ValueLifecycle::HostOffload {
                        host_device: host_dev,
                    };
                    out.push(h);
                }
                if peer_dev != p_dev {
                    let mut peer = plan.clone();
                    peer.value_lifecycles[vid] = ValueLifecycle::PeerOffload {
                        peer_device: peer_dev,
                    };
                    out.push(peer);
                }
                break;
            }
        }
        out
    }
}

/// Cross-dimensional Aceso resource trade-off between state sharding/offload and remat.
#[derive(Debug, Default, Clone, Copy)]
pub struct AcesoResourceTradeMove;

impl MoveOperator for AcesoResourceTradeMove {
    fn name(&self) -> &'static str {
        "aceso_resource_trade"
    }

    fn propose(
        &self,
        _graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        // Trade 1: Flip FSDP2 ZeRO-3 <-> ZeRO-2 globally.
        if plan.state_residencies.iter().any(|s| s.is_sharded_collective()) {
            let mut flipped = plan.clone();
            for s in &mut flipped.state_residencies {
                if s.is_sharded_collective() {
                    s.reshard_after_forward = !s.reshard_after_forward;
                }
            }
            out.push(flipped);
            // Trade 1b: Flip deferred gradient ReduceScatter (`no_sync`) globally on sharded states.
            let mut flipped_sync = plan.clone();
            for s in &mut flipped_sync.state_residencies {
                if s.is_sharded_collective() {
                    s.defer_grad_sync = !s.defer_grad_sync;
                }
            }
            out.push(flipped_sync);
        }
        // Trade 2: Under memory pressure, offload largest persistent state to CPU and keep activations.
        if bottleneck.kind == BottleneckKind::MemoryExceeded && !plan.state_residencies.is_empty() {
            let mut c = plan.clone();
            if let Some(s) = c.state_residencies.iter_mut().find(|s| !s.cpu_offload) {
                s.cpu_offload = true;
                out.push(c);
            }
        }
        out
    }
}
