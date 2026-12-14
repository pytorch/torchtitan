// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Bottleneck-driven memory & state residency move operator.
//!
//! When peak memory is exceeded (or tight), trades compute/PCIe/NVLink bandwidth for HBM on
//! `memory_peak_device` via ValuePolicy toggles (Keep -> PeerOffload / HostOffload / Recompute)
//! and StateHome toggles (SingleResident / ReplicatedDdp <-> ShardedFsdp / CpuOffload).
//! When memory has ample headroom, reverses Recompute/Offload back to Keep to recover throughput.

use crate::ir::{HardwareProfile, TaskGraph, ValueKind};
use crate::plan::{BottleneckKind, BottleneckReport, PlanState, StateLayout, ValuePolicy};
use crate::traits::MoveOperator;

pub struct BottleneckMemoryMove;

impl MoveOperator for BottleneckMemoryMove {
    fn name(&self) -> &'static str {
        "bottleneck_memory"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        let peak_dev = bottleneck.memory_peak_device;
        let gpus = hw.gpu_devices();
        let node_id = hw.devices[peak_dev as usize].node_id;
        let host_cpu = hw.host_cpu_for_node(node_id);

        let peak_ratio = (bottleneck.memory_peak_bytes as f64)
            / (bottleneck.memory_limit_bytes.max(1) as f64);

        if bottleneck.kind == BottleneckKind::MemoryExceeded || peak_ratio > 0.88 {
            // Find largest Kept AutogradCtx values living on `peak_dev`.
            let mut kept_on_peak: Vec<(usize, u64)> = graph
                .values
                .iter()
                .enumerate()
                .filter(|(vid, v)| {
                    v.kind == ValueKind::AutogradCtx
                        && v.nbytes > 0
                        && plan.value_policies[*vid] == ValuePolicy::Keep
                        && v.producer
                            .map(|p| plan.primary_device(p) == peak_dev)
                            .unwrap_or(false)
                })
                .map(|(vid, v)| (vid, v.nbytes))
                .collect();
            kept_on_peak.sort_by(|a, b| b.1.cmp(&a.1));

            let batch_k = (kept_on_peak.len() / 4).clamp(1, 8);

            // 1. NVLink Peer-GPU Offload to lightest same-node GPU.
            if bottleneck.lightest_device != peak_dev
                && hw.same_node(peak_dev, bottleneck.lightest_device)
                && !kept_on_peak.is_empty()
            {
                let mut next = plan.clone();
                for &(vid, _) in kept_on_peak.iter().take(batch_k) {
                    next.value_policies[vid] = ValuePolicy::PeerOffload {
                        peer_device: bottleneck.lightest_device,
                    };
                }
                out.push(next);
            }

            // 2. PCIe Host CPU Offload.
            if let Some(cpu) = host_cpu {
                if !kept_on_peak.is_empty() {
                    let mut next = plan.clone();
                    for &(vid, _) in kept_on_peak.iter().take(batch_k) {
                        next.value_policies[vid] = ValuePolicy::HostOffload { host_device: cpu };
                    }
                    out.push(next);
                }
            }

            // 3. Selective Recompute.
            if !kept_on_peak.is_empty() {
                let mut next = plan.clone();
                for &(vid, _) in kept_on_peak.iter().take(batch_k) {
                    next.value_policies[vid] = ValuePolicy::Recompute;
                }
                out.push(next);
            }

            // 4. Shard largest SingleResident/Replicated State on `peak_dev` via FSDP across all GPUs.
            if gpus.len() > 1 {
                if let Some((sid, _)) = graph
                    .states
                    .iter()
                    .enumerate()
                    .filter(|(sid, s)| {
                        s.can_shard_fsdp
                            && plan.state_homes[*sid].layout != StateLayout::ShardedFsdp
                            && plan.state_homes[*sid].devices.contains(&peak_dev)
                    })
                    .max_by_key(|(_, s)| s.param_bytes + s.opt_bytes)
                {
                    let mut next = plan.clone();
                    next.state_homes[sid].layout = StateLayout::ShardedFsdp;
                    next.state_homes[sid].devices = gpus.clone();
                    out.push(next);
                }
            }
        } else if peak_ratio < 0.72 {
            // Ample HBM headroom: promote Recompute/Offload values back to Keep to gain speed.
            let mut offloaded: Vec<(usize, u64)> = graph
                .values
                .iter()
                .enumerate()
                .filter(|(vid, v)| {
                    v.kind == ValueKind::AutogradCtx
                        && plan.value_policies[*vid] != ValuePolicy::Keep
                })
                .map(|(vid, v)| (vid, v.nbytes))
                .collect();
            offloaded.sort_by(|a, b| a.1.cmp(&b.1)); // Restore smallest-cost ones first.
            if !offloaded.is_empty() {
                let batch_k = (offloaded.len() / 4).clamp(1, 8);
                let mut next = plan.clone();
                for &(vid, _) in offloaded.iter().take(batch_k) {
                    next.value_policies[vid] = ValuePolicy::Keep;
                }
                out.push(next);
            }
        }

        out
    }
}
