// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Exact cost-per-byte water-filling memory repair solver implementing `SubproblemSolver`.
//!
//! Whenever `memory_peak_device` exceeds HBM capacity (or peak ratio > 0.92), enumerates all
//! candidate memory-reduction actions on `memory_peak_device`:
//! - `PeerOffload` to a same-node surplus GPU via NVLink,
//! - `HostOffload` to the node-local CPU via PCIe,
//! - `Recompute` of `AutogradCtx` values,
//! - `ShardedFsdp` on `SingleResident` / `ReplicatedDdp` states,
//! ranks them by exact `latency_overhead_us / bytes_freed` (lowest latency cost per byte freed
//! first), and applies the minimum prefix whose cumulative `bytes_freed` eliminates the HBM deficit.

use crate::eval::evaluate_tier1;
use crate::ir::{DeviceId, DeviceKind, ExecUnitKind, HardwareProfile, TaskGraph, ValueKind};
use crate::plan::{BottleneckKind, BottleneckReport, OpKind, PlanState, StateLayout, ValuePolicy};
use crate::traits::SubproblemSolver;
use crate::verify::verify_static_constraints;
use std::time::{Duration, Instant};

pub struct WaterfillMemorySolver;

#[derive(Debug, Clone)]
enum ActionKind {
    PeerOffload {
        vid: usize,
        peer_device: DeviceId,
    },
    HostOffload {
        vid: usize,
        host_device: DeviceId,
    },
    Recompute {
        vid: usize,
    },
    ShardFsdp {
        sid: usize,
        devices: Vec<DeviceId>,
        shard_bytes_per_new_gpu: u64,
    },
}

#[derive(Debug, Clone)]
struct CandidateAction {
    kind: ActionKind,
    bytes_freed: u64,
    cost_per_byte: f64,
    tie_id: usize,
}

/// Repair all overloaded GPUs simultaneously via continuous per-microbatch water-filling.
///
/// Supports two Pareto modes:
/// - `allow_host_offload = false`: pure minimum selective recomputation across every overloaded GPU.
/// - `allow_host_offload = true`: hybrid PCIe-overlap-bounded `HostOffload` (zero-stall DMA window)
///   combined with minimum selective `Recompute` for the exact remaining HBM deficit.
fn multi_device_waterfill(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    base_peaks: &[u64],
    allow_host_offload: bool,
    suffix: &str,
) -> Option<(PlanState, f64, bool)> {
    let gpus = hw.gpu_devices();
    let overloaded: Vec<(DeviceId, u64)> = gpus
        .iter()
        .copied()
        .filter_map(|g| {
            let limit = hw.devices[g as usize].usable_mem_bytes();
            let target = ((limit as f64) * 0.94) as u64;
            let peak = base_peaks[g as usize];
            if peak > target {
                Some((g, peak - target))
            } else {
                None
            }
        })
        .collect();
    if overloaded.is_empty() {
        return None;
    }

    let mut host_surplus: Vec<u64> = hw
        .devices
        .iter()
        .enumerate()
        .map(|(d, spec)| {
            if spec.kind == DeviceKind::Cpu {
                let soft = ((spec.usable_mem_bytes() as f64) * 0.92) as u64;
                soft.saturating_sub(base_peaks[d])
            } else {
                0
            }
        })
        .collect();

    let mut next = plan.clone();
    next.seed_name = format!("{}+{}", plan.seed_name, suffix);
    let mut changed = false;

    // Group Keep AutogradCtx values by (device, microbatch).
    let num_mbs = (graph.num_microbatches as usize).max(1);
    for (dev, deficit) in overloaded {
        let node_id = hw.devices[dev as usize].node_id;
        let host_cpu = if allow_host_offload {
            hw.host_cpu_for_node(node_id)
        } else {
            None
        };

        // Compute per-microbatch forward compute time on `dev` to bound zero-stall PCIe overlap.
        let mut mb_fwd_us = vec![0.0f64; num_mbs];
        let mut mb_ctx: Vec<Vec<(u32, usize, u64, f64)>> = vec![Vec::new(); num_mbs];
        for u in &graph.units {
            if u.kind == ExecUnitKind::Forward && plan.primary_device(u.id) == dev {
                let mb = (u.microbatch as usize).min(num_mbs - 1);
                mb_fwd_us[mb] +=
                    graph.unit_profile(u.id).gpu_latency.center_us * hw.contention.compute_scale;
            }
        }
        for (vid, val) in graph.values.iter().enumerate() {
            if val.kind != ValueKind::AutogradCtx || plan.value_policies[vid] != ValuePolicy::Keep {
                continue;
            }
            let Some(prod_uid) = val.producer else {
                continue;
            };
            if plan.primary_device(prod_uid) != dev {
                continue;
            }
            let prod_u = &graph.units[prod_uid as usize];
            if prod_u.layer_id == 0 || prod_u.layer_id + 1 >= graph.num_layers {
                continue;
            }
            let bytes = val.p99_nbytes.max(val.nbytes);
            if bytes == 0 {
                continue;
            }
            let mb = (prod_u.microbatch as usize).min(num_mbs - 1);
            let recomp_us = graph.unit_profile(prod_uid).gpu_latency.center_us
                * hw.contention.compute_scale;
            let cost_per_byte = recomp_us / (bytes as f64);
            mb_ctx[mb].push((prod_u.layer_id, vid, bytes, cost_per_byte));
        }

        // Repair each microbatch on `dev` symmetrically so every wave stays strictly <= target.
        for mb in 0..num_mbs {
            let items = &mut mb_ctx[mb];
            if items.is_empty() {
                continue;
            }
            // Sort by layer_id first for evenly strided HostOffload selection.
            items.sort_by_key(|x| (x.0, x.1));
            let mut remaining = deficit;
            let mut used = vec![false; items.len()];

            if let Some(cpu) = host_cpu {
                // Zero-stall PCIe D2H window hidden behind this microbatch's forward compute.
                let pcie_eff_bytes_per_us =
                    (hw.pcie_d2h.bandwidth_gb_s * 1e3) / hw.contention.pcie_multi_gpu_contention.max(1.0);
                let pcie_budget = ((mb_fwd_us[mb] * pcie_eff_bytes_per_us) * 0.65) as u64;
                let offload_target = remaining.min(pcie_budget).min(host_surplus[cpu as usize]);
                if offload_target > 0 {
                    // Pick evenly strided layers so D2H/H2D spreads smoothly across compute.
                    let avg_b = (items.iter().map(|x| x.2).sum::<u64>() / (items.len() as u64)).max(1);
                    let want = ((offload_target + avg_b - 1) / avg_b).max(1) as usize;
                    let stride = (items.len() / want.min(items.len())).max(1);
                    let mut offloaded_b = 0u64;
                    let mut idx = 0usize;
                    while idx < items.len() && offloaded_b < offload_target {
                        let (_, vid, b, _) = items[idx];
                        if host_surplus[cpu as usize] >= b {
                            next.value_policies[vid] = ValuePolicy::HostOffload { host_device: cpu };
                            host_surplus[cpu as usize] = host_surplus[cpu as usize].saturating_sub(b);
                            offloaded_b = offloaded_b.saturating_add(b);
                            remaining = remaining.saturating_sub(b);
                            used[idx] = true;
                            changed = true;
                        }
                        idx += stride;
                    }
                }
            }

            if remaining > 0 {
                // Fill the exact remaining HBM deficit with lowest recompute-cost-per-byte layers.
                let mut rem_indices: Vec<usize> =
                    (0..items.len()).filter(|&i| !used[i]).collect();
                rem_indices.sort_by(|&a, &b| {
                    items[a]
                        .3
                        .total_cmp(&items[b].3)
                        .then_with(|| items[b].2.cmp(&items[a].2))
                        .then_with(|| items[a].0.cmp(&items[b].0))
                });
                for i in rem_indices {
                    if remaining == 0 {
                        break;
                    }
                    let (_, vid, b, _) = items[i];
                    next.value_policies[vid] = ValuePolicy::Recompute;
                    remaining = remaining.saturating_sub(b);
                    changed = true;
                }
            }
        }
    }

    if !changed || verify_static_constraints(graph, hw, &next).is_err() {
        return None;
    }
    let (m, _) = evaluate_tier1(graph, hw, &next).ok()?;
    Some((next, m.expected_step_us, m.feasible))
}

impl SubproblemSolver for WaterfillMemorySolver {
    fn name(&self) -> &'static str {
        "waterfill_memory"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
        time_budget_ms: u64,
    ) -> Option<PlanState> {
        if graph.units.is_empty() || hw.devices.is_empty() {
            return None;
        }
        let reported_ratio = (bottleneck.memory_peak_bytes as f64)
            / (bottleneck.memory_limit_bytes.max(1) as f64);
        if bottleneck.kind != BottleneckKind::MemoryExceeded && reported_ratio <= 0.92 {
            return None;
        }

        let start = Instant::now();
        let budget = Duration::from_millis(time_budget_ms.max(1));

        let (base_metrics, base_timeline) = evaluate_tier1(graph, hw, plan).ok()?;

        // Fast multi-device continuous water-filling for symmetric/multi-GPU OOM plans (e.g. FSDP2):
        // compares pure minimum selective recompute vs hybrid PCIe-overlap HostOffload + Recompute.
        let mut fast_best: Option<(PlanState, f64)> = None;
        for (allow_ho, tag) in [(false, "wf_recomp"), (true, "wf_hybrid")] {
            if let Some((cand, step_us, feas)) = multi_device_waterfill(
                graph,
                hw,
                plan,
                &base_metrics.per_device_p99_peak_bytes,
                allow_ho,
                tag,
            ) {
                if feas && fast_best.as_ref().map(|b| step_us < b.1).unwrap_or(true) {
                    fast_best = Some((cand, step_us));
                }
            }
        }
        if let Some((best, _)) = fast_best {
            return Some(best);
        }
        let peak_dev = base_metrics.bottleneck.memory_peak_device;
        if (peak_dev as usize) >= hw.devices.len()
            || hw.devices[peak_dev as usize].kind != DeviceKind::Gpu
        {
            return None;
        }

        let peak_bytes = base_metrics.bottleneck.memory_peak_bytes;
        let limit_bytes = base_metrics.bottleneck.memory_limit_bytes.max(1);
        let peak_ratio = (peak_bytes as f64) / (limit_bytes as f64);
        if base_metrics.feasible && peak_ratio <= 0.92 {
            return None;
        }

        let target_bytes = if !base_metrics.feasible {
            ((limit_bytes as f64) * 0.97) as u64
        } else {
            ((limit_bytes as f64) * 0.90) as u64
        };
        let initial_deficit = peak_bytes.saturating_sub(target_bytes);
        if initial_deficit == 0 {
            return None;
        }

        // Compute remaining headroom on every device (with 5% safety buffer) so water-filling
        // never creates a secondary OOM on a peer GPU or host CPU.
        let mut device_surplus: Vec<u64> = hw
            .devices
            .iter()
            .enumerate()
            .map(|(d, spec)| {
                let soft_limit = ((spec.usable_mem_bytes() as f64) * 0.95) as u64;
                soft_limit.saturating_sub(base_metrics.per_device_p99_peak_bytes[d])
            })
            .collect();

        // Extract unit start/end times from the Tier-1 timeline to verify value lifetime spans.
        let num_units = graph.units.len();
        let mut unit_start = vec![f64::INFINITY; num_units];
        let mut unit_end = vec![0.0f64; num_units];
        for op in &base_timeline {
            if let OpKind::ExecUnit {
                unit_id,
                is_recompute: false,
            } = op.kind
            {
                let u = unit_id as usize;
                unit_start[u] = unit_start[u].min(op.start_us);
                unit_end[u] = unit_end[u].max(op.end_us);
            }
        }

        let peak_node = hw.devices[peak_dev as usize].node_id;
        let gpus = hw.gpu_devices();
        let same_node_peers: Vec<DeviceId> = if hw.allow_peer_offload {
            gpus.iter()
                .copied()
                .filter(|&g| g != peak_dev && hw.same_node(peak_dev, g) && device_surplus[g as usize] > 0)
                .collect()
        } else {
            Vec::new()
        };
        let host_cpu = hw.host_cpu_for_node(peak_node);

        let mut actions: Vec<CandidateAction> = Vec::new();
        let mut tie_seq = 0usize;

        // 1. Enumerate ValuePolicy actions (`PeerOffload`, `HostOffload`, `Recompute`) on `peak_dev`.
        for (vid, val) in graph.values.iter().enumerate() {
            if val.kind == ValueKind::State || plan.value_policies[vid] != ValuePolicy::Keep {
                continue;
            }
            let Some(prod_uid) = val.producer else {
                continue;
            };
            if plan.primary_device(prod_uid) != peak_dev {
                continue;
            }
            let bytes_freed = val.p99_nbytes.max(val.nbytes);
            if bytes_freed == 0 {
                continue;
            }

            // Skip short-lived transient activations consumed immediately after production.
            if val.kind == ValueKind::Transient {
                let prod_end = unit_end[prod_uid as usize];
                let first_cons_start = val
                    .consumers
                    .iter()
                    .map(|&c| unit_start[c as usize])
                    .fold(f64::INFINITY, f64::min);
                if !first_cons_start.is_finite() || first_cons_start <= prod_end + 1.0 {
                    continue;
                }
            }

            // 1a. PeerOffload to each same-node surplus GPU.
            for &peer in &same_node_peers {
                if device_surplus[peer as usize] < bytes_freed {
                    continue;
                }
                let overhead_us = hw.p2p_link(peak_dev, peer).transfer_us(val.nbytes)
                    + hw.p2p_link(peer, peak_dev).transfer_us(val.nbytes);
                actions.push(CandidateAction {
                    kind: ActionKind::PeerOffload {
                        vid,
                        peer_device: peer,
                    },
                    bytes_freed,
                    cost_per_byte: overhead_us / (bytes_freed as f64),
                    tie_id: tie_seq,
                });
                tie_seq += 1;
            }

            // 1b. HostOffload to node-local CPU.
            if let Some(cpu) = host_cpu {
                if device_surplus[cpu as usize] >= bytes_freed {
                    let overhead_us = hw.pcie_d2h.transfer_us(val.nbytes)
                        + hw.pcie_h2d.transfer_us(val.nbytes);
                    actions.push(CandidateAction {
                        kind: ActionKind::HostOffload {
                            vid,
                            host_device: cpu,
                        },
                        bytes_freed,
                        cost_per_byte: overhead_us / (bytes_freed as f64),
                        tie_id: tie_seq,
                    });
                    tie_seq += 1;
                }
            }

            // 1c. Recompute of AutogradCtx.
            if val.kind == ValueKind::AutogradCtx {
                let bwd_consumers = val
                    .consumers
                    .iter()
                    .filter(|&&c| {
                        matches!(
                            graph.units[c as usize].kind,
                            ExecUnitKind::BackwardInput
                                | ExecUnitKind::BackwardWeight
                                | ExecUnitKind::BackwardCombined
                        )
                    })
                    .count()
                    .max(1);
                let overhead_us = (bwd_consumers as f64)
                    * graph.unit_profile(prod_uid).gpu_latency.center_us
                    * hw.contention.compute_scale;
                actions.push(CandidateAction {
                    kind: ActionKind::Recompute { vid },
                    bytes_freed,
                    cost_per_byte: overhead_us / (bytes_freed as f64),
                    tie_id: tie_seq,
                });
                tie_seq += 1;
            }
        }

        // 2. Enumerate `ShardedFsdp` actions on `SingleResident` / `ReplicatedDdp` states on `peak_dev`.
        if gpus.len() > 1 {
            let k = gpus.len() as u64;
            let link = hw.collective_link(&gpus);
            for (sid, state) in graph.states.iter().enumerate() {
                let home = &plan.state_homes[sid];
                if !state.can_shard_fsdp
                    || !home.devices.contains(&peak_dev)
                    || !matches!(
                        home.layout,
                        StateLayout::SingleResident | StateLayout::ReplicatedDdp
                    )
                {
                    continue;
                }
                let cur_bytes = state
                    .param_bytes
                    .saturating_add(state.grad_bytes)
                    .saturating_add(state.opt_bytes);
                let new_static = state
                    .param_bytes
                    .div_ceil(k)
                    .saturating_add(state.grad_bytes.div_ceil(k))
                    .saturating_add(state.opt_bytes.div_ceil(k));
                // Account for the transient unsharded working parameter buffer materialized during compute.
                let bytes_freed = cur_bytes.saturating_sub(new_static.saturating_add(state.param_bytes));
                if bytes_freed == 0 {
                    continue;
                }

                let num_ag_units = graph
                    .units
                    .iter()
                    .filter(|u| {
                        u.state_id == Some(sid as u32)
                            && matches!(
                                u.kind,
                                ExecUnitKind::Forward
                                    | ExecUnitKind::BackwardInput
                                    | ExecUnitKind::BackwardCombined
                            )
                    })
                    .count()
                    .max(1);
                let ag_bytes =
                    ((state.param_bytes as f64) * ((k - 1) as f64) / (k as f64)) as u64;
                let overhead_us = (num_ag_units as f64) * link.transfer_us(ag_bytes);

                actions.push(CandidateAction {
                    kind: ActionKind::ShardFsdp {
                        sid,
                        devices: gpus.clone(),
                        shard_bytes_per_new_gpu: new_static,
                    },
                    bytes_freed,
                    cost_per_byte: overhead_us / (bytes_freed as f64),
                    tie_id: tie_seq,
                });
                tie_seq += 1;
            }
        }

        if actions.is_empty() {
            return None;
        }

        // Rank by exact latency_overhead_us / bytes_freed ascending (lowest cost per GiB freed first).
        actions.sort_by(|a, b| {
            a.cost_per_byte
                .total_cmp(&b.cost_per_byte)
                .then_with(|| b.bytes_freed.cmp(&a.bytes_freed))
                .then_with(|| a.tie_id.cmp(&b.tie_id))
        });

        let mut next = plan.clone();
        let mut used_value = vec![false; graph.values.len()];
        let mut used_state = vec![false; graph.states.len()];
        let mut cursor = 0usize;
        let mut remaining_deficit = initial_deficit;

        // Apply the minimum prefix eliminating the HBM deficit, with iterative Tier-1 verification
        // in case some values' lifetimes do not overlap the exact peak timestamp.
        let mut best_plan: Option<PlanState> = None;
        let mut best_peak_ratio = peak_ratio;
        let mut best_feasible = base_metrics.feasible;

        for _round in 0..6 {
            let mut freed_this_round = 0u64;
            let mut applied_any = false;

            while cursor < actions.len() && freed_this_round < remaining_deficit {
                let act = &actions[cursor];
                cursor += 1;
                match &act.kind {
                    ActionKind::PeerOffload { vid, peer_device } => {
                        if used_value[*vid] || device_surplus[*peer_device as usize] < act.bytes_freed
                        {
                            continue;
                        }
                        next.value_policies[*vid] = ValuePolicy::PeerOffload {
                            peer_device: *peer_device,
                        };
                        device_surplus[*peer_device as usize] =
                            device_surplus[*peer_device as usize].saturating_sub(act.bytes_freed);
                        used_value[*vid] = true;
                        freed_this_round = freed_this_round.saturating_add(act.bytes_freed);
                        applied_any = true;
                    }
                    ActionKind::HostOffload { vid, host_device } => {
                        if used_value[*vid] || device_surplus[*host_device as usize] < act.bytes_freed
                        {
                            continue;
                        }
                        next.value_policies[*vid] = ValuePolicy::HostOffload {
                            host_device: *host_device,
                        };
                        device_surplus[*host_device as usize] =
                            device_surplus[*host_device as usize].saturating_sub(act.bytes_freed);
                        used_value[*vid] = true;
                        freed_this_round = freed_this_round.saturating_add(act.bytes_freed);
                        applied_any = true;
                    }
                    ActionKind::Recompute { vid } => {
                        if used_value[*vid] {
                            continue;
                        }
                        next.value_policies[*vid] = ValuePolicy::Recompute;
                        used_value[*vid] = true;
                        freed_this_round = freed_this_round.saturating_add(act.bytes_freed);
                        applied_any = true;
                    }
                    ActionKind::ShardFsdp {
                        sid,
                        devices,
                        shard_bytes_per_new_gpu,
                    } => {
                        if used_state[*sid] {
                            continue;
                        }
                        let old_devs = &plan.state_homes[*sid].devices;
                        let fits_all = devices.iter().all(|&d| {
                            old_devs.contains(&d)
                                || device_surplus[d as usize] >= *shard_bytes_per_new_gpu
                        });
                        if !fits_all {
                            continue;
                        }
                        for &d in devices {
                            if !old_devs.contains(&d) {
                                device_surplus[d as usize] = device_surplus[d as usize]
                                    .saturating_sub(*shard_bytes_per_new_gpu);
                            }
                        }
                        next.state_homes[*sid].layout = StateLayout::ShardedFsdp;
                        next.state_homes[*sid].devices = devices.clone();
                        used_state[*sid] = true;
                        freed_this_round = freed_this_round.saturating_add(act.bytes_freed);
                        applied_any = true;
                    }
                }
            }

            if !applied_any {
                break;
            }
            if verify_static_constraints(graph, hw, &next).is_err() {
                break;
            }

            let Ok((m, _)) = evaluate_tier1(graph, hw, &next) else {
                break;
            };
            let new_ratio = (m.bottleneck.memory_peak_bytes as f64)
                / (m.bottleneck.memory_limit_bytes.max(1) as f64);

            let is_better = (!best_feasible && m.feasible)
                || (m.feasible == best_feasible && new_ratio < best_peak_ratio - 1e-6);
            if is_better {
                best_plan = Some(next.clone());
                best_peak_ratio = new_ratio;
                best_feasible = m.feasible;
            }

            let cur_peak_on_dev = m.per_device_p99_peak_bytes[peak_dev as usize];
            if m.feasible && cur_peak_on_dev <= target_bytes {
                break;
            }
            remaining_deficit = cur_peak_on_dev.saturating_sub(target_bytes);
            if remaining_deficit == 0 || cursor >= actions.len() || start.elapsed() >= budget {
                break;
            }
        }

        best_plan.filter(|p| p != plan && verify_static_constraints(graph, hw, p).is_ok())
    }
}
