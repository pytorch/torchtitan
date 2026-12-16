// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Water-filling memory budget allocation solver across activations (`Gamma`) and states (`Pi`).
//!
//! # Purpose and Design Rationale
//! Resolves per-GPU memory overruns (and reclaims excess HBM headroom to eliminate
//! redundant recomputation or host CPU offload) via a monotonic latency-ordered
//! water-filling ladder over both activation lifecycles (`Gamma`) and persistent state
//! residencies (`Pi`):
//! - **Infeasible repair (`PeakMem > M_budget`)**, tracking the live peak GPU dynamically:
//!   1. Rematerialize largest activations on `peak_dev` (`Keep / SelectiveRemat -> Recompute`).
//!   2. Degrade collective state buffering on `peak_dev` (`defer_grad_sync: true -> false`,
//!      then ZeRO-2 `reshard_after_forward: false -> true`).
//!   3. Offload only the minimal subset of largest persistent states on `peak_dev` to host
//!      CPU (`cpu_offload: false -> true`) so remaining layers stay resident on GPU.
//!   4. Offload remaining activations on `peak_dev` to pinned host RAM (`HostOffload`).
//! - **Feasible headroom water-filling (`PeakMem < M_budget`)**:
//!   1. Pull CPU-offloaded states back onto GPU (`cpu_offload: true -> false`, smallest first)
//!      whenever doing so stays feasible and strictly lowers step latency.
//!   2. Relax recomputed/offloaded activations back to `Keep` while staying strictly feasible.
//!
//! # Academic Background and Formal Definitions
//! - **Joint Activation-State Water-Filling Knapsack**: Minimizes total rematerialization
//!   and host-offload latency `sum_e c(e, gamma_e) + sum_s c(s, pi_s)` subject to
//!   `PeakMem(Gamma, Pi) <= M_budget`, dynamically shifting relief to whichever GPU currently
//!   violates its HBM envelope.
//!
//! # Public API Overview
//! - [`WaterfillMemorySolver`]: [`SubproblemSolver`] co-optimizing `plan.value_lifecycles`
//!   and `plan.state_residencies` under exact unified-pool sweep-line verification.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::waterfill_memory::WaterfillMemorySolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! assert_eq!(WaterfillMemorySolver.name(), "waterfill_memory");
//! ```
//!
//! # References
//! - Chen et al., "Training Deep Nets with Sublinear Memory Cost," arXiv:1604.06174, 2016.
//! - Jain et al., "Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization,"
//!   MLSys 2020.
//! - Rajbhandari et al., "ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale
//!   Deep Learning," SC 2021.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BottleneckKind, BottleneckReport, PlanState, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{TaskGraph, ValueKind};
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Marginal-efficiency water-filling memory lifecycle and state residency solver.
#[derive(Debug, Default, Clone, Copy)]
pub struct WaterfillMemorySolver;

impl SubproblemSolver for WaterfillMemorySolver {
    fn name(&self) -> &'static str {
        "waterfill_memory"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
        time_budget_ms: u64,
    ) -> Option<PlanState> {
        let start = Instant::now();
        let mut working = plan.clone();
        let mut cur_eval = evaluate_tier1(graph, topology, oracle, &working, 0.05);

        // Sort transient activation edges by descending byte footprint.
        let mut transient_vids: Vec<usize> = graph
            .values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| {
                (v.kind == ValueKind::Transient && v.nbytes > 0 && v.producer.is_some())
                    .then_some(i)
            })
            .collect();
        transient_vids.sort_by(|&a, &b| graph.values[b].nbytes.cmp(&graph.values[a].nbytes));

        // Sort offloadable persistent states by descending total persistent footprint.
        let mut state_ids_desc: Vec<usize> = (0..graph.states.len()).collect();
        state_ids_desc.sort_by(|&a, &b| {
            let fa = graph.states[a]
                .param_bytes
                .saturating_add(graph.states[a].opt_bytes)
                .saturating_add(graph.states[a].grad_bytes);
            let fb = graph.states[b]
                .param_bytes
                .saturating_add(graph.states[b].opt_bytes)
                .saturating_add(graph.states[b].grad_bytes);
            fb.cmp(&fa)
        });

        if !cur_eval.metrics.feasible || bottleneck.kind == BottleneckKind::MemoryExceeded {
            // Phase 1: Activation rematerialization on the live peak GPU.
            for &vid in &transient_vids {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                let prod = graph.values[vid].producer.unwrap() as usize;
                if !working.unit_bindings[prod].devices.contains(&peak_dev) {
                    continue;
                }
                if !matches!(
                    working.value_lifecycles[vid],
                    ValueLifecycle::Keep | ValueLifecycle::SelectiveRemat { .. }
                ) {
                    continue;
                }
                working.value_lifecycles[vid] = ValueLifecycle::Recompute;
                cur_eval = evaluate_tier1(graph, topology, oracle, &working, 0.05);
                if cur_eval.metrics.feasible {
                    return Some(working);
                }
            }

            // Phase 2: Release ZeRO-2 / no_sync persistent buffering on the live peak GPU.
            for &sid in &state_ids_desc {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                let res = &mut working.state_residencies[sid];
                if res.cpu_offload || !res.is_sharded_collective() || !res.devices.contains(&peak_dev)
                {
                    continue;
                }
                if res.defer_grad_sync {
                    res.defer_grad_sync = false;
                    cur_eval = evaluate_tier1(graph, topology, oracle, &working, 0.05);
                    if cur_eval.metrics.feasible {
                        return Some(working);
                    }
                }
                let res = &mut working.state_residencies[sid];
                if !res.reshard_after_forward {
                    res.reshard_after_forward = true;
                    cur_eval = evaluate_tier1(graph, topology, oracle, &working, 0.05);
                    if cur_eval.metrics.feasible {
                        return Some(working);
                    }
                }
            }

            // Phase 3: Graduated partial CPU state offload (batch-estimate excess bytes on the
            // live peak GPU to offload only the minimal subset of states needed to fit, then verify
            // cleanly in O(1) evaluations even on 80-layer 700B+ models).
            for _round in 0..graph.states.len() {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                if topology.host_cpu_for_gpu(peak_dev).is_none() {
                    break;
                }
                let peak_bytes = cur_eval
                    .metrics
                    .per_device_peak_bytes
                    .get(peak_dev as usize)
                    .copied()
                    .unwrap_or(0);
                let cap_bytes = topology
                    .device_node(peak_dev)
                    .map(|n| n.mem_capacity_bytes)
                    .unwrap_or(0);
                let excess_bytes = peak_bytes.saturating_sub((cap_bytes as f64 * 0.92) as u64);

                let mut offloaded_any = false;
                let mut saved_est = 0u64;
                for &sid in &state_ids_desc {
                    if !graph.states[sid].can_offload_cpu
                        || working.state_residencies[sid].cpu_offload
                        || !working.state_residencies[sid].devices.contains(&peak_dev)
                    {
                        continue;
                    }
                    let st = &graph.states[sid];
                    let res = &working.state_residencies[sid];
                    let intra_shard = st
                        .tied_unit_ids
                        .first()
                        .map(|&uid| {
                            let p = working.unit_bindings[uid as usize].parallel;
                            (p.tp.max(1) as u64).saturating_mul(p.ep.max(1) as u64)
                        })
                        .unwrap_or(1)
                        .max(1);
                    let total_shard = (res.shard_group_size.max(1) as u64)
                        .saturating_mul(intra_shard)
                        .max(1);
                    let state_gpu_bytes = st
                        .param_bytes
                        .saturating_add(st.grad_bytes)
                        .saturating_add(st.opt_bytes)
                        .div_ceil(total_shard);
                    working.state_residencies[sid].cpu_offload = true;
                    working.state_residencies[sid].reshard_after_forward = false;
                    working.state_residencies[sid].defer_grad_sync = false;
                    offloaded_any = true;
                    saved_est = saved_est.saturating_add(state_gpu_bytes);
                    if saved_est >= excess_bytes {
                        break;
                    }
                }
                if !offloaded_any {
                    break;
                }
                cur_eval = evaluate_tier1(graph, topology, oracle, &working, 0.05);
                if cur_eval.metrics.feasible {
                    return Some(working);
                }
            }

            // Phase 4: Offload remaining activations on the live peak GPU to pinned host RAM.
            for &vid in &transient_vids {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                let Some(host_dev) = topology.host_cpu_for_gpu(peak_dev) else {
                    continue;
                };
                let prod = graph.values[vid].producer.unwrap() as usize;
                if !working.unit_bindings[prod].devices.contains(&peak_dev) {
                    continue;
                }
                if !matches!(working.value_lifecycles[vid], ValueLifecycle::Recompute) {
                    continue;
                }
                working.value_lifecycles[vid] = ValueLifecycle::HostOffload {
                    host_device: host_dev,
                };
                cur_eval = evaluate_tier1(graph, topology, oracle, &working, 0.05);
                if cur_eval.metrics.feasible {
                    return Some(working);
                }
            }

            return None;
        }

        // Feasible plan: water-fill unused HBM headroom by pulling CPU-offloaded states back onto
        // GPU (smallest first) and relaxing Recompute/Offload activations back to Keep.
        let mut best_us = cur_eval.metrics.deterministic_step_us;
        let mut improved = false;

        for &sid in state_ids_desc.iter().rev() {
            if start.elapsed().as_millis() as u64 >= time_budget_ms {
                break;
            }
            if !working.state_residencies[sid].cpu_offload {
                continue;
            }
            let prev = working.state_residencies[sid].clone();
            working.state_residencies[sid].cpu_offload = false;
            if working.state_residencies[sid].is_sharded_collective() {
                working.state_residencies[sid].reshard_after_forward = true;
            }
            let ev = evaluate_tier1(graph, topology, oracle, &working, 0.05);
            if ev.metrics.feasible && ev.metrics.deterministic_step_us + 1e-3 < best_us {
                best_us = ev.metrics.deterministic_step_us;
                improved = true;
            } else {
                working.state_residencies[sid] = prev;
            }
        }

        for &vid in transient_vids.iter().rev() {
            if start.elapsed().as_millis() as u64 >= time_budget_ms {
                break;
            }
            if matches!(working.value_lifecycles[vid], ValueLifecycle::Keep) {
                continue;
            }
            let prev = working.value_lifecycles[vid].clone();
            working.value_lifecycles[vid] = ValueLifecycle::Keep;
            let ev = evaluate_tier1(graph, topology, oracle, &working, 0.05);
            if ev.metrics.feasible && ev.metrics.deterministic_step_us + 1e-3 < best_us {
                best_us = ev.metrics.deterministic_step_us;
                improved = true;
            } else {
                working.value_lifecycles[vid] = prev;
            }
        }
        improved.then_some(working)
    }
}
