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
//!   3. Upgrade FSDP states from ZeRO-3 to ZeRO-2 (`reshard_after_forward: true -> false`,
//!      smallest collective footprint first) to eliminate redundant AllGather traffic.
//!   4. When `num_microbatches > 1`, enable deferred gradient sync (`defer_grad_sync: false -> true`,
//!      smallest collective footprint first) to eliminate intermediate ReduceScatter traffic.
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
        fragmentation_margin: f64,
        time_budget_ms: u64,
    ) -> Option<PlanState> {
        let start = Instant::now();
        let mut working = plan.clone();
        let mut cur_eval =
            evaluate_tier1(graph, topology, oracle, &working, fragmentation_margin);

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
            let max_stage_rounds = topology.gpu_devices().len().max(1);

            // Monotone prefix bisection helper: given an ordered candidate list on the live peak
            // GPU, test applying all `candidates` in ONE evaluation. If that becomes feasible,
            // binary-search the exact minimal prefix `k* in [1, len]` in `O(log N)` evaluations
            // so even 80-100 layer 700B+ models repair cleanly well within the solver budget.
            let bisect_phase = |working: &mut PlanState,
                                cur_eval: &mut crate::eval::Tier1Outcome,
                                candidates: &[usize],
                                apply_prefix: &dyn Fn(&mut PlanState, &[usize])|
             -> bool {
                if candidates.is_empty() || start.elapsed().as_millis() as u64 >= time_budget_ms {
                    return false;
                }
                let mut all_applied = working.clone();
                apply_prefix(&mut all_applied, candidates);
                let all_eval =
                    evaluate_tier1(graph, topology, oracle, &all_applied, fragmentation_margin);
                if !all_eval.metrics.feasible {
                    *working = all_applied;
                    *cur_eval = all_eval;
                    return false;
                }
                // Feasible at full prefix `candidates.len()`: binary search minimal feasible prefix.
                let mut lo: usize = 1;
                let mut hi: usize = candidates.len();
                let mut best_plan = all_applied;
                let mut best_eval = all_eval;
                while lo < hi && (start.elapsed().as_millis() as u64) < time_budget_ms {
                    let mid = lo + (hi - lo) / 2;
                    let mut probe = working.clone();
                    apply_prefix(&mut probe, &candidates[..mid]);
                    let ev = evaluate_tier1(graph, topology, oracle, &probe, fragmentation_margin);
                    if ev.metrics.feasible {
                        best_plan = probe;
                        best_eval = ev;
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                *working = best_plan;
                *cur_eval = best_eval;
                true
            };

            // Phase 1: Activation rematerialization on the live peak GPU (`O(P + log N)`).
            for _ in 0..max_stage_rounds {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                let cands: Vec<usize> = transient_vids
                    .iter()
                    .copied()
                    .filter(|&vid| {
                        let prod = graph.values[vid].producer.unwrap() as usize;
                        working.unit_bindings[prod].devices.contains(&peak_dev)
                            && matches!(
                                working.value_lifecycles[vid],
                                ValueLifecycle::Keep | ValueLifecycle::SelectiveRemat { .. }
                            )
                    })
                    .collect();
                if cands.is_empty() {
                    break;
                }
                if bisect_phase(&mut working, &mut cur_eval, &cands, &|p, slice| {
                    for &vid in slice {
                        p.value_lifecycles[vid] = ValueLifecycle::Recompute;
                    }
                }) {
                    return Some(working);
                }
            }

            // Phase 2a: Disable `defer_grad_sync` (`no_sync`) on FSDP states on the live peak GPU.
            for _ in 0..max_stage_rounds {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                let cands: Vec<usize> = state_ids_desc
                    .iter()
                    .copied()
                    .filter(|&sid| {
                        let res = &working.state_residencies[sid];
                        !res.cpu_offload
                            && res.has_fsdp_collective()
                            && res.defer_grad_sync
                            && res.devices.contains(&peak_dev)
                    })
                    .collect();
                if cands.is_empty() {
                    break;
                }
                if bisect_phase(&mut working, &mut cur_eval, &cands, &|p, slice| {
                    for &sid in slice {
                        p.state_residencies[sid].defer_grad_sync = false;
                    }
                }) {
                    return Some(working);
                }
            }

            // Phase 2b: Enable `reshard_after_forward` (ZeRO-2 -> ZeRO-3) on the live peak GPU.
            for _ in 0..max_stage_rounds {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                let cands: Vec<usize> = state_ids_desc
                    .iter()
                    .copied()
                    .filter(|&sid| {
                        let res = &working.state_residencies[sid];
                        !res.cpu_offload
                            && res.has_fsdp_collective()
                            && !res.reshard_after_forward
                            && res.devices.contains(&peak_dev)
                    })
                    .collect();
                if cands.is_empty() {
                    break;
                }
                if bisect_phase(&mut working, &mut cur_eval, &cands, &|p, slice| {
                    for &sid in slice {
                        p.state_residencies[sid].reshard_after_forward = true;
                    }
                }) {
                    return Some(working);
                }
            }

            // Phase 3: Exact minimal partial CPU state offload on the live peak GPU (`O(P + log N)`).
            for _ in 0..max_stage_rounds {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                if topology.host_cpu_for_gpu(peak_dev).is_none() {
                    break;
                }
                let cands: Vec<usize> = state_ids_desc
                    .iter()
                    .copied()
                    .filter(|&sid| {
                        graph.states[sid].can_offload_cpu
                            && !working.state_residencies[sid].cpu_offload
                            && working.state_residencies[sid].devices.contains(&peak_dev)
                    })
                    .collect();
                if cands.is_empty() {
                    break;
                }
                if bisect_phase(&mut working, &mut cur_eval, &cands, &|p, slice| {
                    for &sid in slice {
                        p.state_residencies[sid].cpu_offload = true;
                        p.state_residencies[sid].reshard_after_forward = false;
                        p.state_residencies[sid].defer_grad_sync = false;
                    }
                }) {
                    return Some(working);
                }
            }

            // Phase 4: Offload remaining activations on the live peak GPU to pinned host RAM.
            for _ in 0..max_stage_rounds {
                if start.elapsed().as_millis() as u64 >= time_budget_ms {
                    break;
                }
                let peak_dev = cur_eval.metrics.bottleneck.memory_peak_device;
                let Some(host_dev) = topology.host_cpu_for_gpu(peak_dev) else {
                    break;
                };
                let cands: Vec<usize> = transient_vids
                    .iter()
                    .copied()
                    .filter(|&vid| {
                        let prod = graph.values[vid].producer.unwrap() as usize;
                        working.unit_bindings[prod].devices.contains(&peak_dev)
                            && matches!(working.value_lifecycles[vid], ValueLifecycle::Recompute)
                    })
                    .collect();
                if cands.is_empty() {
                    break;
                }
                if bisect_phase(&mut working, &mut cur_eval, &cands, &|p, slice| {
                    for &vid in slice {
                        p.value_lifecycles[vid] = ValueLifecycle::HostOffload {
                            host_device: host_dev,
                        };
                    }
                }) {
                    return Some(working);
                }
            }

            return None;
        }

        // Feasible plan: water-fill unused HBM headroom via O(log N) prefix bisection by pulling
        // CPU-offloaded states back onto GPU (smallest first) and relaxing Recompute/Offload
        // activations back to Keep without linear-scan timeouts on deep 60-100 layer models.
        let mut best_us = cur_eval.metrics.deterministic_step_us;
        let mut improved = false;

        let bisect_reclaim = |working: &mut PlanState,
                              best_us: &mut f64,
                              improved: &mut bool,
                              cands: &[usize],
                              apply: &dyn Fn(&mut PlanState, &[usize])| {
            if cands.is_empty() || start.elapsed().as_millis() as u64 >= time_budget_ms {
                return;
            }
            let mut full = working.clone();
            apply(&mut full, cands);
            let full_ev = evaluate_tier1(graph, topology, oracle, &full, fragmentation_margin);
            if full_ev.metrics.feasible && full_ev.metrics.deterministic_step_us + 1e-3 < *best_us {
                *working = full;
                *best_us = full_ev.metrics.deterministic_step_us;
                *improved = true;
                return;
            }
            let mut lo: usize = 0;
            let mut hi: usize = cands.len();
            let mut best_local: Option<(PlanState, f64)> = None;
            while lo + 1 < hi && (start.elapsed().as_millis() as u64) < time_budget_ms {
                let mid = lo + (hi - lo) / 2;
                let mut probe = working.clone();
                apply(&mut probe, &cands[..mid]);
                let ev = evaluate_tier1(graph, topology, oracle, &probe, fragmentation_margin);
                if ev.metrics.feasible {
                    if ev.metrics.deterministic_step_us + 1e-3 < *best_us {
                        best_local = Some((probe, ev.metrics.deterministic_step_us));
                    }
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            if let Some((best_p, step_us)) = best_local {
                *working = best_p;
                *best_us = step_us;
                *improved = true;
            }
        };

        let offload_sids_asc: Vec<usize> = state_ids_desc
            .iter()
            .rev()
            .copied()
            .filter(|&sid| working.state_residencies[sid].cpu_offload)
            .collect();
        bisect_reclaim(
            &mut working,
            &mut best_us,
            &mut improved,
            &offload_sids_asc,
            &|p, slice| {
                for &sid in slice {
                    p.state_residencies[sid].cpu_offload = false;
                    if p.state_residencies[sid].has_fsdp_collective() {
                        p.state_residencies[sid].reshard_after_forward = true;
                    }
                }
            },
        );

        let remat_vids_asc: Vec<usize> = transient_vids
            .iter()
            .rev()
            .copied()
            .filter(|&vid| !matches!(working.value_lifecycles[vid], ValueLifecycle::Keep))
            .collect();
        bisect_reclaim(
            &mut working,
            &mut best_us,
            &mut improved,
            &remat_vids_asc,
            &|p, slice| {
                for &vid in slice {
                    p.value_lifecycles[vid] = ValueLifecycle::Keep;
                }
            },
        );

        // Sort GPU-resident FSDP states by ascending unsharded collective footprint so
        // remaining HBM headroom eliminates the maximum number of AllGather / ReduceScatter
        // collectives per gigabyte (exact dual of Phases 2a/2b).
        let collective_bytes = |sid: usize, p: &PlanState| -> u64 {
            let st = &graph.states[sid];
            let res = &p.state_residencies[sid];
            if !res.is_sharded_collective() && st.expert_param_bytes > 0 {
                st.param_bytes.saturating_sub(st.expert_param_bytes)
            } else {
                st.param_bytes
            }
        };

        let mut reshard_sids_asc: Vec<usize> = (0..graph.states.len())
            .filter(|&sid| {
                let res = &working.state_residencies[sid];
                !res.cpu_offload && res.has_fsdp_collective() && res.reshard_after_forward
            })
            .collect();
        reshard_sids_asc.sort_by_key(|&sid| collective_bytes(sid, &working));
        bisect_reclaim(
            &mut working,
            &mut best_us,
            &mut improved,
            &reshard_sids_asc,
            &|p, slice| {
                for &sid in slice {
                    p.state_residencies[sid].reshard_after_forward = false;
                }
            },
        );

        if graph.wave.num_microbatches > 1 {
            let mut sync_sids_asc: Vec<usize> = (0..graph.states.len())
                .filter(|&sid| {
                    let res = &working.state_residencies[sid];
                    !res.cpu_offload && res.has_fsdp_collective() && !res.defer_grad_sync
                })
                .collect();
            sync_sids_asc.sort_by_key(|&sid| collective_bytes(sid, &working));
            bisect_reclaim(
                &mut working,
                &mut best_us,
                &mut improved,
                &sync_sids_asc,
                &|p, slice| {
                    for &sid in slice {
                        p.state_residencies[sid].defer_grad_sync = true;
                    }
                },
            );
        }

        improved.then_some(working)
    }
}
