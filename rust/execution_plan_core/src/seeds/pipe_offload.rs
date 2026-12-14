// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! PipeOffload (ICML'25, arXiv:2503.01328) selective lifespan-ranked water-filling
//! host CPU activation offload seeds.
//!
//! Computes PCIe round-trip transfer cost `t_o = d2h(nbytes) + h2d(nbytes)` against the
//! estimated Forward-to-Backward lifespan `delta_t_f_to_b` for every `AutogradCtx` value.
//! Passes with `delta_t_f_to_b < t_o` are never offloaded (PipeOffload Sec. 4.4 rule).
//! Emits `pipe_offload_half` (PO-H), `pipe_offload_full` (PO-F), and `pipe_offload_vfold`.

use crate::ir::{DeviceId, DeviceKind, HardwareProfile, TaskGraph, ValueKind};
use crate::plan::{PlanState, ValuePolicy};
use crate::seeds::contiguous_1f1b::{balanced_layer_assignment, build_pp_plan};
use crate::traits::SeedGenerator;

pub struct PipeOffloadSeed;

/// Eligible `AutogradCtx` candidate with its estimated lifespan and PCIe transfer cost.
#[derive(Debug, Clone, Copy)]
struct OffloadCandidate {
    vid: usize,
    prod_dev: DeviceId,
    host_dev: DeviceId,
    nbytes: u64,
    d2h_us: f64,
    h2d_us: f64,
    lifespan_us: f64,
    loop_iter: u32,
    layer_id: u32,
    microbatch: u32,
}

/// Compute earliest start and finish times (in microseconds) for every ExecUnit via
/// O(|U| + |E|) Kahn topological traversal over the communication-free TaskGraph DAG.
fn compute_dag_schedule_bounds(graph: &TaskGraph) -> (Vec<f64>, Vec<f64>) {
    let n = graph.units.len();
    let mut indeg = vec![0u32; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for v in &graph.values {
        if let Some(p) = v.producer {
            let pu = p as usize;
            if pu >= n {
                continue;
            }
            for &c in &v.consumers {
                let cu = c as usize;
                if cu < n && cu != pu {
                    adj[pu].push(cu);
                    indeg[cu] += 1;
                }
            }
        }
    }

    let mut start_us = vec![0.0f64; n];
    let mut end_us = vec![0.0f64; n];
    let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();

    while let Some(u) = queue.pop() {
        let dur = graph.unit_profile(u as u32).gpu_latency.center_us.max(0.0);
        let finish = start_us[u] + dur;
        end_us[u] = finish;
        for &nxt in &adj[u] {
            if finish > start_us[nxt] {
                start_us[nxt] = finish;
            }
            indeg[nxt] -= 1;
            if indeg[nxt] == 0 {
                queue.push(nxt);
            }
        }
    }

    (start_us, end_us)
}

/// Collect and lifespan-rank all `AutogradCtx` values eligible under PipeOffload Sec. 4.4:
/// only values with a node-local CPU host and `delta_t_f_to_b >= t_o` are retained.
fn collect_eligible_candidates(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    unit_start: &[f64],
    unit_end: &[f64],
) -> Vec<OffloadCandidate> {
    let mut cands = Vec::new();
    for (vid, val) in graph.values.iter().enumerate() {
        if val.kind != ValueKind::AutogradCtx || val.nbytes == 0 || val.consumers.is_empty() {
            continue;
        }
        let Some(prod_uid) = val.producer else {
            continue;
        };
        let pu = prod_uid as usize;
        if pu >= graph.units.len() {
            continue;
        }
        let prod_dev = plan.primary_device(prod_uid);
        let prod_spec = &hw.devices[prod_dev as usize];
        if prod_spec.kind != DeviceKind::Gpu {
            continue;
        }
        let Some(host_dev) = hw.host_cpu_for_node(prod_spec.node_id) else {
            continue;
        };

        let mut first_cons_start = f64::INFINITY;
        for &cid in &val.consumers {
            let cu = cid as usize;
            if cu < unit_start.len() {
                first_cons_start = first_cons_start.min(unit_start[cu]);
            }
        }
        if !first_cons_start.is_finite() {
            continue;
        }

        let delta_t_f_to_b = (first_cons_start - unit_end[pu]).max(0.0);
        let d2h_us = hw.pcie_d2h.transfer_us(val.nbytes);
        let h2d_us = hw.pcie_h2d.transfer_us(val.nbytes);
        let t_o = d2h_us + h2d_us;

        // PipeOffload Sec. 4.4 rule: skip any pass where Forward-to-Backward lifespan < t_o.
        if delta_t_f_to_b < t_o {
            continue;
        }

        let u = &graph.units[pu];
        cands.push(OffloadCandidate {
            vid,
            prod_dev,
            host_dev,
            nbytes: val.nbytes,
            d2h_us,
            h2d_us,
            lifespan_us: delta_t_f_to_b,
            loop_iter: u.loop_iter,
            layer_id: u.layer_id,
            microbatch: u.microbatch,
        });
    }

    // Prioritize longest Forward-to-Backward lifespan first; break ties toward earlier
    // loop iterations, earlier layers, earlier microbatches, and larger byte savings.
    cands.sort_by(|a, b| {
        b.lifespan_us
            .total_cmp(&a.lifespan_us)
            .then_with(|| a.loop_iter.cmp(&b.loop_iter))
            .then_with(|| a.layer_id.cmp(&b.layer_id))
            .then_with(|| a.microbatch.cmp(&b.microbatch))
            .then_with(|| b.nbytes.cmp(&a.nbytes))
            .then_with(|| a.vid.cmp(&b.vid))
    });
    cands
}

/// Estimate total compute window per GPU and count GPUs sharing each host node for PCIe contention.
fn compute_gpu_windows(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
) -> (Vec<f64>, Vec<u32>) {
    let num_devs = hw.devices.len();
    let mut gpu_compute_us = vec![0.0f64; num_devs];
    for u in &graph.units {
        let d = plan.primary_device(u.id) as usize;
        if d < num_devs && hw.devices[d].kind == DeviceKind::Gpu {
            gpu_compute_us[d] += graph.unit_profile(u.id).gpu_latency.center_us.max(0.0);
        }
    }

    let mut gpus_per_node_of_dev = vec![1u32; num_devs];
    for (idx, dev) in hw.devices.iter().enumerate() {
        if dev.kind == DeviceKind::Gpu {
            let count = hw
                .devices
                .iter()
                .filter(|other| other.kind == DeviceKind::Gpu && other.node_id == dev.node_id)
                .count()
                .max(1) as u32;
            gpus_per_node_of_dev[idx] = count;
        }
    }
    (gpu_compute_us, gpus_per_node_of_dev)
}

/// Apply lifespan-ranked water-filling CPU offload onto a cloned base plan.
///
/// When `max_fraction_pct < 100`, limits offload to at most that percentage of eligible
/// candidates (PO-H). When `check_compute_hiding` is true, stops adding offloads on a GPU
/// once its contention-adjusted PCIe D2H/H2D budget fills its compute window (PO-F).
fn apply_water_filling_offload(
    base: &PlanState,
    hw: &HardwareProfile,
    cands: &[OffloadCandidate],
    gpu_compute_us: &[f64],
    gpus_per_node: &[u32],
    max_fraction_pct: usize,
    check_compute_hiding: bool,
    seed_name: &str,
) -> Option<PlanState> {
    if cands.is_empty() {
        return None;
    }
    let num_devs = hw.devices.len();
    let mut plan = base.clone();
    plan.seed_name = seed_name.to_string();

    let limit_count = if max_fraction_pct >= 100 {
        cands.len()
    } else {
        (cands.len().saturating_mul(max_fraction_pct))
            .div_ceil(100)
            .max(1)
    };

    let mut host_used_bytes = vec![0u64; num_devs];
    let mut gpu_d2h_us = vec![0.0f64; num_devs];
    let mut gpu_h2d_us = vec![0.0f64; num_devs];
    let mut offloaded = 0usize;

    for c in cands {
        if offloaded >= limit_count {
            break;
        }
        let h_idx = c.host_dev as usize;
        let g_idx = c.prod_dev as usize;
        let host_limit = hw.devices[h_idx].usable_mem_bytes();
        if host_used_bytes[h_idx].saturating_add(c.nbytes) > host_limit {
            continue;
        }

        if check_compute_hiding {
            let cont = if gpus_per_node[g_idx] > 1 {
                hw.contention.pcie_multi_gpu_contention.max(1.0)
            } else {
                1.0
            };
            let next_d2h = gpu_d2h_us[g_idx] + c.d2h_us * cont;
            let next_h2d = gpu_h2d_us[g_idx] + c.h2d_us * cont;
            let budget_us = gpu_compute_us[g_idx] * 0.90;
            if next_d2h > budget_us || next_h2d > budget_us {
                continue;
            }
            gpu_d2h_us[g_idx] = next_d2h;
            gpu_h2d_us[g_idx] = next_h2d;
        }

        host_used_bytes[h_idx] = host_used_bytes[h_idx].saturating_add(c.nbytes);
        plan.value_policies[c.vid] = ValuePolicy::HostOffload {
            host_device: c.host_dev,
        };
        offloaded += 1;
    }

    if offloaded > 0 {
        Some(plan)
    } else {
        None
    }
}

impl SeedGenerator for PipeOffloadSeed {
    fn name(&self) -> &'static str {
        "pipe_offload"
    }

    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState> {
        if graph.units.is_empty() || graph.values.is_empty() {
            return Vec::new();
        }
        let gpus = hw.gpu_devices();
        if gpus.is_empty() {
            return Vec::new();
        }
        let has_any_cpu = gpus
            .iter()
            .any(|&g| hw.host_cpu_for_node(hw.devices[g as usize].node_id).is_some());
        if !has_any_cpu {
            return Vec::new();
        }

        let (unit_start, unit_end) = compute_dag_schedule_bounds(graph);
        let cap = (gpus.len() as u32).min(graph.num_microbatches.max(1));
        let mut out = Vec::new();

        // Contiguous 1F1B base for PO-H (half) and PO-F (full water-filling).
        let contig_layers = balanced_layer_assignment(graph, &gpus, false);
        let contig_base = build_pp_plan(graph, hw, &contig_layers, "po_contig_base", cap, true);
        let contig_cands =
            collect_eligible_candidates(graph, hw, &contig_base, &unit_start, &unit_end);

        if !contig_cands.is_empty() {
            let (gpu_compute_us, gpus_per_node) = compute_gpu_windows(graph, hw, &contig_base);

            // 1. PO-H: offload top-half longest-lifespan layers and early loop iterations.
            if let Some(poh) = apply_water_filling_offload(
                &contig_base,
                hw,
                &contig_cands,
                &gpu_compute_us,
                &gpus_per_node,
                50,
                false,
                "pipe_offload_half",
            ) {
                out.push(poh);
            }

            // 2. PO-F: offload all eligible AutogradCtx while compute hides PCIe traffic.
            if let Some(pof) = apply_water_filling_offload(
                &contig_base,
                hw,
                &contig_cands,
                &gpu_compute_us,
                &gpus_per_node,
                100,
                true,
                "pipe_offload_full",
            ) {
                let duplicate = out
                    .last()
                    .map(|prev| prev.value_policies == pof.value_policies)
                    .unwrap_or(false);
                if !duplicate {
                    out.push(pof);
                }
            }
        }

        // 3. Hybrid V-folding + selective lifespan-ranked CPU offload.
        if gpus.len() >= 2 && (graph.num_layers as usize) >= 2 * gpus.len() {
            let vfold_layers = balanced_layer_assignment(graph, &gpus, true);
            let vfold_base = build_pp_plan(graph, hw, &vfold_layers, "po_vfold_base", cap, true);
            let vfold_cands =
                collect_eligible_candidates(graph, hw, &vfold_base, &unit_start, &unit_end);
            if !vfold_cands.is_empty() {
                let (vfold_compute_us, vfold_gpus_per_node) =
                    compute_gpu_windows(graph, hw, &vfold_base);
                if let Some(vfold_plan) = apply_water_filling_offload(
                    &vfold_base,
                    hw,
                    &vfold_cands,
                    &vfold_compute_us,
                    &vfold_gpus_per_node,
                    50,
                    true,
                    "pipe_offload_vfold",
                ) {
                    out.push(vfold_plan);
                }
            }
        }

        out
    }
}
