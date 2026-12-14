// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Pure-function multi-engine schedule builder, Tier-1 deterministic evaluator, and
//! Tier-2 stochastic Monte-Carlo discrete-event simulator.
//!
//! All evaluation entry points borrow `&TaskGraph` and `&HardwareProfile` immutably with zero
//! locks or shared mutable state, allowing linear scaling across 96+ CPU cores via Rayon.

use crate::ir::{
    DeviceId, DeviceKind, ExecUnitKind, HardwareProfile, PlanError, TaskGraph, UnitId, ValueKind,
};
use crate::plan::{
    BottleneckKind, BottleneckReport, CommKind, EngineKind, EvalMetrics, OpKind, PlanState,
    ScheduledOp, StateLayout, ValuePolicy,
};
use crate::verify::{
    compute_memory_envelope, verify_progress_graph_deadlock_free, verify_static_constraints,
};
use rayon::prelude::*;
use std::collections::HashMap;

/// Fast deterministic SplitMix64 PRNG for Common Random Numbers (CRN) in Monte-Carlo trials.
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_unit_normal(&mut self) -> f64 {
        // Box-Muller approximate normal clipped to [-3, 3] for link jitter draws.
        let u1 = ((self.next_u64() >> 11) as f64 + 1.0) * (1.0 / ((1u64 << 53) as f64 + 1.0));
        let u2 = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        z.clamp(-3.0, 3.0)
    }
}

/// Internal lowered simulation result for one deterministic or stochastic pass.
struct SimRun {
    step_us: f64,
    timeline: Vec<ScheduledOp>,
    per_device_compute_us: Vec<f64>,
    per_device_comm_us: Vec<f64>,
    exposed_comm_us: f64,
    critical_unit_ids: Vec<UnitId>,
}

/// Resolve the engine used for a P2P transfer between `src` and `dst`.
#[inline]
fn p2p_engine(hw: &HardwareProfile, src: DeviceId, dst: DeviceId) -> EngineKind {
    let s = &hw.devices[src as usize];
    let d = &hw.devices[dst as usize];
    match (s.kind, d.kind) {
        (DeviceKind::Gpu, DeviceKind::Cpu) => EngineKind::PcieD2h,
        (DeviceKind::Cpu, DeviceKind::Gpu) => EngineKind::PcieH2d,
        (DeviceKind::Gpu, DeviceKind::Gpu) if s.node_id == d.node_id => EngineKind::NvlinkCe,
        _ => EngineKind::Rdma,
    }
}

/// Resolve the engine used for a collective across `devices`.
#[inline]
fn collective_engine(hw: &HardwareProfile, devices: &[DeviceId]) -> EngineKind {
    if devices.len() <= 1 {
        return EngineKind::NvlinkCe;
    }
    let node0 = hw.devices[devices[0] as usize].node_id;
    if devices
        .iter()
        .all(|&d| hw.devices[d as usize].node_id == node0)
    {
        EngineKind::Nccl
    } else {
        EngineKind::Rdma
    }
}

/// Draw or fetch unit duration in microseconds under the given stochastic trial (None = deterministic).
#[inline]
fn unit_duration_us(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    uid: UnitId,
    rng: &mut Option<SplitMix64>,
) -> f64 {
    let prof = graph.unit_profile(uid);
    let primary = plan.primary_device(uid);
    let is_cpu = hw.devices[primary as usize].kind == DeviceKind::Cpu;
    let dist = if is_cpu {
        prof.cpu_latency.as_ref().unwrap_or(&prof.gpu_latency)
    } else {
        &prof.gpu_latency
    };
    let raw = match rng {
        None => dist.center_us,
        Some(r) => {
            if dist.samples_us.is_empty() {
                (dist.center_us + dist.std_us * r.next_unit_normal()).max(0.01)
            } else {
                dist.sample_at(r.next_u64() as usize)
            }
        }
    };
    raw * hw.contention.compute_scale
}

/// Draw or fetch link transfer duration in microseconds.
#[inline]
fn transfer_duration_us(
    link: &crate::ir::LinkProfile,
    nbytes: u64,
    rng: &mut Option<SplitMix64>,
) -> f64 {
    let base = link.transfer_us(nbytes);
    match rng {
        None => base,
        Some(r) => (base * (1.0 + link.jitter_cv * r.next_unit_normal())).max(0.0),
    }
}

/// Compute pairwise contention slowdown multiplier when a compute op overlaps active comm engines.
#[inline]
fn compute_contention_factor(
    hw: &HardwareProfile,
    dev: DeviceId,
    start_us: f64,
    end_us: f64,
    engine_busy_until: &[[f64; 7]],
) -> f64 {
    let row = &engine_busy_until[dev as usize];
    let mut factor = 1.0f64;
    if row[EngineKind::Nccl as usize] > start_us {
        let overlap = ((row[EngineKind::Nccl as usize].min(end_us) - start_us)
            / (end_us - start_us).max(1e-6))
            .clamp(0.0, 1.0);
        factor *= 1.0 + overlap * (hw.contention.sm_with_nccl - 1.0);
    }
    if row[EngineKind::NvlinkCe as usize] > start_us {
        let overlap = ((row[EngineKind::NvlinkCe as usize].min(end_us) - start_us)
            / (end_us - start_us).max(1e-6))
            .clamp(0.0, 1.0);
        factor *= 1.0 + overlap * (hw.contention.sm_with_nvlink_ce - 1.0);
    }
    if row[EngineKind::Rdma as usize] > start_us {
        let overlap = ((row[EngineKind::Rdma as usize].min(end_us) - start_us)
            / (end_us - start_us).max(1e-6))
            .clamp(0.0, 1.0);
        factor *= 1.0 + overlap * (hw.contention.sm_with_rdma - 1.0);
    }
    if row[EngineKind::PcieD2h as usize] > start_us || row[EngineKind::PcieH2d as usize] > start_us {
        let pcie_end = row[EngineKind::PcieD2h as usize].max(row[EngineKind::PcieH2d as usize]);
        let overlap =
            ((pcie_end.min(end_us) - start_us) / (end_us - start_us).max(1e-6)).clamp(0.0, 1.0);
        factor *= 1.0 + overlap * (hw.contention.sm_with_pcie - 1.0);
    }
    factor
}

/// Core multi-engine priority-list event simulator that lowers `PlanState` into a concrete
/// multi-engine timeline (`ScheduledOp`s) with derived P2P, collective, recompute, and offload ops.
fn simulate_once(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    seed: Option<u64>,
    record_timeline: bool,
) -> Result<SimRun, PlanError> {
    let n = graph.units.len();
    let num_devices = hw.devices.len();
    let mut rng = seed.map(SplitMix64::new);

    // Precompute DAG edges between ExecUnits (via Values).
    let mut preds: Vec<Vec<(UnitId, usize)>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<UnitId>> = vec![Vec::new(); n];
    let mut remaining_deps = vec![0u32; n];

    for (vid, val) in graph.values.iter().enumerate() {
        if let Some(p) = val.producer {
            for &c in &val.consumers {
                if p != c {
                    preds[c as usize].push((p, vid));
                    succs[p as usize].push(c);
                    remaining_deps[c as usize] += 1;
                }
            }
        }
    }

    // Track microbatch entry units (Forward units with no Forward predecessors) for admission cap.
    let mut is_entry_unit = vec![false; n];
    let mut mb_remaining_units = vec![0u32; (graph.num_microbatches as usize).max(1)];
    for u in &graph.units {
        if (u.microbatch as usize) < mb_remaining_units.len()
            && !matches!(u.kind, ExecUnitKind::OptimizerStep | ExecUnitKind::Reduce)
        {
            mb_remaining_units[u.microbatch as usize] += 1;
        }
        if u.kind == ExecUnitKind::Forward && remaining_deps[u.id as usize] == 0 {
            is_entry_unit[u.id as usize] = true;
        }
    }

    // Engine clocks per device: [Compute, NvlinkCe, Nccl, Rdma, PcieD2h, PcieH2d, CpuCompute].
    let mut engine_free = vec![[0.0f64; 7]; num_devices];
    let mut unit_done = vec![false; n];
    let mut unit_end_us = vec![0.0f64; n];
    let mut unit_op_id = vec![u32::MAX; n];
    let mut unit_crit_pred: Vec<Option<UnitId>> = vec![None; n];

    let mut per_device_compute_us = vec![0.0f64; num_devices];
    let mut per_device_comm_us = vec![0.0f64; num_devices];
    let mut exposed_comm_us = 0.0f64;
    let mut timeline: Vec<ScheduledOp> = if record_timeline {
        Vec::with_capacity(n * 2)
    } else {
        Vec::new()
    };
    let mut next_op_id = 0u32;

    // Ready set and active microbatch tracking.
    let mut ready: Vec<UnitId> = (0..n as u32)
        .filter(|&uid| remaining_deps[uid as usize] == 0)
        .collect();
    let mut active_mbs = 0u32;
    let mut mb_started = vec![false; (graph.num_microbatches as usize).max(1)];
    let mut completed = 0usize;

    // Track per-device PCIe contention count across same-NUMA GPUs.
    let mut numa_pcie_busy = vec![0.0f64; num_devices.max(1)];
    // Deduplicate lockstep SPMD FSDP2 AllGathers across waves of k microbatches.
    let mut fsdp_ag_cache: HashMap<(u32, bool, u32), (f64, u32)> = HashMap::new();

    while completed < n {
        if ready.is_empty() {
            return Err(PlanError::DeadlockDetected(format!(
                "simulation stalled with {completed}/{n} ExecUnits completed"
            )));
        }

        // Choose next ready unit honoring microbatch admission cap, B_w deferral, and priority.
        let mut best_pos: Option<usize> = None;
        let mut best_key: (u8, i32, f64, u32) = (255, i32::MIN, f64::INFINITY, u32::MAX);

        for (pos, &uid) in ready.iter().enumerate() {
            let u = &graph.units[uid as usize];
            let mb = u.microbatch as usize;

            // Enforce admission cap only on newly entering microbatches (continuations never stall).
            let blocked_by_cap = plan.max_active_microbatches > 0
                && is_entry_unit[uid as usize]
                && mb < mb_started.len()
                && !mb_started[mb]
                && active_mbs >= plan.max_active_microbatches;
            if blocked_by_cap {
                continue;
            }

            let devs = &plan.unit_devices[uid as usize];
            let primary = devs[0];
            let eng = if hw.devices[primary as usize].kind == DeviceKind::Cpu {
                EngineKind::CpuCompute
            } else {
                EngineKind::Compute
            };
            let mut est_ready = 0.0f64;
            for &(p, _) in &preds[uid as usize] {
                est_ready = est_ready.max(unit_end_us[p as usize]);
            }
            let mut est_start = est_ready;
            for &d in devs {
                est_start = est_start.max(engine_free[d as usize][eng as usize]);
            }

            // Tiered priority: 0 = critical F/B_x/Gang/Reduce, 1 = deferred B_w, 2 = Opt.
            let tier: u8 = match u.kind {
                ExecUnitKind::OptimizerStep => 2,
                ExecUnitKind::BackwardWeight if plan.defer_backward_weight => 1,
                _ => 0,
            };
            let prio = plan.unit_priority[uid as usize];

            // Prefer earlier available device slot first when idle, then tier, then priority.
            let candidate_key = (tier, -prio, est_start, uid);
            let better = match best_pos {
                None => true,
                Some(_) => {
                    // Compare by tier first; within same tier prefer higher prio (smaller -prio),
                    // breaking ties by earliest start time.
                    (candidate_key.0, candidate_key.1, candidate_key.2)
                        < (best_key.0, best_key.1, best_key.2)
                }
            };
            if better {
                best_pos = Some(pos);
                best_key = candidate_key;
            }
        }

        // If every ready unit was blocked by admission cap (impossible for valid DAGs, but safe):
        let chosen_pos = best_pos.unwrap_or(0);
        let uid = ready.swap_remove(chosen_pos);
        let u = &graph.units[uid as usize];
        let devs = &plan.unit_devices[uid as usize];
        let primary_dev = devs[0];

        let mb = u.microbatch as usize;
        if is_entry_unit[uid as usize] && mb < mb_started.len() && !mb_started[mb] {
            mb_started[mb] = true;
            active_mbs += 1;
        }

        let mut dep_ready_us = 0.0f64;
        let mut op_deps: Vec<u32> = Vec::new();
        let mut crit_pred: Option<UnitId> = None;

        // 1. Resolve incoming Value transfers, reloads, and recomputations.
        for &(pred_uid, vid) in &preds[uid as usize] {
            let val = &graph.values[vid];
            let pred_end = unit_end_us[pred_uid as usize];
            let pred_dev = plan.primary_device(pred_uid);
            let mut val_ready_us = pred_end;
            let mut dep_op = unit_op_id[pred_uid as usize];

            let policy = plan.value_policies[vid];
            match policy {
                ValuePolicy::Recompute
                    if matches!(
                        u.kind,
                        ExecUnitKind::BackwardInput
                            | ExecUnitKind::BackwardWeight
                            | ExecUnitKind::BackwardCombined
                    ) && val.kind == ValueKind::AutogradCtx =>
                {
                    // Recompute producer Forward unit on consumer device just before backward.
                    let recompute_dur = unit_duration_us(graph, hw, plan, pred_uid, &mut rng);
                    let eng = EngineKind::Compute;
                    let r_start = engine_free[primary_dev as usize][eng as usize].max(pred_end);
                    let r_end = r_start + recompute_dur;
                    engine_free[primary_dev as usize][eng as usize] = r_end;
                    per_device_compute_us[primary_dev as usize] += recompute_dur;
                    let r_id = next_op_id;
                    next_op_id += 1;
                    if record_timeline {
                        timeline.push(ScheduledOp {
                            op_id: r_id,
                            kind: OpKind::ExecUnit {
                                unit_id: pred_uid,
                                is_recompute: true,
                            },
                            devices: devs.clone(),
                            engine: eng,
                            start_us: r_start,
                            end_us: r_end,
                            deps: vec![dep_op],
                        });
                    }
                    val_ready_us = r_end;
                    dep_op = r_id;
                }
                ValuePolicy::HostOffload { host_device } if val.nbytes > 0 => {
                    // Schedule D2H after producer and H2D reload before consumer.
                    // Apply PipeOffload NUMA/PCIe-switch contention when multiple GPUs share NUMA.
                    let numa = hw.devices[pred_dev as usize].numa_domain as usize % numa_pcie_busy.len();
                    let d2h_raw = transfer_duration_us(&hw.pcie_d2h, val.nbytes, &mut rng);
                    let d2h_cont = if numa_pcie_busy[numa] > pred_end {
                        hw.contention.pcie_multi_gpu_contention
                    } else {
                        1.0
                    };
                    let d2h_dur = d2h_raw * d2h_cont;
                    let d2h_start = engine_free[pred_dev as usize][EngineKind::PcieD2h as usize]
                        .max(pred_end);
                    let d2h_end = d2h_start + d2h_dur;
                    engine_free[pred_dev as usize][EngineKind::PcieD2h as usize] = d2h_end;
                    numa_pcie_busy[numa] = numa_pcie_busy[numa].max(d2h_end);
                    per_device_comm_us[pred_dev as usize] += d2h_dur;
                    let d2h_id = next_op_id;
                    next_op_id += 1;
                    if record_timeline {
                        timeline.push(ScheduledOp {
                            op_id: d2h_id,
                            kind: OpKind::Comm {
                                kind: CommKind::HostD2h,
                                value_id: Some(val.id),
                                state_id: None,
                                src_devices: vec![pred_dev],
                                dst_devices: vec![host_device],
                                nbytes: val.nbytes,
                            },
                            devices: vec![pred_dev, host_device],
                            engine: EngineKind::PcieD2h,
                            start_us: d2h_start,
                            end_us: d2h_end,
                            deps: vec![dep_op],
                        });
                    }

                    // H2D reload on single shared PCIe stream (PipeOffload one-offload-one-reload rule).
                    let h2d_raw = transfer_duration_us(&hw.pcie_h2d, val.nbytes, &mut rng);
                    let h2d_start = engine_free[primary_dev as usize][EngineKind::PcieH2d as usize]
                        .max(d2h_end);
                    let h2d_end = h2d_start + h2d_raw;
                    engine_free[primary_dev as usize][EngineKind::PcieH2d as usize] = h2d_end;
                    per_device_comm_us[primary_dev as usize] += h2d_raw;
                    let h2d_id = next_op_id;
                    next_op_id += 1;
                    if record_timeline {
                        timeline.push(ScheduledOp {
                            op_id: h2d_id,
                            kind: OpKind::Comm {
                                kind: CommKind::HostH2d,
                                value_id: Some(val.id),
                                state_id: None,
                                src_devices: vec![host_device],
                                dst_devices: vec![primary_dev],
                                nbytes: val.nbytes,
                            },
                            devices: vec![host_device, primary_dev],
                            engine: EngineKind::PcieH2d,
                            start_us: h2d_start,
                            end_us: h2d_end,
                            deps: vec![d2h_id],
                        });
                    }
                    val_ready_us = h2d_end;
                    dep_op = h2d_id;
                }
                ValuePolicy::PeerOffload { peer_device } if val.nbytes > 0 && peer_device != pred_dev => {
                    let link_out = hw.p2p_link(pred_dev, peer_device);
                    let eng_out = p2p_engine(hw, pred_dev, peer_device);
                    let dur_out = transfer_duration_us(link_out, val.nbytes, &mut rng);
                    let s_out = engine_free[pred_dev as usize][eng_out as usize]
                        .max(engine_free[peer_device as usize][eng_out as usize])
                        .max(pred_end);
                    let e_out = s_out + dur_out;
                    engine_free[pred_dev as usize][eng_out as usize] = e_out;
                    engine_free[peer_device as usize][eng_out as usize] = e_out;
                    per_device_comm_us[pred_dev as usize] += dur_out;
                    let out_id = next_op_id;
                    next_op_id += 1;
                    if record_timeline {
                        timeline.push(ScheduledOp {
                            op_id: out_id,
                            kind: OpKind::Comm {
                                kind: CommKind::PeerOffloadSend,
                                value_id: Some(val.id),
                                state_id: None,
                                src_devices: vec![pred_dev],
                                dst_devices: vec![peer_device],
                                nbytes: val.nbytes,
                            },
                            devices: vec![pred_dev, peer_device],
                            engine: eng_out,
                            start_us: s_out,
                            end_us: e_out,
                            deps: vec![dep_op],
                        });
                    }

                    let link_in = hw.p2p_link(peer_device, primary_dev);
                    let eng_in = p2p_engine(hw, peer_device, primary_dev);
                    let dur_in = transfer_duration_us(link_in, val.nbytes, &mut rng);
                    let s_in = engine_free[peer_device as usize][eng_in as usize]
                        .max(engine_free[primary_dev as usize][eng_in as usize])
                        .max(e_out);
                    let e_in = s_in + dur_in;
                    engine_free[peer_device as usize][eng_in as usize] = e_in;
                    engine_free[primary_dev as usize][eng_in as usize] = e_in;
                    per_device_comm_us[primary_dev as usize] += dur_in;
                    let in_id = next_op_id;
                    next_op_id += 1;
                    if record_timeline {
                        timeline.push(ScheduledOp {
                            op_id: in_id,
                            kind: OpKind::Comm {
                                kind: CommKind::PeerOffloadReload,
                                value_id: Some(val.id),
                                state_id: None,
                                src_devices: vec![peer_device],
                                dst_devices: vec![primary_dev],
                                nbytes: val.nbytes,
                            },
                            devices: vec![peer_device, primary_dev],
                            engine: eng_in,
                            start_us: s_in,
                            end_us: e_in,
                            deps: vec![out_id],
                        });
                    }
                    val_ready_us = e_in;
                    dep_op = in_id;
                }
                _ => {
                    // Normal P2P transfer if producer and consumer are on different devices.
                    if pred_dev != primary_dev && val.nbytes > 0 {
                        let link = hw.p2p_link(pred_dev, primary_dev);
                        let eng = p2p_engine(hw, pred_dev, primary_dev);
                        let dur = transfer_duration_us(link, val.nbytes, &mut rng);
                        let c_start = engine_free[pred_dev as usize][eng as usize]
                            .max(engine_free[primary_dev as usize][eng as usize])
                            .max(pred_end);
                        let c_end = c_start + dur;
                        engine_free[pred_dev as usize][eng as usize] = c_end;
                        engine_free[primary_dev as usize][eng as usize] = c_end;
                        per_device_comm_us[pred_dev as usize] += dur;
                        per_device_comm_us[primary_dev as usize] += dur;
                        let comm_id = next_op_id;
                        next_op_id += 1;
                        if record_timeline {
                            timeline.push(ScheduledOp {
                                op_id: comm_id,
                                kind: OpKind::Comm {
                                    kind: CommKind::P2pSendRecv,
                                    value_id: Some(val.id),
                                    state_id: None,
                                    src_devices: vec![pred_dev],
                                    dst_devices: vec![primary_dev],
                                    nbytes: val.nbytes,
                                },
                                devices: vec![pred_dev, primary_dev],
                                engine: eng,
                                start_us: c_start,
                                end_us: c_end,
                                deps: vec![dep_op],
                            });
                        }
                        val_ready_us = c_end;
                        dep_op = comm_id;
                    }
                }
            }

            if val_ready_us > dep_ready_us {
                dep_ready_us = val_ready_us;
                crit_pred = Some(pred_uid);
            }
            if dep_op != u32::MAX {
                op_deps.push(dep_op);
            }
        }

        // 2. Derived collective state materialization (FSDP AllGather / CPU param fetch / ReduceSync).
        if let Some(sid) = u.state_id {
            let state = &graph.states[sid as usize];
            let home = &plan.state_homes[sid as usize];
            match (u.kind, home.layout) {
                (
                    ExecUnitKind::Forward
                    | ExecUnitKind::BackwardInput
                    | ExecUnitKind::BackwardCombined,
                    StateLayout::CpuOffload,
                ) if state.param_bytes > 0 => {
                    // Stream parameters over PCIe H2D from host CPU before GPU compute.
                    let dur = transfer_duration_us(&hw.pcie_h2d, state.param_bytes, &mut rng);
                    let h2d_start = engine_free[primary_dev as usize][EngineKind::PcieH2d as usize]
                        .max(dep_ready_us);
                    let h2d_end = h2d_start + dur;
                    engine_free[primary_dev as usize][EngineKind::PcieH2d as usize] = h2d_end;
                    per_device_comm_us[primary_dev as usize] += dur;
                    dep_ready_us = dep_ready_us.max(h2d_end);
                }
                (
                    ExecUnitKind::Forward
                    | ExecUnitKind::BackwardInput
                    | ExecUnitKind::BackwardCombined,
                    StateLayout::ShardedFsdp,
                ) if home.devices.len() > 1 => {
                    let k_usize = home.devices.len();
                    let is_bwd = !matches!(u.kind, ExecUnitKind::Forward);
                    let wave_idx = u.microbatch / (k_usize as u32);
                    let cache_key = (u.layer_id, is_bwd, wave_idx);
                    let (ag_end, ag_id) = if let Some(&cached) = fsdp_ag_cache.get(&cache_key) {
                        cached
                    } else {
                        let k = k_usize as f64;
                        let ag_bytes = ((state.param_bytes as f64) * (k - 1.0) / k) as u64;
                        let link = hw.collective_link(&home.devices);
                        let eng = collective_engine(hw, &home.devices);
                        let dur = transfer_duration_us(link, ag_bytes, &mut rng);
                        // FSDP prefetch can begin as soon as collective engine is free (overlapped!).
                        let mut ag_start = 0.0f64;
                        for &d in &home.devices {
                            ag_start = ag_start.max(engine_free[d as usize][eng as usize]);
                        }
                        let end = ag_start + dur;
                        for &d in &home.devices {
                            engine_free[d as usize][eng as usize] = end;
                            per_device_comm_us[d as usize] += dur;
                        }
                        let id = next_op_id;
                        next_op_id += 1;
                        if record_timeline {
                            timeline.push(ScheduledOp {
                                op_id: id,
                                kind: OpKind::Comm {
                                    kind: CommKind::AllGather,
                                    value_id: None,
                                    state_id: Some(sid),
                                    src_devices: home.devices.clone(),
                                    dst_devices: home.devices.clone(),
                                    nbytes: ag_bytes,
                                },
                                devices: home.devices.clone(),
                                engine: eng,
                                start_us: ag_start,
                                end_us: end,
                                deps: Vec::new(),
                            });
                        }
                        fsdp_ag_cache.insert(cache_key, (end, id));
                        (end, id)
                    };
                    dep_ready_us = dep_ready_us.max(ag_end);
                    op_deps.push(ag_id);
                }
                (ExecUnitKind::Reduce, _) => {
                    // Collect all distinct GPU ranks that produced gradients for this state.
                    let mut grad_devs: Vec<DeviceId> = Vec::new();
                    for &(p_uid, _) in &preds[uid as usize] {
                        let d = plan.primary_device(p_uid);
                        if hw.devices[d as usize].kind == DeviceKind::Gpu && !grad_devs.contains(&d)
                        {
                            grad_devs.push(d);
                        }
                    }
                    let eff_k = (grad_devs.len() as u32 * graph.replica_factor).max(1);
                    if eff_k > 1 {
                        let (comm_kind, mult) = if home.layout == StateLayout::ShardedFsdp {
                            (CommKind::ReduceScatter, ((eff_k - 1) as f64) / (eff_k as f64))
                        } else {
                            (
                                CommKind::AllReduce,
                                2.0 * ((eff_k - 1) as f64) / (eff_k as f64),
                            )
                        };
                        let bytes = ((state.grad_bytes as f64) * mult) as u64;
                        let link = hw.collective_link(&grad_devs);
                        let eng = collective_engine(hw, &grad_devs);
                        let dur = transfer_duration_us(link, bytes, &mut rng);
                        let mut c_start = dep_ready_us;
                        for &d in &grad_devs {
                            c_start = c_start.max(engine_free[d as usize][eng as usize]);
                        }
                        let c_end = c_start + dur;
                        for &d in &grad_devs {
                            engine_free[d as usize][eng as usize] = c_end;
                            per_device_comm_us[d as usize] += dur;
                        }
                        let cid = next_op_id;
                        next_op_id += 1;
                        if record_timeline {
                            timeline.push(ScheduledOp {
                                op_id: cid,
                                kind: OpKind::Comm {
                                    kind: comm_kind,
                                    value_id: None,
                                    state_id: Some(sid),
                                    src_devices: grad_devs.clone(),
                                    dst_devices: grad_devs.clone(),
                                    nbytes: bytes,
                                },
                                devices: grad_devs,
                                engine: eng,
                                start_us: c_start,
                                end_us: c_end,
                                deps: op_deps.clone(),
                            });
                        }
                        dep_ready_us = c_end;
                        op_deps = vec![cid];
                    }
                }
                _ => {}
            }
        }

        // 3. Schedule ExecUnit on its bound device(s) (with gang sync for arity > 1).
        let compute_eng = if hw.devices[primary_dev as usize].kind == DeviceKind::Cpu {
            EngineKind::CpuCompute
        } else {
            EngineKind::Compute
        };
        let mut eng_ready_us = 0.0f64;
        for &d in devs {
            eng_ready_us = eng_ready_us.max(engine_free[d as usize][compute_eng as usize]);
        }
        let start_us = dep_ready_us.max(eng_ready_us);
        if start_us > eng_ready_us {
            exposed_comm_us += start_us - eng_ready_us;
        }

        let base_dur = unit_duration_us(graph, hw, plan, uid, &mut rng);
        let contention = if compute_eng == EngineKind::Compute {
            compute_contention_factor(hw, primary_dev, start_us, start_us + base_dur, &engine_free)
        } else {
            1.0
        };
        let dur_us = base_dur * contention;
        let end_us = start_us + dur_us;

        for &d in devs {
            engine_free[d as usize][compute_eng as usize] = end_us;
            per_device_compute_us[d as usize] += dur_us;
            // Fused multi-GPU gang ExecUnits also occupy the intra-domain comm engine.
            if u.mesh.size > 1 {
                let c_eng = collective_engine(hw, devs);
                engine_free[d as usize][c_eng as usize] =
                    engine_free[d as usize][c_eng as usize].max(end_us);
            }
        }

        let my_op_id = next_op_id;
        next_op_id += 1;
        if record_timeline {
            timeline.push(ScheduledOp {
                op_id: my_op_id,
                kind: OpKind::ExecUnit {
                    unit_id: uid,
                    is_recompute: false,
                },
                devices: devs.clone(),
                engine: compute_eng,
                start_us,
                end_us,
                deps: op_deps,
            });
        }

        unit_done[uid as usize] = true;
        unit_end_us[uid as usize] = end_us;
        unit_op_id[uid as usize] = my_op_id;
        unit_crit_pred[uid as usize] = crit_pred;
        completed += 1;

        if mb < mb_remaining_units.len()
            && !matches!(u.kind, ExecUnitKind::OptimizerStep | ExecUnitKind::Reduce)
        {
            mb_remaining_units[mb] = mb_remaining_units[mb].saturating_sub(1);
            if mb_remaining_units[mb] == 0 && mb_started[mb] {
                active_mbs = active_mbs.saturating_sub(1);
            }
        }

        for &nxt in &succs[uid as usize] {
            remaining_deps[nxt as usize] -= 1;
            if remaining_deps[nxt as usize] == 0 {
                ready.push(nxt);
            }
        }
    }

    let mut step_us = 0.0f64;
    let mut last_uid = 0u32;
    for (uid, &t) in unit_end_us.iter().enumerate() {
        if t > step_us {
            step_us = t;
            last_uid = uid as u32;
        }
    }

    // Reconstruct critical-path ExecUnit chain for bottleneck-guided search.
    let mut critical_unit_ids = Vec::new();
    let mut cur = Some(last_uid);
    let mut guard = 0usize;
    while let Some(u) = cur {
        critical_unit_ids.push(u);
        cur = unit_crit_pred[u as usize];
        guard += 1;
        if guard > n {
            break;
        }
    }
    critical_unit_ids.reverse();

    Ok(SimRun {
        step_us,
        timeline,
        per_device_compute_us,
        per_device_comm_us,
        exposed_comm_us,
        critical_unit_ids,
    })
}

/// Build the primary bottleneck diagnosis from simulation metrics and memory envelopes.
fn diagnose_bottleneck(
    hw: &HardwareProfile,
    sim: &SimRun,
    peak_bytes: &[u64],
) -> (bool, BottleneckReport) {
    let mut mem_feasible = true;
    let mut worst_mem_dev = 0u32;
    let mut worst_mem_ratio = -1.0f64;
    let mut worst_mem_peak = 0u64;
    let mut worst_mem_limit = u64::MAX;

    let mut max_comp_dev = 0u32;
    let mut max_comp_us = -1.0f64;
    let mut min_comp_dev = 0u32;
    let mut min_comp_us = f64::INFINITY;
    let mut total_gpu_comp = 0.0f64;
    let mut num_gpus = 0usize;

    for (d, dev) in hw.devices.iter().enumerate() {
        let limit = dev.usable_mem_bytes();
        let pk = peak_bytes[d];
        let ratio = (pk as f64) / (limit.max(1) as f64);
        if pk > limit {
            mem_feasible = false;
        }
        if ratio > worst_mem_ratio {
            worst_mem_ratio = ratio;
            worst_mem_dev = dev.id;
            worst_mem_peak = pk;
            worst_mem_limit = limit;
        }
        if dev.kind == DeviceKind::Gpu {
            num_gpus += 1;
            let c = sim.per_device_compute_us[d];
            total_gpu_comp += c;
            if c > max_comp_us {
                max_comp_us = c;
                max_comp_dev = dev.id;
            }
            if c < min_comp_us {
                min_comp_us = c;
                min_comp_dev = dev.id;
            }
        }
    }

    let avg_gpu_comp = if num_gpus > 0 {
        total_gpu_comp / (num_gpus as f64)
    } else {
        0.0
    };
    let imbalance = if avg_gpu_comp > 1e-6 {
        max_comp_us / avg_gpu_comp
    } else {
        1.0
    };
    let bubble_fraction = if sim.step_us > 1e-6 {
        (1.0 - avg_gpu_comp / sim.step_us).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let kind = if !mem_feasible {
        BottleneckKind::MemoryExceeded
    } else if imbalance > 1.12 {
        BottleneckKind::ComputeImbalance
    } else if sim.exposed_comm_us > 0.12 * sim.step_us * (num_gpus.max(1) as f64) {
        BottleneckKind::CommunicationExposed
    } else {
        BottleneckKind::BubbleStraggler
    };

    (
        mem_feasible,
        BottleneckReport {
            kind,
            critical_device: max_comp_dev,
            lightest_device: min_comp_dev,
            critical_unit_ids: sim.critical_unit_ids.clone(),
            memory_peak_device: worst_mem_dev,
            memory_peak_bytes: worst_mem_peak,
            memory_limit_bytes: worst_mem_limit,
            exposed_comm_us: sim.exposed_comm_us,
            compute_imbalance_ratio: imbalance,
            bubble_fraction,
        },
    )
}

/// Tier-1 fast deterministic evaluation (~10-50 us):
/// validates constraints, lowers timeline, checks G_prog deadlock freedom and 5-component HBM peak,
/// and computes a Clark straggler-adjusted expected step time.
pub fn evaluate_tier1(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
) -> Result<(EvalMetrics, Vec<ScheduledOp>), PlanError> {
    verify_static_constraints(graph, hw, plan)?;
    let sim = simulate_once(graph, hw, plan, None, true)?;
    verify_progress_graph_deadlock_free(&sim.timeline)?;

    let (peak_bytes, peak_breakdown) = compute_memory_envelope(graph, hw, plan, &sim.timeline, false);
    let (p99_peak_bytes, _) = compute_memory_envelope(graph, hw, plan, &sim.timeline, true);

    // Analytic Clark straggler proxy using unit profile std along the critical path.
    let crit_var: f64 = sim
        .critical_unit_ids
        .iter()
        .map(|&uid| {
            let s = graph.unit_profile(uid).gpu_latency.std_us;
            s * s
        })
        .sum();
    let crit_std = crit_var.sqrt();
    let num_gpus = hw.gpu_devices().len().max(1) as f64;
    let straggler_uplift = 0.35 * crit_std * (2.0 * num_gpus.ln().max(0.0)).sqrt();
    let expected_us = sim.step_us + straggler_uplift;
    let p90_us = expected_us + 1.2815 * crit_std;
    let cvar90_us = expected_us + 1.755 * crit_std;

    let (feasible, bottleneck) = diagnose_bottleneck(hw, &sim, &p99_peak_bytes);
    let metrics = EvalMetrics {
        feasible,
        deterministic_step_us: sim.step_us,
        expected_step_us: expected_us,
        p90_step_us: p90_us,
        cvar90_step_us: cvar90_us,
        per_device_peak_bytes: peak_bytes,
        per_device_p99_peak_bytes: p99_peak_bytes,
        per_device_peak_breakdown: peak_breakdown,
        per_device_compute_us: sim.per_device_compute_us,
        per_device_comm_us: sim.per_device_comm_us,
        bottleneck,
    };
    Ok((metrics, sim.timeline))
}

/// Tier-2 stochastic Monte-Carlo evaluation using full empirical sample arrays and
/// Common Random Numbers (CRN) parallelized across CPU cores via Rayon.
pub fn evaluate_tier2_monte_carlo(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    plan: &PlanState,
    num_trials: usize,
    base_seed: u64,
) -> Result<(EvalMetrics, Vec<ScheduledOp>), PlanError> {
    let (mut metrics, timeline) = evaluate_tier1(graph, hw, plan)?;
    if num_trials == 0 {
        return Ok((metrics, timeline));
    }

    let trial_results: Result<Vec<f64>, PlanError> = (0..num_trials)
        .into_par_iter()
        .map(|t| {
            let seed = base_seed.wrapping_add((t as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
            let run = simulate_once(graph, hw, plan, Some(seed), false)?;
            Ok(run.step_us)
        })
        .collect();
    let mut durations = trial_results?;
    durations.sort_by(|a, b| a.total_cmp(b));

    let mean = durations.iter().sum::<f64>() / (durations.len() as f64);
    let p90_idx = (((durations.len() as f64) * 0.90).ceil() as usize)
        .saturating_sub(1)
        .min(durations.len() - 1);
    let p90 = durations[p90_idx];
    let tail = &durations[p90_idx..];
    let cvar90 = tail.iter().sum::<f64>() / (tail.len().max(1) as f64);

    metrics.expected_step_us = mean;
    metrics.p90_step_us = p90;
    metrics.cvar90_step_us = cvar90;
    Ok((metrics, timeline))
}
