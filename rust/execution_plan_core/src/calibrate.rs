// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Fine-grained Tier-3 real-cluster profile ingestion and 4-layer residual calibrator.
//!
//! Consumes real per-ExecUnit and per-comm CUDA-event spans, real step latencies, and real
//! per-rank peak HBM / OOM flags returned by cluster micro-probes, then applies regularized
//! Huber updates to:
//! 1. Compute scaling factor (`compute_scale`),
//! 2. Pairwise concurrent engine contention multipliers (`ContentionMatrix`),
//! 3. Interconnect link scaling bias (`LinkProfile.scale_factor`),
//! 4. Per-device CUDA caching allocator fragmentation margin (`fragmentation_margin`).

use crate::ir::{DeviceId, HardwareProfile, UnitId};
use crate::plan::{CommKind, EngineKind};
use serde::{Deserialize, Serialize};

/// One fine-grained GPU interval measurement recorded via `cudaEventRecord` during Tier-3 probing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpTraceSample {
    pub unit_id: Option<UnitId>,
    pub comm_kind: Option<CommKind>,
    pub device: DeviceId,
    pub engine: EngineKind,
    pub predicted_us: f64,
    pub measured_us: f64,
    /// Concurrent engines active on the same device during this interval.
    pub concurrent_engines: Vec<EngineKind>,
}

/// Complete real-cluster probe observation for one evaluated ExecutionPlan candidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterProbeFeedback {
    pub plan_id: String,
    pub oom: bool,
    pub oom_device: Option<DeviceId>,
    pub measured_step_us: f64,
    pub predicted_step_us: f64,
    pub per_device_measured_peak_bytes: Vec<u64>,
    pub per_device_predicted_peak_bytes: Vec<u64>,
    pub op_samples: Vec<OpTraceSample>,
}

/// Summary of parameter updates applied during one calibration pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationDelta {
    pub num_op_samples: usize,
    pub step_rel_error_before: f64,
    pub updated_compute_scale: f64,
    pub updated_sm_with_nccl: f64,
    pub updated_sm_with_nvlink_ce: f64,
    pub updated_sm_with_pcie: f64,
    pub max_fragmentation_margin: f64,
}

/// Clamped Huber step toward a target multiplicative ratio to prevent outlier oscillation.
#[inline]
fn huber_update(current: f64, observed_ratio: f64, lr: f64, delta: f64, lo: f64, hi: f64) -> f64 {
    let err = (observed_ratio - current).clamp(-delta, delta);
    (current + lr * err).clamp(lo, hi)
}

/// Update `HardwareProfile` in-place using fine-grained real-cluster probe observations.
pub fn calibrate_hardware_profile(
    hw: &mut HardwareProfile,
    feedbacks: &[ClusterProbeFeedback],
) -> CalibrationDelta {
    let mut comp_ratios = Vec::new();
    let mut nccl_overlap_ratios = Vec::new();
    let mut ce_overlap_ratios = Vec::new();
    let mut pcie_overlap_ratios = Vec::new();
    let mut nvlink_p2p_ratios = Vec::new();
    let mut nvlink_coll_ratios = Vec::new();
    let mut rdma_ratios = Vec::new();
    let mut pcie_d2h_ratios = Vec::new();
    let mut pcie_h2d_ratios = Vec::new();

    let mut total_samples = 0usize;
    let mut step_err_sum = 0.0f64;
    let mut step_err_cnt = 0usize;

    for fb in feedbacks {
        // 1. Allocator fragmentation safety margin calibration (hard bump on OOM).
        if fb.oom {
            if let Some(dev_id) = fb.oom_device {
                if let Some(dev) = hw.devices.get_mut(dev_id as usize) {
                    dev.fragmentation_margin = (dev.fragmentation_margin + 0.05).min(0.40);
                }
            } else {
                for dev in &mut hw.devices {
                    dev.fragmentation_margin = (dev.fragmentation_margin + 0.04).min(0.40);
                }
            }
            continue;
        }

        if fb.predicted_step_us > 1e-6 && fb.measured_step_us > 0.0 {
            step_err_sum += (fb.measured_step_us - fb.predicted_step_us).abs() / fb.measured_step_us;
            step_err_cnt += 1;
        }

        // Update per-device fragmentation margin from real peak vs logical predicted peak.
        for (d, (&meas_pk, &pred_pk)) in fb
            .per_device_measured_peak_bytes
            .iter()
            .zip(fb.per_device_predicted_peak_bytes.iter())
            .enumerate()
        {
            if let Some(dev) = hw.devices.get_mut(d) {
                if meas_pk > pred_pk && dev.mem_capacity_bytes > 0 {
                    let observed_gap =
                        ((meas_pk - pred_pk) as f64) / (dev.mem_capacity_bytes as f64);
                    // Preserve a safety buffer of +2% above observed allocator overhead.
                    let target_margin = (observed_gap + 0.02).clamp(0.05, 0.35);
                    if target_margin > dev.fragmentation_margin {
                        dev.fragmentation_margin = 0.5 * dev.fragmentation_margin + 0.5 * target_margin;
                    }
                }
            }
        }

        // 2. Fine-grained per-ExecUnit and per-comm interval residual extraction.
        for s in &fb.op_samples {
            if s.predicted_us <= 1.0 || s.measured_us <= 0.0 {
                continue;
            }
            total_samples += 1;
            let ratio = (s.measured_us / s.predicted_us).clamp(0.5, 2.5);

            match s.engine {
                EngineKind::Compute => {
                    if s.concurrent_engines.is_empty() {
                        comp_ratios.push(ratio);
                    } else {
                        for &ce in &s.concurrent_engines {
                            match ce {
                                EngineKind::Nccl => nccl_overlap_ratios.push(ratio),
                                EngineKind::NvlinkCe => ce_overlap_ratios.push(ratio),
                                EngineKind::PcieD2h | EngineKind::PcieH2d => {
                                    pcie_overlap_ratios.push(ratio)
                                }
                                _ => {}
                            }
                        }
                    }
                }
                EngineKind::NvlinkCe => nvlink_p2p_ratios.push(ratio),
                EngineKind::Nccl => nvlink_coll_ratios.push(ratio),
                EngineKind::Rdma => rdma_ratios.push(ratio),
                EngineKind::PcieD2h => pcie_d2h_ratios.push(ratio),
                EngineKind::PcieH2d => pcie_h2d_ratios.push(ratio),
                EngineKind::CpuCompute => {}
            }
        }
    }

    let median = |mut v: Vec<f64>| -> Option<f64> {
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        Some(v[v.len() / 2])
    };

    if let Some(m) = median(comp_ratios) {
        hw.contention.compute_scale =
            huber_update(hw.contention.compute_scale, hw.contention.compute_scale * m, 0.45, 0.20, 0.70, 1.50);
    }
    if let Some(m) = median(nccl_overlap_ratios) {
        hw.contention.sm_with_nccl =
            huber_update(hw.contention.sm_with_nccl, hw.contention.sm_with_nccl * m, 0.45, 0.25, 1.00, 1.80);
    }
    if let Some(m) = median(ce_overlap_ratios) {
        hw.contention.sm_with_nvlink_ce = huber_update(
            hw.contention.sm_with_nvlink_ce,
            hw.contention.sm_with_nvlink_ce * m,
            0.45,
            0.15,
            1.00,
            1.40,
        );
    }
    if let Some(m) = median(pcie_overlap_ratios) {
        hw.contention.sm_with_pcie =
            huber_update(hw.contention.sm_with_pcie, hw.contention.sm_with_pcie * m, 0.45, 0.20, 1.00, 1.50);
    }
    if let Some(m) = median(nvlink_p2p_ratios) {
        hw.nvlink_p2p.scale_factor =
            huber_update(hw.nvlink_p2p.scale_factor, hw.nvlink_p2p.scale_factor * m, 0.50, 0.30, 0.50, 2.50);
    }
    if let Some(m) = median(nvlink_coll_ratios) {
        hw.nvlink_collective.scale_factor = huber_update(
            hw.nvlink_collective.scale_factor,
            hw.nvlink_collective.scale_factor * m,
            0.50,
            0.30,
            0.50,
            2.50,
        );
    }
    if let Some(m) = median(rdma_ratios) {
        hw.rdma_p2p.scale_factor =
            huber_update(hw.rdma_p2p.scale_factor, hw.rdma_p2p.scale_factor * m, 0.50, 0.30, 0.50, 2.50);
        hw.rdma_collective.scale_factor = huber_update(
            hw.rdma_collective.scale_factor,
            hw.rdma_collective.scale_factor * m,
            0.50,
            0.30,
            0.50,
            2.50,
        );
    }
    if let Some(m) = median(pcie_d2h_ratios) {
        hw.pcie_d2h.scale_factor =
            huber_update(hw.pcie_d2h.scale_factor, hw.pcie_d2h.scale_factor * m, 0.50, 0.30, 0.50, 2.50);
    }
    if let Some(m) = median(pcie_h2d_ratios) {
        hw.pcie_h2d.scale_factor =
            huber_update(hw.pcie_h2d.scale_factor, hw.pcie_h2d.scale_factor * m, 0.50, 0.30, 0.50, 2.50);
    }

    let max_frag = hw
        .devices
        .iter()
        .map(|d| d.fragmentation_margin)
        .fold(0.0f64, f64::max);

    CalibrationDelta {
        num_op_samples: total_samples,
        step_rel_error_before: if step_err_cnt > 0 {
            step_err_sum / (step_err_cnt as f64)
        } else {
            0.0
        },
        updated_compute_scale: hw.contention.compute_scale,
        updated_sm_with_nccl: hw.contention.sm_with_nccl,
        updated_sm_with_nvlink_ce: hw.contention.sm_with_nvlink_ce,
        updated_sm_with_pcie: hw.contention.sm_with_pcie,
        max_fragmentation_margin: max_frag,
    }
}
