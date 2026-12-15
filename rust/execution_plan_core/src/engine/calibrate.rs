// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Topology-generic online mean and variance residual calibrator.
//!
//! # Purpose and Design Rationale
//! Updates an [`OracleTable`] from Tier-3 real-GPU step measurements (`predicted_us`,
//! `actual_us` pairs) without making any hardware-specific or analytical model assumptions:
//! 1. Records each measured residual ratio `r_i = actual_i / predicted_i` directly into
//!    `oracle.joint_snapshots` so subsequent Tier-2 CRN empirical joint-bootstrap trials
//!    reproduce both systematic mean bias and empirical step-to-step variance (`CVaR_95`).
//! 2. Computes summary calibration diagnostics (median ratio, mean residual, MAPE, and
//!    empirical residual std) returned to the caller for logging and drift detection.
//!
//! # Academic Background and Formal Definitions
//! - **Empirical Multiplicative Residual Calibration**: Given `K` paired real-GPU step
//!   measurements `{(T_pred^{(k)}, T_actual^{(k)})}_{k=1}^K`, define multiplicative
//!   residuals `r_k = clamp(T_actual^{(k)} / T_pred^{(k)}, 0.25, 4.0)`. Appending
//!   `{r_k}` to the non-parametric bootstrap pool calibrates both the expected makespan
//!   `E[T]` and upper-tail risk `CVaR_95(T)` directly from real observations.
//!
//! # Public API Overview
//! - [`CalibrationSample`]: One `(predicted_us, actual_us, moe_layer_skew_ratios)` pair.
//! - [`CalibrationSummary`]: Residual ratio mean/std, MAPE before/after, and snapshot count.
//! - [`calibrate_oracle_from_samples`]: Update `OracleTable` and return [`CalibrationSummary`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::engine::calibrate::{
//!     calibrate_oracle_from_samples, CalibrationSample,
//! };
//! use execution_plan_core::ir::probe::OracleTable;
//! use std::collections::BTreeMap;
//!
//! let mut oracle = OracleTable::new();
//! let samples = vec![
//!     CalibrationSample { predicted_us: 1000.0, actual_us: 1040.0, moe_layer_skew_ratios: BTreeMap::new() },
//!     CalibrationSample { predicted_us: 1000.0, actual_us: 1080.0, moe_layer_skew_ratios: BTreeMap::new() },
//! ];
//! let summary = calibrate_oracle_from_samples(&mut oracle, &samples);
//! assert_eq!(oracle.joint_snapshots.len(), 2);
//! assert!((summary.mean_ratio - 1.06).abs() < 1e-6);
//! ```
//!
//! # References
//! - Efron, "Bootstrap Methods: Another Look at the Jackknife," Annals of Statistics, 1979.
//! - Rockafellar and Uryasev, "Optimization of Conditional Value-at-Risk," Journal of Risk,
//!   2000.

use crate::ir::probe::{JointStepSnapshot, OracleTable};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One real-GPU calibration observation pairing simulator expectation with actual step time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationSample {
    pub predicted_us: f64,
    pub actual_us: f64,
    #[serde(default)]
    pub moe_layer_skew_ratios: BTreeMap<u32, f64>,
}

/// Summary statistics from an online residual calibration update.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationSummary {
    pub num_samples: usize,
    pub mean_ratio: f64,
    pub std_ratio: f64,
    pub raw_mape: f64,
    pub calibrated_mape: f64,
    pub total_joint_snapshots: usize,
}

/// Update `oracle.joint_snapshots` from real-GPU step measurements and report calibration metrics.
pub fn calibrate_oracle_from_samples(
    oracle: &mut OracleTable,
    samples: &[CalibrationSample],
) -> CalibrationSummary {
    let mut ratios: Vec<f64> = Vec::with_capacity(samples.len());
    let mut raw_ape_sum = 0.0f64;

    let base_idx = oracle.joint_snapshots.len() as u64;
    for (i, s) in samples.iter().enumerate() {
        if s.predicted_us <= 0.0 || s.actual_us <= 0.0 || !s.predicted_us.is_finite() || !s.actual_us.is_finite() {
            continue;
        }
        let ratio = (s.actual_us / s.predicted_us).clamp(0.25, 4.0);
        ratios.push(ratio);
        raw_ape_sum += (s.actual_us - s.predicted_us).abs() / s.actual_us;

        oracle.joint_snapshots.push(JointStepSnapshot {
            step_index: base_idx + i as u64,
            step_residual_ratio: ratio,
            moe_layer_skew_ratios: s.moe_layer_skew_ratios.clone(),
        });
    }

    if ratios.is_empty() {
        return CalibrationSummary {
            num_samples: 0,
            mean_ratio: 1.0,
            std_ratio: 0.0,
            raw_mape: 0.0,
            calibrated_mape: 0.0,
            total_joint_snapshots: oracle.joint_snapshots.len(),
        };
    }

    let n = ratios.len() as f64;
    let mean_ratio = ratios.iter().sum::<f64>() / n;
    let var = ratios
        .iter()
        .map(|r| (r - mean_ratio).powi(2))
        .sum::<f64>()
        / n;
    let std_ratio = var.sqrt();
    let raw_mape = raw_ape_sum / n;

    let mut cal_ape_sum = 0.0f64;
    for s in samples {
        if s.predicted_us > 0.0 && s.actual_us > 0.0 {
            let cal_pred = s.predicted_us * mean_ratio;
            cal_ape_sum += (s.actual_us - cal_pred).abs() / s.actual_us;
        }
    }
    let calibrated_mape = cal_ape_sum / n;

    CalibrationSummary {
        num_samples: ratios.len(),
        mean_ratio,
        std_ratio,
        raw_mape,
        calibrated_mape,
        total_joint_snapshots: oracle.joint_snapshots.len(),
    }
}
