// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Structured bottleneck diagnostic extractor guiding cross-dimensional ALNS move operators.
//!
//! # Purpose and Design Rationale
//! Rather than exposing only a scalar makespan to move operators, the evaluator produces a
//! structured [`BottleneckReport`] identifying the dominant limiting resource (memory wall,
//! physical link congestion, exposed communication, compute imbalance, or pipeline bubble)
//! along with exact critical device IDs, congested [`LinkId`]s, and critical [`UnitId`]s.
//!
//! # Public API Overview
//! - [`build_bottleneck_report`]: Synthesize a [`BottleneckReport`] from a [`FlowSimRun`]
//!   and memory envelope summary.
//!
//! # Example
//! ```rust
//! use execution_plan_core::eval::bottleneck::build_bottleneck_report;
//! use execution_plan_core::eval::flow_sim::FlowSimRun;
//! use execution_plan_core::ir::plan::BottleneckKind;
//! use std::collections::BTreeSet;
//!
//! let run = FlowSimRun {
//!     step_us: 1000.0,
//!     timeline: vec![],
//!     per_device_compute_us: vec![900.0, 200.0],
//!     per_device_comm_us: vec![50.0, 50.0],
//!     exposed_comm_us: 10.0,
//!     congested_link_ids: vec![],
//!     critical_unit_ids: vec![0],
//!     missing_probes: BTreeSet::new(),
//!     hit_oom_probe: false,
//! };
//! let rep = build_bottleneck_report(&run, &[0, 1], 0, 100, 1000, false);
//! assert_eq!(rep.kind, BottleneckKind::ComputeImbalance);
//! assert_eq!(rep.critical_device, 0);
//! assert_eq!(rep.lightest_device, 1);
//! ```

use crate::eval::flow_sim::FlowSimRun;
use crate::ir::plan::{BottleneckKind, BottleneckReport};
use crate::ir::DeviceId;

/// Synthesize a structured [`BottleneckReport`] from flow simulation and memory check outputs.
pub fn build_bottleneck_report(
    run: &FlowSimRun,
    gpu_ids: &[DeviceId],
    memory_peak_device: DeviceId,
    memory_peak_bytes: u64,
    memory_limit_bytes: u64,
    memory_exceeded: bool,
) -> BottleneckReport {
    let mut crit_dev = gpu_ids.first().copied().unwrap_or(0);
    let mut light_dev = crit_dev;
    let mut max_comp = -1.0f64;
    let mut min_comp = f64::INFINITY;
    let mut sum_comp = 0.0f64;

    for &d in gpu_ids {
        let c = run
            .per_device_compute_us
            .get(d as usize)
            .copied()
            .unwrap_or(0.0);
        sum_comp += c;
        if c > max_comp {
            max_comp = c;
            crit_dev = d;
        }
        if c < min_comp {
            min_comp = c;
            light_dev = d;
        }
    }
    let avg_comp = if gpu_ids.is_empty() {
        0.0
    } else {
        sum_comp / (gpu_ids.len() as f64)
    };
    let imbalance = if avg_comp > 1e-6 {
        max_comp / avg_comp
    } else {
        1.0
    };
    let bubble_fraction = if run.step_us > 1e-6 {
        (1.0 - avg_comp / run.step_us).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let kind = if memory_exceeded || run.hit_oom_probe {
        BottleneckKind::MemoryExceeded
    } else if !run.congested_link_ids.is_empty() && run.exposed_comm_us > 0.15 * run.step_us {
        BottleneckKind::LinkCongestion
    } else if run.exposed_comm_us > 0.20 * run.step_us {
        BottleneckKind::CommunicationExposed
    } else if imbalance > 1.15 {
        BottleneckKind::ComputeImbalance
    } else {
        BottleneckKind::BubbleStraggler
    };

    BottleneckReport {
        kind,
        critical_device: crit_dev,
        lightest_device: light_dev,
        critical_unit_ids: run.critical_unit_ids.clone(),
        congested_link_ids: run.congested_link_ids.clone(),
        memory_peak_device,
        memory_peak_bytes,
        memory_limit_bytes,
        exposed_comm_us: run.exposed_comm_us,
        compute_imbalance_ratio: imbalance,
        bubble_fraction,
    }
}
