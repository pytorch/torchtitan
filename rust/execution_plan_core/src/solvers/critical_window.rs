// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Fast critical-window priority and B_w rescheduler implementing `SubproblemSolver`.
//!
//! Computes exact bottom-level (longest-remaining-path) critical priorities for every
//! ExecUnit in the TaskGraph (HEFT / Critical-Path-First ordering) and adapts B_w priority
//! relative to critical-path units to eliminate pipeline bubbles.

use crate::ir::{ExecUnitKind, HardwareProfile, TaskGraph};
use crate::plan::{BottleneckReport, PlanState};
use crate::traits::SubproblemSolver;

pub struct CriticalWindowSolver;

impl SubproblemSolver for CriticalWindowSolver {
    fn name(&self) -> &'static str {
        "critical_window_heft"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        _hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
        _time_budget_ms: u64,
    ) -> Option<PlanState> {
        let n = graph.units.len();
        if n == 0 {
            return None;
        }

        // Compute longest remaining path (upward rank / bottom level) in reverse topological order.
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut outdeg = vec![0u32; n];
        for val in &graph.values {
            if let Some(p) = val.producer {
                for &c in &val.consumers {
                    if p != c {
                        succs[p as usize].push(c as usize);
                        outdeg[p as usize] += 1;
                    }
                }
            }
        }

        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (u, s) in succs.iter().enumerate() {
            for &v in s {
                preds[v].push(u);
            }
        }

        let mut rank_us = vec![0.0f64; n];
        let mut queue: Vec<usize> = (0..n).filter(|&i| outdeg[i] == 0).collect();
        while let Some(u) = queue.pop() {
            let own = graph.unit_profile(u as u32).gpu_latency.center_us;
            let mut max_succ = 0.0f64;
            for &v in &succs[u] {
                max_succ = max_succ.max(rank_us[v]);
            }
            rank_us[u] = own + max_succ;
            for &p in &preds[u] {
                outdeg[p] -= 1;
                if outdeg[p] == 0 {
                    queue.push(p);
                }
            }
        }

        let mut next = plan.clone();
        for (uid, u) in graph.units.iter().enumerate() {
            // Scale upward rank into integer priority; bias BackwardInput slightly ahead of Forward
            // to drain activations quickly and reduce peak HBM.
            let base = (rank_us[uid] * 10.0).min(1e8) as i32;
            let bias = match u.kind {
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => 50_000,
                ExecUnitKind::Forward | ExecUnitKind::FusedGang => 10_000,
                ExecUnitKind::BackwardWeight => -50_000,
                ExecUnitKind::Reduce => 1_000,
                ExecUnitKind::OptimizerStep => -100_000,
            };
            next.unit_priority[uid] = base.saturating_add(bias);
        }
        // Further prioritize units currently on the measured critical path.
        for &cid in &bottleneck.critical_unit_ids {
            next.unit_priority[cid as usize] =
                next.unit_priority[cid as usize].saturating_add(20_000);
        }

        if next.unit_priority == plan.unit_priority {
            None
        } else {
            Some(next)
        }
    }
}
