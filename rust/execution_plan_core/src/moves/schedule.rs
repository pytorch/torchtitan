// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Schedule-tuning move operator: B_w deferral toggle, microbatch admission throttling,
//! and critical-path priority promotion.

use crate::ir::{HardwareProfile, TaskGraph};
use crate::plan::{BottleneckKind, BottleneckReport, PlanState};
use crate::traits::MoveOperator;

pub struct ScheduleTuningMove;

impl MoveOperator for ScheduleTuningMove {
    fn name(&self) -> &'static str {
        "schedule_tuning"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        let m = graph.num_microbatches.max(1);
        let p = hw.gpu_devices().len().max(1) as u32;

        // 1. Toggle B_w deferral (bubble filling vs early activation release).
        let mut bw_flip = plan.clone();
        bw_flip.defer_backward_weight = !plan.defer_backward_weight;
        out.push(bw_flip);

        // 2. Adjust microbatch admission cap (tighten under memory pressure, widen under bubbles).
        let cur_cap = if plan.max_active_microbatches == 0 {
            m
        } else {
            plan.max_active_microbatches
        };
        if bottleneck.kind == BottleneckKind::MemoryExceeded && cur_cap > 1 {
            let mut tighter = plan.clone();
            tighter.max_active_microbatches = (cur_cap - 1).max(1);
            out.push(tighter);
        } else {
            if cur_cap < m {
                let mut wider = plan.clone();
                wider.max_active_microbatches = (cur_cap + (p / 2).max(1)).min(m);
                out.push(wider);
            }
            if cur_cap > p.min(m) {
                let mut tighter = plan.clone();
                tighter.max_active_microbatches = cur_cap - 1;
                out.push(tighter);
            }
        }

        // 3. Boost dispatch priority of ExecUnits on the critical path.
        if !bottleneck.critical_unit_ids.is_empty() {
            let mut boosted = plan.clone();
            for &uid in &bottleneck.critical_unit_ids {
                boosted.unit_priority[uid as usize] =
                    boosted.unit_priority[uid as usize].saturating_add(500);
            }
            out.push(boosted);
        }

        out
    }
}
