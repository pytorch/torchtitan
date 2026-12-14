// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Bottleneck-driven placement move operator (Aceso-style compute load balancing).
//!
//! Relocates an entire layer or shared-state group from the bottleneck GPU (`critical_device`)
//! to the lightest GPU (`lightest_device`), preserving Forward/Backward AutogradCtx co-location
//! and StateHome consistency.

use crate::ir::{ExecUnitKind, HardwareProfile, TaskGraph};
use crate::plan::{BottleneckKind, BottleneckReport, PlanState, StateLayout};
use crate::traits::MoveOperator;

pub struct BottleneckPlacementMove;

impl MoveOperator for BottleneckPlacementMove {
    fn name(&self) -> &'static str {
        "bottleneck_placement"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        _hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        if bottleneck.critical_device == bottleneck.lightest_device {
            return Vec::new();
        }
        if !matches!(
            bottleneck.kind,
            BottleneckKind::ComputeImbalance | BottleneckKind::BubbleStraggler
        ) {
            return Vec::new();
        }

        let src = bottleneck.critical_device;
        let dst = bottleneck.lightest_device;
        let mut out = Vec::new();

        // Collect distinct layers currently executing on `src` (single-device ExecUnits).
        let mut src_layers: Vec<u32> = Vec::new();
        for u in &graph.units {
            if u.mesh.size == 1
                && u.kind == ExecUnitKind::Forward
                && plan.primary_device(u.id) == src
                && !src_layers.contains(&u.layer_id)
            {
                src_layers.push(u.layer_id);
            }
        }
        src_layers.sort_unstable();

        // Try migrating boundary layers (first or last layer owned by `src`) to `dst`.
        let mut candidates_layers = Vec::new();
        if let Some(&first) = src_layers.first() {
            candidates_layers.push(first);
        }
        if let Some(&last) = src_layers.last() {
            if !candidates_layers.contains(&last) {
                candidates_layers.push(last);
            }
        }

        for target_layer in candidates_layers {
            let mut next = plan.clone();
            // Collect state_ids touched by `target_layer` so looped/tied weights move coherently.
            let mut moved_states: Vec<u32> = Vec::new();
            for u in &graph.units {
                if u.layer_id == target_layer && u.mesh.size == 1 && plan.primary_device(u.id) == src
                {
                    next.unit_devices[u.id as usize] = vec![dst];
                    if let Some(sid) = u.state_id {
                        if !moved_states.contains(&sid) {
                            moved_states.push(sid);
                        }
                    }
                }
            }
            // Keep paired backward units co-located.
            for u in &graph.units {
                if let Some(pf) = u.paired_forward {
                    next.unit_devices[u.id as usize] = next.unit_devices[pf as usize].clone();
                }
            }
            // Update StateHome ownership coherently.
            for sid in moved_states {
                let mut owners = Vec::new();
                for u in &graph.units {
                    if u.state_id == Some(sid) && !matches!(u.kind, ExecUnitKind::OptimizerStep) {
                        let d = next.primary_device(u.id);
                        if !owners.contains(&d) {
                            owners.push(d);
                        }
                    }
                }
                if !owners.is_empty() {
                    let sh = &mut next.state_homes[sid as usize];
                    sh.devices = owners;
                    if sh.devices.len() == 1 {
                        sh.layout = StateLayout::SingleResident;
                    } else if graph.states[sid as usize].can_shard_fsdp {
                        sh.layout = StateLayout::ShardedFsdp;
                    } else {
                        sh.layout = StateLayout::ReplicatedDdp;
                    }
                }
            }
            out.push(next);
        }

        out
    }
}
