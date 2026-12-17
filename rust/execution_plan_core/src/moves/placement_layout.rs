// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Placement, topology-hierarchy, and edge-layout neighborhood moves (4 `MoveOperator`s).
//!
//! # Purpose and Design Rationale
//! Implements bottleneck-guided structural neighborhood transitions over physical device
//! binding `P` and edge layout `Lambda`:
//! 1. [`BottleneckPlacementMove`]: Offloads a layer from `bottleneck.critical_device` to
//!    `bottleneck.lightest_device` to reduce compute imbalance.
//! 2. [`TopologyHierarchyMove`]: Remaps cross-domain or cross-rail device bindings onto
//!    same-rail / shallower-LCA high-bandwidth peers discovered in [`ClusterTopology`].
//! 3. [`LayoutMutationMove`]: Mutates producer/consumer [`DataLayout`]s on highest-traffic
//!    activation edges to discover heterogeneous block-boundary layouts.
//! 4. [`HeterogeneousStageBalanceMove`]: Shifts contiguous stage cut points by +/-1 layer
//!    for uneven Transformer/Mamba/MoE backbones.
//!
//! # Public API Overview
//! - [`BottleneckPlacementMove`], [`TopologyHierarchyMove`], [`LayoutMutationMove`],
//!   [`HeterogeneousStageBalanceMove`]: All implement [`crate::traits::MoveOperator`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::moves::placement_layout::TopologyHierarchyMove;
//! use execution_plan_core::traits::MoveOperator;
//!
//! assert_eq!(TopologyHierarchyMove.name(), "topology_hierarchy");
//! ```
//!
//! # References
//! - Liu et al., "Aceso: Efficient Parallel DNN Training through Iterative Bottleneck
//!   Alleviation," EuroSys 2024.
//! - Shah et al., "TACCL: Guiding Collective Algorithm Synthesis using Communication
//!   Sketches," NSDI 2023.

use crate::ir::plan::{BottleneckKind, BottleneckReport, DataLayout, PlanState};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{DeviceId, TaskGraph, ValueKind};
use crate::traits::MoveOperator;

fn move_layer_stage_group(
    graph: &TaskGraph,
    plan: &PlanState,
    layer_id: u32,
    from_devs: &[DeviceId],
    to_devs: &[DeviceId],
) -> PlanState {
    let mut next = plan.clone();
    for (uid, u) in graph.units.iter().enumerate() {
        if u.layer_id == layer_id && next.unit_bindings[uid].devices == from_devs {
            next.unit_bindings[uid].devices = to_devs.to_vec();
            if let Some(sid) = u.state_id {
                if next.state_residencies[sid as usize].devices == from_devs {
                    next.state_residencies[sid as usize].devices = to_devs.to_vec();
                }
            }
        }
    }
    next
}

/// Migrates a boundary layer from the critical stage group to the lightest stage group.
#[derive(Debug, Default, Clone, Copy)]
pub struct BottleneckPlacementMove;

impl MoveOperator for BottleneckPlacementMove {
    fn name(&self) -> &'static str {
        "bottleneck_placement"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let crit = if bottleneck.kind == BottleneckKind::MemoryExceeded {
            bottleneck.memory_peak_device
        } else {
            bottleneck.critical_device
        };
        let light = bottleneck.lightest_device;
        if crit == light {
            return Vec::new();
        }
        let crit_group = plan
            .unit_bindings
            .iter()
            .find(|b| b.devices.contains(&crit))
            .map(|b| b.devices.clone());
        let light_group = plan
            .unit_bindings
            .iter()
            .find(|b| b.devices.contains(&light))
            .map(|b| b.devices.clone());
        let (Some(cg), Some(lg)) = (crit_group, light_group) else {
            return Vec::new();
        };
        if cg == lg || cg.len() != lg.len() {
            return Vec::new();
        }
        let mut layers: Vec<u32> = graph
            .units
            .iter()
            .enumerate()
            .filter_map(|(i, u)| (plan.unit_bindings[i].devices == cg).then_some(u.layer_id))
            .collect();
        layers.sort_unstable();
        layers.dedup();
        if layers.len() < 2 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(2);
        out.push(move_layer_stage_group(graph, plan, *layers.first().unwrap(), &cg, &lg));
        if layers.last() != layers.first() {
            out.push(move_layer_stage_group(graph, plan, *layers.last().unwrap(), &cg, &lg));
        }
        out
    }
}

/// Remaps cross-rail or cross-domain stage pairs onto shallower-LCA / same-rail peers.
#[derive(Debug, Default, Clone, Copy)]
pub struct TopologyHierarchyMove;

impl MoveOperator for TopologyHierarchyMove {
    fn name(&self) -> &'static str {
        "topology_hierarchy"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        if gpus.len() < 4 {
            return Vec::new();
        }
        let mut out = Vec::new();
        // Find the first cross-device activation edge and try rebinding its consumer to a same-rail/closer peer.
        for val in &graph.values {
            let (Some(p), Some(&c)) = (val.producer, val.consumers.first()) else {
                continue;
            };
            let p_devs = &plan.unit_bindings[p as usize].devices;
            let c_devs = &plan.unit_bindings[c as usize].devices;
            if p_devs.len() != 1 || c_devs.len() != 1 || p_devs[0] == c_devs[0] {
                continue;
            }
            let src = p_devs[0];
            let cur_dst = c_devs[0];
            let cur_hops = topology.route_links(src, cur_dst).len();
            // Pick a distinct GPU with strictly fewer route hops (e.g., same-rail or intra-node NVSwitch).
            if let Some(&better) = gpus.iter().find(|&&g| {
                g != src
                    && g != cur_dst
                    && topology.route_links(src, g).len() < cur_hops
            }) {
                // Swap `cur_dst` <-> `better` globally across bindings and states to keep balance.
                let mut swapped = plan.clone();
                for b in &mut swapped.unit_bindings {
                    for d in &mut b.devices {
                        if *d == cur_dst {
                            *d = better;
                        } else if *d == better {
                            *d = cur_dst;
                        }
                    }
                }
                for s in &mut swapped.state_residencies {
                    for d in &mut s.devices {
                        if *d == cur_dst {
                            *d = better;
                        } else if *d == better {
                            *d = cur_dst;
                        }
                    }
                }
                out.push(swapped);
                break;
            }
        }
        out
    }
}

/// Mutates edge data layouts (`Replicated` / `ShardSeq` / `ShardHidden` / `EpRouted`) on heavy edges.
#[derive(Debug, Default, Clone, Copy)]
pub struct LayoutMutationMove;

impl MoveOperator for LayoutMutationMove {
    fn name(&self) -> &'static str {
        "layout_mutation"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut heavy_vids: Vec<usize> = graph
            .values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (v.kind == ValueKind::Transient && v.nbytes > 0).then_some(i))
            .collect();
        heavy_vids.sort_by(|&a, &b| graph.values[b].nbytes.cmp(&graph.values[a].nbytes));
        heavy_vids.truncate(2);

        let mut out = Vec::new();
        for &vid in &heavy_vids {
            for target_layout in [DataLayout::Replicated, DataLayout::ShardSeq, DataLayout::ShardHidden] {
                if plan.edge_layouts[vid].src_layout == target_layout
                    && plan.edge_layouts[vid].dst_layout == target_layout
                {
                    continue;
                }
                let mut cand = plan.clone();
                cand.edge_layouts[vid].src_layout = target_layout;
                cand.edge_layouts[vid].dst_layout = target_layout;
                out.push(cand);
            }
        }
        out
    }
}

/// Shifts stage boundaries by +/-1 layer to balance heterogeneous layer compute costs.
#[derive(Debug, Default, Clone, Copy)]
pub struct HeterogeneousStageBalanceMove;

impl MoveOperator for HeterogeneousStageBalanceMove {
    fn name(&self) -> &'static str {
        "heterogeneous_stage_balance"
    }

    fn propose(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let crit = if bottleneck.kind == BottleneckKind::MemoryExceeded {
            bottleneck.memory_peak_device
        } else {
            bottleneck.critical_device
        };
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0);
        if max_layer < 2 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for layer in 0..max_layer {
            let cur_dev = graph
                .units
                .iter()
                .enumerate()
                .find_map(|(i, u)| (u.layer_id == layer).then_some(&plan.unit_bindings[i].devices));
            let next_dev = graph
                .units
                .iter()
                .enumerate()
                .find_map(|(i, u)| (u.layer_id == layer + 1).then_some(&plan.unit_bindings[i].devices));
            if let (Some(a), Some(b)) = (cur_dev, next_dev) {
                if a.len() == b.len() && a != b {
                    if a.contains(&crit) {
                        out.push(move_layer_stage_group(graph, plan, layer, a, b));
                    } else if b.contains(&crit) {
                        out.push(move_layer_stage_group(graph, plan, layer + 1, b, a));
                    }
                    if out.len() >= 2 {
                        break;
                    }
                }
            }
        }
        out
    }
}
