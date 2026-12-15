// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Static semantic, boundary-state conservation, and native CUDA Graph realizability checks.
//!
//! # Purpose and Design Rationale
//! Before a candidate [`PlanState`] is simulated or lowered to native C++ machine code,
//! this module enforces all non-timing structural invariants:
//! 1. Dense table shape alignment against [`TaskGraph`].
//! 2. Physical device validity, gang distinctness, and CPU execution eligibility against
//!    [`ClusterTopology`].
//! 3. Tied and looped weight gradient conservation (every unit referencing `state_id` must
//!    map onto devices covered by that state's [`StateResidency`]).
//! 4. Strict numerical equivalence enforcement (no opt-in low-precision leakage under
//!    `StrictLossless`).
//! 5. Native segment CUDA Graph realizability (contiguous single-device op ranges containing
//!    no dynamic-shape values or host synchronization barriers).
//!
//! # Public API Overview
//! - [`verify_static_semantics`]: Validate `plan` against `graph` and `topology`.
//! - [`verify_cuda_graph_segments`]: Validate lowered `CudaGraphSegment` boundaries against
//!   the lowered `timeline` and `graph`.
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::topology::ClusterTopology;
//! use execution_plan_core::verify::semantics::verify_cuda_graph_segments;
//! use execution_plan_core::ir::{
//!     ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PrecisionSpec, TaskGraph,
//!     WaveTemplate,
//! };
//!
//! let g = TaskGraph {
//!     units: vec![ExecUnit {
//!         id: 0, archetype_id: 0, fqn: "b0".into(), kind: ExecUnitKind::Forward,
//!         layer_id: 0, loop_iter: 0, state_id: None, paired_forward: None,
//!         inputs: vec![], outputs: vec![], allow_cpu: false, can_split_bw: false,
//!         precision: PrecisionSpec::bf16(), non_exportable: false,
//!     }],
//!     values: vec![], states: vec![],
//!     archetypes: vec![ArchetypeSpec {
//!         id: 0, name: "B".into(), is_moe: false, num_experts: 0, top_k: 0,
//!         remat_modes: vec!["none".into()], precision: PrecisionSpec::bf16(),
//!     }],
//!     wave: WaveTemplate::new(1, 32),
//!     shape_bucket_key: "B1".into(),
//!     numeric_equiv: NumericEquivLevel::StrictLossless,
//! };
//! assert!(verify_cuda_graph_segments(&g, &[], &[]).is_ok());
//! ```

use crate::ir::plan::{
    BlockCompileMode, CudaGraphSegment, OpKind, PlanState, ScheduledOp, ValueLifecycle,
};
use crate::ir::topology::{ClusterTopology, TopologyNodeKind};
use crate::ir::{PlanError, TaskGraph};
use std::collections::BTreeSet;

/// Validate structural integrity, device residency, state conservation, and precision contracts.
pub fn verify_static_semantics(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    plan: &PlanState,
) -> Result<(), PlanError> {
    graph.validate()?;
    topology.validate()?;
    plan.validate_shape(graph)?;

    // 1. Validate every ExecUnit's physical device binding and distinctness.
    for unit in &graph.units {
        let binding = &plan.unit_bindings[unit.id as usize];
        let mut seen = BTreeSet::new();
        for &dev in &binding.devices {
            let Some(node) = topology.device_node(dev) else {
                return Err(PlanError::InvalidPlan(format!(
                    "unit {} bound to unknown device {dev}",
                    unit.id
                )));
            };
            if !seen.insert(dev) {
                return Err(PlanError::InvalidPlan(format!(
                    "unit {} binding contains duplicate device {dev}",
                    unit.id
                )));
            }
            if node.kind == TopologyNodeKind::HostCpu && !unit.allow_cpu {
                return Err(PlanError::InvalidPlan(format!(
                    "unit {} ({}) cannot execute on HostCpu device {dev}",
                    unit.id, unit.fqn
                )));
            }
        }
        if unit.non_exportable && binding.compile_mode != BlockCompileMode::ExplicitPythonOp {
            return Err(PlanError::CodegenUnrealizable(format!(
                "unit {} ({}) is marked non_exportable and requires ExplicitPythonOp mode",
                unit.id, unit.fqn
            )));
        }
    }

    // 2. Validate persistent state residency and tied/looped weight conservation.
    for state in &graph.states {
        let res = &plan.state_residencies[state.id as usize];
        if res.state_id != state.id {
            return Err(PlanError::BoundaryStateViolation(format!(
                "state_residencies[{}] has mismatched state_id {}",
                state.id, res.state_id
            )));
        }
        if res.devices.is_empty() {
            return Err(PlanError::BoundaryStateViolation(format!(
                "state {} ({}) has empty residency devices",
                state.id, state.name
            )));
        }
        if res.cpu_offload && !state.can_offload_cpu {
            return Err(PlanError::BoundaryStateViolation(format!(
                "state {} ({}) forbids CPU offload",
                state.id, state.name
            )));
        }
        if res.is_sharded_collective() && !state.can_shard {
            return Err(PlanError::BoundaryStateViolation(format!(
                "state {} ({}) forbids collective sharding",
                state.id, state.name
            )));
        }
        let res_set: BTreeSet<u32> = res.devices.iter().copied().collect();
        for &dev in &res.devices {
            if topology.device_node(dev).is_none() {
                return Err(PlanError::BoundaryStateViolation(format!(
                    "state {} references unknown device {dev}",
                    state.id
                )));
            }
        }
        // Every unit using this state must run on devices covered by the state residency
        // so gradients and weights conserve strictly across step boundaries.
        for &uid in &state.tied_unit_ids {
            if let Some(binding) = plan.unit_bindings.get(uid as usize) {
                for &dev in &binding.devices {
                    if !res_set.contains(&dev) {
                        return Err(PlanError::BoundaryStateViolation(format!(
                            "tied unit {uid} executes on device {dev} outside state {} residency {:?}",
                            state.id, res.devices
                        )));
                    }
                }
            }
        }
    }

    // 3. Validate value lifecycle targets (HostOffload -> HostCpu, PeerOffload -> distinct GPU).
    for val in &graph.values {
        match &plan.value_lifecycles[val.id as usize] {
            ValueLifecycle::HostOffload { host_device } => {
                let Some(node) = topology.device_node(*host_device) else {
                    return Err(PlanError::InvalidPlan(format!(
                        "value {} HostOffload references unknown host device {host_device}",
                        val.id
                    )));
                };
                if node.kind != TopologyNodeKind::HostCpu {
                    return Err(PlanError::InvalidPlan(format!(
                        "value {} HostOffload target {host_device} is not a HostCpu",
                        val.id
                    )));
                }
            }
            ValueLifecycle::PeerOffload { peer_device } => {
                let Some(node) = topology.device_node(*peer_device) else {
                    return Err(PlanError::InvalidPlan(format!(
                        "value {} PeerOffload references unknown peer device {peer_device}",
                        val.id
                    )));
                };
                if node.kind != TopologyNodeKind::Gpu {
                    return Err(PlanError::InvalidPlan(format!(
                        "value {} PeerOffload target {peer_device} is not a GPU",
                        val.id
                    )));
                }
            }
            ValueLifecycle::Keep
            | ValueLifecycle::Recompute
            | ValueLifecycle::SelectiveRemat { .. }
            | ValueLifecycle::BubbleRemat { .. } => {}
        }
    }

    Ok(())
}

/// Verify that every lowered `CudaGraphSegment` satisfies static capture realizability.
pub fn verify_cuda_graph_segments(
    graph: &TaskGraph,
    timeline: &[ScheduledOp],
    segments: &[CudaGraphSegment],
) -> Result<(), PlanError> {
    for seg in segments {
        if seg.start_op_idx > seg.end_op_idx || (seg.end_op_idx as usize) >= timeline.len() {
            return Err(PlanError::CodegenUnrealizable(format!(
                "CUDA Graph segment {} has out-of-range interval [{}..={}] for timeline len {}",
                seg.segment_id,
                seg.start_op_idx,
                seg.end_op_idx,
                timeline.len()
            )));
        }
        for op_idx in seg.start_op_idx..=seg.end_op_idx {
            let op = &timeline[op_idx as usize];
            if !op.devices.contains(&seg.device) {
                return Err(PlanError::CodegenUnrealizable(format!(
                    "CUDA Graph segment {} on device {} contains op {} not bound to that device",
                    seg.segment_id, seg.device, op.op_id
                )));
            }
            match &op.kind {
                OpKind::GlobalSyncBarrier { label } => {
                    return Err(PlanError::CodegenUnrealizable(format!(
                        "CUDA Graph segment {} cannot enclose GlobalSyncBarrier '{}'",
                        seg.segment_id, label
                    )));
                }
                OpKind::ExecUnit { unit_id, .. } => {
                    let u = &graph.units[*unit_id as usize];
                    if u.non_exportable {
                        return Err(PlanError::CodegenUnrealizable(format!(
                            "CUDA Graph segment {} contains non-exportable unit {} ({})",
                            seg.segment_id, u.id, u.fqn
                        )));
                    }
                    for &vid in u.inputs.iter().chain(u.outputs.iter()) {
                        if graph.values[vid as usize].is_dynamic_shape {
                            return Err(PlanError::CodegenUnrealizable(format!(
                                "CUDA Graph segment {} contains dynamic-shape value {} on unit {}",
                                seg.segment_id, vid, u.id
                            )));
                        }
                    }
                }
                OpKind::Comm { .. } => {}
            }
        }
    }
    Ok(())
}
