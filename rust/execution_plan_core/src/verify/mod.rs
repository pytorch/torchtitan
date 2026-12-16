// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Formal feasibility gate orchestrating semantics, two-level deadlock, and unified memory checks.
//!
//! # Purpose and Design Rationale
//! Every candidate plan emitted by the optimizer must pass this single formal gate before
//! ranking in Tier-2, code generation, or cluster execution:
//! 1. [`semantics::verify_static_semantics`] & [`semantics::verify_cuda_graph_segments`]
//! 2. [`deadlock::verify_deadlock_free`] (augmented progress graph + hardware channel bound)
//! 3. [`memory::verify_and_pack_unified_memory`] (sweep-line envelope + 2D strip packing)
//!
//! # Public API Overview
//! - Submodules: [`semantics`], [`deadlock`], [`memory`].
//! - [`verify_plan`]: Execute all formal verification passes and return
//!   [`memory::MemoryVerificationResult`] on success or an explicit [`PlanError`] on violation.
//!
//! # Example
//! ```rust
//! use execution_plan_core::verify::verify_plan;
//! use execution_plan_core::ir::plan::{
//!     BlockCompileMode, BlockParallelSpec, PlanState, ScheduleSpec, SlackInsertionPolicy, UnitBinding,
//! };
//! use execution_plan_core::ir::probe::OracleTable;
//! use execution_plan_core::ir::topology::ClusterTopology;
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
//! let topo = ClusterTopology::single_node_nvswitch(1, 80 * (1u64 << 30));
//! let plan = PlanState {
//!     seed_name: "s".into(),
//!     unit_bindings: vec![UnitBinding {
//!         devices: vec![0], parallel: BlockParallelSpec::local(),
//!         compile_mode: BlockCompileMode::AotInductorCudaGraph,
//!     }],
//!     edge_layouts: vec![], state_residencies: vec![], value_lifecycles: vec![],
//!     schedule: ScheduleSpec {
//!         unit_priority: vec![0], mb_priority_slope: 0, max_active_microbatches: 1,
//!         defer_backward_weight: false,
//!         slack_insertion_policy: SlackInsertionPolicy::WorkConserving,
//!         staggered_optimizer: false,
//!         cuda_graph_segments: vec![],
//!     },
//! };
//! assert!(verify_plan(&g, &topo, &OracleTable::new(), &plan, &[], 0.05).is_ok());
//! ```

pub mod deadlock;
pub mod memory;
pub mod semantics;

use crate::ir::plan::{PlanState, ScheduledOp};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{PlanError, TaskGraph};
use crate::verify::memory::MemoryVerificationResult;

/// Execute all static semantic, two-level deadlock, CUDA Graph, and unified memory checks.
pub fn verify_plan(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    oracle: &OracleTable,
    plan: &PlanState,
    timeline: &[ScheduledOp],
    fragmentation_margin: f64,
) -> Result<MemoryVerificationResult, PlanError> {
    semantics::verify_static_semantics(graph, topology, plan)?;
    semantics::verify_cuda_graph_segments(graph, timeline, &plan.schedule.cuda_graph_segments)?;
    deadlock::verify_deadlock_free(topology, timeline)?;
    memory::verify_and_pack_unified_memory(
        graph,
        topology,
        oracle,
        plan,
        timeline,
        fragmentation_margin,
    )
}
