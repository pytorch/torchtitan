// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Parallelism-agnostic symbolic computation graph intermediate representation (`TaskGraph`).
//!
//! # Purpose and Design Rationale
//! This module defines the immutable Level-0 compute graph contract shared by the
//! formal verifier, discrete-event flow simulator, multi-fidelity optimizer, and native
//! code generator. A `TaskGraph` describes *what* a training step computes without baking
//! in any parallelism degree, device binding, or activation lifecycle policy. All
//! execution decisions live orthogonally in [`crate::ir::plan::PlanState`].
//!
//! # Academic Background and Formal Definitions
//! We model a distributed training workload as a parallelism-agnostic symbolic DAG
//! `G = (V, E, S, Phi, M)`:
//! - **Atomic Execution Units (`V`, [`ExecUnit`])**: Coarse-grained computational blocks
//!   (plus captured inter-block functional glue ops) deduplicated by structural signature
//!   into a small set of archetypes `alpha: V -> A` so profiling and search scale with the
//!   number of unique block archetypes (`|A| << |V|`) rather than total layers.
//! - **Typed Value Edges (`E`, [`ValueSpec`])**: Inter-unit tensor dependencies classified
//!   into transient activations (`Transient`), saved autograd contexts (`AutogradCtx`),
//!   read-only broadcast auxiliary inputs (`AuxInput`, e.g., rotary embeddings or varlen
//!   masks), gradients (`Grad`), and persistent states (`PersistentState`).
//! - **Persistent States (`S`, [`StateSpec`])**: Parameters, gradients, and exact
//!   optimizer-state footprints inspected from the actual optimizer instance. Multiple
//!   execution units may reference the same `StateId` to represent looped or weight-tied
//!   architectures without special-case logic.
//! - **Graph-Level Backward Partitioning (`Phi`)**: Any splittable block `v` can be
//!   partitioned at the FX/AOTAutograd graph level into forward (`Forward`), activation
//!   gradient (`BackwardInput`, `B_x`), and weight gradient (`BackwardWeight`, `B_w`)
//!   subgraphs, enabling zero-bubble scheduling across linear, grouped-MoE, FP8,
//!   convolutional, and state-space layers uniformly.
//! - **Symbolic Microbatch Wave (`M`, [`WaveTemplate`])**: Rather than physically cloning
//!   `M` copies of every layer into `TaskGraph` (which explodes IR size when `M` is large),
//!   `TaskGraph` stores a single-microbatch symbolic template plus a `WaveTemplate`
//!   describing warmup, steady-state periodic wave, and cooldown structure.
//!
//! # Public API Overview
//! - Dense identifier type aliases: [`UnitId`], [`ValueId`], [`StateId`], [`ArchetypeId`],
//!   [`DeviceId`], [`NodeId`], [`LinkId`], [`DomainId`].
//! - [`PlanError`]: Explicit, non-panicking error taxonomy for validation, deadlock,
//!   memory, missing-probe, and codegen failures.
//! - [`ExecUnitKind`], [`ValueKind`], [`NumericEquivLevel`], [`PrecisionSpec`]: Core
//!   semantic enumerations and dtype contracts.
//! - [`ExecUnit`], [`ValueSpec`], [`StateSpec`], [`ArchetypeSpec`], [`WaveTemplate`]:
//!   Immutable graph node/edge/state/archetype/wave descriptors.
//! - [`TaskGraph`]: Root immutable DAG container with [`TaskGraph::validate`],
//!   [`TaskGraph::archetype_for_unit`], [`TaskGraph::unit_inputs`], and
//!   [`TaskGraph::to_json`] / [`TaskGraph::from_json`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::{
//!     ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PrecisionSpec, StateSpec,
//!     TaskGraph, ValueKind, ValueSpec, WaveTemplate,
//! };
//!
//! let graph = TaskGraph {
//!     units: vec![ExecUnit {
//!         id: 0,
//!         archetype_id: 0,
//!         fqn: "layers.0".to_string(),
//!         kind: ExecUnitKind::Forward,
//!         layer_id: 0,
//!         loop_iter: 0,
//!         state_id: Some(0),
//!         paired_forward: None,
//!         inputs: vec![],
//!         outputs: vec![0],
//!         allow_cpu: false,
//!         can_split_bw: true,
//!         precision: PrecisionSpec::bf16(),
//!         non_exportable: false,
//!     }],
//!     values: vec![ValueSpec {
//!         id: 0,
//!         name: "h0".to_string(),
//!         kind: ValueKind::Transient,
//!         producer: Some(0),
//!         consumers: vec![],
//!         shape: vec![1, 4096, 4096],
//!         dtype_bytes: 2,
//!         nbytes: 33_554_432,
//!         is_dynamic_shape: false,
//!         precision: PrecisionSpec::bf16(),
//!     }],
//!     states: vec![StateSpec {
//!         id: 0,
//!         name: "layers.0".to_string(),
//!         param_bytes: 400_000_000,
//!         grad_bytes: 400_000_000,
//!         opt_bytes: 1_600_000_000,
//!         optimizer_kind: "AdamW".to_string(),
//!         can_shard: true,
//!         can_offload_cpu: true,
//!         tied_unit_ids: vec![0],
//!         expert_param_bytes: 0,
//!     }],
//!     archetypes: vec![ArchetypeSpec {
//!         id: 0,
//!         name: "TransformerBlock".to_string(),
//!         is_moe: false,
//!         num_experts: 0,
//!         top_k: 0,
//!         remat_modes: vec!["none".to_string(), "full".to_string()],
//!         precision: PrecisionSpec::bf16(),
//!     }],
//!     wave: WaveTemplate::new(8, 32),
//!     shape_bucket_key: "B1_S4096_D4096".to_string(),
//!     numeric_equiv: NumericEquivLevel::StrictLossless,
//! };
//! assert!(graph.validate().is_ok());
//! ```
//!
//! # References
//! - Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
//!   Deep Learning," OSDI 2022.
//! - Qi et al., "Zero Bubble Pipeline Parallelism," ICLR 2024.
//! - Lin et al., "Tessel: Boosting Distributed Execution of Large DNN Models via Flexible
//!   Schedule Search," HPCA 2024.
//! - Zhu et al., "Mist: Efficient Distributed Training of Large Language Models via
//!   Memory-Parallelism Co-Optimization," EuroSys 2025.

pub mod plan;
pub mod probe;
pub mod topology;

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

pub type UnitId = u32;
pub type ValueId = u32;
pub type StateId = u32;
pub type ArchetypeId = u32;
pub type DeviceId = u32;
pub type NodeId = u32;
pub type LinkId = u32;
pub type DomainId = u32;

/// Explicit non-panicking error taxonomy for IR validation, verification,
/// optimization, probing, and native code generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanError {
    InvalidGraph(String),
    InvalidTopology(String),
    InvalidPlan(String),
    DeadlockDetected(String),
    HardwareChannelExceeded {
        device: DeviceId,
        concurrent_collectives: u32,
        limit: u32,
    },
    MemoryExceeded {
        device: DeviceId,
        peak_bytes: u64,
        limit_bytes: u64,
    },
    BoundaryStateViolation(String),
    CodegenUnrealizable(String),
    MissingProbes(usize),
    NoFeasiblePlan(String),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::InvalidGraph(msg) => write!(f, "invalid task graph: {msg}"),
            PlanError::InvalidTopology(msg) => write!(f, "invalid cluster topology: {msg}"),
            PlanError::InvalidPlan(msg) => write!(f, "invalid execution plan: {msg}"),
            PlanError::DeadlockDetected(msg) => write!(f, "deadlock detected: {msg}"),
            PlanError::HardwareChannelExceeded {
                device,
                concurrent_collectives,
                limit,
            } => write!(
                f,
                "hardware collective channel limit exceeded on device {device}: {concurrent_collectives} > {limit}"
            ),
            PlanError::MemoryExceeded {
                device,
                peak_bytes,
                limit_bytes,
            } => write!(
                f,
                "unified memory limit exceeded on device {device}: peak {peak_bytes} B > limit {limit_bytes} B"
            ),
            PlanError::BoundaryStateViolation(msg) => {
                write!(f, "boundary state conservation violation: {msg}")
            }
            PlanError::CodegenUnrealizable(msg) => {
                write!(f, "plan cannot be lowered to native binary: {msg}")
            }
            PlanError::MissingProbes(count) => {
                write!(f, "oracle missing {count} empirical probe records")
            }
            PlanError::NoFeasiblePlan(msg) => write!(f, "no feasible execution plan: {msg}"),
        }
    }
}

impl std::error::Error for PlanError {}

/// Semantic role of an atomic execution unit in the single-microbatch symbolic DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExecUnitKind {
    Forward,
    BackwardInput,
    BackwardWeight,
    BackwardCombined,
    Glue,
    Reduce,
    OptimizerStep,
}

/// Lifetime and semantic category of a value edge in `TaskGraph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ValueKind {
    Transient,
    AutogradCtx,
    AuxInput,
    Grad,
    PersistentState,
}

/// Numerical equivalence contract enforced by the compiler and verifier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NumericEquivLevel {
    #[default]
    StrictLossless,
    ReassocEquiv,
    ExplicitLowPrecision,
}

/// Explicit precision tag attached to an execution unit or value edge.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PrecisionSpec {
    pub dtype_name: String,
    pub element_bytes: u32,
    pub is_user_opt_in_low_precision: bool,
}

impl PrecisionSpec {
    /// Construct a standard lossless BF16 precision descriptor.
    pub fn bf16() -> Self {
        Self {
            dtype_name: "bf16".to_string(),
            element_bytes: 2,
            is_user_opt_in_low_precision: false,
        }
    }

    /// Construct a standard lossless FP32 precision descriptor.
    pub fn fp32() -> Self {
        Self {
            dtype_name: "fp32".to_string(),
            element_bytes: 4,
            is_user_opt_in_low_precision: false,
        }
    }

    /// Construct an explicit user opt-in FP8 E4M3 precision descriptor.
    pub fn fp8_e4m3_opt_in() -> Self {
        Self {
            dtype_name: "fp8_e4m3".to_string(),
            element_bytes: 1,
            is_user_opt_in_low_precision: true,
        }
    }
}

/// One parallelism-agnostic atomic execution unit in the symbolic single-microbatch DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecUnit {
    pub id: UnitId,
    pub archetype_id: ArchetypeId,
    pub fqn: String,
    pub kind: ExecUnitKind,
    pub layer_id: u32,
    pub loop_iter: u32,
    pub state_id: Option<StateId>,
    pub paired_forward: Option<UnitId>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub allow_cpu: bool,
    pub can_split_bw: bool,
    pub precision: PrecisionSpec,
    pub non_exportable: bool,
}

/// One typed tensor dependency edge in `TaskGraph`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueSpec {
    pub id: ValueId,
    pub name: String,
    pub kind: ValueKind,
    pub producer: Option<UnitId>,
    pub consumers: Vec<UnitId>,
    pub shape: Vec<u64>,
    pub dtype_bytes: u32,
    pub nbytes: u64,
    pub is_dynamic_shape: bool,
    pub precision: PrecisionSpec,
}

/// Persistent parameter, gradient, and optimizer state descriptor inspected from the real optimizer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSpec {
    pub id: StateId,
    pub name: String,
    pub param_bytes: u64,
    pub grad_bytes: u64,
    pub opt_bytes: u64,
    pub optimizer_kind: String,
    pub can_shard: bool,
    pub can_offload_cpu: bool,
    pub tied_unit_ids: Vec<UnitId>,
    #[serde(default)]
    pub expert_param_bytes: u64,
}

impl StateSpec {
    /// Total unsharded persistent state footprint (parameters + gradients + optimizer states).
    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.param_bytes
            .saturating_add(self.grad_bytes)
            .saturating_add(self.opt_bytes)
    }
}

/// Deduplicated structural block archetype shared across identical layers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchetypeSpec {
    pub id: ArchetypeId,
    pub name: String,
    pub is_moe: bool,
    pub num_experts: u32,
    pub top_k: u32,
    pub remat_modes: Vec<String>,
    pub precision: PrecisionSpec,
}

/// Symbolic microbatch wave specification avoiding O(L * M) graph explosion for large M.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveTemplate {
    pub num_microbatches: u32,
    pub explicit_per_mb_limit: u32,
    pub warmup_microbatches: u32,
    pub steady_period: u32,
    pub cooldown_microbatches: u32,
}

impl WaveTemplate {
    /// Create a canonical wave template for `num_microbatches` with explicit threshold `limit`.
    pub fn new(num_microbatches: u32, explicit_per_mb_limit: u32) -> Self {
        let m = num_microbatches.max(1);
        let lim = explicit_per_mb_limit.max(1);
        if m <= lim {
            Self {
                num_microbatches: m,
                explicit_per_mb_limit: lim,
                warmup_microbatches: m,
                steady_period: 1,
                cooldown_microbatches: 0,
            }
        } else {
            let warmup = (lim / 2).max(1);
            let cooldown = warmup;
            Self {
                num_microbatches: m,
                explicit_per_mb_limit: lim,
                warmup_microbatches: warmup,
                steady_period: 1,
                cooldown_microbatches: cooldown,
            }
        }
    }

    /// Returns true if the wave uses symbolic periodic folding rather than explicit unrolling.
    #[inline]
    pub fn is_symbolic_periodic(&self) -> bool {
        self.num_microbatches > self.explicit_per_mb_limit
    }
}

/// Immutable, parallelism-agnostic symbolic training computation graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskGraph {
    pub units: Vec<ExecUnit>,
    pub values: Vec<ValueSpec>,
    pub states: Vec<StateSpec>,
    pub archetypes: Vec<ArchetypeSpec>,
    pub wave: WaveTemplate,
    pub shape_bucket_key: String,
    pub numeric_equiv: NumericEquivLevel,
}

impl TaskGraph {
    /// Validate dense indexing, referential integrity, DAG acyclicity, and precision contracts.
    pub fn validate(&self) -> Result<(), PlanError> {
        if self.units.is_empty() {
            return Err(PlanError::InvalidGraph(
                "TaskGraph must contain at least one ExecUnit".to_string(),
            ));
        }
        if self.archetypes.is_empty() {
            return Err(PlanError::InvalidGraph(
                "TaskGraph must contain at least one ArchetypeSpec".to_string(),
            ));
        }
        if self.wave.num_microbatches == 0 {
            return Err(PlanError::InvalidGraph(
                "WaveTemplate.num_microbatches must be >= 1".to_string(),
            ));
        }

        for (idx, a) in self.archetypes.iter().enumerate() {
            if a.id as usize != idx {
                return Err(PlanError::InvalidGraph(format!(
                    "archetype id {} does not match dense index {idx}",
                    a.id
                )));
            }
            if a.is_moe && (a.num_experts == 0 || a.top_k == 0 || a.top_k > a.num_experts) {
                return Err(PlanError::InvalidGraph(format!(
                    "MoE archetype {} has invalid experts/top_k ({}/{})",
                    a.id, a.num_experts, a.top_k
                )));
            }
        }

        for (idx, s) in self.states.iter().enumerate() {
            if s.id as usize != idx {
                return Err(PlanError::InvalidGraph(format!(
                    "state id {} does not match dense index {idx}",
                    s.id
                )));
            }
        }

        for (idx, v) in self.values.iter().enumerate() {
            if v.id as usize != idx {
                return Err(PlanError::InvalidGraph(format!(
                    "value id {} does not match dense index {idx}",
                    v.id
                )));
            }
            if let Some(p) = v.producer {
                if (p as usize) >= self.units.len() {
                    return Err(PlanError::InvalidGraph(format!(
                        "value {} references out-of-range producer unit {p}",
                        v.id
                    )));
                }
            }
            for &c in &v.consumers {
                if (c as usize) >= self.units.len() {
                    return Err(PlanError::InvalidGraph(format!(
                        "value {} references out-of-range consumer unit {c}",
                        v.id
                    )));
                }
            }
            if self.numeric_equiv == NumericEquivLevel::StrictLossless
                && v.precision.is_user_opt_in_low_precision
            {
                return Err(PlanError::InvalidGraph(format!(
                    "value {} uses opt-in low precision {} while numeric_equiv is StrictLossless",
                    v.id, v.precision.dtype_name
                )));
            }
        }

        let n = self.units.len();
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        let mut indegree = vec![0usize; n];

        for (idx, u) in self.units.iter().enumerate() {
            if u.id as usize != idx {
                return Err(PlanError::InvalidGraph(format!(
                    "unit id {} does not match dense index {idx}",
                    u.id
                )));
            }
            if (u.archetype_id as usize) >= self.archetypes.len() {
                return Err(PlanError::InvalidGraph(format!(
                    "unit {} references out-of-range archetype {}",
                    u.id, u.archetype_id
                )));
            }
            if let Some(sid) = u.state_id {
                if (sid as usize) >= self.states.len() {
                    return Err(PlanError::InvalidGraph(format!(
                        "unit {} references out-of-range state {sid}",
                        u.id
                    )));
                }
            }
            if let Some(pf) = u.paired_forward {
                if (pf as usize) >= n {
                    return Err(PlanError::InvalidGraph(format!(
                        "unit {} references out-of-range paired_forward {pf}",
                        u.id
                    )));
                }
            }
            if self.numeric_equiv == NumericEquivLevel::StrictLossless
                && u.precision.is_user_opt_in_low_precision
            {
                return Err(PlanError::InvalidGraph(format!(
                    "unit {} uses opt-in low precision {} while numeric_equiv is StrictLossless",
                    u.id, u.precision.dtype_name
                )));
            }
            for &vid in &u.inputs {
                let Some(val) = self.values.get(vid as usize) else {
                    return Err(PlanError::InvalidGraph(format!(
                        "unit {} references out-of-range input value {vid}",
                        u.id
                    )));
                };
                if let Some(prod) = val.producer {
                    if prod == u.id {
                        return Err(PlanError::InvalidGraph(format!(
                            "self-loop on unit {} via value {vid}",
                            u.id
                        )));
                    }
                    if adj[prod as usize].insert(idx) {
                        indegree[idx] += 1;
                    }
                }
            }
            for &vid in &u.outputs {
                if (vid as usize) >= self.values.len() {
                    return Err(PlanError::InvalidGraph(format!(
                        "unit {} references out-of-range output value {vid}",
                        u.id
                    )));
                }
            }
        }

        // Kahn topological sort to guarantee strict DAG acyclicity.
        let mut queue: Vec<usize> = indegree
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d == 0).then_some(i))
            .collect();
        let mut visited = 0usize;
        while let Some(u) = queue.pop() {
            visited += 1;
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push(v);
                }
            }
        }
        if visited != n {
            return Err(PlanError::InvalidGraph(
                "TaskGraph contains a directed cycle".to_string(),
            ));
        }
        Ok(())
    }

    /// Return the archetype specification associated with `uid`.
    #[inline]
    pub fn archetype_for_unit(&self, uid: UnitId) -> &ArchetypeSpec {
        let aid = self.units[uid as usize].archetype_id;
        &self.archetypes[aid as usize]
    }

    /// Return all input `ValueSpec` references for `uid`.
    pub fn unit_inputs(&self, uid: UnitId) -> Vec<&ValueSpec> {
        self.units[uid as usize]
            .inputs
            .iter()
            .map(|&vid| &self.values[vid as usize])
            .collect()
    }

    /// Serialize to canonical JSON string.
    pub fn to_json(&self) -> Result<String, PlanError> {
        serde_json::to_string(self).map_err(|e| PlanError::InvalidGraph(e.to_string()))
    }

    /// Deserialize from JSON string and validate immediately.
    pub fn from_json(raw: &str) -> Result<Self, PlanError> {
        let g: Self =
            serde_json::from_str(raw).map_err(|e| PlanError::InvalidGraph(e.to_string()))?;
        g.validate()?;
        Ok(g)
    }
}
