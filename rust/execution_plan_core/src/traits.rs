// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Open-Closed extension contracts (`SeedGenerator`, `MoveOperator`, `SubproblemSolver`,
//! `GraphRewriteRule`, `CodegenBackend`) and the immutable [`StrategyRegistry`].
//!
//! # Purpose and Design Rationale
//! Every search paradigm, neighborhood transformation, structural graph rewrite rule, exact
//! subproblem solver, and native code generator plugs into the compiler strictly through the
//! five traits defined here. Core IR validation, formal verification, flow simulation, and the
//! optimization funnel depend only on these traits and never branch on concrete plugin names.
//! Adding a new distributed training paradigm, algebraic rewrite rule, or native backend
//! requires zero modifications to core files.
//!
//! # Public API Overview
//! - [`GeneratedArtifact`]: Output container returned by a [`CodegenBackend`] (source text,
//!   plan fingerprint, artifact extension, and segment metadata).
//! - [`SeedGenerator`]: Generates initial feasible candidate [`PlanState`]s from a domain
//!   paradigm (1F1B, Zero-Bubble, DualPipe, FSDP2, HSDP, PipeOffload, BPipe, Loop-PP, etc.).
//! - [`MoveOperator`]: Proposes targeted cross-dimensional neighborhood transformations
//!   guided by [`BottleneckReport`].
//! - [`SubproblemSolver`]: Performs exact or dynamic-programming block-coordinate descent
//!   over a structured subspace (e.g., `O(N * K^2)` heterogeneous layout DP, memory waterfill,
//!   Zero-Bubble slot packing) within an explicit wall-clock budget.
//! - [`GraphRewriteRule`]: Priority-ordered algebraic/structural rewrite rule evolving any
//!   [`PlanState`] across per-archetype parallelism, dynamic stage cuts, comm-compute overlap,
//!   and nano-batch chunk splitting without requiring domain seeds.
//! - [`CodegenBackend`]: Lowers a verified [`CompiledPlan`] into native executable source
//!   (default: specialized C++20/libtorch `plan_<hash>.so`).
//! - [`StrategyRegistry`]: Thread-safe immutable plugin registry shared across Rayon workers.
//!
//! # Example
//! ```rust
//! use execution_plan_core::traits::StrategyRegistry;
//!
//! let registry = StrategyRegistry::new();
//! assert!(registry.seeds.is_empty());
//! assert!(registry.moves.is_empty());
//! assert!(registry.solvers.is_empty());
//! assert!(registry.rewrites.is_empty());
//! ```

use crate::ir::plan::{BottleneckReport, CompiledPlan, PlanState};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{PlanError, TaskGraph};
use serde::{Deserialize, Serialize};

/// Output emitted by a [`CodegenBackend`] ready to be compiled into a cached native `.so`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedArtifact {
    pub backend_name: String,
    pub plan_fingerprint: String,
    pub file_extension: String,
    pub source_code: String,
    pub entry_symbol: String,
}

/// Generates one or more initial candidate `PlanState`s from a distributed training paradigm.
pub trait SeedGenerator: Send + Sync {
    fn name(&self) -> &'static str;
    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState>;
}

/// Proposes targeted cross-dimensional neighborhood transformations guided by `BottleneckReport`.
pub trait MoveOperator: Send + Sync {
    fn name(&self) -> &'static str;
    fn propose(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState>;
}

/// Exact or dynamic-programming subproblem solver operating over a structured subspace.
pub trait SubproblemSolver: Send + Sync {
    fn name(&self) -> &'static str;
    #[allow(clippy::too_many_arguments)]
    fn refine(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
        fragmentation_margin: f64,
        time_budget_ms: u64,
    ) -> Option<PlanState>;
}

/// Algebraic/structural graph rewrite rule evolving any `PlanState` without domain seeds.
pub trait GraphRewriteRule: Send + Sync {
    fn name(&self) -> &'static str;
    /// Higher priority rules are applied earlier during rewrite expansion.
    fn priority(&self) -> u32;
    fn rewrite(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState>;
}

/// Lowers a verified `CompiledPlan` into native executable code.
pub trait CodegenBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn generate_plan_code(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        compiled: &CompiledPlan,
    ) -> Result<GeneratedArtifact, PlanError>;
}

/// Central plugin registry assembled once and shared immutably across Rayon worker threads.
pub struct StrategyRegistry {
    pub seeds: Vec<Box<dyn SeedGenerator>>,
    pub moves: Vec<Box<dyn MoveOperator>>,
    pub solvers: Vec<Box<dyn SubproblemSolver>>,
    pub rewrites: Vec<Box<dyn GraphRewriteRule>>,
}

impl StrategyRegistry {
    /// Construct an empty `StrategyRegistry`.
    pub fn new() -> Self {
        Self {
            seeds: Vec::new(),
            moves: Vec::new(),
            solvers: Vec::new(),
            rewrites: Vec::new(),
        }
    }

    /// Register a `SeedGenerator` plugin.
    pub fn register_seed<S: SeedGenerator + 'static>(&mut self, seed: S) {
        self.seeds.push(Box::new(seed));
    }

    /// Register a `MoveOperator` plugin.
    pub fn register_move<M: MoveOperator + 'static>(&mut self, mv: M) {
        self.moves.push(Box::new(mv));
    }

    /// Register a `SubproblemSolver` plugin.
    pub fn register_solver<R: SubproblemSolver + 'static>(&mut self, solver: R) {
        self.solvers.push(Box::new(solver));
    }

    /// Register a `GraphRewriteRule` plugin, keeping rules sorted by descending priority.
    pub fn register_rewrite<W: GraphRewriteRule + 'static>(&mut self, rule: W) {
        self.rewrites.push(Box::new(rule));
        self.rewrites
            .sort_by(|a, b| b.priority().cmp(&a.priority()).then_with(|| a.name().cmp(b.name())));
    }
}

impl Default for StrategyRegistry {
    fn default() -> Self {
        Self::new()
    }
}
