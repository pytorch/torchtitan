// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Open-Closed extension contracts for Level-2 optimization strategies.
//!
//! New parallelization/memory seeds, bottleneck-guided neighborhood move operators, and
//! local-window/periodic exact solvers implement these three traits in standalone files
//! and register into `StrategyRegistry` without modifying any core IR, simulator, or engine code.

use crate::ir::{HardwareProfile, TaskGraph};
use crate::plan::{BottleneckReport, PlanState};

/// Generates one or more initial candidate `PlanState`s from a specialized paradigm
/// (e.g., 1F1B, Interleaved 1F1B, Zero-Bubble, DualPipeV, Loop-PP, FSDP2, PipeOffload, Tessel).
pub trait SeedGenerator: Send + Sync {
    fn name(&self) -> &'static str;
    fn generate(&self, graph: &TaskGraph, hw: &HardwareProfile) -> Vec<PlanState>;
}

/// Applies targeted neighborhood transformations guided by the Evaluator's `BottleneckReport`
/// (Aceso-style resource trading across compute, communication, and memory).
pub trait MoveOperator: Send + Sync {
    fn name(&self) -> &'static str;
    fn propose(
        &self,
        graph: &TaskGraph,
        hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState>;
}

/// Exact or dynamic-programming subproblem solver operating on a focused window or
/// sub-structure (e.g., critical-window B_w rescheduling, periodic ILP, CP-SAT LNS repair).
pub trait SubproblemSolver: Send + Sync {
    fn name(&self) -> &'static str;
    fn refine(
        &self,
        graph: &TaskGraph,
        hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
        time_budget_ms: u64,
    ) -> Option<PlanState>;
}

/// Central plugin registry assembled once and shared immutably across Rayon worker threads.
pub struct StrategyRegistry {
    pub seeds: Vec<Box<dyn SeedGenerator>>,
    pub moves: Vec<Box<dyn MoveOperator>>,
    pub solvers: Vec<Box<dyn SubproblemSolver>>,
}

impl StrategyRegistry {
    pub fn new() -> Self {
        Self {
            seeds: Vec::new(),
            moves: Vec::new(),
            solvers: Vec::new(),
        }
    }

    pub fn register_seed<S: SeedGenerator + 'static>(&mut self, seed: S) {
        self.seeds.push(Box::new(seed));
    }

    pub fn register_move<M: MoveOperator + 'static>(&mut self, mv: M) {
        self.moves.push(Box::new(mv));
    }

    pub fn register_solver<R: SubproblemSolver + 'static>(&mut self, solver: R) {
        self.solvers.push(Box::new(solver));
    }
}

impl Default for StrategyRegistry {
    fn default() -> Self {
        Self::new()
    }
}
