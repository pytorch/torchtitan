// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Pure graph-rewrite optimization rules and standalone [`RewriteEngine`].
//!
//! # Purpose and Design Rationale
//! Implements four general, literature-grounded [`crate::traits::GraphRewriteRule`] plugins
//! that evolve *any* valid [`PlanState`] (even a single trivial replicated DDP plan) into
//! high-throughput hybrid parallel plans without requiring domain-specific seeds:
//! - [`parallel_evolve::SubgraphParallelismEvolutionRewrite`] (priority 100): Alpa/Metis/Aceso
//!   per-archetype `(dp_shard, dp_replicate, tp, sp, cp, ep)` structural evolution.
//! - [`parallel_evolve::DynamicStageCutRewrite`] (priority 90): Mist/Aceso dynamic stage
//!   splitting, merging, and heterogeneous boundary rebalancing.
//! - [`comm_compute::CommComputeCommutationRewrite`] (priority 80): Unity/Centauri prefetch
//!   hoisting, forward-reshard elimination, `no_sync` gradient deferral, and overlap widening.
//! - [`nano_chunk::NanoBatchChunkSplitRewrite`] (priority 70): Domino nano-batch /
//!   micro-chunk splitting, wave admission tuning, and selective rematerialization.
//!
//! # Public API Overview
//! - Submodules: [`comm_compute`], [`nano_chunk`], [`parallel_evolve`].
//! - [`register_default_rewrites`]: Register all four built-in rewrite rules into a
//!   [`crate::traits::StrategyRegistry`].
//! - [`trivial_replicated_plan`]: Construct a single trivial replicated DDP starting plan.
//! - [`RewriteEvolutionResult`]: Best evolved plan, Tier-1 outcome, baseline outcome, and stats.
//! - [`RewriteEngine`]: Standalone beam-search driver executing only `GraphRewriteRule`s.
//!
//! # Example
//! ```rust
//! use execution_plan_core::rewrites::register_default_rewrites;
//! use execution_plan_core::traits::StrategyRegistry;
//!
//! let mut reg = StrategyRegistry::new();
//! register_default_rewrites(&mut reg);
//! assert_eq!(reg.rewrites.len(), 4);
//! ```
//!
//! # References
//! - Unger et al., "Unity: Accelerating DNN Training Through Joint Optimization of Algebraic
//!   Transformations and Parallelization," OSDI 2022.
//! - Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
//!   Deep Learning," OSDI 2022.
//! - Liu et al., "Aceso: Efficient Parallel DNN Training through Iterative Bottleneck
//!   Alleviation," EuroSys 2024.
//! - Chen et al., "Centauri: Enabling Efficient Scheduling for Communication-Computation
//!   Overlap in Large Model Training via Communication Partitioning," ASPLOS 2024.
//! - Wang et al., "Domino: Eliminating Communication in LLM Training via Generic Tensor
//!   Slicing and Overlapping," arXiv:2409.15241, 2024.
//! - Zhu et al., "Mist: Efficient Distributed Training of Large Language Models via
//!   Memory-Parallelism Co-Optimization," EuroSys 2025.

pub mod comm_compute;
pub mod nano_chunk;
pub mod parallel_evolve;

use crate::eval::{evaluate_tier1, Tier1Outcome};
use crate::ir::plan::{
    BlockParallelSpec, EdgeLayoutSpec, PlanState, ScheduleSpec, SlackInsertionPolicy,
    StateResidency, UnitBinding, ValueLifecycle,
};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{ExecUnitKind, PlanError, TaskGraph};
use crate::seeds::default_compile_mode;
use crate::traits::{GraphRewriteRule, StrategyRegistry};
use rayon::prelude::*;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

/// Register all four built-in structural graph rewrite rules into `registry`.
pub fn register_default_rewrites(registry: &mut StrategyRegistry) {
    registry.register_rewrite(parallel_evolve::SubgraphParallelismEvolutionRewrite);
    registry.register_rewrite(parallel_evolve::DynamicStageCutRewrite);
    registry.register_rewrite(comm_compute::CommComputeCommutationRewrite);
    registry.register_rewrite(nano_chunk::NanoBatchChunkSplitRewrite);
}

/// Construct a single trivial replicated DDP starting [`PlanState`] across all cluster GPUs.
///
/// Every unit binds to all GPUs with `(dp_shard=1, dp_replicate=W, tp=1, sp=1, cp=1, ep=1)`,
/// every state is replicated (`shard_group_size = 1`), and every activation is `Keep`.
pub fn trivial_replicated_plan(graph: &TaskGraph, topology: &ClusterTopology) -> Option<PlanState> {
    let gpus = topology.gpu_devices();
    let w = gpus.len() as u32;
    if w == 0 || graph.units.is_empty() {
        return None;
    }
    let parallel = BlockParallelSpec::new(1, w, 1, 1, 1, 1);
    let unit_bindings: Vec<UnitBinding> = graph
        .units
        .iter()
        .enumerate()
        .map(|(uid, _)| UnitBinding {
            devices: gpus.clone(),
            parallel,
            compile_mode: default_compile_mode(graph, uid),
        })
        .collect();
    let edge_layouts = vec![EdgeLayoutSpec::default(); graph.values.len()];
    let state_residencies: Vec<StateResidency> = graph
        .states
        .iter()
        .map(|s| StateResidency {
            state_id: s.id,
            devices: gpus.clone(),
            shard_axes: if w > 1 {
                vec!["dp_replicate".to_string()]
            } else {
                Vec::new()
            },
            shard_group_size: 1,
            reshard_after_forward: false,
            cpu_offload: false,
            defer_grad_sync: false,
            prefetch_distance: 0,
        })
        .collect();
    let value_lifecycles = vec![ValueLifecycle::Keep; graph.values.len()];
    let unit_priority: Vec<i32> = graph
        .units
        .iter()
        .map(|u| {
            let lid = u.layer_id as i32;
            match u.kind {
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => 90_000 + lid * 8,
                ExecUnitKind::Forward | ExecUnitKind::Glue => 40_000 - lid * 8,
                ExecUnitKind::BackwardWeight => 85_000 + lid * 8,
                ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => -40_000 + lid * 8,
            }
        })
        .collect();

    Some(PlanState {
        seed_name: "trivial_replicated".to_string(),
        unit_bindings,
        edge_layouts,
        state_residencies,
        value_lifecycles,
        schedule: ScheduleSpec {
            unit_priority,
            mb_priority_slope: 100_000,
            max_active_microbatches: 1,
            defer_backward_weight: false,
            slack_insertion_policy: SlackInsertionPolicy::WorkConserving,
            staggered_optimizer: false,
            cuda_graph_segments: Vec::new(),
        },
    })
}

/// Output produced by [`RewriteEngine::evolve`].
#[derive(Debug, Clone)]
pub struct RewriteEvolutionResult {
    pub best_plan: PlanState,
    pub best_outcome: Tier1Outcome,
    pub initial_outcome: Tier1Outcome,
    pub candidates_evaluated: usize,
    pub rounds_executed: usize,
}

/// Standalone beam-search driver evolving a [`PlanState`] purely through [`GraphRewriteRule`]s.
pub struct RewriteEngine {
    rules: Vec<Box<dyn GraphRewriteRule>>,
}

impl RewriteEngine {
    /// Construct a `RewriteEngine` with all four default structural rewrite rules.
    pub fn with_default_rules() -> Self {
        let mut reg = StrategyRegistry::new();
        register_default_rewrites(&mut reg);
        Self {
            rules: reg.rewrites,
        }
    }

    /// Construct a `RewriteEngine` from an explicit list of rules (sorted by descending priority).
    pub fn from_rules(mut rules: Vec<Box<dyn GraphRewriteRule>>) -> Self {
        rules.sort_by(|a, b| b.priority().cmp(&a.priority()).then_with(|| a.name().cmp(b.name())));
        Self { rules }
    }

    /// Return the registered rewrite rules in priority order.
    pub fn rules(&self) -> &[Box<dyn GraphRewriteRule>] {
        &self.rules
    }

    /// Iteratively evolve `initial_plan` using only `self.rules` under Tier-1 evaluation.
    #[allow(clippy::too_many_arguments)]
    pub fn evolve(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        initial_plan: PlanState,
        num_rounds: usize,
        beam_width: usize,
        fragmentation_margin: f64,
    ) -> Result<RewriteEvolutionResult, PlanError> {
        graph.validate()?;
        topology.validate()?;

        let sig_of = |p: &PlanState| -> u64 {
            let raw = serde_json::to_string(p).unwrap_or_default();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            raw.hash(&mut h);
            h.finish()
        };

        let gpu_devs = topology.gpu_devices();
        let hbm_cap_f = gpu_devs
            .iter()
            .filter_map(|&d| topology.device_node(d).map(|n| n.mem_capacity_bytes))
            .max()
            .unwrap_or(1)
            .max(1) as f64;
        let max_peak = |o: &Tier1Outcome| -> u64 {
            gpu_devs
                .iter()
                .filter_map(|&d| o.metrics.per_device_peak_bytes.get(d as usize).copied())
                .max()
                .unwrap_or(o.metrics.bottleneck.memory_peak_bytes)
        };
        let sort_pool = |items: &mut Vec<(PlanState, Tier1Outcome)>| {
            items.sort_by(|a, b| {
                b.1.metrics
                    .feasible
                    .cmp(&a.1.metrics.feasible)
                    .then_with(|| {
                        if a.1.metrics.feasible {
                            let pa = max_peak(&a.1);
                            let pb = max_peak(&b.1);
                            let ka = a.1.metrics.objective_us
                                * (1.0 + 1e-3 * (pa as f64 / hbm_cap_f).clamp(0.0, 4.0));
                            let kb = b.1.metrics.objective_us
                                * (1.0 + 1e-3 * (pb as f64 / hbm_cap_f).clamp(0.0, 4.0));
                            ka.total_cmp(&kb).then_with(|| pa.cmp(&pb))
                        } else {
                            // Among infeasible candidates, prioritize lowest peak GPU memory so
                            // multi-step sharding/EP rewrites converge rapidly to feasibility.
                            max_peak(&a.1)
                                .cmp(&max_peak(&b.1))
                                .then_with(|| a.1.metrics.objective_us.total_cmp(&b.1.metrics.objective_us))
                        }
                    })
            });
        };

        let mut seen = HashSet::new();
        seen.insert(sig_of(&initial_plan));
        let initial_outcome = evaluate_tier1(graph, topology, oracle, &initial_plan, fragmentation_margin);
        let mut pool = vec![(initial_plan, initial_outcome.clone())];
        let mut total_evals = 1usize;
        let mut rounds_executed = 0usize;
        let width = beam_width.max(1);

        for _ in 0..num_rounds {
            rounds_executed += 1;
            sort_pool(&mut pool);
            let beam: Vec<(PlanState, Tier1Outcome)> = pool.iter().take(width).cloned().collect();

            let mut proposed = Vec::new();
            for (plan, outcome) in &beam {
                for rule in &self.rules {
                    for cand in rule.rewrite(graph, topology, oracle, plan, &outcome.metrics.bottleneck) {
                        if seen.insert(sig_of(&cand)) {
                            proposed.push(cand);
                        }
                    }
                }
            }
            if proposed.is_empty() {
                break;
            }

            let evals: Vec<(PlanState, Tier1Outcome)> = proposed
                .par_iter()
                .map(|p| {
                    let out = evaluate_tier1(graph, topology, oracle, p, fragmentation_margin);
                    (p.clone(), out)
                })
                .collect();
            total_evals += evals.len();
            pool.extend(evals);
            sort_pool(&mut pool);
            pool.truncate(width * 3);
        }

        sort_pool(&mut pool);
        let (best_plan, best_outcome) = pool.remove(0);
        Ok(RewriteEvolutionResult {
            best_plan,
            best_outcome,
            initial_outcome,
            candidates_evaluated: total_evals,
            rounds_executed,
        })
    }
}
