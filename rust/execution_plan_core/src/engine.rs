// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! High-performance multi-threaded Level-2 optimization engine.
//!
//! Executes a three-stage multi-fidelity optimization funnel parallelized via Rayon:
//! 1. Parallel Portfolio Seed Generation + Factorized Cross-Seed Crossover.
//! 2. Bottleneck-Guided ALNS / Iterative Local Search + Subproblem Solver Refinement
//!    scored in microseconds by Tier-1 deterministic evaluation.
//! 3. Tier-2 Stochastic Monte-Carlo CRN ranking producing a diversity-aware Pareto Top-K
//!    for Tier-3 real-cluster micro-probe validation and residual calibration.

use crate::eval::{evaluate_tier1, evaluate_tier2_monte_carlo};
use crate::ir::{HardwareProfile, PlanError, TaskGraph};
use crate::plan::{CompiledExecutionPlan, EvalMetrics, PlanState, ScheduledOp};
use crate::traits::StrategyRegistry;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Configuration knobs for the multi-fidelity Rust search engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchConfig {
    pub num_iterations: usize,
    pub beam_width: usize,
    pub tier2_pool_size: usize,
    pub tier2_mc_trials: usize,
    pub top_k: usize,
    /// Risk-aversion weight lambda in objective: E[T_step] + lambda * CVaR_90(T_step).
    pub cvar_weight: f64,
    pub subproblem_budget_ms: u64,
    pub random_seed: u64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            num_iterations: 12,
            beam_width: 16,
            tier2_pool_size: 48,
            tier2_mc_trials: 32,
            top_k: 6,
            cvar_weight: 0.15,
            subproblem_budget_ms: 25,
            random_seed: 42,
        }
    }
}

/// Scored candidate retained in the multi-fidelity search archive.
#[derive(Debug, Clone)]
struct ScoredCandidate {
    plan: PlanState,
    metrics: EvalMetrics,
    timeline: Vec<ScheduledOp>,
    signature: u64,
}

/// Structural hash used for deduplication and diversity-aware Top-K selection.
fn plan_signature(plan: &PlanState) -> u64 {
    let mut h = DefaultHasher::new();
    plan.unit_devices.hash(&mut h);
    for sh in &plan.state_homes {
        sh.state_id.hash(&mut h);
        sh.layout.hash(&mut h);
        sh.devices.hash(&mut h);
    }
    plan.value_policies.hash(&mut h);
    plan.max_active_microbatches.hash(&mut h);
    plan.defer_backward_weight.hash(&mut h);
    plan.unit_priority.hash(&mut h);
    h.finish()
}

/// Coarse layout signature (ignoring priority micro-tweaks) to preserve structural diversity in Top-K.
fn coarse_signature(plan: &PlanState) -> u64 {
    let mut h = DefaultHasher::new();
    plan.unit_devices.hash(&mut h);
    for sh in &plan.state_homes {
        sh.layout.hash(&mut h);
        sh.devices.hash(&mut h);
    }
    plan.value_policies.hash(&mut h);
    h.finish()
}

/// Scalarized score with heavy penalty for memory infeasibility so infeasible seeds can still
/// be repaired by memory-reducing moves in early iterations.
#[inline]
fn candidate_score(metrics: &EvalMetrics, cvar_weight: f64) -> f64 {
    let time_obj = metrics.expected_step_us + cvar_weight * metrics.cvar90_step_us;
    if metrics.feasible {
        time_obj
    } else {
        let over_ratio = (metrics.bottleneck.memory_peak_bytes as f64)
            / (metrics.bottleneck.memory_limit_bytes.max(1) as f64);
        1e12 + (over_ratio - 1.0).max(0.0) * 1e12 + time_obj
    }
}

/// Factorized crossover combining `(placement + state_home devices + timing)` from parent A
/// with `(value_policies + compatible state_home layout)` from parent B.
fn factorized_crossover(a: &PlanState, b: &PlanState) -> PlanState {
    let mut child = a.clone();
    child.seed_name = format!("xover({}+{})", a.seed_name, b.seed_name);
    child.value_policies = b.value_policies.clone();
    for (c_sh, b_sh) in child.state_homes.iter_mut().zip(b.state_homes.iter()) {
        if c_sh.devices.len() > 1
            && matches!(
                b_sh.layout,
                crate::plan::StateLayout::ShardedFsdp | crate::plan::StateLayout::ReplicatedDdp
            )
        {
            c_sh.layout = b_sh.layout;
        }
    }
    child
}

/// Run the full multi-threaded optimization funnel and return the Top-K diverse Pareto plans.
pub fn optimize_plans(
    graph: &TaskGraph,
    hw: &HardwareProfile,
    registry: &StrategyRegistry,
    config: &SearchConfig,
    fingerprint: &str,
) -> Result<Vec<CompiledExecutionPlan>, PlanError> {
    graph.validate()?;
    hw.validate()?;

    // 1. Parallel Portfolio Seed Generation.
    let mut raw_seeds: Vec<PlanState> = registry
        .seeds
        .par_iter()
        .flat_map(|gen| gen.generate(graph, hw))
        .collect();

    if raw_seeds.is_empty() {
        return Err(PlanError::NoFeasiblePlan(
            "SeedGenerator registry produced zero initial candidates".to_string(),
        ));
    }

    // Add factorized cross-seed hybrids across top distinct seed families.
    let seed_count = raw_seeds.len().min(12);
    let mut hybrids = Vec::new();
    for i in 0..seed_count {
        for j in (i + 1)..seed_count {
            if raw_seeds[i].seed_name != raw_seeds[j].seed_name {
                hybrids.push(factorized_crossover(&raw_seeds[i], &raw_seeds[j]));
            }
        }
    }
    raw_seeds.extend(hybrids);

    // 2. Tier-1 Parallel Evaluation of Seed Pool.
    let mut seen = HashSet::<u64>::new();
    let eval_batch = |batch: Vec<PlanState>, seen_set: &mut HashSet<u64>| -> Vec<ScoredCandidate> {
        let unique: Vec<(u64, PlanState)> = batch
            .into_iter()
            .filter_map(|p| {
                let sig = plan_signature(&p);
                if seen_set.insert(sig) {
                    Some((sig, p))
                } else {
                    None
                }
            })
            .collect();

        unique
            .into_par_iter()
            .filter_map(|(sig, plan)| {
                let (metrics, timeline) = evaluate_tier1(graph, hw, &plan).ok()?;
                Some(ScoredCandidate {
                    plan,
                    metrics,
                    timeline,
                    signature: sig,
                })
            })
            .collect()
    };

    let mut archive = eval_batch(raw_seeds, &mut seen);
    if archive.is_empty() {
        return Err(PlanError::NoFeasiblePlan(
            "all seed candidates failed static/deadlock verification".to_string(),
        ));
    }
    archive.sort_by(|a, b| {
        candidate_score(&a.metrics, config.cvar_weight)
            .total_cmp(&candidate_score(&b.metrics, config.cvar_weight))
    });

    // 2b. Repair the fastest memory-infeasible base schedules via SubproblemSolvers (e.g.
    // continuous multi-device water-filling on `fsdp2_full` / `tawpipe_janus` when HBM is exceeded)
    // before feasible seeds crowd them out of the beam.
    let mut fast_infeasible: Vec<&ScoredCandidate> = archive
        .iter()
        .filter(|c| !c.metrics.feasible)
        .collect();
    fast_infeasible.sort_by(|a, b| {
        a.metrics
            .expected_step_us
            .total_cmp(&b.metrics.expected_step_us)
    });
    let repaired_infeasible: Vec<PlanState> = fast_infeasible
        .into_iter()
        .take(6)
        .collect::<Vec<_>>()
        .par_iter()
        .flat_map(|cand| {
            let mut local = Vec::new();
            for solver in &registry.solvers {
                if let Some(refined) = solver.refine(
                    graph,
                    hw,
                    &cand.plan,
                    &cand.metrics.bottleneck,
                    config.subproblem_budget_ms,
                ) {
                    local.push(refined);
                }
            }
            local
        })
        .collect();
    if !repaired_infeasible.is_empty() {
        let scored_rep = eval_batch(repaired_infeasible, &mut seen);
        archive.extend(scored_rep);
        archive.sort_by(|a, b| {
            candidate_score(&a.metrics, config.cvar_weight)
                .total_cmp(&candidate_score(&b.metrics, config.cvar_weight))
        });
    }

    // 3. Bottleneck-Guided ALNS + Subproblem Solver Iterative Refinement.
    for _iter in 0..config.num_iterations {
        let parents: Vec<&ScoredCandidate> = archive.iter().take(config.beam_width).collect();

        // Generate targeted bottleneck moves in parallel across all beam parents and operators.
        let mut proposals: Vec<PlanState> = parents
            .par_iter()
            .flat_map(|cand| {
                let mut local = Vec::new();
                for mv in &registry.moves {
                    local.extend(mv.propose(graph, hw, &cand.plan, &cand.metrics.bottleneck));
                }
                for solver in &registry.solvers {
                    if let Some(refined) = solver.refine(
                        graph,
                        hw,
                        &cand.plan,
                        &cand.metrics.bottleneck,
                        config.subproblem_budget_ms,
                    ) {
                        local.push(refined);
                    }
                }
                local
            })
            .collect();

        // Add elite crossover between top-2 diverse parents.
        if parents.len() >= 2 {
            proposals.push(factorized_crossover(&parents[0].plan, &parents[1].plan));
            proposals.push(factorized_crossover(&parents[1].plan, &parents[0].plan));
        }

        let new_scored = eval_batch(proposals, &mut seen);
        if new_scored.is_empty() {
            break;
        }
        archive.extend(new_scored);
        archive.sort_by(|a, b| {
            candidate_score(&a.metrics, config.cvar_weight)
                .total_cmp(&candidate_score(&b.metrics, config.cvar_weight))
        });
        archive.truncate((config.tier2_pool_size * 4).max(config.beam_width * 2));
    }

    // 4. Tier-2 Stochastic Monte-Carlo CRN Re-Ranking over the Tier-1 Survivor Pool.
    let tier2_pool: Vec<ScoredCandidate> = archive
        .into_iter()
        .take(config.tier2_pool_size)
        .collect();

    let mut reranked: Vec<ScoredCandidate> = tier2_pool
        .into_par_iter()
        .filter_map(|cand| {
            let (metrics, timeline) = evaluate_tier2_monte_carlo(
                graph,
                hw,
                &cand.plan,
                config.tier2_mc_trials,
                config.random_seed,
            )
            .ok()?;
            Some(ScoredCandidate {
                plan: cand.plan,
                metrics,
                timeline,
                signature: cand.signature,
            })
        })
        .collect();

    reranked.sort_by(|a, b| {
        candidate_score(&a.metrics, config.cvar_weight)
            .total_cmp(&candidate_score(&b.metrics, config.cvar_weight))
    });

    // 5. Diversity-Aware Pareto Top-K Selection (prioritize feasible plans with distinct structures).
    let mut selected: Vec<CompiledExecutionPlan> = Vec::new();
    let mut seen_coarse = HashSet::<u64>::new();

    // First pass: pick best feasible plans with distinct coarse layouts.
    for cand in &reranked {
        if selected.len() >= config.top_k {
            break;
        }
        if !cand.metrics.feasible {
            continue;
        }
        let csig = coarse_signature(&cand.plan);
        if seen_coarse.insert(csig) {
            selected.push(CompiledExecutionPlan {
                fingerprint: fingerprint.to_string(),
                plan: cand.plan.clone(),
                metrics: cand.metrics.clone(),
                timeline: cand.timeline.clone(),
            });
        }
    }

    // Second pass: fill remaining Top-K slots with best remaining feasible (or least-infeasible) plans.
    let mut seen_exact: HashSet<u64> = selected.iter().map(|c| plan_signature(&c.plan)).collect();
    for cand in reranked {
        if selected.len() >= config.top_k {
            break;
        }
        if seen_exact.insert(cand.signature) {
            selected.push(CompiledExecutionPlan {
                fingerprint: fingerprint.to_string(),
                plan: cand.plan,
                metrics: cand.metrics,
                timeline: cand.timeline,
            });
        }
    }

    if selected.is_empty() {
        return Err(PlanError::NoFeasiblePlan(
            "no candidates survived Tier-2 stochastic ranking".to_string(),
        ));
    }

    Ok(selected)
}
