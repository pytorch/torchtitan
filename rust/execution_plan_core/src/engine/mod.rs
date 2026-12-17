// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Multi-fidelity Batch-Lazy optimization engine (`optimize_plan_batch_lazy`).
//!
//! # Purpose and Design Rationale
//! Orchestrates the complete open-closed Rust search funnel over [`StrategyRegistry`]:
//! 1. **Parallel Seed Generation**: Invokes all registered [`SeedGenerator`] plugins
//!    (26 built-in paradigms) across Rayon worker threads and deduplicates structurally
//!    identical [`PlanState`] candidates.
//! 2. **Tier-1 Deterministic Screening & Batch-Lazy Probe Discovery**: Evaluates every
//!    candidate via [`evaluate_tier1`], enforcing formal verification (semantics, two-level
//!    deadlock, unified-pool 2D strip packing) and collecting the deduplicated set of
//!    unmeasured [`ProbeKey`]s needed by top candidates so Python's `MeasurementOracle`
//!    can measure them in a single batched GPU pass.
//! 3. **ALNS Bottleneck-Guided Beam Search + Exact Subproblem Solvers**: Iteratively
//!    applies adaptive-weight [`MoveOperator`]s (12 moves) and budgeted
//!    [`SubproblemSolver`] passes (9 solvers, including `LayoutDpSolver` and
//!    `WaterfillMemorySolver`) within a strict `compile_budget_ms` wall-clock guard.
//! 4. **Tier-2 CRN Empirical Joint-Bootstrap Risk Scoring**: Evaluates the top
//!    `tier2_pool_size` feasible candidates via [`evaluate_tier2_crn`] using
//!    `J(x) = E[T_step] + cvar_weight * CVaR_95(T_step)` and emits the top-`top_k`
//!    immutable [`CompiledPlan`] artifacts with deterministic fingerprints.
//!
//! # Academic Background and Formal Definitions
//! - **Multi-Fidelity Adaptive Large Neighborhood Search (ALNS)**: Combines fast
//!   deterministic Tier-1 filtering with adaptive operator weights `w_m <- (1 - rho) w_m +
//!   rho * reward_m` and CRN variance-reduced Tier-2 Monte Carlo CVaR ranking, guaranteeing
//!   high-probability selection of risk-optimal execution plans under tight compile-time
//!   budgets.
//!
//! # Public API Overview
//! - [`calibrate`]: Topology-generic online mean and variance residual calibrator.
//! - [`SearchOptions`]: Tunable funnel parameters (iterations, beam width, CRN trials,
//!   CVaR weight, compile budget, fragmentation margin).
//! - [`OptimizationResult`]: Top-K verified [`CompiledPlan`]s, deduplicated missing
//!   [`ProbeKey`]s for Batch-Lazy probing, and search telemetry.
//! - [`build_default_registry`]: Assemble the default 26-seed / 12-move / 9-solver / 4-rewrite registry.
//! - [`collect_seed_missing_probes`]: Fast pass returning all `ProbeKey`s required by initial seeds.
//! - [`optimize_plan_batch_lazy`]: Run the full multi-fidelity Rust optimization funnel.
//!
//! # Example
//! ```rust
//! use execution_plan_core::engine::build_default_registry;
//!
//! let reg = build_default_registry();
//! assert_eq!(reg.seeds.len(), 26);
//! assert_eq!(reg.moves.len(), 12);
//! assert_eq!(reg.solvers.len(), 9);
//! assert_eq!(reg.rewrites.len(), 4);
//! ```
//!
//! # References
//! - Ropke and Pisinger, "An Adaptive Large Neighborhood Search Heuristic for the Pickup
//!   and Delivery Problem with Time Windows," Transportation Science, 2006.
//! - Rockafellar and Uryasev, "Optimization of Conditional Value-at-Risk," Journal of Risk,
//!   2000.

pub mod calibrate;

use crate::eval::{evaluate_tier1, evaluate_tier2_crn, Tier1Outcome};
use crate::ir::plan::{
    BlockCompileMode, BlockParallelSpec, CompiledPlan, PlanState, ValueLifecycle,
};
use crate::ir::probe::{OracleTable, ProbeKey, ProbeStatus};
use crate::ir::topology::ClusterTopology;
use crate::ir::{ExecUnitKind, PlanError, TaskGraph};
use crate::moves::register_default_moves;
use crate::rewrites::{register_default_rewrites, trivial_replicated_plan};
use crate::seeds::register_default_seeds;
use crate::solvers::register_default_solvers;
use crate::traits::StrategyRegistry;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::hash::{Hash, Hasher};
use std::time::Instant;

fn default_use_seeds() -> bool {
    true
}

/// Parameters controlling the Rust multi-fidelity optimization funnel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchOptions {
    pub num_iterations: usize,
    pub beam_width: usize,
    pub tier2_pool_size: usize,
    pub tier2_mc_trials: usize,
    pub top_k: usize,
    pub cvar_weight: f64,
    pub subproblem_budget_ms: u64,
    pub compile_budget_ms: u64,
    pub random_seed: u64,
    pub fragmentation_margin: f64,
    /// When `true`, initialize the search pool with registered `SeedGenerator`s; when `false`,
    /// initialize from a single trivial replicated plan and rely purely on `GraphRewriteRule`s.
    #[serde(default = "default_use_seeds")]
    pub use_seeds: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            num_iterations: 8,
            beam_width: 12,
            tier2_pool_size: 24,
            tier2_mc_trials: 32,
            top_k: 6,
            cvar_weight: 0.15,
            subproblem_budget_ms: 20,
            compile_budget_ms: 30_000,
            random_seed: 42,
            fragmentation_margin: 0.05,
            use_seeds: true,
        }
    }
}

/// Output of one Batch-Lazy Rust optimization pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationResult {
    pub top_plans: Vec<CompiledPlan>,
    pub missing_probes: Vec<ProbeKey>,
    pub total_candidates_evaluated: usize,
    pub feasible_candidates_found: usize,
    pub elapsed_ms: u64,
}

/// Assemble the default Open-Closed registry containing all 26 seeds, 12 moves, 9 solvers, and 4 rewrites.
pub fn build_default_registry() -> StrategyRegistry {
    let mut reg = StrategyRegistry::new();
    register_default_seeds(&mut reg);
    register_default_moves(&mut reg);
    register_default_solvers(&mut reg);
    register_default_rewrites(&mut reg);
    reg
}

fn plan_signature(plan: &PlanState) -> u64 {
    let json = serde_json::to_string(plan).unwrap_or_default();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    json.hash(&mut hasher);
    hasher.finish()
}

fn plan_fingerprint(graph: &TaskGraph, plan: &PlanState) -> String {
    let mut h1 = std::collections::hash_map::DefaultHasher::new();
    graph.shape_bucket_key.hash(&mut h1);
    let sig = plan_signature(plan);
    sig.hash(&mut h1);
    format!("{:016x}", h1.finish())
}

fn repair_unsupported_compile_modes(
    graph: &TaskGraph,
    oracle: &OracleTable,
    plans: &mut [PlanState],
) {
    let mut unsupported: HashSet<(u32, ExecUnitKind, BlockParallelSpec, String, BlockCompileMode)> =
        HashSet::new();
    for (key, rec) in &oracle.records {
        if rec.status == ProbeStatus::Unsupported {
            if let ProbeKey::BlockExec {
                archetype_id,
                kind,
                parallel,
                remat_mode,
                compile_mode,
                ..
            } = key
            {
                if *compile_mode != BlockCompileMode::ExplicitPythonOp {
                    let mut p = *parallel;
                    p.dp_shard = 1;
                    p.dp_replicate = 1;
                    unsupported.insert((*archetype_id, *kind, p, remat_mode.clone(), *compile_mode));
                }
            }
        }
    }
    if unsupported.is_empty() {
        return;
    }
    for plan in plans.iter_mut() {
        let defer_bw = plan.schedule.defer_backward_weight;
        let mut demoted_archs: HashSet<(u32, BlockParallelSpec, BlockCompileMode)> = HashSet::new();
        for (uid, binding) in plan.unit_bindings.iter().enumerate() {
            let Some(unit) = graph.units.get(uid) else {
                continue;
            };
            let lifecycle_src = unit.paired_forward.unwrap_or(unit.id) as usize;
            let remat_mode = graph.units[lifecycle_src]
                .outputs
                .first()
                .map(|&vid| match &plan.value_lifecycles[vid as usize] {
                    ValueLifecycle::Recompute => "full".to_string(),
                    ValueLifecycle::SelectiveRemat { mode }
                    | ValueLifecycle::BubbleRemat { mode } => mode.clone(),
                    _ => "none".to_string(),
                })
                .unwrap_or_else(|| "none".to_string());
            let has_paired_bw = unit.kind == ExecUnitKind::BackwardInput
                && unit.paired_forward.is_some()
                && graph.units.iter().any(|o| {
                    o.paired_forward == unit.paired_forward
                        && o.kind == ExecUnitKind::BackwardWeight
                });
            let eff_kind = if !defer_bw && has_paired_bw {
                ExecUnitKind::BackwardCombined
            } else {
                unit.kind
            };
            let mut probe_par = binding.parallel;
            probe_par.dp_shard = 1;
            probe_par.dp_replicate = 1;
            if unsupported.contains(&(
                unit.archetype_id,
                eff_kind,
                probe_par,
                remat_mode,
                binding.compile_mode,
            )) {
                demoted_archs.insert((unit.archetype_id, probe_par, binding.compile_mode));
            }
        }
        if demoted_archs.is_empty() {
            continue;
        }
        for (uid, binding) in plan.unit_bindings.iter_mut().enumerate() {
            if let Some(unit) = graph.units.get(uid) {
                let mut probe_par = binding.parallel;
                probe_par.dp_shard = 1;
                probe_par.dp_replicate = 1;
                if demoted_archs.contains(&(unit.archetype_id, probe_par, binding.compile_mode)) {
                    binding.compile_mode = BlockCompileMode::ExplicitPythonOp;
                }
            }
        }
    }
}

fn dedup_plans(plans: Vec<PlanState>, seen: &mut HashSet<u64>) -> Vec<PlanState> {
    let mut unique = Vec::new();
    for p in plans {
        let sig = plan_signature(&p);
        if seen.insert(sig) {
            unique.push(p);
        }
    }
    unique
}

/// Generate all registered seeds and return the deduplicated set of missing `ProbeKey`s.
pub fn collect_seed_missing_probes(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    oracle: &OracleTable,
    registry: &StrategyRegistry,
    fragmentation_margin: f64,
) -> Result<Vec<ProbeKey>, PlanError> {
    graph.validate()?;
    topology.validate()?;

    let mut seen = HashSet::new();
    let mut raw_seeds: Vec<PlanState> = registry
        .seeds
        .par_iter()
        .flat_map(|s| s.generate(graph, topology, oracle))
        .collect();
    repair_unsupported_compile_modes(graph, oracle, &mut raw_seeds);
    let unique = dedup_plans(raw_seeds, &mut seen);

    let per_plan_missing: Vec<BTreeSet<ProbeKey>> = unique
        .par_iter()
        .map(|p| evaluate_tier1(graph, topology, oracle, p, fragmentation_margin).missing_probes)
        .collect();

    let mut merged = BTreeSet::new();
    for set in per_plan_missing {
        merged.extend(set);
    }
    Ok(merged.into_iter().collect())
}

/// Run the full multi-fidelity Batch-Lazy optimization funnel and return Top-K `CompiledPlan`s.
pub fn optimize_plan_batch_lazy(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    oracle: &OracleTable,
    registry: &StrategyRegistry,
    opts: &SearchOptions,
) -> Result<OptimizationResult, PlanError> {
    graph.validate()?;
    topology.validate()?;

    let wall_start = Instant::now();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut all_missing: BTreeSet<ProbeKey> = BTreeSet::new();
    let mut total_evals: usize = 0;

    // Step 1: Parallel seed generation across registered SeedGenerators (or a single trivial
    // replicated starting plan when `opts.use_seeds == false` for pure-rewrite search).
    let mut raw_seeds: Vec<PlanState> = if opts.use_seeds && !registry.seeds.is_empty() {
        registry
            .seeds
            .par_iter()
            .flat_map(|seed| seed.generate(graph, topology, oracle))
            .collect()
    } else {
        trivial_replicated_plan(graph, topology).into_iter().collect()
    };
    repair_unsupported_compile_modes(graph, oracle, &mut raw_seeds);
    let seed_plans = dedup_plans(raw_seeds, &mut seen);

    let eval_batch = |batch: &[PlanState]| -> Vec<(PlanState, Tier1Outcome)> {
        batch
            .par_iter()
            .map(|p| {
                let out = evaluate_tier1(graph, topology, oracle, p, opts.fragmentation_margin);
                (p.clone(), out)
            })
            .collect()
    };

    let mut pool: Vec<(PlanState, Tier1Outcome)> = eval_batch(&seed_plans);
    total_evals += pool.len();
    for (_, out) in &pool {
        all_missing.extend(out.missing_probes.iter().cloned());
    }

    // Repair promising infeasible seeds once via WaterfillMemorySolver / LynxBubbleRematSolver:
    // - If no seed is feasible yet, repair the lowest-peak-memory seeds first (e.g. EP/FSDP/PP)
    //   so 280B-750B models always find feasible partial-offload starts.
    // - If feasible seeds exist, also repair any infeasible seed whose optimistic latency beats
    //   the best feasible seed (e.g., `pipe2_ep8` needing partial CPU offload beating full-offload
    //   `pipe_cpu_offload_pp16`, or `fsdp2_zero2_nosync` needing 1-2 remat layers beating ZeRO-3).
    let best_feasible_obj = pool
        .iter()
        .filter(|(_, o)| o.metrics.feasible)
        .map(|(_, o)| o.metrics.objective_us)
        .fold(f64::INFINITY, f64::min);

    let gpu_devs = topology.gpu_devices();
    let gpu_peak = |o: &Tier1Outcome| -> u64 {
        gpu_devs
            .iter()
            .filter_map(|&d| o.metrics.per_device_peak_bytes.get(d as usize).copied())
            .max()
            .unwrap_or_else(|| {
                if o.metrics.bottleneck.memory_peak_bytes > 0 {
                    o.metrics.bottleneck.memory_peak_bytes
                } else {
                    u64::MAX
                }
            })
    };

    let mut repair_order: Vec<usize> = pool
        .iter()
        .enumerate()
        .filter(|(_, (_, o))| {
            !o.metrics.feasible
                && (!best_feasible_obj.is_finite()
                    || o.metrics.objective_us < best_feasible_obj)
        })
        .map(|(idx, _)| idx)
        .collect();

    if !repair_order.is_empty() {
        let mut repair_targets: Vec<usize> = Vec::new();
        if !best_feasible_obj.is_finite() {
            repair_order.sort_by_key(|&idx| gpu_peak(&pool[idx].1));
            repair_targets.extend(repair_order.into_iter().take(opts.beam_width.max(8)));
        } else {
            // Stratified parallelism-family diversity repair: pick the fastest infeasible seed
            // from EACH distinct `(pp_stages, max_ep, max_tp)` family (so high-throughput EP/DP
            // seeds like `moe_ep8_fsdp` are never crowded out by multiple infeasible DDP/ZeRO-2
            // variants), plus top tightest-memory seeds for balanced coverage across paradigms.
            let mut by_speed = repair_order.clone();
            by_speed.sort_by(|&a, &b| {
                pool[a]
                    .1
                    .metrics
                    .objective_us
                    .total_cmp(&pool[b].1.metrics.objective_us)
                    .then_with(|| gpu_peak(&pool[a].1).cmp(&gpu_peak(&pool[b].1)))
            });
            let mut seen_families: HashSet<(usize, u32, u32)> = HashSet::new();
            for &idx in &by_speed {
                let p = &pool[idx].0;
                let stage_groups: HashSet<&[u32]> = p
                    .unit_bindings
                    .iter()
                    .map(|b| b.devices.as_slice())
                    .collect();
                let max_ep = p
                    .unit_bindings
                    .iter()
                    .map(|b| b.parallel.ep)
                    .max()
                    .unwrap_or(1);
                let max_tp = p
                    .unit_bindings
                    .iter()
                    .map(|b| b.parallel.tp)
                    .max()
                    .unwrap_or(1);
                let fam = (stage_groups.len(), max_ep, max_tp);
                if seen_families.insert(fam) {
                    repair_targets.push(idx);
                    if repair_targets.len() >= 10 {
                        break;
                    }
                }
            }
            let mut by_mem = repair_order;
            by_mem.sort_by_key(|&idx| gpu_peak(&pool[idx].1));
            for idx in by_mem.into_iter().take(4) {
                if !repair_targets.contains(&idx) {
                    repair_targets.push(idx);
                }
            }
        }
        let repaired: Vec<PlanState> = repair_targets
            .par_iter()
            .flat_map(|&idx| {
                let (p, o) = &pool[idx];
                let mut local = Vec::new();
                for solver in &registry.solvers {
                    if solver.name() == "waterfill_memory" || solver.name() == "lynx_bubble_remat" {
                        if let Some(rp) = solver.refine(
                            graph,
                            topology,
                            oracle,
                            p,
                            &o.metrics.bottleneck,
                            opts.fragmentation_margin,
                            opts.subproblem_budget_ms.max(500),
                        ) {
                            local.push(rp);
                        }
                    }
                }
                local
            })
            .collect();
        let uniq_rep = dedup_plans(repaired, &mut seen);
        let rep_eval = eval_batch(&uniq_rep);
        total_evals += rep_eval.len();
        for (_, out) in &rep_eval {
            all_missing.extend(out.missing_probes.iter().cloned());
        }
        pool.extend(rep_eval);
    }

    let hbm_cap_f = topology
        .gpu_devices()
        .into_iter()
        .filter_map(|d| topology.device_node(d).map(|n| n.mem_capacity_bytes))
        .max()
        .unwrap_or(1)
        .max(1) as f64;
    let max_peak_of = |peaks: &[u64]| -> u64 { peaks.iter().copied().max().unwrap_or(0) };
    // Strict total order: fold a small HBM-utilization tie-break (0.1% per full HBM) into a
    // scalar key so equal-latency plans strictly prefer lower peak memory without breaking
    // sort transitivity.
    let rank_key = |obj_us: f64, peaks: &[u64]| -> (f64, u64) {
        let peak = max_peak_of(peaks);
        let mem_frac = (peak as f64 / hbm_cap_f).clamp(0.0, 4.0);
        let penalized = if obj_us.is_finite() {
            obj_us * (1.0 + 1e-3 * mem_frac)
        } else {
            f64::INFINITY
        };
        (penalized, peak)
    };
    let cmp_obj_then_mem = |oa: f64, pa: &[u64], ob: f64, pb: &[u64]| -> std::cmp::Ordering {
        let (ka, ma) = rank_key(oa, pa);
        let (kb, mb) = rank_key(ob, pb);
        ka.total_cmp(&kb)
            .then_with(|| ma.cmp(&mb))
            .then_with(|| oa.total_cmp(&ob))
    };

    let sort_pool = |items: &mut Vec<(PlanState, Tier1Outcome)>| {
        items.sort_by(|a, b| {
            b.1.metrics
                .feasible
                .cmp(&a.1.metrics.feasible)
                .then_with(|| {
                    if a.1.metrics.feasible {
                        cmp_obj_then_mem(
                            a.1.metrics.objective_us,
                            &a.1.metrics.per_device_peak_bytes,
                            b.1.metrics.objective_us,
                            &b.1.metrics.per_device_peak_bytes,
                        )
                    } else {
                        gpu_peak(&a.1).cmp(&gpu_peak(&b.1)).then_with(|| {
                            a.1.metrics
                                .objective_us
                                .total_cmp(&b.1.metrics.objective_us)
                        })
                    }
                })
        });
    };

    sort_pool(&mut pool);
    let mut move_weights = vec![1.0f64; registry.moves.len()];

    // Step 2: Iterative graph-rewrite expansion + ALNS bottleneck-guided beam search + exact solvers.
    for iter in 0..opts.num_iterations {
        if wall_start.elapsed().as_millis() as u64 >= opts.compile_budget_ms {
            break;
        }
        let beam: Vec<(PlanState, Tier1Outcome)> =
            pool.iter().take(opts.beam_width).cloned().collect();
        if beam.is_empty() {
            break;
        }
        let best_before = beam[0].1.metrics.objective_us;

        // 2a. Apply structural GraphRewriteRules across the beam (in descending priority order).
        if !registry.rewrites.is_empty() {
            let mut rewrite_raw: Vec<PlanState> = Vec::new();
            for (plan, outcome) in &beam {
                for rule in &registry.rewrites {
                    for cand in
                        rule.rewrite(graph, topology, oracle, plan, &outcome.metrics.bottleneck)
                    {
                        rewrite_raw.push(cand);
                    }
                }
            }
            repair_unsupported_compile_modes(graph, oracle, &mut rewrite_raw);
            let uniq_rewrites = dedup_plans(rewrite_raw, &mut seen);
            if !uniq_rewrites.is_empty() {
                let rw_eval = eval_batch(&uniq_rewrites);
                total_evals += rw_eval.len();
                for (_, out) in &rw_eval {
                    all_missing.extend(out.missing_probes.iter().cloned());
                }
                pool.extend(rw_eval);
            }
        }

        // 2b. Propose ALNS neighborhood moves across beam.
        let mut proposed: Vec<(usize, PlanState)> = Vec::new();
        for (plan, outcome) in &beam {
            for (m_idx, mv) in registry.moves.iter().enumerate() {
                if move_weights[m_idx] < 0.15 && iter % 2 == 1 {
                    continue;
                }
                for cand in mv.propose(graph, topology, oracle, plan, &outcome.metrics.bottleneck) {
                    proposed.push((m_idx, cand));
                }
            }
        }

        let mut dedup_moves: Vec<(usize, PlanState)> = Vec::new();
        for (m_idx, cand) in proposed {
            if seen.insert(plan_signature(&cand)) {
                dedup_moves.push((m_idx, cand));
            }
        }

        let move_evals: Vec<(usize, PlanState, Tier1Outcome)> = dedup_moves
            .par_iter()
            .map(|(m_idx, p)| {
                let out = evaluate_tier1(graph, topology, oracle, p, opts.fragmentation_margin);
                (*m_idx, p.clone(), out)
            })
            .collect();
        total_evals += move_evals.len();

        for (m_idx, p, out) in move_evals {
            all_missing.extend(out.missing_probes.iter().cloned());
            if out.metrics.feasible && out.metrics.objective_us + 1e-3 < best_before {
                move_weights[m_idx] = (move_weights[m_idx] * 0.7 + 0.6).min(3.0);
            } else {
                move_weights[m_idx] = (move_weights[m_idx] * 0.92).max(0.1);
            }
            pool.push((p, out));
        }

        // Exact subproblem solvers on top-2 beam incumbents every 2 iterations (and final iter).
        if iter % 2 == 0 || iter + 1 == opts.num_iterations {
            sort_pool(&mut pool);
            let anchors: Vec<(PlanState, Tier1Outcome)> = pool.iter().take(2).cloned().collect();
            let mut refined_raw = Vec::new();
            for (plan, outcome) in &anchors {
                for solver in &registry.solvers {
                    if wall_start.elapsed().as_millis() as u64 >= opts.compile_budget_ms {
                        break;
                    }
                    if let Some(rp) = solver.refine(
                        graph,
                        topology,
                        oracle,
                        plan,
                        &outcome.metrics.bottleneck,
                        opts.fragmentation_margin,
                        opts.subproblem_budget_ms,
                    ) {
                        refined_raw.push(rp);
                    }
                }
            }
            let uniq_ref = dedup_plans(refined_raw, &mut seen);
            let ref_eval = eval_batch(&uniq_ref);
            total_evals += ref_eval.len();
            for (_, out) in &ref_eval {
                all_missing.extend(out.missing_probes.iter().cloned());
            }
            pool.extend(ref_eval);
        }

        sort_pool(&mut pool);
        pool.truncate(opts.tier2_pool_size.max(opts.beam_width) * 2);
    }

    sort_pool(&mut pool);
    let feasible_pool: Vec<(PlanState, Tier1Outcome)> = pool
        .into_iter()
        .filter(|(_, o)| o.metrics.feasible)
        .collect();
    let feasible_count = feasible_pool.len();

    // Step 3: Tier-2 CRN empirical joint-bootstrap evaluation (`E[T] + lambda * CVaR_95(T)`).
    let tier2_candidates: Vec<PlanState> = feasible_pool
        .into_iter()
        .take(opts.tier2_pool_size)
        .map(|(p, _)| p)
        .collect();

    let mut ranked_compiled: Vec<CompiledPlan> = tier2_candidates
        .par_iter()
        .map(|p| {
            let out = evaluate_tier2_crn(
                graph,
                topology,
                oracle,
                p,
                opts.tier2_mc_trials,
                opts.cvar_weight,
                opts.random_seed,
                opts.fragmentation_margin,
            );
            CompiledPlan {
                fingerprint: plan_fingerprint(graph, p),
                plan: p.clone(),
                metrics: out.metrics,
                timeline: out.timeline,
                memory_offsets: out.memory_offsets,
                unified_pool_bytes_per_device: out.unified_pool_bytes_per_device,
            }
        })
        .filter(|cp| cp.metrics.feasible)
        .collect();

    ranked_compiled.sort_by(|a, b| {
        cmp_obj_then_mem(
            a.metrics.objective_us,
            &a.metrics.per_device_peak_bytes,
            b.metrics.objective_us,
            &b.metrics.per_device_peak_bytes,
        )
    });
    ranked_compiled.truncate(opts.top_k);

    Ok(OptimizationResult {
        top_plans: ranked_compiled,
        missing_probes: all_missing.into_iter().collect(),
        total_candidates_evaluated: total_evals,
        feasible_candidates_found: feasible_count,
        elapsed_ms: wall_start.elapsed().as_millis() as u64,
    })
}
