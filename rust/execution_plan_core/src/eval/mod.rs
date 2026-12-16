// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Multi-fidelity Tier-1 deterministic and Tier-2 empirical joint-bootstrap CRN evaluator.
//!
//! # Purpose and Design Rationale
//! Implements the evaluation funnel for the Stochastic Graph-to-Topology Compilation Problem:
//! - **Tier-1 ([`evaluate_tier1`])**: Runs deterministic shared-link flow simulation,
//!   invokes the full formal verification gate ([`crate::verify::verify_plan`]), returns
//!   compile-time unified memory offsets, and collects any missing [`ProbeKey`]s for
//!   Batch-Lazy GPU measurement.
//! - **Tier-2 ([`evaluate_tier2_crn`])**: Runs `num_trials` Common Random Numbers (CRN)
//!   Monte Carlo trials drawing directly from empirical `ProbeRecord` samples and
//!   bootstrap-resampling complete [`JointStepSnapshot`] vectors (preserving cross-layer
//!   MoE skew and cross-rank hardware straggler correlations with zero parametric assumptions),
//!   scoring each feasible plan by `J(x) = E[T_step] + cvar_weight * CVaR_95(T_step)`.
//!
//! # Academic Background and Formal Definitions
//! - **Common Random Numbers (CRN)**: Using an identical PRNG seed sequence across competing
//!   plans positively correlates their Monte Carlo noise, sharply reducing variance in
//!   pairwise ranking comparisons `J(x_1) - J(x_2)`.
//! - **Empirical Conditional Value-at-Risk (`CVaR_95`)**: Given sorted trial step times
//!   `T_(1) <= ... <= T_(K)`, `p95 = T_(ceil(0.95 K))` and `CVaR_95` is the mean of all
//!   trials at or above `p95`.
//!
//! # Public API Overview
//! - Submodules: [`flow_sim`], [`bottleneck`].
//! - [`Tier1Outcome`]: Complete deterministic evaluation, verification status, timeline,
//!   unified pool offsets, and deduplicated missing [`ProbeKey`] set.
//! - [`evaluate_tier1`]: Deterministic flow simulation + formal verification gate.
//! - [`evaluate_tier2_crn`]: Parallel Rayon CRN Monte Carlo risk evaluation (`E + lambda*CVaR_95`).
//!
//! # Example
//! ```rust
//! use execution_plan_core::eval::evaluate_tier1;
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
//!     wave: WaveTemplate::new(2, 32),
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
//!         unit_priority: vec![0], mb_priority_slope: 0, max_active_microbatches: 2,
//!         defer_backward_weight: false,
//!         slack_insertion_policy: SlackInsertionPolicy::WorkConserving,
//!         staggered_optimizer: false,
//!         cuda_graph_segments: vec![],
//!     },
//! };
//! let out = evaluate_tier1(&g, &topo, &OracleTable::new(), &plan, 0.05);
//! assert!(out.metrics.feasible);
//! ```
//!
//! # References
//! - Rockafellar and Uryasev, "Optimization of Conditional Value-at-Risk," Journal of Risk,
//!   2000.
//! - Efron, "Bootstrap Methods: Another Look at the Jackknife," Annals of Statistics, 1979.
//! - Law, "Simulation Modeling and Analysis" (Common Random Numbers variance reduction),
//!   5th ed., McGraw-Hill, 2015.

pub mod bottleneck;
pub mod flow_sim;

use crate::eval::bottleneck::build_bottleneck_report;
use crate::eval::flow_sim::{simulate_flow_timeline, SplitMix64};
use crate::ir::plan::{EvalMetrics, MemoryOffset, PlanState, ScheduledOp};
use crate::ir::probe::{EmpiricalDistribution, OracleTable, ProbeKey};
use crate::ir::topology::ClusterTopology;
use crate::ir::{PlanError, TaskGraph};
use crate::verify::verify_plan;
use rayon::prelude::*;
use std::collections::BTreeSet;

/// Output of Tier-1 deterministic evaluation and formal verification.
#[derive(Debug, Clone)]
pub struct Tier1Outcome {
    pub metrics: EvalMetrics,
    pub timeline: Vec<ScheduledOp>,
    pub memory_offsets: Vec<MemoryOffset>,
    pub unified_pool_bytes_per_device: Vec<u64>,
    pub missing_probes: BTreeSet<ProbeKey>,
    pub verification_error: Option<PlanError>,
}

/// Compute the exact global-batch throughput normalization factor `W / dp_eff`.
///
/// Every forward stage executing on `|D|` devices with intra-block splits `(tp, cp)`
/// processes `dp_eff_u = max(1, |D| / (tp * cp))` independent data-parallel replicas in
/// parallel. Scaling `objective_us` by `W / min_u(dp_eff_u)` places every 5D parallel
/// configuration (`DDP`, `FSDP2`, `HSDP`, `PP`, `TP`, `CP`, `EP`) on an identical
/// global-token throughput footing while keeping `deterministic_step_us` and
/// `expected_step_us` equal to raw physical step wall-clock latency for calibration.
fn global_batch_throughput_scale(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    plan: &PlanState,
) -> f64 {
    let world_gpus = topology.gpu_devices().len().max(1);
    let dp_eff = graph
        .units
        .iter()
        .filter(|u| matches!(u.kind, crate::ir::ExecUnitKind::Forward))
        .map(|u| {
            let b = &plan.unit_bindings[u.id as usize];
            let intra = (b.parallel.tp.max(1) as usize) * (b.parallel.cp.max(1) as usize);
            (b.devices.len() / intra.max(1)).max(1)
        })
        .min()
        .unwrap_or(1)
        .clamp(1, world_gpus);
    (world_gpus as f64) / (dp_eff as f64)
}

/// Evaluate `plan` deterministically and pass it through the formal verification gate.
pub fn evaluate_tier1(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    oracle: &OracleTable,
    plan: &PlanState,
    fragmentation_margin: f64,
) -> Tier1Outcome {
    let run = simulate_flow_timeline(graph, topology, oracle, plan, None, None);
    let gpu_ids = topology.gpu_devices();
    let throughput_scale = global_batch_throughput_scale(graph, topology, plan);

    let (feasible, mem_res, verification_error) =
        match verify_plan(graph, topology, oracle, plan, &run.timeline, fragmentation_margin) {
            Ok(mem) => (!run.hit_oom_probe, Some(mem), None),
            Err(err) => (false, None, Some(err)),
        };

    let (
        per_device_peak_bytes,
        per_device_peak_breakdown,
        memory_offsets,
        unified_pool_bytes_per_device,
        worst_dev,
        worst_peak,
        worst_limit,
        mem_exceeded,
    ) = match mem_res {
        Some(m) => (
            m.per_device_peak_bytes,
            m.per_device_breakdown,
            m.offsets,
            m.unified_pool_bytes_per_device,
            m.worst_device,
            m.worst_peak_bytes,
            m.worst_limit_bytes,
            false,
        ),
        None => {
            let (wd, wp, wl, is_mem) = match &verification_error {
                Some(PlanError::MemoryExceeded {
                    device,
                    peak_bytes,
                    limit_bytes,
                }) => (*device, *peak_bytes, *limit_bytes, true),
                _ => (0, 0, 0, false),
            };
            (vec![], vec![], vec![], vec![], wd, wp, wl, is_mem)
        }
    };

    let bottleneck = build_bottleneck_report(
        &run,
        &gpu_ids,
        worst_dev,
        worst_peak,
        worst_limit,
        mem_exceeded,
    );

    let metrics = EvalMetrics {
        feasible,
        deterministic_step_us: run.step_us,
        expected_step_us: run.step_us,
        std_step_us: 0.0,
        p95_step_us: run.step_us,
        cvar95_step_us: run.step_us,
        objective_us: run.step_us * throughput_scale,
        per_device_peak_bytes,
        per_device_peak_breakdown,
        per_device_compute_us: run.per_device_compute_us,
        per_device_comm_us: run.per_device_comm_us,
        bottleneck,
    };

    Tier1Outcome {
        metrics,
        timeline: run.timeline,
        memory_offsets,
        unified_pool_bytes_per_device,
        missing_probes: run.missing_probes,
        verification_error,
    }
}

/// Evaluate `plan` with Tier-2 CRN Monte Carlo + empirical joint bootstrap replay.
pub fn evaluate_tier2_crn(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    oracle: &OracleTable,
    plan: &PlanState,
    num_trials: usize,
    cvar_weight: f64,
    random_seed: u64,
    fragmentation_margin: f64,
) -> Tier1Outcome {
    let mut base = evaluate_tier1(graph, topology, oracle, plan, fragmentation_margin);
    if !base.metrics.feasible || num_trials == 0 {
        return base;
    }

    let trials = num_trials.max(1);
    let samples: Vec<f64> = (0..trials)
        .into_par_iter()
        .map(|t| {
            let trial_seed = random_seed.wrapping_add((t as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
            let mut rng = SplitMix64::new(trial_seed);
            let snap = if oracle.joint_snapshots.is_empty() {
                None
            } else {
                let idx = (rng.next_u64() as usize) % oracle.joint_snapshots.len();
                Some(&oracle.joint_snapshots[idx])
            };
            let run = simulate_flow_timeline(graph, topology, oracle, plan, Some(rng), snap);
            run.step_us
        })
        .collect();

    if let Ok(dist) = EmpiricalDistribution::from_samples(samples) {
        let throughput_scale = global_batch_throughput_scale(graph, topology, plan);
        base.metrics.expected_step_us = dist.mean_us;
        base.metrics.std_step_us = dist.std_us;
        base.metrics.p95_step_us = dist.p95_us;
        base.metrics.cvar95_step_us = dist.cvar95_us;
        base.metrics.objective_us =
            (dist.mean_us + cvar_weight.max(0.0) * dist.cvar95_us) * throughput_scale;
    }
    base
}
