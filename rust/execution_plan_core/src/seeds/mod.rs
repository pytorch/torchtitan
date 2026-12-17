// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Open-Closed seed generator plugins (26 `SeedGenerator`s across 5 paradigm families).
//!
//! # Purpose and Design Rationale
//! Seeds the multi-fidelity Rust optimization engine with structurally diverse initial
//! [`PlanState`]s spanning the major distributed training paradigms from the literature:
//! - [`data_sharding`] (5): `FsdpReplicated`, `HsdpCpHybrid`, `ZeroOffloadInfinity`,
//!   `PipeFsdpHsdp`, `SelectiveMemory`.
//! - [`classic_pp`] (6): `Contiguous1F1B`, `Interleaved1F1B`, `Seq1f1bDapple`,
//!   `BreadthFirstPP`, `HanayoWave`, `TesselPeriodic`.
//! - [`zero_bubble_pp`] (5): `ZeroBubble`, `ZbVppHalf`, `DualPipeV`, `DualPipeFull`,
//!   `BitPipeZb`.
//! - [`memory_offload`] (5): `AdaPipe`, `CheckmateSac`, `PipeOffload`,
//!   `BPipePeerOffload`, `ChimeraBidir`.
//! - [`hetero_moe`] (5): `AlpaMistDp`, `DagHeteroMetis`, `MultimodalBubbleFill`,
//!   `LoopPP`, `MoeOverlapDual`.
//!
//! # Public API Overview
//! - [`register_default_seeds`]: Register all 26 seed generators into a
//!   [`crate::traits::StrategyRegistry`].
//! - Shared shape-safe constructors: [`default_compile_mode`], [`build_pipeline_plan`],
//!   [`build_data_parallel_plan`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::seeds::register_default_seeds;
//! use execution_plan_core::traits::StrategyRegistry;
//!
//! let mut reg = StrategyRegistry::new();
//! register_default_seeds(&mut reg);
//! assert_eq!(reg.seeds.len(), 26);
//! ```

pub mod classic_pp;
pub mod data_sharding;
pub mod hetero_moe;
pub mod memory_offload;
pub mod zero_bubble_pp;

use std::collections::BTreeSet;

use crate::ir::plan::{
    BlockCompileMode, BlockParallelSpec, DataLayout, EdgeLayoutSpec, PlanState, ScheduleSpec,
    SlackInsertionPolicy, StateResidency, UnitBinding, ValueLifecycle,
};
use crate::ir::probe::{OracleTable, ProbeKey};
use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
use crate::ir::{DeviceId, ExecUnitKind, StateSpec, TaskGraph, ValueKind};
use crate::traits::StrategyRegistry;

/// Resolve the device set for `state` across all `state.tied_unit_ids`.
///
/// Returns `(devices, spans_multiple_groups)`. When weight-tied modules (such as
/// `embed_tokens` on Stage 0 and `lm_head` on Stage P-1) execute on distinct pipeline
/// stage groups, `spans_multiple_groups` is `true` and `devices` is the sorted union
/// across all participating stages so callers configure replicated cross-stage residency
/// (`dp_replicate`, `shard_group_size = 1`) matching Megatron-LM tied-weight reduction.
pub(crate) fn state_tied_devices(
    state: &StateSpec,
    unit_bindings: &[UnitBinding],
    fallback: &[DeviceId],
) -> (Vec<DeviceId>, bool) {
    let mut first_group: Option<&[DeviceId]> = None;
    let mut multi_group = false;
    let mut union = BTreeSet::new();
    for &uid in &state.tied_unit_ids {
        if let Some(b) = unit_bindings.get(uid as usize) {
            if let Some(fg) = first_group {
                if fg != b.devices.as_slice() {
                    multi_group = true;
                }
            } else {
                first_group = Some(b.devices.as_slice());
            }
            union.extend(b.devices.iter().copied());
        }
    }
    if union.is_empty() {
        (fallback.to_vec(), false)
    } else if multi_group {
        (union.into_iter().collect(), true)
    } else {
        (first_group.unwrap_or(fallback).to_vec(), false)
    }
}

/// Estimate per-layer compute cost from measured `OracleTable` records, falling back to
/// parameter + activation byte footprint so heterogeneous layers (e.g. large vocab `lm_head`
/// or MoE blocks) are weighted proportionally even before initial probes complete.
pub fn oracle_layer_costs(graph: &TaskGraph, oracle: &OracleTable) -> Vec<f64> {
    let num_layers = graph
        .units
        .iter()
        .map(|u| u.layer_id as usize)
        .max()
        .map(|m| m + 1)
        .unwrap_or(1);
    let mut costs = vec![0.0f64; num_layers];
    for u in &graph.units {
        if matches!(u.kind, ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep) {
            continue;
        }
        let lid = (u.layer_id as usize).min(num_layers - 1);
        let mut unit_cost: Option<f64> = None;
        for cm in [
            BlockCompileMode::AotInductorCudaGraph,
            BlockCompileMode::AotInductorEager,
            BlockCompileMode::ExplicitPythonOp,
        ] {
            let key = ProbeKey::BlockExec {
                archetype_id: u.archetype_id,
                kind: u.kind,
                parallel: BlockParallelSpec::local(),
                remat_mode: "none".to_string(),
                precision: u.precision.clone(),
                compile_mode: cm,
            };
            if let Some(rec) = oracle.get(&key) {
                if rec.latency.mean_us > 0.0 {
                    unit_cost = Some(rec.latency.mean_us);
                    break;
                }
            }
        }
        let fallback_us = {
            let param_mb = u
                .state_id
                .and_then(|sid| graph.states.get(sid as usize))
                .map(|s| (s.param_bytes as f64) / 1e6)
                .unwrap_or(0.0);
            let act_mb: f64 = u
                .outputs
                .iter()
                .filter_map(|&vid| graph.values.get(vid as usize))
                .map(|v| (v.nbytes as f64) / 1e6)
                .sum();
            (param_mb * 10.0 + act_mb * 2.0).max(1.0)
        };
        costs[lid] += unit_cost.unwrap_or(fallback_us);
    }
    for c in &mut costs {
        if *c <= 0.0 {
            *c = 1.0;
        }
    }
    costs
}

/// Exact `O(L * P)` 1D bottleneck-minimizing DP partitioning `[0..L)` into `num_stages`
/// contiguous stages minimizing the maximum per-stage compute cost.
pub fn balanced_contiguous_stage_map(layer_costs: &[f64], num_stages: usize) -> Vec<usize> {
    let l = layer_costs.len();
    let p = num_stages.max(1).min(l.max(1));
    if l == 0 {
        return Vec::new();
    }
    if p == 1 {
        return vec![0; l];
    }
    let mut prefix = vec![0.0f64; l + 1];
    for i in 0..l {
        prefix[i + 1] = prefix[i] + layer_costs[i].max(1e-6);
    }
    let mut dp = vec![vec![f64::INFINITY; l + 1]; p + 1];
    let mut split = vec![vec![0usize; l + 1]; p + 1];
    dp[0][0] = 0.0;
    for s in 1..=p {
        for i in s..=l {
            let mut best = f64::INFINITY;
            let mut best_k = s - 1;
            for k in (s - 1)..i {
                let seg = prefix[i] - prefix[k];
                let cand = dp[s - 1][k].max(seg);
                if cand < best {
                    best = cand;
                    best_k = k;
                }
            }
            dp[s][i] = best;
            split[s][i] = best_k;
        }
    }
    let mut map = vec![0usize; l];
    let mut cur = l;
    for s in (1..=p).rev() {
        let start = split[s][cur];
        for slot in &mut map[start..cur] {
            *slot = s - 1;
        }
        cur = start;
    }
    map
}

/// Oracle-weighted V-fold stage map (`0 -> P-1` on forward branch, `P-1 -> 0` on return branch)
/// returning `(layer_to_stage, half_split_layer)` with balanced forward and return branch costs.
pub fn balanced_v_fold_stage_map(layer_costs: &[f64], num_stages: usize) -> (Vec<usize>, usize) {
    let l = layer_costs.len();
    let p = num_stages.max(1);
    if l < 2 * p {
        let map = balanced_contiguous_stage_map(layer_costs, p.min(l.max(1)));
        return (map, l.div_ceil(2));
    }
    let total: f64 = layer_costs.iter().sum();
    let mut best_half = l / 2;
    let mut best_diff = f64::INFINITY;
    for split in p..=(l - p) {
        let first_sum: f64 = layer_costs[..split].iter().sum();
        let diff = (first_sum - (total - first_sum)).abs();
        if diff < best_diff {
            best_diff = diff;
            best_half = split;
        }
    }
    let mut first_branch = balanced_contiguous_stage_map(&layer_costs[..best_half], p);
    let mut second_branch = balanced_contiguous_stage_map(&layer_costs[best_half..], p);

    // Jointly polish branch boundaries to minimize combined per-GPU cost
    // `max_s (cost_branch0[s] + cost_branch1[P - 1 - s])` across all P ranks.
    let mut b0_bounds = vec![0usize; p + 1];
    let mut b1_bounds = vec![0usize; p + 1];
    for (i, &s) in first_branch.iter().enumerate() {
        b0_bounds[s + 1] = i + 1;
    }
    for s in 1..=p {
        b0_bounds[s] = b0_bounds[s].max(b0_bounds[s - 1]);
    }
    b0_bounds[p] = best_half;
    for (i, &s) in second_branch.iter().enumerate() {
        b1_bounds[s + 1] = i + 1;
    }
    for s in 1..=p {
        b1_bounds[s] = b1_bounds[s].max(b1_bounds[s - 1]);
    }
    b1_bounds[p] = l - best_half;

    let stage_score = |b0: &[usize], b1: &[usize]| -> (f64, f64) {
        let mut mx = 0.0f64;
        let mut sum_sq = 0.0f64;
        for s in 0..p {
            let c0: f64 = layer_costs[b0[s]..b0[s + 1]].iter().sum();
            let rev_s = p - 1 - s;
            let c1: f64 = layer_costs[(best_half + b1[rev_s])..(best_half + b1[rev_s + 1])]
                .iter()
                .sum();
            let tot = c0 + c1;
            mx = mx.max(tot);
            sum_sq += tot * tot;
        }
        (mx, sum_sq)
    };

    let is_better = |cand: (f64, f64), cur: (f64, f64)| -> bool {
        cand.0 + 1e-6 < cur.0 || ((cand.0 - cur.0).abs() <= 1e-6 && cand.1 + 1e-3 < cur.1)
    };

    for _ in 0..(4 * p) {
        let cur_score = stage_score(&b0_bounds, &b1_bounds);
        let mut improved = false;
        for b_idx in 1..p {
            for delta in [-1isize, 1isize] {
                let cand = (b0_bounds[b_idx] as isize + delta) as usize;
                if cand > b0_bounds[b_idx - 1] && cand < b0_bounds[b_idx + 1] {
                    let old = b0_bounds[b_idx];
                    b0_bounds[b_idx] = cand;
                    let new_score = stage_score(&b0_bounds, &b1_bounds);
                    if is_better(new_score, cur_score) {
                        improved = true;
                        break;
                    }
                    b0_bounds[b_idx] = old;
                }
            }
            if improved {
                break;
            }
            for delta in [-1isize, 1isize] {
                let cand = (b1_bounds[b_idx] as isize + delta) as usize;
                if cand > b1_bounds[b_idx - 1] && cand < b1_bounds[b_idx + 1] {
                    let old = b1_bounds[b_idx];
                    b1_bounds[b_idx] = cand;
                    let new_score = stage_score(&b0_bounds, &b1_bounds);
                    if is_better(new_score, cur_score) {
                        improved = true;
                        break;
                    }
                    b1_bounds[b_idx] = old;
                }
            }
            if improved {
                break;
            }
        }
        if !improved {
            break;
        }
    }

    first_branch.clear();
    for s in 0..p {
        first_branch.resize(b0_bounds[s + 1], s);
    }
    second_branch.clear();
    for s in 0..p {
        second_branch.resize(b1_bounds[s + 1], s);
    }
    let mut map = Vec::with_capacity(l);
    map.extend(first_branch);
    map.extend(second_branch.into_iter().map(|s| p.saturating_sub(1 + s)));
    (map, best_half)
}

/// Return default compile mode for unit `uid` honoring `non_exportable`.
pub fn default_compile_mode(graph: &TaskGraph, uid: usize) -> BlockCompileMode {
    if graph.units[uid].non_exportable || graph.units[uid].kind == ExecUnitKind::Glue {
        BlockCompileMode::ExplicitPythonOp
    } else {
        BlockCompileMode::AotInductorCudaGraph
    }
}

/// Partition `gpus` into `num_stages` equal contiguous stage device groups.
pub fn partition_stage_groups(gpus: &[DeviceId], num_stages: usize) -> Vec<Vec<DeviceId>> {
    if num_stages == 0 || gpus.is_empty() {
        return Vec::new();
    }
    let stage_size = (gpus.len() / num_stages).max(1);
    (0..num_stages)
        .map(|s| {
            let start = (s * stage_size) % gpus.len();
            let end = (start + stage_size).min(gpus.len());
            gpus[start..end].to_vec()
        })
        .collect()
}

/// Construct a shape-valid `PlanState` mapping each `layer_id` via `layer_to_stage`.
#[allow(clippy::too_many_arguments)]
pub fn build_pipeline_plan(
    seed_name: &str,
    graph: &TaskGraph,
    stage_groups: &[Vec<DeviceId>],
    layer_to_stage: &dyn Fn(u32, usize) -> usize,
    stage_parallel: BlockParallelSpec,
    reshard_after_forward: bool,
    cpu_offload: bool,
    lifecycle_fn: &dyn Fn(usize, &crate::ir::ValueSpec) -> ValueLifecycle,
    defer_bw: bool,
    max_active_mbs: u32,
    staggered_optimizer: bool,
    bwd_first: bool,
) -> Option<PlanState> {
    if stage_groups.is_empty() {
        return None;
    }
    let num_stages = stage_groups.len();
    for grp in stage_groups {
        if grp.len() as u32 != stage_parallel.total_group_size() {
            return None;
        }
    }

    let unit_bindings: Vec<UnitBinding> = graph
        .units
        .iter()
        .enumerate()
        .map(|(uid, u)| {
            let st = layer_to_stage(u.layer_id, num_stages) % num_stages;
            UnitBinding {
                devices: stage_groups[st].clone(),
                parallel: stage_parallel,
                compile_mode: default_compile_mode(graph, uid),
            }
        })
        .collect();

    let edge_layouts: Vec<EdgeLayoutSpec> = graph
        .values
        .iter()
        .map(|_| EdgeLayoutSpec {
            src_layout: if stage_parallel.sp > 1 {
                DataLayout::ShardSeq
            } else {
                DataLayout::Replicated
            },
            dst_layout: if stage_parallel.sp > 1 {
                DataLayout::ShardSeq
            } else {
                DataLayout::Replicated
            },
            comm_alg: CollectiveAlgorithm::Auto,
        })
        .collect();

    let state_residencies: Vec<StateResidency> = graph
        .states
        .iter()
        .map(|s| {
            let (devs, cross_stage_tied) = state_tied_devices(s, &unit_bindings, &stage_groups[0]);
            if cross_stage_tied {
                return StateResidency {
                    state_id: s.id,
                    devices: devs,
                    shard_axes: vec!["dp_replicate".to_string()],
                    shard_group_size: 1,
                    reshard_after_forward: false,
                    cpu_offload,
                    defer_grad_sync: false,
                    prefetch_distance: if cpu_offload { 1 } else { 0 },
                };
            }
            let mut axes = Vec::new();
            if stage_parallel.dp_replicate > 1 {
                axes.push("dp_replicate".to_string());
            }
            if stage_parallel.dp_shard > 1 {
                axes.push("dp_shard".to_string());
            }
            if stage_parallel.tp > 1 {
                axes.push("tp".to_string());
            }
            if stage_parallel.ep > 1 {
                axes.push("ep".to_string());
            }
            StateResidency {
                state_id: s.id,
                devices: devs,
                shard_axes: axes,
                shard_group_size: stage_parallel.dp_shard,
                reshard_after_forward: reshard_after_forward && stage_parallel.dp_shard > 1,
                cpu_offload,
                defer_grad_sync: false,
                prefetch_distance: if stage_parallel.dp_shard > 1 || cpu_offload { 1 } else { 0 },
            }
        })
        .collect();

    let value_lifecycles: Vec<ValueLifecycle> = graph
        .values
        .iter()
        .enumerate()
        .map(|(vid, v)| {
            if v.kind == ValueKind::Transient {
                lifecycle_fn(vid, v)
            } else {
                ValueLifecycle::Keep
            }
        })
        .collect();

    let unit_priority: Vec<i32> = graph
        .units
        .iter()
        .map(|u| {
            let lid = u.layer_id as i32;
            match u.kind {
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                    if bwd_first {
                        90_000 + lid * 8
                    } else {
                        20_000 + lid * 8
                    }
                }
                ExecUnitKind::Forward | ExecUnitKind::Glue => 40_000 - lid * 8,
                ExecUnitKind::BackwardWeight => {
                    if defer_bw {
                        -20_000 + lid * 8
                    } else {
                        85_000 + lid * 8
                    }
                }
                ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => -40_000 + lid * 8,
            }
        })
        .collect();

    let is_pipeline = stage_groups.len() > 1;
    let mb_priority_slope = if is_pipeline { 256 } else { 100_000 };
    let slack_insertion_policy = if defer_bw {
        SlackInsertionPolicy::InFlightLookaheadGuard
    } else {
        SlackInsertionPolicy::WorkConserving
    };

    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_bindings,
        edge_layouts,
        state_residencies,
        value_lifecycles,
        schedule: ScheduleSpec {
            unit_priority,
            mb_priority_slope,
            max_active_microbatches: max_active_mbs.max(1),
            defer_backward_weight: defer_bw,
            slack_insertion_policy,
            staggered_optimizer,
            cuda_graph_segments: Vec::new(),
        },
    })
}

/// Construct a full-world data/hybrid-parallel `PlanState` without pipeline stages.
#[allow(clippy::too_many_arguments)]
pub fn build_data_parallel_plan(
    seed_name: &str,
    graph: &TaskGraph,
    topology: &ClusterTopology,
    parallel: BlockParallelSpec,
    reshard_after_forward: bool,
    cpu_offload: bool,
    lifecycle: ValueLifecycle,
) -> Option<PlanState> {
    let gpus = topology.gpu_devices();
    if gpus.len() as u32 != parallel.total_group_size() {
        return None;
    }
    build_pipeline_plan(
        seed_name,
        graph,
        &[gpus],
        &|_, _| 0,
        parallel,
        reshard_after_forward,
        cpu_offload,
        &|_, _| lifecycle.clone(),
        false,
        1,
        false,
        true,
    )
}

/// Register all 26 built-in distributed training paradigm seeds into `registry`.
pub fn register_default_seeds(registry: &mut StrategyRegistry) {
    // 5 data/sharding seeds
    registry.register_seed(data_sharding::FsdpReplicatedSeed);
    registry.register_seed(data_sharding::HsdpCpHybridSeed);
    registry.register_seed(data_sharding::ZeroOffloadInfinitySeed);
    registry.register_seed(data_sharding::PipeFsdpHsdpSeed);
    registry.register_seed(data_sharding::SelectiveMemorySeed);

    // 6 classic PP seeds
    registry.register_seed(classic_pp::Contiguous1F1BSeed);
    registry.register_seed(classic_pp::Interleaved1F1BSeed);
    registry.register_seed(classic_pp::Seq1f1bDappleSeed);
    registry.register_seed(classic_pp::BreadthFirstPPSeed);
    registry.register_seed(classic_pp::HanayoWaveSeed);
    registry.register_seed(classic_pp::TesselPeriodicSeed);

    // 5 zero-bubble PP seeds
    registry.register_seed(zero_bubble_pp::ZeroBubbleSeed);
    registry.register_seed(zero_bubble_pp::ZbVppHalfSeed);
    registry.register_seed(zero_bubble_pp::DualPipeVSeed);
    registry.register_seed(zero_bubble_pp::DualPipeFullSeed);
    registry.register_seed(zero_bubble_pp::BitPipeZbSeed);

    // 5 memory/offload seeds
    registry.register_seed(memory_offload::AdaPipeSeed);
    registry.register_seed(memory_offload::CheckmateSacSeed);
    registry.register_seed(memory_offload::PipeOffloadSeed);
    registry.register_seed(memory_offload::BPipePeerOffloadSeed);
    registry.register_seed(memory_offload::ChimeraBidirSeed);

    // 5 hetero/MoE seeds
    registry.register_seed(hetero_moe::AlpaMistDpSeed);
    registry.register_seed(hetero_moe::DagHeteroMetisSeed);
    registry.register_seed(hetero_moe::MultimodalBubbleFillSeed);
    registry.register_seed(hetero_moe::LoopPPSeed);
    registry.register_seed(hetero_moe::MoeOverlapDualSeed);
}
