// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Zero-Bubble and Bidirectional DualPipe / BitPipe seed generators (5 seeds).
//!
//! # Purpose and Design Rationale
//! Implements the five modern bubble-eliminating pipeline schedules that decouple
//! `BackwardInput` (`B_x`) from `BackwardWeight` (`B_w`) and/or pair opposing forward/backward
//! streams: `ZeroBubble` (ZB-H1/H2), `ZbVppHalf` (ZB-V / V-Half), `DualPipeV`, `DualPipeFull`,
//! and `BitPipeZb`.
//!
//! # Academic Background and Formal Definitions
//! - **Zero-Bubble (`ZB-H1/H2` & `ZB-V`)**: Splits backward into `B_x` (critical path) and
//!   `B_w` (deferred into pipeline bubbles); `ZB-V` folds layers in a V-shape across ranks
//!   so all stages share symmetric peak activation memory (`M_peak = O(P/2)`).
//! - **DualPipe / DualPipeV / BitPipe**: Overlaps bidirectional forward and backward streams
//!   across paired ranks to hide cross-node P2P and All-to-All communication inside compute.
//!
//! # Public API Overview
//! - [`ZeroBubbleSeed`], [`ZbVppHalfSeed`], [`DualPipeVSeed`], [`DualPipeFullSeed`],
//!   [`BitPipeZbSeed`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::seeds::zero_bubble_pp::ZeroBubbleSeed;
//! use execution_plan_core::traits::SeedGenerator;
//!
//! assert_eq!(ZeroBubbleSeed.name(), "zero_bubble");
//! ```
//!
//! # References
//! - Qi et al., "Zero Bubble Pipeline Parallelism," ICLR 2024.
//! - Qi et al., "Pipeline Parallelism with Controllable Memory," NeurIPS 2024.
//! - DeepSeek-AI, "DeepSeek-V3 Technical Report" (DualPipe / DualPipeV), arXiv:2412.19437, 2024.
//! - Wu et al., "BitPipe: Bidirectional Zero-Bubble Pipeline Parallelism," 2024.

use crate::ir::plan::{BlockParallelSpec, PlanState, SlackInsertionPolicy, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{ExecUnitKind, TaskGraph};
use crate::seeds::{
    balanced_contiguous_stage_map, balanced_v_fold_stage_map, build_pipeline_plan,
    oracle_layer_costs, partition_stage_groups,
};
use crate::traits::SeedGenerator;

/// Priority profile for V-folded 2-chunk schedules (`ZB-V` Min/Half/Full & `DualPipe-V`).
#[derive(Clone, Copy)]
enum VChunkPriorityMode {
    /// Minimum activation memory: drain `B_1 -> B_0 -> F_1 -> F_0`.
    DrainHalf,
    /// Full throughput V-wave: saturate return branch via `B_1 -> F_1 -> B_0 -> F_0`.
    SaturateFull,
}

fn apply_v_chunk_priorities(
    graph: &TaskGraph,
    plan: &mut PlanState,
    half_layer: usize,
    mode: VChunkPriorityMode,
) {
    plan.schedule.defer_backward_weight = true;
    plan.schedule.slack_insertion_policy = SlackInsertionPolicy::InFlightLookaheadGuard;
    plan.schedule.mb_priority_slope = 256;
    for (uid, u) in graph.units.iter().enumerate() {
        let is_chunk1 = (u.layer_id as usize) >= half_layer;
        let lid = u.layer_id as i32;
        plan.schedule.unit_priority[uid] = match (u.kind, is_chunk1, mode) {
            (ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined, true, _) => {
                120_000 + lid * 4
            }
            (
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined,
                false,
                VChunkPriorityMode::DrainHalf,
            ) => 95_000 + lid * 4,
            (
                ExecUnitKind::Forward | ExecUnitKind::Glue,
                true,
                VChunkPriorityMode::DrainHalf,
            ) => 70_000 - lid * 4,
            (
                ExecUnitKind::Forward | ExecUnitKind::Glue,
                true,
                VChunkPriorityMode::SaturateFull,
            ) => 95_000 - lid * 4,
            (
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined,
                false,
                VChunkPriorityMode::SaturateFull,
            ) => 70_000 + lid * 4,
            (ExecUnitKind::Forward | ExecUnitKind::Glue, false, _) => 45_000 - lid * 4,
            (ExecUnitKind::BackwardWeight, true, _) => -15_000 + lid * 4,
            (ExecUnitKind::BackwardWeight, false, _) => -25_000 + lid * 4,
            (ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep, _, _) => -45_000 + lid * 4,
        };
    }
}

/// Zero-Bubble H1/H2 pipeline seed deferring `BackwardWeight` into bubbles.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZeroBubbleSeed;

impl SeedGenerator for ZeroBubbleSeed {
    fn name(&self) -> &'static str {
        "zero_bubble"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let pp = gpus.len().min(max_layer);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let costs = oracle_layer_costs(graph, oracle);
        let stage_map = balanced_contiguous_stage_map(&costs, pp);
        let mut out = Vec::new();
        for (tag, cap, stag) in [
            ("zb_h1", pp as u32, false),
            ("zb_h2", (pp * 2) as u32, true),
        ] {
            if let Some(p) = build_pipeline_plan(
                tag,
                graph,
                &groups,
                &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
                BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
                true,
                false,
                &|_, _| ValueLifecycle::Keep,
                true,
                cap,
                stag,
                true,
            ) {
                out.push(p);
            }
        }
        out
    }
}

/// Zero-Bubble V-Half (`ZB-V`) symmetric V-folded pipeline seed with balanced memory.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZbVppHalfSeed;

impl SeedGenerator for ZbVppHalfSeed {
    fn name(&self) -> &'static str {
        "zb_vpp_half"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let pp = (gpus.len()).min(max_layer / 2);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let costs = oracle_layer_costs(graph, oracle);
        let (stage_map, half_layer) = balanced_v_fold_stage_map(&costs, pp);
        let mut out = Vec::new();
        for (tag, cap, mode) in [
            (
                format!("zb_v_half_pp{pp}"),
                pp as u32,
                VChunkPriorityMode::DrainHalf,
            ),
            (
                format!("zb_v_full_pp{pp}"),
                (pp * 2) as u32,
                VChunkPriorityMode::SaturateFull,
            ),
        ] {
            if let Some(mut p) = build_pipeline_plan(
                &tag,
                graph,
                &groups,
                &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
                BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
                true,
                false,
                &|_, _| ValueLifecycle::Keep,
                true,
                cap,
                false,
                true,
            ) {
                apply_v_chunk_priorities(graph, &mut p, half_layer, mode);
                out.push(p);
            }
        }
        out
    }
}

/// DualPipeV single-replica V-shape bidirectional pipeline with staggered optimizer overlap.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualPipeVSeed;

impl SeedGenerator for DualPipeVSeed {
    fn name(&self) -> &'static str {
        "dualpipe_v"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let pp = gpus.len().min(max_layer / 2);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let costs = oracle_layer_costs(graph, oracle);
        let (stage_map, half_layer) = balanced_v_fold_stage_map(&costs, pp);
        let mut out = Vec::new();
        for (tag, mode) in [
            (format!("dualpipe_v_pp{pp}"), VChunkPriorityMode::DrainHalf),
            (
                format!("dualpipe_v_sat_pp{pp}"),
                VChunkPriorityMode::SaturateFull,
            ),
        ] {
            if let Some(mut p) = build_pipeline_plan(
                &tag,
                graph,
                &groups,
                &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
                BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
                false,
                false,
                &|_, _| ValueLifecycle::Keep,
                true,
                (pp * 2) as u32,
                true,
                true,
            ) {
                apply_v_chunk_priorities(graph, &mut p, half_layer, mode);
                out.push(p);
            }
        }
        out
    }
}

/// DualPipeFull paired bidirectional pipeline overlapping opposing forward and backward waves.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualPipeFullSeed;

impl SeedGenerator for DualPipeFullSeed {
    fn name(&self) -> &'static str {
        "dualpipe_full"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        if gpus.len() < 4 || gpus.len() % 2 != 0 || max_layer < 2 {
            return Vec::new();
        }
        let pp = (gpus.len() / 2).min(max_layer);
        if gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp_rep = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let costs = oracle_layer_costs(graph, oracle);
        let stage_map = balanced_contiguous_stage_map(&costs, pp);
        build_pipeline_plan(
            &format!("dualpipe_full_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(1, dp_rep, 1, 1, 1, 1),
            false,
            false,
            &|_, _| ValueLifecycle::Keep,
            true,
            (pp * 2) as u32,
            true,
            true,
        )
        .into_iter()
        .collect()
    }
}

/// BitPipe bidirectional zero-bubble interleaved V-wave pipeline seed.
#[derive(Debug, Default, Clone, Copy)]
pub struct BitPipeZbSeed;

impl SeedGenerator for BitPipeZbSeed {
    fn name(&self) -> &'static str {
        "bitpipe_zb"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let pp = gpus.len().min(max_layer / 2);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let costs = oracle_layer_costs(graph, oracle);
        let (stage_map, half_layer) = balanced_v_fold_stage_map(&costs, pp);
        build_pipeline_plan(
            &format!("bitpipe_zb_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, _| ValueLifecycle::Keep,
            true,
            (pp + 1) as u32,
            false,
            true,
        )
        .map(|mut p| {
            apply_v_chunk_priorities(graph, &mut p, half_layer, VChunkPriorityMode::DrainHalf);
            p
        })
        .into_iter()
        .collect()
    }
}
