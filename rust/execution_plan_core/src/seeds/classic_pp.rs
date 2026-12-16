// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Classical and wave-based pipeline parallelism seed generators (6 seeds).
//!
//! # Purpose and Design Rationale
//! Covers contiguous 1F1B, Interleaved 1F1B (virtual stages), Seq1F1B/DAPPLE,
//! Breadth-First PP, Hanayo bidirectional wave, and Tessel periodic repeating schedules.
//!
//! # Academic Background and Formal Definitions
//! - **1F1B & Interleaved Virtual Stages**: Bounds in-flight microbatch activation memory
//!   to `O(P)` while reducing bubble ratio by `1/v` via `v` virtual stages per device.
//! - **Wave / Periodic Schedules (Hanayo, Tessel)**: Exploits bidirectional or repeating
//!   steady-state waves to smooth pipeline utilization across microbatches.
//!
//! # Public API Overview
//! - [`Contiguous1F1BSeed`], [`Interleaved1F1BSeed`], [`Seq1f1bDappleSeed`],
//!   [`BreadthFirstPPSeed`], [`HanayoWaveSeed`], [`TesselPeriodicSeed`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::seeds::classic_pp::Interleaved1F1BSeed;
//! use execution_plan_core::traits::SeedGenerator;
//!
//! assert_eq!(Interleaved1F1BSeed.name(), "interleaved_1f1b");
//! ```
//!
//! # References
//! - Harlap et al., "PipeDream: Fast and Efficient Pipeline Parallel DNN Training," SOSP 2019.
//! - Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using
//!   Megatron-LM," SC 2021.
//! - Fan et al., "DAPPLE: A Pipelined Data Parallel Approach for Training Large Models,"
//!   PPoPP 2021.
//! - Liu et al., "Hanayo: Harnessing Wave-like Pipeline Parallelism for Enhanced Large Model
//!   Training Efficiency," SC 2023.
//! - Lin et al., "Tessel: Boosting Distributed Execution of Large DNN Models via Flexible
//!   Schedule Search," HPCA 2024.

use crate::ir::plan::{BlockParallelSpec, PlanState, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::TaskGraph;
use crate::seeds::{
    balanced_contiguous_stage_map, build_pipeline_plan, oracle_layer_costs, partition_stage_groups,
};
use crate::traits::SeedGenerator;

fn stage_counts(num_gpus: usize, max_layer: usize) -> Vec<usize> {
    let mut stages = Vec::new();
    let mut p = 2usize;
    while p <= num_gpus && p <= max_layer {
        if num_gpus % p == 0 {
            stages.push(p);
        }
        p *= 2;
    }
    if stages.is_empty() && num_gpus >= 2 && max_layer >= 2 {
        stages.push(num_gpus.min(max_layer));
    }
    stages
}

/// Contiguous stage assignment with 1F1B backward-prioritized scheduling.
#[derive(Debug, Default, Clone, Copy)]
pub struct Contiguous1F1BSeed;

impl SeedGenerator for Contiguous1F1BSeed {
    fn name(&self) -> &'static str {
        "contiguous_1f1b"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let costs = oracle_layer_costs(graph, oracle);
        let mut out = Vec::new();
        for pp in stage_counts(gpus.len(), max_layer) {
            let dp = (gpus.len() / pp) as u32;
            let groups = partition_stage_groups(&gpus, pp);
            let stage_map = balanced_contiguous_stage_map(&costs, pp);
            if let Some(p) = build_pipeline_plan(
                &format!("contiguous_1f1b_pp{pp}"),
                graph,
                &groups,
                &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
                BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
                true,
                false,
                &|_, _| ValueLifecycle::Keep,
                false,
                pp as u32,
                false,
                true,
            ) {
                out.push(p);
            }
        }
        out
    }
}

/// Interleaved 1F1B (round-robin virtual stages reducing bubble fraction by `1/v`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Interleaved1F1BSeed;

impl SeedGenerator for Interleaved1F1BSeed {
    fn name(&self) -> &'static str {
        "interleaved_1f1b"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let mut out = Vec::new();
        for pp in stage_counts(gpus.len(), max_layer) {
            if max_layer < pp * 2 {
                continue;
            }
            let dp = (gpus.len() / pp) as u32;
            let groups = partition_stage_groups(&gpus, pp);
            if let Some(p) = build_pipeline_plan(
                &format!("interleaved_1f1b_pp{pp}"),
                graph,
                &groups,
                &|l, ns| (l as usize) % ns,
                BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
                true,
                false,
                &|_, _| ValueLifecycle::Keep,
                false,
                (pp * 2) as u32,
                false,
                true,
            ) {
                out.push(p);
            }
        }
        out
    }
}

/// Sequence-sliced 1F1B / DAPPLE synchronous pipeline with tight in-flight memory bound.
#[derive(Debug, Default, Clone, Copy)]
pub struct Seq1f1bDappleSeed;

impl SeedGenerator for Seq1f1bDappleSeed {
    fn name(&self) -> &'static str {
        "seq_1f1b_dapple"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let Some(&pp) = stage_counts(gpus.len(), max_layer).last() else {
            return Vec::new();
        };
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let costs = oracle_layer_costs(graph, oracle);
        let stage_map = balanced_contiguous_stage_map(&costs, pp);
        build_pipeline_plan(
            &format!("dapple_1f1b_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            false,
            false,
            &|_, _| ValueLifecycle::SelectiveRemat {
                mode: "attn_only".to_string(),
            },
            false,
            (pp as u32).max(2),
            false,
            true,
        )
        .into_iter()
        .collect()
}
}

/// Breadth-First Pipeline Parallelism (forward-first wave maximizing DP/FSDP overlap).
#[derive(Debug, Default, Clone, Copy)]
pub struct BreadthFirstPPSeed;

impl SeedGenerator for BreadthFirstPPSeed {
    fn name(&self) -> &'static str {
        "breadth_first_pp"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let Some(&pp) = stage_counts(gpus.len(), max_layer).first() else {
            return Vec::new();
        };
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let costs = oracle_layer_costs(graph, oracle);
        let stage_map = balanced_contiguous_stage_map(&costs, pp);
        build_pipeline_plan(
            &format!("breadth_first_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, _| ValueLifecycle::Keep,
            false,
            graph.wave.num_microbatches.max(1),
            false,
            false,
        )
        .map(|mut p| {
            p.schedule.mb_priority_slope = 0;
            p
        })
        .into_iter()
        .collect()
    }
}

/// Hanayo bidirectional wave-like stage mapping (V-folded round-trip wave).
#[derive(Debug, Default, Clone, Copy)]
pub struct HanayoWaveSeed;

impl SeedGenerator for HanayoWaveSeed {
    fn name(&self) -> &'static str {
        "hanayo_wave"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let Some(&pp) = stage_counts(gpus.len(), max_layer).last() else {
            return Vec::new();
        };
        if max_layer < pp * 2 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        // Fold layers in a wave: 0,1,...,P-1,P-1,...,1,0.
        build_pipeline_plan(
            &format!("hanayo_wave_pp{pp}"),
            graph,
            &groups,
            &|l, ns| {
                let cycle = (l as usize) % (2 * ns);
                if cycle < ns {
                    cycle
                } else {
                    2 * ns - 1 - cycle
                }
            },
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, _| ValueLifecycle::Keep,
            true,
            (pp * 2) as u32,
            false,
            true,
        )
        .into_iter()
        .collect()
    }
}

/// Tessel periodic repeating schedule seed with steady-state staggered optimizer overlap.
#[derive(Debug, Default, Clone, Copy)]
pub struct TesselPeriodicSeed;

impl SeedGenerator for TesselPeriodicSeed {
    fn name(&self) -> &'static str {
        "tessel_periodic"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let Some(&pp) = stage_counts(gpus.len(), max_layer).last() else {
            return Vec::new();
        };
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let costs = oracle_layer_costs(graph, oracle);
        let stage_map = balanced_contiguous_stage_map(&costs, pp);
        build_pipeline_plan(
            &format!("tessel_periodic_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            false,
            false,
            &|_, _| ValueLifecycle::Keep,
            true,
            (pp + 2) as u32,
            true,
            true,
        )
        .into_iter()
        .collect()
    }
}
