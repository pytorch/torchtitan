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

use crate::ir::plan::{BlockParallelSpec, PlanState, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::TaskGraph;
use crate::seeds::{build_pipeline_plan, partition_stage_groups};
use crate::traits::SeedGenerator;

fn v_fold_stage(layer: u32, num_stages: usize, max_layer: usize) -> usize {
    let half = max_layer.div_ceil(2).max(1);
    let per = half.div_ceil(num_stages).max(1);
    let l = layer as usize;
    if l < half {
        (l / per).min(num_stages - 1)
    } else {
        let rev = (l - half) / per;
        num_stages.saturating_sub(1 + rev)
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
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let pp = gpus.len().min(max_layer);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let per = max_layer.div_ceil(pp);
        let mut out = Vec::new();
        for (tag, cap, stag) in [
            ("zb_h1", pp as u32, false),
            ("zb_h2", (pp * 2) as u32, true),
        ] {
            if let Some(p) = build_pipeline_plan(
                tag,
                graph,
                &groups,
                &|l, _| (l as usize / per).min(pp - 1),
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
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let pp = (gpus.len()).min(max_layer / 2);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        build_pipeline_plan(
            &format!("zb_v_half_pp{pp}"),
            graph,
            &groups,
            &|l, ns| v_fold_stage(l, ns, max_layer),
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, _| ValueLifecycle::Keep,
            true,
            pp as u32,
            false,
            true,
        )
        .into_iter()
        .collect()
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
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let pp = gpus.len().min(max_layer / 2);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        build_pipeline_plan(
            &format!("dualpipe_v_pp{pp}"),
            graph,
            &groups,
            &|l, ns| v_fold_stage(l, ns, max_layer),
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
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
        _oracle: &OracleTable,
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
        let per = max_layer.div_ceil(pp);
        build_pipeline_plan(
            &format!("dualpipe_full_pp{pp}"),
            graph,
            &groups,
            &|l, _| (l as usize / per).min(pp - 1),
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
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let pp = gpus.len().min(max_layer / 2);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        build_pipeline_plan(
            &format!("bitpipe_zb_pp{pp}"),
            graph,
            &groups,
            &|l, ns| {
                let block = (l as usize) % (2 * ns);
                if block < ns {
                    block
                } else {
                    2 * ns - 1 - block
                }
            },
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, _| ValueLifecycle::Keep,
            true,
            (pp + 1) as u32,
            false,
            true,
        )
        .into_iter()
        .collect()
    }
}
