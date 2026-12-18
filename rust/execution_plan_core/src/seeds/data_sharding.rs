// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Data-sharding and hybrid FSDP2 / HSDP / ZeRO-Offload seed generators (5 seeds).
//!
//! # Purpose and Design Rationale
//! Emits full-cluster and hybrid data-sharding seeds spanning DDP, FSDP2 (ZeRO-3 and
//! ZeRO-2), 2D HSDP (+ Context Parallelism), ZeRO-Offload/Infinity, Pipeline+FSDP/HSDP,
//! and Selective Activation Checkpointing over FSDP2.
//!
//! # Academic Background and Formal Definitions
//! - **ZeRO / FSDP2 / 2D HSDP**: Partitions persistent model state `(theta, g, m, v)` across
//!   `dp_shard` devices within high-bandwidth domains and replicates across `dp_replicate`
//!   outer domains (`W = dp_replicate * dp_shard * cp`).
//!
//! # Public API Overview
//! - [`FsdpReplicatedSeed`], [`HsdpCpHybridSeed`], [`ZeroOffloadInfinitySeed`],
//!   [`PipeFsdpHsdpSeed`], [`SelectiveMemorySeed`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::seeds::data_sharding::FsdpReplicatedSeed;
//! use execution_plan_core::traits::SeedGenerator;
//!
//! assert_eq!(FsdpReplicatedSeed.name(), "fsdp_replicated");
//! ```
//!
//! # References
//! - Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter
//!   Models," SC 2020.
//! - Zhao et al., "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel,"
//!   VLDB 2023.
//! - Ren et al., "ZeRO-Offload: Democratizing Billion-Scale Model Training," USENIX ATC 2021.

use crate::ir::plan::{BlockParallelSpec, PlanState, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::TaskGraph;
use crate::seeds::{
    balanced_contiguous_stage_map, build_data_parallel_plan, build_pipeline_plan,
    oracle_layer_costs, partition_stage_groups,
};
use crate::traits::SeedGenerator;

/// Generates DDP, FSDP2 ZeRO-3, and FSDP2 ZeRO-2 full-cluster seeds.
#[derive(Debug, Default, Clone, Copy)]
pub struct FsdpReplicatedSeed;

impl SeedGenerator for FsdpReplicatedSeed {
    fn name(&self) -> &'static str {
        "fsdp_replicated"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let w = topology.gpu_devices().len() as u32;
        if w == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some(p) = build_data_parallel_plan(
            "ddp",
            graph,
            topology,
            BlockParallelSpec::new(1, w, 1, 1, 1, 1),
            false,
            false,
            ValueLifecycle::Keep,
        ) {
            out.push(p);
        }
        if w > 1 {
            if let Some(p) = build_data_parallel_plan(
                "fsdp2_zero3",
                graph,
                topology,
                BlockParallelSpec::new(w, 1, 1, 1, 1, 1),
                true,
                false,
                ValueLifecycle::Keep,
            ) {
                out.push(p);
            }
            if let Some(p) = build_data_parallel_plan(
                "fsdp2_zero2",
                graph,
                topology,
                BlockParallelSpec::new(w, 1, 1, 1, 1, 1),
                false,
                false,
                ValueLifecycle::Keep,
            ) {
                out.push(p);
            }
            if graph.wave.num_microbatches > 1 {
                if let Some(mut p) = build_data_parallel_plan(
                    "fsdp2_zero3_nosync",
                    graph,
                    topology,
                    BlockParallelSpec::new(w, 1, 1, 1, 1, 1),
                    true,
                    false,
                    ValueLifecycle::Keep,
                ) {
                    for s in &mut p.state_residencies {
                        s.defer_grad_sync = true;
                    }
                    out.push(p);
                }
                if let Some(mut p) = build_data_parallel_plan(
                    "fsdp2_zero2_nosync",
                    graph,
                    topology,
                    BlockParallelSpec::new(w, 1, 1, 1, 1, 1),
                    false,
                    false,
                    ValueLifecycle::Keep,
                ) {
                    for s in &mut p.state_residencies {
                        s.defer_grad_sync = true;
                    }
                    out.push(p);
                }
            }
        }
        out
    }
}

/// Generates 2D HSDP (`dp_replicate x dp_shard`) and FSDP2 + Context Parallelism hybrids.
#[derive(Debug, Default, Clone, Copy)]
pub struct HsdpCpHybridSeed;

impl SeedGenerator for HsdpCpHybridSeed {
    fn name(&self) -> &'static str {
        "hsdp_cp_hybrid"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let w = topology.gpu_devices().len() as u32;
        if w < 4 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for dp_rep in [2u32, 4u32] {
            if w > dp_rep && w % dp_rep == 0 {
                let dp_shard = w / dp_rep;
                if let Some(p) = build_data_parallel_plan(
                    &format!("hsdp_{dp_rep}x{dp_shard}"),
                    graph,
                    topology,
                    BlockParallelSpec::new(dp_shard, dp_rep, 1, 1, 1, 1),
                    true,
                    false,
                    ValueLifecycle::Keep,
                ) {
                    out.push(p);
                }
                if graph.wave.num_microbatches > 1 {
                    if let Some(mut p) = build_data_parallel_plan(
                        &format!("hsdp_{dp_rep}x{dp_shard}_zero2_nosync"),
                        graph,
                        topology,
                        BlockParallelSpec::new(dp_shard, dp_rep, 1, 1, 1, 1),
                        false,
                        false,
                        ValueLifecycle::Keep,
                    ) {
                        for s in &mut p.state_residencies {
                            s.defer_grad_sync = true;
                        }
                        out.push(p);
                    }
                }
            }
        }
        for cp in [2u32, 4u32, 8u32, 16u32, 32u32, 64u32] {
            if w >= cp && w % cp == 0 {
                let dp_shard = w / cp;
                // Under FSDP + CP, all `w` ranks share the same weights and shard parameters
                // across the full `w`-GPU world while sharding activations across `cp`.
                let patch_full_fsdp = |p: &mut PlanState| {
                    for s in &mut p.state_residencies {
                        if s.devices.len() as u32 == w {
                            s.shard_group_size = w;
                            s.shard_axes = vec!["dp_shard".to_string(), "cp".to_string()];
                        }
                    }
                };
                if let Some(mut p) = build_data_parallel_plan(
                    &format!("fsdp_cp{cp}"),
                    graph,
                    topology,
                    BlockParallelSpec::new(dp_shard, 1, 1, 1, cp, 1),
                    true,
                    false,
                    ValueLifecycle::Keep,
                ) {
                    patch_full_fsdp(&mut p);
                    out.push(p);
                }
                if let Some(mut p) = build_data_parallel_plan(
                    &format!("fsdp_cp{cp}_remat"),
                    graph,
                    topology,
                    BlockParallelSpec::new(dp_shard, 1, 1, 1, cp, 1),
                    true,
                    false,
                    ValueLifecycle::Recompute,
                ) {
                    patch_full_fsdp(&mut p);
                    out.push(p);
                }
                if let Some(mut p) = build_data_parallel_plan(
                    &format!("fsdp_cp{cp}_attn_remat"),
                    graph,
                    topology,
                    BlockParallelSpec::new(dp_shard, 1, 1, 1, cp, 1),
                    true,
                    false,
                    ValueLifecycle::SelectiveRemat {
                        mode: "attn_only".to_string(),
                    },
                ) {
                    patch_full_fsdp(&mut p);
                    out.push(p);
                }
            }
        }
        out
    }
}

/// Generates ZeRO-Offload / ZeRO-Infinity seeds with CPU state offload and/or activation host offload.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZeroOffloadInfinitySeed;

impl SeedGenerator for ZeroOffloadInfinitySeed {
    fn name(&self) -> &'static str {
        "zero_offload_infinity"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let w = gpus.len() as u32;
        if w == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some(p) = build_data_parallel_plan(
            "zero_cpu_offload",
            graph,
            topology,
            BlockParallelSpec::new(w, 1, 1, 1, 1, 1),
            true,
            true,
            ValueLifecycle::Recompute,
        ) {
            out.push(p);
        }
        if let Some(host_dev) = topology.host_cpu_for_gpu(gpus[0]) {
            if let Some(p) = build_data_parallel_plan(
                "zero_infinity_host_act",
                graph,
                topology,
                BlockParallelSpec::new(w, 1, 1, 1, 1, 1),
                true,
                true,
                ValueLifecycle::HostOffload {
                    host_device: host_dev,
                },
            ) {
                out.push(p);
            }
        }
        out
    }
}

/// Generates 2D Pipeline + FSDP2/HSDP hybrid seeds across topology domains.
#[derive(Debug, Default, Clone, Copy)]
pub struct PipeFsdpHsdpSeed;

impl SeedGenerator for PipeFsdpHsdpSeed {
    fn name(&self) -> &'static str {
        "pipe_fsdp_hsdp"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let w = gpus.len();
        if w < 4 {
            return Vec::new();
        }
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let costs = oracle_layer_costs(graph, oracle);
        let mut out = Vec::new();
        for pp in [2usize, 4usize] {
            if w > pp && w % pp == 0 && max_layer >= pp {
                let dp_shard = (w / pp) as u32;
                let groups = partition_stage_groups(&gpus, pp);
                let stage_map = balanced_contiguous_stage_map(&costs, pp);
                for (suffix, reshard) in [("", true), ("_zero2", false)] {
                    if let Some(mut p) = build_pipeline_plan(
                        &format!("pipe{pp}_fsdp{dp_shard}{suffix}"),
                        graph,
                        &groups,
                        &|layer, _| stage_map[(layer as usize).min(stage_map.len() - 1)],
                        BlockParallelSpec::new(dp_shard, 1, 1, 1, 1, 1),
                        reshard,
                        false,
                        &|_, _| ValueLifecycle::Keep,
                        false,
                        graph.wave.num_microbatches.min(pp as u32 * 2),
                        false,
                        true,
                    ) {
                        if graph.wave.num_microbatches > 1 {
                            for s in &mut p.state_residencies {
                                s.defer_grad_sync = true;
                            }
                        }
                        out.push(p);
                    }
                }
            }
        }
        out
    }
}

/// Generates FSDP2 + full/selective activation checkpointing seeds for tight HBM budgets.
#[derive(Debug, Default, Clone, Copy)]
pub struct SelectiveMemorySeed;

impl SeedGenerator for SelectiveMemorySeed {
    fn name(&self) -> &'static str {
        "selective_memory"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let w = topology.gpu_devices().len() as u32;
        if w == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (tag, lc) in [
            ("fsdp2_full_remat", ValueLifecycle::Recompute),
            (
                "fsdp2_sac_attn",
                ValueLifecycle::SelectiveRemat {
                    mode: "attn_only".to_string(),
                },
            ),
            (
                "fsdp2_sac_ffn",
                ValueLifecycle::SelectiveRemat {
                    mode: "ffn_only".to_string(),
                },
            ),
        ] {
            if let Some(p) = build_data_parallel_plan(
                tag,
                graph,
                topology,
                BlockParallelSpec::new(w, 1, 1, 1, 1, 1),
                true,
                false,
                lc,
            ) {
                out.push(p);
            }
        }
        out
    }
}
