// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Memory-balanced pipeline, selective rematerialization, and offload seeds (5 seeds).
//!
//! # Purpose and Design Rationale
//! Targets memory-bound training regimes with five literature-grounded strategies:
//! `AdaPipe` (adaptive per-stage recompute gradient), `CheckmateSac` (selective remat),
//! `PipeOffload` (early-stage pinned host offload), `BPipePeerOffload` (peer GPU memory
//! balancing), and `ChimeraBidir` (bidirectional replicated stages).
//!
//! # Academic Background and Formal Definitions
//! - **Early-Stage Activation Imbalance**: Under `1F1B`, stage `s` holds `P - s` in-flight
//!   activations simultaneously. Balancing memory across stages via graduated recompute
//!   (AdaPipe), async PCIe host offload (PipeOffload), or peer GPU transfer (BPipe)
//!   eliminates the stage-0 memory wall without stalling compute.
//!
//! # Public API Overview
//! - [`AdaPipeSeed`], [`CheckmateSacSeed`], [`PipeOffloadSeed`], [`BPipePeerOffloadSeed`],
//!   [`ChimeraBidirSeed`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::seeds::memory_offload::BPipePeerOffloadSeed;
//! use execution_plan_core::traits::SeedGenerator;
//!
//! assert_eq!(BPipePeerOffloadSeed.name(), "bpipe_peer_offload");
//! ```
//!
//! # References
//! - Sun et al., "AdaPipe: Optimizing Pipeline Parallelism with Adaptive Recomputation
//!   and Partitioning," ASPLOS 2024.
//! - Jain et al., "Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization,"
//!   MLSys 2020.
//! - Kim et al., "BPipe: Memory-Balanced Pipeline Parallelism for Training Large Language
//!   Models," ICML 2023.
//! - Li and Hoefler, "Chimera: Efficiently Training Large-Scale Neural Networks with
//!   Bidirectional Pipelines," SC 2021.
//! - Wan et al., "PipeOffload: Improving Scalability of Pipeline Parallelism with Memory
//!   Optimization," arXiv:2503.01328, 2025.
//! - Lv et al., "Full Parameter Fine-Tuning for Large Language Models with Limited Resources,"
//!   ACL 2024 (LOMO fused in-backward layer-wise parameter update).

use crate::ir::plan::{BlockParallelSpec, PlanState, ValueLifecycle};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::TaskGraph;
use crate::seeds::{
    balanced_contiguous_stage_map, build_pipeline_plan, oracle_layer_costs, partition_stage_groups,
};
use crate::traits::SeedGenerator;

/// AdaPipe graduated stage-wise recomputation (heavy recompute on early stages, Keep on late stages).
#[derive(Debug, Default, Clone, Copy)]
pub struct AdaPipeSeed;

impl SeedGenerator for AdaPipeSeed {
    fn name(&self) -> &'static str {
        "adapipe"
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
        build_pipeline_plan(
            &format!("adapipe_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, val| {
                let stage = val
                    .producer
                    .map(|p| {
                        let lid = graph.units[p as usize].layer_id as usize;
                        stage_map[lid.min(stage_map.len() - 1)]
                    })
                    .unwrap_or(0);
                if stage * 3 < pp {
                    ValueLifecycle::Recompute
                } else if stage * 3 < pp * 2 {
                    ValueLifecycle::SelectiveRemat {
                        mode: "attn_only".to_string(),
                    }
                } else {
                    ValueLifecycle::Keep
                }
            },
            true,
            pp as u32,
            false,
            true,
        )
        .into_iter()
        .collect()
    }
}

/// Checkmate / Selective Activation Checkpointing seed alternating SAC and Keep across layers.
#[derive(Debug, Default, Clone, Copy)]
pub struct CheckmateSacSeed;

impl SeedGenerator for CheckmateSacSeed {
    fn name(&self) -> &'static str {
        "checkmate_sac"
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
        build_pipeline_plan(
            "checkmate_sac_alternating",
            graph,
            &[gpus],
            &|_, _| 0,
            BlockParallelSpec::new(w, 1, 1, 1, 1, 1),
            true,
            false,
            &|vid, _| {
                if vid % 2 == 0 {
                    ValueLifecycle::SelectiveRemat {
                        mode: "attn_only".to_string(),
                    }
                } else {
                    ValueLifecycle::Keep
                }
            },
            false,
            graph.wave.num_microbatches.max(1),
            false,
            false,
        )
        .into_iter()
        .collect()
    }
}

/// PipeOffload seed offloading early-stage activations to pinned host RAM over PCIe.
#[derive(Debug, Default, Clone, Copy)]
pub struct PipeOffloadSeed;

impl SeedGenerator for PipeOffloadSeed {
    fn name(&self) -> &'static str {
        "pipe_offload"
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
        if let Some(p) = build_pipeline_plan(
            &format!("pipe_offload_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, val| {
                let stage = val
                    .producer
                    .map(|p| {
                        let lid = graph.units[p as usize].layer_id as usize;
                        stage_map[lid.min(stage_map.len() - 1)]
                    })
                    .unwrap_or(0);
                if stage * 2 < pp {
                    if let Some(host_dev) = topology.host_cpu_for_gpu(groups[stage][0]) {
                        return ValueLifecycle::HostOffload {
                            host_device: host_dev,
                        };
                    }
                }
                ValueLifecycle::Keep
            },
            true,
            pp as u32,
            false,
            true,
        ) {
            out.push(p);
        }
        // Extreme small-cluster pure-GPU full-parameter training (Lv et al., ACL 2024 LOMO):
        // parameter-byte-balanced PP stages + full recompute + fused in-backward layer-wise
        // SGD update (`staggered_optimizer = true`), reducing persistent GPU gradient memory
        // from O(L) to O(1) active layer with zero CPU offload.
        if graph.wave.num_microbatches <= 1
            && dp == 1
            && graph.states.iter().all(|s| s.opt_bytes == 0)
        {
            let mut layer_bytes = vec![0u64; max_layer];
            for u in &graph.units {
                if u.kind == crate::ir::ExecUnitKind::Forward {
                    if let Some(sid) = u.state_id {
                        layer_bytes[u.layer_id as usize] = layer_bytes[u.layer_id as usize]
                            .saturating_add(graph.states[sid as usize].param_bytes);
                    }
                }
            }
            let total_bytes: u64 = layer_bytes.iter().copied().sum();
            let target_per_stage = (total_bytes / (pp as u64)).max(1);
            let mut layer_to_stage = vec![0usize; max_layer];
            let mut cur_stage = 0usize;
            let mut cur_bytes = 0u64;
            for (l, &b) in layer_bytes.iter().enumerate() {
                let remaining_layers = max_layer - l;
                let remaining_stages = pp - cur_stage;
                if cur_stage + 1 < pp
                    && cur_bytes > 0
                    && (cur_bytes.saturating_add(b / 2) >= target_per_stage
                        || remaining_layers <= remaining_stages - 1)
                {
                    cur_stage += 1;
                    cur_bytes = 0;
                }
                layer_to_stage[l] = cur_stage;
                cur_bytes = cur_bytes.saturating_add(b);
            }
            if let Some(p) = build_pipeline_plan(
                &format!("pipe_lomo_pp{pp}"),
                graph,
                &groups,
                &|l, _| layer_to_stage[(l as usize).min(max_layer - 1)],
                BlockParallelSpec::new(1, 1, 1, 1, 1, 1),
                false,
                false,
                &|_, _| ValueLifecycle::Recompute,
                false,
                1,
                true,
                false,
            ) {
                out.push(p);
            }
        }
        // Extreme small-cluster full-parameter training with CPU state offload + full recompute:
        // partition stages across PP=pp with layer-wise CPU state offload + full recompute.
        if let Some(p) = build_pipeline_plan(
            &format!("pipe_cpu_offload_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            true,
            &|_, _| ValueLifecycle::Recompute,
            false,
            graph.wave.num_microbatches.min(pp as u32),
            false,
            true,
        ) {
            out.push(p);
        }
        // Depth-1 gradient-accumulation variant guaranteeing that any model feasible at M=1
        // under CPU state offload + full recompute remains strictly feasible for arbitrary M > 1.
        if graph.wave.num_microbatches > 1 {
            if let Some(p) = build_pipeline_plan(
                &format!("pipe_cpu_offload_minmem_pp{pp}"),
                graph,
                &groups,
                &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
                BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
                true,
                true,
                &|_, _| ValueLifecycle::Recompute,
                false,
                1,
                false,
                true,
            ) {
                out.push(p);
            }
        }
        out
    }
}

/// BPipe peer-GPU activation offload balancing early-stage memory onto late stages.
#[derive(Debug, Default, Clone, Copy)]
pub struct BPipePeerOffloadSeed;

impl SeedGenerator for BPipePeerOffloadSeed {
    fn name(&self) -> &'static str {
        "bpipe_peer_offload"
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
        build_pipeline_plan(
            &format!("bpipe_peer_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, val| {
                let stage = val
                    .producer
                    .map(|p| {
                        let lid = graph.units[p as usize].layer_id as usize;
                        stage_map[lid.min(stage_map.len() - 1)]
                    })
                    .unwrap_or(0);
                if stage * 2 < pp {
                    let mirror_stage = pp - 1 - stage;
                    ValueLifecycle::PeerOffload {
                        peer_device: groups[mirror_stage][0],
                    }
                } else {
                    ValueLifecycle::Keep
                }
            },
            true,
            pp as u32,
            false,
            true,
        )
        .into_iter()
        .collect()
    }
}

/// Chimera bidirectional pipeline with 2x replicated parameter groups reducing bubbles.
#[derive(Debug, Default, Clone, Copy)]
pub struct ChimeraBidirSeed;

impl SeedGenerator for ChimeraBidirSeed {
    fn name(&self) -> &'static str {
        "chimera_bidir"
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
            &format!("chimera_bidir_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(1, dp_rep, 1, 1, 1, 1),
            false,
            false,
            &|_, _| ValueLifecycle::Keep,
            false,
            (pp * 2) as u32,
            false,
            true,
        )
        .into_iter()
        .collect()
    }
}
