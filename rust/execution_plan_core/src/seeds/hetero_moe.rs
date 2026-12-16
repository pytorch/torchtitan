// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Heterogeneous 3D/Alpa/Mist, DAG/Multimodal, Looped, and MoE EP seed generators (5 seeds).
//!
//! # Purpose and Design Rationale
//! Handles heterogeneous architectures (Vision+Language DAGs, hybrid Mamba/Transformer,
//! Looped Transformers with tied weights, and sparse MoE layers) through five specialized
//! seed generators: `AlpaMistDp`, `DagHeteroMetis`, `MultimodalBubbleFill`, `LoopPP`, and
//! `MoeOverlapDual`.
//!
//! # Academic Background and Formal Definitions
//! - **Alpa / Mist Hierarchical 3D Mesh**: Maps intra-block Tensor+Sequence Parallelism (`TP/SP`)
//!   inside fast NVSwitch domains, FSDP2 across outer domains, and Pipeline Parallelism across
//!   node boundaries.
//! - **MoE Dual-Stream EP**: Assigns `ep > 1` with `DataLayout::EpRouted` exclusively to MoE
//!   layers while keeping dense Attention layers on `dp_shard` / `tp` with `DataLayout::ShardSeq`.
//!
//! # Public API Overview
//! - [`AlpaMistDpSeed`], [`DagHeteroMetisSeed`], [`MultimodalBubbleFillSeed`],
//!   [`LoopPPSeed`], [`MoeOverlapDualSeed`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::seeds::hetero_moe::MoeOverlapDualSeed;
//! use execution_plan_core::traits::SeedGenerator;
//!
//! assert_eq!(MoeOverlapDualSeed.name(), "moe_overlap_dual");
//! ```
//!
//! # References
//! - Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
//!   Deep Learning," OSDI 2022.
//! - Zhu et al., "Mist: Efficient Distributed Training of Large Language Models via
//!   Memory-Parallelism Co-Optimization," EuroSys 2025.
//! - DeepSeek-AI, "DeepSeek-V3 Technical Report," arXiv:2412.19437, 2024.

use crate::ir::plan::{
    BlockParallelSpec, DataLayout, EdgeLayoutSpec, PlanState, ScheduleSpec, SlackInsertionPolicy,
    StateResidency, UnitBinding, ValueLifecycle,
};
use crate::ir::probe::OracleTable;
use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
use crate::ir::{ExecUnitKind, TaskGraph, ValueKind};
use crate::seeds::{
    balanced_contiguous_stage_map, build_data_parallel_plan, build_pipeline_plan,
    default_compile_mode, oracle_layer_costs, partition_stage_groups,
};
use crate::traits::SeedGenerator;

/// Alpa / Mist 2D/3D mesh seed sweeping intra-node `TP/SP` combined with `FSDP2` and `PP`.
#[derive(Debug, Default, Clone, Copy)]
pub struct AlpaMistDpSeed;

impl SeedGenerator for AlpaMistDpSeed {
    fn name(&self) -> &'static str {
        "alpa_mist_dp"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let gpus = topology.gpu_devices();
        let w = gpus.len() as u32;
        if w < 2 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for tp in [2u32, 4u32, 8u32] {
            if w >= tp && w % tp == 0 {
                let dp_shard = w / tp;
                if let Some(p) = build_data_parallel_plan(
                    &format!("alpa_fsdp{dp_shard}_tp{tp}"),
                    graph,
                    topology,
                    BlockParallelSpec::new(dp_shard, 1, tp, tp, 1, 1),
                    true,
                    false,
                    ValueLifecycle::Keep,
                ) {
                    out.push(p);
                }
            }
        }
        out
    }
}

/// Weighted DAG partitioning seed balancing heterogeneous layer parameter/activation bytes.
#[derive(Debug, Default, Clone, Copy)]
pub struct DagHeteroMetisSeed;

impl SeedGenerator for DagHeteroMetisSeed {
    fn name(&self) -> &'static str {
        "dag_hetero_metis"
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
        // Compute per-layer weight from state bytes + output activation bytes.
        let mut layer_w = vec![1u64; max_layer];
        for u in &graph.units {
            if u.kind == ExecUnitKind::Forward {
                let sw = u
                    .state_id
                    .map(|s| graph.states[s as usize].param_bytes)
                    .unwrap_or(0);
                let aw: u64 = u
                    .outputs
                    .iter()
                    .map(|&v| graph.values[v as usize].nbytes)
                    .sum();
                layer_w[u.layer_id as usize] += sw / 1024 + aw / 1024;
            }
        }
        let total: u64 = layer_w.iter().sum();
        let target = (total / pp as u64).max(1);
        let mut layer_stage = vec![0usize; max_layer];
        let mut acc = 0u64;
        let mut st = 0usize;
        for l in 0..max_layer {
            layer_stage[l] = st;
            acc += layer_w[l];
            if acc >= target && st + 1 < pp {
                st += 1;
                acc = 0;
            }
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        build_pipeline_plan(
            &format!("dag_hetero_weighted_pp{pp}"),
            graph,
            &groups,
            &|l, _| layer_stage[(l as usize).min(max_layer - 1)],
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

/// Multimodal / heterogeneous branch seed placing BubbleRemat on heavy encoder/decoder stages.
#[derive(Debug, Default, Clone, Copy)]
pub struct MultimodalBubbleFillSeed;

impl SeedGenerator for MultimodalBubbleFillSeed {
    fn name(&self) -> &'static str {
        "multimodal_bubble_fill"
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
            &format!("multimodal_bubble_pp{pp}"),
            graph,
            &groups,
            &|l, _| stage_map[(l as usize).min(stage_map.len() - 1)],
            BlockParallelSpec::new(dp, 1, 1, 1, 1, 1),
            true,
            false,
            &|_, _| ValueLifecycle::BubbleRemat {
                mode: "attn_only".to_string(),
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

/// Tied-weight / Looped Transformer pipeline seed co-locating all units sharing a `StateId`.
#[derive(Debug, Default, Clone, Copy)]
pub struct LoopPPSeed;

impl SeedGenerator for LoopPPSeed {
    fn name(&self) -> &'static str {
        "loop_pp"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let has_tied = graph.states.iter().any(|s| s.tied_unit_ids.len() > 3);
        if !has_tied {
            return Vec::new();
        }
        let gpus = topology.gpu_devices();
        let num_states = graph.states.len().max(1);
        let pp = gpus.len().min(num_states);
        if pp < 2 || gpus.len() % pp != 0 {
            return Vec::new();
        }
        let dp = (gpus.len() / pp) as u32;
        let groups = partition_stage_groups(&gpus, pp);
        let per_s = num_states.div_ceil(pp);
        let parallel = BlockParallelSpec::new(dp, 1, 1, 1, 1, 1);

        let unit_bindings: Vec<UnitBinding> = graph
            .units
            .iter()
            .enumerate()
            .map(|(uid, u)| {
                let st = u
                    .state_id
                    .map(|sid| (sid as usize / per_s).min(pp - 1))
                    .unwrap_or(0);
                UnitBinding {
                    devices: groups[st].clone(),
                    parallel,
                    compile_mode: default_compile_mode(graph, uid),
                }
            })
            .collect();
        let state_residencies: Vec<StateResidency> = graph
            .states
            .iter()
            .map(|s| {
                let st = (s.id as usize / per_s).min(pp - 1);
                StateResidency {
                    state_id: s.id,
                    devices: groups[st].clone(),
                    shard_axes: if dp > 1 {
                        vec!["dp_shard".to_string()]
                    } else {
                        Vec::new()
                    },
                    shard_group_size: dp,
                    reshard_after_forward: dp > 1,
                    cpu_offload: false,
                    defer_grad_sync: false,
                    prefetch_distance: if dp > 1 { 1 } else { 0 },
                }
            })
            .collect();
        let n = graph.units.len() as i32;
        Some(PlanState {
            seed_name: format!("loop_pp{pp}"),
            unit_bindings,
            edge_layouts: vec![EdgeLayoutSpec::default(); graph.values.len()],
            state_residencies,
            value_lifecycles: vec![ValueLifecycle::Keep; graph.values.len()],
            schedule: ScheduleSpec {
                unit_priority: (0..graph.units.len()).map(|i| n - i as i32).collect(),
                mb_priority_slope: 256,
                max_active_microbatches: pp as u32,
                defer_backward_weight: true,
                slack_insertion_policy: SlackInsertionPolicy::InFlightLookaheadGuard,
                staggered_optimizer: false,
                cuda_graph_segments: Vec::new(),
            },
        })
        .into_iter()
        .collect()
    }
}

/// Heterogeneous MoE Expert Parallelism seed pairing `EP` on MoE units with `FSDP2`/`SP` on dense units.
#[derive(Debug, Default, Clone, Copy)]
pub struct MoeOverlapDualSeed;

impl SeedGenerator for MoeOverlapDualSeed {
    fn name(&self) -> &'static str {
        "moe_overlap_dual"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        _oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let has_moe = graph.archetypes.iter().any(|a| a.is_moe);
        let gpus = topology.gpu_devices();
        let w = gpus.len() as u32;
        if !has_moe || w < 2 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for ep in [w, (w / 2).max(2)] {
            if ep > w || w % ep != 0 {
                continue;
            }
            let dp_for_moe = w / ep;
            let dense_spec = BlockParallelSpec::new(w, 1, 1, 1, 1, 1);
            let moe_spec = BlockParallelSpec::new(dp_for_moe, 1, 1, 1, 1, ep);

            let unit_bindings: Vec<UnitBinding> = graph
                .units
                .iter()
                .enumerate()
                .map(|(uid, u)| {
                    let is_moe = graph.archetypes[u.archetype_id as usize].is_moe;
                    UnitBinding {
                        devices: gpus.clone(),
                        parallel: if is_moe { moe_spec } else { dense_spec },
                        compile_mode: default_compile_mode(graph, uid),
                    }
                })
                .collect();

            let edge_layouts: Vec<EdgeLayoutSpec> = graph
                .values
                .iter()
                .map(|v| {
                    let src_moe = v
                        .producer
                        .map(|p| graph.archetypes[graph.units[p as usize].archetype_id as usize].is_moe)
                        .unwrap_or(false);
                    let dst_moe = v
                        .consumers
                        .first()
                        .map(|&c| graph.archetypes[graph.units[c as usize].archetype_id as usize].is_moe)
                        .unwrap_or(false);
                    EdgeLayoutSpec {
                        src_layout: if src_moe {
                            DataLayout::EpRouted
                        } else {
                            DataLayout::Replicated
                        },
                        dst_layout: if dst_moe {
                            DataLayout::EpRouted
                        } else {
                            DataLayout::Replicated
                        },
                        comm_alg: if src_moe || dst_moe {
                            CollectiveAlgorithm::TwoDimHierAllToAll
                        } else {
                            CollectiveAlgorithm::Auto
                        },
                    }
                })
                .collect();

            let state_residencies: Vec<StateResidency> = graph
                .states
                .iter()
                .map(|s| {
                    let is_moe = s
                        .tied_unit_ids
                        .first()
                        .map(|&u| graph.archetypes[graph.units[u as usize].archetype_id as usize].is_moe)
                        .unwrap_or(false);
                    StateResidency {
                        state_id: s.id,
                        devices: gpus.clone(),
                        shard_axes: if is_moe {
                            vec!["ep".to_string(), "dp_shard".to_string()]
                        } else {
                            vec!["dp_shard".to_string()]
                        },
                        shard_group_size: if is_moe { dp_for_moe } else { w },
                        reshard_after_forward: true,
                        cpu_offload: false,
                        defer_grad_sync: false,
                        prefetch_distance: 1,
                    }
                })
                .collect();

            let n = graph.units.len() as i32;
            out.push(PlanState {
                seed_name: format!("moe_ep{ep}_fsdp"),
                unit_bindings,
                edge_layouts,
                state_residencies,
                value_lifecycles: graph
                    .values
                    .iter()
                    .map(|v| {
                        if v.kind == ValueKind::Transient {
                            ValueLifecycle::Keep
                        } else {
                            ValueLifecycle::Keep
                        }
                    })
                    .collect(),
                schedule: ScheduleSpec {
                    unit_priority: (0..graph.units.len()).map(|i| n - i as i32).collect(),
                    mb_priority_slope: 256,
                    max_active_microbatches: graph.wave.num_microbatches.max(1),
                    defer_backward_weight: true,
                    slack_insertion_policy: SlackInsertionPolicy::InFlightLookaheadGuard,
                    staggered_optimizer: false,
                    cuda_graph_segments: Vec::new(),
                },
            });
        }
        out
    }
}
