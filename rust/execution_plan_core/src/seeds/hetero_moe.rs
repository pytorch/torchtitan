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
    BlockParallelSpec, EdgeLayoutSpec, PlanState, ScheduleSpec, SlackInsertionPolicy,
    StateResidency, UnitBinding, ValueLifecycle,
};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{ExecUnitKind, TaskGraph};
use crate::seeds::{
    balanced_contiguous_stage_map, build_data_parallel_plan, build_pipeline_plan,
    default_compile_mode, oracle_layer_costs, partition_stage_groups, state_tied_devices,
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
                let (devs, cross_stage_tied) = state_tied_devices(s, &unit_bindings, &groups[st]);
                if cross_stage_tied {
                    return StateResidency {
                        state_id: s.id,
                        devices: devs,
                        shard_axes: vec!["dp_replicate".to_string()],
                        shard_group_size: 1,
                        reshard_after_forward: false,
                        cpu_offload: false,
                        defer_grad_sync: false,
                        prefetch_distance: 0,
                    };
                }
                StateResidency {
                    state_id: s.id,
                    devices: devs,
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

/// Heterogeneous MoE Expert Parallelism seed pairing `EP` on MoE units with `FSDP2`/`SP` on dense units,
/// including topology-aware hybrid `PP x EP` (`pipe{pp}_ep{ep}`) stages that keep EP AllToAll inside
/// high-bandwidth physical domains (e.g., intra-node NVSwitch) while pipelining across outer domains.
#[derive(Debug, Default, Clone, Copy)]
pub struct MoeOverlapDualSeed;

fn build_moe_plan(
    seed_name: String,
    graph: &TaskGraph,
    stage_groups: &[Vec<crate::ir::DeviceId>],
    layer_map: &[usize],
    ep: u32,
    cp: u32,
    reshard_after_forward: bool,
    defer_grad_sync: bool,
    lifecycle: ValueLifecycle,
    max_active_microbatches: u32,
) -> Option<PlanState> {
    let pp = stage_groups.len();
    if pp == 0 {
        return None;
    }
    let stage_size = stage_groups[0].len() as u32;
    let eff_cp = cp.max(1);
    let ep_cp = ep.saturating_mul(eff_cp);
    if ep < 2 || ep_cp > stage_size || stage_size % ep_cp != 0 {
        return None;
    }
    let dp_for_moe = stage_size / ep_cp;
    let dp_for_dense = stage_size / eff_cp;
    let dense_spec = BlockParallelSpec::new(dp_for_dense, 1, 1, 1, eff_cp, 1);
    let moe_spec = BlockParallelSpec::new(dp_for_moe, 1, 1, 1, eff_cp, ep);

    let unit_bindings: Vec<UnitBinding> = graph
        .units
        .iter()
        .enumerate()
        .map(|(uid, u)| {
            let st = layer_map
                .get(u.layer_id as usize)
                .copied()
                .unwrap_or(0)
                .min(pp - 1);
            let is_moe = graph.archetypes[u.archetype_id as usize].is_moe;
            UnitBinding {
                devices: stage_groups[st].clone(),
                parallel: if is_moe { moe_spec } else { dense_spec },
                compile_mode: default_compile_mode(graph, uid),
            }
        })
        .collect();

    // Decoder-layer boundaries exchange dense hidden states `[B, S, D]` (`Replicated`),
    // while MoE dispatch/combine AllToAll executes internally within each `ep > 1` unit.
    let edge_layouts = vec![EdgeLayoutSpec::default(); graph.values.len()];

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
                    cpu_offload: false,
                    defer_grad_sync: false,
                    prefetch_distance: 0,
                };
            }
            let is_moe = s
                .tied_unit_ids
                .first()
                .map(|&u| graph.archetypes[graph.units[u as usize].archetype_id as usize].is_moe)
                .unwrap_or(false);
            StateResidency {
                state_id: s.id,
                devices: devs,
                shard_axes: if is_moe {
                    vec!["ep".to_string(), "dp_shard".to_string()]
                } else {
                    vec!["dp_shard".to_string()]
                },
                shard_group_size: if is_moe { stage_size / ep } else { stage_size },
                reshard_after_forward,
                cpu_offload: false,
                defer_grad_sync,
                prefetch_distance: if stage_size > 1 { 2 } else { 0 },
            }
        })
        .collect();

    let is_pipeline = pp > 1;
    let defer_bw = is_pipeline;
    let unit_priority: Vec<i32> = graph
        .units
        .iter()
        .map(|u| {
            let lid = u.layer_id as i32;
            match u.kind {
                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => 90_000 + lid * 8,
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
    let mb_priority_slope = if is_pipeline { 256 } else { 100_000 };
    let effective_max_active = if is_pipeline {
        max_active_microbatches.max(1)
    } else {
        1
    };
    let slack_insertion_policy = if defer_bw {
        SlackInsertionPolicy::InFlightLookaheadGuard
    } else {
        SlackInsertionPolicy::WorkConserving
    };

    Some(PlanState {
        seed_name,
        unit_bindings,
        edge_layouts,
        state_residencies,
        value_lifecycles: vec![lifecycle; graph.values.len()],
        schedule: ScheduleSpec {
            unit_priority,
            mb_priority_slope,
            max_active_microbatches: effective_max_active,
            defer_backward_weight: defer_bw,
            slack_insertion_policy,
            staggered_optimizer: false,
            cuda_graph_segments: Vec::new(),
        },
    })
}

impl SeedGenerator for MoeOverlapDualSeed {
    fn name(&self) -> &'static str {
        "moe_overlap_dual"
    }

    fn generate(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
    ) -> Vec<PlanState> {
        let has_moe = graph.archetypes.iter().any(|a| a.is_moe);
        let gpus = topology.gpu_devices();
        let w = gpus.len() as u32;
        if !has_moe || w < 2 {
            return Vec::new();
        }
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        let layer_costs = oracle_layer_costs(graph, oracle);
        let full_stage = vec![gpus.clone()];
        let full_map = vec![0usize; max_layer];
        let num_mbs = graph.wave.num_microbatches.max(1);

        // Discover distinct physical sub-domain sizes (e.g., intra-node NVSwitch GPU counts).
        let mut domain_sizes: Vec<u32> = topology
            .domains
            .iter()
            .filter_map(|d| {
                let sz = d.member_devices.len() as u32;
                (sz >= 2 && sz < w && w % sz == 0).then_some(sz)
            })
            .collect();
        domain_sizes.sort_unstable();
        domain_sizes.dedup();

        let mut out = Vec::new();

        // 1. Full-cluster (`PP = 1`) EP x FSDP2 candidates across `ep in {w, domain_sizes, w/2, 8, 4, 2}`.
        let mut ep_candidates: Vec<u32> = vec![w, (w / 2).max(2), 8, 4, 2];
        ep_candidates.extend(domain_sizes.iter().copied());
        ep_candidates.retain(|&e| e >= 2 && e <= w && w % e == 0);
        ep_candidates.sort_unstable();
        ep_candidates.dedup();
        ep_candidates.reverse();

        for ep in ep_candidates {
            if ep < 2 || ep > w || w % ep != 0 {
                continue;
            }
            if let Some(p) = build_moe_plan(
                format!("moe_ep{ep}_fsdp"),
                graph,
                &full_stage,
                &full_map,
                ep,
                1,
                true,
                false,
                ValueLifecycle::Keep,
                num_mbs,
            ) {
                out.push(p);
            }
            if let Some(p) = build_moe_plan(
                format!("moe_ep{ep}_fsdp_remat"),
                graph,
                &full_stage,
                &full_map,
                ep,
                1,
                true,
                false,
                ValueLifecycle::Recompute,
                num_mbs,
            ) {
                out.push(p);
            }
            if let Some(p) = build_moe_plan(
                format!("moe_ep{ep}_fsdp_attn_remat"),
                graph,
                &full_stage,
                &full_map,
                ep,
                1,
                true,
                false,
                ValueLifecycle::SelectiveRemat {
                    mode: "attn_only".to_string(),
                },
                num_mbs,
            ) {
                out.push(p);
            }
            if num_mbs > 1 {
                if let Some(p) = build_moe_plan(
                    format!("moe_ep{ep}_fsdp_nosync"),
                    graph,
                    &full_stage,
                    &full_map,
                    ep,
                    1,
                    true,
                    true,
                    ValueLifecycle::Keep,
                    num_mbs,
                ) {
                    out.push(p);
                }
                if let Some(p) = build_moe_plan(
                    format!("moe_ep{ep}_fsdp_nosync_remat"),
                    graph,
                    &full_stage,
                    &full_map,
                    ep,
                    1,
                    true,
                    true,
                    ValueLifecycle::Recompute,
                    num_mbs,
                ) {
                    out.push(p);
                }
                if let Some(p) = build_moe_plan(
                    format!("moe_ep{ep}_zero2_nosync"),
                    graph,
                    &full_stage,
                    &full_map,
                    ep,
                    1,
                    false,
                    true,
                    ValueLifecycle::Keep,
                    num_mbs,
                ) {
                    out.push(p);
                }
            }
            // 1b. Long-context MoE hybrid `EP x CP x FSDP + Remat` candidates (orthogonal
            //     intra-node EP + inter-node ZigZag Ring CP for 64K-1M+ MoE training).
            for cp in [2u32, 4u32, 8u32, 16u32, 32u32] {
                if w % (ep * cp) != 0 {
                    continue;
                }
                if let Some(p) = build_moe_plan(
                    format!("moe_ep{ep}_cp{cp}_remat"),
                    graph,
                    &full_stage,
                    &full_map,
                    ep,
                    cp,
                    true,
                    num_mbs > 1,
                    ValueLifecycle::Recompute,
                    num_mbs,
                ) {
                    out.push(p);
                }
                if let Some(p) = build_moe_plan(
                    format!("moe_ep{ep}_cp{cp}_attn_remat"),
                    graph,
                    &full_stage,
                    &full_map,
                    ep,
                    cp,
                    true,
                    num_mbs > 1,
                    ValueLifecycle::SelectiveRemat {
                        mode: "attn_only".to_string(),
                    },
                    num_mbs,
                ) {
                    out.push(p);
                }
            }
        }

        // 2. Topology-aware hybrid `PP x EP` stages keeping EP AllToAll inside fast domains
        //    (e.g., `pipe2_ep8` on 2x8 clusters, `pipe2_ep4` / `pipe4_ep2` on 8-GPU nodes).
        let mut pp_candidates: Vec<usize> = domain_sizes
            .iter()
            .map(|&dom_sz| (w / dom_sz) as usize)
            .collect();
        for pp in [2usize, 4usize] {
            if (w as usize) % pp == 0 && (w as usize) / pp >= 2 {
                pp_candidates.push(pp);
            }
        }
        pp_candidates.sort_unstable();
        pp_candidates.dedup();

        for pp in pp_candidates {
            if pp < 2 || pp > max_layer || (w as usize) % pp != 0 {
                continue;
            }
            let stage_size = w / (pp as u32);
            if stage_size < 2 {
                continue;
            }
            let stage_groups = partition_stage_groups(&gpus, pp);
            let layer_map = balanced_contiguous_stage_map(&layer_costs, pp);
            let defer = num_mbs > 1;
            if let Some(p) = build_moe_plan(
                format!("pipe{pp}_ep{stage_size}"),
                graph,
                &stage_groups,
                &layer_map,
                stage_size,
                1,
                false,
                defer,
                ValueLifecycle::Keep,
                pp as u32,
            ) {
                out.push(p);
            }
            if let Some(p) = build_moe_plan(
                format!("pipe{pp}_ep{stage_size}_zero3"),
                graph,
                &stage_groups,
                &layer_map,
                stage_size,
                1,
                true,
                defer,
                ValueLifecycle::Keep,
                pp as u32,
            ) {
                out.push(p);
            }
        }

        out
    }
}
