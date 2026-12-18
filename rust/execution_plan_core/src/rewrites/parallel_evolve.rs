// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Structural parallelism evolution and dynamic stage-cut graph rewrite rules.
//!
//! # Purpose and Design Rationale
//! Implements two complementary structural rewrite rules that enable the compiler to discover
//! optimal 5D hybrid execution plans starting from *any* valid [`PlanState`] (including a
//! single trivial replicated DDP plan) with zero hardcoded domain seeds:
//! 1. [`SubgraphParallelismEvolutionRewrite`]: Inspired by Alpa, Metis, and Aceso, mutates
//!    per-archetype intra-stage parallelism tuples `(dp_shard, dp_replicate, tp, sp, cp, ep)`
//!    independently across archetypes while maintaining exact device-count and state-residency
//!    conservation invariants. On heterogeneous Dense+MoE graphs, it independently evolves
//!    `ep` (`1 -> 2 -> 4 -> 8`) on MoE archetypes and `dp_shard` / `tp` / `cp` on dense
//!    archetypes, and also supports joint sharding steps across heterogeneous archetypes.
//! 2. [`DynamicStageCutRewrite`]: Inspired by Mist and Aceso, dynamically splits pipeline
//!    stages (`PP: 1 -> 2 -> 4`), merges underutilized stages (`PP: P -> P / 2`), and
//!    rebalances heterogeneous stage boundaries (+/-1 layer across compute or memory
//!    bottlenecks) while preserving weight-tied cross-stage state conservation.
//!
//! # Public API Overview
//! - [`SubgraphParallelismEvolutionRewrite`]: Implements [`crate::traits::GraphRewriteRule`].
//! - [`DynamicStageCutRewrite`]: Implements [`crate::traits::GraphRewriteRule`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::rewrites::parallel_evolve::{
//!     DynamicStageCutRewrite, SubgraphParallelismEvolutionRewrite,
//! };
//! use execution_plan_core::traits::GraphRewriteRule;
//!
//! assert_eq!(SubgraphParallelismEvolutionRewrite.name(), "subgraph_parallelism_evolution");
//! assert_eq!(DynamicStageCutRewrite.name(), "dynamic_stage_cut");
//! ```
//!
//! # References
//! - Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
//!   Deep Learning," OSDI 2022.
//! - Um et al., "Metis: Fast Automatic Distributed Training on Heterogeneous GPUs," ATC 2024.
//! - Liu et al., "Aceso: Efficient Parallel DNN Training through Iterative Bottleneck
//!   Alleviation," EuroSys 2024.
//! - Zhu et al., "Mist: Efficient Distributed Training of Large Language Models via
//!   Memory-Parallelism Co-Optimization," EuroSys 2025.

use crate::ir::plan::{
    BlockParallelSpec, BottleneckKind, BottleneckReport, DataLayout, PlanState,
    SlackInsertionPolicy, StateResidency, UnitBinding,
};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::{DeviceId, ExecUnitKind, TaskGraph};
use crate::seeds::{
    balanced_contiguous_stage_map, oracle_layer_costs, partition_stage_groups, state_tied_devices,
};
use crate::traits::GraphRewriteRule;
use std::collections::{BTreeMap, BTreeSet};

/// Rebuild `state_residencies` and `edge_layouts` consistently after mutating `unit_bindings`.
fn synchronize_plan_from_bindings(
    graph: &TaskGraph,
    plan: &mut PlanState,
    reshard_after_forward: bool,
) {
    let fallback_devs = plan
        .unit_bindings
        .first()
        .map(|b| b.devices.clone())
        .unwrap_or_default();

    for state in &graph.states {
        let sid = state.id as usize;
        let prev = &plan.state_residencies[sid];
        let (devs, cross_stage_tied) = state_tied_devices(state, &plan.unit_bindings, &fallback_devs);
        if cross_stage_tied {
            plan.state_residencies[sid] = StateResidency {
                state_id: state.id,
                devices: devs,
                shard_axes: vec!["dp_replicate".to_string()],
                shard_group_size: 1,
                reshard_after_forward: false,
                cpu_offload: prev.cpu_offload && state.can_offload_cpu,
                defer_grad_sync: false,
                prefetch_distance: if prev.cpu_offload { 1 } else { 0 },
            };
            continue;
        }

        let primary_par = state
            .tied_unit_ids
            .first()
            .and_then(|&uid| plan.unit_bindings.get(uid as usize))
            .map(|b| b.parallel)
            .unwrap_or_else(BlockParallelSpec::local);

        let is_moe = state
            .tied_unit_ids
            .first()
            .and_then(|&uid| graph.units.get(uid as usize))
            .map(|u| graph.archetypes[u.archetype_id as usize].is_moe)
            .unwrap_or(false);

        let mut axes = Vec::new();
        let shard_group_size = if state.can_shard {
            if primary_par.ep > 1 && is_moe {
                axes.push("ep".to_string());
                let ep_dp_shard = (devs.len() as u32 / primary_par.ep.max(1)).max(1);
                if ep_dp_shard > 1 || devs.len() > 1 {
                    axes.push("dp_shard".to_string());
                }
                if primary_par.dp_replicate > 1 {
                    axes.push("dp_replicate".to_string());
                }
                ep_dp_shard
            } else {
                if primary_par.dp_replicate > 1 {
                    axes.push("dp_replicate".to_string());
                }
                let dense_dp_shard = if primary_par.dp_replicate <= 1 && primary_par.tp <= 1 {
                    (devs.len() as u32).max(1)
                } else {
                    primary_par.dp_shard
                };
                if dense_dp_shard > 1 {
                    axes.push("dp_shard".to_string());
                }
                if primary_par.tp > 1 {
                    axes.push("tp".to_string());
                }
                if primary_par.cp > 1 {
                    axes.push("cp".to_string());
                }
                dense_dp_shard
            }
        } else {
            if devs.len() > 1 {
                axes.push("dp_replicate".to_string());
            }
            1
        };

        let has_collective =
            (shard_group_size > 1 && devs.len() > 1) || (devs.len() > 1 && axes.iter().any(|a| a == "dp_shard"));
        let next_prefetch = if has_collective || prev.cpu_offload {
            prev.prefetch_distance.max(1)
        } else {
            0
        };

        plan.state_residencies[sid] = StateResidency {
            state_id: state.id,
            devices: devs,
            shard_axes: axes,
            shard_group_size,
            reshard_after_forward: has_collective && reshard_after_forward,
            cpu_offload: prev.cpu_offload && state.can_offload_cpu,
            defer_grad_sync: has_collective && prev.defer_grad_sync,
            prefetch_distance: next_prefetch,
        };
    }

    for (vid, val) in graph.values.iter().enumerate() {
        let src_sp = val
            .producer
            .and_then(|u| plan.unit_bindings.get(u as usize))
            .map(|b| b.parallel.sp)
            .unwrap_or(1);
        let dst_sp = val
            .consumers
            .first()
            .and_then(|&u| plan.unit_bindings.get(u as usize))
            .map(|b| b.parallel.sp)
            .unwrap_or(src_sp);
        plan.edge_layouts[vid].src_layout = if src_sp > 1 {
            DataLayout::ShardSeq
        } else {
            DataLayout::Replicated
        };
        plan.edge_layouts[vid].dst_layout = if dst_sp > 1 {
            DataLayout::ShardSeq
        } else {
            DataLayout::Replicated
        };
    }
}

/// Enumerate valid per-archetype `(dp_shard, dp_replicate, tp, sp, cp, ep)` mutations
/// for a stage of `stage_size` devices starting from `cur`.
fn candidate_parallel_specs(
    stage_size: u32,
    is_moe: bool,
    num_experts: u32,
    cur: BlockParallelSpec,
) -> Vec<BlockParallelSpec> {
    let mut specs = Vec::new();
    let cp = cur.cp.max(1);
    if stage_size <= 1 || stage_size % cp != 0 {
        return specs;
    }
    // Preserve model-wide Context Parallelism (`cp`) invariant during per-archetype
    // mutations so sequence sharding remains consistent from `embed_tokens` to `lm_head`.
    let rem = stage_size / cp;

    let mut push_if_valid = |cand: BlockParallelSpec| {
        if cand != cur
            && cand.is_valid()
            && cand.total_group_size() == stage_size
            && !specs.contains(&cand)
        {
            specs.push(cand);
        }
    };

    // 1. Transition Replicated DDP -> FSDP2 within the non-CP factor `rem`.
    push_if_valid(BlockParallelSpec::new(rem, 1, 1, 1, cp, 1));

    // 2. Hybrid 2D HSDP (`dp_shard * dp_replicate = rem`) preserving `cp`.
    if rem >= 4 && rem % 2 == 0 {
        push_if_valid(BlockParallelSpec::new(rem / 2, 2, 1, 1, cp, 1));
        push_if_valid(BlockParallelSpec::new(2, rem / 2, 1, 1, cp, 1));
    }

    // 3. MoE Expert Parallelism evolution (`ep = 1 -> 2 -> 4 -> 8`, paired with FSDP `dp_shard`).
    if is_moe {
        let max_ep = if num_experts > 0 {
            rem.min(num_experts)
        } else {
            rem
        };
        // Step-wise doubling from current EP and direct stage-full EP.
        let mut ep_steps = vec![(cur.ep * 2).min(max_ep), max_ep];
        for p in [2u32, 4u32, 8u32] {
            if p <= max_ep {
                ep_steps.push(p);
            }
        }
        for ep in ep_steps {
            if ep >= 2 && ep <= max_ep && rem % ep == 0 {
                let dp_s = rem / ep;
                push_if_valid(BlockParallelSpec::new(dp_s, 1, 1, 1, cp, ep));
            }
        }
        // Step-wise halving of EP if communication-bound.
        if cur.ep >= 2 {
            let half_ep = cur.ep / 2;
            if rem % half_ep == 0 {
                push_if_valid(BlockParallelSpec::new(rem / half_ep, 1, 1, 1, cp, half_ep));
            }
        }
    } else if cp == 1 {
        // 4. Dense Tensor+Sequence Parallelism (`tp = sp in {2, 4}`) paired with FSDP.
        for tp in [2u32, 4u32] {
            if tp <= rem && rem % tp == 0 {
                let dp_s = rem / tp;
                push_if_valid(BlockParallelSpec::new(dp_s, 1, tp, tp, 1, 1));
            }
        }
    }

    specs
}

/// Alpa/Metis/Aceso-style pure structural parallelism evolution across block archetypes.
#[derive(Debug, Default, Clone, Copy)]
pub struct SubgraphParallelismEvolutionRewrite;

impl GraphRewriteRule for SubgraphParallelismEvolutionRewrite {
    fn name(&self) -> &'static str {
        "subgraph_parallelism_evolution"
    }

    fn priority(&self) -> u32 {
        100
    }

    fn rewrite(
        &self,
        graph: &TaskGraph,
        _topology: &ClusterTopology,
        _oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        let reshard_default = bottleneck.kind == BottleneckKind::MemoryExceeded
            || plan.state_residencies.iter().any(|r| r.reshard_after_forward);

        // Group units by archetype so each archetype evolves its parallelism tuple cleanly.
        let mut arch_units: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (uid, u) in graph.units.iter().enumerate() {
            arch_units.entry(u.archetype_id).or_default().push(uid);
        }

        // 1. Per-archetype independent parallelism evolution.
        for (&aid, uids) in &arch_units {
            let Some(&first_uid) = uids.first() else {
                continue;
            };
            let stage_size = plan.unit_bindings[first_uid].devices.len() as u32;
            if stage_size <= 1 {
                continue;
            }
            // Only mutate uniformly if all units of this archetype share the same stage width.
            if !uids
                .iter()
                .all(|&u| plan.unit_bindings[u].devices.len() as u32 == stage_size)
            {
                continue;
            }
            let cur_par = plan.unit_bindings[first_uid].parallel;
            let arch = &graph.archetypes[aid as usize];
            let candidates = candidate_parallel_specs(stage_size, arch.is_moe, arch.num_experts, cur_par);

            for next_par in candidates {
                let mut cand = plan.clone();
                for &uid in uids {
                    cand.unit_bindings[uid].parallel = next_par;
                }
                let use_reshard = reshard_default || next_par.dp_shard > 1;
                synchronize_plan_from_bindings(graph, &mut cand, use_reshard);
                // Keep cap=1 on single-stage data-parallel plans to avoid unnecessary activation bloat.
                let num_stages: BTreeSet<&[u32]> = cand
                    .unit_bindings
                    .iter()
                    .map(|b| b.devices.as_slice())
                    .collect();
                if num_stages.len() == 1 {
                    cand.schedule.max_active_microbatches = 1;
                }
                cand.seed_name = format!(
                    "{}+arch{}_dp{}_tp{}_cp{}_ep{}",
                    plan.seed_name, aid, next_par.dp_shard, next_par.tp, next_par.cp, next_par.ep
                );
                out.push(cand);
            }
        }

        // 2. Coordinated heterogeneous Dense+MoE evolution: when a plan has replicated states
        //    and multiple archetypes (dense + MoE), offer a single-step joint FSDP + EP rewrite
        //    so even tight-HBM OOM plans immediately escape infeasibility.
        let has_moe = graph.archetypes.iter().any(|a| a.is_moe);
        let has_dense = graph.archetypes.iter().any(|a| !a.is_moe);
        if has_moe && has_dense {
            let stage_sizes: BTreeSet<u32> = plan
                .unit_bindings
                .iter()
                .map(|b| b.devices.len() as u32)
                .collect();
            if stage_sizes.len() == 1 {
                let stage_size = *stage_sizes.iter().next().unwrap();
                if stage_size >= 2 {
                    let min_moe_experts = graph
                        .archetypes
                        .iter()
                        .filter(|a| a.is_moe && a.num_experts > 0)
                        .map(|a| a.num_experts)
                        .min()
                        .unwrap_or(stage_size);
                    let target_ep = stage_size.min(min_moe_experts);
                    if target_ep >= 2 && stage_size % target_ep == 0 {
                        let moe_dp = stage_size / target_ep;
                        let moe_par = BlockParallelSpec::new(moe_dp, 1, 1, 1, 1, target_ep);
                        let dense_par = BlockParallelSpec::new(stage_size, 1, 1, 1, 1, 1);
                        let already_matched = graph.units.iter().enumerate().all(|(uid, u)| {
                            let expected = if graph.archetypes[u.archetype_id as usize].is_moe {
                                moe_par
                            } else {
                                dense_par
                            };
                            plan.unit_bindings[uid].parallel == expected
                        });
                        if !already_matched {
                            let mut cand = plan.clone();
                            for (uid, u) in graph.units.iter().enumerate() {
                                cand.unit_bindings[uid].parallel =
                                    if graph.archetypes[u.archetype_id as usize].is_moe {
                                        moe_par
                                    } else {
                                        dense_par
                                    };
                            }
                            synchronize_plan_from_bindings(graph, &mut cand, true);
                            let num_stages: BTreeSet<&[u32]> = cand
                                .unit_bindings
                                .iter()
                                .map(|b| b.devices.as_slice())
                                .collect();
                            if num_stages.len() == 1 {
                                cand.schedule.max_active_microbatches = 1;
                            }
                            cand.seed_name =
                                format!("{}+joint_fsdp{stage_size}_ep{target_ep}", plan.seed_name);
                            out.push(cand);
                        }
                    }
                }
            }
        }

        out
    }
}

/// Mist/Aceso-style dynamic stage splitting, merging, and heterogeneous boundary rebalancing.
#[derive(Debug, Default, Clone, Copy)]
pub struct DynamicStageCutRewrite;

fn scale_parallel_for_stage(
    cur: BlockParallelSpec,
    is_moe: bool,
    new_stage_size: u32,
) -> BlockParallelSpec {
    let sz = new_stage_size.max(1);
    if sz == 1 {
        return BlockParallelSpec::local();
    }
    if is_moe && cur.ep > 1 {
        let ep = cur.ep.min(sz);
        if sz % ep == 0 {
            return BlockParallelSpec::new(sz / ep, 1, 1, 1, 1, ep);
        }
    }
    if cur.tp > 1 {
        let tp = cur.tp.min(sz);
        if sz % tp == 0 {
            let sp = if cur.sp > 1 { tp } else { 1 };
            return BlockParallelSpec::new(sz / tp, 1, tp, sp, 1, 1);
        }
    }
    if cur.dp_shard > 1 {
        return BlockParallelSpec::new(sz, 1, 1, 1, 1, 1);
    }
    if cur.dp_replicate > 1 {
        return BlockParallelSpec::new(1, sz, 1, 1, 1, 1);
    }
    BlockParallelSpec::new(sz, 1, 1, 1, 1, 1)
}

fn rebuild_with_stage_count(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    oracle: &OracleTable,
    plan: &PlanState,
    target_pp: usize,
    memory_weighted: bool,
) -> Option<PlanState> {
    let gpus = topology.gpu_devices();
    let world = gpus.len();
    let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
    if target_pp == 0 || target_pp > world || world % target_pp != 0 || target_pp > max_layer {
        return None;
    }

    let stage_groups = partition_stage_groups(&gpus, target_pp);
    let stage_size = (world / target_pp) as u32;
    let weights: Vec<f64> = if memory_weighted {
        let mut w = vec![1.0f64; max_layer];
        for u in &graph.units {
            if u.kind == ExecUnitKind::Forward {
                let lid = (u.layer_id as usize).min(max_layer - 1);
                let st_b = u
                    .state_id
                    .and_then(|sid| graph.states.get(sid as usize))
                    .map(|s| s.total_bytes() as f64)
                    .unwrap_or(0.0);
                let act_b: f64 = u
                    .outputs
                    .iter()
                    .filter_map(|&vid| graph.values.get(vid as usize))
                    .map(|v| v.nbytes as f64)
                    .sum();
                w[lid] += st_b + act_b;
            }
        }
        w
    } else {
        oracle_layer_costs(graph, oracle)
    };
    let layer_map = balanced_contiguous_stage_map(&weights, target_pp);

    let mut next = plan.clone();
    next.unit_bindings = graph
        .units
        .iter()
        .enumerate()
        .map(|(uid, u)| {
            let st = layer_map[(u.layer_id as usize).min(max_layer - 1)].min(target_pp - 1);
            let is_moe = graph.archetypes[u.archetype_id as usize].is_moe;
            let scaled_par =
                scale_parallel_for_stage(plan.unit_bindings[uid].parallel, is_moe, stage_size);
            UnitBinding {
                devices: stage_groups[st].clone(),
                parallel: scaled_par,
                compile_mode: plan.unit_bindings[uid].compile_mode,
            }
        })
        .collect();

    let reshard = stage_size > 1 && plan.state_residencies.iter().any(|r| r.reshard_after_forward);
    synchronize_plan_from_bindings(graph, &mut next, reshard);

    let is_pipeline = target_pp > 1;
    let num_mbs = graph.wave.num_microbatches.max(1);
    next.schedule.max_active_microbatches = if is_pipeline {
        (target_pp as u32).min(num_mbs)
    } else {
        1
    };
    next.schedule.mb_priority_slope = if is_pipeline { 256 } else { 100_000 };
    next.schedule.defer_backward_weight = is_pipeline;
    next.schedule.slack_insertion_policy = if is_pipeline {
        SlackInsertionPolicy::InFlightLookaheadGuard
    } else {
        SlackInsertionPolicy::WorkConserving
    };
    next.schedule.cuda_graph_segments.clear();
    next.seed_name = format!("{}+pp{target_pp}", plan.seed_name);
    Some(next)
}

impl GraphRewriteRule for DynamicStageCutRewrite {
    fn name(&self) -> &'static str {
        "dynamic_stage_cut"
    }

    fn priority(&self) -> u32 {
        90
    }

    fn rewrite(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
    ) -> Vec<PlanState> {
        let mut out = Vec::new();
        let gpus = topology.gpu_devices();
        let world = gpus.len();
        let max_layer = graph.units.iter().map(|u| u.layer_id).max().unwrap_or(0) as usize + 1;
        if world < 2 || max_layer < 2 {
            return out;
        }

        // Discover current ordered stage groups in forward layer order.
        let mut stage_order: Vec<Vec<DeviceId>> = Vec::new();
        let mut layer_to_stage: BTreeMap<u32, usize> = BTreeMap::new();
        for (uid, u) in graph.units.iter().enumerate() {
            if u.kind != ExecUnitKind::Forward {
                continue;
            }
            let devs = &plan.unit_bindings[uid].devices;
            let idx = if let Some(pos) = stage_order.iter().position(|g| g == devs) {
                pos
            } else {
                stage_order.push(devs.clone());
                stage_order.len() - 1
            };
            layer_to_stage.entry(u.layer_id).or_insert(idx);
        }
        let cur_pp = stage_order.len().max(1);

        // 1. Dynamic stage splitting (`PP -> 2 * PP`) when compute/memory benefits from pipelining.
        let split_pp = cur_pp * 2;
        if split_pp <= world && world % split_pp == 0 && split_pp <= max_layer {
            if let Some(p) = rebuild_with_stage_count(graph, topology, oracle, plan, split_pp, false)
            {
                out.push(p);
            }
            if bottleneck.kind == BottleneckKind::MemoryExceeded {
                if let Some(p) =
                    rebuild_with_stage_count(graph, topology, oracle, plan, split_pp, true)
                {
                    out.push(p);
                }
            }
        }

        // 2. Dynamic stage merging (`PP -> PP / 2`) to eliminate pipeline bubbles.
        if cur_pp >= 2 && cur_pp % 2 == 0 {
            let merge_pp = cur_pp / 2;
            if let Some(p) = rebuild_with_stage_count(graph, topology, oracle, plan, merge_pp, false)
            {
                out.push(p);
            }
        }

        // 3. Heterogeneous boundary rebalancing (+/-1 layer on the critical/peak-memory stage).
        if cur_pp >= 2 {
            let target_dev = if bottleneck.kind == BottleneckKind::MemoryExceeded {
                bottleneck.memory_peak_device
            } else {
                bottleneck.critical_device
            };
            if let Some(crit_st) = stage_order.iter().position(|g| g.contains(&target_dev)) {
                let mut crit_layers: Vec<u32> = layer_to_stage
                    .iter()
                    .filter_map(|(&lid, &st)| (st == crit_st).then_some(lid))
                    .collect();
                crit_layers.sort_unstable();
                if crit_layers.len() >= 2 {
                    let reshard = plan.state_residencies.iter().any(|r| r.reshard_after_forward);
                    // Shift first layer to previous stage if present.
                    if crit_st > 0 {
                        let move_lid = *crit_layers.first().unwrap();
                        let dst_devs = &stage_order[crit_st - 1];
                        let mut cand = plan.clone();
                        for (uid, u) in graph.units.iter().enumerate() {
                            if u.layer_id == move_lid {
                                let is_moe = graph.archetypes[u.archetype_id as usize].is_moe;
                                cand.unit_bindings[uid].devices = dst_devs.clone();
                                cand.unit_bindings[uid].parallel = scale_parallel_for_stage(
                                    cand.unit_bindings[uid].parallel,
                                    is_moe,
                                    dst_devs.len() as u32,
                                );
                            }
                        }
                        synchronize_plan_from_bindings(graph, &mut cand, reshard);
                        cand.schedule.cuda_graph_segments.clear();
                        cand.seed_name = format!("{}+rebal_l{move_lid}_prev", plan.seed_name);
                        out.push(cand);
                    }
                    // Shift last layer to next stage if present.
                    if crit_st + 1 < cur_pp {
                        let move_lid = *crit_layers.last().unwrap();
                        let dst_devs = &stage_order[crit_st + 1];
                        let mut cand = plan.clone();
                        for (uid, u) in graph.units.iter().enumerate() {
                            if u.layer_id == move_lid {
                                let is_moe = graph.archetypes[u.archetype_id as usize].is_moe;
                                cand.unit_bindings[uid].devices = dst_devs.clone();
                                cand.unit_bindings[uid].parallel = scale_parallel_for_stage(
                                    cand.unit_bindings[uid].parallel,
                                    is_moe,
                                    dst_devs.len() as u32,
                                );
                            }
                        }
                        synchronize_plan_from_bindings(graph, &mut cand, reshard);
                        cand.schedule.cuda_graph_segments.clear();
                        cand.seed_name = format!("{}+rebal_l{move_lid}_next", plan.seed_name);
                        out.push(cand);
                    }
                }
            }
        }

        out
    }
}
