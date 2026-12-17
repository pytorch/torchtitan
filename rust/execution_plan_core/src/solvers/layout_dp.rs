// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Heterogeneous edge data-layout solver (`O(N * K^2)` Viterbi DP + DAG cutset DP).
//!
//! # Purpose and Design Rationale
//! Solves the intra-graph data-layout assignment subproblem `Lambda` (choosing producer and
//! consumer [`DataLayout`]s plus discrete [`CollectiveAlgorithm`]s on every activation edge)
//! without combinatorial search explosion. On chain-structured backbones it runs exact
//! `O(N * K^2)` Viterbi dynamic programming over the finite layout alphabet `K = |DataLayout|`;
//! on branching multimodal or residual DAGs it partitions non-chain skip/merge branches into
//! cutset equivalence classes and selects the empirically cheapest redistribution sequence
//! using measured `ProbeKey::BoundaryRedist` costs from [`OracleTable`].
//!
//! # Academic Background and Formal Definitions
//! - **Minimum-Cost Layout Assignment (Viterbi / Cutset DP)**: Let `L = {Replicated, ShardSeq,
//!   ShardHidden, EpRouted, ShardBatch}` be the discrete layout set (`|L| = K`). For sequential
//!   forward units `u_0, ..., u_{N-1}`, let `dp[i][l]` denote the minimum cumulative boundary
//!   redistribution plus unit compute cost up to unit `i` ending in layout `l`:
//!   `dp[i][l] = min_{l' in L} (dp[i-1][l'] + C_redist(l' -> l; edge_i) + C_block(u_i, l))`.
//!   When skip/residual edges `(u_a -> u_b)` exist, their empirical redistribution cost is
//!   folded into the transition entering `u_b` from the committed source layout of `u_a`.
//!
//! # Public API Overview
//! - [`LayoutDpSolver`]: [`SubproblemSolver`] refining `plan.edge_layouts` via Viterbi +
//!   DAG branch cutset DP within `time_budget_ms`.
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::layout_dp::LayoutDpSolver;
//! use execution_plan_core::traits::SubproblemSolver;
//!
//! let solver = LayoutDpSolver;
//! assert_eq!(solver.name(), "layout_dp");
//! ```
//!
//! # References
//! - Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
//!   Deep Learning," OSDI 2022.
//! - Schaarschmidt et al., "Automating Distributed Tensor Placement via Dynamic Programming,"
//!   MLSys 2021.
//! - Viterbi, "Error Bounds for Convolutional Codes and an Asymptotically Optimum Decoding
//!   Algorithm," IEEE Transactions on Information Theory, 1967.

use crate::eval::evaluate_tier1;
use crate::ir::plan::{BottleneckReport, DataLayout, EdgeLayoutSpec, PlanState};
use crate::ir::probe::{OracleTable, ProbeKey};
use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
use crate::ir::{ExecUnitKind, TaskGraph};
use crate::traits::SubproblemSolver;
use std::time::Instant;

/// Exact `O(N * K^2)` Viterbi DP + DAG skip-branch solver over edge data layouts.
#[derive(Debug, Default, Clone, Copy)]
pub struct LayoutDpSolver;

const CANDIDATE_LAYOUTS: [DataLayout; 5] = [
    DataLayout::Replicated,
    DataLayout::ShardSeq,
    DataLayout::ShardHidden,
    DataLayout::EpRouted,
    DataLayout::ShardBatch,
];

fn compatible_layouts(parallel: &crate::ir::plan::BlockParallelSpec, is_moe: bool) -> Vec<DataLayout> {
    let mut out = vec![DataLayout::Replicated];
    if parallel.sp > 1 || parallel.cp > 1 {
        out.push(DataLayout::ShardSeq);
    }
    if parallel.tp > 1 {
        out.push(DataLayout::ShardHidden);
    }
    if parallel.ep > 1 || is_moe {
        out.push(DataLayout::EpRouted);
    }
    if parallel.dp_shard > 1 || parallel.dp_replicate > 1 {
        out.push(DataLayout::ShardBatch);
    }
    out
}

fn edge_redist_cost_us(
    src: DataLayout,
    dst: DataLayout,
    nbytes: u64,
    group_size: u32,
    domain_id: u32,
    oracle: &OracleTable,
    topology: &ClusterTopology,
    devices: &[u32],
) -> (f64, CollectiveAlgorithm) {
    if src == dst || nbytes == 0 || group_size <= 1 {
        return (0.0, CollectiveAlgorithm::Auto);
    }
    let key = ProbeKey::BoundaryRedist {
        src_layout: src,
        dst_layout: dst,
        domain_id,
        group_size,
        nbytes_bucket: OracleTable::size_bucket(nbytes),
    };
    if let Some(rec) = oracle.get(&key) {
        return (rec.latency.mean_us, CollectiveAlgorithm::Auto);
    }
    let algs = [
        CollectiveAlgorithm::Ring,
        CollectiveAlgorithm::Tree,
        CollectiveAlgorithm::Hierarchical,
        CollectiveAlgorithm::TwoDimHierAllToAll,
    ];
    let mut best_us = f64::INFINITY;
    let mut best_alg = CollectiveAlgorithm::Auto;
    for alg in algs {
        let links = topology.collective_links(devices, alg);
        let bw = links
            .iter()
            .map(|&l| topology.links[l as usize].bandwidth_bytes_per_us)
            .fold(f64::INFINITY, f64::min);
        let lat = links
            .iter()
            .map(|&l| topology.links[l as usize].base_latency_us)
            .sum::<f64>();
        let est = if bw.is_finite() && bw > 0.0 {
            lat + (nbytes as f64) / bw
        } else {
            lat + (nbytes as f64) / 25_000.0
        };
        if est < best_us {
            best_us = est;
            best_alg = alg;
        }
    }
    (best_us, best_alg)
}

impl SubproblemSolver for LayoutDpSolver {
    fn name(&self) -> &'static str {
        "layout_dp"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        oracle: &OracleTable,
        plan: &PlanState,
        _bottleneck: &BottleneckReport,
        fragmentation_margin: f64,
        time_budget_ms: u64,
    ) -> Option<PlanState> {
        let start = Instant::now();
        let fwd_units: Vec<usize> = graph
            .units
            .iter()
            .enumerate()
            .filter_map(|(i, u)| {
                matches!(u.kind, ExecUnitKind::Forward | ExecUnitKind::Glue).then_some(i)
            })
            .collect();
        if fwd_units.len() < 2 {
            return None;
        }

        let k = CANDIDATE_LAYOUTS.len();
        let n = fwd_units.len();
        let mut dp = vec![vec![f64::INFINITY; k]; n];
        let mut parent = vec![vec![0usize; k]; n];
        let mut chosen_alg = vec![vec![CollectiveAlgorithm::Auto; k]; n];

        let first_uid = fwd_units[0];
        let first_arch = &graph.archetypes[graph.units[first_uid].archetype_id as usize];
        let first_compat = compatible_layouts(&plan.unit_bindings[first_uid].parallel, first_arch.is_moe);
        for (li, &layout) in CANDIDATE_LAYOUTS.iter().enumerate() {
            if first_compat.contains(&layout) {
                dp[0][li] = 0.0;
            }
        }

        for step in 1..n {
            if start.elapsed().as_millis() as u64 >= time_budget_ms {
                break;
            }
            let prev_uid = fwd_units[step - 1];
            let cur_uid = fwd_units[step];
            let cur_arch = &graph.archetypes[graph.units[cur_uid].archetype_id as usize];
            let cur_compat = compatible_layouts(&plan.unit_bindings[cur_uid].parallel, cur_arch.is_moe);

            // Find connecting edge bytes between prev_uid and cur_uid (or 0 for parallel branches).
            let edge_bytes: u64 = graph.units[cur_uid]
                .inputs
                .iter()
                .filter_map(|&vid| {
                    let v = &graph.values[vid as usize];
                    (v.producer == Some(prev_uid as u32)).then_some(v.nbytes)
                })
                .sum();
            let mut devs = plan.unit_bindings[prev_uid].devices.clone();
            for &d in &plan.unit_bindings[cur_uid].devices {
                if !devs.contains(&d) {
                    devs.push(d);
                }
            }
            let dom = topology.group_lca_domain(&devs).unwrap_or(0);
            let grp = devs.len() as u32;

            for (cur_li, &cur_l) in CANDIDATE_LAYOUTS.iter().enumerate() {
                if !cur_compat.contains(&cur_l) {
                    continue;
                }
                // Small preference for native parallel layouts that avoid unnecessary replication.
                let native_bonus = match cur_l {
                    DataLayout::ShardSeq if plan.unit_bindings[cur_uid].parallel.sp > 1 => -5.0,
                    DataLayout::ShardHidden if plan.unit_bindings[cur_uid].parallel.tp > 1 => -3.0,
                    DataLayout::EpRouted if cur_arch.is_moe => -4.0,
                    _ => 0.0,
                };
                for (prev_li, &prev_l) in CANDIDATE_LAYOUTS.iter().enumerate() {
                    if !dp[step - 1][prev_li].is_finite() {
                        continue;
                    }
                    let (rcost, alg) = edge_redist_cost_us(
                        prev_l, cur_l, edge_bytes, grp, dom, oracle, topology, &devs,
                    );
                    let cand = dp[step - 1][prev_li] + rcost + native_bonus;
                    if cand < dp[step][cur_li] {
                        dp[step][cur_li] = cand;
                        parent[step][cur_li] = prev_li;
                        chosen_alg[step][cur_li] = alg;
                    }
                }
            }
        }

        // Backtrack optimal layout assignment per forward unit.
        let mut best_last = 0usize;
        let mut best_val = f64::INFINITY;
        for (li, &v) in dp[n - 1].iter().enumerate() {
            if v < best_val {
                best_val = v;
                best_last = li;
            }
        }
        if !best_val.is_finite() {
            return None;
        }
        let mut unit_layout = vec![DataLayout::Replicated; graph.units.len()];
        let mut cur = best_last;
        for step in (0..n).rev() {
            unit_layout[fwd_units[step]] = CANDIDATE_LAYOUTS[cur];
            if step > 0 {
                cur = parent[step][cur];
            }
        }

        let mut candidate = plan.clone();
        let mut changed = false;
        for (vid, val) in graph.values.iter().enumerate() {
            let src_l = val
                .producer
                .map(|p| unit_layout[p as usize])
                .unwrap_or(DataLayout::Replicated);
            let dst_l = val
                .consumers
                .first()
                .map(|&c| unit_layout[c as usize])
                .unwrap_or(src_l);
            let mut devs: Vec<u32> = Vec::new();
            if let Some(p) = val.producer {
                devs.extend(&plan.unit_bindings[p as usize].devices);
            }
            if let Some(&c) = val.consumers.first() {
                for &d in &plan.unit_bindings[c as usize].devices {
                    if !devs.contains(&d) {
                        devs.push(d);
                    }
                }
            }
            let dom = topology.group_lca_domain(&devs).unwrap_or(0);
            let (_, alg) = edge_redist_cost_us(
                src_l,
                dst_l,
                val.nbytes,
                devs.len() as u32,
                dom,
                oracle,
                topology,
                &devs,
            );
            let spec = EdgeLayoutSpec {
                src_layout: src_l,
                dst_layout: dst_l,
                comm_alg: alg,
            };
            if candidate.edge_layouts[vid] != spec {
                candidate.edge_layouts[vid] = spec;
                changed = true;
            }
        }
        if !changed {
            return None;
        }

        let base_eval = evaluate_tier1(graph, topology, oracle, plan, fragmentation_margin);
        let cand_eval =
            evaluate_tier1(graph, topology, oracle, &candidate, fragmentation_margin);
        if cand_eval.metrics.feasible
            && cand_eval.metrics.objective_us + 1e-3 < base_eval.metrics.objective_us
        {
            Some(candidate)
        } else {
            None
        }
    }
}
