// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Shared-link discrete-event flow simulator and Batch-Lazy missing-probe collector.
//!
//! # Purpose and Design Rationale
//! Converts a five-tuple [`PlanState`] over [`TaskGraph`] and [`ClusterTopology`] into a
//! deterministic or stochastically perturbed multi-stream execution timeline (`Vec<ScheduledOp>`).
//! Unlike two-tier scalar bandwidth models, every derived transfer (`P2pSendRecv`,
//! `AllGather`, `ReduceScatter`, `AllReduce`, `AllToAll`, `Redistribute`, `HostD2h`,
//! `HostH2d`, `PeerOffload`) resolves onto its physical [`FabricLink`] path in
//! [`ClusterTopology`], sharing link capacity dynamically across all overlapping active flows.
//!
//! All block compute latencies, recomputation deltas, communication durations, and co-run
//! overlap slowdowns are queried from [`OracleTable`]. Any unmeasured [`ProbeKey`] is
//! accumulated into `missing_probes` (Batch-Lazy Oracle Protocol) so the host can measure
//! the deduplicated batch on real GPUs without interrupting Rayon worker threads.
//!
//! # Academic Background and Formal Definitions
//! - **Shared-Link Flow Dynamics**: For every physical link `l in L` and flow `f` active on
//!   `[t_0, t_1]`, let `k_l(t)` be the number of concurrent flows traversing `l` during that
//!   interval. Link bandwidth divides proportionally (`B_l / k_l`), naturally capturing
//!   oversubscribed Spine uplinks, cross-rail collisions, and shared PCIe Root Complexes.
//! - **Symbolic Periodic Wave Scaling**: When `graph.wave.is_symbolic_periodic()`, the
//!   simulator executes `M_sim = warmup + steady_period + cooldown` microbatches explicitly
//!   and scales the steady-state wave span by `(M - warmup - cooldown) / steady_period`,
//!   keeping simulation `O(L * M_sim)` even for `M = 256+`.
//! - **Empirical Co-Execution Interference**: When a compute op and a communication op
//!   overlap on the same GPU, the simulator computes the launch phase bucket
//!   [`OffsetBucket`] and applies the black-box empirical slowdown from
//!   `OracleTable.overlap_slowdowns` (recording a missing `CoRunInterference` key when absent).
//!
//! # Public API Overview
//! - [`SplitMix64`]: Deterministic PRNG for Common Random Numbers (CRN) stochastic draws.
//! - [`FlowSimRun`]: Lowered timeline, makespan, per-device compute/comm totals, congested
//!   link IDs, exposed communication duration, and deduplicated missing [`ProbeKey`] set.
//! - [`simulate_flow_timeline`]: Pure-function discrete-event simulator invoked by both
//!   Tier-1 deterministic evaluation and Tier-2 CRN Monte Carlo trials.
//!
//! # Example
//! ```rust
//! use execution_plan_core::eval::flow_sim::simulate_flow_timeline;
//! use execution_plan_core::ir::plan::{
//!     BlockCompileMode, BlockParallelSpec, PlanState, ScheduleSpec, SlackInsertionPolicy, UnitBinding,
//! };
//! use execution_plan_core::ir::probe::OracleTable;
//! use execution_plan_core::ir::topology::ClusterTopology;
//! use execution_plan_core::ir::{
//!     ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PrecisionSpec, TaskGraph,
//!     WaveTemplate,
//! };
//!
//! let g = TaskGraph {
//!     units: vec![ExecUnit {
//!         id: 0, archetype_id: 0, fqn: "b0".into(), kind: ExecUnitKind::Forward,
//!         layer_id: 0, loop_iter: 0, state_id: None, paired_forward: None,
//!         inputs: vec![], outputs: vec![], allow_cpu: false, can_split_bw: false,
//!         precision: PrecisionSpec::bf16(), non_exportable: false,
//!     }],
//!     values: vec![], states: vec![],
//!     archetypes: vec![ArchetypeSpec {
//!         id: 0, name: "B".into(), is_moe: false, num_experts: 0, top_k: 0,
//!         remat_modes: vec!["none".into()], precision: PrecisionSpec::bf16(),
//!     }],
//!     wave: WaveTemplate::new(2, 32),
//!     shape_bucket_key: "B1".into(),
//!     numeric_equiv: NumericEquivLevel::StrictLossless,
//! };
//! let topo = ClusterTopology::single_node_nvswitch(1, 80 * (1u64 << 30));
//! let plan = PlanState {
//!     seed_name: "s".into(),
//!     unit_bindings: vec![UnitBinding {
//!         devices: vec![0], parallel: BlockParallelSpec::local(),
//!         compile_mode: BlockCompileMode::AotInductorCudaGraph,
//!     }],
//!     edge_layouts: vec![], state_residencies: vec![], value_lifecycles: vec![],
//!     schedule: ScheduleSpec {
//!         unit_priority: vec![0], mb_priority_slope: 0, max_active_microbatches: 2,
//!         defer_backward_weight: false,
//!         slack_insertion_policy: SlackInsertionPolicy::WorkConserving,
//!         staggered_optimizer: false,
//!         cuda_graph_segments: vec![],
//!     },
//! };
//! let run = simulate_flow_timeline(&g, &topo, &OracleTable::new(), &plan, None, None);
//! assert_eq!(run.timeline.len(), 2);
//! assert_eq!(run.missing_probes.len(), 1);
//! ```
//!
//! # References
//! - Wang et al., "SimAI: Unifying Architecture Design and Performance Tunning for
//!   Large-Scale Large Language Model Training with Scalability and Precision," NSDI 2025.
//! - Won et al., "ASTRA-sim2.0: Modeling Hierarchical Networks and Disaggregated Systems for
//!   Large-Model Training at Scale," ISPASS 2023.
//! - Lin et al., "Tessel: Boosting Distributed Execution of Large DNN Models via Flexible
//!   Schedule Search," HPCA 2024.

use crate::ir::plan::{
    BlockCompileMode, BlockParallelSpec, CommKind, DataLayout, EngineKind, OpKind, PlanState,
    ScheduledOp, SlackInsertionPolicy, ValueLifecycle,
};
use crate::ir::probe::{
    JointStepSnapshot, OffsetBucket, OracleTable, ProbeKey, ProbeStatus, TransferDirection,
};
use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
use crate::ir::{DeviceId, ExecUnitKind, LinkId, TaskGraph, UnitId};
use std::collections::{BTreeMap, BTreeSet};

/// Deterministic SplitMix64 PRNG supporting Common Random Numbers (CRN) across plans.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Seed a new SplitMix64 generator.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Generate the next uniform 64-bit integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Generate a clipped standard normal variate in `[-3.0, 3.0]` via Box-Muller.
    #[inline]
    pub fn next_unit_normal(&mut self) -> f64 {
        let u1 = ((self.next_u64() >> 11) as f64 + 1.0) * (1.0 / ((1u64 << 53) as f64 + 1.0));
        let u2 = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()).clamp(-3.0, 3.0)
    }
}

/// Result of one deterministic or stochastic flow-level discrete-event simulation pass.
#[derive(Debug, Clone)]
pub struct FlowSimRun {
    pub step_us: f64,
    pub timeline: Vec<ScheduledOp>,
    pub per_device_compute_us: Vec<f64>,
    pub per_device_comm_us: Vec<f64>,
    pub exposed_comm_us: f64,
    pub congested_link_ids: Vec<LinkId>,
    pub critical_unit_ids: Vec<UnitId>,
    pub missing_probes: BTreeSet<ProbeKey>,
    pub hit_oom_probe: bool,
}

#[derive(Debug, Clone, Copy)]
struct ActiveLinkFlow {
    start_us: f64,
    end_us: f64,
}

/// Count maximum concurrent flows on `link_id` overlapping `[start, end]`.
fn count_overlapping_flows(flows: &[ActiveLinkFlow], start: f64, end: f64) -> usize {
    flows
        .iter()
        .filter(|f| f.end_us > start && f.start_us < end)
        .count()
}

/// Draw or look up empirical latency for `key`; records missing key into `missing`.
fn query_probe_latency_us(
    oracle: &OracleTable,
    key: &ProbeKey,
    default_us: f64,
    rng: &mut Option<SplitMix64>,
    missing: &mut BTreeSet<ProbeKey>,
    hit_oom: &mut bool,
) -> f64 {
    if let Some(rec) = oracle.get(key) {
        if matches!(rec.status, ProbeStatus::Oom | ProbeStatus::Unsupported) {
            *hit_oom = true;
        }
        match rng {
            None => rec.latency.mean_us,
            Some(r) => rec.latency.sample_at(r.next_u64() as usize),
        }
    } else {
        missing.insert(key.clone());
        default_us
    }
}

/// Estimate deterministic compute latency for unit `u_idx` using exact probe-key rules
/// (honoring `remat_mode`, fused `BackwardCombined`, and local baseline fallback) so
/// lookahead guards and timeline simulation stay 100% consistent.
fn estimate_unit_compute_us(
    graph: &TaskGraph,
    oracle: &OracleTable,
    plan: &PlanState,
    u_idx: usize,
) -> f64 {
    let unit = &graph.units[u_idx];
    let binding = &plan.unit_bindings[u_idx];
    let has_paired_bw = unit.kind == ExecUnitKind::BackwardInput
        && unit.paired_forward.is_some()
        && graph.units.iter().any(|other| {
            other.paired_forward == unit.paired_forward && other.kind == ExecUnitKind::BackwardWeight
        });
    let is_fused_noop_bw = !plan.schedule.defer_backward_weight
        && unit.kind == ExecUnitKind::BackwardWeight
        && unit.paired_forward.is_some()
        && graph.units.iter().any(|other| {
            other.paired_forward == unit.paired_forward && other.kind == ExecUnitKind::BackwardInput
        });
    if is_fused_noop_bw {
        return 0.0;
    }
    let effective_kind = if !plan.schedule.defer_backward_weight && has_paired_bw {
        ExecUnitKind::BackwardCombined
    } else {
        unit.kind
    };
    let lifecycle_source_uid = unit.paired_forward.unwrap_or(unit.id) as usize;
    let remat_mode = graph.units[lifecycle_source_uid]
        .outputs
        .first()
        .map(|&vid| match &plan.value_lifecycles[vid as usize] {
            ValueLifecycle::Recompute => "full".to_string(),
            ValueLifecycle::SelectiveRemat { mode } | ValueLifecycle::BubbleRemat { mode } => {
                mode.clone()
            }
            _ => "none".to_string(),
        })
        .unwrap_or_else(|| "none".to_string());
    let mut probe_par = binding.parallel;
    probe_par.dp_shard = 1;
    probe_par.dp_replicate = 1;
    let key = ProbeKey::BlockExec {
        archetype_id: unit.archetype_id,
        kind: effective_kind,
        parallel: probe_par,
        remat_mode,
        precision: unit.precision.clone(),
        compile_mode: binding.compile_mode,
    };
    if let Some(r) = oracle.get(&key) {
        return r.latency.mean_us.max(0.1);
    }
    let local_base_key = ProbeKey::BlockExec {
        archetype_id: unit.archetype_id,
        kind: effective_kind,
        parallel: BlockParallelSpec::local(),
        remat_mode: "none".to_string(),
        precision: unit.precision.clone(),
        compile_mode: BlockCompileMode::ExplicitPythonOp,
    };
    oracle
        .get(&local_base_key)
        .map(|r| r.latency.mean_us.max(0.1))
        .unwrap_or(10_000.0)
}

/// Compute link-shared transfer duration over `link_ids`, updating active link intervals.
fn schedule_on_links(
    topology: &ClusterTopology,
    link_ids: &[LinkId],
    nbytes: u64,
    ready_us: f64,
    oracle_override_us: Option<f64>,
    rng: &mut Option<SplitMix64>,
    link_flows: &mut BTreeMap<LinkId, Vec<ActiveLinkFlow>>,
    congested_links: &mut BTreeSet<LinkId>,
) -> (f64, f64) {
    if link_ids.is_empty() || nbytes == 0 {
        return (ready_us, ready_us);
    }
    // First pass: estimate nominal end time to identify overlapping flows on each physical link.
    let mut base_bottleneck_us = 0.0f64;
    let mut max_concurrency = 1usize;
    for &lid in link_ids {
        let link = &topology.links[lid as usize];
        let solo = link.transfer_us(nbytes, 1.0);
        base_bottleneck_us = base_bottleneck_us.max(solo);
    }
    let est_dur = oracle_override_us.unwrap_or(base_bottleneck_us).max(0.01);
    let est_end = ready_us + est_dur;

    let mut actual_dur = 0.0f64;
    for &lid in link_ids {
        let link = &topology.links[lid as usize];
        let existing = link_flows.entry(lid).or_default();
        let overlap = count_overlapping_flows(existing, ready_us, est_end);
        let conc = 1 + overlap;
        if conc > 1 {
            congested_links.insert(lid);
        }
        max_concurrency = max_concurrency.max(conc);
        let link_dur = link.transfer_us(nbytes, conc as f64);
        actual_dur = actual_dur.max(link_dur);
    }
    let mut dur = match oracle_override_us {
        Some(emp) => emp * (max_concurrency as f64),
        None => actual_dur,
    };
    if let Some(r) = rng.as_mut() {
        let avg_cv = link_ids
            .iter()
            .map(|&lid| topology.links[lid as usize].jitter_cv)
            .sum::<f64>()
            / (link_ids.len() as f64);
        dur = (dur * (1.0 + avg_cv * r.next_unit_normal())).max(0.01);
    }
    let end = ready_us + dur;
    for &lid in link_ids {
        link_flows.entry(lid).or_default().push(ActiveLinkFlow {
            start_us: ready_us,
            end_us: end,
        });
    }
    (ready_us, end)
}

/// Simulate a `PlanState` over `TaskGraph` and `ClusterTopology` with shared physical link contention.
pub fn simulate_flow_timeline(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    oracle: &OracleTable,
    plan: &PlanState,
    mut rng: Option<SplitMix64>,
    joint_snapshot: Option<&JointStepSnapshot>,
) -> FlowSimRun {
    let max_dev = topology
        .device_to_node
        .keys()
        .copied()
        .max()
        .unwrap_or(0) as usize
        + 1;

    let mut engine_free: BTreeMap<(DeviceId, u8), f64> = BTreeMap::new();
    let mut link_flows: BTreeMap<LinkId, Vec<ActiveLinkFlow>> = BTreeMap::new();
    let mut congested_links: BTreeSet<LinkId> = BTreeSet::new();
    let mut missing_probes: BTreeSet<ProbeKey> = BTreeSet::new();
    let mut hit_oom_probe = false;

    let mut timeline: Vec<ScheduledOp> = Vec::new();
    let mut per_device_compute_us = vec![0.0f64; max_dev];
    let mut per_device_comm_us = vec![0.0f64; max_dev];
    let mut exposed_comm_us = 0.0f64;
    let mut last_compute_interval: BTreeMap<DeviceId, (f64, f64, u32)> = BTreeMap::new();
    let mut last_comm_interval: BTreeMap<DeviceId, (f64, f64, CommKind, u32)> = BTreeMap::new();

    // Determine explicit microbatch count for simulation (symbolic folding when M > limit).
    let sim_mbs = if graph.wave.is_symbolic_periodic() {
        graph
            .wave
            .warmup_microbatches
            .saturating_add(graph.wave.steady_period)
            .saturating_add(graph.wave.cooldown_microbatches)
            .min(graph.wave.num_microbatches)
    } else {
        graph.wave.num_microbatches
    };

    // Build unrolled multi-microbatch DAG `{(u_idx, mb)}` for true event-driven list scheduling.
    // This natively expresses GPipe, 1F1B, Interleaved 1F1B, Zero-Bubble (ZB-H1/H2/V),
    // DualPipe-V, and arbitrary solver-mutated priority schedules on general DAGs.
    let n_units = graph.units.len();
    let total_nodes = (sim_mbs as usize).saturating_mul(n_units);
    let mut indeg = vec![0usize; total_nodes];
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); total_nodes];
    let mut node_data_ready_us = vec![0.0f64; total_nodes];
    for mb in 0..(sim_mbs as usize) {
        for u in &graph.units {
            let cur = mb * n_units + u.id as usize;
            let mut preds: BTreeSet<usize> = BTreeSet::new();
            for &vid in &u.inputs {
                if let Some(p) = graph.values[vid as usize].producer {
                    preds.insert(mb * n_units + p as usize);
                }
            }
            // Enforce structural F -> B_x -> B_w ordering on every paired backward unit.
            if let Some(fuid) = u.paired_forward {
                preds.insert(mb * n_units + fuid as usize);
                if u.kind == ExecUnitKind::BackwardWeight {
                    if let Some(bx) = graph.units.iter().find(|other| {
                        other.paired_forward == Some(fuid)
                            && other.kind == ExecUnitKind::BackwardInput
                    }) {
                        preds.insert(mb * n_units + bx.id as usize);
                    }
                }
            }
            if mb > 0 {
                preds.insert((mb - 1) * n_units + u.id as usize);
            }
            preds.remove(&cur);
            for pred in preds {
                succ[pred].push(cur);
                indeg[cur] += 1;
            }
        }
    }

    // Identify stage-0 entry Forward unit (requiring a paired Backward unit) to enforce
    // `schedule.max_active_microbatches` (bounding in-flight activation depth for 1F1B/ZB).
    let has_paired_bwd = |fuid: u32| -> bool {
        graph.units.iter().any(|u| {
            u.paired_forward == Some(fuid)
                && matches!(
                    u.kind,
                    ExecUnitKind::BackwardCombined
                        | ExecUnitKind::BackwardInput
                        | ExecUnitKind::BackwardWeight
                )
        })
    };
    let entry_fwd_uid: Option<usize> = graph
        .units
        .iter()
        .find(|u| {
            u.kind == ExecUnitKind::Forward
                && has_paired_bwd(u.id)
                && u.inputs
                    .iter()
                    .all(|&vid| graph.values[vid as usize].producer.is_none())
        })
        .or_else(|| {
            graph
                .units
                .iter()
                .find(|u| u.kind == ExecUnitKind::Forward && has_paired_bwd(u.id))
        })
        .map(|u| u.id as usize);
    // Partition each device's forward units into contiguous virtual chunks (connected components
    // on the same device set in the forward DAG) and propagate chunk IDs to paired backward units.
    // A microbatch enters chunk `c` on its first Forward unit in `c` and exits chunk `c` as soon
    // as all terminal backward units belonging to chunk `c` complete. This handles 1-chunk PP,
    // 2-chunk V-fold (`ZB-V`, `DualPipe-V`), and V-chunk Interleaved/Hanayo symmetrically with
    // exact O(max_active_microbatches) memory bounds per virtual chunk.
    let mut unit_chunk_id: Vec<Option<usize>> = vec![None; n_units];
    let mut fwd_adj: Vec<Vec<usize>> = vec![Vec::new(); n_units];
    for u in &graph.units {
        if !matches!(u.kind, ExecUnitKind::Forward | ExecUnitKind::Glue) {
            continue;
        }
        let u_idx = u.id as usize;
        for &vid in &u.inputs {
            if let Some(p) = graph.values[vid as usize].producer {
                let p_idx = p as usize;
                if matches!(
                    graph.units[p_idx].kind,
                    ExecUnitKind::Forward | ExecUnitKind::Glue
                ) && plan.unit_bindings[p_idx].devices == plan.unit_bindings[u_idx].devices
                {
                    fwd_adj[u_idx].push(p_idx);
                    fwd_adj[p_idx].push(u_idx);
                }
            }
        }
    }
    let mut num_chunks = 0usize;
    for uid in 0..n_units {
        if !matches!(graph.units[uid].kind, ExecUnitKind::Forward | ExecUnitKind::Glue)
            || unit_chunk_id[uid].is_some()
        {
            continue;
        }
        let cid = num_chunks;
        num_chunks += 1;
        let mut stack = vec![uid];
        unit_chunk_id[uid] = Some(cid);
        while let Some(cur) = stack.pop() {
            for &nbr in &fwd_adj[cur] {
                if unit_chunk_id[nbr].is_none() {
                    unit_chunk_id[nbr] = Some(cid);
                    stack.push(nbr);
                }
            }
        }
    }
    for uid in 0..n_units {
        if let Some(pf) = graph.units[uid].paired_forward {
            unit_chunk_id[uid] = unit_chunk_id[pf as usize];
        }
    }

    let is_terminal_bwd: Vec<bool> = graph
        .units
        .iter()
        .map(|u| match u.kind {
            ExecUnitKind::BackwardWeight => true,
            ExecUnitKind::BackwardCombined | ExecUnitKind::BackwardInput => {
                u.paired_forward.is_some_and(|pf| {
                    !graph.units.iter().any(|other| {
                        other.paired_forward == Some(pf)
                            && other.kind == ExecUnitKind::BackwardWeight
                    })
                })
            }
            _ => false,
        })
        .collect();
    let mut chunk_terminal_bwd_count = vec![0u32; num_chunks];
    for (uid, &is_tb) in is_terminal_bwd.iter().enumerate() {
        if is_tb {
            if let Some(cid) = unit_chunk_id[uid] {
                chunk_terminal_bwd_count[cid] += 1;
            }
        }
    }
    let mut chunk_active_mbs = vec![0u32; num_chunks];
    let mut chunk_mb_started = vec![vec![false; sim_mbs as usize]; num_chunks];
    let mut chunk_bwd_remaining: Vec<Vec<u32>> = (0..num_chunks)
        .map(|c| vec![chunk_terminal_bwd_count[c]; sim_mbs as usize])
        .collect();
    let entry_chunk_idx: Option<usize> = entry_fwd_uid.and_then(|fuid| unit_chunk_id[fuid]);

    let mut ready: Vec<usize> = indeg
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    let max_active_mbs = plan.schedule.max_active_microbatches.max(1);
    let mut active_mbs: u32 = 0;

    // Identify DAG slack-bearing ops (ops with zero downstream intra-microbatch critical consumers
    // when deferral is enabled) and precompute their expected compute durations for O(1) lookahead.
    let is_slack_op: Vec<bool> = graph
        .units
        .iter()
        .map(|u| {
            plan.schedule.defer_backward_weight
                && matches!(
                    u.kind,
                    ExecUnitKind::BackwardWeight
                        | ExecUnitKind::Reduce
                        | ExecUnitKind::OptimizerStep
                )
                && u.outputs
                    .iter()
                    .all(|&vid| graph.values[vid as usize].consumers.is_empty())
        })
        .collect();
    let est_unit_dur_us: Vec<f64> = (0..n_units)
        .map(|uid| estimate_unit_compute_us(graph, oracle, plan, uid))
        .collect();
    let slack_policy = if plan.schedule.defer_backward_weight {
        plan.schedule.slack_insertion_policy
    } else {
        SlackInsertionPolicy::WorkConserving
    };

    let mut value_ready_op: BTreeMap<(u32, u32), (u32, f64)> = BTreeMap::new();
    let mut value_delivered_op: BTreeMap<(u32, u32, DeviceId), (u32, f64)> = BTreeMap::new();
    let mut value_present_on: BTreeSet<(u32, u32, DeviceId)> = BTreeSet::new();
    let mut dev_compute_starts: BTreeMap<DeviceId, Vec<f64>> = BTreeMap::new();
    let mut per_mb_end_us: Vec<f64> = vec![0.0f64; sim_mbs as usize];

    while !ready.is_empty() {
        let stage0_active = entry_chunk_idx
            .map(|c| chunk_active_mbs[c])
            .unwrap_or(active_mbs);
        // Respect `max_active_microbatches` on entry forward unless no other work is eligible.
        let has_non_entry_or_room = ready.iter().any(|&nid| {
            let u_idx = nid % n_units;
            Some(u_idx) != entry_fwd_uid || stage0_active < max_active_mbs
        });
        let eligible_pos: Vec<usize> = ready
            .iter()
            .enumerate()
            .filter_map(|(pos, &nid)| {
                let u_idx = nid % n_units;
                let ok = !has_non_entry_or_room
                    || Some(u_idx) != entry_fwd_uid
                    || stage0_active < max_active_mbs;
                ok.then_some(pos)
            })
            .collect();

        // Compute earliest physical start time for each eligible ready `(u_idx, mb)` and
        // per-device critical-chain frontier (including one-hop in-flight arrivals).
        let mut earliest_crit_on_dev = vec![f64::INFINITY; max_dev];
        let mut cand_times: Vec<(usize, f64)> = Vec::with_capacity(eligible_pos.len());
        for pos in eligible_pos {
            let nid = ready[pos];
            let u_idx = nid % n_units;
            let mut t = node_data_ready_us[nid];
            for &d in &plan.unit_bindings[u_idx].devices {
                t = t.max(*engine_free.get(&(d, 0)).unwrap_or(&0.0));
            }
            if !is_slack_op[u_idx] && slack_policy != SlackInsertionPolicy::WorkConserving {
                for &d in &plan.unit_bindings[u_idx].devices {
                    if t < earliest_crit_on_dev[d as usize] {
                        earliest_crit_on_dev[d as usize] = t;
                    }
                }
                if slack_policy == SlackInsertionPolicy::InFlightLookaheadGuard {
                    // Multi-hop critical-path arrival lookahead along the live intra-microbatch
                    // frontier (up to 4 hops): propagates earliest physical arrival time across
                    // stages so slack ops fill idle bubbles without delaying arriving critical work.
                    let my_mb = nid / n_units;
                    let mut frontier: Vec<(usize, f64, u8)> = vec![(nid, t + est_unit_dur_us[u_idx], 0)];
                    while let Some((cur_nid, cur_end_est, depth)) = frontier.pop() {
                        if depth >= 4 {
                            continue;
                        }
                        let cur_u = cur_nid % n_units;
                        for &s_nid in &succ[cur_nid] {
                            if s_nid / n_units != my_mb || indeg[s_nid] != 1 {
                                continue;
                            }
                            let su = s_nid % n_units;
                            if is_slack_op[su] {
                                continue;
                            }
                            let arrival_est = cur_end_est.max(node_data_ready_us[s_nid]);
                            for &sd in &plan.unit_bindings[su].devices {
                                if !plan.unit_bindings[cur_u].devices.contains(&sd)
                                    && arrival_est < earliest_crit_on_dev[sd as usize]
                                {
                                    earliest_crit_on_dev[sd as usize] = arrival_est;
                                }
                            }
                            let next_start = plan.unit_bindings[su]
                                .devices
                                .iter()
                                .fold(arrival_est, |acc, &sd| {
                                    acc.max(*engine_free.get(&(sd, 0)).unwrap_or(&0.0))
                                });
                            frontier.push((s_nid, next_start + est_unit_dur_us[su], depth + 1));
                        }
                    }
                }
            }
            cand_times.push((pos, t));
        }

        // Non-work-conserving slack guard: hold back slack-bearing ops that would delay
        // an imminent ready or in-flight critical-chain op on the same device, UNLESS this
        // unit's virtual chunk has reached its `max_active_microbatches` memory cap and must drain `Bw`.
        let needs_mem_drain = |u_idx: usize| -> bool {
            is_slack_op[u_idx]
                && unit_chunk_id[u_idx]
                    .is_some_and(|cid| chunk_active_mbs[cid] > max_active_mbs)
        };
        let mut guarded_cands: Vec<(usize, f64)> = Vec::with_capacity(cand_times.len());
        if slack_policy != SlackInsertionPolicy::WorkConserving {
            for &(pos, t) in &cand_times {
                let nid = ready[pos];
                let u_idx = nid % n_units;
                if is_slack_op[u_idx] && !needs_mem_drain(u_idx) {
                    let dur = est_unit_dur_us[u_idx];
                    let delays_critical = plan.unit_bindings[u_idx].devices.iter().any(|&d| {
                        let crit_t = earliest_crit_on_dev[d as usize];
                        crit_t.is_finite() && t + dur > crit_t + 1e-3
                    });
                    if delays_critical {
                        continue;
                    }
                }
                guarded_cands.push((pos, t));
            }
        }
        let active_cands = if guarded_cands.is_empty() {
            cand_times
        } else {
            guarded_cands
        };
        let min_earliest = active_cands
            .iter()
            .map(|&(_, t)| t)
            .fold(f64::INFINITY, f64::min);

        // Choose chronologically earliest active node; break ties with DAG slack deferral
        // (overridden when a device is at its `max_active_microbatches` memory cap),
        // affine wave priority `score(u, mb) = unit_priority[u] - mb_priority_slope * mb`,
        // microbatch order, and unit id.
        let slope = plan.schedule.mb_priority_slope as i64;
        let chosen_pos = active_cands
            .into_iter()
            .filter(|&(_, t)| t <= min_earliest + 1e-6)
            .min_by(|&(pos_a, _), &(pos_b, _)| {
                let na = ready[pos_a];
                let nb = ready[pos_b];
                let ua = na % n_units;
                let ub = nb % n_units;
                let mba = na / n_units;
                let mbb = nb / n_units;
                let score_a = (plan.schedule.unit_priority[ua] as i64) - slope * (mba as i64);
                let score_b = (plan.schedule.unit_priority[ub] as i64) - slope * (mbb as i64);
                let tier = |u: usize| -> u8 {
                    if is_slack_op[u] {
                        if needs_mem_drain(u) {
                            1
                        } else {
                            2
                        }
                    } else {
                        0
                    }
                };
                tier(ua)
                    .cmp(&tier(ub))
                    .then_with(|| score_b.cmp(&score_a))
                    .then_with(|| mba.cmp(&mbb))
                    .then_with(|| ua.cmp(&ub))
            })
            .map(|(pos, _)| pos)
            .unwrap_or(0);

        let nid = ready.swap_remove(chosen_pos);
        let mb = (nid / n_units) as u32;
        let u_idx = nid % n_units;
        if Some(u_idx) == entry_fwd_uid {
            active_mbs = active_mbs.saturating_add(1);
        }
        if matches!(graph.units[u_idx].kind, ExecUnitKind::Forward) {
            if let Some(cid) = unit_chunk_id[u_idx] {
                if !chunk_mb_started[cid][mb as usize] {
                    chunk_mb_started[cid][mb as usize] = true;
                    chunk_active_mbs[cid] = chunk_active_mbs[cid].saturating_add(1);
                }
            }
        }
        {
            let unit = &graph.units[u_idx];
            let binding = &plan.unit_bindings[u_idx];
            let mut deps: Vec<u32> = Vec::new();
            let mut unit_ready_us = 0.0f64;

            // 1. Resolve incoming value transfers (HostH2d reload, Redistribute, or already-posted P2P).
            for &vid in &unit.inputs {
                let val = &graph.values[vid as usize];
                let Some(prod_uid) = val.producer else {
                    continue;
                };
                let (mut prod_op_id, mut prod_end_us) = value_ready_op
                    .get(&(vid, mb))
                    .copied()
                    .unwrap_or((0, 0.0));
                if let Some(&first_dev) = binding.devices.first() {
                    if let Some(&(del_op, del_end)) = value_delivered_op.get(&(vid, mb, first_dev)) {
                        prod_op_id = del_op;
                        prod_end_us = del_end;
                    }
                }
                if prod_end_us > 0.0 || !timeline.is_empty() {
                    deps.push(prod_op_id);
                }
                unit_ready_us = unit_ready_us.max(prod_end_us);

                let prod_binding = &plan.unit_bindings[prod_uid as usize];
                let edge_layout = &plan.edge_layouts[vid as usize];
                let lifecycle = &plan.value_lifecycles[vid as usize];

                // HostOffload reload before consumer ONLY on the same device that performed HostD2h.
                if let ValueLifecycle::HostOffload { host_device } = lifecycle {
                    let dst_dev = binding.devices[0];
                    if dst_dev == prod_binding.devices[0] {
                        let links = topology.route_links(*host_device, dst_dev);
                        let dom = topology.lca_domain(*host_device, dst_dev).unwrap_or(0);
                        let key = ProbeKey::MemoryTransfer {
                            direction: TransferDirection::HostH2d,
                            domain_id: dom,
                            nbytes_bucket: OracleTable::size_bucket(val.nbytes),
                            concurrent_compute: true,
                        };
                        let emp = oracle.get(&key).map(|r| match &mut rng {
                            None => r.latency.mean_us,
                            Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                        });
                        if emp.is_none() {
                            missing_probes.insert(key);
                        }
                        let free_t = *engine_free.get(&(dst_dev, 5)).unwrap_or(&0.0);
                        let (s, e) = schedule_on_links(
                            topology,
                            &links,
                            val.nbytes,
                            prod_end_us.max(free_t),
                            emp,
                            &mut rng,
                            &mut link_flows,
                            &mut congested_links,
                        );
                        engine_free.insert((dst_dev, 5), e);
                        let op_id = timeline.len() as u32;
                        timeline.push(ScheduledOp {
                            op_id,
                            kind: OpKind::Comm {
                                kind: CommKind::HostH2d,
                                alg: CollectiveAlgorithm::DirectP2p,
                                value_id: Some(vid),
                                state_id: None,
                                src_devices: vec![*host_device],
                                dst_devices: vec![dst_dev],
                                nbytes: val.nbytes,
                            },
                            devices: vec![dst_dev],
                            engine: EngineKind::HostH2d,
                            start_us: s,
                            end_us: e,
                            deps: vec![prod_op_id],
                        });
                        per_device_comm_us[dst_dev as usize] += e - s;
                        deps.push(op_id);
                        unit_ready_us = unit_ready_us.max(e);
                    }
                }

                // Cross-device P2P and/or boundary layout redistribution when producer != consumer
                // placement/layout and the tensor has not already been delivered to every consumer device.
                // Note: `Replicated <-> EpRouted` is handled internally by `ep > 1` dispatch/combine.
                let already_present = binding
                    .devices
                    .iter()
                    .all(|&d| value_present_on.contains(&(vid, mb, d)));
                let need_p2p = prod_binding.devices != binding.devices && !already_present;
                let is_ep_noop_layout = matches!(
                    (edge_layout.src_layout, edge_layout.dst_layout),
                    (DataLayout::Replicated, DataLayout::EpRouted)
                        | (DataLayout::EpRouted, DataLayout::Replicated)
                );
                let need_redist = edge_layout.src_layout != edge_layout.dst_layout
                    && !is_ep_noop_layout
                    && !already_present;

                let mut prev_comm_op_id = prod_op_id;
                let mut prev_comm_end = prod_end_us;

                if need_p2p && val.nbytes > 0 {
                    let src = prod_binding.devices[0];
                    let dst = binding.devices[0];
                    let engine = if src < dst {
                        EngineKind::P2pForwardChannel
                    } else {
                        EngineKind::P2pBackwardChannel
                    };
                    let mut parts: BTreeSet<DeviceId> = BTreeSet::new();
                    parts.extend(prod_binding.devices.iter().copied());
                    parts.extend(binding.devices.iter().copied());
                    let participants: Vec<DeviceId> = parts.into_iter().collect();
                    let links = topology.route_links(src, dst);
                    let dom = topology.group_lca_domain(&participants).unwrap_or(0);
                    let probe_key = ProbeKey::CommTransfer {
                        comm_kind: CommKind::P2pSendRecv,
                        alg: edge_layout.comm_alg,
                        domain_id: dom,
                        group_size: participants.len() as u32,
                        nbytes_bucket: OracleTable::size_bucket(val.nbytes),
                    };
                    let emp = oracle.get(&probe_key).map(|r| match &mut rng {
                        None => r.latency.mean_us,
                        Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                    });
                    if emp.is_none() {
                        missing_probes.insert(probe_key);
                    }
                    let eng_tag = if src < dst { 1 } else { 2 };
                    let mut start_t = prev_comm_end;
                    for &d in &participants {
                        start_t = start_t.max(*engine_free.get(&(d, eng_tag)).unwrap_or(&0.0));
                    }
                    let (s, mut e) = schedule_on_links(
                        topology,
                        &links,
                        val.nbytes,
                        start_t,
                        emp,
                        &mut rng,
                        &mut link_flows,
                        &mut congested_links,
                    );
                    for &d in &participants {
                        if let Some(&(cs, ce, aid)) = last_compute_interval.get(&d) {
                            if ce > s && cs < e {
                                let frac = ((s - cs) / (ce - cs).max(1e-6)).clamp(0.0, 1.0);
                                let co_key = ProbeKey::CoRunInterference {
                                    archetype_id: aid,
                                    comm_kind: CommKind::P2pSendRecv,
                                    domain_id: dom,
                                    offset_bucket: OffsetBucket::from_fraction(frac),
                                };
                                if let Some(&(_, comm_slow)) = oracle.overlap_slowdowns.get(&co_key)
                                {
                                    e = s + (e - s) * comm_slow.max(1.0);
                                } else {
                                    missing_probes.insert(co_key);
                                }
                            }
                        }
                    }
                    for &d in &participants {
                        engine_free.insert((d, eng_tag), e);
                        per_device_comm_us[d as usize] += e - s;
                        last_comm_interval.insert(d, (s, e, CommKind::P2pSendRecv, dom));
                    }
                    let op_id = timeline.len() as u32;
                    timeline.push(ScheduledOp {
                        op_id,
                        kind: OpKind::Comm {
                            kind: CommKind::P2pSendRecv,
                            alg: edge_layout.comm_alg,
                            value_id: Some(vid),
                            state_id: None,
                            src_devices: prod_binding.devices.clone(),
                            dst_devices: binding.devices.clone(),
                            nbytes: val.nbytes,
                        },
                        devices: participants,
                        engine,
                        start_us: s,
                        end_us: e,
                        deps: vec![prev_comm_op_id],
                    });
                    deps.push(op_id);
                    unit_ready_us = unit_ready_us.max(e);
                    prev_comm_op_id = op_id;
                    prev_comm_end = e;
                    for &d in &binding.devices {
                        value_present_on.insert((vid, mb, d));
                    }
                }

                if need_redist && val.nbytes > 0 {
                    let participants = binding.devices.clone();
                    let links = topology.collective_links(&participants, edge_layout.comm_alg);
                    let dom = topology.group_lca_domain(&participants).unwrap_or(0);
                    let probe_key = ProbeKey::BoundaryRedist {
                        src_layout: edge_layout.src_layout,
                        dst_layout: edge_layout.dst_layout,
                        domain_id: dom,
                        group_size: participants.len() as u32,
                        nbytes_bucket: OracleTable::size_bucket(val.nbytes),
                    };
                    let emp = oracle.get(&probe_key).map(|r| match &mut rng {
                        None => r.latency.mean_us,
                        Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                    });
                    if emp.is_none() {
                        missing_probes.insert(probe_key);
                    }
                    let eng_tag = 3u8;
                    let mut start_t = prev_comm_end;
                    for &d in &participants {
                        start_t = start_t.max(*engine_free.get(&(d, eng_tag)).unwrap_or(&0.0));
                    }
                    let (s, mut e) = schedule_on_links(
                        topology,
                        &links,
                        val.nbytes,
                        start_t,
                        emp,
                        &mut rng,
                        &mut link_flows,
                        &mut congested_links,
                    );
                    for &d in &participants {
                        if let Some(&(cs, ce, aid)) = last_compute_interval.get(&d) {
                            if ce > s && cs < e {
                                let frac = ((s - cs) / (ce - cs).max(1e-6)).clamp(0.0, 1.0);
                                let co_key = ProbeKey::CoRunInterference {
                                    archetype_id: aid,
                                    comm_kind: CommKind::Redistribute,
                                    domain_id: dom,
                                    offset_bucket: OffsetBucket::from_fraction(frac),
                                };
                                if let Some(&(_, comm_slow)) = oracle.overlap_slowdowns.get(&co_key)
                                {
                                    e = s + (e - s) * comm_slow.max(1.0);
                                } else {
                                    missing_probes.insert(co_key);
                                }
                            }
                        }
                    }
                    for &d in &participants {
                        engine_free.insert((d, eng_tag), e);
                        per_device_comm_us[d as usize] += e - s;
                        last_comm_interval.insert(d, (s, e, CommKind::Redistribute, dom));
                    }
                    let op_id = timeline.len() as u32;
                    timeline.push(ScheduledOp {
                        op_id,
                        kind: OpKind::Comm {
                            kind: CommKind::Redistribute,
                            alg: edge_layout.comm_alg,
                            value_id: Some(vid),
                            state_id: None,
                            src_devices: participants.clone(),
                            dst_devices: binding.devices.clone(),
                            nbytes: val.nbytes,
                        },
                        devices: participants,
                        engine: EngineKind::Collective,
                        start_us: s,
                        end_us: e,
                        deps: vec![prev_comm_op_id],
                    });
                    deps.push(op_id);
                    unit_ready_us = unit_ready_us.max(e);
                    for &d in &binding.devices {
                        value_present_on.insert((vid, mb, d));
                    }
                }
            }

            // 2. Weight staging before Forward/Backward: either CPU-offload PCIe H2D or FSDP AllGather.
            if let Some(sid) = unit.state_id {
                let res = &plan.state_residencies[sid as usize];
                let state = &graph.states[sid as usize];
                if res.cpu_offload
                    && state.param_bytes > 0
                    && matches!(
                        unit.kind,
                        ExecUnitKind::Forward
                            | ExecUnitKind::BackwardInput
                            | ExecUnitKind::BackwardCombined
                    )
                {
                    let intra_shard = (binding.parallel.tp.max(1) as u64)
                        .saturating_mul(binding.parallel.ep.max(1) as u64)
                        .max(1);
                    let host_shard = if res.is_sharded_collective() {
                        res.shard_group_size.max(1) as u64
                    } else {
                        1
                    };
                    let local_param_bytes = state.param_bytes.div_ceil(intra_shard);
                    let h2d_bytes = local_param_bytes.div_ceil(host_shard);
                    let mut h2d_op_ids: Vec<u32> = Vec::new();
                    for &dev in &res.devices {
                        let Some(host) = topology.host_cpu_for_gpu(dev) else {
                            continue;
                        };
                        let links = topology.route_links(host, dev);
                        let dom = topology.lca_domain(host, dev).unwrap_or(0);
                        let key = ProbeKey::MemoryTransfer {
                            direction: TransferDirection::HostH2d,
                            domain_id: dom,
                            nbytes_bucket: OracleTable::size_bucket(h2d_bytes),
                            concurrent_compute: false,
                        };
                        let emp = oracle.get(&key).map(|r| match &mut rng {
                            None => r.latency.mean_us,
                            Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                        });
                        if emp.is_none() {
                            missing_probes.insert(key);
                        }
                        let free_t = *engine_free.get(&(dev, 5)).unwrap_or(&0.0);
                        let prefetch_ready = if res.prefetch_distance == 0 {
                            unit_ready_us
                        } else {
                            let k = res.prefetch_distance as usize;
                            dev_compute_starts
                                .get(&dev)
                                .map(|h| if h.len() >= k { h[h.len() - k] } else { 0.0 })
                                .unwrap_or(0.0)
                        };
                        let (s, e) = schedule_on_links(
                            topology,
                            &links,
                            h2d_bytes,
                            prefetch_ready.max(free_t),
                            emp,
                            &mut rng,
                            &mut link_flows,
                            &mut congested_links,
                        );
                        engine_free.insert((dev, 5), e);
                        per_device_comm_us[dev as usize] += e - s;
                        let op_id = timeline.len() as u32;
                        timeline.push(ScheduledOp {
                            op_id,
                            kind: OpKind::Comm {
                                kind: CommKind::HostH2d,
                                alg: CollectiveAlgorithm::DirectP2p,
                                value_id: None,
                                state_id: Some(sid),
                                src_devices: vec![host],
                                dst_devices: vec![dev],
                                nbytes: h2d_bytes,
                            },
                            devices: vec![dev],
                            engine: EngineKind::HostH2d,
                            start_us: s,
                            end_us: e,
                            deps: if res.prefetch_distance == 0 {
                                deps.clone()
                            } else {
                                Vec::new()
                            },
                        });
                        deps.push(op_id);
                        h2d_op_ids.push(op_id);
                        unit_ready_us = unit_ready_us.max(e);
                    }
                    // When CPU offload is sharded across `dp_shard > 1`, AllGather reconstructs
                    // the full layer on GPU immediately after the `1 / host_shard` H2D transfer.
                    if host_shard > 1 {
                        let alg = CollectiveAlgorithm::Auto;
                        let shard_len = (res.shard_group_size as usize).clamp(1, res.devices.len());
                        let sub_devs: Vec<DeviceId> = if intra_shard > 1
                            && shard_len < res.devices.len()
                            && res.devices.len() % (intra_shard as usize) == 0
                        {
                            res.devices
                                .iter()
                                .copied()
                                .step_by(intra_shard as usize)
                                .take(shard_len)
                                .collect()
                        } else {
                            res.devices[..shard_len].to_vec()
                        };
                        let links = topology.collective_links(&sub_devs, alg);
                        let dom = topology.group_lca_domain(&sub_devs).unwrap_or(0);
                        let key = ProbeKey::CommTransfer {
                            comm_kind: CommKind::AllGather,
                            alg,
                            domain_id: dom,
                            group_size: res.shard_group_size,
                            nbytes_bucket: OracleTable::size_bucket(local_param_bytes),
                        };
                        let emp = oracle.get(&key).map(|r| match &mut rng {
                            None => r.latency.mean_us,
                            Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                        });
                        if emp.is_none() {
                            missing_probes.insert(key);
                        }
                        let mut start_t = unit_ready_us;
                        for &d in &res.devices {
                            start_t = start_t.max(*engine_free.get(&(d, 3)).unwrap_or(&0.0));
                        }
                        let (s, e) = schedule_on_links(
                            topology,
                            &links,
                            local_param_bytes,
                            start_t,
                            emp,
                            &mut rng,
                            &mut link_flows,
                            &mut congested_links,
                        );
                        for &d in &res.devices {
                            engine_free.insert((d, 3), e);
                            per_device_comm_us[d as usize] += e - s;
                            last_comm_interval.insert(d, (s, e, CommKind::AllGather, dom));
                        }
                        let ag_op_id = timeline.len() as u32;
                        timeline.push(ScheduledOp {
                            op_id: ag_op_id,
                            kind: OpKind::Comm {
                                kind: CommKind::AllGather,
                                alg,
                                value_id: None,
                                state_id: Some(sid),
                                src_devices: res.devices.clone(),
                                dst_devices: res.devices.clone(),
                                nbytes: local_param_bytes,
                            },
                            devices: res.devices.clone(),
                            engine: EngineKind::Collective,
                            start_us: s,
                            end_us: e,
                            deps: h2d_op_ids,
                        });
                        deps.push(ag_op_id);
                        unit_ready_us = unit_ready_us.max(e);
                    }
                } else {
                    let has_fsdp = res.has_fsdp_collective();
                    let need_unshard = has_fsdp
                        && ((unit.kind == ExecUnitKind::Forward
                            && (res.reshard_after_forward || mb == 0))
                            || (res.reshard_after_forward
                                && matches!(
                                    unit.kind,
                                    ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined
                                )));
                    let tp_n = (binding.parallel.tp.max(1) as u64).max(1);
                    let ep_n = (binding.parallel.ep.max(1) as u64).max(1);
                    let intra_shard = tp_n.saturating_mul(ep_n);
                    let mut ag_comms: Vec<(Vec<DeviceId>, u32, u64)> = Vec::new();
                    if need_unshard {
                        if res.is_sharded_collective() && ep_n > 1 && state.expert_param_bytes > 0 {
                            // 2D EP (`dp_shard > 1, ep > 1`): matches `materialize.py`, where
                            // non-expert weights AllGather across all stage devices and local
                            // expert shards AllGather across strided `dp_shard` peers.
                            let dense_ag = state
                                .param_bytes
                                .saturating_sub(state.expert_param_bytes)
                                .div_ceil(tp_n);
                            if dense_ag > 0 {
                                ag_comms.push((
                                    res.devices.clone(),
                                    res.devices.len() as u32,
                                    dense_ag,
                                ));
                            }
                            let expert_ag = state.expert_param_bytes.div_ceil(intra_shard);
                            if expert_ag > 0 {
                                let shard_len =
                                    (res.shard_group_size as usize).clamp(1, res.devices.len());
                                let devs = if shard_len * (intra_shard as usize)
                                    <= res.devices.len()
                                {
                                    res.devices
                                        .iter()
                                        .copied()
                                        .step_by(intra_shard as usize)
                                        .take(shard_len)
                                        .collect()
                                } else {
                                    res.devices[..shard_len].to_vec()
                                };
                                ag_comms.push((devs, res.shard_group_size, expert_ag));
                            }
                        } else if res.is_sharded_collective() {
                            let ag_bytes = state.param_bytes.div_ceil(intra_shard);
                            if ag_bytes > 0 {
                                let shard_len =
                                    (res.shard_group_size as usize).clamp(1, res.devices.len());
                                let devs = if intra_shard > 1
                                    && shard_len * (intra_shard as usize) <= res.devices.len()
                                {
                                    res.devices
                                        .iter()
                                        .copied()
                                        .step_by(intra_shard as usize)
                                        .take(shard_len)
                                        .collect()
                                } else {
                                    res.devices[..shard_len].to_vec()
                                };
                                ag_comms.push((devs, res.shard_group_size, ag_bytes));
                            }
                        } else {
                            // Pure EP (`dp_for_moe == 1`): dense non-expert weights shard via
                            // FSDP across all stage devices; experts stay local (`dp_shard == 1`).
                            let dense_ag = state
                                .param_bytes
                                .saturating_sub(state.expert_param_bytes)
                                .div_ceil(tp_n);
                            if dense_ag > 0 {
                                ag_comms.push((
                                    res.devices.clone(),
                                    res.devices.len() as u32,
                                    dense_ag,
                                ));
                            }
                        }
                    }
                    for (shard_devs, ag_group_size, ag_bytes) in ag_comms {
                        let alg = CollectiveAlgorithm::Auto;
                        let links = topology.collective_links(&shard_devs, alg);
                        let dom = topology.group_lca_domain(&shard_devs).unwrap_or(0);
                        let key = ProbeKey::CommTransfer {
                            comm_kind: CommKind::AllGather,
                            alg,
                            domain_id: dom,
                            group_size: ag_group_size,
                            nbytes_bucket: OracleTable::size_bucket(ag_bytes),
                        };
                        let emp = oracle.get(&key).map(|r| match &mut rng {
                            None => r.latency.mean_us,
                            Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                        });
                        if emp.is_none() {
                            missing_probes.insert(key);
                        }
                        let mut start_t = if res.prefetch_distance == 0 {
                            unit_ready_us
                        } else {
                            let k = res.prefetch_distance as usize;
                            res.devices
                                .iter()
                                .map(|d| {
                                    dev_compute_starts
                                        .get(d)
                                        .map(|h| if h.len() >= k { h[h.len() - k] } else { 0.0 })
                                        .unwrap_or(0.0)
                                })
                                .fold(0.0f64, f64::max)
                        };
                        for &d in &res.devices {
                            start_t = start_t.max(*engine_free.get(&(d, 3)).unwrap_or(&0.0));
                        }
                        let (s, mut e) = schedule_on_links(
                            topology,
                            &links,
                            ag_bytes,
                            start_t,
                            emp,
                            &mut rng,
                            &mut link_flows,
                            &mut congested_links,
                        );
                        for &d in &res.devices {
                            if let Some(&(cs, ce, aid)) = last_compute_interval.get(&d) {
                                if ce > s && cs < e {
                                    let frac = ((s - cs) / (ce - cs).max(1e-6)).clamp(0.0, 1.0);
                                    let co_key = ProbeKey::CoRunInterference {
                                        archetype_id: aid,
                                        comm_kind: CommKind::AllGather,
                                        domain_id: dom,
                                        offset_bucket: OffsetBucket::from_fraction(frac),
                                    };
                                    if let Some(&(_, comm_slow)) =
                                        oracle.overlap_slowdowns.get(&co_key)
                                    {
                                        e = s + (e - s) * comm_slow.max(1.0);
                                    } else {
                                        missing_probes.insert(co_key);
                                    }
                                    break;
                                }
                            }
                        }
                        for &d in &res.devices {
                            engine_free.insert((d, 3), e);
                            per_device_comm_us[d as usize] += e - s;
                            last_comm_interval.insert(d, (s, e, CommKind::AllGather, dom));
                        }
                        let op_id = timeline.len() as u32;
                        timeline.push(ScheduledOp {
                            op_id,
                            kind: OpKind::Comm {
                                kind: CommKind::AllGather,
                                alg,
                                value_id: None,
                                state_id: Some(sid),
                                src_devices: res.devices.clone(),
                                dst_devices: res.devices.clone(),
                                nbytes: ag_bytes,
                            },
                            devices: res.devices.clone(),
                            engine: EngineKind::Collective,
                            start_us: s,
                            end_us: e,
                            deps: if res.prefetch_distance == 0 {
                                deps.clone()
                            } else {
                                Vec::new()
                            },
                        });
                        deps.push(op_id);
                        unit_ready_us = unit_ready_us.max(e);
                    }
                }
            }

            // 3. Schedule ExecUnit compute from empirical OracleTable.
            let lifecycle_source_uid = unit.paired_forward.unwrap_or(unit.id) as usize;
            let remat_mode = graph.units[lifecycle_source_uid]
                .outputs
                .first()
                .map(|&vid| match &plan.value_lifecycles[vid as usize] {
                    ValueLifecycle::Recompute => "full".to_string(),
                    ValueLifecycle::SelectiveRemat { mode }
                    | ValueLifecycle::BubbleRemat { mode } => mode.clone(),
                    _ => "none".to_string(),
                })
                .unwrap_or_else(|| "none".to_string());

            // Local block compute depends only on intra-block parallelism (tp, sp, cp, ep);
            // pure data-parallel replication/sharding (dp_shard, dp_replicate) is modeled via
            // explicit AllGather/ReduceScatter/AllReduce collectives.
            // When `defer_backward_weight` is false, the runtime fuses `BackwardInput` +
            // `BackwardWeight` into a single `BackwardCombined` autograd pass (retaining full
            // `torch.compile` compatibility since `retain_graph=False`), so the paired
            // `BackwardWeight` unit incurs zero additional compute time.
            let state_is_fsdp = unit
                .state_id
                .map(|sid| {
                    let res = &plan.state_residencies[sid as usize];
                    !res.cpu_offload && res.has_fsdp_collective()
                })
                .unwrap_or(false);
            let effective_defer_bw = plan.schedule.defer_backward_weight && !state_is_fsdp;
            let has_paired_bw = unit.kind == ExecUnitKind::BackwardInput
                && unit.paired_forward.is_some()
                && graph.units.iter().any(|other| {
                    other.paired_forward == unit.paired_forward
                        && other.kind == ExecUnitKind::BackwardWeight
                });
            let is_fused_noop_bw = !effective_defer_bw
                && unit.kind == ExecUnitKind::BackwardWeight
                && unit.paired_forward.is_some()
                && graph.units.iter().any(|other| {
                    other.paired_forward == unit.paired_forward
                        && other.kind == ExecUnitKind::BackwardInput
                });
            let effective_probe_kind = if !effective_defer_bw && has_paired_bw {
                ExecUnitKind::BackwardCombined
            } else {
                unit.kind
            };

            let mut compute_parallel = binding.parallel;
            compute_parallel.dp_shard = 1;
            compute_parallel.dp_replicate = 1;
            let mut dur_us = if is_fused_noop_bw {
                0.0
            } else {
                let block_key = ProbeKey::BlockExec {
                    archetype_id: unit.archetype_id,
                    kind: effective_probe_kind,
                    parallel: compute_parallel,
                    remat_mode: remat_mode.clone(),
                    compile_mode: binding.compile_mode,
                    precision: unit.precision.clone(),
                };
                // Conservative fallback when a probe has not yet been measured: use the measured
                // local baseline for the same (archetype, kind) if available, otherwise a high
                // sentinel so unprobed candidates never falsely beat measured plans.
                let local_base_key = ProbeKey::BlockExec {
                    archetype_id: unit.archetype_id,
                    kind: effective_probe_kind,
                    parallel: BlockParallelSpec::local(),
                    remat_mode: "none".to_string(),
                    compile_mode: BlockCompileMode::ExplicitPythonOp,
                    precision: unit.precision.clone(),
                };
                let local_us = oracle
                    .get(&local_base_key)
                    .map(|r| r.latency.mean_us)
                    .unwrap_or(10_000.0);
                // When a parallelized `(tp, cp)` variant is unprobed, scale the local
                // baseline latency by `1 / (tp * cp)` since each rank executes `1 / (tp * cp)`
                // of the channels/tokens (comm overhead is accounted for explicitly below).
                let compute_div =
                    (binding.parallel.tp.max(1) as f64) * (binding.parallel.cp.max(1) as f64);
                let fallback_us = (local_us / compute_div).max(50.0);
                query_probe_latency_us(
                    oracle,
                    &block_key,
                    fallback_us,
                    &mut rng,
                    &mut missing_probes,
                    &mut hit_oom_probe,
                )
            };
            // Account for empirical intra-block TP AllReduce, CP AllToAll, and EP AllToAll collectives.
            let act_bytes: u64 = graph.units[lifecycle_source_uid]
                .outputs
                .iter()
                .map(|&vid| graph.values[vid as usize].nbytes)
                .sum::<u64>()
                .max(65_536);
            if binding.parallel.tp > 1 {
                let tp_len = (binding.parallel.tp as usize).clamp(1, binding.devices.len());
                let tp_devs = &binding.devices[..tp_len];
                let dom_tp = topology.group_lca_domain(tp_devs).unwrap_or(0);
                let tp_key = ProbeKey::CommTransfer {
                    comm_kind: CommKind::AllReduce,
                    alg: CollectiveAlgorithm::Auto,
                    domain_id: dom_tp,
                    group_size: binding.parallel.tp,
                    nbytes_bucket: OracleTable::size_bucket(act_bytes),
                };
                let ar_us = oracle
                    .get(&tp_key)
                    .map(|r| match &mut rng {
                        None => r.latency.mean_us,
                        Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                    })
                    .unwrap_or_else(|| {
                        missing_probes.insert(tp_key);
                        let links = topology.collective_links(tp_devs, CollectiveAlgorithm::Auto);
                        let bw = links
                            .iter()
                            .map(|&l| topology.links[l as usize].bandwidth_bytes_per_us)
                            .fold(f64::INFINITY, f64::min);
                        let eff_bw = if bw.is_finite() && bw > 0.0 { bw } else { 50_000.0 };
                        15.0 + 2.0 * (act_bytes as f64) / eff_bw
                    });
                // Two intra-block AllReduces (attention o_proj + FFN down_proj).
                dur_us += 2.0 * ar_us;
            }
            if binding.parallel.cp > 1 {
                let cp_len = (binding.parallel.cp as usize).clamp(1, binding.devices.len());
                let cp_devs = &binding.devices[..cp_len];
                let dom_cp = topology.group_lca_domain(cp_devs).unwrap_or(0);
                // Each CP rank holds `S / cp` local tokens; Ring/ZigZag P2P or Ulysses
                // communicates `O(local_act_bytes)` per rank (and GQA KV ring is further
                // overlapped with FlashAttention).
                let local_cp_bytes =
                    (act_bytes / (binding.parallel.cp.max(1) as u64)).max(65_536);
                let cp_key = ProbeKey::CommTransfer {
                    comm_kind: CommKind::AllToAll,
                    alg: CollectiveAlgorithm::Auto,
                    domain_id: dom_cp,
                    group_size: binding.parallel.cp,
                    nbytes_bucket: OracleTable::size_bucket(local_cp_bytes),
                };
                let cp_us = oracle
                    .get(&cp_key)
                    .map(|r| match &mut rng {
                        None => r.latency.mean_us,
                        Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                    })
                    .unwrap_or_else(|| {
                        missing_probes.insert(cp_key);
                        let links = topology.collective_links(cp_devs, CollectiveAlgorithm::Auto);
                        let bw = links
                            .iter()
                            .map(|&l| topology.links[l as usize].bandwidth_bytes_per_us)
                            .fold(f64::INFINITY, f64::min);
                        let lat = links
                            .iter()
                            .map(|&l| topology.links[l as usize].base_latency_us)
                            .fold(0.0f64, f64::max);
                        let eff_bw = if bw.is_finite() && bw > 0.0 { bw } else { 50_000.0 };
                        lat.max(5.0) + (local_cp_bytes as f64) / eff_bw
                    });
                dur_us += cp_us;
            }
            let mut ep_comm_info: Option<(f64, u64, Vec<DeviceId>, bool)> = None;
            if binding.parallel.ep > 1 {
                let arch = &graph.archetypes[unit.archetype_id as usize];
                let local_tok_bytes =
                    (act_bytes / (binding.parallel.cp.max(1) as u64)).max(65_536);
                let ep_bytes = local_tok_bytes.saturating_mul(arch.top_k.max(1) as u64);
                let ep_len = (binding.parallel.ep as usize).clamp(1, binding.devices.len());
                let ep_devs = &binding.devices[..ep_len];
                let dom_ep = topology.group_lca_domain(ep_devs).unwrap_or(0);
                let ep_key = ProbeKey::CommTransfer {
                    comm_kind: CommKind::AllToAll,
                    alg: CollectiveAlgorithm::TwoDimHierAllToAll,
                    domain_id: dom_ep,
                    group_size: binding.parallel.ep,
                    nbytes_bucket: OracleTable::size_bucket(ep_bytes),
                };
                let ep_us = oracle
                    .get(&ep_key)
                    .map(|r| match &mut rng {
                        None => r.latency.mean_us,
                        Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                    })
                    .unwrap_or_else(|| {
                        missing_probes.insert(ep_key);
                        let links = topology
                            .collective_links(ep_devs, CollectiveAlgorithm::TwoDimHierAllToAll);
                        let bw = links
                            .iter()
                            .map(|&l| topology.links[l as usize].bandwidth_bytes_per_us)
                            .fold(f64::INFINITY, f64::min);
                        let lat = links
                            .iter()
                            .map(|&l| topology.links[l as usize].base_latency_us)
                            .fold(0.0f64, f64::max);
                        let eff_bw = if bw.is_finite() && bw > 0.0 { bw } else { 50_000.0 };
                        let remote_frac =
                            ((binding.parallel.ep.saturating_sub(1)) as f64) / (binding.parallel.ep as f64);
                        lat.max(5.0) + (ep_bytes as f64) * remote_frac / eff_bw
                    });
                // Match `NcclAllToAllBackend.run_pipelined` roofline gate: bandwidth-bound
                // large payloads overlap dispatch(c1)/combine(c0) with local expert compute;
                // latency-bound small payloads run single-chunk dispatch + combine sequentially.
                const TWO_CHUNK_MIN_EP_BYTES: u64 = 16 * 1024 * 1024;
                let exposed_ep_us = if ep_bytes >= TWO_CHUNK_MIN_EP_BYTES && ep_us >= 200.0 {
                    ep_us + (ep_us - 0.5 * dur_us).max(0.0)
                } else {
                    2.0 * ep_us
                };
                dur_us += exposed_ep_us;
                ep_comm_info = Some((
                    exposed_ep_us,
                    ep_bytes,
                    ep_devs.to_vec(),
                    ep_len >= binding.devices.len(),
                ));
            }

            // Apply empirical joint MoE skew ratio when replaying a real step snapshot.
            let arch = graph.archetype_for_unit(unit.id);
            if arch.is_moe {
                if let Some(snap) = joint_snapshot {
                    if let Some(&skew) = snap.moe_layer_skew_ratios.get(&unit.layer_id) {
                        dur_us *= skew.max(1.0);
                    }
                }
            }

            let mut compute_start = unit_ready_us;
            let mut prev_comp_free = 0.0f64;
            for &d in &binding.devices {
                let f = *engine_free.get(&(d, 0)).unwrap_or(&0.0);
                prev_comp_free = prev_comp_free.max(f);
                compute_start = compute_start.max(f);
            }
            if compute_start > prev_comp_free {
                exposed_comm_us += compute_start - prev_comp_free;
            }
            // Apply empirical compute slowdown when this ExecUnit overlaps a concurrent comm op.
            if dur_us > 0.0 {
                let tentative_end = compute_start + dur_us;
                for &d in &binding.devices {
                    if let Some(&(cs, ce, ckind, cdom)) = last_comm_interval.get(&d) {
                        if ce > compute_start && cs < tentative_end {
                            let frac = ((cs - compute_start) / dur_us.max(1e-6)).clamp(0.0, 1.0);
                            let co_key = ProbeKey::CoRunInterference {
                                archetype_id: unit.archetype_id,
                                comm_kind: ckind,
                                domain_id: cdom,
                                offset_bucket: OffsetBucket::from_fraction(frac),
                            };
                            if let Some(&(comp_slow, _)) = oracle.overlap_slowdowns.get(&co_key) {
                                dur_us *= comp_slow.max(1.0);
                            } else {
                                missing_probes.insert(co_key);
                            }
                            break;
                        }
                    }
                }
            }
            let mut compute_end = compute_start + dur_us;
            if let Some((ep_comm_us, ep_bytes, ep_devs, ep_shares_default_comm)) = ep_comm_info {
                if ep_comm_us > 0.0 {
                    let ep_links = topology
                        .collective_links(&ep_devs, CollectiveAlgorithm::TwoDimHierAllToAll);
                    let mut ep_start = compute_start;
                    if ep_shares_default_comm {
                        // Matches `ep.py` + `materialize.py`: pure EP (`ep == stage_size`) shares
                        // `channel="default"` (slot 3) with FSDP AllGather/ReduceScatter.
                        for &d in &binding.devices {
                            ep_start = ep_start.max(*engine_free.get(&(d, 3)).unwrap_or(&0.0));
                        }
                    }
                    let (_es, ee) = schedule_on_links(
                        topology,
                        &ep_links,
                        ep_bytes.saturating_mul(2),
                        ep_start,
                        Some(ep_comm_us),
                        &mut rng,
                        &mut link_flows,
                        &mut congested_links,
                    );
                    if ep_shares_default_comm {
                        for &d in &binding.devices {
                            let prev = *engine_free.get(&(d, 3)).unwrap_or(&0.0);
                            engine_free.insert((d, 3), prev.max(ee));
                        }
                    }
                    if ee > compute_end {
                        exposed_comm_us += ee - compute_end;
                        compute_end = ee;
                    }
                }
            }
            for &d in &binding.devices {
                engine_free.insert((d, 0), compute_end);
                per_device_compute_us[d as usize] += dur_us;
                if dur_us > 0.0 {
                    last_compute_interval.insert(d, (compute_start, compute_end, unit.archetype_id));
                    dev_compute_starts.entry(d).or_default().push(compute_start);
                }
            }
            let op_id = timeline.len() as u32;
            timeline.push(ScheduledOp {
                op_id,
                kind: OpKind::ExecUnit {
                    unit_id: unit.id,
                    microbatch: mb,
                    is_recompute: false,
                },
                devices: binding.devices.clone(),
                engine: EngineKind::Compute,
                start_us: compute_start,
                end_us: compute_end,
                deps,
            });
            per_mb_end_us[mb as usize] = per_mb_end_us[mb as usize].max(compute_end);

            // 3b. Emit post-backward gradient offload (CPU offload D2H) or ReduceScatter/AllReduce.
            if let Some(sid) = unit.state_id {
                let res = &plan.state_residencies[sid as usize];
                let state = &graph.states[sid as usize];
                let is_bwd_grad_done = matches!(
                    unit.kind,
                    ExecUnitKind::BackwardCombined | ExecUnitKind::BackwardWeight
                );
                if is_bwd_grad_done && state.grad_bytes > 0 {
                    if res.cpu_offload {
                        let intra_shard = (binding.parallel.tp.max(1) as u64)
                            .saturating_mul(binding.parallel.ep.max(1) as u64)
                            .max(1);
                        let host_shard = if res.is_sharded_collective() {
                            res.shard_group_size.max(1) as u64
                        } else {
                            1
                        };
                        let local_grad_bytes = state.grad_bytes.div_ceil(intra_shard);
                        let d2h_bytes = local_grad_bytes.div_ceil(host_shard);
                        let mut d2h_ready_us = compute_end;
                        let mut d2h_dep = op_id;
                        if host_shard > 1 {
                            let alg = CollectiveAlgorithm::Auto;
                            let shard_len =
                                (res.shard_group_size as usize).clamp(1, res.devices.len());
                            let sub_devs: Vec<DeviceId> = if intra_shard > 1
                                && shard_len < res.devices.len()
                                && res.devices.len() % (intra_shard as usize) == 0
                            {
                                res.devices
                                    .iter()
                                    .copied()
                                    .step_by(intra_shard as usize)
                                    .take(shard_len)
                                    .collect()
                            } else {
                                res.devices[..shard_len].to_vec()
                            };
                            let links = topology.collective_links(&sub_devs, alg);
                            let dom = topology.group_lca_domain(&sub_devs).unwrap_or(0);
                            let key = ProbeKey::CommTransfer {
                                comm_kind: CommKind::ReduceScatter,
                                alg,
                                domain_id: dom,
                                group_size: res.shard_group_size,
                                nbytes_bucket: OracleTable::size_bucket(local_grad_bytes),
                            };
                            let emp = oracle.get(&key).map(|r| match &mut rng {
                                None => r.latency.mean_us,
                                Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                            });
                            if emp.is_none() {
                                missing_probes.insert(key);
                            }
                            let mut start_t = compute_end;
                            for &d in &res.devices {
                                start_t = start_t.max(*engine_free.get(&(d, 3)).unwrap_or(&0.0));
                            }
                            let (s, e) = schedule_on_links(
                                topology,
                                &links,
                                local_grad_bytes,
                                start_t,
                                emp,
                                &mut rng,
                                &mut link_flows,
                                &mut congested_links,
                            );
                            for &d in &res.devices {
                                engine_free.insert((d, 3), e);
                                per_device_comm_us[d as usize] += e - s;
                                last_comm_interval.insert(d, (s, e, CommKind::ReduceScatter, dom));
                            }
                            let rs_op_id = timeline.len() as u32;
                            timeline.push(ScheduledOp {
                                op_id: rs_op_id,
                                kind: OpKind::Comm {
                                    kind: CommKind::ReduceScatter,
                                    alg,
                                    value_id: None,
                                    state_id: Some(sid),
                                    src_devices: res.devices.clone(),
                                    dst_devices: res.devices.clone(),
                                    nbytes: local_grad_bytes,
                                },
                                devices: res.devices.clone(),
                                engine: EngineKind::Collective,
                                start_us: s,
                                end_us: e,
                                deps: vec![op_id],
                            });
                            d2h_ready_us = e;
                            d2h_dep = rs_op_id;
                            per_mb_end_us[mb as usize] = per_mb_end_us[mb as usize].max(e);
                        }
                        for &dev in &res.devices {
                            let Some(host) = topology.host_cpu_for_gpu(dev) else {
                                continue;
                            };
                            let links = topology.route_links(dev, host);
                            let dom = topology.lca_domain(dev, host).unwrap_or(0);
                            let key = ProbeKey::MemoryTransfer {
                                direction: TransferDirection::HostD2h,
                                domain_id: dom,
                                nbytes_bucket: OracleTable::size_bucket(d2h_bytes),
                                concurrent_compute: false,
                            };
                            let emp = oracle.get(&key).map(|r| match &mut rng {
                                None => r.latency.mean_us,
                                Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                            });
                            if emp.is_none() {
                                missing_probes.insert(key);
                            }
                            let free_t = *engine_free.get(&(dev, 4)).unwrap_or(&0.0);
                            let (s, e) = schedule_on_links(
                                topology,
                                &links,
                                d2h_bytes,
                                d2h_ready_us.max(free_t),
                                emp,
                                &mut rng,
                                &mut link_flows,
                                &mut congested_links,
                            );
                            engine_free.insert((dev, 4), e);
                            per_device_comm_us[dev as usize] += e - s;
                            let c_op_id = timeline.len() as u32;
                            timeline.push(ScheduledOp {
                                op_id: c_op_id,
                                kind: OpKind::Comm {
                                    kind: CommKind::HostD2h,
                                    alg: CollectiveAlgorithm::DirectP2p,
                                    value_id: None,
                                    state_id: Some(sid),
                                    src_devices: vec![dev],
                                    dst_devices: vec![host],
                                    nbytes: d2h_bytes,
                                },
                                devices: vec![dev],
                                engine: EngineKind::HostD2h,
                                start_us: s,
                                end_us: e,
                                deps: vec![d2h_dep],
                            });
                            per_mb_end_us[mb as usize] = per_mb_end_us[mb as usize].max(e);
                        }
                    }
                    let mut post_comms: Vec<(CommKind, u32, u8)> = Vec::new();
                    if !res.cpu_offload
                        && res.has_fsdp_collective()
                        && (!res.defer_grad_sync || mb + 1 == sim_mbs)
                    {
                        if res.is_sharded_collective()
                            && binding.parallel.ep > 1
                            && state.expert_param_bytes > 0
                        {
                            // 2D EP (`dp_shard > 1, ep > 1`): ReduceScatter dense non-expert
                            // grads across all stage devices AND expert grads across `dp_shard`.
                            post_comms.push((CommKind::ReduceScatter, res.devices.len() as u32, 1));
                            post_comms.push((CommKind::ReduceScatter, res.shard_group_size, 2));
                        } else if res.is_sharded_collective() {
                            post_comms.push((CommKind::ReduceScatter, res.shard_group_size, 0));
                        } else {
                            post_comms.push((CommKind::ReduceScatter, res.devices.len() as u32, 1));
                        }
                    }
                    if res.has_replica_groups() && mb + 1 == sim_mbs {
                        let rep_grp = (res.devices.len() as u32) / res.shard_group_size.max(1);
                        post_comms.push((CommKind::AllReduce, rep_grp.max(2), 0));
                    }
                    for (ckind, grp_sz, ep_grad_mode) in post_comms {
                        let alg = CollectiveAlgorithm::Auto;
                        let tp_n = (binding.parallel.tp.max(1) as u64).max(1);
                        let intra_shard = tp_n.saturating_mul(binding.parallel.ep.max(1) as u64);
                        let comm_grad_bytes = if ep_grad_mode == 1 {
                            let dense_p = state.param_bytes.saturating_sub(state.expert_param_bytes);
                            let dense_g = ((state.grad_bytes as u128) * (dense_p as u128)
                                / (state.param_bytes.max(1) as u128)) as u64;
                            dense_g.div_ceil(tp_n)
                        } else if ep_grad_mode == 2 {
                            let expert_g = ((state.grad_bytes as u128)
                                * (state.expert_param_bytes as u128)
                                / (state.param_bytes.max(1) as u128))
                                as u64;
                            expert_g.div_ceil(intra_shard.max(1))
                        } else {
                            state.grad_bytes.div_ceil(intra_shard.max(1))
                        };
                        if comm_grad_bytes == 0 {
                            continue;
                        }
                        let shard_len = (res.shard_group_size as usize).clamp(1, res.devices.len());
                        let sub_devs: Vec<DeviceId> = if ep_grad_mode == 1 {
                            res.devices.clone()
                        } else if ckind == CommKind::AllReduce
                            && res.has_replica_groups()
                            && shard_len < res.devices.len()
                        {
                            res.devices.iter().copied().step_by(shard_len).collect()
                        } else if intra_shard > 1
                            && shard_len * (intra_shard as usize) <= res.devices.len()
                        {
                            res.devices
                                .iter()
                                .copied()
                                .step_by(intra_shard as usize)
                                .take(shard_len)
                                .collect()
                        } else {
                            res.devices[..shard_len].to_vec()
                        };
                        let links = topology.collective_links(&sub_devs, alg);
                        let dom = topology.group_lca_domain(&sub_devs).unwrap_or(0);
                        let key = ProbeKey::CommTransfer {
                            comm_kind: ckind,
                            alg,
                            domain_id: dom,
                            group_size: grp_sz,
                            nbytes_bucket: OracleTable::size_bucket(comm_grad_bytes),
                        };
                        let emp = oracle.get(&key).map(|r| match &mut rng {
                            None => r.latency.mean_us,
                            Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                        });
                        if emp.is_none() {
                            missing_probes.insert(key);
                        }
                        // ReduceScatter shares `channel="default"` with AllGather (slot 3) on
                        // intra-node NVLink switches so heavy per-mb ReduceScatter accurately
                        // reflects communicator contention; HSDP AllReduce uses slot 7.
                        let comm_slot: u8 = if ckind == CommKind::ReduceScatter { 3 } else { 7 };
                        let mut start_t = compute_end;
                        for &d in &res.devices {
                            start_t = start_t.max(*engine_free.get(&(d, comm_slot)).unwrap_or(&0.0));
                        }
                        let (s, mut e) = schedule_on_links(
                            topology,
                            &links,
                            comm_grad_bytes,
                            start_t,
                            emp,
                            &mut rng,
                            &mut link_flows,
                            &mut congested_links,
                        );
                        for &d in &res.devices {
                            if let Some(&(cs, ce, aid)) = last_compute_interval.get(&d) {
                                if ce > s && cs < e {
                                    let frac = ((s - cs) / (ce - cs).max(1e-6)).clamp(0.0, 1.0);
                                    let co_key = ProbeKey::CoRunInterference {
                                        archetype_id: aid,
                                        comm_kind: ckind,
                                        domain_id: dom,
                                        offset_bucket: OffsetBucket::from_fraction(frac),
                                    };
                                    if let Some(&(_, comm_slow)) =
                                        oracle.overlap_slowdowns.get(&co_key)
                                    {
                                        e = s + (e - s) * comm_slow.max(1.0);
                                    } else {
                                        missing_probes.insert(co_key);
                                    }
                                    break;
                                }
                            }
                        }
                        for &d in &res.devices {
                            engine_free.insert((d, comm_slot), e);
                            per_device_comm_us[d as usize] += e - s;
                            last_comm_interval.insert(d, (s, e, ckind, dom));
                        }
                        let c_op_id = timeline.len() as u32;
                        timeline.push(ScheduledOp {
                            op_id: c_op_id,
                            kind: OpKind::Comm {
                                kind: ckind,
                                alg,
                                value_id: None,
                                state_id: Some(sid),
                                src_devices: res.devices.clone(),
                                dst_devices: res.devices.clone(),
                                nbytes: comm_grad_bytes,
                            },
                            devices: res.devices.clone(),
                            engine: EngineKind::Collective,
                            start_us: s,
                            end_us: e,
                            deps: vec![op_id],
                        });
                        per_mb_end_us[mb as usize] = per_mb_end_us[mb as usize].max(e);
                    }
                }
            }

            let mut max_delivery_end = compute_end;
            for &vid in &unit.outputs {
                value_ready_op.insert((vid, mb), (op_id, compute_end));
                for &d in &binding.devices {
                    value_present_on.insert((vid, mb, d));
                }

                // Eagerly post non-blocking directional P2P right after producer completes so
                // downstream pipeline stages overlap receiving while this stage starts `mb + 1`.
                let val = &graph.values[vid as usize];
                let edge_layout = &plan.edge_layouts[vid as usize];
                if val.nbytes > 0 && edge_layout.src_layout == edge_layout.dst_layout {
                    let mut emitted_dst_groups: BTreeSet<Vec<DeviceId>> = BTreeSet::new();
                    for &cons_uid in &val.consumers {
                        let cons_binding = &plan.unit_bindings[cons_uid as usize];
                        if cons_binding.devices == binding.devices {
                            continue;
                        }
                        if !emitted_dst_groups.insert(cons_binding.devices.clone()) {
                            continue;
                        }
                        let already_present = cons_binding
                            .devices
                            .iter()
                            .all(|&d| value_present_on.contains(&(vid, mb, d)));
                        if already_present {
                            continue;
                        }
                        let src = binding.devices[0];
                        let dst = cons_binding.devices[0];
                        let eng = if src < dst {
                            EngineKind::P2pForwardChannel
                        } else {
                            EngineKind::P2pBackwardChannel
                        };
                        let eng_tag = if src < dst { 1 } else { 2 };
                        let mut parts: BTreeSet<DeviceId> = BTreeSet::new();
                        parts.extend(binding.devices.iter().copied());
                        parts.extend(cons_binding.devices.iter().copied());
                        let participants: Vec<DeviceId> = parts.into_iter().collect();
                        let links = topology.route_links(src, dst);
                        let dom = topology.group_lca_domain(&participants).unwrap_or(0);
                        let probe_key = ProbeKey::CommTransfer {
                            comm_kind: CommKind::P2pSendRecv,
                            alg: edge_layout.comm_alg,
                            domain_id: dom,
                            group_size: participants.len() as u32,
                            nbytes_bucket: OracleTable::size_bucket(val.nbytes),
                        };
                        let emp = oracle.get(&probe_key).map(|r| match &mut rng {
                            None => r.latency.mean_us,
                            Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                        });
                        if emp.is_none() {
                            missing_probes.insert(probe_key);
                        }
                        let mut start_t = compute_end;
                        for &d in &participants {
                            start_t = start_t.max(*engine_free.get(&(d, eng_tag)).unwrap_or(&0.0));
                        }
                        let (s, e) = schedule_on_links(
                            topology,
                            &links,
                            val.nbytes,
                            start_t,
                            emp,
                            &mut rng,
                            &mut link_flows,
                            &mut congested_links,
                        );
                        for &d in &participants {
                            engine_free.insert((d, eng_tag), e);
                            per_device_comm_us[d as usize] += e - s;
                            last_comm_interval.insert(d, (s, e, CommKind::P2pSendRecv, dom));
                        }
                        let p2p_id = timeline.len() as u32;
                        timeline.push(ScheduledOp {
                            op_id: p2p_id,
                            kind: OpKind::Comm {
                                kind: CommKind::P2pSendRecv,
                                alg: edge_layout.comm_alg,
                                value_id: Some(vid),
                                state_id: None,
                                src_devices: binding.devices.clone(),
                                dst_devices: cons_binding.devices.clone(),
                                nbytes: val.nbytes,
                            },
                            devices: participants,
                            engine: eng,
                            start_us: s,
                            end_us: e,
                            deps: vec![op_id],
                        });
                        for &d in &cons_binding.devices {
                            value_present_on.insert((vid, mb, d));
                            value_delivered_op.insert((vid, mb, d), (p2p_id, e));
                        }
                        max_delivery_end = max_delivery_end.max(e);
                    }
                }

                // Async HostOffload D2H right after producer completes.
                if let ValueLifecycle::HostOffload { host_device } =
                    &plan.value_lifecycles[vid as usize]
                {
                    let src_dev = binding.devices[0];
                    let val = &graph.values[vid as usize];
                    let links = topology.route_links(src_dev, *host_device);
                    let dom = topology.lca_domain(src_dev, *host_device).unwrap_or(0);
                    let key = ProbeKey::MemoryTransfer {
                        direction: TransferDirection::HostD2h,
                        domain_id: dom,
                        nbytes_bucket: OracleTable::size_bucket(val.nbytes),
                        concurrent_compute: true,
                    };
                    let emp = oracle.get(&key).map(|r| match &mut rng {
                        None => r.latency.mean_us,
                        Some(rr) => r.latency.sample_at(rr.next_u64() as usize),
                    });
                    if emp.is_none() {
                        missing_probes.insert(key);
                    }
                    let free_t = *engine_free.get(&(src_dev, 4)).unwrap_or(&0.0);
                    let (s, e) = schedule_on_links(
                        topology,
                        &links,
                        val.nbytes,
                        compute_end.max(free_t),
                        emp,
                        &mut rng,
                        &mut link_flows,
                        &mut congested_links,
                    );
                    engine_free.insert((src_dev, 4), e);
                    per_device_comm_us[src_dev as usize] += e - s;
                    let d2h_id = timeline.len() as u32;
                    timeline.push(ScheduledOp {
                        op_id: d2h_id,
                        kind: OpKind::Comm {
                            kind: CommKind::HostD2h,
                            alg: CollectiveAlgorithm::DirectP2p,
                            value_id: Some(vid),
                            state_id: None,
                            src_devices: vec![src_dev],
                            dst_devices: vec![*host_device],
                            nbytes: val.nbytes,
                        },
                        devices: vec![src_dev],
                        engine: EngineKind::HostD2h,
                        start_us: s,
                        end_us: e,
                        deps: vec![op_id],
                    });
                }
            }

            if is_terminal_bwd[u_idx] {
                if let Some(cid) = unit_chunk_id[u_idx] {
                    let rem = &mut chunk_bwd_remaining[cid][mb as usize];
                    if *rem > 0 {
                        *rem -= 1;
                        if *rem == 0 {
                            chunk_active_mbs[cid] = chunk_active_mbs[cid].saturating_sub(1);
                            if Some(cid) == entry_chunk_idx {
                                active_mbs = active_mbs.saturating_sub(1);
                            }
                        }
                    }
                }
            }
            for &v_nid in &succ[nid] {
                let v_u = v_nid % n_units;
                let v_mb = (v_nid / n_units) as u32;
                let ready_for_v = if v_mb == mb {
                    if plan.unit_bindings[v_u].devices != binding.devices {
                        max_delivery_end
                    } else {
                        compute_end
                    }
                } else {
                    compute_end
                };
                node_data_ready_us[v_nid] = node_data_ready_us[v_nid].max(ready_for_v);
                indeg[v_nid] -= 1;
                if indeg[v_nid] == 0 {
                    ready.push(v_nid);
                }
            }
        }
    }

    // Step-end global synchronization barrier vs periodic staggered-optimizer initiation interval.
    // Under iterative modulo scheduling (Rau 1994; Qi et al. ICLR 2024), when each device executes
    // its local optimizer step asynchronously without a global step barrier (`staggered_optimizer`),
    // the exact minimum non-colliding steady-state step period is:
    //   T_step = max_{d in GPUs} (last_end[d] - first_start[d]).
    let makespan_us = timeline.iter().map(|op| op.end_us).fold(0.0f64, f64::max);
    let mut step_us = makespan_us;
    if plan.schedule.staggered_optimizer && topology.gpu_devices().len() > 1 {
        let mut dev_first = vec![f64::INFINITY; max_dev];
        let mut dev_last = vec![0.0f64; max_dev];
        for op in &timeline {
            if matches!(op.kind, OpKind::ExecUnit { .. }) && op.end_us > op.start_us {
                for &d in &op.devices {
                    let idx = d as usize;
                    if idx < max_dev {
                        if op.start_us < dev_first[idx] {
                            dev_first[idx] = op.start_us;
                        }
                        if op.end_us > dev_last[idx] {
                            dev_last[idx] = op.end_us;
                        }
                    }
                }
            }
        }
        let mii_us = topology
            .gpu_devices()
            .into_iter()
            .filter_map(|d| {
                let idx = d as usize;
                (dev_first[idx].is_finite() && dev_last[idx] > dev_first[idx])
                    .then_some(dev_last[idx] - dev_first[idx])
            })
            .fold(0.0f64, f64::max);
        if mii_us > 0.0 {
            step_us = mii_us;
        }
    } else if !plan.schedule.staggered_optimizer && topology.gpu_devices().len() > 1 {
        let gpus = topology.gpu_devices();
        let sync_id = timeline.len() as u32;
        let sync_deps: Vec<u32> = timeline.last().map(|o| vec![o.op_id]).unwrap_or_default();
        let sync_us = 15.0;
        timeline.push(ScheduledOp {
            op_id: sync_id,
            kind: OpKind::GlobalSyncBarrier {
                label: "grad_norm_and_optimizer_sync".to_string(),
            },
            devices: gpus,
            engine: EngineKind::Collective,
            start_us: makespan_us,
            end_us: makespan_us + sync_us,
            deps: sync_deps,
        });
        step_us = makespan_us + sync_us;
    }

    // Symbolic periodic steady-state scaling when M > explicit_per_mb_limit.
    if graph.wave.is_symbolic_periodic() && per_mb_end_us.len() >= 2 {
        let extra_mbs = graph.wave.num_microbatches.saturating_sub(sim_mbs) as f64;
        let steady_delta = (per_mb_end_us[per_mb_end_us.len() - 1]
            - per_mb_end_us[per_mb_end_us.len() - 2])
            .max(0.0);
        step_us += extra_mbs * steady_delta;
    }

    // Apply coupled multi-rank empirical step residual shock during joint bootstrap replay.
    if let Some(snap) = joint_snapshot {
        step_us *= snap.step_residual_ratio.max(0.25);
    }

    // Identify units belonging to the slowest compute device for bottleneck guidance.
    let crit_dev = per_device_compute_us
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as DeviceId)
        .unwrap_or(0);
    let critical_unit_ids: Vec<UnitId> = graph
        .units
        .iter()
        .filter(|u| plan.unit_bindings[u.id as usize].devices.contains(&crit_dev))
        .map(|u| u.id)
        .collect();

    FlowSimRun {
        step_us,
        timeline,
        per_device_compute_us,
        per_device_comm_us,
        exposed_comm_us,
        congested_link_ids: congested_links.into_iter().collect(),
        critical_unit_ids,
        missing_probes,
        hit_oom_probe,
    }
}
