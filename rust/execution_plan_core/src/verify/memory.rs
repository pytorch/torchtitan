// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Unified lifetime-scoped sweep-line memory verification and 2D strip-packing offset allocator.
//!
//! # Purpose and Design Rationale
//! Rather than hard-partitioning GPU HBM into separate static and dynamic pools (which wastes
//! capacity on dense workloads and causes premature OOM during MoE spikes), the runtime uses
//! ONE unified lifetime-scoped memory pool per GPU:
//! 1. Persistent states (weights, gradients, optimizer shards) are packed tightly at the
//!    bottom of the pool (`PoolRegion::LowPersistent`).
//! 2. Planned long-lived activations, autograd saved contexts (isolated via
//!    `saved_tensors_hooks`), and communication buckets are offset-packed using compile-time
//!    2D interval strip packing (`PoolRegion::HighLongLivedActivation`), reusing dead byte
//!    ranges with zero external fragmentation.
//! 3. Intra-block transient dynamic workspaces (cuBLAS, FlashAttention, MoE routed token
//!    buffers) execute strictly within each unit's `[birth_op, death_op]` scope, allocating
//!    directly from the free hole left unused during that window.
//!
//! Because every CUDA Graph segment binds directly into fixed planned offsets inside this
//! single unified pool, multi-segment CUDA Graph private memory pool bloat is eliminated.
//!
//! # Academic Background and Formal Definitions
//! - **Instantaneous Sweep-Line Memory Envelope**: For each device `d` and discrete timeline
//!   event `t`, we track five components (`M_static + M_act(t) + M_grad(t) + M_comm_buf(t) +
//!   M_scoped_dynamic(t) <= (1 - delta_d) * C_d`) in `O(|O| log |O|)` time. Value lifetimes
//!   are extended past all cross-stream P2P and HostOffload consumers (`record_stream` /
//!   CUDA Event safety).
//! - **Dynamic Storage Allocation (2D Strip Packing)**: Given intervals `[b_i, d_i]` with
//!   sizes `s_i` aligned to 256 bytes, we assign non-overlapping byte offsets `[o_i, o_i + s_i)`
//!   using largest-size-first first-fit interval placement, guaranteeing that no two
//!   simultaneously live planned tensors ever overlap in physical memory.
//! - **MoE Dynamic Routing Skew Bound**: When `OracleTable.joint_snapshots` contains observed
//!   MoE skew ratios `kappa`, dynamic MoE workspace footprints are multiplied by `max(kappa)`
//!   to certify worst-case OOM safety.
//!
//! # Public API Overview
//! - [`MemoryVerificationResult`]: Verified peak bytes, 5-component breakdowns, compile-time
//!   [`MemoryOffset`] assignments, and required unified pool size per GPU.
//! - [`verify_and_pack_unified_memory`]: Run sweep-line envelope check and 2D strip-packing
//!   offset allocation across all GPUs and Host CPUs in `topology`.
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::plan::{
//!     BlockCompileMode, BlockParallelSpec, EdgeLayoutSpec, PlanState, ScheduleSpec, SlackInsertionPolicy,
//!     StateResidency, UnitBinding, ValueLifecycle,
//! };
//! use execution_plan_core::ir::probe::OracleTable;
//! use execution_plan_core::ir::topology::ClusterTopology;
//! use execution_plan_core::ir::{
//!     ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PrecisionSpec, StateSpec,
//!     TaskGraph, WaveTemplate,
//! };
//! use execution_plan_core::verify::memory::verify_and_pack_unified_memory;
//!
//! let g = TaskGraph {
//!     units: vec![ExecUnit {
//!         id: 0, archetype_id: 0, fqn: "l0".into(), kind: ExecUnitKind::Forward,
//!         layer_id: 0, loop_iter: 0, state_id: Some(0), paired_forward: None,
//!         inputs: vec![], outputs: vec![], allow_cpu: false, can_split_bw: false,
//!         precision: PrecisionSpec::bf16(), non_exportable: false,
//!     }],
//!     values: vec![],
//!     states: vec![StateSpec {
//!         id: 0, name: "l0".into(), param_bytes: 1_000_000, grad_bytes: 1_000_000,
//!         opt_bytes: 4_000_000, optimizer_kind: "AdamW".into(),
//!         can_shard: true, can_offload_cpu: true, tied_unit_ids: vec![0],
//!         expert_param_bytes: 0,
//!     }],
//!     archetypes: vec![ArchetypeSpec {
//!         id: 0, name: "B".into(), is_moe: false, num_experts: 0, top_k: 0,
//!         remat_modes: vec!["none".into()], precision: PrecisionSpec::bf16(),
//!     }],
//!     wave: WaveTemplate::new(1, 32),
//!     shape_bucket_key: "B1".into(),
//!     numeric_equiv: NumericEquivLevel::StrictLossless,
//! };
//! let topo = ClusterTopology::single_node_nvswitch(1, 80 * (1u64 << 30));
//! let plan = PlanState {
//!     seed_name: "single".into(),
//!     unit_bindings: vec![UnitBinding {
//!         devices: vec![0], parallel: BlockParallelSpec::local(),
//!         compile_mode: BlockCompileMode::AotInductorCudaGraph,
//!     }],
//!     edge_layouts: vec![],
//!     state_residencies: vec![StateResidency::single_resident(0, 0)],
//!     value_lifecycles: vec![],
//!     schedule: ScheduleSpec {
//!         unit_priority: vec![0], mb_priority_slope: 0, max_active_microbatches: 1,
//!         defer_backward_weight: false,
//!         slack_insertion_policy: SlackInsertionPolicy::WorkConserving,
//!         staggered_optimizer: false,
//!         cuda_graph_segments: vec![],
//!     },
//! };
//! let res = verify_and_pack_unified_memory(&g, &topo, &OracleTable::new(), &plan, &[], 0.05).unwrap();
//! assert!(res.per_device_peak_bytes[0] >= 6_000_000);
//! ```
//!
//! # References
//! - Jain et al., "Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization,"
//!   MLSys 2020.
//! - Zhao et al., "Rockmate: an Efficient, Fast, Automatic and Generic Tool for Re-materialization
//!   in PyTorch," ICML 2023.
//! - Google Research, "IOPDDL: Intra-Operator Parallelism and Distributed Data Layout
//!   Benchmark Formulation," ASPLOS/EuroSys 2025.

use crate::ir::plan::{
    CommKind, MemoryBreakdown, MemoryOffset, OpKind, PlanState, PoolRegion, ScheduledOp,
    ValueLifecycle,
};
use crate::ir::probe::{OracleTable, ProbeKey};
use crate::ir::topology::{ClusterTopology, TopologyNodeKind};
use crate::ir::{DeviceId, PlanError, TaskGraph};
use std::collections::BTreeMap;

const ALIGN_BYTES: u64 = 256;

#[inline]
fn align_up(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    ((n + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES
}

/// Output of unified lifetime-scoped memory verification and compile-time offset packing.
#[derive(Debug, Clone)]
pub struct MemoryVerificationResult {
    pub per_device_peak_bytes: Vec<u64>,
    pub per_device_breakdown: Vec<MemoryBreakdown>,
    pub offsets: Vec<MemoryOffset>,
    pub unified_pool_bytes_per_device: Vec<u64>,
    pub worst_device: DeviceId,
    pub worst_peak_bytes: u64,
    pub worst_limit_bytes: u64,
}

#[derive(Debug, Clone)]
struct PlannedInterval {
    label: String,
    size_bytes: u64,
    birth_op: u32,
    death_op: u32,
}

/// First-fit largest-first 2D interval strip packer assigning non-overlapping byte offsets.
fn pack_intervals(
    device: DeviceId,
    base_offset: u64,
    mut intervals: Vec<PlannedInterval>,
    region: PoolRegion,
) -> (Vec<MemoryOffset>, u64) {
    // Sort by size descending, then longer lifetime first to reduce fragmentation.
    intervals.sort_by(|a, b| {
        b.size_bytes
            .cmp(&a.size_bytes)
            .then_with(|| (b.death_op - b.birth_op).cmp(&(a.death_op - a.birth_op)))
    });
    let mut placed: Vec<MemoryOffset> = Vec::with_capacity(intervals.len());
    let mut high_water = base_offset;

    for item in intervals {
        let sz = align_up(item.size_bytes);
        if sz == 0 {
            continue;
        }
        // Collect occupied `[start, end)` ranges of already-placed intervals overlapping in time.
        let mut occupied: Vec<(u64, u64)> = placed
            .iter()
            .filter(|p| !(p.death_op < item.birth_op || item.death_op < p.birth_op))
            .map(|p| (p.offset_bytes, p.offset_bytes + p.size_bytes))
            .collect();
        occupied.sort_unstable();

        let mut candidate = base_offset;
        for (occ_start, occ_end) in occupied {
            if candidate + sz <= occ_start {
                break;
            }
            if occ_end > candidate {
                candidate = align_up(occ_end);
            }
        }
        high_water = high_water.max(candidate + sz);
        placed.push(MemoryOffset {
            label: item.label,
            device,
            offset_bytes: candidate,
            size_bytes: sz,
            birth_op: item.birth_op,
            death_op: item.death_op,
            region,
        });
    }
    (placed, high_water)
}

/// Resolve the closest `ProbeStatus::Ok` block probe for memory accounting.
///
/// Order of conservative fallbacks (never silently under-reporting saved activations or
/// transient workspaces as zero when a specialized compile/SAC probe is absent or unsupported):
/// 1. Exact `(archetype, kind, parallel, remat_mode, compile_mode, precision)`.
/// 2. Same `remat_mode` across alternate `BlockCompileMode` variants.
/// 3. Baseline `remat_mode = "none"` across `compile_mode` and alternate compile modes.
fn lookup_block_probe_ok<'a>(
    oracle: &'a OracleTable,
    archetype_id: u32,
    kind: crate::ir::ExecUnitKind,
    parallel: crate::ir::plan::BlockParallelSpec,
    remat_mode: &str,
    compile_mode: crate::ir::plan::BlockCompileMode,
    precision: &crate::ir::PrecisionSpec,
) -> Option<&'a crate::ir::probe::ProbeRecord> {
    use crate::ir::plan::BlockCompileMode;
    let try_key = |rm: &str, cm: BlockCompileMode| {
        let key = ProbeKey::BlockExec {
            archetype_id,
            kind,
            parallel,
            remat_mode: rm.to_string(),
            compile_mode: cm,
            precision: precision.clone(),
        };
        oracle
            .get(&key)
            .filter(|r| r.status == crate::ir::probe::ProbeStatus::Ok)
    };
    let compile_candidates = [
        compile_mode,
        BlockCompileMode::AotInductorEager,
        BlockCompileMode::AotInductorCudaGraph,
        BlockCompileMode::ExplicitPythonOp,
    ];
    for &cm in &compile_candidates {
        if let Some(rec) = try_key(remat_mode, cm) {
            return Some(rec);
        }
    }
    if remat_mode != "none" {
        for &cm in &compile_candidates {
            if let Some(rec) = try_key("none", cm) {
                return Some(rec);
            }
        }
    }
    None
}

/// Run sweep-line unified memory envelope verification and compile-time offset packing.
pub fn verify_and_pack_unified_memory(
    graph: &TaskGraph,
    topology: &ClusterTopology,
    oracle: &OracleTable,
    plan: &PlanState,
    timeline: &[ScheduledOp],
    fragmentation_margin: f64,
) -> Result<MemoryVerificationResult, PlanError> {
    let gpu_ids = topology.gpu_devices();
    let max_dev = topology
        .device_to_node
        .keys()
        .copied()
        .max()
        .unwrap_or(0) as usize
        + 1;

    let mut static_state_by_dev = vec![0u64; max_dev];
    let mut static_grad_by_dev = vec![0u64; max_dev];
    let mut host_offload_peak_by_dev = vec![0u64; max_dev];
    let mut host_streaming_grad_peak_by_dev = vec![0u64; max_dev];
    let mut all_offsets: Vec<MemoryOffset> = Vec::new();
    let last_op = timeline.len().saturating_sub(1) as u32;

    // 1. Account persistent parameter/grad/optimizer state residency in `LowPersistent`.
    let state_parallel = |sid: u32| -> (u64, u64) {
        let st = &graph.states[sid as usize];
        st.tied_unit_ids
            .first()
            .map(|&uid| {
                let p = plan.unit_bindings[uid as usize].parallel;
                (p.tp.max(1) as u64, p.ep.max(1) as u64)
            })
            .unwrap_or((1, 1))
    };
    for state in &graph.states {
        let res = &plan.state_residencies[state.id as usize];
        let is_owner_sparse_table = state.expert_param_bytes == state.param_bytes
            && state.param_bytes >= 2_000_000_000
            && res.devices.len() > 1;
        let (tp_n, ep_n) = state_parallel(state.id);
        let intra_shard = if is_owner_sparse_table {
            res.devices.len() as u64
        } else {
            tp_n.saturating_mul(ep_n).max(1)
        };
        let local_param_bytes = state.param_bytes.div_ceil(intra_shard);
        let local_grad_bytes = state.grad_bytes.div_ceil(intra_shard);
        let local_opt_bytes = state.opt_bytes.div_ceil(intra_shard);
        let shard_n = if is_owner_sparse_table {
            1
        } else {
            res.shard_group_size.max(1) as u64
        };
        let has_split_moe_dense = !is_owner_sparse_table
            && state.expert_param_bytes > 0
            && (ep_n > 1 || tp_n > 1);
        for &dev in &res.devices {
            let d = dev as usize;
            if res.cpu_offload {
                if let Some(host) = topology.host_cpu_for_gpu(dev) {
                    let h = host as usize;
                    // Sharded CPU state offload (ZeRO-Infinity): when `dp_shard > 1`, each rank
                    // stores only its `1 / shard_n` shard of CPU master weights, grads, and
                    // optimizer states in Host DRAM and gathers/scatters over the GPU fabric.
                    let host_shard = if res.is_sharded_collective() { shard_n } else { 1 };
                    let (eff_p, eff_g, eff_o) = if has_split_moe_dense {
                        // Routed experts shard only by `ep_n` (never by `tp_n`), while dense
                        // sub-weights shard by `tp_n`.
                        let exp_p = state.expert_param_bytes.min(state.param_bytes);
                        let dense_p = state.param_bytes.saturating_sub(exp_p);
                        let denom = (state.param_bytes.max(1)) as u128;
                        let exp_g = ((state.grad_bytes as u128) * (exp_p as u128) / denom) as u64;
                        let dense_g = state.grad_bytes.saturating_sub(exp_g);
                        let exp_o = ((state.opt_bytes as u128) * (exp_p as u128) / denom) as u64;
                        let dense_o = state.opt_bytes.saturating_sub(exp_o);
                        (
                            exp_p.div_ceil(ep_n).saturating_add(dense_p.div_ceil(tp_n)),
                            exp_g.div_ceil(ep_n).saturating_add(dense_g.div_ceil(tp_n)),
                            exp_o.div_ceil(ep_n).saturating_add(dense_o.div_ceil(tp_n)),
                        )
                    } else {
                        (local_param_bytes, local_grad_bytes, local_opt_bytes)
                    };
                    let host_param = eff_p.div_ceil(host_shard);
                    let host_opt = eff_o.div_ceil(host_shard);
                    let host_grad = eff_g.div_ceil(host_shard);
                    let persistent_host = host_param.saturating_add(host_opt);
                    host_offload_peak_by_dev[h] =
                        host_offload_peak_by_dev[h].saturating_add(persistent_host);
                    // Single-microbatch layer-wise CPU updates recycle transient O(1) host
                    // gradient staging buffers immediately after each layer's step; multi-
                    // microbatch stages accumulate per-layer gradients across microbatches.
                    if graph.wave.num_microbatches <= 1 {
                        host_streaming_grad_peak_by_dev[h] =
                            host_streaming_grad_peak_by_dev[h].max(host_grad);
                    } else {
                        host_offload_peak_by_dev[h] =
                            host_offload_peak_by_dev[h].saturating_add(host_grad);
                    }
                }
                continue;
            }
            let in_backward_lomo = plan.schedule.staggered_optimizer
                && graph.wave.num_microbatches <= 1
                && res.devices.len() == 1
                && state.opt_bytes == 0;
            let (state_bytes, g_shard) = if has_split_moe_dense {
                // Exact 2D EP x ZeRO residency matching runtime materialization: routed experts
                // shard ONLY over `(ep, dp_for_moe)` (never by `tp`, since TensorParallelAdapter
                // does not shard 3D routed expert banks), while dense weights (attention, norms,
                // router, shared experts) shard over `(tp, dp_for_dense)`.
                let exp_p = state.expert_param_bytes.min(state.param_bytes);
                let dense_p = state.param_bytes.saturating_sub(exp_p);
                let denom = (state.param_bytes.max(1)) as u128;
                let exp_g = ((state.grad_bytes as u128) * (exp_p as u128) / denom) as u64;
                let dense_g = state.grad_bytes.saturating_sub(exp_g);
                let exp_o = ((state.opt_bytes as u128) * (exp_p as u128) / denom) as u64;
                let dense_o = state.opt_bytes.saturating_sub(exp_o);

                let e_local_p = exp_p.div_ceil(ep_n);
                let e_local_g = exp_g.div_ceil(ep_n);
                let e_local_o = exp_o.div_ceil(ep_n);
                let e_p_shard = align_up(e_local_p.div_ceil(shard_n));
                let e_res_p = if res.is_sharded_collective() && !res.reshard_after_forward {
                    align_up(e_local_p).saturating_add(e_p_shard)
                } else {
                    e_p_shard
                };
                let e_g = if in_backward_lomo {
                    0
                } else if res.is_sharded_collective()
                    && res.defer_grad_sync
                    && graph.wave.num_microbatches > 1
                {
                    // Deferred ReduceScatter accumulates full unsharded grads across `mb = 0..M-2` and
                    // materializes sharded ReduceScatter outputs (`e_local_g / shard_n`) on the
                    // final microbatch while unsharded grads remain live.
                    align_up(e_local_g).saturating_add(align_up(e_local_g.div_ceil(shard_n)))
                } else {
                    align_up(e_local_g.div_ceil(shard_n))
                };
                let e_o = align_up(e_local_o.div_ceil(shard_n));

                let d_local_p = dense_p.div_ceil(tp_n);
                let d_local_g = dense_g.div_ceil(tp_n);
                let d_local_o = dense_o.div_ceil(tp_n);
                let full_dp = (res.devices.len().max(1) as u64).div_ceil(tp_n);
                let d_uses_fsdp =
                    res.shard_axes.iter().any(|a| a == "dp_shard") && full_dp > 1;
                let d_shard_n = if d_uses_fsdp { full_dp } else { 1 };
                let d_p_shard = align_up(d_local_p.div_ceil(d_shard_n));
                let d_res_p = if d_uses_fsdp && !res.reshard_after_forward {
                    align_up(d_local_p).saturating_add(d_p_shard)
                } else {
                    d_p_shard
                };
                let d_g = if in_backward_lomo {
                    0
                } else if d_uses_fsdp
                    && res.defer_grad_sync
                    && graph.wave.num_microbatches > 1
                {
                    align_up(d_local_g).saturating_add(align_up(d_local_g.div_ceil(d_shard_n)))
                } else {
                    align_up(d_local_g.div_ceil(d_shard_n))
                };
                let d_o = align_up(d_local_o.div_ceil(d_shard_n));

                (
                    e_res_p
                        .saturating_add(e_o)
                        .saturating_add(d_res_p)
                        .saturating_add(d_o),
                    e_g.saturating_add(d_g),
                )
            } else {
                let p_shard = align_up(local_param_bytes.div_ceil(shard_n));
                // When ReduceScatter is deferred across multiple microbatches, the runtime
                // accumulates full unsharded gradients across `mb = 0..M-2` and co-allocates
                // sharded ReduceScatter outputs (`local_grad_bytes / shard_n`) on the final microbatch.
                let g_shard = if in_backward_lomo {
                    0
                } else if res.is_sharded_collective()
                    && res.defer_grad_sync
                    && graph.wave.num_microbatches > 1
                {
                    align_up(local_grad_bytes)
                        .saturating_add(align_up(local_grad_bytes.div_ceil(shard_n)))
                } else {
                    align_up(local_grad_bytes.div_ceil(shard_n))
                };
                let o_shard = align_up(local_opt_bytes.div_ceil(shard_n));
                // ZeRO-2 keeps both persistent flat parameter shards and unsharded parameter buffers
                // materialized across microbatch waves.
                let resident_param = if res.is_sharded_collective() && !res.reshard_after_forward {
                    align_up(local_param_bytes).saturating_add(p_shard)
                } else {
                    p_shard
                };
                (resident_param.saturating_add(o_shard), g_shard)
            };
            let offset = static_state_by_dev[d].saturating_add(static_grad_by_dev[d]);
            static_state_by_dev[d] = static_state_by_dev[d].saturating_add(state_bytes);
            static_grad_by_dev[d] = static_grad_by_dev[d].saturating_add(g_shard);
            all_offsets.push(MemoryOffset {
                label: format!("state:{}", state.name),
                device: dev,
                offset_bytes: offset,
                size_bytes: state_bytes.saturating_add(g_shard),
                birth_op: 0,
                death_op: last_op,
                region: PoolRegion::LowPersistent,
            });
        }
    }

    // Worst-case empirical MoE skew multiplier observed across recorded snapshots.
    let moe_skew_bound: f64 = oracle
        .joint_snapshots
        .iter()
        .flat_map(|s| s.moe_layer_skew_ratios.values().copied())
        .fold(1.0f64, f64::max);

    // 2. Build lifetime intervals per device for activations, comm buffers, and scoped workspaces.
    let mut act_intervals_by_dev: BTreeMap<DeviceId, Vec<PlannedInterval>> = BTreeMap::new();
    let mut sweep_events_by_dev: BTreeMap<DeviceId, Vec<(u32, i32, i64, i64, i64)>> =
        BTreeMap::new();

    // Track per-(value, microbatch) birth and final consumer op (including cross-stream comm ops).
    let mut op_microbatch: Vec<Option<u32>> = vec![None; timeline.len()];
    for (idx, op) in timeline.iter().enumerate() {
        match &op.kind {
            OpKind::ExecUnit { microbatch, .. } => {
                op_microbatch[idx] = Some(*microbatch);
            }
            OpKind::Comm { .. } => {
                op_microbatch[idx] = op
                    .deps
                    .iter()
                    .find_map(|&dep| op_microbatch.get(dep as usize).copied().flatten());
            }
            OpKind::GlobalSyncBarrier { .. } => {}
        }
    }

    let mut val_birth: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut val_death: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for (idx, op) in timeline.iter().enumerate() {
        let pos = idx as u32;
        match &op.kind {
            OpKind::ExecUnit {
                unit_id,
                microbatch,
                is_recompute,
            } => {
                let u = &graph.units[*unit_id as usize];
                for &vid in &u.outputs {
                    if !*is_recompute {
                        val_birth.entry((vid, *microbatch)).or_insert(pos);
                    }
                    let e = val_death.entry((vid, *microbatch)).or_insert(pos);
                    *e = (*e).max(pos);
                }
                for &vid in &u.inputs {
                    let e = val_death.entry((vid, *microbatch)).or_insert(pos);
                    *e = (*e).max(pos);
                }
                if let Some(fuid) = u.paired_forward {
                    for &vid in &graph.units[fuid as usize].outputs {
                        let e = val_death.entry((vid, *microbatch)).or_insert(pos);
                        *e = (*e).max(pos);
                    }
                }

                // Scoped dynamic workspace for this ExecUnit (from empirical OracleTable if present).
                let binding = &plan.unit_bindings[*unit_id as usize];
                let arch = graph.archetype_for_unit(*unit_id);
                let remat_mode = u
                    .outputs
                    .first()
                    .map(|&vid| match &plan.value_lifecycles[vid as usize] {
                        ValueLifecycle::Keep => "none".to_string(),
                        ValueLifecycle::Recompute => "full".to_string(),
                        ValueLifecycle::SelectiveRemat { mode }
                        | ValueLifecycle::BubbleRemat { mode } => mode.clone(),
                        ValueLifecycle::HostOffload { .. }
                        | ValueLifecycle::PeerOffload { .. } => "none".to_string(),
                    })
                    .unwrap_or_else(|| "none".to_string());
                let mut compute_parallel = binding.parallel;
                compute_parallel.dp_shard = 1;
                compute_parallel.dp_replicate = 1;
                let is_fwd_like = matches!(
                    u.kind,
                    crate::ir::ExecUnitKind::Forward | crate::ir::ExecUnitKind::Glue
                );
                // For Forward/Glue ops, steady_mem_delta_bytes is already tracked in the long-lived
                // activation interval starting at `pos`; only the excess transient scratch above
                // steady retention belongs in the scoped per-op dynamic workspace.
                let act_shard_div = (binding.parallel.tp.max(1) as u64)
                    .saturating_mul(binding.parallel.sp.max(1) as u64)
                    .saturating_mul(binding.parallel.cp.max(1) as u64)
                    .max(1);
                let raw_ws = lookup_block_probe_ok(
                    oracle,
                    u.archetype_id,
                    u.kind,
                    compute_parallel,
                    &remat_mode,
                    binding.compile_mode,
                    &u.precision,
                )
                .map(|r| {
                    if is_fwd_like {
                        r.peak_mem_delta_bytes
                            .saturating_sub(r.steady_mem_delta_bytes)
                    } else {
                        r.peak_mem_delta_bytes
                    }
                })
                .unwrap_or_else(|| {
                    u.outputs
                        .iter()
                        .map(|&vid| graph.values[vid as usize].nbytes.div_ceil(act_shard_div))
                        .sum::<u64>()
                });
                let mut ws_bytes = if arch.is_moe {
                    ((raw_ws as f64) * moe_skew_bound).ceil() as u64
                } else {
                    raw_ws
                };
                // Account for terminal loss workspace executed immediately after terminal Forward
                // units (e.g. FP32 logits upcast + cross-entropy buffer + grad_logits outside
                // `model.forward()`), sharded by `(tp * sp * cp)`.
                if is_fwd_like {
                    for &vid in &u.outputs {
                        let v = &graph.values[vid as usize];
                        if v.consumers.is_empty()
                            && v.kind == crate::ir::ValueKind::Transient
                            && v.dtype_bytes > 0
                        {
                            let sharded_nbytes = v.nbytes.div_ceil(act_shard_div);
                            let fp32_bytes =
                                (sharded_nbytes / (v.dtype_bytes as u64)).saturating_mul(4);
                            ws_bytes =
                                ws_bytes.saturating_add(align_up(fp32_bytes.saturating_mul(3)));
                        }
                    }
                }
                // Account for O(1) active-layer GPU parameter (+ gradient) staging during CPU offload
                // or ZeRO-3 unshard/reduce-scatter (skipping owner-routed sparse tables, which never AllGather).
                if let Some(sid) = u.state_id {
                    let res = &plan.state_residencies[sid as usize];
                    let st = &graph.states[sid as usize];
                    let is_owner_sparse_table = st.expert_param_bytes == st.param_bytes
                        && st.param_bytes >= 2_000_000_000
                        && res.devices.len() > 1;
                    let (tp_n, ep_n) = state_parallel(sid);
                    let intra_shard = if is_owner_sparse_table {
                        res.devices.len() as u64
                    } else {
                        tp_n.saturating_mul(ep_n).max(1)
                    };
                    let local_param_bytes = st.param_bytes.div_ceil(intra_shard);
                    let local_grad_bytes = st.grad_bytes.div_ceil(intra_shard);
                    let is_bwd = matches!(
                        u.kind,
                        crate::ir::ExecUnitKind::BackwardInput
                            | crate::ir::ExecUnitKind::BackwardWeight
                            | crate::ir::ExecUnitKind::BackwardCombined
                    );
                    let prefetch_slots = 1u64.saturating_add(res.prefetch_distance.min(2) as u64);
                    if is_owner_sparse_table {
                        // Owner-routed sparse lookup tables keep 1/W local rows permanently and
                        // exchange only active token IDs via All-to-All (zero full-table AllGather).
                    } else if res.cpu_offload {
                        ws_bytes = ws_bytes.saturating_add(
                            align_up(local_param_bytes).saturating_mul(prefetch_slots),
                        );
                        if is_bwd {
                            ws_bytes = ws_bytes.saturating_add(align_up(local_grad_bytes));
                        }
                    } else if res.is_sharded_collective() {
                        if res.reshard_after_forward {
                            ws_bytes = ws_bytes.saturating_add(
                                align_up(local_param_bytes).saturating_mul(prefetch_slots),
                            );
                        }
                        if is_bwd && !(res.defer_grad_sync && graph.wave.num_microbatches > 1) {
                            ws_bytes = ws_bytes.saturating_add(align_up(local_grad_bytes));
                        }
                    } else if is_bwd
                        && plan.schedule.staggered_optimizer
                        && graph.wave.num_microbatches <= 1
                        && res.devices.len() == 1
                        && st.opt_bytes == 0
                    {
                        // LOMO fused in-backward layer-wise update holds O(1) active layer gradient.
                        ws_bytes = ws_bytes.saturating_add(align_up(local_grad_bytes));
                    }
                }
                for &dev in &op.devices {
                    let evs = sweep_events_by_dev.entry(dev).or_default();
                    evs.push((pos, 0, 0, 0, ws_bytes as i64));
                    evs.push((pos, 1, 0, 0, -(ws_bytes as i64)));
                }
            }
            OpKind::Comm {
                kind,
                value_id,
                state_id,
                src_devices,
                dst_devices,
                nbytes,
                ..
            } => {
                // Extend ONLY this microbatch's value lifetime across cross-stream transfers
                // (record_stream safety) without stretching earlier microbatches to step end.
                if let Some(vid) = value_id {
                    if let Some(mb) = op_microbatch[idx] {
                        let e = val_death.entry((*vid, mb)).or_insert(pos);
                        *e = (*e).max(pos);
                    } else {
                        for ((v, _mb), death) in val_death.iter_mut() {
                            if *v == *vid {
                                *death = (*death).max(pos);
                            }
                        }
                    }
                }
                // Transient communication buffer footprint during transfer (state CPU offload
                // staging is already accounted in the owning ExecUnit's GPU workspace).
                let is_state_host_xfer = state_id.is_some()
                    && matches!(kind, CommKind::HostD2h | CommKind::HostH2d);
                if *nbytes > 0 && !is_state_host_xfer {
                    for &dev in &op.devices {
                        let evs = sweep_events_by_dev.entry(dev).or_default();
                        evs.push((pos, 0, 0, *nbytes as i64, 0));
                        evs.push((pos, 1, 0, -(*nbytes as i64), 0));
                    }
                }
                if *kind == CommKind::HostD2h && value_id.is_some() {
                    for &h in dst_devices {
                        host_offload_peak_by_dev[h as usize] =
                            host_offload_peak_by_dev[h as usize].saturating_add(*nbytes);
                    }
                }
                let _ = src_devices;
            }
            OpKind::GlobalSyncBarrier { .. } => {}
        }
    }

    // Add activation intervals according to `ValueLifecycle`.
    for ((vid, mb), birth) in &val_birth {
        let death = val_death.get(&(*vid, *mb)).copied().unwrap_or(*birth);
        let val = &graph.values[*vid as usize];
        let Some(prod_uid) = val.producer else {
            continue;
        };
        let binding = &plan.unit_bindings[prod_uid as usize];
        // Hidden activations `[B, S, D]` shard across `(tp, sp, cp)` but NOT across `ep`
        // (each EP rank holds its full local microbatch hidden state before/after routing).
        let act_shard_div = (binding.parallel.tp.max(1) as u64)
            .saturating_mul(binding.parallel.sp.max(1) as u64)
            .saturating_mul(binding.parallel.cp.max(1) as u64)
            .max(1);
        let per_dev_bytes = align_up(val.nbytes.div_ceil(act_shard_div));
        let prod_u = &graph.units[prod_uid as usize];
        let prod_arch = graph.archetype_for_unit(prod_uid);
        let mut prod_compute_parallel = binding.parallel;
        prod_compute_parallel.dp_shard = 1;
        prod_compute_parallel.dp_replicate = 1;
        // Only the primary output of a Forward/Glue unit carries the unit's retained autograd
        // saved-tensor context (`steady_mem_delta_bytes`). Backward gradient tensors and secondary
        // outputs retain strictly their own tensor footprint (`per_dev_bytes`).
        let carries_saved_ctx = matches!(
            prod_u.kind,
            crate::ir::ExecUnitKind::Forward | crate::ir::ExecUnitKind::Glue
        ) && prod_u.outputs.first().copied() == Some(*vid);
        // Analytical fallback estimate for unprobed MoE layers when no empirical BlockExec
        // probe exists yet. When an empirical probe IS present, `LocalGrouped3dExpertsShard`
        // uses the exact same `ep_ops` saved-slot tensors as `ShardedGrouped3dExperts`, so
        // `r.steady_mem_delta_bytes` already captures routed saved activations without adding
        // a redundant analytical penalty.
        let ep_routed_fallback_extra = if binding.parallel.ep > 1
            && prod_arch.is_moe
            && prod_arch.top_k > 0
        {
            align_up(
                per_dev_bytes
                    .saturating_mul(prod_arch.top_k as u64)
                    .saturating_mul(3),
            )
        } else {
            0
        };
        let retained_bytes = if !carries_saved_ctx {
            match &plan.value_lifecycles[*vid as usize] {
                ValueLifecycle::Recompute
                | ValueLifecycle::HostOffload { .. }
                | ValueLifecycle::PeerOffload { .. } => 0,
                _ => per_dev_bytes,
            }
        } else {
            match &plan.value_lifecycles[*vid as usize] {
                ValueLifecycle::Keep => lookup_block_probe_ok(
                    oracle,
                    prod_u.archetype_id,
                    prod_u.kind,
                    prod_compute_parallel,
                    "none",
                    binding.compile_mode,
                    &prod_u.precision,
                )
                .map(|r| align_up(r.steady_mem_delta_bytes).max(per_dev_bytes))
                .unwrap_or_else(|| per_dev_bytes.saturating_add(ep_routed_fallback_extra)),
                ValueLifecycle::Recompute
                | ValueLifecycle::HostOffload { .. }
                | ValueLifecycle::PeerOffload { .. } => 0,
                ValueLifecycle::SelectiveRemat { mode } | ValueLifecycle::BubbleRemat { mode } => {
                    lookup_block_probe_ok(
                        oracle,
                        prod_u.archetype_id,
                        prod_u.kind,
                        prod_compute_parallel,
                        mode,
                        binding.compile_mode,
                        &prod_u.precision,
                    )
                    .map(|r| align_up(r.steady_mem_delta_bytes).max(per_dev_bytes))
                    .unwrap_or(per_dev_bytes)
                }
            }
        };

        if retained_bytes > 0 {
            for &dev in &binding.devices {
                act_intervals_by_dev
                    .entry(dev)
                    .or_default()
                    .push(PlannedInterval {
                        label: format!("val:{}_mb{}", val.name, mb),
                        size_bytes: retained_bytes,
                        birth_op: *birth,
                        death_op: death,
                    });
                let evs = sweep_events_by_dev.entry(dev).or_default();
                evs.push((*birth, 0, retained_bytes as i64, 0, 0));
                evs.push((death, 1, -(retained_bytes as i64), 0, 0));
            }
        }
        if let ValueLifecycle::PeerOffload { peer_device } = &plan.value_lifecycles[*vid as usize] {
            let evs = sweep_events_by_dev.entry(*peer_device).or_default();
            evs.push((*birth, 0, per_dev_bytes as i64, 0, 0));
            evs.push((death, 1, -(per_dev_bytes as i64), 0, 0));
        }
    }

    // 3. Run 2D strip packing & sweep-line envelope check per GPU.
    let mut per_device_peak_bytes = vec![0u64; max_dev];
    let mut per_device_breakdown = vec![MemoryBreakdown::default(); max_dev];
    let mut unified_pool_bytes_per_device = vec![0u64; max_dev];
    let mut worst_device = 0u32;
    let mut worst_peak_bytes = 0u64;
    let mut worst_limit_bytes = u64::MAX;

    let margin = fragmentation_margin.clamp(0.0, 0.45);

    for &dev in &gpu_ids {
        let d = dev as usize;
        let base_static = static_state_by_dev[d].saturating_add(static_grad_by_dev[d]);
        let intervals = act_intervals_by_dev.remove(&dev).unwrap_or_default();
        let (packed_offsets, packed_high_water) = pack_intervals(
            dev,
            align_up(base_static),
            intervals,
            PoolRegion::HighLongLivedActivation,
        );
        all_offsets.extend(packed_offsets);

        let mut evs = sweep_events_by_dev.remove(&dev).unwrap_or_default();
        evs.sort_unstable_by_key(|e| (e.0, e.1));

        let mut cur_act = 0i64;
        let mut cur_comm = 0i64;
        let mut cur_ws = 0i64;
        let mut best_bd = MemoryBreakdown {
            static_state_bytes: static_state_by_dev[d],
            grad_bytes: static_grad_by_dev[d],
            ..MemoryBreakdown::default()
        };
        let mut max_dynamic_hole = 0u64;

        for (_, _, da, dc, dw) in evs {
            cur_act += da;
            cur_comm += dc;
            cur_ws += dw;
            let bd = MemoryBreakdown {
                static_state_bytes: static_state_by_dev[d],
                activation_bytes: cur_act.max(0) as u64,
                grad_bytes: static_grad_by_dev[d],
                comm_buffer_bytes: cur_comm.max(0) as u64,
                scoped_dynamic_workspace_bytes: cur_ws.max(0) as u64,
            };
            max_dynamic_hole = max_dynamic_hole
                .max(bd.comm_buffer_bytes.saturating_add(bd.scoped_dynamic_workspace_bytes));
            if bd.total_bytes() > best_bd.total_bytes() {
                best_bd = bd;
            }
        }

        // Unified pool total is max of exact sweep peak and strip-packed high-water + dynamic hole.
        let unified_pool_bytes = best_bd
            .total_bytes()
            .max(packed_high_water.saturating_add(align_up(max_dynamic_hole)));
        per_device_peak_bytes[d] = unified_pool_bytes;
        per_device_breakdown[d] = best_bd;
        unified_pool_bytes_per_device[d] = unified_pool_bytes;

        let cap = topology
            .device_node(dev)
            .map(|n| n.mem_capacity_bytes)
            .unwrap_or(0);
        let limit = ((cap as f64) * (1.0 - margin)) as u64;
        if unified_pool_bytes > worst_peak_bytes {
            worst_device = dev;
            worst_peak_bytes = unified_pool_bytes;
            worst_limit_bytes = limit;
        }
        if unified_pool_bytes > limit {
            return Err(PlanError::MemoryExceeded {
                device: dev,
                peak_bytes: unified_pool_bytes,
                limit_bytes: limit,
            });
        }
    }

    // 4. Verify Host CPU DRAM budget (with safety headroom for OS/runtime) for offloaded states.
    for node in &topology.nodes {
        if node.kind != TopologyNodeKind::HostCpu {
            continue;
        }
        let Some(dev) = node.device_id else {
            continue;
        };
        let used = host_offload_peak_by_dev[dev as usize]
            .saturating_add(host_streaming_grad_peak_by_dev[dev as usize]);
        per_device_peak_bytes[dev as usize] = used;
        let host_limit = ((node.mem_capacity_bytes as f64) * (1.0 - margin)) as u64;
        if used > host_limit {
            return Err(PlanError::MemoryExceeded {
                device: dev,
                peak_bytes: used,
                limit_bytes: host_limit,
            });
        }
    }

    Ok(MemoryVerificationResult {
        per_device_peak_bytes,
        per_device_breakdown,
        offsets: all_offsets,
        unified_pool_bytes_per_device,
        worst_device,
        worst_peak_bytes,
        worst_limit_bytes,
    })
}
