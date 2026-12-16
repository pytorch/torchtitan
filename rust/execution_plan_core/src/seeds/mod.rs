// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Open-Closed seed generator plugins (26 `SeedGenerator`s across 5 paradigm families).
//!
//! # Purpose and Design Rationale
//! Seeds the multi-fidelity Rust optimization engine with structurally diverse initial
//! [`PlanState`]s spanning the major distributed training paradigms from the literature:
//! - [`data_sharding`] (5): `FsdpReplicated`, `HsdpCpHybrid`, `ZeroOffloadInfinity`,
//!   `PipeFsdpHsdp`, `SelectiveMemory`.
//! - [`classic_pp`] (6): `Contiguous1F1B`, `Interleaved1F1B`, `Seq1f1bDapple`,
//!   `BreadthFirstPP`, `HanayoWave`, `TesselPeriodic`.
//! - [`zero_bubble_pp`] (5): `ZeroBubble`, `ZbVppHalf`, `DualPipeV`, `DualPipeFull`,
//!   `BitPipeZb`.
//! - [`memory_offload`] (5): `AdaPipe`, `CheckmateSac`, `PipeOffload`,
//!   `BPipePeerOffload`, `ChimeraBidir`.
//! - [`hetero_moe`] (5): `AlpaMistDp`, `DagHeteroMetis`, `MultimodalBubbleFill`,
//!   `LoopPP`, `MoeOverlapDual`.
//!
//! # Public API Overview
//! - [`register_default_seeds`]: Register all 26 seed generators into a
//!   [`crate::traits::StrategyRegistry`].
//! - Shared shape-safe constructors: [`default_compile_mode`], [`build_pipeline_plan`],
//!   [`build_data_parallel_plan`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::seeds::register_default_seeds;
//! use execution_plan_core::traits::StrategyRegistry;
//!
//! let mut reg = StrategyRegistry::new();
//! register_default_seeds(&mut reg);
//! assert_eq!(reg.seeds.len(), 26);
//! ```

pub mod classic_pp;
pub mod data_sharding;
pub mod hetero_moe;
pub mod memory_offload;
pub mod zero_bubble_pp;

use crate::ir::plan::{
    BlockCompileMode, BlockParallelSpec, DataLayout, EdgeLayoutSpec, PlanState, ScheduleSpec,
    StateResidency, UnitBinding, ValueLifecycle,
};
use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
use crate::ir::{DeviceId, ExecUnitKind, TaskGraph, ValueKind};
use crate::traits::StrategyRegistry;

/// Return default compile mode for unit `uid` honoring `non_exportable`.
pub fn default_compile_mode(graph: &TaskGraph, uid: usize) -> BlockCompileMode {
    if graph.units[uid].non_exportable || graph.units[uid].kind == ExecUnitKind::Glue {
        BlockCompileMode::ExplicitPythonOp
    } else {
        BlockCompileMode::AotInductorCudaGraph
    }
}

/// Partition `gpus` into `num_stages` equal contiguous stage device groups.
pub fn partition_stage_groups(gpus: &[DeviceId], num_stages: usize) -> Vec<Vec<DeviceId>> {
    if num_stages == 0 || gpus.is_empty() {
        return Vec::new();
    }
    let stage_size = (gpus.len() / num_stages).max(1);
    (0..num_stages)
        .map(|s| {
            let start = (s * stage_size) % gpus.len();
            let end = (start + stage_size).min(gpus.len());
            gpus[start..end].to_vec()
        })
        .collect()
}

/// Construct a shape-valid `PlanState` mapping each `layer_id` via `layer_to_stage`.
#[allow(clippy::too_many_arguments)]
pub fn build_pipeline_plan(
    seed_name: &str,
    graph: &TaskGraph,
    stage_groups: &[Vec<DeviceId>],
    layer_to_stage: &dyn Fn(u32, usize) -> usize,
    stage_parallel: BlockParallelSpec,
    reshard_after_forward: bool,
    cpu_offload: bool,
    lifecycle_fn: &dyn Fn(usize, &crate::ir::ValueSpec) -> ValueLifecycle,
    defer_bw: bool,
    max_active_mbs: u32,
    staggered_optimizer: bool,
    bwd_first: bool,
) -> Option<PlanState> {
    if stage_groups.is_empty() {
        return None;
    }
    let num_stages = stage_groups.len();
    for grp in stage_groups {
        if grp.len() as u32 != stage_parallel.total_group_size() {
            return None;
        }
    }

    let unit_bindings: Vec<UnitBinding> = graph
        .units
        .iter()
        .enumerate()
        .map(|(uid, u)| {
            let st = layer_to_stage(u.layer_id, num_stages) % num_stages;
            UnitBinding {
                devices: stage_groups[st].clone(),
                parallel: stage_parallel,
                compile_mode: default_compile_mode(graph, uid),
            }
        })
        .collect();

    let edge_layouts: Vec<EdgeLayoutSpec> = graph
        .values
        .iter()
        .map(|_| EdgeLayoutSpec {
            src_layout: if stage_parallel.sp > 1 {
                DataLayout::ShardSeq
            } else {
                DataLayout::Replicated
            },
            dst_layout: if stage_parallel.sp > 1 {
                DataLayout::ShardSeq
            } else {
                DataLayout::Replicated
            },
            comm_alg: CollectiveAlgorithm::Auto,
        })
        .collect();

    let state_residencies: Vec<StateResidency> = graph
        .states
        .iter()
        .map(|s| {
            let anchor_uid = s.tied_unit_ids.first().copied().unwrap_or(0) as usize;
            let devs = unit_bindings
                .get(anchor_uid)
                .map(|b| b.devices.clone())
                .unwrap_or_else(|| stage_groups[0].clone());
            let mut axes = Vec::new();
            if stage_parallel.dp_replicate > 1 {
                axes.push("dp_replicate".to_string());
            }
            if stage_parallel.dp_shard > 1 {
                axes.push("dp_shard".to_string());
            }
            if stage_parallel.tp > 1 {
                axes.push("tp".to_string());
            }
            if stage_parallel.ep > 1 {
                axes.push("ep".to_string());
            }
            StateResidency {
                state_id: s.id,
                devices: devs,
                shard_axes: axes,
                shard_group_size: stage_parallel.dp_shard,
                reshard_after_forward: reshard_after_forward && stage_parallel.dp_shard > 1,
                cpu_offload,
                defer_grad_sync: false,
                prefetch_distance: if stage_parallel.dp_shard > 1 || cpu_offload { 1 } else { 0 },
            }
        })
        .collect();

    let value_lifecycles: Vec<ValueLifecycle> = graph
        .values
        .iter()
        .enumerate()
        .map(|(vid, v)| {
            if v.kind == ValueKind::Transient {
                lifecycle_fn(vid, v)
            } else {
                ValueLifecycle::Keep
            }
        })
        .collect();

    let n = graph.units.len() as i32;
    let unit_priority: Vec<i32> = graph
        .units
        .iter()
        .map(|u| match u.kind {
            ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => {
                if bwd_first {
                    3 * n + u.layer_id as i32
                } else {
                    n + u.layer_id as i32
                }
            }
            ExecUnitKind::Forward | ExecUnitKind::Glue => 2 * n - u.layer_id as i32,
            ExecUnitKind::BackwardWeight => {
                if defer_bw {
                    -n + u.layer_id as i32
                } else {
                    n + u.layer_id as i32
                }
            }
            ExecUnitKind::Reduce | ExecUnitKind::OptimizerStep => -2 * n + u.layer_id as i32,
        })
        .collect();

    Some(PlanState {
        seed_name: seed_name.to_string(),
        unit_bindings,
        edge_layouts,
        state_residencies,
        value_lifecycles,
        schedule: ScheduleSpec {
            unit_priority,
            max_active_microbatches: max_active_mbs.max(1),
            defer_backward_weight: defer_bw,
            staggered_optimizer,
            cuda_graph_segments: Vec::new(),
        },
    })
}

/// Construct a full-world data/hybrid-parallel `PlanState` without pipeline stages.
#[allow(clippy::too_many_arguments)]
pub fn build_data_parallel_plan(
    seed_name: &str,
    graph: &TaskGraph,
    topology: &ClusterTopology,
    parallel: BlockParallelSpec,
    reshard_after_forward: bool,
    cpu_offload: bool,
    lifecycle: ValueLifecycle,
) -> Option<PlanState> {
    let gpus = topology.gpu_devices();
    if gpus.len() as u32 != parallel.total_group_size() {
        return None;
    }
    build_pipeline_plan(
        seed_name,
        graph,
        &[gpus],
        &|_, _| 0,
        parallel,
        reshard_after_forward,
        cpu_offload,
        &|_, _| lifecycle.clone(),
        false,
        1,
        false,
        true,
    )
}

/// Register all 26 built-in distributed training paradigm seeds into `registry`.
pub fn register_default_seeds(registry: &mut StrategyRegistry) {
    // 5 data/sharding seeds
    registry.register_seed(data_sharding::FsdpReplicatedSeed);
    registry.register_seed(data_sharding::HsdpCpHybridSeed);
    registry.register_seed(data_sharding::ZeroOffloadInfinitySeed);
    registry.register_seed(data_sharding::PipeFsdpHsdpSeed);
    registry.register_seed(data_sharding::SelectiveMemorySeed);

    // 6 classic PP seeds
    registry.register_seed(classic_pp::Contiguous1F1BSeed);
    registry.register_seed(classic_pp::Interleaved1F1BSeed);
    registry.register_seed(classic_pp::Seq1f1bDappleSeed);
    registry.register_seed(classic_pp::BreadthFirstPPSeed);
    registry.register_seed(classic_pp::HanayoWaveSeed);
    registry.register_seed(classic_pp::TesselPeriodicSeed);

    // 5 zero-bubble PP seeds
    registry.register_seed(zero_bubble_pp::ZeroBubbleSeed);
    registry.register_seed(zero_bubble_pp::ZbVppHalfSeed);
    registry.register_seed(zero_bubble_pp::DualPipeVSeed);
    registry.register_seed(zero_bubble_pp::DualPipeFullSeed);
    registry.register_seed(zero_bubble_pp::BitPipeZbSeed);

    // 5 memory/offload seeds
    registry.register_seed(memory_offload::AdaPipeSeed);
    registry.register_seed(memory_offload::CheckmateSacSeed);
    registry.register_seed(memory_offload::PipeOffloadSeed);
    registry.register_seed(memory_offload::BPipePeerOffloadSeed);
    registry.register_seed(memory_offload::ChimeraBidirSeed);

    // 5 hetero/MoE seeds
    registry.register_seed(hetero_moe::AlpaMistDpSeed);
    registry.register_seed(hetero_moe::DagHeteroMetisSeed);
    registry.register_seed(hetero_moe::MultimodalBubbleFillSeed);
    registry.register_seed(hetero_moe::LoopPPSeed);
    registry.register_seed(hetero_moe::MoeOverlapDualSeed);
}
