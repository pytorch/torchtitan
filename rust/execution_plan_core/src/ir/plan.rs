// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Unified five-tuple decision state (`PlanState`) and lowered artifact (`CompiledPlan`).
//!
//! # Purpose and Design Rationale
//! Every seed generator, bottleneck-guided move operator, and exact subproblem solver
//! operates over the same compact, cloneable five-tuple decision state
//! `x = (P, Lambda, Pi, Gamma, Sigma)` decoupled from the immutable [`TaskGraph`]:
//! 1. **Orthogonal Block Parallelism & Physical Binding (`P`, [`UnitBinding`])**:
//!    Assigns each `ExecUnit` its physical device subset, multi-dimensional orthogonal
//!    parallel mesh `(dp_shard, dp_replicate, tp, sp, cp, ep)`, and native block compile mode.
//! 2. **Edge Data Layout & Collective Algorithm (`Lambda`, [`EdgeLayoutSpec`])**:
//!    Assigns producer/consumer sharding layouts (`Replicated`, `ShardSeq`, `ShardHidden`,
//!    `EpRouted`, `ShardBatch`) and discrete collective algorithm selectors; mismatched
//!    endpoints automatically derive exact boundary redistribution primitives.
//! 3. **Cross-Step Persistent State Residency (`Pi`, [`StateResidency`])**:
//!    Expresses `SingleResident`, `DDP`, `FSDP2`, `ZeRO-2`, `2D/3D HSDP`, `EP` sharding,
//!    and `CpuOffload` orthogonally without mutually exclusive enums.
//! 4. **Intra-Step Activation Lifecycle (`Gamma`, [`ValueLifecycle`])**:
//!    Unifies `Keep`, `Recompute`, `SelectiveRemat`, `BubbleRemat`, `HostOffload`, and
//!    `PeerOffload` without any hardcoded ratio or latency constants (all timings and saved
//!    bytes originate from `OracleTable`).
//! 5. **Multi-Engine Schedule & Native Graph Boundaries (`Sigma`, [`ScheduleSpec`])**:
//!    Drives deterministic dispatch priority, microbatch admission cap, `B_w` bubble filling,
//!    optional staggered optimizer overlap, and segment CUDA Graph capture boundaries.
//!
//! # Academic Background and Formal Definitions
//! The compiler solves the **Stochastic Graph-to-Topology Compilation Problem**:
//! `min_{x in X_valid} J(x) = E_omega[T_step(x, omega)] + lambda * CVaR_95(T_step(x, omega))`,
//! where `CVaR_95` (Conditional Value-at-Risk at confidence 0.95) is the expected step time
//! conditioned on the worst 5% tail realizations of hardware and workload fluctuations.
//!
//! Restricting subsets of `x` recovers classical distributed training formulations:
//! - Deterministic `lambda = 0`, 2-tier static bandwidth, fixed 1F1B -> Alpa / Mist.
//! - Fixed `(P, Lambda, Pi)` with `F/B_x/B_w` splitting -> Zero-Bubble / Tessel.
//! - Fixed parallelism, optimizing `Gamma` under sweep-line memory -> Checkmate / IOPDDL.
//! - Fixed `(P, Lambda, Pi, Gamma)` optimizing stochastic `Sigma` CVaR -> TROPOS.
//!
//! # Public API Overview
//! - [`BlockParallelSpec`], [`BlockCompileMode`], [`UnitBinding`]: Component `P`.
//! - [`DataLayout`], [`EdgeLayoutSpec`]: Component `Lambda`.
//! - [`StateResidency`]: Component `Pi`.
//! - [`ValueLifecycle`]: Component `Gamma`.
//! - [`CudaGraphSegment`], [`ScheduleSpec`]: Component `Sigma`.
//! - [`PlanState`]: Root five-tuple state with [`PlanState::validate_shape`] and
//!   [`PlanState::primary_device`].
//! - [`PoolRegion`], [`MemoryOffset`], [`MemoryBreakdown`]: Unified lifetime-scoped memory
//!   pool offset-packing records.
//! - [`EngineKind`], [`CommKind`], [`OpKind`], [`ScheduledOp`]: Lowered timeline ops.
//! - [`BottleneckKind`], [`BottleneckReport`], [`EvalMetrics`], [`CompiledPlan`]:
//!   Evaluation diagnostics and immutable compiled plan artifact.
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::plan::{BlockParallelSpec, DataLayout, StateResidency};
//!
//! let mesh = BlockParallelSpec::new(2, 1, 4, 4, 1, 1);
//! assert_eq!(mesh.total_group_size(), 8);
//! assert!(mesh.is_valid());
//! let state = StateResidency::fsdp2(0, vec![0, 1, 2, 3], true);
//! assert!(state.is_sharded_collective());
//! assert_eq!(DataLayout::ShardSeq, DataLayout::ShardSeq);
//! ```
//!
//! # References
//! - Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
//!   Deep Learning," OSDI 2022.
//! - Qi et al., "Zero Bubble Pipeline Parallelism," ICLR 2024; "Pipeline Parallelism with
//!   Controllable Memory," NeurIPS 2024.
//! - Zhu et al., "Mist: Efficient Distributed Training of Large Language Models via
//!   Memory-Parallelism Co-Optimization," EuroSys 2025.
//! - Rockafellar and Uryasev, "Optimization of Conditional Value-at-Risk," Journal of Risk,
//!   2000.

use crate::ir::topology::CollectiveAlgorithm;
use crate::ir::{DeviceId, PlanError, StateId, TaskGraph, UnitId, ValueId};
use serde::{Deserialize, Serialize};

/// Multi-dimensional orthogonal parallelism degrees for a single `ExecUnit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockParallelSpec {
    pub dp_shard: u32,
    pub dp_replicate: u32,
    pub tp: u32,
    pub sp: u32,
    pub cp: u32,
    pub ep: u32,
}

impl BlockParallelSpec {
    /// Construct a `BlockParallelSpec` with explicit orthogonal degrees.
    pub const fn new(
        dp_shard: u32,
        dp_replicate: u32,
        tp: u32,
        sp: u32,
        cp: u32,
        ep: u32,
    ) -> Self {
        Self {
            dp_shard,
            dp_replicate,
            tp,
            sp,
            cp,
            ep,
        }
    }

    /// Single-device local execution with no intra-block parallelism.
    pub const fn local() -> Self {
        Self::new(1, 1, 1, 1, 1, 1)
    }

    /// Validate that every degree is >= 1 and `sp` divides `tp` when enabled.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.dp_shard >= 1
            && self.dp_replicate >= 1
            && self.tp >= 1
            && self.sp >= 1
            && self.cp >= 1
            && self.ep >= 1
            && (self.sp == 1 || self.sp == self.tp)
    }

    /// Total physical devices required by the orthogonal product `(dp_shard * dp_replicate * tp * cp * ep)`.
    #[inline]
    pub fn total_group_size(&self) -> u32 {
        self.dp_shard
            .saturating_mul(self.dp_replicate)
            .saturating_mul(self.tp)
            .saturating_mul(self.cp)
            .saturating_mul(self.ep)
    }
}

impl Default for BlockParallelSpec {
    fn default() -> Self {
        Self::local()
    }
}

/// Native compilation strategy for an individual `ExecUnit`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BlockCompileMode {
    #[default]
    AotInductorCudaGraph,
    AotInductorEager,
    FusedKernelVariant,
    ExplicitPythonOp,
}

/// Physical device binding and intra-block parallelism assignment for one `ExecUnit` (component `P`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitBinding {
    pub devices: Vec<DeviceId>,
    pub parallel: BlockParallelSpec,
    pub compile_mode: BlockCompileMode,
}

/// Sharding layout of an activation tensor at a block boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DataLayout {
    #[default]
    Replicated,
    ShardSeq,
    ShardHidden,
    EpRouted,
    ShardBatch,
}

/// Per-edge activation layout and derived collective algorithm selector (component `Lambda`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EdgeLayoutSpec {
    pub src_layout: DataLayout,
    pub dst_layout: DataLayout,
    pub comm_alg: CollectiveAlgorithm,
}

fn default_prefetch_distance() -> u32 {
    1
}

/// Cross-step persistent residency and sharding configuration for one `StateSpec` (component `Pi`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateResidency {
    pub state_id: StateId,
    pub devices: Vec<DeviceId>,
    /// Named orthogonal sharding axes (e.g., `["dp_shard", "tp"]`, `["ep"]`).
    pub shard_axes: Vec<String>,
    pub shard_group_size: u32,
    pub reshard_after_forward: bool,
    pub cpu_offload: bool,
    /// Defer FSDP2/HSDP gradient ReduceScatter until the final microbatch (`no_sync` trade-off).
    #[serde(default)]
    pub defer_grad_sync: bool,
    /// Number of layers ahead to asynchronously prefetch weights (AllGather or CPU H2D).
    #[serde(default = "default_prefetch_distance")]
    pub prefetch_distance: u32,
}

impl StateResidency {
    /// Construct a single-GPU resident state binding.
    pub fn single_resident(state_id: StateId, device: DeviceId) -> Self {
        Self {
            state_id,
            devices: vec![device],
            shard_axes: Vec::new(),
            shard_group_size: 1,
            reshard_after_forward: false,
            cpu_offload: false,
            defer_grad_sync: false,
            prefetch_distance: 0,
        }
    }

    /// Construct a standard FSDP2 (ZeRO-3) or ZeRO-2 sharded residency across `devices`.
    pub fn fsdp2(state_id: StateId, devices: Vec<DeviceId>, reshard_after_forward: bool) -> Self {
        let size = devices.len().max(1) as u32;
        Self {
            state_id,
            devices,
            shard_axes: vec!["dp_shard".to_string()],
            shard_group_size: size,
            reshard_after_forward,
            cpu_offload: false,
            defer_grad_sync: false,
            prefetch_distance: 1,
        }
    }

    /// Returns true if `axis` appears in `shard_axes`.
    #[inline]
    pub fn has_axis(&self, axis: &str) -> bool {
        self.shard_axes.iter().any(|a| a == axis)
    }

    /// Returns true if parameters/gradients require collective AllGather/ReduceScatter sharding.
    #[inline]
    pub fn is_sharded_collective(&self) -> bool {
        self.shard_group_size > 1 && self.devices.len() > 1
    }

    /// Returns true if this state runs FSDP2 AllGather/ReduceScatter collectives either across
    /// its primary shard group (`is_sharded_collective()`) or across all stage devices for its
    /// dense non-expert parameters under pure `EP = stage_size` (`shard_axes` has `"dp_shard"`).
    #[inline]
    pub fn has_fsdp_collective(&self) -> bool {
        self.is_sharded_collective() || (self.devices.len() > 1 && self.has_axis("dp_shard"))
    }

    /// Returns true if state is replicated across multiple shard groups requiring DP AllReduce.
    ///
    /// When `devices.len() > shard_group_size` solely due to orthogonal intra-block sharding
    /// (`tp`, `ep`, or `cp`) without an explicit `dp_replicate` axis, the extra ranks hold
    /// distinct model shards rather than replicas and must NOT run DP AllReduce across them.
    #[inline]
    pub fn has_replica_groups(&self) -> bool {
        let s = self.shard_group_size.max(1) as usize;
        if self.devices.len() <= s {
            return false;
        }
        if self.has_axis("dp_replicate") {
            return true;
        }
        !(self.has_axis("tp") || self.has_axis("ep") || self.has_axis("cp"))
    }
}

/// Intra-step lifecycle policy for an activation or autograd context edge (component `Gamma`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ValueLifecycle {
    Keep,
    Recompute,
    SelectiveRemat { mode: String },
    BubbleRemat { mode: String },
    HostOffload { host_device: DeviceId },
    PeerOffload { peer_device: DeviceId },
}

/// Contiguous static sequence of timeline ops captured into one native `cudaGraphExec_t`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaGraphSegment {
    pub segment_id: u32,
    pub device: DeviceId,
    pub start_op_idx: u32,
    pub end_op_idx: u32,
}

/// Non-work-conserving insertion policy for DAG slack-bearing ops (ops with zero critical
/// downstream intra-microbatch dependents, such as `BackwardWeight`, local `Reduce`, or
/// staggered `OptimizerStep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SlackInsertionPolicy {
    /// Greedy work-conserving dispatch (fire ready slack ops immediately).
    WorkConserving,
    /// Hold back slack ops whenever an already-ready critical-chain op on the same device
    /// would be delayed.
    ReadyCriticalGuard,
    /// Full lookahead guard: hold back slack ops whenever either a ready critical-chain op
    /// or an in-flight upstream critical-chain op arriving over P2P on the same device would
    /// be delayed, sliding slack work strictly into genuine idle gaps and cooldown tails.
    #[default]
    InFlightLookaheadGuard,
}

/// Multi-engine scheduling and native graph capture specification (component `Sigma`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleSpec {
    /// Dispatch priority per `UnitId` (higher executes earlier when dependencies are satisfied).
    pub unit_priority: Vec<i32>,
    /// Affine per-microbatch priority slope `beta` in `score(u, mb) = unit_priority[u] - beta * mb`.
    /// Unifies Breadth-First (`beta = 0`), 1F1B / ZB-H1 / ZB-H2 / ZB-V / DualPipe-V (moderate
    /// `beta`), and GPipe / FIFO wave drain (large `beta`) in compact `O(|U|)` space.
    #[serde(default)]
    pub mb_priority_slope: i32,
    /// Maximum simultaneously in-flight microbatches admitted at entry (0 = unbounded).
    pub max_active_microbatches: u32,
    /// Defer `BackwardWeight` (`B_w`) and other slack-bearing units into idle bubbles.
    pub defer_backward_weight: bool,
    /// Generalized non-work-conserving insertion policy for DAG slack-bearing ops.
    #[serde(default)]
    pub slack_insertion_policy: SlackInsertionPolicy,
    /// Allow staggered cross-step optimizer updates preserving steady-state periodic conservation.
    pub staggered_optimizer: bool,
    /// Static contiguous op intervals lowered to native `cudaGraphLaunch` segments.
    pub cuda_graph_segments: Vec<CudaGraphSegment>,
}

/// Unified five-tuple Level-2 optimization state `x = (P, Lambda, Pi, Gamma, Sigma)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanState {
    pub seed_name: String,
    pub unit_bindings: Vec<UnitBinding>,
    pub edge_layouts: Vec<EdgeLayoutSpec>,
    pub state_residencies: Vec<StateResidency>,
    pub value_lifecycles: Vec<ValueLifecycle>,
    pub schedule: ScheduleSpec,
}

impl PlanState {
    /// Verify dense table lengths and basic structural invariants against `graph`.
    pub fn validate_shape(&self, graph: &TaskGraph) -> Result<(), PlanError> {
        if self.unit_bindings.len() != graph.units.len() {
            return Err(PlanError::InvalidPlan(format!(
                "unit_bindings length {} != num_units {}",
                self.unit_bindings.len(),
                graph.units.len()
            )));
        }
        if self.edge_layouts.len() != graph.values.len() {
            return Err(PlanError::InvalidPlan(format!(
                "edge_layouts length {} != num_values {}",
                self.edge_layouts.len(),
                graph.values.len()
            )));
        }
        if self.state_residencies.len() != graph.states.len() {
            return Err(PlanError::InvalidPlan(format!(
                "state_residencies length {} != num_states {}",
                self.state_residencies.len(),
                graph.states.len()
            )));
        }
        if self.value_lifecycles.len() != graph.values.len() {
            return Err(PlanError::InvalidPlan(format!(
                "value_lifecycles length {} != num_values {}",
                self.value_lifecycles.len(),
                graph.values.len()
            )));
        }
        if self.schedule.unit_priority.len() != graph.units.len() {
            return Err(PlanError::InvalidPlan(format!(
                "unit_priority length {} != num_units {}",
                self.schedule.unit_priority.len(),
                graph.units.len()
            )));
        }
        for (uid, binding) in self.unit_bindings.iter().enumerate() {
            if binding.devices.is_empty() {
                return Err(PlanError::InvalidPlan(format!(
                    "unit {uid} has empty device binding"
                )));
            }
            if !binding.parallel.is_valid() {
                return Err(PlanError::InvalidPlan(format!(
                    "unit {uid} has invalid parallel spec {:?}",
                    binding.parallel
                )));
            }
            if binding.devices.len() as u32 != binding.parallel.total_group_size() {
                return Err(PlanError::InvalidPlan(format!(
                    "unit {uid} device count {} != parallel total_group_size {}",
                    binding.devices.len(),
                    binding.parallel.total_group_size()
                )));
            }
        }
        Ok(())
    }

    /// Return the primary (rank-0) device bound to `uid`.
    #[inline]
    pub fn primary_device(&self, uid: UnitId) -> DeviceId {
        self.unit_bindings[uid as usize].devices[0]
    }
}

/// Region within the single unified lifetime-scoped GPU memory pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PoolRegion {
    LowPersistent,
    HighLongLivedActivation,
    ScopedDynamicHole,
}

/// Compile-time byte offset assignment within the unified GPU memory pool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryOffset {
    pub label: String,
    pub device: DeviceId,
    pub offset_bytes: u64,
    pub size_bytes: u64,
    pub birth_op: u32,
    pub death_op: u32,
    pub region: PoolRegion,
}

/// Five-component peak memory breakdown on a single GPU.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBreakdown {
    pub static_state_bytes: u64,
    pub activation_bytes: u64,
    pub grad_bytes: u64,
    pub comm_buffer_bytes: u64,
    pub scoped_dynamic_workspace_bytes: u64,
}

impl MemoryBreakdown {
    /// Total instantaneous peak memory in bytes across all five components.
    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.static_state_bytes
            .saturating_add(self.activation_bytes)
            .saturating_add(self.grad_bytes)
            .saturating_add(self.comm_buffer_bytes)
            .saturating_add(self.scoped_dynamic_workspace_bytes)
    }
}

/// Execution engine class on a physical device or link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EngineKind {
    Compute,
    P2pForwardChannel,
    P2pBackwardChannel,
    Collective,
    HostD2h,
    HostH2d,
    CpuCompute,
}

/// Automatically derived inter-unit communication or memory-movement primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CommKind {
    P2pSendRecv,
    AllGather,
    ReduceScatter,
    AllReduce,
    AllToAll,
    Redistribute,
    HostD2h,
    HostH2d,
    PeerOffloadSend,
    PeerOffloadReload,
}

/// Lowered operation emitted into a verified execution timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpKind {
    ExecUnit {
        unit_id: UnitId,
        microbatch: u32,
        is_recompute: bool,
    },
    Comm {
        kind: CommKind,
        alg: CollectiveAlgorithm,
        value_id: Option<ValueId>,
        state_id: Option<StateId>,
        src_devices: Vec<DeviceId>,
        dst_devices: Vec<DeviceId>,
        nbytes: u64,
    },
    GlobalSyncBarrier {
        label: String,
    },
}

/// One scheduled operation interval in a compiled timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduledOp {
    pub op_id: u32,
    pub kind: OpKind,
    pub devices: Vec<DeviceId>,
    pub engine: EngineKind,
    pub start_us: f64,
    pub end_us: f64,
    pub deps: Vec<u32>,
}

/// Primary bottleneck classification returned by the flow evaluator to guide ALNS moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BottleneckKind {
    ComputeImbalance,
    LinkCongestion,
    CommunicationExposed,
    MemoryExceeded,
    BubbleStraggler,
}

/// Structured discrete bottleneck diagnostic guiding cross-dimensional move operators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BottleneckReport {
    pub kind: BottleneckKind,
    pub critical_device: DeviceId,
    pub lightest_device: DeviceId,
    pub critical_unit_ids: Vec<UnitId>,
    pub congested_link_ids: Vec<crate::ir::LinkId>,
    pub memory_peak_device: DeviceId,
    pub memory_peak_bytes: u64,
    pub memory_limit_bytes: u64,
    pub exposed_comm_us: f64,
    pub compute_imbalance_ratio: f64,
    pub bubble_fraction: f64,
}

/// Full Tier-1 / Tier-2 stochastic evaluation summary for a `PlanState`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub feasible: bool,
    pub deterministic_step_us: f64,
    pub expected_step_us: f64,
    pub std_step_us: f64,
    pub p95_step_us: f64,
    pub cvar95_step_us: f64,
    pub objective_us: f64,
    pub per_device_peak_bytes: Vec<u64>,
    pub per_device_peak_breakdown: Vec<MemoryBreakdown>,
    pub per_device_compute_us: Vec<f64>,
    pub per_device_comm_us: Vec<f64>,
    pub bottleneck: BottleneckReport,
}

/// Immutable compiled execution plan artifact ready for native code generation and caching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledPlan {
    pub fingerprint: String,
    pub plan: PlanState,
    pub metrics: EvalMetrics,
    pub timeline: Vec<ScheduledOp>,
    pub memory_offsets: Vec<MemoryOffset>,
    pub unified_pool_bytes_per_device: Vec<u64>,
}
