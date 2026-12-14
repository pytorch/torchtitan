// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Level-2 execution plan state representation and compiled artifact schema.
//!
//! A `PlanState` assigns four compact decision tables over an immutable `TaskGraph`:
//! 1. `unit_devices`: physical device binding for each ExecUnit (length = `mesh.size`).
//! 2. `state_homes`: persistent residency and sharding/replication layout for each StateSpec.
//! 3. `value_policies`: lifecycle decision (Keep, Recompute, HostOffload, PeerOffload) per Value.
//! 4. `unit_priority`: scheduling priority key (plus microbatch admission cap) that deterministically
//!    drives multi-engine dispatch, B_w deferral, and overlap without mutating the TaskGraph.

use crate::ir::{DeviceId, MemoryBreakdown, StateId, TaskGraph, UnitId, ValueId};
use serde::{Deserialize, Serialize};

/// Persistent storage layout of a parameter + optimizer StateSpec across step boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateLayout {
    /// Complete parameters and optimizer state reside on a single GPU.
    SingleResident,
    /// Parameters, gradients, and optimizer state are sharded across `devices` (FSDP2 / ZeRO-3).
    ShardedFsdp,
    /// Complete parameters are replicated across `devices` with gradient AllReduce (DDP / partial loop replication).
    ReplicatedDdp,
    /// Optimizer state and master weights reside on host CPU (ZeRO-Offload / SuperOffload).
    CpuOffload,
}

/// Home residency assignment for one persistent StateSpec.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateHome {
    pub state_id: StateId,
    pub layout: StateLayout,
    pub devices: Vec<DeviceId>,
}

/// Lifecycle policy for a step-local Value (Transient or AutogradCtx).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ValuePolicy {
    /// Retain in producer GPU HBM until all consumers complete.
    Keep,
    /// Discard after production and recompute producer ExecUnit before backward consumption.
    Recompute,
    /// Offload to node-local pinned host CPU DRAM via PCIe and reload before consumption.
    HostOffload { host_device: DeviceId },
    /// Offload to a peer GPU's surplus HBM via NVLink Copy-Engine and reload before consumption.
    PeerOffload { peer_device: DeviceId },
}

/// Hardware execution engine category on each device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EngineKind {
    Compute,
    NvlinkCe,
    Nccl,
    Rdma,
    PcieD2h,
    PcieH2d,
    CpuCompute,
}

/// Automatically derived communication or data-movement operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommKind {
    P2pSendRecv,
    AllGather,
    ReduceScatter,
    AllReduce,
    HostD2h,
    HostH2d,
    PeerOffloadSend,
    PeerOffloadReload,
}

/// Lowered execution operation emitted in a compiled schedule timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum OpKind {
    ExecUnit {
        unit_id: UnitId,
        is_recompute: bool,
    },
    Comm {
        kind: CommKind,
        value_id: Option<ValueId>,
        state_id: Option<StateId>,
        src_devices: Vec<DeviceId>,
        dst_devices: Vec<DeviceId>,
        nbytes: u64,
    },
}

/// One scheduled operation interval on a concrete `(device, engine)` timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledOp {
    pub op_id: u32,
    pub kind: OpKind,
    pub devices: Vec<DeviceId>,
    pub engine: EngineKind,
    pub start_us: f64,
    pub end_us: f64,
    pub deps: Vec<u32>,
}

/// Compact, cheaply cloneable Level-2 optimization state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanState {
    pub seed_name: String,
    /// Dense array indexed by UnitId -> bound device list (len == unit.mesh.size).
    pub unit_devices: Vec<Vec<DeviceId>>,
    /// Dense array indexed by StateId -> persistent StateHome.
    pub state_homes: Vec<StateHome>,
    /// Dense array indexed by ValueId -> lifecycle policy.
    pub value_policies: Vec<ValuePolicy>,
    /// Dense array indexed by UnitId -> dispatch priority (higher executes earlier when ready).
    pub unit_priority: Vec<i32>,
    /// Maximum simultaneously active microbatches admitted at entry units (0 = unbounded).
    pub max_active_microbatches: u32,
    /// Defer BackwardWeight (B_w) units whenever a critical Forward/BackwardInput unit is ready.
    pub defer_backward_weight: bool,
}

impl PlanState {
    /// Validate dense table lengths and basic structural invariants.
    pub fn validate_shape(&self, graph: &TaskGraph) -> Result<(), crate::ir::PlanError> {
        if self.unit_devices.len() != graph.units.len() {
            return Err(crate::ir::PlanError::InvalidPlan(format!(
                "unit_devices length {} != num_units {}",
                self.unit_devices.len(),
                graph.units.len()
            )));
        }
        if self.state_homes.len() != graph.states.len() {
            return Err(crate::ir::PlanError::InvalidPlan(format!(
                "state_homes length {} != num_states {}",
                self.state_homes.len(),
                graph.states.len()
            )));
        }
        if self.value_policies.len() != graph.values.len() {
            return Err(crate::ir::PlanError::InvalidPlan(format!(
                "value_policies length {} != num_values {}",
                self.value_policies.len(),
                graph.values.len()
            )));
        }
        if self.unit_priority.len() != graph.units.len() {
            return Err(crate::ir::PlanError::InvalidPlan(format!(
                "unit_priority length {} != num_units {}",
                self.unit_priority.len(),
                graph.units.len()
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn primary_device(&self, uid: UnitId) -> DeviceId {
        self.unit_devices[uid as usize][0]
    }
}

/// Primary bottleneck diagnosis produced by the Evaluator to guide Aceso-style targeted moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BottleneckKind {
    ComputeImbalance,
    CommunicationExposed,
    MemoryExceeded,
    BubbleStraggler,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BottleneckReport {
    pub kind: BottleneckKind,
    pub critical_device: DeviceId,
    pub lightest_device: DeviceId,
    pub critical_unit_ids: Vec<UnitId>,
    pub memory_peak_device: DeviceId,
    pub memory_peak_bytes: u64,
    pub memory_limit_bytes: u64,
    pub exposed_comm_us: f64,
    pub compute_imbalance_ratio: f64,
    pub bubble_fraction: f64,
}

/// Full Tier-1 / Tier-2 evaluation summary for a PlanState.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub feasible: bool,
    pub deterministic_step_us: f64,
    pub expected_step_us: f64,
    pub p90_step_us: f64,
    pub cvar90_step_us: f64,
    pub per_device_peak_bytes: Vec<u64>,
    pub per_device_p99_peak_bytes: Vec<u64>,
    pub per_device_peak_breakdown: Vec<MemoryBreakdown>,
    pub per_device_compute_us: Vec<f64>,
    pub per_device_comm_us: Vec<f64>,
    pub bottleneck: BottleneckReport,
}

/// Immutable compiled artifact serialized to disk and executed by the runtime.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledExecutionPlan {
    pub fingerprint: String,
    pub plan: PlanState,
    pub metrics: EvalMetrics,
    pub timeline: Vec<ScheduledOp>,
}
