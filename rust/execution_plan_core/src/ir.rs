// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Core immutable intermediate representation (IR) for distributed training execution planning.
//!
//! Level-1 lowering produces a communication-free finite DAG (`TaskGraph`) composed solely of
//! atomic `ExecUnit`s and typed `Value`s, annotated with empirical `ProfileSpec` distributions
//! (full sample records for Monte-Carlo simulation plus summary statistics for fast search).
//! Level-2 planning assigns device placement, persistent state residency, value lifecycles,
//! and multi-engine timing without mutating the `TaskGraph`.

use serde::{Deserialize, Serialize};
use std::fmt;

pub type UnitId = u32;
pub type ValueId = u32;
pub type StateId = u32;
pub type ArchetypeId = u32;
pub type DeviceId = u32;

/// Explicit error type for IR validation, verification, and optimization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanError {
    InvalidGraph(String),
    InvalidHardware(String),
    InvalidPlan(String),
    DeadlockDetected(String),
    MemoryExceeded {
        device: DeviceId,
        peak_bytes: u64,
        limit_bytes: u64,
    },
    BoundaryStateViolation(String),
    NoFeasiblePlan(String),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::InvalidGraph(msg) => write!(f, "invalid task graph: {msg}"),
            PlanError::InvalidHardware(msg) => write!(f, "invalid hardware profile: {msg}"),
            PlanError::InvalidPlan(msg) => write!(f, "invalid schedule plan: {msg}"),
            PlanError::DeadlockDetected(msg) => write!(f, "deadlock detected: {msg}"),
            PlanError::MemoryExceeded {
                device,
                peak_bytes,
                limit_bytes,
            } => write!(
                f,
                "memory limit exceeded on device {device}: peak {peak_bytes} B > limit {limit_bytes} B"
            ),
            PlanError::BoundaryStateViolation(msg) => {
                write!(f, "boundary state conservation violation: {msg}")
            }
            PlanError::NoFeasiblePlan(msg) => write!(f, "no feasible execution plan: {msg}"),
        }
    }
}

impl std::error::Error for PlanError {}

/// Physical execution and storage device category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceKind {
    Gpu,
    Cpu,
}

/// Physical interconnect domain requirement for multi-device gang ExecUnits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InterconnectDomain {
    Any,
    SameNodeNvlink,
    SameRdmaFabric,
}

/// Device arity and topology requirement for an ExecUnit.
///
/// Single-device units have `size == 1`. Fused compute-communication units (such as
/// AsyncTP or FLUX kernels) have `size > 1` and execute as gang-synchronized atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshSpec {
    pub size: u32,
    pub domain: InterconnectDomain,
}

impl Default for MeshSpec {
    fn default() -> Self {
        Self {
            size: 1,
            domain: InterconnectDomain::Any,
        }
    }
}

/// Semantic role of an atomic ExecUnit in the finite training DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecUnitKind {
    Forward,
    BackwardInput,
    BackwardWeight,
    BackwardCombined,
    Reduce,
    OptimizerStep,
    FusedGang,
}

/// Semantic category of a data Value flowing between ExecUnit ports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ValueKind {
    /// Persistent parameter or optimizer state subject to step-boundary conservation.
    State,
    /// Step-local activation, input, or gradient freely movable/recomputable.
    Transient,
    /// Autograd saved context produced by Forward and consumed by its local Backward.
    /// May be offloaded to host CPU or peer GPU HBM while idle, but direct non-recomputed
    /// consumption requires co-location of the Forward and Backward ExecUnits.
    AutogradCtx,
}

/// Five-component memory accounting per ExecUnit archetype or device snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBreakdown {
    pub param_bytes: u64,
    pub grad_bytes: u64,
    pub opt_bytes: u64,
    pub activation_bytes: u64,
    /// Temporary workspace and communication bucket overhead (M_temp).
    pub temp_workspace_bytes: u64,
}

impl MemoryBreakdown {
    #[inline]
    pub fn total(&self) -> u64 {
        self.param_bytes
            .saturating_add(self.grad_bytes)
            .saturating_add(self.opt_bytes)
            .saturating_add(self.activation_bytes)
            .saturating_add(self.temp_workspace_bytes)
    }
}

/// Empirical latency distribution with both full samples (Tier-2 Monte-Carlo)
/// and summary statistics (Tier-1 deterministic/heuristic search).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributionSpec {
    pub center_us: f64,
    pub std_us: f64,
    pub p90_us: f64,
    /// Full empirical microsecond samples for stochastic discrete-event simulation.
    pub samples_us: Vec<f64>,
}

impl DistributionSpec {
    pub fn from_samples(mut samples_us: Vec<f64>) -> Result<Self, PlanError> {
        if samples_us.is_empty() {
            return Err(PlanError::InvalidGraph(
                "DistributionSpec requires at least one empirical sample".to_string(),
            ));
        }
        for &v in &samples_us {
            if !v.is_finite() || v < 0.0 {
                return Err(PlanError::InvalidGraph(format!(
                    "DistributionSpec sample must be finite and non-negative, got {v}"
                )));
            }
        }
        samples_us.sort_by(|a, b| a.total_cmp(b));
        let n = samples_us.len() as f64;
        let mean = samples_us.iter().sum::<f64>() / n;
        let var = samples_us
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum::<f64>()
            / n;
        let mid = samples_us.len() / 2;
        let median = if samples_us.len() % 2 == 1 {
            samples_us[mid]
        } else {
            0.5 * (samples_us[mid - 1] + samples_us[mid])
        };
        let p90_idx = (((samples_us.len() as f64) * 0.90).ceil() as usize)
            .saturating_sub(1)
            .min(samples_us.len() - 1);
        let p90_us = samples_us[p90_idx];
        Ok(Self {
            center_us: median,
            std_us: var.sqrt(),
            p90_us,
            samples_us,
        })
    }

    #[inline]
    pub fn sample_at(&self, draw_idx: usize) -> f64 {
        if self.samples_us.is_empty() {
            self.center_us
        } else {
            self.samples_us[draw_idx % self.samples_us.len()]
        }
    }
}

/// Hardware performance and memory profile attached to an ExecUnit archetype.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecUnitProfile {
    pub archetype_id: ArchetypeId,
    pub name: String,
    pub gpu_latency: DistributionSpec,
    /// Optional host CPU execution latency (e.g., for OptimizerStep under ZeRO-Offload).
    pub cpu_latency: Option<DistributionSpec>,
    pub workspace_bytes: u64,
    /// High-quantile (p99) workspace spike for stochastic workloads such as dropless MoE.
    pub workspace_p99_bytes: u64,
    pub saved_ctx_bytes: u64,
    pub flops: u64,
}

/// One atomic executable computation unit in the Level-1 TaskGraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecUnit {
    pub id: UnitId,
    pub archetype_id: ArchetypeId,
    pub kind: ExecUnitKind,
    pub mesh: MeshSpec,
    pub microbatch: u32,
    pub layer_id: u32,
    pub loop_iter: u32,
    /// Physical parameter state group aliased by this unit (shared across loop iterations).
    pub state_id: Option<StateId>,
    /// Paired Forward unit ID for BackwardInput / BackwardWeight / BackwardCombined.
    pub paired_forward: Option<UnitId>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub allow_cpu: bool,
}

/// One typed data value flowing between ExecUnits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Value {
    pub id: ValueId,
    pub kind: ValueKind,
    pub nbytes: u64,
    /// High-quantile byte size for variable-size activations (defaults to `nbytes`).
    pub p99_nbytes: u64,
    pub reducible: bool,
    pub producer: Option<UnitId>,
    pub consumers: Vec<UnitId>,
    pub state_id: Option<StateId>,
}

/// Persistent parameter + optimizer state group aliased by one or more ExecUnits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateSpec {
    pub id: StateId,
    pub name: String,
    pub param_bytes: u64,
    pub grad_bytes: u64,
    pub opt_bytes: u64,
    pub can_shard_fsdp: bool,
    pub can_offload_cpu: bool,
}

/// Hardware device descriptor (GPU HBM or Host CPU DRAM).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceSpec {
    pub id: DeviceId,
    pub kind: DeviceKind,
    pub node_id: u32,
    pub numa_domain: u32,
    pub mem_capacity_bytes: u64,
    /// Allocator fragmentation headroom ratio (e.g., 0.08 reserves 8% for CUDA allocator).
    pub fragmentation_margin: f64,
    pub num_sms: u32,
}

impl DeviceSpec {
    #[inline]
    pub fn usable_mem_bytes(&self) -> u64 {
        let ratio = (1.0 - self.fragmentation_margin).clamp(0.1, 1.0);
        ((self.mem_capacity_bytes as f64) * ratio) as u64
    }
}

/// Empirical alpha-beta latency model plus sample dispersion for an interconnect tier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkProfile {
    pub latency_us: f64,
    pub bandwidth_gb_s: f64,
    pub jitter_cv: f64,
    /// SMs consumed by this transport (0 for Copy-Engine/PCIe DMA; 8-32 for NCCL collectives).
    pub sm_footprint: u32,
    /// Calibrated scaling multiplier (initialized to 1.0, updated by Tier-3 residual calibrator).
    pub scale_factor: f64,
}

impl LinkProfile {
    #[inline]
    pub fn transfer_us(&self, nbytes: u64) -> f64 {
        if nbytes == 0 {
            return 0.0;
        }
        let bw_bytes_per_us = self.bandwidth_gb_s * 1e3; // 1 GB/s = 1e9 B/s = 1e3 B/us
        let raw = self.latency_us + (nbytes as f64) / bw_bytes_per_us.max(1e-6);
        raw * self.scale_factor
    }
}

/// Pairwise concurrent engine contention multipliers (1.0 = no interference).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentionMatrix {
    pub compute_scale: f64,
    pub sm_with_nvlink_ce: f64,
    pub sm_with_nccl: f64,
    pub sm_with_rdma: f64,
    pub sm_with_pcie: f64,
    pub pcie_multi_gpu_contention: f64,
    pub nvlink_bidirectional_factor: f64,
}

impl Default for ContentionMatrix {
    fn default() -> Self {
        Self {
            compute_scale: 1.0,
            sm_with_nvlink_ce: 1.02,
            sm_with_nccl: 1.12,
            sm_with_rdma: 1.04,
            sm_with_pcie: 1.03,
            pcie_multi_gpu_contention: 1.35,
            nvlink_bidirectional_factor: 1.05,
        }
    }
}

/// Cluster hardware topology, communication curves, and empirical contention profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub devices: Vec<DeviceSpec>,
    pub nvlink_p2p: LinkProfile,
    pub nvlink_collective: LinkProfile,
    pub rdma_p2p: LinkProfile,
    pub rdma_collective: LinkProfile,
    pub pcie_d2h: LinkProfile,
    pub pcie_h2d: LinkProfile,
    pub contention: ContentionMatrix,
    /// Temporary communication bucket reserve (e.g., 256 MiB ring AllReduce bucket).
    pub comm_bucket_bytes: u64,
    /// Whether the target runtime implements NVLink peer GPU activation offloading.
    #[serde(default)]
    pub allow_peer_offload: bool,
    /// Whether the target runtime implements CPU parameter/optimizer state offloading.
    #[serde(default)]
    pub allow_cpu_state_offload: bool,
}

impl HardwareProfile {
    pub fn validate(&self) -> Result<(), PlanError> {
        if self.devices.is_empty() {
            return Err(PlanError::InvalidHardware(
                "HardwareProfile must contain at least one device".to_string(),
            ));
        }
        for (idx, dev) in self.devices.iter().enumerate() {
            if dev.id as usize != idx {
                return Err(PlanError::InvalidHardware(format!(
                    "device id {} does not match dense index {idx}",
                    dev.id
                )));
            }
            if dev.mem_capacity_bytes == 0 {
                return Err(PlanError::InvalidHardware(format!(
                    "device {idx} has zero memory capacity"
                )));
            }
        }
        Ok(())
    }

    pub fn gpu_devices(&self) -> Vec<DeviceId> {
        self.devices
            .iter()
            .filter(|d| d.kind == DeviceKind::Gpu)
            .map(|d| d.id)
            .collect()
    }

    pub fn host_cpu_for_node(&self, node_id: u32) -> Option<DeviceId> {
        self.devices
            .iter()
            .find(|d| d.kind == DeviceKind::Cpu && d.node_id == node_id)
            .map(|d| d.id)
    }

    #[inline]
    pub fn same_node(&self, a: DeviceId, b: DeviceId) -> bool {
        self.devices[a as usize].node_id == self.devices[b as usize].node_id
    }

    #[inline]
    pub fn p2p_link(&self, src: DeviceId, dst: DeviceId) -> &LinkProfile {
        let s = &self.devices[src as usize];
        let d = &self.devices[dst as usize];
        match (s.kind, d.kind) {
            (DeviceKind::Gpu, DeviceKind::Cpu) => &self.pcie_d2h,
            (DeviceKind::Cpu, DeviceKind::Gpu) => &self.pcie_h2d,
            (DeviceKind::Gpu, DeviceKind::Gpu) if s.node_id == d.node_id => &self.nvlink_p2p,
            _ => &self.rdma_p2p,
        }
    }

    #[inline]
    pub fn collective_link(&self, devices: &[DeviceId]) -> &LinkProfile {
        if devices.is_empty() {
            return &self.nvlink_collective;
        }
        let first_node = self.devices[devices[0] as usize].node_id;
        let all_same_node = devices
            .iter()
            .all(|&d| self.devices[d as usize].node_id == first_node);
        if all_same_node {
            &self.nvlink_collective
        } else {
            &self.rdma_collective
        }
    }
}

/// Communication-free finite DAG produced by Level-1 lowering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskGraph {
    pub units: Vec<ExecUnit>,
    pub values: Vec<Value>,
    pub states: Vec<StateSpec>,
    pub profiles: Vec<ExecUnitProfile>,
    pub num_microbatches: u32,
    pub num_layers: u32,
    /// Outer homogeneous SPMD DP symmetry folding factor (1 = fully unrolled).
    pub replica_factor: u32,
}

impl TaskGraph {
    pub fn validate(&self) -> Result<(), PlanError> {
        if self.units.is_empty() {
            return Err(PlanError::InvalidGraph(
                "TaskGraph must contain at least one ExecUnit".to_string(),
            ));
        }
        if self.replica_factor == 0 {
            return Err(PlanError::InvalidGraph(
                "replica_factor must be >= 1".to_string(),
            ));
        }
        for (idx, u) in self.units.iter().enumerate() {
            if u.id as usize != idx {
                return Err(PlanError::InvalidGraph(format!(
                    "ExecUnit id {} does not match dense index {idx}",
                    u.id
                )));
            }
            if (u.archetype_id as usize) >= self.profiles.len() {
                return Err(PlanError::InvalidGraph(format!(
                    "ExecUnit {idx} references out-of-range archetype {}",
                    u.archetype_id
                )));
            }
            if u.mesh.size == 0 {
                return Err(PlanError::InvalidGraph(format!(
                    "ExecUnit {idx} has zero mesh size"
                )));
            }
            if let Some(sid) = u.state_id {
                if (sid as usize) >= self.states.len() {
                    return Err(PlanError::InvalidGraph(format!(
                        "ExecUnit {idx} references invalid state {sid}"
                    )));
                }
            }
            for &vid in &u.inputs {
                if (vid as usize) >= self.values.len() {
                    return Err(PlanError::InvalidGraph(format!(
                        "ExecUnit {idx} input references invalid value {vid}"
                    )));
                }
            }
            for &vid in &u.outputs {
                if (vid as usize) >= self.values.len() {
                    return Err(PlanError::InvalidGraph(format!(
                        "ExecUnit {idx} output references invalid value {vid}"
                    )));
                }
            }
        }
        for (idx, v) in self.values.iter().enumerate() {
            if v.id as usize != idx {
                return Err(PlanError::InvalidGraph(format!(
                    "Value id {} does not match dense index {idx}",
                    v.id
                )));
            }
            if let Some(prod) = v.producer {
                if (prod as usize) >= self.units.len() {
                    return Err(PlanError::InvalidGraph(format!(
                        "Value {idx} producer {prod} is out of range"
                    )));
                }
            }
        }
        // Check DAG acyclicity via Kahn's algorithm.
        let n = self.units.len();
        let mut indeg = vec![0u32; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for v in &self.values {
            if let Some(p) = v.producer {
                for &c in &v.consumers {
                    if p != c {
                        adj[p as usize].push(c as usize);
                        indeg[c as usize] += 1;
                    }
                }
            }
        }
        let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut visited = 0usize;
        while let Some(u) = queue.pop() {
            visited += 1;
            for &nxt in &adj[u] {
                indeg[nxt] -= 1;
                if indeg[nxt] == 0 {
                    queue.push(nxt);
                }
            }
        }
        if visited != n {
            return Err(PlanError::InvalidGraph(format!(
                "TaskGraph contains a cycle: visited {visited}/{n} units"
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn unit_profile(&self, uid: UnitId) -> &ExecUnitProfile {
        let arch = self.units[uid as usize].archetype_id as usize;
        &self.profiles[arch]
    }
}
