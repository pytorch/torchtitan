// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Single-source-of-truth Protobuf codec bridging Rust IR structs and wire messages.
//!
//! # Purpose and Design Rationale
//! Exposes the `prost`-generated Protobuf structs compiled directly from
//! `torchtitan/distributed/execution_plan/schema/execution_plan.proto` alongside the raw
//! compiled `FileDescriptorSet` bytes (`proto_descriptor_bytes()`), enabling Python to load
//! identical native `google.protobuf` message definitions at runtime without checked-in
//! generated files or schema drift.
//!
//! All conversions between domain IR types and `pb::*` types are implemented via lossless
//! `From` and `TryFrom` traits with explicit `PlanError` reporting on malformed wire inputs.
//!
//! # Public API Overview
//! - [`pb`]: Generated `prost` Protobuf message and enum definitions for `execution_plan.v3`.
//! - [`proto_descriptor_bytes`]: Returns the embedded `FileDescriptorSet` binary blob.
//! - [`encode_pb`] / [`decode_pb`]: Generic binary Protobuf wire encoder and decoder helpers.
//! - [`encode_task_graph_pb`] / [`decode_task_graph_pb`]: Validated `TaskGraph` wire codec.
//! - [`encode_topology_pb`] / [`decode_topology_pb`]: Validated `ClusterTopology` wire codec.
//! - [`encode_oracle_pb`] / [`decode_oracle_pb`]: `OracleTable` wire codec.
//! - [`encode_plan_pb`] / [`decode_plan_pb`]: `PlanState` wire codec.
//! - [`encode_search_options_pb`] / [`decode_search_options_pb`]: `SearchOptions` wire codec.
//! - [`encode_compiled_plan_pb`] / [`decode_compiled_plan_pb`]: `CompiledPlan` wire codec.
//! - [`encode_optimization_result_pb`] / [`decode_optimization_result_pb`]: `OptimizationResult` wire codec.
//! - [`encode_tier1_outcome_pb`]: `Tier1Outcome` wire encoder.
//! - [`encode_missing_probes_pb`]: `CollectMissingProbesResponse` wire encoder.
//! - [`decode_calibration_samples_pb`] / [`encode_calibrate_response_pb`]: Calibration wire codecs.
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::topology::ClusterTopology;
//! use execution_plan_core::proto_codec::{decode_topology_pb, encode_topology_pb};
//!
//! let topo = ClusterTopology::single_node_nvswitch(4, 80 * (1u64 << 30));
//! let wire = encode_topology_pb(&topo);
//! let decoded = decode_topology_pb(&wire).unwrap();
//! assert_eq!(topo, decoded);
//! ```

use crate::engine::calibrate::{CalibrationSample, CalibrationSummary};
use crate::engine::{OptimizationResult, SearchOptions};
use crate::eval::Tier1Outcome;
use crate::ir::plan::{
    BlockCompileMode, BlockParallelSpec, BottleneckKind, BottleneckReport, CommKind, CompiledPlan,
    CudaGraphSegment, DataLayout, EdgeLayoutSpec, EngineKind, EvalMetrics, MemoryBreakdown,
    MemoryOffset, OpKind, PlanState, PoolRegion, ScheduleSpec, ScheduledOp, SlackInsertionPolicy,
    StateResidency, UnitBinding, ValueLifecycle,
};
use crate::ir::probe::{
    EmpiricalDistribution, JointStepSnapshot, OffsetBucket, OracleTable, ProbeKey, ProbeRecord,
    ProbeStatus, TransferDirection,
};
use crate::ir::topology::{
    ClusterTopology, CollectiveAlgorithm, FabricLink, TopologyDomain, TopologyNode,
    TopologyNodeKind,
};
use crate::ir::{
    ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PlanError, PrecisionSpec, StateSpec,
    TaskGraph, ValueKind, ValueSpec, WaveTemplate,
};
use prost::Message;
use std::collections::BTreeMap;

/// Generated `prost` wire types compiled from `execution_plan.proto`.
pub mod pb {
    include!(concat!(env!("OUT_DIR"), "/execution_plan.v3.rs"));
}

/// Embedded compiled `FileDescriptorSet` bytes for `execution_plan.proto`.
pub fn proto_descriptor_bytes() -> &'static [u8] {
    include_bytes!(concat!(env!("OUT_DIR"), "/descriptor.bin"))
}

/// Encode any `prost::Message` to binary Protobuf wire bytes.
pub fn encode_pb<M: Message>(msg: &M) -> Vec<u8> {
    msg.encode_to_vec()
}

/// Decode any `prost::Message` from binary Protobuf wire bytes.
pub fn decode_pb<M: Message + Default>(bytes: &[u8]) -> Result<M, PlanError> {
    M::decode(bytes).map_err(|e| PlanError::InvalidPlan(format!("protobuf decode error: {e}")))
}

fn require_field<T>(opt: Option<T>, field_name: &str) -> Result<T, PlanError> {
    opt.ok_or_else(|| {
        PlanError::InvalidPlan(format!("missing required protobuf field `{field_name}`"))
    })
}

// ============================================================================
// Level-0 TaskGraph Conversions
// ============================================================================

impl From<ExecUnitKind> for pb::ExecUnitKind {
    fn from(v: ExecUnitKind) -> Self {
        match v {
            ExecUnitKind::Forward => Self::Forward,
            ExecUnitKind::BackwardInput => Self::BackwardInput,
            ExecUnitKind::BackwardWeight => Self::BackwardWeight,
            ExecUnitKind::BackwardCombined => Self::BackwardCombined,
            ExecUnitKind::Glue => Self::Glue,
            ExecUnitKind::Reduce => Self::Reduce,
            ExecUnitKind::OptimizerStep => Self::OptimizerStep,
        }
    }
}

impl From<pb::ExecUnitKind> for ExecUnitKind {
    fn from(v: pb::ExecUnitKind) -> Self {
        match v {
            pb::ExecUnitKind::Forward => Self::Forward,
            pb::ExecUnitKind::BackwardInput => Self::BackwardInput,
            pb::ExecUnitKind::BackwardWeight => Self::BackwardWeight,
            pb::ExecUnitKind::BackwardCombined => Self::BackwardCombined,
            pb::ExecUnitKind::Glue => Self::Glue,
            pb::ExecUnitKind::Reduce => Self::Reduce,
            pb::ExecUnitKind::OptimizerStep => Self::OptimizerStep,
        }
    }
}

fn parse_exec_unit_kind(raw: i32) -> Result<ExecUnitKind, PlanError> {
    pb::ExecUnitKind::try_from(raw)
        .map(ExecUnitKind::from)
        .map_err(|_| PlanError::InvalidGraph(format!("unknown ExecUnitKind enum value {raw}")))
}

impl From<ValueKind> for pb::ValueKind {
    fn from(v: ValueKind) -> Self {
        match v {
            ValueKind::Transient => Self::Transient,
            ValueKind::AutogradCtx => Self::AutogradCtx,
            ValueKind::AuxInput => Self::AuxInput,
            ValueKind::Grad => Self::Grad,
            ValueKind::PersistentState => Self::PersistentState,
        }
    }
}

impl From<pb::ValueKind> for ValueKind {
    fn from(v: pb::ValueKind) -> Self {
        match v {
            pb::ValueKind::Transient => Self::Transient,
            pb::ValueKind::AutogradCtx => Self::AutogradCtx,
            pb::ValueKind::AuxInput => Self::AuxInput,
            pb::ValueKind::Grad => Self::Grad,
            pb::ValueKind::PersistentState => Self::PersistentState,
        }
    }
}

fn parse_value_kind(raw: i32) -> Result<ValueKind, PlanError> {
    pb::ValueKind::try_from(raw)
        .map(ValueKind::from)
        .map_err(|_| PlanError::InvalidGraph(format!("unknown ValueKind enum value {raw}")))
}

impl From<NumericEquivLevel> for pb::NumericEquivLevel {
    fn from(v: NumericEquivLevel) -> Self {
        match v {
            NumericEquivLevel::StrictLossless => Self::StrictLossless,
            NumericEquivLevel::ReassocEquiv => Self::ReassocEquiv,
            NumericEquivLevel::ExplicitLowPrecision => Self::ExplicitLowPrecision,
        }
    }
}

impl From<pb::NumericEquivLevel> for NumericEquivLevel {
    fn from(v: pb::NumericEquivLevel) -> Self {
        match v {
            pb::NumericEquivLevel::StrictLossless => Self::StrictLossless,
            pb::NumericEquivLevel::ReassocEquiv => Self::ReassocEquiv,
            pb::NumericEquivLevel::ExplicitLowPrecision => Self::ExplicitLowPrecision,
        }
    }
}

fn parse_numeric_equiv(raw: i32) -> Result<NumericEquivLevel, PlanError> {
    pb::NumericEquivLevel::try_from(raw)
        .map(NumericEquivLevel::from)
        .map_err(|_| PlanError::InvalidGraph(format!("unknown NumericEquivLevel enum value {raw}")))
}

impl From<&PrecisionSpec> for pb::PrecisionSpec {
    fn from(v: &PrecisionSpec) -> Self {
        Self {
            dtype_name: v.dtype_name.clone(),
            element_bytes: v.element_bytes,
            is_user_opt_in_low_precision: v.is_user_opt_in_low_precision,
        }
    }
}

impl From<pb::PrecisionSpec> for PrecisionSpec {
    fn from(v: pb::PrecisionSpec) -> Self {
        Self {
            dtype_name: v.dtype_name,
            element_bytes: v.element_bytes,
            is_user_opt_in_low_precision: v.is_user_opt_in_low_precision,
        }
    }
}

impl From<&WaveTemplate> for pb::WaveTemplate {
    fn from(v: &WaveTemplate) -> Self {
        Self {
            num_microbatches: v.num_microbatches,
            explicit_per_mb_limit: v.explicit_per_mb_limit,
            warmup_microbatches: v.warmup_microbatches,
            steady_period: v.steady_period,
            cooldown_microbatches: v.cooldown_microbatches,
        }
    }
}

impl From<pb::WaveTemplate> for WaveTemplate {
    fn from(v: pb::WaveTemplate) -> Self {
        Self {
            num_microbatches: v.num_microbatches,
            explicit_per_mb_limit: v.explicit_per_mb_limit,
            warmup_microbatches: v.warmup_microbatches,
            steady_period: v.steady_period,
            cooldown_microbatches: v.cooldown_microbatches,
        }
    }
}

impl From<&ExecUnit> for pb::ExecUnit {
    fn from(v: &ExecUnit) -> Self {
        Self {
            id: v.id,
            archetype_id: v.archetype_id,
            fqn: v.fqn.clone(),
            kind: pb::ExecUnitKind::from(v.kind) as i32,
            layer_id: v.layer_id,
            loop_iter: v.loop_iter,
            state_id: v.state_id,
            paired_forward: v.paired_forward,
            inputs: v.inputs.clone(),
            outputs: v.outputs.clone(),
            allow_cpu: v.allow_cpu,
            can_split_bw: v.can_split_bw,
            precision: Some(pb::PrecisionSpec::from(&v.precision)),
            non_exportable: v.non_exportable,
        }
    }
}

impl TryFrom<pb::ExecUnit> for ExecUnit {
    type Error = PlanError;

    fn try_from(v: pb::ExecUnit) -> Result<Self, Self::Error> {
        Ok(Self {
            id: v.id,
            archetype_id: v.archetype_id,
            fqn: v.fqn,
            kind: parse_exec_unit_kind(v.kind)?,
            layer_id: v.layer_id,
            loop_iter: v.loop_iter,
            state_id: v.state_id,
            paired_forward: v.paired_forward,
            inputs: v.inputs,
            outputs: v.outputs,
            allow_cpu: v.allow_cpu,
            can_split_bw: v.can_split_bw,
            precision: v
                .precision
                .map(PrecisionSpec::from)
                .unwrap_or_else(PrecisionSpec::bf16),
            non_exportable: v.non_exportable,
        })
    }
}

impl From<&ValueSpec> for pb::ValueSpec {
    fn from(v: &ValueSpec) -> Self {
        Self {
            id: v.id,
            name: v.name.clone(),
            kind: pb::ValueKind::from(v.kind) as i32,
            producer: v.producer,
            consumers: v.consumers.clone(),
            shape: v.shape.clone(),
            dtype_bytes: v.dtype_bytes,
            nbytes: v.nbytes,
            is_dynamic_shape: v.is_dynamic_shape,
            precision: Some(pb::PrecisionSpec::from(&v.precision)),
        }
    }
}

impl TryFrom<pb::ValueSpec> for ValueSpec {
    type Error = PlanError;

    fn try_from(v: pb::ValueSpec) -> Result<Self, Self::Error> {
        Ok(Self {
            id: v.id,
            name: v.name,
            kind: parse_value_kind(v.kind)?,
            producer: v.producer,
            consumers: v.consumers,
            shape: v.shape,
            dtype_bytes: v.dtype_bytes,
            nbytes: v.nbytes,
            is_dynamic_shape: v.is_dynamic_shape,
            precision: v
                .precision
                .map(PrecisionSpec::from)
                .unwrap_or_else(PrecisionSpec::bf16),
        })
    }
}

impl From<&StateSpec> for pb::StateSpec {
    fn from(v: &StateSpec) -> Self {
        Self {
            id: v.id,
            name: v.name.clone(),
            param_bytes: v.param_bytes,
            grad_bytes: v.grad_bytes,
            opt_bytes: v.opt_bytes,
            optimizer_kind: v.optimizer_kind.clone(),
            can_shard: v.can_shard,
            can_offload_cpu: v.can_offload_cpu,
            tied_unit_ids: v.tied_unit_ids.clone(),
            expert_param_bytes: v.expert_param_bytes,
        }
    }
}

impl From<pb::StateSpec> for StateSpec {
    fn from(v: pb::StateSpec) -> Self {
        Self {
            id: v.id,
            name: v.name,
            param_bytes: v.param_bytes,
            grad_bytes: v.grad_bytes,
            opt_bytes: v.opt_bytes,
            optimizer_kind: v.optimizer_kind,
            can_shard: v.can_shard,
            can_offload_cpu: v.can_offload_cpu,
            tied_unit_ids: v.tied_unit_ids,
            expert_param_bytes: v.expert_param_bytes,
        }
    }
}

impl From<&ArchetypeSpec> for pb::ArchetypeSpec {
    fn from(v: &ArchetypeSpec) -> Self {
        Self {
            id: v.id,
            name: v.name.clone(),
            is_moe: v.is_moe,
            num_experts: v.num_experts,
            top_k: v.top_k,
            remat_modes: v.remat_modes.clone(),
            precision: Some(pb::PrecisionSpec::from(&v.precision)),
        }
    }
}

impl From<pb::ArchetypeSpec> for ArchetypeSpec {
    fn from(v: pb::ArchetypeSpec) -> Self {
        Self {
            id: v.id,
            name: v.name,
            is_moe: v.is_moe,
            num_experts: v.num_experts,
            top_k: v.top_k,
            remat_modes: v.remat_modes,
            precision: v
                .precision
                .map(PrecisionSpec::from)
                .unwrap_or_else(PrecisionSpec::bf16),
        }
    }
}

impl From<&TaskGraph> for pb::TaskGraph {
    fn from(v: &TaskGraph) -> Self {
        Self {
            units: v.units.iter().map(pb::ExecUnit::from).collect(),
            values: v.values.iter().map(pb::ValueSpec::from).collect(),
            states: v.states.iter().map(pb::StateSpec::from).collect(),
            archetypes: v.archetypes.iter().map(pb::ArchetypeSpec::from).collect(),
            wave: Some(pb::WaveTemplate::from(&v.wave)),
            shape_bucket_key: v.shape_bucket_key.clone(),
            numeric_equiv: pb::NumericEquivLevel::from(v.numeric_equiv) as i32,
        }
    }
}

impl TryFrom<pb::TaskGraph> for TaskGraph {
    type Error = PlanError;

    fn try_from(v: pb::TaskGraph) -> Result<Self, Self::Error> {
        let units = v
            .units
            .into_iter()
            .map(ExecUnit::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let values = v
            .values
            .into_iter()
            .map(ValueSpec::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let states = v.states.into_iter().map(StateSpec::from).collect();
        let archetypes = v.archetypes.into_iter().map(ArchetypeSpec::from).collect();
        let wave = WaveTemplate::from(require_field(v.wave, "TaskGraph.wave")?);
        let numeric_equiv = parse_numeric_equiv(v.numeric_equiv)?;
        Ok(Self {
            units,
            values,
            states,
            archetypes,
            wave,
            shape_bucket_key: v.shape_bucket_key,
            numeric_equiv,
        })
    }
}

// ============================================================================
// Level-1 ClusterTopology Conversions
// ============================================================================

impl From<TopologyNodeKind> for pb::TopologyNodeKind {
    fn from(v: TopologyNodeKind) -> Self {
        match v {
            TopologyNodeKind::Gpu => Self::Gpu,
            TopologyNodeKind::HostCpu => Self::HostCpu,
            TopologyNodeKind::NvSwitch => Self::NvSwitch,
            TopologyNodeKind::PcieSwitch => Self::PcieSwitch,
            TopologyNodeKind::PcieRootComplex => Self::PcieRootComplex,
            TopologyNodeKind::CpuInterconnect => Self::CpuInterconnect,
            TopologyNodeKind::Nic => Self::Nic,
            TopologyNodeKind::LeafSwitch => Self::LeafSwitch,
            TopologyNodeKind::SpineSwitch => Self::SpineSwitch,
            TopologyNodeKind::TorusRouter => Self::TorusRouter,
        }
    }
}

impl From<pb::TopologyNodeKind> for TopologyNodeKind {
    fn from(v: pb::TopologyNodeKind) -> Self {
        match v {
            pb::TopologyNodeKind::Gpu => Self::Gpu,
            pb::TopologyNodeKind::HostCpu => Self::HostCpu,
            pb::TopologyNodeKind::NvSwitch => Self::NvSwitch,
            pb::TopologyNodeKind::PcieSwitch => Self::PcieSwitch,
            pb::TopologyNodeKind::PcieRootComplex => Self::PcieRootComplex,
            pb::TopologyNodeKind::CpuInterconnect => Self::CpuInterconnect,
            pb::TopologyNodeKind::Nic => Self::Nic,
            pb::TopologyNodeKind::LeafSwitch => Self::LeafSwitch,
            pb::TopologyNodeKind::SpineSwitch => Self::SpineSwitch,
            pb::TopologyNodeKind::TorusRouter => Self::TorusRouter,
        }
    }
}

fn parse_topology_node_kind(raw: i32) -> Result<TopologyNodeKind, PlanError> {
    pb::TopologyNodeKind::try_from(raw)
        .map(TopologyNodeKind::from)
        .map_err(|_| {
            PlanError::InvalidTopology(format!("unknown TopologyNodeKind enum value {raw}"))
        })
}

impl From<CollectiveAlgorithm> for pb::CollectiveAlgorithm {
    fn from(v: CollectiveAlgorithm) -> Self {
        match v {
            CollectiveAlgorithm::Auto => Self::Auto,
            CollectiveAlgorithm::Ring => Self::Ring,
            CollectiveAlgorithm::Tree => Self::Tree,
            CollectiveAlgorithm::Hierarchical => Self::Hierarchical,
            CollectiveAlgorithm::Nvls => Self::Nvls,
            CollectiveAlgorithm::TwoDimHierAllToAll => Self::TwoDimHierAllToAll,
            CollectiveAlgorithm::DirectP2p => Self::DirectP2p,
        }
    }
}

impl From<pb::CollectiveAlgorithm> for CollectiveAlgorithm {
    fn from(v: pb::CollectiveAlgorithm) -> Self {
        match v {
            pb::CollectiveAlgorithm::Auto => Self::Auto,
            pb::CollectiveAlgorithm::Ring => Self::Ring,
            pb::CollectiveAlgorithm::Tree => Self::Tree,
            pb::CollectiveAlgorithm::Hierarchical => Self::Hierarchical,
            pb::CollectiveAlgorithm::Nvls => Self::Nvls,
            pb::CollectiveAlgorithm::TwoDimHierAllToAll => Self::TwoDimHierAllToAll,
            pb::CollectiveAlgorithm::DirectP2p => Self::DirectP2p,
        }
    }
}

fn parse_collective_alg(raw: i32) -> Result<CollectiveAlgorithm, PlanError> {
    pb::CollectiveAlgorithm::try_from(raw)
        .map(CollectiveAlgorithm::from)
        .map_err(|_| {
            PlanError::InvalidPlan(format!("unknown CollectiveAlgorithm enum value {raw}"))
        })
}

impl From<&TopologyNode> for pb::TopologyNode {
    fn from(v: &TopologyNode) -> Self {
        Self {
            id: v.id,
            kind: pb::TopologyNodeKind::from(v.kind) as i32,
            name: v.name.clone(),
            device_id: v.device_id,
            mem_capacity_bytes: v.mem_capacity_bytes,
            domain_path: v.domain_path.clone(),
            rail_id: v.rail_id,
            numa_id: v.numa_id,
            max_concurrent_collectives: v.max_concurrent_collectives,
            cpu_compute_gflops: v.cpu_compute_gflops,
        }
    }
}

impl TryFrom<pb::TopologyNode> for TopologyNode {
    type Error = PlanError;

    fn try_from(v: pb::TopologyNode) -> Result<Self, Self::Error> {
        Ok(Self {
            id: v.id,
            kind: parse_topology_node_kind(v.kind)?,
            name: v.name,
            device_id: v.device_id,
            mem_capacity_bytes: v.mem_capacity_bytes,
            domain_path: v.domain_path,
            rail_id: v.rail_id,
            numa_id: v.numa_id,
            max_concurrent_collectives: v.max_concurrent_collectives,
            cpu_compute_gflops: v.cpu_compute_gflops,
        })
    }
}

impl From<&FabricLink> for pb::FabricLink {
    fn from(v: &FabricLink) -> Self {
        Self {
            id: v.id,
            src: v.src,
            dst: v.dst,
            domain_id: v.domain_id,
            bandwidth_bytes_per_us: v.bandwidth_bytes_per_us,
            base_latency_us: v.base_latency_us,
            jitter_cv: v.jitter_cv,
            bidirectional_factor: v.bidirectional_factor,
        }
    }
}

impl From<pb::FabricLink> for FabricLink {
    fn from(v: pb::FabricLink) -> Self {
        Self {
            id: v.id,
            src: v.src,
            dst: v.dst,
            domain_id: v.domain_id,
            bandwidth_bytes_per_us: v.bandwidth_bytes_per_us,
            base_latency_us: v.base_latency_us,
            jitter_cv: v.jitter_cv,
            bidirectional_factor: v.bidirectional_factor,
        }
    }
}

impl From<&TopologyDomain> for pb::TopologyDomain {
    fn from(v: &TopologyDomain) -> Self {
        Self {
            id: v.id,
            name: v.name.clone(),
            level: v.level,
            parent: v.parent,
            member_devices: v.member_devices.clone(),
            uplink_capacity_bytes_per_us: v.uplink_capacity_bytes_per_us,
        }
    }
}

impl From<pb::TopologyDomain> for TopologyDomain {
    fn from(v: pb::TopologyDomain) -> Self {
        Self {
            id: v.id,
            name: v.name,
            level: v.level,
            parent: v.parent,
            member_devices: v.member_devices,
            uplink_capacity_bytes_per_us: v.uplink_capacity_bytes_per_us,
        }
    }
}

impl From<&ClusterTopology> for pb::ClusterTopology {
    fn from(v: &ClusterTopology) -> Self {
        Self {
            nodes: v.nodes.iter().map(pb::TopologyNode::from).collect(),
            links: v.links.iter().map(pb::FabricLink::from).collect(),
            domains: v.domains.iter().map(pb::TopologyDomain::from).collect(),
            device_to_node: v.device_to_node.clone(),
        }
    }
}

impl TryFrom<pb::ClusterTopology> for ClusterTopology {
    type Error = PlanError;

    fn try_from(v: pb::ClusterTopology) -> Result<Self, Self::Error> {
        let nodes = v
            .nodes
            .into_iter()
            .map(TopologyNode::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let links = v.links.into_iter().map(FabricLink::from).collect();
        let domains = v.domains.into_iter().map(TopologyDomain::from).collect();
        let mut topo = Self {
            nodes,
            links,
            domains,
            device_to_node: v.device_to_node,
            routes: BTreeMap::new(),
        };
        topo.precompute_all_routes();
        Ok(topo)
    }
}

// ============================================================================
// Level-2 PlanState Conversions
// ============================================================================

impl From<BlockParallelSpec> for pb::BlockParallelSpec {
    fn from(v: BlockParallelSpec) -> Self {
        Self {
            dp_shard: v.dp_shard,
            dp_replicate: v.dp_replicate,
            tp: v.tp,
            sp: v.sp,
            cp: v.cp,
            ep: v.ep,
        }
    }
}

impl From<pb::BlockParallelSpec> for BlockParallelSpec {
    fn from(v: pb::BlockParallelSpec) -> Self {
        Self {
            dp_shard: v.dp_shard.max(1),
            dp_replicate: v.dp_replicate.max(1),
            tp: v.tp.max(1),
            sp: v.sp.max(1),
            cp: v.cp.max(1),
            ep: v.ep.max(1),
        }
    }
}

impl From<BlockCompileMode> for pb::BlockCompileMode {
    fn from(v: BlockCompileMode) -> Self {
        match v {
            BlockCompileMode::AotInductorCudaGraph => Self::AotInductorCudaGraph,
            BlockCompileMode::AotInductorEager => Self::AotInductorEager,
            BlockCompileMode::FusedKernelVariant => Self::FusedKernelVariant,
            BlockCompileMode::ExplicitPythonOp => Self::ExplicitPythonOp,
        }
    }
}

impl From<pb::BlockCompileMode> for BlockCompileMode {
    fn from(v: pb::BlockCompileMode) -> Self {
        match v {
            pb::BlockCompileMode::AotInductorCudaGraph => Self::AotInductorCudaGraph,
            pb::BlockCompileMode::AotInductorEager => Self::AotInductorEager,
            pb::BlockCompileMode::FusedKernelVariant => Self::FusedKernelVariant,
            pb::BlockCompileMode::ExplicitPythonOp => Self::ExplicitPythonOp,
        }
    }
}

fn parse_compile_mode(raw: i32) -> Result<BlockCompileMode, PlanError> {
    pb::BlockCompileMode::try_from(raw)
        .map(BlockCompileMode::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown BlockCompileMode enum value {raw}")))
}

impl From<DataLayout> for pb::DataLayout {
    fn from(v: DataLayout) -> Self {
        match v {
            DataLayout::Replicated => Self::Replicated,
            DataLayout::ShardSeq => Self::ShardSeq,
            DataLayout::ShardHidden => Self::ShardHidden,
            DataLayout::EpRouted => Self::EpRouted,
            DataLayout::ShardBatch => Self::ShardBatch,
        }
    }
}

impl From<pb::DataLayout> for DataLayout {
    fn from(v: pb::DataLayout) -> Self {
        match v {
            pb::DataLayout::Replicated => Self::Replicated,
            pb::DataLayout::ShardSeq => Self::ShardSeq,
            pb::DataLayout::ShardHidden => Self::ShardHidden,
            pb::DataLayout::EpRouted => Self::EpRouted,
            pb::DataLayout::ShardBatch => Self::ShardBatch,
        }
    }
}

fn parse_data_layout(raw: i32) -> Result<DataLayout, PlanError> {
    pb::DataLayout::try_from(raw)
        .map(DataLayout::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown DataLayout enum value {raw}")))
}

impl From<SlackInsertionPolicy> for pb::SlackInsertionPolicy {
    fn from(v: SlackInsertionPolicy) -> Self {
        match v {
            SlackInsertionPolicy::InFlightLookaheadGuard => Self::InFlightLookaheadGuard,
            SlackInsertionPolicy::WorkConserving => Self::WorkConserving,
            SlackInsertionPolicy::ReadyCriticalGuard => Self::ReadyCriticalGuard,
        }
    }
}

impl From<pb::SlackInsertionPolicy> for SlackInsertionPolicy {
    fn from(v: pb::SlackInsertionPolicy) -> Self {
        match v {
            pb::SlackInsertionPolicy::InFlightLookaheadGuard => Self::InFlightLookaheadGuard,
            pb::SlackInsertionPolicy::WorkConserving => Self::WorkConserving,
            pb::SlackInsertionPolicy::ReadyCriticalGuard => Self::ReadyCriticalGuard,
        }
    }
}

fn parse_slack_policy(raw: i32) -> Result<SlackInsertionPolicy, PlanError> {
    pb::SlackInsertionPolicy::try_from(raw)
        .map(SlackInsertionPolicy::from)
        .map_err(|_| {
            PlanError::InvalidPlan(format!("unknown SlackInsertionPolicy enum value {raw}"))
        })
}

impl From<PoolRegion> for pb::PoolRegion {
    fn from(v: PoolRegion) -> Self {
        match v {
            PoolRegion::LowPersistent => Self::LowPersistent,
            PoolRegion::HighLongLivedActivation => Self::HighLongLivedActivation,
            PoolRegion::ScopedDynamicHole => Self::ScopedDynamicHole,
        }
    }
}

impl From<pb::PoolRegion> for PoolRegion {
    fn from(v: pb::PoolRegion) -> Self {
        match v {
            pb::PoolRegion::LowPersistent => Self::LowPersistent,
            pb::PoolRegion::HighLongLivedActivation => Self::HighLongLivedActivation,
            pb::PoolRegion::ScopedDynamicHole => Self::ScopedDynamicHole,
        }
    }
}

fn parse_pool_region(raw: i32) -> Result<PoolRegion, PlanError> {
    pb::PoolRegion::try_from(raw)
        .map(PoolRegion::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown PoolRegion enum value {raw}")))
}

impl From<EngineKind> for pb::EngineKind {
    fn from(v: EngineKind) -> Self {
        match v {
            EngineKind::Compute => Self::Compute,
            EngineKind::P2pForwardChannel => Self::P2pForwardChannel,
            EngineKind::P2pBackwardChannel => Self::P2pBackwardChannel,
            EngineKind::Collective => Self::Collective,
            EngineKind::HostD2h => Self::HostD2h,
            EngineKind::HostH2d => Self::HostH2d,
            EngineKind::CpuCompute => Self::CpuCompute,
        }
    }
}

impl From<pb::EngineKind> for EngineKind {
    fn from(v: pb::EngineKind) -> Self {
        match v {
            pb::EngineKind::Compute => Self::Compute,
            pb::EngineKind::P2pForwardChannel => Self::P2pForwardChannel,
            pb::EngineKind::P2pBackwardChannel => Self::P2pBackwardChannel,
            pb::EngineKind::Collective => Self::Collective,
            pb::EngineKind::HostD2h => Self::HostD2h,
            pb::EngineKind::HostH2d => Self::HostH2d,
            pb::EngineKind::CpuCompute => Self::CpuCompute,
        }
    }
}

fn parse_engine_kind(raw: i32) -> Result<EngineKind, PlanError> {
    pb::EngineKind::try_from(raw)
        .map(EngineKind::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown EngineKind enum value {raw}")))
}

impl From<CommKind> for pb::CommKind {
    fn from(v: CommKind) -> Self {
        match v {
            CommKind::P2pSendRecv => Self::P2pSendRecv,
            CommKind::AllGather => Self::AllGather,
            CommKind::ReduceScatter => Self::ReduceScatter,
            CommKind::AllReduce => Self::AllReduce,
            CommKind::AllToAll => Self::AllToAll,
            CommKind::Redistribute => Self::Redistribute,
            CommKind::HostD2h => Self::HostD2h,
            CommKind::HostH2d => Self::HostH2d,
            CommKind::PeerOffloadSend => Self::PeerOffloadSend,
            CommKind::PeerOffloadReload => Self::PeerOffloadReload,
        }
    }
}

impl From<pb::CommKind> for CommKind {
    fn from(v: pb::CommKind) -> Self {
        match v {
            pb::CommKind::P2pSendRecv => Self::P2pSendRecv,
            pb::CommKind::AllGather => Self::AllGather,
            pb::CommKind::ReduceScatter => Self::ReduceScatter,
            pb::CommKind::AllReduce => Self::AllReduce,
            pb::CommKind::AllToAll => Self::AllToAll,
            pb::CommKind::Redistribute => Self::Redistribute,
            pb::CommKind::HostD2h => Self::HostD2h,
            pb::CommKind::HostH2d => Self::HostH2d,
            pb::CommKind::PeerOffloadSend => Self::PeerOffloadSend,
            pb::CommKind::PeerOffloadReload => Self::PeerOffloadReload,
        }
    }
}

fn parse_comm_kind(raw: i32) -> Result<CommKind, PlanError> {
    pb::CommKind::try_from(raw)
        .map(CommKind::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown CommKind enum value {raw}")))
}

impl From<BottleneckKind> for pb::BottleneckKind {
    fn from(v: BottleneckKind) -> Self {
        match v {
            BottleneckKind::ComputeImbalance => Self::ComputeImbalance,
            BottleneckKind::LinkCongestion => Self::LinkCongestion,
            BottleneckKind::CommunicationExposed => Self::CommunicationExposed,
            BottleneckKind::MemoryExceeded => Self::MemoryExceeded,
            BottleneckKind::BubbleStraggler => Self::BubbleStraggler,
        }
    }
}

impl From<pb::BottleneckKind> for BottleneckKind {
    fn from(v: pb::BottleneckKind) -> Self {
        match v {
            pb::BottleneckKind::ComputeImbalance => Self::ComputeImbalance,
            pb::BottleneckKind::LinkCongestion => Self::LinkCongestion,
            pb::BottleneckKind::CommunicationExposed => Self::CommunicationExposed,
            pb::BottleneckKind::MemoryExceeded => Self::MemoryExceeded,
            pb::BottleneckKind::BubbleStraggler => Self::BubbleStraggler,
        }
    }
}

fn parse_bottleneck_kind(raw: i32) -> Result<BottleneckKind, PlanError> {
    pb::BottleneckKind::try_from(raw)
        .map(BottleneckKind::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown BottleneckKind enum value {raw}")))
}

impl From<&EdgeLayoutSpec> for pb::EdgeLayoutSpec {
    fn from(v: &EdgeLayoutSpec) -> Self {
        Self {
            src_layout: pb::DataLayout::from(v.src_layout) as i32,
            dst_layout: pb::DataLayout::from(v.dst_layout) as i32,
            comm_alg: pb::CollectiveAlgorithm::from(v.comm_alg) as i32,
        }
    }
}

impl TryFrom<pb::EdgeLayoutSpec> for EdgeLayoutSpec {
    type Error = PlanError;

    fn try_from(v: pb::EdgeLayoutSpec) -> Result<Self, Self::Error> {
        Ok(Self {
            src_layout: parse_data_layout(v.src_layout)?,
            dst_layout: parse_data_layout(v.dst_layout)?,
            comm_alg: parse_collective_alg(v.comm_alg)?,
        })
    }
}

impl From<&UnitBinding> for pb::UnitBinding {
    fn from(v: &UnitBinding) -> Self {
        Self {
            devices: v.devices.clone(),
            parallel: Some(pb::BlockParallelSpec::from(v.parallel)),
            compile_mode: pb::BlockCompileMode::from(v.compile_mode) as i32,
        }
    }
}

impl TryFrom<pb::UnitBinding> for UnitBinding {
    type Error = PlanError;

    fn try_from(v: pb::UnitBinding) -> Result<Self, Self::Error> {
        Ok(Self {
            devices: v.devices,
            parallel: v
                .parallel
                .map(BlockParallelSpec::from)
                .unwrap_or_else(BlockParallelSpec::local),
            compile_mode: parse_compile_mode(v.compile_mode)?,
        })
    }
}

impl From<&StateResidency> for pb::StateResidency {
    fn from(v: &StateResidency) -> Self {
        Self {
            state_id: v.state_id,
            devices: v.devices.clone(),
            shard_axes: v.shard_axes.clone(),
            shard_group_size: v.shard_group_size,
            reshard_after_forward: v.reshard_after_forward,
            cpu_offload: v.cpu_offload,
            defer_grad_sync: v.defer_grad_sync,
            prefetch_distance: v.prefetch_distance,
        }
    }
}

impl From<pb::StateResidency> for StateResidency {
    fn from(v: pb::StateResidency) -> Self {
        Self {
            state_id: v.state_id,
            devices: v.devices,
            shard_axes: v.shard_axes,
            shard_group_size: v.shard_group_size,
            reshard_after_forward: v.reshard_after_forward,
            cpu_offload: v.cpu_offload,
            defer_grad_sync: v.defer_grad_sync,
            prefetch_distance: v.prefetch_distance,
        }
    }
}

impl From<&ValueLifecycle> for pb::ValueLifecycle {
    fn from(v: &ValueLifecycle) -> Self {
        let variant = match v {
            ValueLifecycle::Keep => pb::value_lifecycle::Variant::Keep(pb::KeepLifecycle {}),
            ValueLifecycle::Recompute => {
                pb::value_lifecycle::Variant::Recompute(pb::RecomputeLifecycle {})
            }
            ValueLifecycle::SelectiveRemat { mode } => {
                pb::value_lifecycle::Variant::SelectiveRemat(pb::SelectiveRematLifecycle {
                    mode: mode.clone(),
                })
            }
            ValueLifecycle::BubbleRemat { mode } => {
                pb::value_lifecycle::Variant::BubbleRemat(pb::BubbleRematLifecycle {
                    mode: mode.clone(),
                })
            }
            ValueLifecycle::HostOffload { host_device } => {
                pb::value_lifecycle::Variant::HostOffload(pb::HostOffloadLifecycle {
                    host_device: *host_device,
                })
            }
            ValueLifecycle::PeerOffload { peer_device } => {
                pb::value_lifecycle::Variant::PeerOffload(pb::PeerOffloadLifecycle {
                    peer_device: *peer_device,
                })
            }
        };
        Self {
            variant: Some(variant),
        }
    }
}

impl TryFrom<pb::ValueLifecycle> for ValueLifecycle {
    type Error = PlanError;

    fn try_from(v: pb::ValueLifecycle) -> Result<Self, Self::Error> {
        let variant = require_field(v.variant, "ValueLifecycle.variant")?;
        Ok(match variant {
            pb::value_lifecycle::Variant::Keep(_) => Self::Keep,
            pb::value_lifecycle::Variant::Recompute(_) => Self::Recompute,
            pb::value_lifecycle::Variant::SelectiveRemat(s) => {
                Self::SelectiveRemat { mode: s.mode }
            }
            pb::value_lifecycle::Variant::BubbleRemat(s) => Self::BubbleRemat { mode: s.mode },
            pb::value_lifecycle::Variant::HostOffload(s) => Self::HostOffload {
                host_device: s.host_device,
            },
            pb::value_lifecycle::Variant::PeerOffload(s) => Self::PeerOffload {
                peer_device: s.peer_device,
            },
        })
    }
}

impl From<&CudaGraphSegment> for pb::CudaGraphSegment {
    fn from(v: &CudaGraphSegment) -> Self {
        Self {
            segment_id: v.segment_id,
            device: v.device,
            start_op_idx: v.start_op_idx,
            end_op_idx: v.end_op_idx,
        }
    }
}

impl From<pb::CudaGraphSegment> for CudaGraphSegment {
    fn from(v: pb::CudaGraphSegment) -> Self {
        Self {
            segment_id: v.segment_id,
            device: v.device,
            start_op_idx: v.start_op_idx,
            end_op_idx: v.end_op_idx,
        }
    }
}

impl From<&ScheduleSpec> for pb::ScheduleSpec {
    fn from(v: &ScheduleSpec) -> Self {
        Self {
            unit_priority: v.unit_priority.clone(),
            mb_priority_slope: v.mb_priority_slope,
            max_active_microbatches: v.max_active_microbatches,
            defer_backward_weight: v.defer_backward_weight,
            slack_insertion_policy: pb::SlackInsertionPolicy::from(v.slack_insertion_policy) as i32,
            staggered_optimizer: v.staggered_optimizer,
            cuda_graph_segments: v
                .cuda_graph_segments
                .iter()
                .map(pb::CudaGraphSegment::from)
                .collect(),
        }
    }
}

impl TryFrom<pb::ScheduleSpec> for ScheduleSpec {
    type Error = PlanError;

    fn try_from(v: pb::ScheduleSpec) -> Result<Self, Self::Error> {
        Ok(Self {
            unit_priority: v.unit_priority,
            mb_priority_slope: v.mb_priority_slope,
            max_active_microbatches: v.max_active_microbatches,
            defer_backward_weight: v.defer_backward_weight,
            slack_insertion_policy: parse_slack_policy(v.slack_insertion_policy)?,
            staggered_optimizer: v.staggered_optimizer,
            cuda_graph_segments: v
                .cuda_graph_segments
                .into_iter()
                .map(CudaGraphSegment::from)
                .collect(),
        })
    }
}

impl From<&PlanState> for pb::PlanState {
    fn from(v: &PlanState) -> Self {
        Self {
            seed_name: v.seed_name.clone(),
            unit_bindings: v.unit_bindings.iter().map(pb::UnitBinding::from).collect(),
            edge_layouts: v.edge_layouts.iter().map(pb::EdgeLayoutSpec::from).collect(),
            state_residencies: v
                .state_residencies
                .iter()
                .map(pb::StateResidency::from)
                .collect(),
            value_lifecycles: v
                .value_lifecycles
                .iter()
                .map(pb::ValueLifecycle::from)
                .collect(),
            schedule: Some(pb::ScheduleSpec::from(&v.schedule)),
        }
    }
}

impl TryFrom<pb::PlanState> for PlanState {
    type Error = PlanError;

    fn try_from(v: pb::PlanState) -> Result<Self, Self::Error> {
        let unit_bindings = v
            .unit_bindings
            .into_iter()
            .map(UnitBinding::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let edge_layouts = v
            .edge_layouts
            .into_iter()
            .map(EdgeLayoutSpec::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let state_residencies = v
            .state_residencies
            .into_iter()
            .map(StateResidency::from)
            .collect();
        let value_lifecycles = v
            .value_lifecycles
            .into_iter()
            .map(ValueLifecycle::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let schedule = ScheduleSpec::try_from(require_field(v.schedule, "PlanState.schedule")?)?;
        Ok(Self {
            seed_name: v.seed_name,
            unit_bindings,
            edge_layouts,
            state_residencies,
            value_lifecycles,
            schedule,
        })
    }
}

// ============================================================================
// OracleTable & Probe Conversions
// ============================================================================

impl From<OffsetBucket> for pb::OffsetBucket {
    fn from(v: OffsetBucket) -> Self {
        match v {
            OffsetBucket::Phase0 => Self::Phase0,
            OffsetBucket::Phase25 => Self::Phase25,
            OffsetBucket::Phase50 => Self::Phase50,
            OffsetBucket::Phase75 => Self::Phase75,
        }
    }
}

impl From<pb::OffsetBucket> for OffsetBucket {
    fn from(v: pb::OffsetBucket) -> Self {
        match v {
            pb::OffsetBucket::Phase0 => Self::Phase0,
            pb::OffsetBucket::Phase25 => Self::Phase25,
            pb::OffsetBucket::Phase50 => Self::Phase50,
            pb::OffsetBucket::Phase75 => Self::Phase75,
        }
    }
}

fn parse_offset_bucket(raw: i32) -> Result<OffsetBucket, PlanError> {
    pb::OffsetBucket::try_from(raw)
        .map(OffsetBucket::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown OffsetBucket enum value {raw}")))
}

impl From<TransferDirection> for pb::TransferDirection {
    fn from(v: TransferDirection) -> Self {
        match v {
            TransferDirection::HostD2h => Self::HostD2h,
            TransferDirection::HostH2d => Self::HostH2d,
            TransferDirection::PeerP2p => Self::PeerP2p,
        }
    }
}

impl From<pb::TransferDirection> for TransferDirection {
    fn from(v: pb::TransferDirection) -> Self {
        match v {
            pb::TransferDirection::HostD2h => Self::HostD2h,
            pb::TransferDirection::HostH2d => Self::HostH2d,
            pb::TransferDirection::PeerP2p => Self::PeerP2p,
        }
    }
}

fn parse_transfer_direction(raw: i32) -> Result<TransferDirection, PlanError> {
    pb::TransferDirection::try_from(raw)
        .map(TransferDirection::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown TransferDirection enum value {raw}")))
}

impl From<ProbeStatus> for pb::ProbeStatus {
    fn from(v: ProbeStatus) -> Self {
        match v {
            ProbeStatus::Ok => Self::Ok,
            ProbeStatus::Oom => Self::Oom,
            ProbeStatus::Unsupported => Self::Unsupported,
        }
    }
}

impl From<pb::ProbeStatus> for ProbeStatus {
    fn from(v: pb::ProbeStatus) -> Self {
        match v {
            pb::ProbeStatus::Ok => Self::Ok,
            pb::ProbeStatus::Oom => Self::Oom,
            pb::ProbeStatus::Unsupported => Self::Unsupported,
        }
    }
}

fn parse_probe_status(raw: i32) -> Result<ProbeStatus, PlanError> {
    pb::ProbeStatus::try_from(raw)
        .map(ProbeStatus::from)
        .map_err(|_| PlanError::InvalidPlan(format!("unknown ProbeStatus enum value {raw}")))
}

impl From<&EmpiricalDistribution> for pb::EmpiricalDistribution {
    fn from(v: &EmpiricalDistribution) -> Self {
        Self {
            samples_us: v.samples_us.clone(),
            mean_us: v.mean_us,
            std_us: v.std_us,
            p50_us: v.p50_us,
            p95_us: v.p95_us,
            cvar95_us: v.cvar95_us,
        }
    }
}

impl From<pb::EmpiricalDistribution> for EmpiricalDistribution {
    fn from(v: pb::EmpiricalDistribution) -> Self {
        Self {
            samples_us: v.samples_us,
            mean_us: v.mean_us,
            std_us: v.std_us,
            p50_us: v.p50_us,
            p95_us: v.p95_us,
            cvar95_us: v.cvar95_us,
        }
    }
}

impl From<&ProbeKey> for pb::ProbeKey {
    fn from(v: &ProbeKey) -> Self {
        let variant = match v {
            ProbeKey::BlockExec {
                archetype_id,
                kind,
                parallel,
                remat_mode,
                compile_mode,
                precision,
            } => pb::probe_key::Variant::BlockExec(pb::BlockExecProbe {
                archetype_id: *archetype_id,
                kind: pb::ExecUnitKind::from(*kind) as i32,
                parallel: Some(pb::BlockParallelSpec::from(*parallel)),
                remat_mode: remat_mode.clone(),
                compile_mode: pb::BlockCompileMode::from(*compile_mode) as i32,
                precision: Some(pb::PrecisionSpec::from(precision)),
            }),
            ProbeKey::CommTransfer {
                comm_kind,
                alg,
                domain_id,
                group_size,
                nbytes_bucket,
            } => pb::probe_key::Variant::CommTransfer(pb::CommTransferProbe {
                comm_kind: pb::CommKind::from(*comm_kind) as i32,
                alg: pb::CollectiveAlgorithm::from(*alg) as i32,
                domain_id: *domain_id,
                group_size: *group_size,
                nbytes_bucket: *nbytes_bucket,
            }),
            ProbeKey::BoundaryRedist {
                src_layout,
                dst_layout,
                domain_id,
                group_size,
                nbytes_bucket,
            } => pb::probe_key::Variant::BoundaryRedist(pb::BoundaryRedistProbe {
                src_layout: pb::DataLayout::from(*src_layout) as i32,
                dst_layout: pb::DataLayout::from(*dst_layout) as i32,
                domain_id: *domain_id,
                group_size: *group_size,
                nbytes_bucket: *nbytes_bucket,
            }),
            ProbeKey::MemoryTransfer {
                direction,
                domain_id,
                nbytes_bucket,
                concurrent_compute,
            } => pb::probe_key::Variant::MemoryTransfer(pb::MemoryTransferProbe {
                direction: pb::TransferDirection::from(*direction) as i32,
                domain_id: *domain_id,
                nbytes_bucket: *nbytes_bucket,
                concurrent_compute: *concurrent_compute,
            }),
            ProbeKey::CoRunInterference {
                archetype_id,
                comm_kind,
                domain_id,
                offset_bucket,
            } => pb::probe_key::Variant::CoRunInterference(pb::CoRunInterferenceProbe {
                archetype_id: *archetype_id,
                comm_kind: pb::CommKind::from(*comm_kind) as i32,
                domain_id: *domain_id,
                offset_bucket: pb::OffsetBucket::from(*offset_bucket) as i32,
            }),
            ProbeKey::FullPlan { plan_fingerprint } => {
                pb::probe_key::Variant::FullPlan(pb::FullPlanProbe {
                    plan_fingerprint: plan_fingerprint.clone(),
                })
            }
        };
        Self {
            variant: Some(variant),
        }
    }
}

impl TryFrom<pb::ProbeKey> for ProbeKey {
    type Error = PlanError;

    fn try_from(v: pb::ProbeKey) -> Result<Self, Self::Error> {
        let variant = require_field(v.variant, "ProbeKey.variant")?;
        Ok(match variant {
            pb::probe_key::Variant::BlockExec(b) => Self::BlockExec {
                archetype_id: b.archetype_id,
                kind: parse_exec_unit_kind(b.kind)?,
                parallel: b
                    .parallel
                    .map(BlockParallelSpec::from)
                    .unwrap_or_else(BlockParallelSpec::local),
                remat_mode: b.remat_mode,
                compile_mode: parse_compile_mode(b.compile_mode)?,
                precision: b
                    .precision
                    .map(PrecisionSpec::from)
                    .unwrap_or_else(PrecisionSpec::bf16),
            },
            pb::probe_key::Variant::CommTransfer(c) => Self::CommTransfer {
                comm_kind: parse_comm_kind(c.comm_kind)?,
                alg: parse_collective_alg(c.alg)?,
                domain_id: c.domain_id,
                group_size: c.group_size,
                nbytes_bucket: c.nbytes_bucket,
            },
            pb::probe_key::Variant::BoundaryRedist(r) => Self::BoundaryRedist {
                src_layout: parse_data_layout(r.src_layout)?,
                dst_layout: parse_data_layout(r.dst_layout)?,
                domain_id: r.domain_id,
                group_size: r.group_size,
                nbytes_bucket: r.nbytes_bucket,
            },
            pb::probe_key::Variant::MemoryTransfer(m) => Self::MemoryTransfer {
                direction: parse_transfer_direction(m.direction)?,
                domain_id: m.domain_id,
                nbytes_bucket: m.nbytes_bucket,
                concurrent_compute: m.concurrent_compute,
            },
            pb::probe_key::Variant::CoRunInterference(c) => Self::CoRunInterference {
                archetype_id: c.archetype_id,
                comm_kind: parse_comm_kind(c.comm_kind)?,
                domain_id: c.domain_id,
                offset_bucket: parse_offset_bucket(c.offset_bucket)?,
            },
            pb::probe_key::Variant::FullPlan(f) => Self::FullPlan {
                plan_fingerprint: f.plan_fingerprint,
            },
        })
    }
}

impl From<&ProbeRecord> for pb::ProbeRecord {
    fn from(v: &ProbeRecord) -> Self {
        Self {
            key: Some(pb::ProbeKey::from(&v.key)),
            latency: Some(pb::EmpiricalDistribution::from(&v.latency)),
            peak_mem_delta_bytes: v.peak_mem_delta_bytes,
            steady_mem_delta_bytes: v.steady_mem_delta_bytes,
            status: pb::ProbeStatus::from(v.status) as i32,
        }
    }
}

impl TryFrom<pb::ProbeRecord> for ProbeRecord {
    type Error = PlanError;

    fn try_from(v: pb::ProbeRecord) -> Result<Self, Self::Error> {
        Ok(Self {
            key: ProbeKey::try_from(require_field(v.key, "ProbeRecord.key")?)?,
            latency: EmpiricalDistribution::from(require_field(
                v.latency,
                "ProbeRecord.latency",
            )?),
            peak_mem_delta_bytes: v.peak_mem_delta_bytes,
            steady_mem_delta_bytes: v.steady_mem_delta_bytes,
            status: parse_probe_status(v.status)?,
        })
    }
}

impl From<&JointStepSnapshot> for pb::JointStepSnapshot {
    fn from(v: &JointStepSnapshot) -> Self {
        Self {
            step_index: v.step_index,
            step_residual_ratio: v.step_residual_ratio,
            moe_layer_skew_ratios: v.moe_layer_skew_ratios.clone(),
        }
    }
}

impl From<pb::JointStepSnapshot> for JointStepSnapshot {
    fn from(v: pb::JointStepSnapshot) -> Self {
        Self {
            step_index: v.step_index,
            step_residual_ratio: v.step_residual_ratio,
            moe_layer_skew_ratios: v.moe_layer_skew_ratios,
        }
    }
}

impl From<&OracleTable> for pb::OracleTable {
    fn from(v: &OracleTable) -> Self {
        Self {
            records: v.records.values().map(pb::ProbeRecord::from).collect(),
            joint_snapshots: v
                .joint_snapshots
                .iter()
                .map(pb::JointStepSnapshot::from)
                .collect(),
            overlap_slowdowns: v
                .overlap_slowdowns
                .iter()
                .map(|(k, &(compute_slowdown, comm_slowdown))| pb::OverlapSlowdown {
                    key: Some(pb::ProbeKey::from(k)),
                    compute_slowdown,
                    comm_slowdown,
                })
                .collect(),
        }
    }
}

impl TryFrom<pb::OracleTable> for OracleTable {
    type Error = PlanError;

    fn try_from(v: pb::OracleTable) -> Result<Self, Self::Error> {
        let mut records = BTreeMap::new();
        for r in v.records {
            let rec = ProbeRecord::try_from(r)?;
            records.insert(rec.key.clone(), rec);
        }
        let joint_snapshots = v
            .joint_snapshots
            .into_iter()
            .map(JointStepSnapshot::from)
            .collect();
        let mut overlap_slowdowns = BTreeMap::new();
        for s in v.overlap_slowdowns {
            let key = ProbeKey::try_from(require_field(s.key, "OverlapSlowdown.key")?)?;
            overlap_slowdowns.insert(key, (s.compute_slowdown, s.comm_slowdown));
        }
        Ok(Self {
            records,
            joint_snapshots,
            overlap_slowdowns,
        })
    }
}

// ============================================================================
// Evaluation, Compilation, Search, and Calibration Conversions
// ============================================================================

impl From<&SearchOptions> for pb::SearchOptions {
    fn from(v: &SearchOptions) -> Self {
        Self {
            num_iterations: v.num_iterations as u32,
            beam_width: v.beam_width as u32,
            tier2_pool_size: v.tier2_pool_size as u32,
            tier2_mc_trials: v.tier2_mc_trials as u32,
            top_k: v.top_k as u32,
            cvar_weight: v.cvar_weight,
            subproblem_budget_ms: v.subproblem_budget_ms,
            compile_budget_ms: v.compile_budget_ms,
            random_seed: v.random_seed,
            fragmentation_margin: v.fragmentation_margin,
            use_seeds: Some(v.use_seeds),
        }
    }
}

impl From<pb::SearchOptions> for SearchOptions {
    fn from(v: pb::SearchOptions) -> Self {
        Self {
            num_iterations: v.num_iterations as usize,
            beam_width: v.beam_width as usize,
            tier2_pool_size: v.tier2_pool_size as usize,
            tier2_mc_trials: v.tier2_mc_trials as usize,
            top_k: v.top_k as usize,
            cvar_weight: v.cvar_weight,
            subproblem_budget_ms: v.subproblem_budget_ms,
            compile_budget_ms: v.compile_budget_ms,
            random_seed: v.random_seed,
            fragmentation_margin: v.fragmentation_margin,
            use_seeds: v.use_seeds.unwrap_or(true),
        }
    }
}

impl From<&CalibrationSample> for pb::CalibrationSample {
    fn from(v: &CalibrationSample) -> Self {
        Self {
            predicted_us: v.predicted_us,
            actual_us: v.actual_us,
            moe_layer_skew_ratios: v.moe_layer_skew_ratios.clone(),
        }
    }
}

impl From<pb::CalibrationSample> for CalibrationSample {
    fn from(v: pb::CalibrationSample) -> Self {
        Self {
            predicted_us: v.predicted_us,
            actual_us: v.actual_us,
            moe_layer_skew_ratios: v.moe_layer_skew_ratios,
        }
    }
}

impl From<&CalibrationSummary> for pb::CalibrationSummary {
    fn from(v: &CalibrationSummary) -> Self {
        Self {
            num_samples: v.num_samples as u64,
            mean_ratio: v.mean_ratio,
            std_ratio: v.std_ratio,
            raw_mape: v.raw_mape,
            calibrated_mape: v.calibrated_mape,
            total_joint_snapshots: v.total_joint_snapshots as u64,
        }
    }
}

impl From<pb::CalibrationSummary> for CalibrationSummary {
    fn from(v: pb::CalibrationSummary) -> Self {
        Self {
            num_samples: v.num_samples as usize,
            mean_ratio: v.mean_ratio,
            std_ratio: v.std_ratio,
            raw_mape: v.raw_mape,
            calibrated_mape: v.calibrated_mape,
            total_joint_snapshots: v.total_joint_snapshots as usize,
        }
    }
}

impl From<&MemoryBreakdown> for pb::MemoryBreakdown {
    fn from(v: &MemoryBreakdown) -> Self {
        Self {
            static_state_bytes: v.static_state_bytes,
            activation_bytes: v.activation_bytes,
            grad_bytes: v.grad_bytes,
            comm_buffer_bytes: v.comm_buffer_bytes,
            scoped_dynamic_workspace_bytes: v.scoped_dynamic_workspace_bytes,
        }
    }
}

impl From<pb::MemoryBreakdown> for MemoryBreakdown {
    fn from(v: pb::MemoryBreakdown) -> Self {
        Self {
            static_state_bytes: v.static_state_bytes,
            activation_bytes: v.activation_bytes,
            grad_bytes: v.grad_bytes,
            comm_buffer_bytes: v.comm_buffer_bytes,
            scoped_dynamic_workspace_bytes: v.scoped_dynamic_workspace_bytes,
        }
    }
}

impl From<&MemoryOffset> for pb::MemoryOffset {
    fn from(v: &MemoryOffset) -> Self {
        Self {
            label: v.label.clone(),
            device: v.device,
            offset_bytes: v.offset_bytes,
            size_bytes: v.size_bytes,
            birth_op: v.birth_op,
            death_op: v.death_op,
            region: pb::PoolRegion::from(v.region) as i32,
        }
    }
}

impl TryFrom<pb::MemoryOffset> for MemoryOffset {
    type Error = PlanError;

    fn try_from(v: pb::MemoryOffset) -> Result<Self, Self::Error> {
        Ok(Self {
            label: v.label,
            device: v.device,
            offset_bytes: v.offset_bytes,
            size_bytes: v.size_bytes,
            birth_op: v.birth_op,
            death_op: v.death_op,
            region: parse_pool_region(v.region)?,
        })
    }
}

impl From<&BottleneckReport> for pb::BottleneckReport {
    fn from(v: &BottleneckReport) -> Self {
        Self {
            kind: pb::BottleneckKind::from(v.kind) as i32,
            critical_device: v.critical_device,
            lightest_device: v.lightest_device,
            critical_unit_ids: v.critical_unit_ids.clone(),
            congested_link_ids: v.congested_link_ids.clone(),
            memory_peak_device: v.memory_peak_device,
            memory_peak_bytes: v.memory_peak_bytes,
            memory_limit_bytes: v.memory_limit_bytes,
            exposed_comm_us: v.exposed_comm_us,
            compute_imbalance_ratio: v.compute_imbalance_ratio,
            bubble_fraction: v.bubble_fraction,
        }
    }
}

impl TryFrom<pb::BottleneckReport> for BottleneckReport {
    type Error = PlanError;

    fn try_from(v: pb::BottleneckReport) -> Result<Self, Self::Error> {
        Ok(Self {
            kind: parse_bottleneck_kind(v.kind)?,
            critical_device: v.critical_device,
            lightest_device: v.lightest_device,
            critical_unit_ids: v.critical_unit_ids,
            congested_link_ids: v.congested_link_ids,
            memory_peak_device: v.memory_peak_device,
            memory_peak_bytes: v.memory_peak_bytes,
            memory_limit_bytes: v.memory_limit_bytes,
            exposed_comm_us: v.exposed_comm_us,
            compute_imbalance_ratio: v.compute_imbalance_ratio,
            bubble_fraction: v.bubble_fraction,
        })
    }
}

impl From<&ScheduledOp> for pb::ScheduledOp {
    fn from(v: &ScheduledOp) -> Self {
        let kind = match &v.kind {
            OpKind::ExecUnit {
                unit_id,
                microbatch,
                is_recompute,
            } => pb::scheduled_op::Kind::ExecUnit(pb::ExecUnitOp {
                unit_id: *unit_id,
                microbatch: *microbatch,
                is_recompute: *is_recompute,
            }),
            OpKind::Comm {
                kind,
                alg,
                value_id,
                state_id,
                src_devices,
                dst_devices,
                nbytes,
            } => pb::scheduled_op::Kind::Comm(pb::CommOp {
                kind: pb::CommKind::from(*kind) as i32,
                alg: pb::CollectiveAlgorithm::from(*alg) as i32,
                value_id: *value_id,
                state_id: *state_id,
                src_devices: src_devices.clone(),
                dst_devices: dst_devices.clone(),
                nbytes: *nbytes,
            }),
            OpKind::GlobalSyncBarrier { label } => {
                pb::scheduled_op::Kind::GlobalSyncBarrier(pb::GlobalSyncBarrierOp {
                    label: label.clone(),
                })
            }
        };
        Self {
            op_id: v.op_id,
            kind: Some(kind),
            devices: v.devices.clone(),
            engine: pb::EngineKind::from(v.engine) as i32,
            start_us: v.start_us,
            end_us: v.end_us,
            deps: v.deps.clone(),
        }
    }
}

impl TryFrom<pb::ScheduledOp> for ScheduledOp {
    type Error = PlanError;

    fn try_from(v: pb::ScheduledOp) -> Result<Self, Self::Error> {
        let kind = match require_field(v.kind, "ScheduledOp.kind")? {
            pb::scheduled_op::Kind::ExecUnit(e) => OpKind::ExecUnit {
                unit_id: e.unit_id,
                microbatch: e.microbatch,
                is_recompute: e.is_recompute,
            },
            pb::scheduled_op::Kind::Comm(c) => OpKind::Comm {
                kind: parse_comm_kind(c.kind)?,
                alg: parse_collective_alg(c.alg)?,
                value_id: c.value_id,
                state_id: c.state_id,
                src_devices: c.src_devices,
                dst_devices: c.dst_devices,
                nbytes: c.nbytes,
            },
            pb::scheduled_op::Kind::GlobalSyncBarrier(b) => {
                OpKind::GlobalSyncBarrier { label: b.label }
            }
        };
        Ok(Self {
            op_id: v.op_id,
            kind,
            devices: v.devices,
            engine: parse_engine_kind(v.engine)?,
            start_us: v.start_us,
            end_us: v.end_us,
            deps: v.deps,
        })
    }
}

impl From<&EvalMetrics> for pb::EvalMetrics {
    fn from(v: &EvalMetrics) -> Self {
        Self {
            feasible: v.feasible,
            deterministic_step_us: v.deterministic_step_us,
            expected_step_us: v.expected_step_us,
            std_step_us: v.std_step_us,
            p95_step_us: v.p95_step_us,
            cvar95_step_us: v.cvar95_step_us,
            objective_us: v.objective_us,
            per_device_peak_bytes: v.per_device_peak_bytes.clone(),
            per_device_peak_breakdown: v
                .per_device_peak_breakdown
                .iter()
                .map(pb::MemoryBreakdown::from)
                .collect(),
            per_device_compute_us: v.per_device_compute_us.clone(),
            per_device_comm_us: v.per_device_comm_us.clone(),
            bottleneck: Some(pb::BottleneckReport::from(&v.bottleneck)),
        }
    }
}

impl TryFrom<pb::EvalMetrics> for EvalMetrics {
    type Error = PlanError;

    fn try_from(v: pb::EvalMetrics) -> Result<Self, Self::Error> {
        let bottleneck =
            BottleneckReport::try_from(require_field(v.bottleneck, "EvalMetrics.bottleneck")?)?;
        Ok(Self {
            feasible: v.feasible,
            deterministic_step_us: v.deterministic_step_us,
            expected_step_us: v.expected_step_us,
            std_step_us: v.std_step_us,
            p95_step_us: v.p95_step_us,
            cvar95_step_us: v.cvar95_step_us,
            objective_us: v.objective_us,
            per_device_peak_bytes: v.per_device_peak_bytes,
            per_device_peak_breakdown: v
                .per_device_peak_breakdown
                .into_iter()
                .map(MemoryBreakdown::from)
                .collect(),
            per_device_compute_us: v.per_device_compute_us,
            per_device_comm_us: v.per_device_comm_us,
            bottleneck,
        })
    }
}

impl From<&CompiledPlan> for pb::CompiledPlan {
    fn from(v: &CompiledPlan) -> Self {
        Self {
            fingerprint: v.fingerprint.clone(),
            plan: Some(pb::PlanState::from(&v.plan)),
            metrics: Some(pb::EvalMetrics::from(&v.metrics)),
            timeline: v.timeline.iter().map(pb::ScheduledOp::from).collect(),
            memory_offsets: v.memory_offsets.iter().map(pb::MemoryOffset::from).collect(),
            unified_pool_bytes_per_device: v.unified_pool_bytes_per_device.clone(),
        }
    }
}

impl TryFrom<pb::CompiledPlan> for CompiledPlan {
    type Error = PlanError;

    fn try_from(v: pb::CompiledPlan) -> Result<Self, Self::Error> {
        let plan = PlanState::try_from(require_field(v.plan, "CompiledPlan.plan")?)?;
        let metrics = EvalMetrics::try_from(require_field(v.metrics, "CompiledPlan.metrics")?)?;
        let timeline = v
            .timeline
            .into_iter()
            .map(ScheduledOp::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let memory_offsets = v
            .memory_offsets
            .into_iter()
            .map(MemoryOffset::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            fingerprint: v.fingerprint,
            plan,
            metrics,
            timeline,
            memory_offsets,
            unified_pool_bytes_per_device: v.unified_pool_bytes_per_device,
        })
    }
}

impl From<&OptimizationResult> for pb::OptimizationResult {
    fn from(v: &OptimizationResult) -> Self {
        Self {
            top_plans: v.top_plans.iter().map(pb::CompiledPlan::from).collect(),
            missing_probes: v.missing_probes.iter().map(pb::ProbeKey::from).collect(),
            total_candidates_evaluated: v.total_candidates_evaluated as u64,
            feasible_candidates_found: v.feasible_candidates_found as u64,
            elapsed_ms: v.elapsed_ms,
        }
    }
}

impl TryFrom<pb::OptimizationResult> for OptimizationResult {
    type Error = PlanError;

    fn try_from(v: pb::OptimizationResult) -> Result<Self, Self::Error> {
        let top_plans = v
            .top_plans
            .into_iter()
            .map(CompiledPlan::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let missing_probes = v
            .missing_probes
            .into_iter()
            .map(ProbeKey::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            top_plans,
            missing_probes,
            total_candidates_evaluated: v.total_candidates_evaluated as usize,
            feasible_candidates_found: v.feasible_candidates_found as usize,
            elapsed_ms: v.elapsed_ms,
        })
    }
}

impl From<&Tier1Outcome> for pb::Tier1Outcome {
    fn from(v: &Tier1Outcome) -> Self {
        Self {
            metrics: Some(pb::EvalMetrics::from(&v.metrics)),
            timeline: v.timeline.iter().map(pb::ScheduledOp::from).collect(),
            memory_offsets: v.memory_offsets.iter().map(pb::MemoryOffset::from).collect(),
            unified_pool_bytes_per_device: v.unified_pool_bytes_per_device.clone(),
            missing_probes: v.missing_probes.iter().map(pb::ProbeKey::from).collect(),
            verification_error: v.verification_error.as_ref().map(|e| e.to_string()),
        }
    }
}

// ============================================================================
// High-Level Typed Wire Helpers
// ============================================================================

/// Encode `TaskGraph` to Protobuf wire bytes.
pub fn encode_task_graph_pb(graph: &TaskGraph) -> Vec<u8> {
    encode_pb(&pb::TaskGraph::from(graph))
}

/// Decode and validate `TaskGraph` from Protobuf wire bytes.
pub fn decode_task_graph_pb(bytes: &[u8]) -> Result<TaskGraph, PlanError> {
    let msg: pb::TaskGraph = decode_pb(bytes)?;
    let graph = TaskGraph::try_from(msg)?;
    graph.validate()?;
    Ok(graph)
}

/// Encode `ClusterTopology` to Protobuf wire bytes.
pub fn encode_topology_pb(topology: &ClusterTopology) -> Vec<u8> {
    encode_pb(&pb::ClusterTopology::from(topology))
}

/// Decode, validate, and precompute routes for `ClusterTopology` from Protobuf wire bytes.
pub fn decode_topology_pb(bytes: &[u8]) -> Result<ClusterTopology, PlanError> {
    let msg: pb::ClusterTopology = decode_pb(bytes)?;
    let topology = ClusterTopology::try_from(msg)?;
    topology.validate()?;
    Ok(topology)
}

/// Encode `OracleTable` to Protobuf wire bytes.
pub fn encode_oracle_pb(oracle: &OracleTable) -> Vec<u8> {
    encode_pb(&pb::OracleTable::from(oracle))
}

/// Decode `OracleTable` from Protobuf wire bytes.
pub fn decode_oracle_pb(bytes: &[u8]) -> Result<OracleTable, PlanError> {
    let msg: pb::OracleTable = decode_pb(bytes)?;
    OracleTable::try_from(msg)
}

/// Encode `PlanState` to Protobuf wire bytes.
pub fn encode_plan_pb(plan: &PlanState) -> Vec<u8> {
    encode_pb(&pb::PlanState::from(plan))
}

/// Decode `PlanState` from Protobuf wire bytes.
pub fn decode_plan_pb(bytes: &[u8]) -> Result<PlanState, PlanError> {
    let msg: pb::PlanState = decode_pb(bytes)?;
    PlanState::try_from(msg)
}

/// Encode `SearchOptions` to Protobuf wire bytes.
pub fn encode_search_options_pb(opts: &SearchOptions) -> Vec<u8> {
    encode_pb(&pb::SearchOptions::from(opts))
}

/// Decode `SearchOptions` from Protobuf wire bytes.
pub fn decode_search_options_pb(bytes: &[u8]) -> Result<SearchOptions, PlanError> {
    let msg: pb::SearchOptions = decode_pb(bytes)?;
    Ok(SearchOptions::from(msg))
}

/// Encode `CompiledPlan` to Protobuf wire bytes.
pub fn encode_compiled_plan_pb(compiled: &CompiledPlan) -> Vec<u8> {
    encode_pb(&pb::CompiledPlan::from(compiled))
}

/// Decode `CompiledPlan` from Protobuf wire bytes.
pub fn decode_compiled_plan_pb(bytes: &[u8]) -> Result<CompiledPlan, PlanError> {
    let msg: pb::CompiledPlan = decode_pb(bytes)?;
    CompiledPlan::try_from(msg)
}

/// Encode `OptimizationResult` to Protobuf wire bytes.
pub fn encode_optimization_result_pb(res: &OptimizationResult) -> Vec<u8> {
    encode_pb(&pb::OptimizationResult::from(res))
}

/// Decode `OptimizationResult` from Protobuf wire bytes.
pub fn decode_optimization_result_pb(bytes: &[u8]) -> Result<OptimizationResult, PlanError> {
    let msg: pb::OptimizationResult = decode_pb(bytes)?;
    OptimizationResult::try_from(msg)
}

/// Encode `Tier1Outcome` to Protobuf wire bytes.
pub fn encode_tier1_outcome_pb(outcome: &Tier1Outcome) -> Vec<u8> {
    encode_pb(&pb::Tier1Outcome::from(outcome))
}

/// Encode `CollectMissingProbesResponse` to Protobuf wire bytes.
pub fn encode_missing_probes_pb(missing: &[ProbeKey]) -> Vec<u8> {
    encode_pb(&pb::CollectMissingProbesResponse {
        missing_probes: missing.iter().map(pb::ProbeKey::from).collect(),
    })
}

/// Decode `CalibrationSampleList` from Protobuf wire bytes.
pub fn decode_calibration_samples_pb(bytes: &[u8]) -> Result<Vec<CalibrationSample>, PlanError> {
    let msg: pb::CalibrationSampleList = decode_pb(bytes)?;
    Ok(msg
        .samples
        .into_iter()
        .map(CalibrationSample::from)
        .collect())
}

/// Encode `CalibrateResponse` to Protobuf wire bytes.
pub fn encode_calibrate_response_pb(
    oracle: &OracleTable,
    summary: &CalibrationSummary,
) -> Vec<u8> {
    encode_pb(&pb::CalibrateResponse {
        oracle: Some(pb::OracleTable::from(oracle)),
        summary: Some(pb::CalibrationSummary::from(summary)),
    })
}
