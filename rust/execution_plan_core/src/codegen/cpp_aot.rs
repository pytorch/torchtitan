// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Specialized C++20 + CUDA Runtime native binary code generator (`CppAotCodegenBackend`).
//!
//! # Purpose and Design Rationale
//! Compiles a verified [`CompiledPlan`] into a self-contained C++20 Python C-API extension
//! (`ep_plan_<hash>.cpp`) that serves as the sole steady-state execution engine:
//! - Bakes the complete verified timeline, device membership tables, inter-op dependency
//!   adjacency (`kOpDeps`), multi-stream lane assignments (`kNumStreams`), compile-time
//!   static memory offset hints (`kStaticOffsets`), unified memory pool bounds, and static
//!   [`CudaGraphSegment`] intervals into `static constexpr` C++ arrays.
//! - Provides a zero-Python-callback native op dispatch registry (`register_native_op`) that
//!   invokes registered C++ function pointers (`EpNativeOpFn`) directly with the Python GIL
//!   released (`Py_BEGIN_ALLOW_THREADS`), while seamlessly falling back to pre-interned
//!   `PyObject_Vectorcall` tuples for Python-dispatched ops.
//! - Synchronizes cross-stream dependencies natively in C++ via reusable per-op
//!   `cudaEvent_t` handles (`cudaStreamWaitEvent` / `cudaEventRecord`) with GIL released.
//! - Automatically binds `kStaticOffsets` into `ep_unified_pool.so` (`ep_pool_bind_static_plan`)
//!   inside `bind_unified_pool` for closed-loop native static-offset allocation.
//! - Lowers every [`CudaGraphSegment`] into native `cudaStreamBeginCapture` /
//!   `cudaStreamEndCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch` state machines
//!   that release the Python GIL (`Py_BEGIN_ALLOW_THREADS`) on replay.
//! - Calls `ep_pool_enter_scope` and `ep_pool_exit_scope` directly through C function pointers
//!   resolved via `dlsym` from `ep_unified_pool.so`.
//! - Supports arbitrary cluster sizes (no 64-GPU bitmask assumption) using flat device-index
//!   tables and handles symbolic periodic microbatch waves natively in C++.
//!
//! # Academic Background and Formal Definitions
//! - **Ahead-of-Time Schedule Specialization**: Eliminates host interpreter dispatch latency
//!   by specializing the discrete event schedule `Sigma` and memory packing table into static
//!   machine code with hardware-level `cudaGraphExec_t` replay across static regions.
//!
//! # Public API Overview
//! - [`CppAotCodegenBackend`]: Stateless [`CodegenBackend`] implementation.
//!   - [`CppAotCodegenBackend::new`]: Construct backend instance.
//!   - [`CppAotCodegenBackend::generate_plan_code`]: Validate realizability and emit C++20
//!     source plus deterministic fingerprint and `PyInit_ep_plan_<short>` entry symbol.
//!
//! # Example
//! ```rust
//! use execution_plan_core::codegen::CppAotCodegenBackend;
//! use execution_plan_core::traits::CodegenBackend;
//!
//! let backend = CppAotCodegenBackend::new();
//! assert_eq!(backend.name(), "cpp20_aot_native");
//! ```
//!
//! # References
//! - Zheng et al., "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed
//!   Deep Learning," OSDI 2022.
//! - NVIDIA CUDA Programming Guide, "CUDA Graphs" (`cudaStreamBeginCapture`,
//!   `cudaGraphInstantiate`, `cudaGraphLaunch`).

use crate::ir::plan::{CommKind, CompiledPlan, EngineKind, OpKind, PoolRegion};
use crate::ir::topology::ClusterTopology;
use crate::ir::{PlanError, TaskGraph};
use crate::traits::{CodegenBackend, GeneratedArtifact};
use std::collections::HashMap;
use std::fmt::Write as _;

/// Default C++20 + CUDA Runtime native plan code generator.
#[derive(Debug, Default, Clone, Copy)]
pub struct CppAotCodegenBackend;

impl CppAotCodegenBackend {
    /// Create a new `CppAotCodegenBackend`.
    pub fn new() -> Self {
        Self
    }
}

fn sanitize_fingerprint(raw: &str) -> String {
    let mut out = String::with_capacity(16);
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            if out.len() == 16 {
                break;
            }
        }
    }
    if out.is_empty() {
        out.push_str("0000000000000000");
    }
    out
}

fn engine_to_u8(engine: EngineKind) -> u8 {
    match engine {
        EngineKind::Compute => 0,
        EngineKind::P2pForwardChannel => 1,
        EngineKind::P2pBackwardChannel => 2,
        EngineKind::Collective => 3,
        EngineKind::HostD2h => 4,
        EngineKind::HostH2d => 5,
        EngineKind::CpuCompute => 6,
    }
}

fn comm_kind_to_u8(kind: CommKind) -> u8 {
    match kind {
        CommKind::P2pSendRecv => 0,
        CommKind::AllGather => 1,
        CommKind::ReduceScatter => 2,
        CommKind::AllReduce => 3,
        CommKind::AllToAll => 4,
        CommKind::Redistribute => 5,
        CommKind::HostD2h => 6,
        CommKind::HostH2d => 7,
        CommKind::PeerOffloadSend => 8,
        CommKind::PeerOffloadReload => 9,
    }
}

fn opcode_for_comm(kind: CommKind) -> u8 {
    match kind {
        CommKind::P2pSendRecv => 1,
        CommKind::AllGather
        | CommKind::ReduceScatter
        | CommKind::AllReduce
        | CommKind::AllToAll
        | CommKind::Redistribute => 2,
        CommKind::HostD2h | CommKind::HostH2d => 3,
        CommKind::PeerOffloadSend | CommKind::PeerOffloadReload => 4,
    }
}

/// Map a lowered op onto one of the 6 native CUDA stream lanes:
/// `0=compute, 1=all_gather, 2=reduce_scatter, 3=p2p, 4=ep_comm, 5=host_dma`.
fn stream_lane_for_op(engine: EngineKind, kind: &OpKind) -> u8 {
    match kind {
        OpKind::ExecUnit { .. } | OpKind::GlobalSyncBarrier { .. } => match engine {
            EngineKind::HostD2h | EngineKind::HostH2d => 5,
            EngineKind::P2pForwardChannel | EngineKind::P2pBackwardChannel => 3,
            EngineKind::Collective => 1,
            EngineKind::Compute | EngineKind::CpuCompute => 0,
        },
        OpKind::Comm { kind: ck, .. } => match ck {
            CommKind::AllGather => 1,
            CommKind::ReduceScatter | CommKind::AllReduce => 2,
            CommKind::P2pSendRecv | CommKind::PeerOffloadSend | CommKind::PeerOffloadReload => 3,
            CommKind::AllToAll | CommKind::Redistribute => 4,
            CommKind::HostD2h | CommKind::HostH2d => 5,
        },
    }
}

fn pool_region_to_u8(region: PoolRegion) -> u8 {
    match region {
        PoolRegion::LowPersistent => 0,
        PoolRegion::HighLongLivedActivation => 1,
        PoolRegion::ScopedDynamicHole => 2,
    }
}

struct BakedOpRow {
    op_id: u32,
    opcode: u8,
    is_recompute: u8,
    engine_id: u8,
    comm_kind_id: u8,
    stream_id: u8,
    has_cross_stream_consumer: u8,
    unit_id: i32,
    microbatch: i32,
    value_id: i32,
    state_id: i32,
    nbytes: u64,
    dev_offset: u32,
    dev_count: u32,
    dep_offset: u32,
    dep_count: u32,
}

impl CodegenBackend for CppAotCodegenBackend {
    fn name(&self) -> &'static str {
        "cpp20_aot_native"
    }

    fn generate_plan_code(
        &self,
        graph: &TaskGraph,
        topology: &ClusterTopology,
        compiled: &CompiledPlan,
    ) -> Result<GeneratedArtifact, PlanError> {
        graph.validate()?;
        topology.validate()?;
        compiled.plan.validate_shape(graph)?;

        if !compiled.metrics.feasible {
            return Err(PlanError::CodegenUnrealizable(
                "cannot generate native binary for an infeasible CompiledPlan".to_string(),
            ));
        }

        let short_hash = sanitize_fingerprint(&compiled.fingerprint);
        let module_name = format!("ep_plan_{short_hash}");
        let entry_symbol = format!("PyInit_{module_name}");

        let mut op_mb_by_id: HashMap<u32, i32> = HashMap::with_capacity(compiled.timeline.len());
        let mut op_idx_by_id: HashMap<u32, u32> = HashMap::with_capacity(compiled.timeline.len());
        let mut op_stream_ids: Vec<u8> = Vec::with_capacity(compiled.timeline.len());

        for (idx, op) in compiled.timeline.iter().enumerate() {
            let inferred_mb = match &op.kind {
                OpKind::ExecUnit { microbatch, .. } => *microbatch as i32,
                OpKind::Comm { .. } => op
                    .deps
                    .iter()
                    .find_map(|dep_id| op_mb_by_id.get(dep_id).copied().filter(|m| *m >= 0))
                    .unwrap_or(-1),
                OpKind::GlobalSyncBarrier { .. } => -1,
            };
            op_mb_by_id.insert(op.op_id, inferred_mb);
            op_idx_by_id.insert(op.op_id, idx as u32);
            op_stream_ids.push(stream_lane_for_op(op.engine, &op.kind));
        }

        // Flatten inter-op dependency adjacency into `dep_list` (direct timeline indices)
        // and precompute which ops feed a consumer on a different stream/engine.
        let mut dep_list: Vec<u32> = Vec::new();
        let mut dep_spans: Vec<(u32, u32)> = Vec::with_capacity(compiled.timeline.len());
        let mut has_cross_stream_consumer: Vec<u8> = vec![0u8; compiled.timeline.len()];

        for (idx, op) in compiled.timeline.iter().enumerate() {
            let dep_offset = dep_list.len() as u32;
            let cur_stream = op_stream_ids[idx];
            for dep_op_id in &op.deps {
                if let Some(&dep_idx) = op_idx_by_id.get(dep_op_id) {
                    dep_list.push(dep_idx);
                    let dep_idx_usize = dep_idx as usize;
                    if op_stream_ids[dep_idx_usize] != cur_stream
                        || compiled.timeline[dep_idx_usize].engine != op.engine
                    {
                        has_cross_stream_consumer[dep_idx_usize] = 1u8;
                    }
                }
            }
            let dep_count = (dep_list.len() as u32) - dep_offset;
            dep_spans.push((dep_offset, dep_count));
        }

        let mut device_list: Vec<u32> = Vec::new();
        let mut op_rows: Vec<BakedOpRow> = Vec::with_capacity(compiled.timeline.len());

        for (idx, op) in compiled.timeline.iter().enumerate() {
            let dev_offset = device_list.len() as u32;
            let dev_count = op.devices.len() as u32;
            device_list.extend(op.devices.iter().copied());

            let eng_id = engine_to_u8(op.engine);
            let stream_id = op_stream_ids[idx];
            let comm_mb = op_mb_by_id.get(&op.op_id).copied().unwrap_or(-1);
            let (opcode, is_recomp, comm_id, unit_id, mb, val_id, state_id, nbytes) =
                match &op.kind {
                    OpKind::ExecUnit {
                        unit_id,
                        microbatch,
                        is_recompute,
                    } => (
                        0u8,
                        if *is_recompute { 1u8 } else { 0u8 },
                        255u8,
                        *unit_id as i32,
                        *microbatch as i32,
                        -1i32,
                        graph.units[*unit_id as usize]
                            .state_id
                            .map(|s| s as i32)
                            .unwrap_or(-1),
                        0u64,
                    ),
                    OpKind::Comm {
                        kind,
                        value_id,
                        state_id,
                        nbytes,
                        ..
                    } => (
                        opcode_for_comm(*kind),
                        0u8,
                        comm_kind_to_u8(*kind),
                        -1i32,
                        comm_mb,
                        value_id.map(|v| v as i32).unwrap_or(-1),
                        state_id.map(|s| s as i32).unwrap_or(-1),
                        *nbytes,
                    ),
                    OpKind::GlobalSyncBarrier { .. } => {
                        (5u8, 0u8, 255u8, -1i32, -1i32, -1i32, -1i32, 0u64)
                    }
                };

            let (dep_offset, dep_count) = dep_spans[idx];
            op_rows.push(BakedOpRow {
                op_id: op.op_id,
                opcode,
                is_recompute: is_recomp,
                engine_id: eng_id,
                comm_kind_id: comm_id,
                stream_id,
                has_cross_stream_consumer: has_cross_stream_consumer[idx],
                unit_id,
                microbatch: mb,
                value_id: val_id,
                state_id,
                nbytes,
                dev_offset,
                dev_count,
                dep_offset,
                dep_count,
            });
        }

        let num_ops = op_rows.len();
        let num_segments = compiled.plan.schedule.cuda_graph_segments.len();
        let num_devices = compiled.unified_pool_bytes_per_device.len().max(1);
        let num_static_offsets = compiled.memory_offsets.len();
        let num_mbs = graph.wave.num_microbatches;
        let sim_mbs = if graph.wave.is_symbolic_periodic() {
            graph
                .wave
                .warmup_microbatches
                .saturating_add(graph.wave.steady_period)
                .saturating_add(graph.wave.cooldown_microbatches)
        } else {
            num_mbs
        };
        let extra_steady_waves = num_mbs.saturating_sub(sim_mbs);

        let mut src = String::with_capacity(24576 + num_ops * 160 + num_static_offsets * 80);
        let _ = writeln!(
            src,
            "// Auto-generated by execution_plan_core::codegen::CppAotCodegenBackend"
        );
        let _ = writeln!(src, "// Plan fingerprint: {}", compiled.fingerprint);
        let _ = writeln!(src, "#define PY_SSIZE_T_CLEAN");
        let _ = writeln!(src, "#include <Python.h>");
        let _ = writeln!(src, "#include <cuda_runtime.h>");
        let _ = writeln!(src, "#include <dlfcn.h>");
        let _ = writeln!(src, "#include <algorithm>");
        let _ = writeln!(src, "#include <chrono>");
        let _ = writeln!(src, "#include <cstdint>");
        let _ = writeln!(src, "#include <cstring>");
        let _ = writeln!(src, "#include <string>");
        let _ = writeln!(src, "#include <unordered_map>");
        let _ = writeln!(src, "#include <vector>");
        let _ = writeln!(src);
        let _ = writeln!(src, "namespace {{");
        let _ = writeln!(src);
        let _ = writeln!(
            src,
            "typedef int (*EpNativeOpFn)(int32_t op_id, int32_t unit_id, int32_t microbatch, int32_t is_recompute, void* user_ctx, cudaStream_t stream);"
        );
        let _ = writeln!(src);
        let _ = writeln!(src, "struct EpStaticOffsetEntryAbi {{");
        let _ = writeln!(src, "    uint64_t offset_bytes;");
        let _ = writeln!(src, "    uint64_t size_bytes;");
        let _ = writeln!(src, "    int32_t birth_op;");
        let _ = writeln!(src, "    int32_t death_op;");
        let _ = writeln!(src, "    uint8_t region;");
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);
        let _ = writeln!(src, "struct BakedStaticOffset {{");
        let _ = writeln!(src, "    int32_t device;");
        let _ = writeln!(src, "    uint64_t offset_bytes;");
        let _ = writeln!(src, "    uint64_t size_bytes;");
        let _ = writeln!(src, "    int32_t birth_op;");
        let _ = writeln!(src, "    int32_t death_op;");
        let _ = writeln!(src, "    uint8_t region;");
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);
        let _ = writeln!(src, "struct BakedOp {{");
        let _ = writeln!(src, "    uint32_t op_id;");
        let _ = writeln!(src, "    uint8_t opcode;");
        let _ = writeln!(src, "    uint8_t is_recompute;");
        let _ = writeln!(src, "    uint8_t engine_id;");
        let _ = writeln!(src, "    uint8_t comm_kind_id;");
        let _ = writeln!(src, "    uint8_t stream_id;");
        let _ = writeln!(src, "    uint8_t has_cross_stream_consumer;");
        let _ = writeln!(src, "    int32_t unit_id;");
        let _ = writeln!(src, "    int32_t microbatch;");
        let _ = writeln!(src, "    int32_t value_id;");
        let _ = writeln!(src, "    int32_t state_id;");
        let _ = writeln!(src, "    uint64_t nbytes;");
        let _ = writeln!(src, "    uint32_t dev_offset;");
        let _ = writeln!(src, "    uint32_t dev_count;");
        let _ = writeln!(src, "    uint32_t dep_offset;");
        let _ = writeln!(src, "    uint32_t dep_count;");
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);
        let _ = writeln!(src, "struct BakedSegment {{");
        let _ = writeln!(src, "    uint32_t segment_id;");
        let _ = writeln!(src, "    int32_t device;");
        let _ = writeln!(src, "    uint32_t start_op_idx;");
        let _ = writeln!(src, "    uint32_t end_op_idx;");
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);

        let _ = writeln!(
            src,
            "static constexpr const char* kPlanFingerprint = \"{}\";",
            compiled.fingerprint
        );
        let _ = writeln!(src, "static constexpr uint32_t kNumOps = {num_ops};");
        let _ = writeln!(src, "static constexpr uint32_t kNumSegments = {num_segments};");
        let _ = writeln!(src, "static constexpr uint32_t kNumDevices = {num_devices};");
        let _ = writeln!(
            src,
            "static constexpr uint32_t kNumStreams = 6; // 0=compute, 1=all_gather, 2=reduce_scatter, 3=p2p, 4=ep_comm, 5=host_dma"
        );
        let _ = writeln!(
            src,
            "static constexpr uint32_t kNumStaticOffsets = {num_static_offsets};"
        );
        let _ = writeln!(src, "static constexpr uint32_t kNumMicrobatches = {num_mbs};");
        let _ = writeln!(
            src,
            "static constexpr uint32_t kExtraSteadyWaves = {extra_steady_waves};"
        );
        let _ = writeln!(
            src,
            "static constexpr uint32_t kWarmupMbs = {};",
            graph.wave.warmup_microbatches
        );
        let _ = writeln!(src);

        // Emit flat device index table.
        let _ = writeln!(src, "static constexpr uint32_t kOpDeviceList[] = {{");
        if device_list.is_empty() {
            let _ = writeln!(src, "    0u");
        } else {
            for chunk in device_list.chunks(16) {
                let _ = write!(src, "    ");
                for dev in chunk {
                    let _ = write!(src, "{dev}u, ");
                }
                let _ = writeln!(src);
            }
        }
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);

        // Emit flat inter-op dependency index table (`kOpDeps[]`).
        let _ = writeln!(src, "static constexpr uint32_t kOpDeps[] = {{");
        if dep_list.is_empty() {
            let _ = writeln!(src, "    0u");
        } else {
            for chunk in dep_list.chunks(16) {
                let _ = write!(src, "    ");
                for dep_idx in chunk {
                    let _ = write!(src, "{dep_idx}u, ");
                }
                let _ = writeln!(src);
            }
        }
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);

        // Emit unified pool bytes per device.
        let _ = writeln!(src, "static constexpr uint64_t kUnifiedPoolBytes[] = {{");
        if compiled.unified_pool_bytes_per_device.is_empty() {
            let _ = writeln!(src, "    0ULL");
        } else {
            for bytes in &compiled.unified_pool_bytes_per_device {
                let _ = writeln!(src, "    {bytes}ULL,");
            }
        }
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);

        // Emit compile-time 2D strip-packed static memory offset table (`kStaticOffsets[]`).
        let _ = writeln!(src, "static constexpr BakedStaticOffset kStaticOffsets[] = {{");
        if compiled.memory_offsets.is_empty() {
            let _ = writeln!(src, "    {{-1, 0ULL, 0ULL, -1, -1, 0u}}");
        } else {
            for off in &compiled.memory_offsets {
                let _ = writeln!(
                    src,
                    "    {{{}, {}ULL, {}ULL, {}, {}, {}u}},",
                    off.device as i32,
                    off.offset_bytes,
                    off.size_bytes,
                    off.birth_op as i32,
                    off.death_op as i32,
                    pool_region_to_u8(off.region),
                );
            }
        }
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);

        // Emit static timeline op table.
        let _ = writeln!(src, "static constexpr BakedOp kTimelineOps[] = {{");
        if op_rows.is_empty() {
            let _ = writeln!(
                src,
                "    {{0u, 5u, 0u, 0u, 255u, 0u, 0u, -1, -1, -1, -1, 0ULL, 0u, 0u, 0u, 0u}}"
            );
        } else {
            for row in &op_rows {
                let _ = writeln!(
                    src,
                    "    {{{}u, {}u, {}u, {}u, {}u, {}u, {}u, {}, {}, {}, {}, {}ULL, {}u, {}u, {}u, {}u}},",
                    row.op_id,
                    row.opcode,
                    row.is_recompute,
                    row.engine_id,
                    row.comm_kind_id,
                    row.stream_id,
                    row.has_cross_stream_consumer,
                    row.unit_id,
                    row.microbatch,
                    row.value_id,
                    row.state_id,
                    row.nbytes,
                    row.dev_offset,
                    row.dev_count,
                    row.dep_offset,
                    row.dep_count,
                );
            }
        }
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);

        // Emit static CUDA Graph segment table.
        let _ = writeln!(src, "static constexpr BakedSegment kCgSegments[] = {{");
        if compiled.plan.schedule.cuda_graph_segments.is_empty() {
            let _ = writeln!(src, "    {{0u, -1, 0u, 0u}}");
        } else {
            for seg in &compiled.plan.schedule.cuda_graph_segments {
                let _ = writeln!(
                    src,
                    "    {{{}u, {}, {}u, {}u}},",
                    seg.segment_id, seg.device, seg.start_op_idx, seg.end_op_idx
                );
            }
        }
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);

        // Emit runtime state: multi-stream event slots, native C++ op registry,
        // pre-boxed PyLong argument tables, CUDA graph handles, and unified pool hooks.
        src.push_str(
            r#"using PoolEnterFn = void (*)(int32_t);
using PoolExitFn = void (*)(int32_t, cudaStream_t);
using PoolBindStaticFn = int (*)(int, const EpStaticOffsetEntryAbi*, size_t);

struct CapturedSegment {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool captured = false;
};

struct PreboxedOpArgs {
    PyObject* args[9] = {nullptr};
};

struct NativeOpBinding {
    EpNativeOpFn fn = nullptr;
    void* ctx = nullptr;
};

struct StepTelemetry {
    double host_dispatch_us = 0.0;
    uint64_t ops_dispatched = 0;
    uint64_t native_ops_dispatched = 0;
    uint64_t python_ops_dispatched = 0;
    uint64_t cg_replays = 0;
    uint64_t cross_stream_waits = 0;
    uint64_t events_recorded = 0;
};

static std::vector<CapturedSegment> g_segments;
static std::vector<PreboxedOpArgs> g_preboxed_ops;
static bool g_preboxed_ready = false;
static cudaStream_t g_engine_streams[kNumStreams] = {nullptr};
static std::vector<cudaEvent_t> g_op_events;
static std::vector<uint8_t> g_op_event_recorded;
static std::vector<NativeOpBinding> g_native_ops;
static StepTelemetry g_last_step_stats{};
static PoolEnterFn g_pool_enter = nullptr;
static PoolExitFn g_pool_exit = nullptr;
static PoolBindStaticFn g_pool_bind_static = nullptr;
static void* g_pool_dl_handle = nullptr;

static bool op_includes_rank(const BakedOp& op, int32_t rank) {
    if (op.dev_count == 0) {
        return true;
    }
    for (uint32_t i = 0; i < op.dev_count; ++i) {
        if (static_cast<int32_t>(kOpDeviceList[op.dev_offset + i]) == rank) {
            return true;
        }
    }
    return false;
}

static inline cudaStream_t resolve_op_stream(const BakedOp& op, cudaStream_t default_stream) {
    if (op.stream_id < kNumStreams && g_engine_streams[op.stream_id] != nullptr) {
        return g_engine_streams[op.stream_id];
    }
    return default_stream;
}

static bool ensure_preboxed_ops() {
    if (g_preboxed_ready) {
        return true;
    }
    g_preboxed_ops.resize(kNumOps);
    for (uint32_t i = 0; i < kNumOps; ++i) {
        const BakedOp& op = kTimelineOps[i];
        g_preboxed_ops[i].args[0] = PyLong_FromUnsignedLong(op.op_id);
        g_preboxed_ops[i].args[1] = PyLong_FromUnsignedLong(op.opcode);
        g_preboxed_ops[i].args[2] = PyLong_FromLong(op.unit_id);
        g_preboxed_ops[i].args[3] = PyLong_FromLong(op.microbatch);
        g_preboxed_ops[i].args[4] = PyLong_FromLong(op.value_id);
        g_preboxed_ops[i].args[5] = PyLong_FromLong(op.state_id);
        g_preboxed_ops[i].args[6] = PyLong_FromUnsignedLong(op.is_recompute);
        g_preboxed_ops[i].args[7] = PyLong_FromUnsignedLong(op.comm_kind_id);
        g_preboxed_ops[i].args[8] = PyLong_FromUnsignedLong(op.engine_id);
        for (int a = 0; a < 9; ++a) {
            if (g_preboxed_ops[i].args[a] == nullptr) {
                return false;
            }
        }
    }
    g_segments.resize(kNumSegments);
    g_op_events.assign(kNumOps, nullptr);
    g_op_event_recorded.assign(kNumOps, 0u);
    g_preboxed_ready = true;
    return true;
}

static void destroy_all_op_events() {
    for (cudaEvent_t& ev : g_op_events) {
        if (ev != nullptr) {
            cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    std::fill(g_op_event_recorded.begin(), g_op_event_recorded.end(), 0u);
}

static void destroy_all_cuda_graphs() {
    for (auto& seg : g_segments) {
        if (seg.exec != nullptr) {
            cudaGraphExecDestroy(seg.exec);
            seg.exec = nullptr;
        }
        if (seg.graph != nullptr) {
            cudaGraphDestroy(seg.graph);
            seg.graph = nullptr;
        }
        seg.captured = false;
    }
    destroy_all_op_events();
}

static int find_segment_starting_at(uint32_t op_idx, int32_t rank) {
    for (uint32_t s = 0; s < kNumSegments; ++s) {
        if (kCgSegments[s].device == rank && kCgSegments[s].start_op_idx == op_idx) {
            return static_cast<int>(s);
        }
    }
    return -1;
}

// Called with Python GIL released. Emits native `cudaStreamWaitEvent` on `cur_stream`
// for every upstream dependency of `op_idx` that ran on a different engine/stream.
static cudaError_t wait_cross_stream_deps_nogil(
    uint32_t op_idx,
    cudaStream_t cur_stream,
    cudaStream_t default_stream,
    StepTelemetry& stats
) {
    if (cur_stream == nullptr) {
        return cudaSuccess;
    }
    const BakedOp& op = kTimelineOps[op_idx];
    for (uint32_t k = 0; k < op.dep_count; ++k) {
        const uint32_t dep_idx = kOpDeps[op.dep_offset + k];
        if (dep_idx >= kNumOps || g_op_event_recorded[dep_idx] == 0u) {
            continue;
        }
        cudaEvent_t dep_ev = g_op_events[dep_idx];
        if (dep_ev == nullptr) {
            continue;
        }
        const BakedOp& dep_op = kTimelineOps[dep_idx];
        const cudaStream_t dep_stream = resolve_op_stream(dep_op, default_stream);
        if (dep_op.stream_id != op.stream_id || dep_op.engine_id != op.engine_id ||
            dep_stream != cur_stream) {
            const cudaError_t err = cudaStreamWaitEvent(cur_stream, dep_ev, 0);
            if (err != cudaSuccess) {
                return err;
            }
            stats.cross_stream_waits += 1;
        }
    }
    return cudaSuccess;
}

// Called with Python GIL released. Records `g_op_events[op_idx]` on `cur_stream`
// whenever `op_idx` runs on a non-default stream or has cross-engine consumers.
static cudaError_t record_op_event_nogil(
    uint32_t op_idx,
    cudaStream_t cur_stream,
    StepTelemetry& stats
) {
    if (cur_stream == nullptr || op_idx >= kNumOps) {
        return cudaSuccess;
    }
    const BakedOp& op = kTimelineOps[op_idx];
    if (op.stream_id == 0u && op.has_cross_stream_consumer == 0u) {
        return cudaSuccess;
    }
    if (g_op_events[op_idx] == nullptr) {
        const cudaError_t c_err = cudaEventCreateWithFlags(
            &g_op_events[op_idx], cudaEventDisableTiming
        );
        if (c_err != cudaSuccess) {
            return c_err;
        }
    }
    const cudaError_t r_err = cudaEventRecord(g_op_events[op_idx], cur_stream);
    if (r_err != cudaSuccess) {
        return r_err;
    }
    g_op_event_recorded[op_idx] = 1u;
    stats.events_recorded += 1;
    return cudaSuccess;
}

static bool dispatch_single_op(
    PyObject* dispatch_fn,
    uint32_t op_idx,
    int32_t mb_override,
    cudaStream_t default_stream,
    bool in_graph_capture,
    StepTelemetry& stats
) {
    const BakedOp& op = kTimelineOps[op_idx];
    const cudaStream_t cur_stream =
        in_graph_capture ? default_stream : resolve_op_stream(op, default_stream);
    const int32_t effective_mb = (mb_override >= 0) ? mb_override : op.microbatch;

    // Zero-Python-callback steady-state fast path: invoke registered native C++ op
    // directly with Python GIL released across event waits, pool scope, op, and record.
    if (op.opcode == 0u && op.unit_id >= 0 &&
        static_cast<size_t>(op.unit_id) < g_native_ops.size() &&
        g_native_ops[static_cast<size_t>(op.unit_id)].fn != nullptr) {
        const NativeOpBinding binding = g_native_ops[static_cast<size_t>(op.unit_id)];
        cudaError_t wait_err = cudaSuccess;
        cudaError_t rec_err = cudaSuccess;
        int native_rc = 0;

        Py_BEGIN_ALLOW_THREADS
        if (!in_graph_capture) {
            wait_err = wait_cross_stream_deps_nogil(op_idx, cur_stream, default_stream, stats);
        }
        if (wait_err == cudaSuccess) {
            if (g_pool_enter != nullptr) {
                g_pool_enter(static_cast<int32_t>(op.op_id));
            }
            native_rc = binding.fn(
                static_cast<int32_t>(op.op_id),
                op.unit_id,
                effective_mb,
                static_cast<int32_t>(op.is_recompute),
                binding.ctx,
                cur_stream
            );
            if (g_pool_exit != nullptr) {
                g_pool_exit(static_cast<int32_t>(op.op_id), cur_stream);
            }
            if (native_rc == 0 && !in_graph_capture) {
                rec_err = record_op_event_nogil(op_idx, cur_stream, stats);
            }
        }
        Py_END_ALLOW_THREADS

        if (wait_err != cudaSuccess) {
            PyErr_Format(
                PyExc_RuntimeError,
                "cudaStreamWaitEvent failed before native op_id=%u: %s",
                op.op_id,
                cudaGetErrorString(wait_err)
            );
            return false;
        }
        if (native_rc != 0) {
            PyErr_Format(
                PyExc_RuntimeError,
                "Native op callback failed for op_id=%u unit_id=%d with rc=%d.",
                op.op_id,
                op.unit_id,
                native_rc
            );
            return false;
        }
        if (rec_err != cudaSuccess) {
            PyErr_Format(
                PyExc_RuntimeError,
                "cudaEventRecord failed after native op_id=%u: %s",
                op.op_id,
                cudaGetErrorString(rec_err)
            );
            return false;
        }
        stats.native_ops_dispatched += 1;
        return true;
    }

    if (dispatch_fn == nullptr || dispatch_fn == Py_None) {
        PyErr_Format(
            PyExc_TypeError,
            "dispatch_fn is None for op_id=%u (opcode=%u, unit_id=%d) with no native op registered.",
            op.op_id,
            static_cast<unsigned>(op.opcode),
            op.unit_id
        );
        return false;
    }

    if (!in_graph_capture && cur_stream != nullptr && op.dep_count > 0u) {
        cudaError_t wait_err = cudaSuccess;
        Py_BEGIN_ALLOW_THREADS
        wait_err = wait_cross_stream_deps_nogil(op_idx, cur_stream, default_stream, stats);
        Py_END_ALLOW_THREADS
        if (wait_err != cudaSuccess) {
            PyErr_Format(
                PyExc_RuntimeError,
                "cudaStreamWaitEvent failed before op_id=%u: %s",
                op.op_id,
                cudaGetErrorString(wait_err)
            );
            return false;
        }
    }

    if (g_pool_enter != nullptr) {
        g_pool_enter(static_cast<int32_t>(op.op_id));
    }

    PyObject* call_args[9];
    for (int a = 0; a < 9; ++a) {
        call_args[a] = g_preboxed_ops[op_idx].args[a];
    }
    PyObject* owned_mb = nullptr;
    if (mb_override >= 0 && mb_override != op.microbatch) {
        owned_mb = PyLong_FromLong(mb_override);
        if (owned_mb == nullptr) {
            if (g_pool_exit != nullptr) {
                g_pool_exit(static_cast<int32_t>(op.op_id), cur_stream);
            }
            return false;
        }
        call_args[3] = owned_mb;
    }

    PyObject* ret = PyObject_Vectorcall(dispatch_fn, call_args, 9, nullptr);
    Py_XDECREF(owned_mb);

    if (g_pool_exit != nullptr) {
        g_pool_exit(static_cast<int32_t>(op.op_id), cur_stream);
    }

    if (ret == nullptr) {
        return false;
    }
    Py_DECREF(ret);

    if (!in_graph_capture && cur_stream != nullptr &&
        (op.stream_id != 0u || op.has_cross_stream_consumer != 0u)) {
        cudaError_t rec_err = cudaSuccess;
        Py_BEGIN_ALLOW_THREADS
        rec_err = record_op_event_nogil(op_idx, cur_stream, stats);
        Py_END_ALLOW_THREADS
        if (rec_err != cudaSuccess) {
            PyErr_Format(
                PyExc_RuntimeError,
                "cudaEventRecord failed after op_id=%u: %s",
                op.op_id,
                cudaGetErrorString(rec_err)
            );
            return false;
        }
    }

    stats.python_ops_dispatched += 1;
    return true;
}

static void bind_baked_static_offsets_to_pool(int32_t rank_filter, int32_t local_device) {
    if (g_pool_bind_static == nullptr || kNumStaticOffsets == 0u) {
        return;
    }
    std::unordered_map<int32_t, std::vector<EpStaticOffsetEntryAbi>> by_dev;
    for (uint32_t i = 0; i < kNumStaticOffsets; ++i) {
        const BakedStaticOffset& s = kStaticOffsets[i];
        if (s.device < 0) {
            continue;
        }
        if (rank_filter >= 0 && s.device != rank_filter) {
            continue;
        }
        EpStaticOffsetEntryAbi entry{};
        entry.offset_bytes = s.offset_bytes;
        entry.size_bytes = s.size_bytes;
        entry.birth_op = s.birth_op;
        entry.death_op = s.death_op;
        entry.region = s.region;
        const int32_t target_dev = (rank_filter >= 0 && local_device >= 0) ? local_device : s.device;
        by_dev[target_dev].push_back(entry);
    }
    for (const auto& kv : by_dev) {
        if (!kv.second.empty()) {
            g_pool_bind_static(kv.first, kv.second.data(), kv.second.size());
        }
    }
}

static PyObject* py_bind_unified_pool(PyObject* /*self*/, PyObject* args) {
    const char* so_path = nullptr;
    int32_t rank_filter = -1;
    int32_t local_device = -1;
    if (!PyArg_ParseTuple(args, "s|ii", &so_path, &rank_filter, &local_device)) {
        return nullptr;
    }
    if (g_pool_dl_handle != nullptr) {
        dlclose(g_pool_dl_handle);
        g_pool_dl_handle = nullptr;
        g_pool_enter = nullptr;
        g_pool_exit = nullptr;
        g_pool_bind_static = nullptr;
    }
    g_pool_dl_handle = dlopen(so_path, RTLD_NOW | RTLD_GLOBAL);
    if (g_pool_dl_handle == nullptr) {
        PyErr_Format(PyExc_RuntimeError, "dlopen(%s) failed: %s", so_path, dlerror());
        return nullptr;
    }
    g_pool_enter = reinterpret_cast<PoolEnterFn>(dlsym(g_pool_dl_handle, "ep_pool_enter_scope"));
    g_pool_exit = reinterpret_cast<PoolExitFn>(dlsym(g_pool_dl_handle, "ep_pool_exit_scope"));
    g_pool_bind_static = reinterpret_cast<PoolBindStaticFn>(
        dlsym(g_pool_dl_handle, "ep_pool_bind_static_plan")
    );
    if (g_pool_enter == nullptr || g_pool_exit == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "Unified pool symbols missing from shared library.");
        return nullptr;
    }
    bind_baked_static_offsets_to_pool(rank_filter, local_device);
    Py_RETURN_NONE;
}

static PyObject* py_register_engine_stream(PyObject* /*self*/, PyObject* args) {
    int32_t engine_id = 0;
    unsigned long long stream_ptr_raw = 0;
    if (!PyArg_ParseTuple(args, "iK", &engine_id, &stream_ptr_raw)) {
        return nullptr;
    }
    if (engine_id < 0 || static_cast<uint32_t>(engine_id) >= kNumStreams) {
        PyErr_Format(
            PyExc_ValueError,
            "engine_id must be in [0, %u), got %d.",
            kNumStreams,
            engine_id
        );
        return nullptr;
    }
    g_engine_streams[engine_id] = reinterpret_cast<cudaStream_t>(stream_ptr_raw);
    Py_RETURN_NONE;
}

static PyObject* py_clear_engine_streams(PyObject* /*self*/, PyObject* /*args*/) {
    for (uint32_t i = 0; i < kNumStreams; ++i) {
        g_engine_streams[i] = nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_register_native_op(PyObject* /*self*/, PyObject* args) {
    int32_t unit_id = -1;
    unsigned long long fn_ptr_raw = 0;
    unsigned long long ctx_ptr_raw = 0;
    if (!PyArg_ParseTuple(args, "iK|K", &unit_id, &fn_ptr_raw, &ctx_ptr_raw)) {
        return nullptr;
    }
    if (unit_id < 0 || unit_id >= 1048576) {
        PyErr_Format(
            PyExc_ValueError,
            "unit_id must be in [0, 1048576), got %d.",
            unit_id
        );
        return nullptr;
    }
    const size_t uid = static_cast<size_t>(unit_id);
    if (uid >= g_native_ops.size()) {
        g_native_ops.resize(uid + 1);
    }
    g_native_ops[uid].fn = reinterpret_cast<EpNativeOpFn>(fn_ptr_raw);
    g_native_ops[uid].ctx = reinterpret_cast<void*>(ctx_ptr_raw);
    Py_RETURN_NONE;
}

static PyObject* py_clear_native_ops(PyObject* /*self*/, PyObject* /*args*/) {
    g_native_ops.clear();
    Py_RETURN_NONE;
}

static PyObject* py_execute_step(PyObject* /*self*/, PyObject* args) {
    int32_t rank = 0;
    unsigned long long stream_ptr_raw = 0;
    PyObject* dispatch_fn = nullptr;
    int enable_cuda_graphs = 1;
    if (!PyArg_ParseTuple(
            args,
            "iKO|p",
            &rank,
            &stream_ptr_raw,
            &dispatch_fn,
            &enable_cuda_graphs
        )) {
        return nullptr;
    }
    if (dispatch_fn != Py_None && !PyCallable_Check(dispatch_fn)) {
        PyErr_SetString(PyExc_TypeError, "dispatch_fn must be callable or None.");
        return nullptr;
    }
    if (!ensure_preboxed_ops()) {
        return nullptr;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr_raw);
    std::fill(g_op_event_recorded.begin(), g_op_event_recorded.end(), 0u);
    auto t0 = std::chrono::steady_clock::now();
    StepTelemetry stats{};

    uint32_t idx = 0;
    while (idx < kNumOps) {
        if (enable_cuda_graphs && stream != nullptr) {
            int seg_idx = find_segment_starting_at(idx, rank);
            if (seg_idx >= 0) {
                const BakedSegment& seg_desc = kCgSegments[seg_idx];
                CapturedSegment& seg = g_segments[seg_idx];
                if (seg.captured) {
                    cudaError_t err = cudaSuccess;
                    Py_BEGIN_ALLOW_THREADS
                    err = cudaGraphLaunch(seg.exec, stream);
                    Py_END_ALLOW_THREADS
                    if (err != cudaSuccess) {
                        PyErr_Format(
                            PyExc_RuntimeError,
                            "cudaGraphLaunch failed for segment %u: %s",
                            seg_desc.segment_id,
                            cudaGetErrorString(err)
                        );
                        return nullptr;
                    }
                    stats.cg_replays += 1;
                    stats.ops_dispatched += (seg_desc.end_op_idx - seg_desc.start_op_idx + 1);
                    idx = seg_desc.end_op_idx + 1;
                    continue;
                }

                // Capture static CUDA Graph segment on first steady-state step, then launch.
                cudaError_t cap_err = cudaStreamBeginCapture(
                    stream,
                    cudaStreamCaptureModeThreadLocal
                );
                if (cap_err != cudaSuccess) {
                    PyErr_Format(
                        PyExc_RuntimeError,
                        "cudaStreamBeginCapture failed for segment %u: %s",
                        seg_desc.segment_id,
                        cudaGetErrorString(cap_err)
                    );
                    return nullptr;
                }
                bool ok = true;
                for (uint32_t j = seg_desc.start_op_idx; j <= seg_desc.end_op_idx && j < kNumOps; ++j) {
                    if (op_includes_rank(kTimelineOps[j], rank)) {
                        if (!dispatch_single_op(dispatch_fn, j, -1, stream, /*in_graph_capture=*/true, stats)) {
                            ok = false;
                            break;
                        }
                        stats.ops_dispatched += 1;
                    }
                }
                cudaError_t end_err = cudaStreamEndCapture(stream, &seg.graph);
                if (!ok) {
                    if (seg.graph != nullptr) {
                        cudaGraphDestroy(seg.graph);
                        seg.graph = nullptr;
                    }
                    return nullptr;
                }
                if (end_err != cudaSuccess || seg.graph == nullptr) {
                    PyErr_Format(
                        PyExc_RuntimeError,
                        "cudaStreamEndCapture failed for segment %u: %s",
                        seg_desc.segment_id,
                        cudaGetErrorString(end_err)
                    );
                    return nullptr;
                }
                cudaError_t inst_err = cudaGraphInstantiate(&seg.exec, seg.graph, 0);
                if (inst_err != cudaSuccess) {
                    cudaGraphDestroy(seg.graph);
                    seg.graph = nullptr;
                    PyErr_Format(
                        PyExc_RuntimeError,
                        "cudaGraphInstantiate failed for segment %u: %s",
                        seg_desc.segment_id,
                        cudaGetErrorString(inst_err)
                    );
                    return nullptr;
                }
                seg.captured = true;
                cudaError_t launch_err = cudaSuccess;
                Py_BEGIN_ALLOW_THREADS
                launch_err = cudaGraphLaunch(seg.exec, stream);
                Py_END_ALLOW_THREADS
                if (launch_err != cudaSuccess) {
                    PyErr_Format(
                        PyExc_RuntimeError,
                        "initial cudaGraphLaunch failed for segment %u: %s",
                        seg_desc.segment_id,
                        cudaGetErrorString(launch_err)
                    );
                    return nullptr;
                }
                stats.cg_replays += 1;
                idx = seg_desc.end_op_idx + 1;
                continue;
            }
        }

        if (op_includes_rank(kTimelineOps[idx], rank)) {
            if (!dispatch_single_op(dispatch_fn, idx, -1, stream, /*in_graph_capture=*/false, stats)) {
                return nullptr;
            }
            stats.ops_dispatched += 1;
        }
        idx += 1;
    }

    // Symbolic periodic steady-state wave loop for large microbatch counts.
    // Replays both compute units (opcode 0) and their paired microbatch-scoped P2P /
    // host-offload / peer-offload communications (opcodes 1, 3, 4) with remapped `actual_mb`.
    if (kExtraSteadyWaves > 0) {
        const int32_t template_mb = static_cast<int32_t>(kWarmupMbs);
        for (uint32_t wave = 0; wave < kExtraSteadyWaves; ++wave) {
            const int32_t actual_mb = static_cast<int32_t>(kNumMicrobatches - kExtraSteadyWaves + wave);
            for (uint32_t j = 0; j < kNumOps; ++j) {
                const uint8_t opc = kTimelineOps[j].opcode;
                const bool is_mb_scoped = (opc == 0 || opc == 1 || opc == 3 || opc == 4);
                if (is_mb_scoped && kTimelineOps[j].microbatch == template_mb &&
                    op_includes_rank(kTimelineOps[j], rank)) {
                    if (!dispatch_single_op(dispatch_fn, j, actual_mb, stream, /*in_graph_capture=*/false, stats)) {
                        return nullptr;
                    }
                    stats.ops_dispatched += 1;
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    stats.host_dispatch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    g_last_step_stats = stats;
    return Py_BuildValue("(dKK)", stats.host_dispatch_us, stats.ops_dispatched, stats.cg_replays);
}

static PyObject* py_get_last_step_stats(PyObject* /*self*/, PyObject* /*args*/) {
    return Py_BuildValue(
        "{s:d,s:K,s:K,s:K,s:K,s:K,s:K}",
        "host_dispatch_us", g_last_step_stats.host_dispatch_us,
        "ops_dispatched", g_last_step_stats.ops_dispatched,
        "native_ops_dispatched", g_last_step_stats.native_ops_dispatched,
        "python_ops_dispatched", g_last_step_stats.python_ops_dispatched,
        "cg_replays", g_last_step_stats.cg_replays,
        "cross_stream_waits", g_last_step_stats.cross_stream_waits,
        "events_recorded", g_last_step_stats.events_recorded
    );
}

static PyObject* py_reset_cuda_graphs(PyObject* /*self*/, PyObject* /*args*/) {
    destroy_all_cuda_graphs();
    Py_RETURN_NONE;
}

static PyObject* py_plan_metadata(PyObject* /*self*/, PyObject* /*args*/) {
    PyObject* pool_list = PyList_New(kNumDevices);
    if (pool_list == nullptr) {
        return nullptr;
    }
    for (uint32_t d = 0; d < kNumDevices; ++d) {
        PyList_SET_ITEM(pool_list, d, PyLong_FromUnsignedLongLong(kUnifiedPoolBytes[d]));
    }
    PyObject* dict = Py_BuildValue(
        "{s:s,s:I,s:I,s:I,s:I,s:I,s:I,s:O}",
        "fingerprint", kPlanFingerprint,
        "num_ops", kNumOps,
        "num_segments", kNumSegments,
        "num_devices", kNumDevices,
        "num_streams", kNumStreams,
        "num_static_offsets", kNumStaticOffsets,
        "num_microbatches", kNumMicrobatches,
        "unified_pool_bytes_per_device", pool_list
    );
    Py_DECREF(pool_list);
    return dict;
}

static PyMethodDef kModuleMethods[] = {
    {"bind_unified_pool", py_bind_unified_pool, METH_VARARGS,
     "Bind C scope hooks and compile-time static memory offsets into ep_unified_pool.so."},
    {"register_engine_stream", py_register_engine_stream, METH_VARARGS,
     "Register a native cudaStream_t handle for engine stream lane [0..kNumStreams)."},
    {"clear_engine_streams", py_clear_engine_streams, METH_NOARGS,
     "Clear all registered per-engine CUDA stream handles."},
    {"register_native_op", py_register_native_op, METH_VARARGS,
     "Register a native C++ EpNativeOpFn callback for direct GIL-released dispatch by unit_id."},
    {"clear_native_ops", py_clear_native_ops, METH_NOARGS,
     "Clear all registered native C++ op callbacks."},
    {"execute_step", py_execute_step, METH_VARARGS,
     "Execute one compiled training step natively with multi-stream events, native ops, and CUDA Graph replay."},
    {"get_last_step_stats", py_get_last_step_stats, METH_NOARGS,
     "Return detailed native dispatch and multi-stream event telemetry for the last execute_step call."},
    {"reset_cuda_graphs", py_reset_cuda_graphs, METH_NOARGS,
     "Destroy all captured cudaGraphExec_t handles and cached op CUDA events."},
    {"plan_metadata", py_plan_metadata, METH_NOARGS,
     "Return compile-time baked plan metadata."},
    {nullptr, nullptr, 0, nullptr}
};

}  // namespace
"#,
        );

        let _ = writeln!(src);
        let _ = writeln!(src, "static struct PyModuleDef kModuleDef = {{");
        let _ = writeln!(src, "    PyModuleDef_HEAD_INIT,");
        let _ = writeln!(src, "    \"{module_name}\",");
        let _ = writeln!(src, "    \"Compiled native execution plan module.\",");
        let _ = writeln!(src, "    -1,");
        let _ = writeln!(src, "    kModuleMethods,");
        let _ = writeln!(src, "    nullptr,");
        let _ = writeln!(src, "    nullptr,");
        let _ = writeln!(src, "    nullptr,");
        let _ = writeln!(src, "    nullptr");
        let _ = writeln!(src, "}};");
        let _ = writeln!(src);
        let _ = writeln!(src, "PyMODINIT_FUNC {entry_symbol}(void) {{");
        let _ = writeln!(src, "    return PyModule_Create(&kModuleDef);");
        let _ = writeln!(src, "}}");

        Ok(GeneratedArtifact {
            backend_name: self.name().to_string(),
            plan_fingerprint: compiled.fingerprint.clone(),
            file_extension: "cpp".to_string(),
            source_code: src,
            entry_symbol,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::plan::{
        BlockCompileMode, BlockParallelSpec, BottleneckKind, BottleneckReport, CudaGraphSegment,
        EdgeLayoutSpec, EvalMetrics, MemoryOffset, PlanState, ScheduleSpec, ScheduledOp,
        SlackInsertionPolicy, StateResidency, UnitBinding, ValueLifecycle,
    };
    use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
    use crate::ir::{
        ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PrecisionSpec, StateSpec,
        ValueKind, ValueSpec, WaveTemplate,
    };

    #[test]
    fn test_cpp_aot_codegen_emits_v3_multistream_native_ops_and_static_offsets() {
        let graph = TaskGraph {
            units: vec![ExecUnit {
                id: 0,
                archetype_id: 0,
                fqn: "layers.0".to_string(),
                kind: ExecUnitKind::Forward,
                layer_id: 0,
                loop_iter: 0,
                state_id: Some(0),
                paired_forward: None,
                inputs: vec![],
                outputs: vec![0],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            }],
            values: vec![ValueSpec {
                id: 0,
                name: "act0".to_string(),
                kind: ValueKind::Transient,
                producer: Some(0),
                consumers: vec![],
                shape: vec![1, 1024, 512],
                dtype_bytes: 2,
                nbytes: 1 << 20,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            }],
            states: vec![StateSpec {
                id: 0,
                name: "w0".to_string(),
                param_bytes: 4 << 20,
                grad_bytes: 4 << 20,
                opt_bytes: 8 << 20,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![0],
                expert_param_bytes: 0,
            }],
            archetypes: vec![ArchetypeSpec {
                id: 0,
                name: "Block".to_string(),
                is_moe: false,
                num_experts: 0,
                top_k: 0,
                remat_modes: vec!["none".to_string()],
                precision: PrecisionSpec::bf16(),
            }],
            wave: WaveTemplate::new(1, 32),
            shape_bucket_key: "B1_S1024_D512".to_string(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        };
        let topo = ClusterTopology::single_node_nvswitch(2, 80 * (1u64 << 30));
        let plan = PlanState {
            seed_name: "v3_test".to_string(),
            unit_bindings: vec![UnitBinding {
                devices: vec![0],
                parallel: BlockParallelSpec::local(),
                compile_mode: BlockCompileMode::AotInductorCudaGraph,
            }],
            edge_layouts: vec![EdgeLayoutSpec::default()],
            state_residencies: vec![StateResidency::single_resident(0, 0)],
            value_lifecycles: vec![ValueLifecycle::Keep],
            schedule: ScheduleSpec {
                unit_priority: vec![10],
                mb_priority_slope: 1,
                max_active_microbatches: 1,
                defer_backward_weight: false,
                slack_insertion_policy: SlackInsertionPolicy::WorkConserving,
                staggered_optimizer: false,
                cuda_graph_segments: vec![CudaGraphSegment {
                    segment_id: 0,
                    device: 0,
                    start_op_idx: 0,
                    end_op_idx: 0,
                }],
            },
        };
        let compiled = CompiledPlan {
            fingerprint: "deadbeef01234567".to_string(),
            plan,
            metrics: EvalMetrics {
                feasible: true,
                deterministic_step_us: 100.0,
                expected_step_us: 100.0,
                std_step_us: 0.0,
                p95_step_us: 100.0,
                cvar95_step_us: 100.0,
                objective_us: 100.0,
                per_device_peak_bytes: vec![16 << 20, 0],
                per_device_peak_breakdown: vec![Default::default(); 2],
                per_device_compute_us: vec![100.0, 0.0],
                per_device_comm_us: vec![0.0, 0.0],
                bottleneck: BottleneckReport {
                    kind: BottleneckKind::ComputeImbalance,
                    critical_device: 0,
                    lightest_device: 1,
                    critical_unit_ids: vec![0],
                    congested_link_ids: vec![],
                    memory_peak_device: 0,
                    memory_peak_bytes: 16 << 20,
                    memory_limit_bytes: 80 * (1u64 << 30),
                    exposed_comm_us: 0.0,
                    compute_imbalance_ratio: 1.0,
                    bubble_fraction: 0.0,
                },
            },
            timeline: vec![
                ScheduledOp {
                    op_id: 0,
                    kind: OpKind::Comm {
                        kind: CommKind::AllGather,
                        alg: CollectiveAlgorithm::Ring,
                        value_id: None,
                        state_id: Some(0),
                        src_devices: vec![0, 1],
                        dst_devices: vec![0, 1],
                        nbytes: 4 << 20,
                    },
                    devices: vec![0, 1],
                    engine: EngineKind::Collective,
                    start_us: 0.0,
                    end_us: 10.0,
                    deps: vec![],
                },
                ScheduledOp {
                    op_id: 1,
                    kind: OpKind::ExecUnit {
                        unit_id: 0,
                        microbatch: 0,
                        is_recompute: false,
                    },
                    devices: vec![0],
                    engine: EngineKind::Compute,
                    start_us: 10.0,
                    end_us: 100.0,
                    deps: vec![0],
                },
            ],
            memory_offsets: vec![MemoryOffset {
                label: "act0".to_string(),
                device: 0,
                offset_bytes: 4096,
                size_bytes: 1 << 20,
                birth_op: 1,
                death_op: 1,
                region: PoolRegion::HighLongLivedActivation,
            }],
            unified_pool_bytes_per_device: vec![64 << 20, 64 << 20],
        };

        let backend = CppAotCodegenBackend::new();
        let art = backend.generate_plan_code(&graph, &topo, &compiled).unwrap();
        let src = &art.source_code;

        assert!(src.contains("static constexpr uint32_t kNumStreams = 6;"));
        assert!(src.contains("static constexpr uint32_t kOpDeps[] = {"));
        assert!(src.contains("static constexpr BakedStaticOffset kStaticOffsets[] = {"));
        assert!(src.contains("typedef int (*EpNativeOpFn)"));
        assert!(src.contains("register_engine_stream"));
        assert!(src.contains("register_native_op"));
        assert!(src.contains("clear_native_ops"));
        assert!(src.contains("get_last_step_stats"));
        assert!(src.contains("cudaStreamWaitEvent"));
        assert!(src.contains("cudaEventRecord"));
        assert!(src.contains("ep_pool_bind_static_plan"));
        assert!(src.contains("native_ops_dispatched"));
    }
}
