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
//! - Bakes the complete verified timeline, device membership tables, unified memory pool
//!   bounds, and static [`CudaGraphSegment`] intervals into `static constexpr` C++ arrays.
//! - Pre-interns `PyLong` descriptor tuples once during module initialization so non-graphed
//!   operations dispatch via `PyObject_Vectorcall` with zero Python loop or boxing overhead.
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

use crate::ir::plan::{CommKind, CompiledPlan, EngineKind, OpKind};
use crate::ir::topology::ClusterTopology;
use crate::ir::{PlanError, TaskGraph};
use crate::traits::{CodegenBackend, GeneratedArtifact};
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

        let mut op_mb_by_id: std::collections::HashMap<u32, i32> =
            std::collections::HashMap::with_capacity(compiled.timeline.len());
        for op in &compiled.timeline {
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
        }

        let mut device_list: Vec<u32> = Vec::new();
        let mut op_rows: Vec<(u32, u8, u8, u8, u8, i32, i32, i32, i32, u64, u32, u32)> =
            Vec::with_capacity(compiled.timeline.len());

        for op in &compiled.timeline {
            let dev_offset = device_list.len() as u32;
            let dev_count = op.devices.len() as u32;
            device_list.extend(op.devices.iter().copied());

            let eng_id = engine_to_u8(op.engine);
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

            op_rows.push((
                op.op_id,
                opcode,
                is_recomp,
                eng_id,
                comm_id,
                unit_id,
                mb,
                val_id,
                state_id,
                nbytes,
                dev_offset,
                dev_count,
            ));
        }

        let num_ops = op_rows.len();
        let num_segments = compiled.plan.schedule.cuda_graph_segments.len();
        let num_devices = compiled.unified_pool_bytes_per_device.len().max(1);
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

        let mut src = String::with_capacity(16384 + num_ops * 128);
        let _ = writeln!(
            src,
            "// Auto-generated by execution_plan_core::codegen::CppAotCodegenBackend"
        );
        let _ = writeln!(src, "// Plan fingerprint: {}", compiled.fingerprint);
        let _ = writeln!(src, "#define PY_SSIZE_T_CLEAN");
        let _ = writeln!(src, "#include <Python.h>");
        let _ = writeln!(src, "#include <cuda_runtime.h>");
        let _ = writeln!(src, "#include <dlfcn.h>");
        let _ = writeln!(src, "#include <chrono>");
        let _ = writeln!(src, "#include <cstdint>");
        let _ = writeln!(src, "#include <cstring>");
        let _ = writeln!(src, "#include <string>");
        let _ = writeln!(src, "#include <vector>");
        let _ = writeln!(src);
        let _ = writeln!(src, "namespace {{");
        let _ = writeln!(src);
        let _ = writeln!(src, "struct BakedOp {{");
        let _ = writeln!(src, "    uint32_t op_id;");
        let _ = writeln!(src, "    uint8_t opcode;");
        let _ = writeln!(src, "    uint8_t is_recompute;");
        let _ = writeln!(src, "    uint8_t engine_id;");
        let _ = writeln!(src, "    uint8_t comm_kind_id;");
        let _ = writeln!(src, "    int32_t unit_id;");
        let _ = writeln!(src, "    int32_t microbatch;");
        let _ = writeln!(src, "    int32_t value_id;");
        let _ = writeln!(src, "    int32_t state_id;");
        let _ = writeln!(src, "    uint64_t nbytes;");
        let _ = writeln!(src, "    uint32_t dev_offset;");
        let _ = writeln!(src, "    uint32_t dev_count;");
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

        // Emit static timeline op table.
        let _ = writeln!(src, "static constexpr BakedOp kTimelineOps[] = {{");
        if op_rows.is_empty() {
            let _ = writeln!(src, "    {{0u, 5u, 0u, 0u, 255u, -1, -1, -1, -1, 0ULL, 0u, 0u}}");
        } else {
            for row in &op_rows {
                let _ = writeln!(
                    src,
                    "    {{{}u, {}u, {}u, {}u, {}u, {}, {}, {}, {}, {}ULL, {}u, {}u}},",
                    row.0, row.1, row.2, row.3, row.4, row.5, row.6, row.7, row.8, row.9, row.10,
                    row.11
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

        // Emit runtime state: pre-boxed PyLong argument tables, CUDA graph handles, and pool hooks.
        src.push_str(
            r#"using PoolEnterFn = void (*)(int32_t);
using PoolExitFn = void (*)(int32_t, cudaStream_t);

struct CapturedSegment {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool captured = false;
};

struct PreboxedOpArgs {
    PyObject* args[9] = {nullptr};
};

static std::vector<CapturedSegment> g_segments;
static std::vector<PreboxedOpArgs> g_preboxed_ops;
static bool g_preboxed_ready = false;
static PoolEnterFn g_pool_enter = nullptr;
static PoolExitFn g_pool_exit = nullptr;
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
    g_preboxed_ready = true;
    return true;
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
}

static int find_segment_starting_at(uint32_t op_idx, int32_t rank) {
    for (uint32_t s = 0; s < kNumSegments; ++s) {
        if (kCgSegments[s].device == rank && kCgSegments[s].start_op_idx == op_idx) {
            return static_cast<int>(s);
        }
    }
    return -1;
}

static bool dispatch_single_op(
    PyObject* dispatch_fn,
    uint32_t op_idx,
    int32_t mb_override,
    cudaStream_t stream
) {
    const BakedOp& op = kTimelineOps[op_idx];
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
            return false;
        }
        call_args[3] = owned_mb;
    }

    PyObject* ret = PyObject_Vectorcall(dispatch_fn, call_args, 9, nullptr);
    Py_XDECREF(owned_mb);

    if (g_pool_exit != nullptr) {
        g_pool_exit(static_cast<int32_t>(op.op_id), stream);
    }

    if (ret == nullptr) {
        return false;
    }
    Py_DECREF(ret);
    return true;
}

static PyObject* py_bind_unified_pool(PyObject* /*self*/, PyObject* args) {
    const char* so_path = nullptr;
    if (!PyArg_ParseTuple(args, "s", &so_path)) {
        return nullptr;
    }
    if (g_pool_dl_handle != nullptr) {
        dlclose(g_pool_dl_handle);
        g_pool_dl_handle = nullptr;
        g_pool_enter = nullptr;
        g_pool_exit = nullptr;
    }
    g_pool_dl_handle = dlopen(so_path, RTLD_NOW | RTLD_GLOBAL);
    if (g_pool_dl_handle == nullptr) {
        PyErr_Format(PyExc_RuntimeError, "dlopen(%s) failed: %s", so_path, dlerror());
        return nullptr;
    }
    g_pool_enter = reinterpret_cast<PoolEnterFn>(dlsym(g_pool_dl_handle, "ep_pool_enter_scope"));
    g_pool_exit = reinterpret_cast<PoolExitFn>(dlsym(g_pool_dl_handle, "ep_pool_exit_scope"));
    if (g_pool_enter == nullptr || g_pool_exit == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "Unified pool symbols missing from shared library.");
        return nullptr;
    }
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
    if (!PyCallable_Check(dispatch_fn)) {
        PyErr_SetString(PyExc_TypeError, "dispatch_fn must be callable.");
        return nullptr;
    }
    if (!ensure_preboxed_ops()) {
        return nullptr;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr_raw);
    auto t0 = std::chrono::steady_clock::now();
    uint64_t ops_dispatched = 0;
    uint64_t cg_replays = 0;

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
                    cg_replays += 1;
                    ops_dispatched += (seg_desc.end_op_idx - seg_desc.start_op_idx + 1);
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
                        if (!dispatch_single_op(dispatch_fn, j, -1, stream)) {
                            ok = false;
                            break;
                        }
                        ops_dispatched += 1;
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
                cg_replays += 1;
                idx = seg_desc.end_op_idx + 1;
                continue;
            }
        }

        if (op_includes_rank(kTimelineOps[idx], rank)) {
            if (!dispatch_single_op(dispatch_fn, idx, -1, stream)) {
                return nullptr;
            }
            ops_dispatched += 1;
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
                    if (!dispatch_single_op(dispatch_fn, j, actual_mb, stream)) {
                        return nullptr;
                    }
                    ops_dispatched += 1;
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double host_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return Py_BuildValue("(dKK)", host_us, ops_dispatched, cg_replays);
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
        "{s:s,s:I,s:I,s:I,s:I,s:O}",
        "fingerprint", kPlanFingerprint,
        "num_ops", kNumOps,
        "num_segments", kNumSegments,
        "num_devices", kNumDevices,
        "num_microbatches", kNumMicrobatches,
        "unified_pool_bytes_per_device", pool_list
    );
    Py_DECREF(pool_list);
    return dict;
}

static PyMethodDef kModuleMethods[] = {
    {"bind_unified_pool", py_bind_unified_pool, METH_VARARGS,
     "Bind C scope hooks from ep_unified_pool.so via dlsym."},
    {"execute_step", py_execute_step, METH_VARARGS,
     "Execute one compiled training step natively with segment CUDA Graph capture/replay."},
    {"reset_cuda_graphs", py_reset_cuda_graphs, METH_NOARGS,
     "Destroy all captured cudaGraphExec_t handles."},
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
        let _ = writeln!(src, "    kModuleMethods");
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
