// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Thin PyO3 FFI boundary exposing Rust verification, evaluation, optimization, and Protobuf
//! binary transport to Python.
//!
//! # Purpose and Design Rationale
//! Keeps cross-language data exchange stateless and zero-lock. Exposes both binary Protobuf
//! wire entrypoints (`*_pb`, compiled from the single-source-of-truth `execution_plan.proto`
//! schema alongside `proto_descriptor_bytes()`) and JSON entrypoints, releasing the GIL
//! (`py.allow_threads`) during multi-threaded verification, graph-rewrite search, and CRN
//! Monte Carlo evaluation.
//!
//! # Public API Overview
//! - `proto_descriptor_bytes()`: return compiled `FileDescriptorSet` bytes for `execution_plan.proto`.
//! - `validate_ir(graph_json, topology_json)`: validate graph and topology invariants.
//! - `evaluate_plan_tier1(...)` / `evaluate_plan_tier1_pb(...)`: run Tier-1 flow simulation,
//!   formal verification, 2D strip packing, and return metrics, timeline, offsets, and missing keys.
//! - `evaluate_plan_tier2_crn(...)`: run parallel CRN Monte Carlo (`E + lambda * CVaR_95`).
//! - `generate_native_plan_code(...)` / `generate_cpp_plan_source_pb(...)`: lower a verified
//!   `CompiledPlan` into a specialized C++20/CUDA Runtime artifact or source string.
//! - `list_registered_strategies()`: return names of registered seeds, moves, solvers, and rewrites.
//! - `collect_seed_missing_probes(...)` / `collect_seed_missing_probes_pb(...)`: return
//!   deduplicated unmeasured `ProbeKey`s for seeds.
//! - `optimize_execution_plan(...)` / `optimize_execution_plan_pb(...)`: run the full
//!   multi-fidelity Batch-Lazy optimization funnel with graph rewrites and ALNS.
//! - `calibrate_oracle_residuals(...)` / `calibrate_oracle_residuals_pb(...)`: apply online
//!   residual calibration to an `OracleTable`.
//!
//! # Example
//! ```python
//! from torchtitan.distributed.execution_plan.ir import load_rust_core
//! core = load_rust_core()
//! desc = core.proto_descriptor_bytes()
//! assert len(desc) > 0
//! ```

use crate::codegen::CppAotCodegenBackend;
use crate::engine::calibrate::{calibrate_oracle_from_samples, CalibrationSample};
use crate::engine::{
    build_default_registry, collect_seed_missing_probes as engine_collect_seed_probes,
    optimize_plan_batch_lazy, SearchOptions,
};
use crate::eval::{evaluate_tier1, evaluate_tier2_crn};
use crate::ir::plan::{CompiledPlan, PlanState};
use crate::ir::probe::OracleTable;
use crate::ir::topology::ClusterTopology;
use crate::ir::TaskGraph;
use crate::proto_codec::{
    decode_calibration_samples_pb, decode_compiled_plan_pb, decode_oracle_pb, decode_plan_pb,
    decode_search_options_pb, decode_task_graph_pb, decode_topology_pb,
    encode_calibrate_response_pb, encode_missing_probes_pb, encode_optimization_result_pb,
    encode_tier1_outcome_pb, proto_descriptor_bytes as raw_proto_descriptor_bytes,
};
use crate::traits::CodegenBackend;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::Serialize;

#[derive(Serialize)]
struct Tier1Response {
    metrics: crate::ir::plan::EvalMetrics,
    timeline: Vec<crate::ir::plan::ScheduledOp>,
    memory_offsets: Vec<crate::ir::plan::MemoryOffset>,
    unified_pool_bytes_per_device: Vec<u64>,
    missing_probes: Vec<crate::ir::probe::ProbeKey>,
    verification_error: Option<String>,
}

fn to_py_err<E: std::fmt::Display>(err: E) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pyfunction]
fn validate_ir(graph_json: &str, topology_json: &str) -> PyResult<bool> {
    let g = TaskGraph::from_json(graph_json).map_err(to_py_err)?;
    let t = ClusterTopology::from_json(topology_json).map_err(to_py_err)?;
    let _ = (g, t);
    Ok(true)
}

#[pyfunction]
fn evaluate_plan_tier1(
    py: Python<'_>,
    graph_json: &str,
    topology_json: &str,
    oracle_json: &str,
    plan_json: &str,
    fragmentation_margin: f64,
) -> PyResult<String> {
    let g = TaskGraph::from_json(graph_json).map_err(to_py_err)?;
    let t = ClusterTopology::from_json(topology_json).map_err(to_py_err)?;
    let o = OracleTable::from_json(oracle_json).map_err(to_py_err)?;
    let p: PlanState = serde_json::from_str(plan_json).map_err(to_py_err)?;

    let out = py.allow_threads(|| evaluate_tier1(&g, &t, &o, &p, fragmentation_margin));
    let resp = Tier1Response {
        metrics: out.metrics,
        timeline: out.timeline,
        memory_offsets: out.memory_offsets,
        unified_pool_bytes_per_device: out.unified_pool_bytes_per_device,
        missing_probes: out.missing_probes.into_iter().collect(),
        verification_error: out.verification_error.map(|e| e.to_string()),
    };
    serde_json::to_string(&resp).map_err(to_py_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn evaluate_plan_tier2_crn(
    py: Python<'_>,
    graph_json: &str,
    topology_json: &str,
    oracle_json: &str,
    plan_json: &str,
    num_trials: usize,
    cvar_weight: f64,
    random_seed: u64,
    fragmentation_margin: f64,
) -> PyResult<String> {
    let g = TaskGraph::from_json(graph_json).map_err(to_py_err)?;
    let t = ClusterTopology::from_json(topology_json).map_err(to_py_err)?;
    let o = OracleTable::from_json(oracle_json).map_err(to_py_err)?;
    let p: PlanState = serde_json::from_str(plan_json).map_err(to_py_err)?;

    let out = py.allow_threads(|| {
        evaluate_tier2_crn(
            &g,
            &t,
            &o,
            &p,
            num_trials,
            cvar_weight,
            random_seed,
            fragmentation_margin,
        )
    });
    let resp = Tier1Response {
        metrics: out.metrics,
        timeline: out.timeline,
        memory_offsets: out.memory_offsets,
        unified_pool_bytes_per_device: out.unified_pool_bytes_per_device,
        missing_probes: out.missing_probes.into_iter().collect(),
        verification_error: out.verification_error.map(|e| e.to_string()),
    };
    serde_json::to_string(&resp).map_err(to_py_err)
}

#[pyfunction]
fn generate_native_plan_code(
    graph_json: &str,
    topology_json: &str,
    compiled_plan_json: &str,
) -> PyResult<String> {
    let g = TaskGraph::from_json(graph_json).map_err(to_py_err)?;
    let t = ClusterTopology::from_json(topology_json).map_err(to_py_err)?;
    let compiled: CompiledPlan = serde_json::from_str(compiled_plan_json).map_err(to_py_err)?;
    let backend = CppAotCodegenBackend::new();
    let artifact = backend
        .generate_plan_code(&g, &t, &compiled)
        .map_err(to_py_err)?;
    serde_json::to_string(&artifact).map_err(to_py_err)
}

#[pyfunction]
fn list_registered_strategies() -> PyResult<String> {
    let reg = build_default_registry();
    #[derive(Serialize)]
    struct StrategyCatalog<'a> {
        seeds: Vec<&'a str>,
        moves: Vec<&'a str>,
        solvers: Vec<&'a str>,
        rewrites: Vec<&'a str>,
    }
    let cat = StrategyCatalog {
        seeds: reg.seeds.iter().map(|s| s.name()).collect(),
        moves: reg.moves.iter().map(|m| m.name()).collect(),
        solvers: reg.solvers.iter().map(|r| r.name()).collect(),
        rewrites: reg.rewrites.iter().map(|w| w.name()).collect(),
    };
    serde_json::to_string(&cat).map_err(to_py_err)
}

#[pyfunction]
fn collect_seed_missing_probes(
    py: Python<'_>,
    graph_json: &str,
    topology_json: &str,
    oracle_json: &str,
    fragmentation_margin: f64,
) -> PyResult<String> {
    let g = TaskGraph::from_json(graph_json).map_err(to_py_err)?;
    let t = ClusterTopology::from_json(topology_json).map_err(to_py_err)?;
    let o = OracleTable::from_json(oracle_json).map_err(to_py_err)?;
    let reg = build_default_registry();
    let missing = py
        .allow_threads(|| engine_collect_seed_probes(&g, &t, &o, &reg, fragmentation_margin))
        .map_err(to_py_err)?;
    serde_json::to_string(&missing).map_err(to_py_err)
}

#[pyfunction]
fn optimize_execution_plan(
    py: Python<'_>,
    graph_json: &str,
    topology_json: &str,
    oracle_json: &str,
    options_json: &str,
) -> PyResult<String> {
    let g = TaskGraph::from_json(graph_json).map_err(to_py_err)?;
    let t = ClusterTopology::from_json(topology_json).map_err(to_py_err)?;
    let o = OracleTable::from_json(oracle_json).map_err(to_py_err)?;
    let opts: SearchOptions = serde_json::from_str(options_json).map_err(to_py_err)?;
    let reg = build_default_registry();
    let result = py
        .allow_threads(|| optimize_plan_batch_lazy(&g, &t, &o, &reg, &opts))
        .map_err(to_py_err)?;
    serde_json::to_string(&result).map_err(to_py_err)
}

#[pyfunction]
fn calibrate_oracle_residuals(oracle_json: &str, samples_json: &str) -> PyResult<String> {
    let mut o = OracleTable::from_json(oracle_json).map_err(to_py_err)?;
    let samples: Vec<CalibrationSample> = serde_json::from_str(samples_json).map_err(to_py_err)?;
    let summary = calibrate_oracle_from_samples(&mut o, &samples);
    #[derive(Serialize)]
    struct CalibrationResponse {
        oracle: OracleTable,
        summary: crate::engine::calibrate::CalibrationSummary,
    }
    let resp = CalibrationResponse { oracle: o, summary };
    serde_json::to_string(&resp).map_err(to_py_err)
}

#[pyfunction]
fn proto_descriptor_bytes<'py>(py: Python<'py>) -> Bound<'py, PyBytes> {
    PyBytes::new(py, raw_proto_descriptor_bytes())
}

#[pyfunction]
fn evaluate_plan_tier1_pb<'py>(
    py: Python<'py>,
    graph_pb: &[u8],
    topo_pb: &[u8],
    oracle_pb: &[u8],
    plan_pb: &[u8],
    fragmentation_margin: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let g = decode_task_graph_pb(graph_pb).map_err(to_py_err)?;
    let t = decode_topology_pb(topo_pb).map_err(to_py_err)?;
    let o = decode_oracle_pb(oracle_pb).map_err(to_py_err)?;
    let p = decode_plan_pb(plan_pb).map_err(to_py_err)?;

    let out = py.allow_threads(|| evaluate_tier1(&g, &t, &o, &p, fragmentation_margin));
    let encoded = encode_tier1_outcome_pb(&out);
    Ok(PyBytes::new(py, &encoded))
}

#[pyfunction]
fn collect_seed_missing_probes_pb<'py>(
    py: Python<'py>,
    graph_pb: &[u8],
    topo_pb: &[u8],
    oracle_pb: &[u8],
    fragmentation_margin: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let g = decode_task_graph_pb(graph_pb).map_err(to_py_err)?;
    let t = decode_topology_pb(topo_pb).map_err(to_py_err)?;
    let o = decode_oracle_pb(oracle_pb).map_err(to_py_err)?;
    let reg = build_default_registry();
    let missing = py
        .allow_threads(|| engine_collect_seed_probes(&g, &t, &o, &reg, fragmentation_margin))
        .map_err(to_py_err)?;
    let encoded = encode_missing_probes_pb(&missing);
    Ok(PyBytes::new(py, &encoded))
}

#[pyfunction]
fn optimize_execution_plan_pb<'py>(
    py: Python<'py>,
    graph_pb: &[u8],
    topo_pb: &[u8],
    oracle_pb: &[u8],
    options_pb: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let g = decode_task_graph_pb(graph_pb).map_err(to_py_err)?;
    let t = decode_topology_pb(topo_pb).map_err(to_py_err)?;
    let o = decode_oracle_pb(oracle_pb).map_err(to_py_err)?;
    let opts = decode_search_options_pb(options_pb).map_err(to_py_err)?;
    let reg = build_default_registry();
    let result = py
        .allow_threads(|| optimize_plan_batch_lazy(&g, &t, &o, &reg, &opts))
        .map_err(to_py_err)?;
    let encoded = encode_optimization_result_pb(&result);
    Ok(PyBytes::new(py, &encoded))
}

#[pyfunction]
fn calibrate_oracle_residuals_pb<'py>(
    py: Python<'py>,
    oracle_pb: &[u8],
    samples_pb: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let mut o = decode_oracle_pb(oracle_pb).map_err(to_py_err)?;
    let samples = decode_calibration_samples_pb(samples_pb).map_err(to_py_err)?;
    let summary = calibrate_oracle_from_samples(&mut o, &samples);
    let encoded = encode_calibrate_response_pb(&o, &summary);
    Ok(PyBytes::new(py, &encoded))
}

#[pyfunction]
fn generate_cpp_plan_source_pb(
    graph_pb: &[u8],
    topo_pb: &[u8],
    compiled_plan_pb: &[u8],
) -> PyResult<String> {
    let g = decode_task_graph_pb(graph_pb).map_err(to_py_err)?;
    let t = decode_topology_pb(topo_pb).map_err(to_py_err)?;
    let compiled = decode_compiled_plan_pb(compiled_plan_pb).map_err(to_py_err)?;
    let backend = CppAotCodegenBackend::new();
    let artifact = backend
        .generate_plan_code(&g, &t, &compiled)
        .map_err(to_py_err)?;
    Ok(artifact.source_code)
}

#[pymodule]
fn _execution_plan_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(validate_ir, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_plan_tier1, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_plan_tier2_crn, m)?)?;
    m.add_function(wrap_pyfunction!(generate_native_plan_code, m)?)?;
    m.add_function(wrap_pyfunction!(list_registered_strategies, m)?)?;
    m.add_function(wrap_pyfunction!(collect_seed_missing_probes, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_execution_plan, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_oracle_residuals, m)?)?;
    m.add_function(wrap_pyfunction!(proto_descriptor_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_plan_tier1_pb, m)?)?;
    m.add_function(wrap_pyfunction!(collect_seed_missing_probes_pb, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_execution_plan_pb, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_oracle_residuals_pb, m)?)?;
    m.add_function(wrap_pyfunction!(generate_cpp_plan_source_pb, m)?)?;
    Ok(())
}
