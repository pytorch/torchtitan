// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Zero-overhead PyO3 extension bindings releasing the Python GIL during all multi-threaded
//! Rayon search, Monte-Carlo simulation, verification, and residual calibration calls.

use crate::calibrate::{calibrate_hardware_profile, ClusterProbeFeedback};
use crate::default_registry;
use crate::engine::{optimize_plans, SearchConfig};
use crate::eval::{evaluate_tier1, evaluate_tier2_monte_carlo};
use crate::ir::{HardwareProfile, TaskGraph};
use crate::plan::PlanState;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn to_py_err<E: std::fmt::Display>(err: E) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Optimize Top-K ExecutionPlans from JSON-serialized TaskGraph, HardwareProfile, and SearchConfig.
#[pyfunction]
fn optimize_json(
    py: Python<'_>,
    graph_json: &str,
    hw_json: &str,
    config_json: &str,
    fingerprint: &str,
) -> PyResult<String> {
    let graph: TaskGraph = serde_json::from_str(graph_json).map_err(to_py_err)?;
    let hw: HardwareProfile = serde_json::from_str(hw_json).map_err(to_py_err)?;
    let cfg: SearchConfig = serde_json::from_str(config_json).map_err(to_py_err)?;
    let fp = fingerprint.to_string();

    let plans = py
        .allow_threads(move || {
            let registry = default_registry();
            optimize_plans(&graph, &hw, &registry, &cfg, &fp)
        })
        .map_err(to_py_err)?;

    serde_json::to_string(&plans).map_err(to_py_err)
}

/// Run Tier-1 deterministic evaluation + G_prog deadlock check + 5-component HBM envelope.
#[pyfunction]
fn evaluate_tier1_json(
    py: Python<'_>,
    graph_json: &str,
    hw_json: &str,
    plan_json: &str,
) -> PyResult<String> {
    let graph: TaskGraph = serde_json::from_str(graph_json).map_err(to_py_err)?;
    let hw: HardwareProfile = serde_json::from_str(hw_json).map_err(to_py_err)?;
    let plan: PlanState = serde_json::from_str(plan_json).map_err(to_py_err)?;

    let res = py
        .allow_threads(move || evaluate_tier1(&graph, &hw, &plan))
        .map_err(to_py_err)?;

    serde_json::to_string(&res).map_err(to_py_err)
}

/// Run Tier-2 multi-threaded stochastic Monte-Carlo evaluation with Common Random Numbers.
#[pyfunction]
fn evaluate_tier2_json(
    py: Python<'_>,
    graph_json: &str,
    hw_json: &str,
    plan_json: &str,
    num_trials: usize,
    base_seed: u64,
) -> PyResult<String> {
    let graph: TaskGraph = serde_json::from_str(graph_json).map_err(to_py_err)?;
    let hw: HardwareProfile = serde_json::from_str(hw_json).map_err(to_py_err)?;
    let plan: PlanState = serde_json::from_str(plan_json).map_err(to_py_err)?;

    let res = py
        .allow_threads(move || evaluate_tier2_monte_carlo(&graph, &hw, &plan, num_trials, base_seed))
        .map_err(to_py_err)?;

    serde_json::to_string(&res).map_err(to_py_err)
}

/// Apply fine-grained Tier-3 real-cluster probe feedback to calibrate HardwareProfile residuals.
#[pyfunction]
fn calibrate_json(
    py: Python<'_>,
    hw_json: &str,
    feedbacks_json: &str,
) -> PyResult<(String, String)> {
    let mut hw: HardwareProfile = serde_json::from_str(hw_json).map_err(to_py_err)?;
    let feedbacks: Vec<ClusterProbeFeedback> =
        serde_json::from_str(feedbacks_json).map_err(to_py_err)?;

    let (updated_hw, delta) = py.allow_threads(move || {
        let delta = calibrate_hardware_profile(&mut hw, &feedbacks);
        (hw, delta)
    });

    Ok((
        serde_json::to_string(&updated_hw).map_err(to_py_err)?,
        serde_json::to_string(&delta).map_err(to_py_err)?,
    ))
}

/// List all registered SeedGenerators, MoveOperators, and SubproblemSolvers.
#[pyfunction]
fn list_strategies() -> PyResult<(Vec<String>, Vec<String>, Vec<String>)> {
    let reg = default_registry();
    Ok((
        reg.seeds.iter().map(|s| s.name().to_string()).collect(),
        reg.moves.iter().map(|m| m.name().to_string()).collect(),
        reg.solvers.iter().map(|r| r.name().to_string()).collect(),
    ))
}

#[pymodule]
pub fn _execution_plan_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(optimize_json, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_tier1_json, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_tier2_json, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_json, m)?)?;
    m.add_function(wrap_pyfunction!(list_strategies, m)?)?;
    Ok(())
}
