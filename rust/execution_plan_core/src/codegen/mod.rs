// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Native execution code generation backends (`CodegenBackend` implementations).
//!
//! # Purpose and Design Rationale
//! Lowers any verified [`crate::ir::plan::CompiledPlan`] into specialized native executable
//! source code ready to be compiled into a content-addressed `.so` binary (`plan_<hash>.so`).
//! New backend targets (e.g. Triton-C++ or custom runtime dialects) plug in via the
//! [`crate::traits::CodegenBackend`] trait without altering verification or optimization.
//!
//! # Public API Overview
//! - [`cpp_aot::CppAotCodegenBackend`]: Default C++20 Python C-API + CUDA Runtime backend
//!   lowering verified schedules, unified pool bounds, symbolic steady-state wave loops, and
//!   native `cudaGraphExec_t` capture/replay segments into `ep_plan_<hash>.cpp`.
//!
//! # Example
//! ```rust
//! use execution_plan_core::codegen::CppAotCodegenBackend;
//! use execution_plan_core::traits::CodegenBackend;
//!
//! let backend = CppAotCodegenBackend::new();
//! assert_eq!(backend.name(), "cpp20_aot_native");
//! ```

pub mod cpp_aot;

pub use cpp_aot::CppAotCodegenBackend;
