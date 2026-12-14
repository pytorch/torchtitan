// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Registry of focused SubproblemSolver plugins.

pub mod critical_window;
pub mod lns_window;
pub mod waterfill_memory;

use crate::traits::StrategyRegistry;

/// Register all built-in subproblem solvers.
pub fn register_default_solvers(registry: &mut StrategyRegistry) {
    registry.register_solver(critical_window::CriticalWindowSolver);
    registry.register_solver(waterfill_memory::WaterfillMemorySolver);
    registry.register_solver(lns_window::WindowedLnsSolver);
}
