// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Open-Closed exact and dynamic-programming subproblem solver plugins (9 solvers).
//!
//! # Purpose and Design Rationale
//! Houses nine independent [`crate::traits::SubproblemSolver`] plugins targeting distinct
//! structured subspaces of the unified five-tuple decision state `(P, Lambda, Pi, Gamma, Sigma)`:
//! 1. [`layout_dp::LayoutDpSolver`]: `O(N * K^2)` Viterbi + DAG cutset heterogeneous layout DP.
//! 2. [`galvatron_dp::GalvatronDpSolver`]: Per-layer hybrid parallelism DP.
//! 3. [`waterfill_memory::WaterfillMemorySolver`]: Water-filling memory budget allocation.
//! 4. [`exact_bnb::ExactBnbSolver`]: Budgeted branch-and-bound remat/offload solver.
//! 5. [`critical_window::CriticalWindowSolver`]: Critical-path schedule priority rescheduler.
//! 6. [`lns_window::LnsWindowSolver`]: Large Neighborhood Search destroy-and-repair solver.
//! 7. [`stall_eliminator::StallEliminatorSolver`]: Exposed-communication stall eliminator.
//! 8. [`zb_slot_packing::ZbSlotPackingSolver`]: Zero-Bubble `B_w` bubble-slot packer.
//! 9. [`lynx_bubble_remat::LynxBubbleRematSolver`]: Lynx bubble-overlapping remat solver.
//!
//! # Public API Overview
//! - [`register_default_solvers`]: Register all nine subproblem solvers into a
//!   [`crate::traits::StrategyRegistry`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::solvers::register_default_solvers;
//! use execution_plan_core::traits::StrategyRegistry;
//!
//! let mut reg = StrategyRegistry::new();
//! register_default_solvers(&mut reg);
//! assert_eq!(reg.solvers.len(), 9);
//! ```

pub mod critical_window;
pub mod exact_bnb;
pub mod galvatron_dp;
pub mod layout_dp;
pub mod lns_window;
pub mod lynx_bubble_remat;
pub mod stall_eliminator;
pub mod waterfill_memory;
pub mod zb_slot_packing;

use crate::traits::StrategyRegistry;

/// Register all nine built-in exact and DP subproblem solvers into `registry`.
pub fn register_default_solvers(registry: &mut StrategyRegistry) {
    registry.register_solver(layout_dp::LayoutDpSolver);
    registry.register_solver(galvatron_dp::GalvatronDpSolver);
    registry.register_solver(waterfill_memory::WaterfillMemorySolver);
    registry.register_solver(exact_bnb::ExactBnbSolver);
    registry.register_solver(critical_window::CriticalWindowSolver);
    registry.register_solver(lns_window::LnsWindowSolver);
    registry.register_solver(stall_eliminator::StallEliminatorSolver);
    registry.register_solver(zb_slot_packing::ZbSlotPackingSolver);
    registry.register_solver(lynx_bubble_remat::LynxBubbleRematSolver);
}
