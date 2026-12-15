// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Open-Closed bottleneck-guided neighborhood move plugins (12 `MoveOperator`s).
//!
//! # Purpose and Design Rationale
//! Registers twelve orthogonal cross-dimensional move operators into
//! [`crate::traits::StrategyRegistry`] grouped by the optimization subspace they mutate:
//! - [`placement_layout`]: `BottleneckPlacement`, `TopologyHierarchy`, `LayoutMutation`,
//!   `HeterogeneousStageBalance` (4 moves).
//! - [`memory_lifecycle`]: `BottleneckMemory`, `ScheduleDrivenBoundaryOffload`,
//!   `AcesoResourceTrade` (3 moves).
//! - [`schedule_overlap`]: `ScheduleTuning`, `CommOverlapTier`, `PrefetchGranularity`,
//!   `BubbleFillBw`, `MicrobatchWaveOrder` (5 moves).
//!
//! # Public API Overview
//! - [`register_default_moves`]: Register all twelve move operators into a
//!   [`crate::traits::StrategyRegistry`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::moves::register_default_moves;
//! use execution_plan_core::traits::StrategyRegistry;
//!
//! let mut reg = StrategyRegistry::new();
//! register_default_moves(&mut reg);
//! assert_eq!(reg.moves.len(), 12);
//! ```

pub mod memory_lifecycle;
pub mod placement_layout;
pub mod schedule_overlap;

use crate::traits::StrategyRegistry;

/// Register all twelve built-in bottleneck-guided move operators into `registry`.
pub fn register_default_moves(registry: &mut StrategyRegistry) {
    registry.register_move(placement_layout::BottleneckPlacementMove);
    registry.register_move(placement_layout::TopologyHierarchyMove);
    registry.register_move(placement_layout::LayoutMutationMove);
    registry.register_move(placement_layout::HeterogeneousStageBalanceMove);

    registry.register_move(memory_lifecycle::BottleneckMemoryMove);
    registry.register_move(memory_lifecycle::ScheduleDrivenBoundaryOffloadMove);
    registry.register_move(memory_lifecycle::AcesoResourceTradeMove);

    registry.register_move(schedule_overlap::ScheduleTuningMove);
    registry.register_move(schedule_overlap::CommOverlapTierMove);
    registry.register_move(schedule_overlap::PrefetchGranularityMove);
    registry.register_move(schedule_overlap::BubbleFillBwMove);
    registry.register_move(schedule_overlap::MicrobatchWaveOrderMove);
}
