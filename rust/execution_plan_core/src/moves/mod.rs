// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Registry of bottleneck-driven MoveOperator plugins.

pub mod aceso_trade;
pub mod comm_overlap;
pub mod memory;
pub mod placement;
pub mod schedule;

use crate::traits::StrategyRegistry;

/// Register all built-in bottleneck-guided neighborhood move operators.
pub fn register_default_moves(registry: &mut StrategyRegistry) {
    registry.register_move(placement::BottleneckPlacementMove);
    registry.register_move(memory::BottleneckMemoryMove);
    registry.register_move(schedule::ScheduleTuningMove);
    registry.register_move(aceso_trade::AcesoResourceTradeMove);
    registry.register_move(comm_overlap::CommOverlapTierMove);
}
