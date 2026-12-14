// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Registry of Level-2 SeedGenerator plugins.
//!
//! Additional strategy seeds register here via a single line without modifying core code.

pub mod adapipe;
pub mod alpa_mist_dp;
pub mod bpipe_peer;
pub mod breadth_first_pp;
pub mod checkmate_rockmate;
pub mod contiguous_1f1b;
pub mod dualpipe_v;
pub mod fsdp_replicated;
pub mod interleaved_1f1b;
pub mod loop_pp;
pub mod moe_lancet_centauri;
pub mod pipe_offload;
pub mod selective_mem;
pub mod tessel_periodic;
pub mod zero_bubble;

use crate::traits::StrategyRegistry;

/// Register all built-in and paradigm-specific seed generators.
pub fn register_default_seeds(registry: &mut StrategyRegistry) {
    registry.register_seed(contiguous_1f1b::Contiguous1F1BSeed);
    registry.register_seed(fsdp_replicated::FsdpReplicatedSeed);
    registry.register_seed(selective_mem::SelectiveMemorySeed);
    registry.register_seed(interleaved_1f1b::Interleaved1F1BSeed);
    registry.register_seed(zero_bubble::ZeroBubbleSeed);
    registry.register_seed(dualpipe_v::DualPipeVSeed);
    registry.register_seed(loop_pp::LoopPPSeed);
    registry.register_seed(pipe_offload::PipeOffloadSeed);
    registry.register_seed(bpipe_peer::BPipePeerOffloadSeed);
    registry.register_seed(adapipe::AdaPipeSeed);
    registry.register_seed(checkmate_rockmate::CheckmateSacSeed);
    registry.register_seed(alpa_mist_dp::AlpaMistDpSeed);
    registry.register_seed(tessel_periodic::TesselPeriodicSeed);
    registry.register_seed(moe_lancet_centauri::MoeOverlapDualSeed);
    registry.register_seed(breadth_first_pp::BreadthFirstPPSeed);
}
