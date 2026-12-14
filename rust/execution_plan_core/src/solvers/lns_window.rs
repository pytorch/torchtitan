// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Windowed Large Neighborhood Search (LNS) critical-path solver implementing `SubproblemSolver`.
//!
//! Isolates the top bottleneck window (all `ExecUnit`s on `critical_device` plus critical-path
//! units), freezes all other units, and executes a fast time-bounded multi-start destroy-and-repair
//! local search evaluated via `evaluate_tier1`:
//! (a) critical-path priority permutations and `B_w` bubble-filling offsets;
//! (b) focused microbatch admission-cap fine-tuning;
//! (c) single-layer boundary refinement around the critical window.
//!
//! Returns `Some(best_improved)` strictly if it improves over the input plan's Tier-1 score.

use crate::eval::evaluate_tier1;
use crate::ir::{
    DeviceId, DeviceKind, ExecUnitKind, HardwareProfile, StateId, TaskGraph, UnitId, ValueKind,
};
use crate::plan::{BottleneckReport, EvalMetrics, PlanState, StateLayout, ValuePolicy};
use crate::traits::SubproblemSolver;
use crate::verify::verify_static_constraints;
use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::{Duration, Instant};

pub struct WindowedLnsSolver;

/// Deterministic fast SplitMix64 PRNG for reproducible LNS destroy/repair steps.
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

/// Scalarized Tier-1 objective matching the optimization engine's risk-adjusted score.
#[inline]
fn tier1_score(metrics: &EvalMetrics) -> f64 {
    let time_obj = metrics.expected_step_us + 0.15 * metrics.cvar90_step_us;
    if metrics.feasible {
        time_obj
    } else {
        let over_ratio = (metrics.bottleneck.memory_peak_bytes as f64)
            / (metrics.bottleneck.memory_limit_bytes.max(1) as f64);
        1e12 + (over_ratio - 1.0).max(0.0) * 1e12 + time_obj
    }
}

fn plan_hash(plan: &PlanState) -> u64 {
    let mut h = DefaultHasher::new();
    plan.unit_devices.hash(&mut h);
    for sh in &plan.state_homes {
        sh.state_id.hash(&mut h);
        sh.layout.hash(&mut h);
        sh.devices.hash(&mut h);
    }
    plan.value_policies.hash(&mut h);
    plan.max_active_microbatches.hash(&mut h);
    plan.defer_backward_weight.hash(&mut h);
    plan.unit_priority.hash(&mut h);
    h.finish()
}

#[inline]
fn is_valid_gpu(hw: &HardwareProfile, dev: DeviceId) -> bool {
    (dev as usize) < hw.devices.len() && hw.devices[dev as usize].kind == DeviceKind::Gpu
}

/// Keep paired backward units and non-recomputed AutogradCtx consumers co-located with Forward.
fn sync_colocated_backwards(graph: &TaskGraph, plan: &mut PlanState) {
    for u in &graph.units {
        if let Some(pf) = u.paired_forward {
            if graph.units[pf as usize].mesh.size == u.mesh.size {
                plan.unit_devices[u.id as usize] = plan.unit_devices[pf as usize].clone();
            }
        }
    }
    for val in &graph.values {
        if val.kind != ValueKind::AutogradCtx
            || plan.value_policies[val.id as usize] == ValuePolicy::Recompute
        {
            continue;
        }
        let Some(prod_uid) = val.producer else {
            continue;
        };
        let prod_mesh = graph.units[prod_uid as usize].mesh.size;
        for &cons_uid in &val.consumers {
            let cons = &graph.units[cons_uid as usize];
            if matches!(
                cons.kind,
                ExecUnitKind::BackwardInput
                    | ExecUnitKind::BackwardWeight
                    | ExecUnitKind::BackwardCombined
            ) && cons.mesh.size == prod_mesh
            {
                plan.unit_devices[cons_uid as usize] = plan.unit_devices[prod_uid as usize].clone();
            }
        }
    }
}

/// Synchronize `StateHome` device membership and layout after a boundary layer refinement.
fn sync_state_home(graph: &TaskGraph, hw: &HardwareProfile, plan: &mut PlanState, sid: StateId) {
    if plan.state_homes[sid as usize].layout == StateLayout::CpuOffload {
        return;
    }
    let mut owners: Vec<DeviceId> = Vec::new();
    for u in &graph.units {
        if u.state_id == Some(sid)
            && !matches!(u.kind, ExecUnitKind::OptimizerStep | ExecUnitKind::Reduce)
        {
            for &d in &plan.unit_devices[u.id as usize] {
                if is_valid_gpu(hw, d) && !owners.contains(&d) {
                    owners.push(d);
                }
            }
        }
    }
    if owners.is_empty() {
        return;
    }
    owners.sort_unstable();
    let sh = &mut plan.state_homes[sid as usize];
    sh.devices = owners;
    if sh.devices.len() == 1 {
        sh.layout = StateLayout::SingleResident;
    } else if graph.states[sid as usize].can_shard_fsdp {
        sh.layout = StateLayout::ShardedFsdp;
    } else {
        sh.layout = StateLayout::ReplicatedDdp;
    }
    let anchor = plan.state_homes[sid as usize].devices[0];
    for u in &graph.units {
        if u.state_id == Some(sid)
            && u.kind == ExecUnitKind::Reduce
            && u.mesh.size == 1
            && !plan.state_homes[sid as usize]
                .devices
                .contains(&plan.primary_device(u.id))
        {
            plan.unit_devices[u.id as usize] = vec![anchor];
        }
    }
}

struct LnsContext<'a> {
    graph: &'a TaskGraph,
    hw: &'a HardwareProfile,
    start: Instant,
    budget: Duration,
    seen: HashSet<u64>,
    best_plan: PlanState,
    best_score: f64,
}

impl<'a> LnsContext<'a> {
    #[inline]
    fn expired(&self) -> bool {
        self.start.elapsed() >= self.budget
    }

    fn try_candidate(&mut self, cand: PlanState) -> bool {
        if self.expired() {
            return false;
        }
        let sig = plan_hash(&cand);
        if !self.seen.insert(sig) {
            return false;
        }
        if verify_static_constraints(self.graph, self.hw, &cand).is_err() {
            return false;
        }
        if let Ok((metrics, _)) = evaluate_tier1(self.graph, self.hw, &cand) {
            let score = tier1_score(&metrics);
            if score < self.best_score - 1e-6 {
                self.best_score = score;
                self.best_plan = cand;
                return true;
            }
        }
        false
    }

    /// Quick local polish on microbatch admission cap and B_w deferral around the incumbent.
    fn polish_admission_and_bw(&mut self, num_mbs: u32) {
        if self.expired() {
            return;
        }
        let mut flipped = self.best_plan.clone();
        flipped.defer_backward_weight = !flipped.defer_backward_weight;
        self.try_candidate(flipped);

        let cur = self.best_plan.max_active_microbatches;
        let eff_cur = if cur == 0 { num_mbs } else { cur };
        for delta in [-1i32, 1i32] {
            if self.expired() {
                break;
            }
            let cand_cap = (eff_cur as i32 + delta).clamp(1, num_mbs as i32) as u32;
            if cand_cap != cur {
                let mut next = self.best_plan.clone();
                next.max_active_microbatches = cand_cap;
                self.try_candidate(next);
            }
        }
    }
}

impl SubproblemSolver for WindowedLnsSolver {
    fn name(&self) -> &'static str {
        "windowed_lns"
    }

    fn refine(
        &self,
        graph: &TaskGraph,
        hw: &HardwareProfile,
        plan: &PlanState,
        bottleneck: &BottleneckReport,
        time_budget_ms: u64,
    ) -> Option<PlanState> {
        if graph.units.is_empty() || hw.devices.is_empty() || time_budget_ms == 0 {
            return None;
        }

        let start = Instant::now();
        let budget = Duration::from_millis(time_budget_ms);

        let (base_metrics, _) = evaluate_tier1(graph, hw, plan).ok()?;
        let base_score = tier1_score(&base_metrics);
        let init_sig = plan_hash(plan);

        let mut seen = HashSet::with_capacity(128);
        seen.insert(init_sig);

        let mut ctx = LnsContext {
            graph,
            hw,
            start,
            budget,
            seen,
            best_plan: plan.clone(),
            best_score: base_score,
        };

        // Identify the top bottleneck window (all units on critical_device + critical-path units).
        // All other units remain frozen during priority and scheduling perturbations.
        let crit_dev = bottleneck.critical_device;
        let eval_crit_dev = base_metrics.bottleneck.critical_device;
        let n = graph.units.len();
        let mut in_window = vec![false; n];
        for (uid, devs) in plan.unit_devices.iter().enumerate() {
            if devs.contains(&crit_dev) || devs.contains(&eval_crit_dev) {
                in_window[uid] = true;
            }
        }
        for &uid in bottleneck
            .critical_unit_ids
            .iter()
            .chain(base_metrics.bottleneck.critical_unit_ids.iter())
        {
            if (uid as usize) < n {
                in_window[uid as usize] = true;
            }
        }

        let mut window_units: Vec<UnitId> = Vec::new();
        let mut window_bw_units: Vec<UnitId> = Vec::new();
        let mut window_crit_units: Vec<UnitId> = Vec::new();
        let mut window_layers: Vec<u32> = Vec::new();

        for (uid, &active) in in_window.iter().enumerate() {
            if !active {
                continue;
            }
            let u = &graph.units[uid];
            window_units.push(u.id);
            if u.kind == ExecUnitKind::BackwardWeight {
                window_bw_units.push(u.id);
            }
            if u.mesh.size == 1
                && u.kind == ExecUnitKind::Forward
                && plan.primary_device(u.id) == crit_dev
                && !window_layers.contains(&u.layer_id)
            {
                window_layers.push(u.layer_id);
            }
        }
        window_layers.sort_unstable();

        for &uid in &base_metrics.bottleneck.critical_unit_ids {
            if (uid as usize) < n && in_window[uid as usize] && !window_crit_units.contains(&uid) {
                window_crit_units.push(uid);
            }
        }

        let num_mbs = graph.num_microbatches.max(1);
        let num_gpus = hw.gpu_devices().len().max(1) as u32;

        // (a) Critical-path priority permutations and B_w bubble-filling offsets within the window.
        if !ctx.expired() {
            let mut flipped = ctx.best_plan.clone();
            flipped.defer_backward_weight = !flipped.defer_backward_weight;
            ctx.try_candidate(flipped);
        }

        if !window_bw_units.is_empty() {
            for &(offset, defer_bw) in &[
                (-60_000i32, true),
                (-20_000, false),
                (5_000, false),
                (35_000, false),
            ] {
                if ctx.expired() {
                    break;
                }
                let mut cand = ctx.best_plan.clone();
                cand.defer_backward_weight = defer_bw;
                for &uid in &window_bw_units {
                    cand.unit_priority[uid as usize] =
                        cand.unit_priority[uid as usize].saturating_add(offset);
                }
                ctx.try_candidate(cand);
            }
        }

        if !window_crit_units.is_empty() {
            for &boost in &[5_000i32, 25_000] {
                if ctx.expired() {
                    break;
                }
                let mut cand = ctx.best_plan.clone();
                for &uid in &window_crit_units {
                    cand.unit_priority[uid as usize] =
                        cand.unit_priority[uid as usize].saturating_add(boost);
                }
                ctx.try_candidate(cand);
            }
        }

        // Test microbatch priority ordering within the critical window (early-MB-first vs drain-first).
        for &drain_first in &[true, false] {
            if ctx.expired() {
                break;
            }
            let mut cand = ctx.best_plan.clone();
            for &uid in &window_units {
                let u = &graph.units[uid as usize];
                let mb_bias = if drain_first {
                    ((num_mbs.saturating_sub(u.microbatch)) as i32).saturating_mul(256)
                } else {
                    (u.microbatch as i32).saturating_mul(256)
                };
                let kind_bias: i32 = match u.kind {
                    ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined => 40_000,
                    ExecUnitKind::Forward | ExecUnitKind::FusedGang => 15_000,
                    ExecUnitKind::BackwardWeight => -10_000,
                    ExecUnitKind::Reduce => 1_000,
                    ExecUnitKind::OptimizerStep => -80_000,
                };
                cand.unit_priority[uid as usize] = kind_bias.saturating_add(mb_bias);
            }
            ctx.try_candidate(cand);
        }

        // (b) Focused microbatch admission-cap fine-tuning.
        let cur_cap = ctx.best_plan.max_active_microbatches;
        let eff_cap = if cur_cap == 0 { num_mbs } else { cur_cap };
        let raw_caps = [
            eff_cap.saturating_sub(2).max(1),
            eff_cap.saturating_sub(1).max(1),
            (eff_cap + 1).min(num_mbs),
            (eff_cap + 2).min(num_mbs),
            num_gpus.min(num_mbs),
            (num_gpus + 1).min(num_mbs),
            (num_gpus / 2).max(1).min(num_mbs),
            num_mbs,
            0,
        ];
        let mut tested_caps: Vec<u32> = Vec::new();
        for cap in raw_caps {
            if ctx.expired() {
                break;
            }
            if tested_caps.contains(&cap) || cap == ctx.best_plan.max_active_microbatches {
                continue;
            }
            tested_caps.push(cap);
            let mut cand = ctx.best_plan.clone();
            cand.max_active_microbatches = cap;
            if ctx.try_candidate(cand) {
                let mut flipped = ctx.best_plan.clone();
                flipped.defer_backward_weight = !flipped.defer_backward_weight;
                ctx.try_candidate(flipped);
            }
        }

        // (c) Single-layer boundary refinement around the critical window.
        if num_gpus > 1 && is_valid_gpu(hw, crit_dev) && !window_layers.is_empty() {
            let mut boundary_layers: Vec<u32> = Vec::new();
            if let Some(&first) = window_layers.first() {
                boundary_layers.push(first);
            }
            if let Some(&last) = window_layers.last() {
                if !boundary_layers.contains(&last) {
                    boundary_layers.push(last);
                }
            }

            for target_layer in boundary_layers {
                if ctx.expired() {
                    break;
                }
                // Identify adjacent layer devices and `lightest_device` as candidate destinations.
                let mut target_gpus: Vec<DeviceId> = Vec::new();
                for u in &graph.units {
                    if u.mesh.size == 1 && u.kind == ExecUnitKind::Forward {
                        let is_adj = (target_layer > 0 && u.layer_id == target_layer - 1)
                            || u.layer_id == target_layer + 1;
                        if is_adj {
                            let d = ctx.best_plan.primary_device(u.id);
                            if d != crit_dev && is_valid_gpu(hw, d) && !target_gpus.contains(&d) {
                                target_gpus.push(d);
                            }
                        }
                    }
                }
                if bottleneck.lightest_device != crit_dev
                    && is_valid_gpu(hw, bottleneck.lightest_device)
                    && !target_gpus.contains(&bottleneck.lightest_device)
                {
                    target_gpus.push(bottleneck.lightest_device);
                }

                for dst in target_gpus {
                    if ctx.expired() {
                        break;
                    }
                    let mut cand = ctx.best_plan.clone();
                    let mut touched_states: Vec<StateId> = Vec::new();
                    let mut moved_any = false;
                    for u in &graph.units {
                        if u.mesh.size == 1
                            && u.kind == ExecUnitKind::Forward
                            && u.layer_id == target_layer
                            && cand.primary_device(u.id) == crit_dev
                        {
                            cand.unit_devices[u.id as usize] = vec![dst];
                            moved_any = true;
                            if let Some(sid) = u.state_id {
                                if !touched_states.contains(&sid) {
                                    touched_states.push(sid);
                                }
                            }
                        }
                    }
                    if !moved_any {
                        continue;
                    }
                    sync_colocated_backwards(graph, &mut cand);
                    for sid in touched_states {
                        sync_state_home(graph, hw, &mut cand, sid);
                    }
                    if ctx.try_candidate(cand) {
                        ctx.polish_admission_and_bw(num_mbs);
                    }
                }
            }
        }

        // (d) Time-bounded multi-start destroy-and-repair local search on the critical window.
        if !window_units.is_empty() && !ctx.expired() {
            let mut rng = SplitMix64::new(init_sig ^ ((n as u64).wrapping_mul(0x9e37_79b9)));
            let destroy_k = (window_units.len() / 3).clamp(1, 24);
            let tight_mem = !base_metrics.feasible
                || (base_metrics.bottleneck.memory_peak_bytes as f64)
                    / (base_metrics.bottleneck.memory_limit_bytes.max(1) as f64)
                    > 0.85;

            for iter in 0..64usize {
                if ctx.expired() {
                    break;
                }
                let mut cand = ctx.best_plan.clone();

                // Destroy a random subset of units inside the critical window only.
                let mut destroyed: Vec<UnitId> = Vec::with_capacity(destroy_k);
                for _ in 0..destroy_k {
                    let uid = window_units[rng.next_usize(window_units.len())];
                    if !destroyed.contains(&uid) {
                        destroyed.push(uid);
                    }
                }

                // Repair according to multi-start strategy cycle.
                match iter % 3 {
                    0 => {
                        // Permute priorities among destroyed units of matching ExecUnitKind.
                        for i in 0..destroyed.len() {
                            let j = rng.next_usize(destroyed.len());
                            let ua = destroyed[i];
                            let ub = destroyed[j];
                            if graph.units[ua as usize].kind == graph.units[ub as usize].kind {
                                cand.unit_priority.swap(ua as usize, ub as usize);
                            }
                        }
                    }
                    1 => {
                        // Perturb priorities with kind-aware bubble-filling repair.
                        if !window_bw_units.is_empty() && (rng.next_u64() & 1) == 0 {
                            cand.defer_backward_weight = !cand.defer_backward_weight;
                        }
                        for &uid in &destroyed {
                            let u = &graph.units[uid as usize];
                            let jitter = ((rng.next_u64() % 50_001) as i32) - 25_000;
                            let bias = match u.kind {
                                ExecUnitKind::BackwardInput | ExecUnitKind::BackwardCombined
                                    if tight_mem =>
                                {
                                    10_000
                                }
                                ExecUnitKind::BackwardWeight => -5_000,
                                _ => 0,
                            };
                            cand.unit_priority[uid as usize] = cand.unit_priority[uid as usize]
                                .saturating_add(jitter)
                                .saturating_add(bias);
                        }
                    }
                    _ => {
                        // Coupled admission-cap + critical-path priority repair.
                        let base_cap = if cand.max_active_microbatches == 0 {
                            num_mbs
                        } else {
                            cand.max_active_microbatches
                        };
                        let step = if (rng.next_u64() & 1) == 0 { 1i32 } else { -1i32 };
                        cand.max_active_microbatches =
                            (base_cap as i32 + step).clamp(1, num_mbs as i32) as u32;
                        for &uid in &destroyed {
                            let delta = ((rng.next_u64() % 20_001) as i32) - 10_000;
                            cand.unit_priority[uid as usize] =
                                cand.unit_priority[uid as usize].saturating_add(delta);
                        }
                    }
                }

                if ctx.try_candidate(cand) {
                    ctx.polish_admission_and_bw(num_mbs);
                }
            }
        }

        if ctx.best_score < base_score - 1e-6 && ctx.best_plan != *plan {
            Some(ctx.best_plan)
        } else {
            None
        }
    }
}
