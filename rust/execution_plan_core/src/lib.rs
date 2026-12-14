// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Unified multi-threaded execution plan IR, stochastic simulator, verifier, calibrator,
//! and Open-Closed strategy search core.

pub mod calibrate;
pub mod engine;
pub mod eval;
pub mod ir;
pub mod moves;
pub mod plan;
pub mod seeds;
pub mod solvers;
pub mod traits;
pub mod verify;

#[cfg(feature = "python")]
pub mod pybindings;

use crate::traits::StrategyRegistry;

/// Build the default `StrategyRegistry` populated with all registered seed, move, and solver plugins.
pub fn default_registry() -> StrategyRegistry {
    let mut reg = StrategyRegistry::new();
    seeds::register_default_seeds(&mut reg);
    moves::register_default_moves(&mut reg);
    solvers::register_default_solvers(&mut reg);
    reg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibrate::{calibrate_hardware_profile, ClusterProbeFeedback, OpTraceSample};
    use crate::engine::{optimize_plans, SearchConfig};
    use crate::eval::{evaluate_tier1, evaluate_tier2_monte_carlo};
    use crate::ir::*;
    use crate::plan::{CommKind, EngineKind};

    fn synthetic_h200_cluster(num_gpus: u32, hbm_gib: u64) -> HardwareProfile {
        let mut devices = Vec::new();
        for g in 0..num_gpus {
            devices.push(DeviceSpec {
                id: g,
                kind: DeviceKind::Gpu,
                node_id: g / 8,
                numa_domain: (g % 8) / 4,
                mem_capacity_bytes: hbm_gib * (1u64 << 30),
                fragmentation_margin: 0.08,
                num_sms: 132,
            });
        }
        // Add one host CPU device per 8-GPU node.
        let num_nodes = num_gpus.div_ceil(8);
        for n in 0..num_nodes {
            devices.push(DeviceSpec {
                id: num_gpus + n,
                kind: DeviceKind::Cpu,
                node_id: n,
                numa_domain: 0,
                mem_capacity_bytes: 1024 * (1u64 << 30),
                fragmentation_margin: 0.05,
                num_sms: 96,
            });
        }
        HardwareProfile {
            devices,
            nvlink_p2p: LinkProfile {
                latency_us: 15.0,
                bandwidth_gb_s: 380.0,
                jitter_cv: 0.03,
                sm_footprint: 0,
                scale_factor: 1.0,
            },
            nvlink_collective: LinkProfile {
                latency_us: 40.0,
                bandwidth_gb_s: 300.0,
                jitter_cv: 0.05,
                sm_footprint: 16,
                scale_factor: 1.0,
            },
            rdma_p2p: LinkProfile {
                latency_us: 120.0,
                bandwidth_gb_s: 45.0,
                jitter_cv: 0.08,
                sm_footprint: 0,
                scale_factor: 1.0,
            },
            rdma_collective: LinkProfile {
                latency_us: 250.0,
                bandwidth_gb_s: 40.0,
                jitter_cv: 0.10,
                sm_footprint: 16,
                scale_factor: 1.0,
            },
            pcie_d2h: LinkProfile {
                latency_us: 30.0,
                bandwidth_gb_s: 45.0,
                jitter_cv: 0.05,
                sm_footprint: 0,
                scale_factor: 1.0,
            },
            pcie_h2d: LinkProfile {
                latency_us: 30.0,
                bandwidth_gb_s: 45.0,
                jitter_cv: 0.05,
                sm_footprint: 0,
                scale_factor: 1.0,
            },
            contention: ContentionMatrix::default(),
            comm_bucket_bytes: 256 * (1u64 << 20),
            allow_peer_offload: true,
            allow_cpu_state_offload: true,
        }
    }

    /// Build a looped sandwich model (Prelude + K_core x R loop + Coda) with split B_x / B_w.
    fn synthetic_looped_graph(
        k_core: u32,
        r_loops: u32,
        num_mbs: u32,
        ctx_mib: u64,
    ) -> TaskGraph {
        let total_depth = 1 + k_core * r_loops + 1; // prelude + looped core + coda
        let num_states = 1 + k_core + 1;
        let mut states = Vec::new();
        for s in 0..num_states {
            states.push(StateSpec {
                id: s,
                name: format!("state_{s}"),
                param_bytes: 256 * (1u64 << 20),
                grad_bytes: 256 * (1u64 << 20),
                opt_bytes: 1024 * (1u64 << 20),
                can_shard_fsdp: true,
                can_offload_cpu: true,
            });
        }
        let mk_dist = |c: f64| {
            DistributionSpec::from_samples(vec![c * 0.96, c * 0.99, c, c * 1.02, c * 1.06]).unwrap()
        };
        let profiles = vec![
            ExecUnitProfile {
                archetype_id: 0,
                name: "fwd".to_string(),
                gpu_latency: mk_dist(1500.0),
                cpu_latency: None,
                workspace_bytes: 64 * (1u64 << 20),
                workspace_p99_bytes: 80 * (1u64 << 20),
                saved_ctx_bytes: ctx_mib * (1u64 << 20),
                flops: 1_000_000_000,
            },
            ExecUnitProfile {
                archetype_id: 1,
                name: "bwd_x".to_string(),
                gpu_latency: mk_dist(1500.0),
                cpu_latency: None,
                workspace_bytes: 64 * (1u64 << 20),
                workspace_p99_bytes: 80 * (1u64 << 20),
                saved_ctx_bytes: 0,
                flops: 1_000_000_000,
            },
            ExecUnitProfile {
                archetype_id: 2,
                name: "bwd_w".to_string(),
                gpu_latency: mk_dist(1400.0),
                cpu_latency: None,
                workspace_bytes: 32 * (1u64 << 20),
                workspace_p99_bytes: 32 * (1u64 << 20),
                saved_ctx_bytes: 0,
                flops: 1_000_000_000,
            },
            ExecUnitProfile {
                archetype_id: 3,
                name: "reduce".to_string(),
                gpu_latency: mk_dist(50.0),
                cpu_latency: None,
                workspace_bytes: 0,
                workspace_p99_bytes: 0,
                saved_ctx_bytes: 0,
                flops: 0,
            },
            ExecUnitProfile {
                archetype_id: 4,
                name: "opt".to_string(),
                gpu_latency: mk_dist(200.0),
                cpu_latency: Some(mk_dist(1800.0)),
                workspace_bytes: 0,
                workspace_p99_bytes: 0,
                saved_ctx_bytes: 0,
                flops: 0,
            },
        ];

        let mut units: Vec<ExecUnit> = Vec::new();
        let mut values: Vec<Value> = Vec::new();

        let state_for_depth = |d: u32| -> u32 {
            if d == 0 {
                0
            } else if d == total_depth - 1 {
                num_states - 1
            } else {
                1 + ((d - 1) % k_core)
            }
        };

        // Track all B_w producers per state to wire Reduce -> Opt.
        let mut state_bw_vals: Vec<Vec<ValueId>> = vec![Vec::new(); num_states as usize];

        for mb in 0..num_mbs {
            let mut fwd_ids = Vec::with_capacity(total_depth as usize);
            let mut ctx_val_ids = Vec::with_capacity(total_depth as usize);
            let mut prev_act: Option<ValueId> = None;

            for d in 0..total_depth {
                let sid = state_for_depth(d);
                let loop_iter = if d > 0 && d < total_depth - 1 {
                    (d - 1) / k_core
                } else {
                    0
                };
                let uid = units.len() as UnitId;
                let mut inputs = Vec::new();
                if let Some(a) = prev_act {
                    inputs.push(a);
                    values[a as usize].consumers.push(uid);
                }
                let out_act = values.len() as ValueId;
                values.push(Value {
                    id: out_act,
                    kind: ValueKind::Transient,
                    nbytes: 16 * (1u64 << 20),
                    p99_nbytes: 16 * (1u64 << 20),
                    reducible: false,
                    producer: Some(uid),
                    consumers: Vec::new(),
                    state_id: None,
                });
                let ctx_val = values.len() as ValueId;
                values.push(Value {
                    id: ctx_val,
                    kind: ValueKind::AutogradCtx,
                    nbytes: ctx_mib * (1u64 << 20),
                    p99_nbytes: ctx_mib * (1u64 << 20),
                    reducible: false,
                    producer: Some(uid),
                    consumers: Vec::new(),
                    state_id: None,
                });
                units.push(ExecUnit {
                    id: uid,
                    archetype_id: 0,
                    kind: ExecUnitKind::Forward,
                    mesh: MeshSpec::default(),
                    microbatch: mb,
                    layer_id: d,
                    loop_iter,
                    state_id: Some(sid),
                    paired_forward: None,
                    inputs,
                    outputs: vec![out_act, ctx_val],
                    allow_cpu: false,
                });
                fwd_ids.push(uid);
                ctx_val_ids.push(ctx_val);
                prev_act = Some(out_act);
            }

            // Backward chain split into B_x and B_w.
            let mut prev_grad: Option<ValueId> = prev_act;
            for d in (0..total_depth).rev() {
                let sid = state_for_depth(d);
                let loop_iter = if d > 0 && d < total_depth - 1 {
                    (d - 1) / k_core
                } else {
                    0
                };
                let f_uid = fwd_ids[d as usize];
                let ctx_v = ctx_val_ids[d as usize];

                // B_x
                let bx_uid = units.len() as UnitId;
                let mut bx_inputs = vec![ctx_v];
                values[ctx_v as usize].consumers.push(bx_uid);
                if let Some(g) = prev_grad {
                    bx_inputs.push(g);
                    values[g as usize].consumers.push(bx_uid);
                }
                let out_grad = values.len() as ValueId;
                values.push(Value {
                    id: out_grad,
                    kind: ValueKind::Transient,
                    nbytes: 16 * (1u64 << 20),
                    p99_nbytes: 16 * (1u64 << 20),
                    reducible: false,
                    producer: Some(bx_uid),
                    consumers: Vec::new(),
                    state_id: None,
                });
                units.push(ExecUnit {
                    id: bx_uid,
                    archetype_id: 1,
                    kind: ExecUnitKind::BackwardInput,
                    mesh: MeshSpec::default(),
                    microbatch: mb,
                    layer_id: d,
                    loop_iter,
                    state_id: Some(sid),
                    paired_forward: Some(f_uid),
                    inputs: bx_inputs,
                    outputs: vec![out_grad],
                    allow_cpu: false,
                });

                // B_w (depends on prev_grad + ctx_v, NOT blocking upstream B_x!)
                let bw_uid = units.len() as UnitId;
                let mut bw_inputs = vec![ctx_v];
                values[ctx_v as usize].consumers.push(bw_uid);
                if let Some(g) = prev_grad {
                    bw_inputs.push(g);
                    values[g as usize].consumers.push(bw_uid);
                }
                let wgrad_v = values.len() as ValueId;
                values.push(Value {
                    id: wgrad_v,
                    kind: ValueKind::Transient,
                    nbytes: 0,
                    p99_nbytes: 0,
                    reducible: true,
                    producer: Some(bw_uid),
                    consumers: Vec::new(),
                    state_id: Some(sid),
                });
                units.push(ExecUnit {
                    id: bw_uid,
                    archetype_id: 2,
                    kind: ExecUnitKind::BackwardWeight,
                    mesh: MeshSpec::default(),
                    microbatch: mb,
                    layer_id: d,
                    loop_iter,
                    state_id: Some(sid),
                    paired_forward: Some(f_uid),
                    inputs: bw_inputs,
                    outputs: vec![wgrad_v],
                    allow_cpu: false,
                });
                state_bw_vals[sid as usize].push(wgrad_v);
                prev_grad = Some(out_grad);
            }
        }

        // Wire Reduce -> Opt per physical state.
        for sid in 0..num_states {
            let red_uid = units.len() as UnitId;
            let red_inputs = state_bw_vals[sid as usize].clone();
            for &v in &red_inputs {
                values[v as usize].consumers.push(red_uid);
            }
            let red_out = values.len() as ValueId;
            values.push(Value {
                id: red_out,
                kind: ValueKind::Transient,
                nbytes: 0,
                p99_nbytes: 0,
                reducible: false,
                producer: Some(red_uid),
                consumers: Vec::new(),
                state_id: Some(sid),
            });
            units.push(ExecUnit {
                id: red_uid,
                archetype_id: 3,
                kind: ExecUnitKind::Reduce,
                mesh: MeshSpec::default(),
                microbatch: 0,
                layer_id: sid,
                loop_iter: 0,
                state_id: Some(sid),
                paired_forward: None,
                inputs: red_inputs,
                outputs: vec![red_out],
                allow_cpu: false,
            });

            let opt_uid = units.len() as UnitId;
            values[red_out as usize].consumers.push(opt_uid);
            units.push(ExecUnit {
                id: opt_uid,
                archetype_id: 4,
                kind: ExecUnitKind::OptimizerStep,
                mesh: MeshSpec::default(),
                microbatch: 0,
                layer_id: sid,
                loop_iter: 0,
                state_id: Some(sid),
                paired_forward: None,
                inputs: vec![red_out],
                outputs: Vec::new(),
                allow_cpu: true,
            });
        }

        TaskGraph {
            units,
            values,
            states,
            profiles,
            num_microbatches: num_mbs,
            num_layers: total_depth,
            replica_factor: 1,
        }
    }

    #[test]
    fn test_end_to_end_optimization_and_calibration() {
        // K_core=4 looped R=4 on P=8 GPUs -> hybrid DPxPP/FSDP should crush naive 4-GPU-idle PP.
        let graph = synthetic_looped_graph(4, 4, 16, 256);
        let mut hw = synthetic_h200_cluster(8, 141);
        let reg = default_registry();
        let cfg = SearchConfig {
            num_iterations: 6,
            beam_width: 8,
            tier2_pool_size: 16,
            tier2_mc_trials: 16,
            top_k: 4,
            ..SearchConfig::default()
        };

        let plans = optimize_plans(&graph, &hw, &reg, &cfg, "test_fp").unwrap();
        assert!(!plans.is_empty());
        assert!(plans[0].metrics.feasible);
        assert!(plans[0].metrics.expected_step_us > 0.0);

        // Verify Tier-1 and Tier-2 agreement and calibration update.
        let (m1, _) = evaluate_tier1(&graph, &hw, &plans[0].plan).unwrap();
        let (m2, _) = evaluate_tier2_monte_carlo(&graph, &hw, &plans[0].plan, 16, 7).unwrap();
        assert!(m1.feasible && m2.feasible);

        let fb = ClusterProbeFeedback {
            plan_id: plans[0].plan.seed_name.clone(),
            oom: false,
            oom_device: None,
            measured_step_us: m2.expected_step_us * 1.12,
            predicted_step_us: m2.expected_step_us,
            per_device_measured_peak_bytes: m2
                .per_device_peak_bytes
                .iter()
                .map(|&b| b + 4 * (1u64 << 30))
                .collect(),
            per_device_predicted_peak_bytes: m2.per_device_peak_bytes.clone(),
            op_samples: vec![
                OpTraceSample {
                    unit_id: Some(0),
                    comm_kind: None,
                    device: 0,
                    engine: EngineKind::Compute,
                    predicted_us: 1500.0,
                    measured_us: 1650.0,
                    concurrent_engines: vec![EngineKind::Nccl],
                },
                OpTraceSample {
                    unit_id: None,
                    comm_kind: Some(CommKind::P2pSendRecv),
                    device: 0,
                    engine: EngineKind::NvlinkCe,
                    predicted_us: 60.0,
                    measured_us: 75.0,
                    concurrent_engines: vec![],
                },
            ],
        };
        let delta = calibrate_hardware_profile(&mut hw, &[fb]);
        assert_eq!(delta.num_op_samples, 2);
        assert!(delta.updated_sm_with_nccl > 1.12);
    }

    #[test]
    fn test_tight_hbm_triggers_recompute_or_offload() {
        // Tiny 16 GiB HBM forces memory-saving policies to achieve feasibility.
        let graph = synthetic_looped_graph(4, 2, 12, 512);
        let hw = synthetic_h200_cluster(4, 16);
        let reg = default_registry();
        let cfg = SearchConfig {
            num_iterations: 8,
            beam_width: 8,
            tier2_pool_size: 16,
            tier2_mc_trials: 8,
            top_k: 3,
            ..SearchConfig::default()
        };
        let plans = optimize_plans(&graph, &hw, &reg, &cfg, "tight_fp").unwrap();
        assert!(!plans.is_empty());
        assert!(
            plans[0].metrics.feasible,
            "expected optimizer to find a memory-feasible plan under 16 GiB HBM, peak={:?}",
            plans[0].metrics.per_device_p99_peak_bytes
        );
    }
}
