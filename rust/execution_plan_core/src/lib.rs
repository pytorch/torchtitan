// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Crate root for `execution_plan_core`: unified stochastic graph-to-topology compiler IR,
//! open-closed strategy contracts, formal verifier, shared-link flow simulator, multi-fidelity
//! optimizer, and native code generator.
//!
//! # Purpose and Design Rationale
//! Exposes a clean, layered architecture where every higher layer depends exclusively on the
//! immutable contracts in [`ir`] and [`traits`], ensuring open-closed extensibility with zero
//! circular dependencies.
//!
//! # Public API Overview
//! - [`ir`]: Symbolic parallelism-agnostic [`ir::TaskGraph`], arbitrary-depth physical
//!   [`ir::topology::ClusterTopology`], unified five-tuple [`ir::plan::PlanState`], and
//!   Batch-Lazy [`ir::probe::OracleTable`].
//! - [`traits`]: Open-closed plugin traits ([`traits::SeedGenerator`], [`traits::MoveOperator`],
//!   [`traits::SubproblemSolver`], [`traits::GraphRewriteRule`], [`traits::CodegenBackend`]) and
//!   [`traits::StrategyRegistry`].
//! - [`proto_codec`]: Single-source-of-truth Protobuf binary wire codec and embedded descriptor bytes.
//! - [`verify`]: Formal verification gate (static semantics, two-level deadlock checker, and
//!   unified lifetime-scoped sweep-line memory + 2D strip-packing offset allocator).
//! - [`eval`]: Shared-link discrete-event flow simulator, structured bottleneck extractor,
//!   Tier-1 deterministic evaluator, and Tier-2 empirical joint-bootstrap CRN evaluator.
//! - [`codegen`]: Native executable code generation backends (`CppAotCodegenBackend`).
//! - [`engine`]: Multi-fidelity Batch-Lazy optimization funnel and online residual calibrator.
//! - [`seeds`], [`moves`], [`solvers`], [`rewrites`]: Open-closed strategy plugin ecosystem
//!   (26 seeds, 12 bottleneck-guided moves, 9 exact/DP subproblem solvers, and 4 graph rewrites).
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::topology::ClusterTopology;
//!
//! let topo = ClusterTopology::single_node_nvswitch(8, 141 * (1u64 << 30));
//! assert!(topo.validate().is_ok());
//! assert_eq!(topo.gpu_devices().len(), 8);
//! ```

pub mod codegen;
pub mod engine;
pub mod eval;
pub mod ir;
pub mod moves;
pub mod proto_codec;
#[cfg(feature = "python")]
mod pybindings;
pub mod rewrites;
pub mod seeds;
pub mod solvers;
pub mod traits;
pub mod verify;

#[cfg(test)]
mod tests {
    use crate::eval::{evaluate_tier1, evaluate_tier2_crn};
    use crate::ir::plan::{
        BlockCompileMode, BlockParallelSpec, CommKind, CudaGraphSegment, DataLayout,
        EdgeLayoutSpec, EngineKind, OpKind, PlanState, ScheduleSpec, ScheduledOp,
        SlackInsertionPolicy, StateResidency,
        UnitBinding, ValueLifecycle,
    };
    use crate::ir::probe::{
        EmpiricalDistribution, JointStepSnapshot, OffsetBucket, OracleTable, ProbeKey, ProbeRecord,
        ProbeStatus,
    };
    use crate::ir::topology::{ClusterTopology, CollectiveAlgorithm};
    use crate::ir::{
        ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PlanError, PrecisionSpec,
        StateSpec, TaskGraph, ValueKind, ValueSpec, WaveTemplate,
    };
    use crate::verify::deadlock::verify_deadlock_free;
    use crate::verify::verify_plan;
    use std::collections::BTreeMap;

    fn sample_two_layer_graph(num_mbs: u32) -> TaskGraph {
        TaskGraph {
            units: vec![
                ExecUnit {
                    id: 0,
                    archetype_id: 0,
                    fqn: "layers.0".to_string(),
                    kind: ExecUnitKind::Forward,
                    layer_id: 0,
                    loop_iter: 0,
                    state_id: Some(0),
                    paired_forward: None,
                    inputs: vec![],
                    outputs: vec![0],
                    allow_cpu: false,
                    can_split_bw: true,
                    precision: PrecisionSpec::bf16(),
                    non_exportable: false,
                },
                ExecUnit {
                    id: 1,
                    archetype_id: 0,
                    fqn: "layers.1".to_string(),
                    kind: ExecUnitKind::Forward,
                    layer_id: 1,
                    loop_iter: 0,
                    state_id: Some(1),
                    paired_forward: None,
                    inputs: vec![0],
                    outputs: vec![1],
                    allow_cpu: false,
                    can_split_bw: true,
                    precision: PrecisionSpec::bf16(),
                    non_exportable: false,
                },
            ],
            values: vec![
                ValueSpec {
                    id: 0,
                    name: "h0".to_string(),
                    kind: ValueKind::Transient,
                    producer: Some(0),
                    consumers: vec![1],
                    shape: vec![1, 4096, 4096],
                    dtype_bytes: 2,
                    nbytes: 33_554_432,
                    is_dynamic_shape: false,
                    precision: PrecisionSpec::bf16(),
                },
                ValueSpec {
                    id: 1,
                    name: "h1".to_string(),
                    kind: ValueKind::Transient,
                    producer: Some(1),
                    consumers: vec![],
                    shape: vec![1, 4096, 4096],
                    dtype_bytes: 2,
                    nbytes: 33_554_432,
                    is_dynamic_shape: false,
                    precision: PrecisionSpec::bf16(),
                },
            ],
            states: vec![
                StateSpec {
                    id: 0,
                    name: "layers.0".to_string(),
                    param_bytes: 400_000_000,
                    grad_bytes: 400_000_000,
                    opt_bytes: 1_600_000_000,
                    optimizer_kind: "AdamW".to_string(),
                    can_shard: true,
                    can_offload_cpu: true,
                    tied_unit_ids: vec![0],
                    expert_param_bytes: 0,
                },
                StateSpec {
                    id: 1,
                    name: "layers.1".to_string(),
                    param_bytes: 400_000_000,
                    grad_bytes: 400_000_000,
                    opt_bytes: 1_600_000_000,
                    optimizer_kind: "AdamW".to_string(),
                    can_shard: true,
                    can_offload_cpu: true,
                    tied_unit_ids: vec![1],
                    expert_param_bytes: 0,
                },
            ],
            archetypes: vec![ArchetypeSpec {
                id: 0,
                name: "TransformerBlock".to_string(),
                is_moe: false,
                num_experts: 0,
                top_k: 0,
                remat_modes: vec!["none".to_string(), "full".to_string()],
                precision: PrecisionSpec::bf16(),
            }],
            wave: WaveTemplate::new(num_mbs, 32),
            shape_bucket_key: "B1_S4096_D4096".to_string(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        }
    }

    #[test]
    fn test_task_graph_validation_and_cycle_rejection() {
        let g = sample_two_layer_graph(64);
        assert!(g.validate().is_ok());
        assert!(g.wave.is_symbolic_periodic());
        let roundtrip = TaskGraph::from_json(&g.to_json().unwrap()).unwrap();
        assert_eq!(g, roundtrip);

        let mut cyclic = g.clone();
        cyclic.units[0].inputs.push(1);
        assert!(matches!(cyclic.validate(), Err(PlanError::InvalidGraph(_))));

        let mut lossy = g.clone();
        lossy.units[0].precision = PrecisionSpec::fp8_e4m3_opt_in();
        assert!(matches!(lossy.validate(), Err(PlanError::InvalidGraph(_))));
    }

    #[test]
    fn test_cluster_topology_presets_and_routing() {
        let single = ClusterTopology::single_node_nvswitch(8, 141 * (1u64 << 30));
        assert!(single.validate().is_ok());
        assert_eq!(single.gpu_devices().len(), 8);
        assert_eq!(single.host_cpu_for_gpu(3), Some(8));

        let fat = ClusterTopology::rail_optimized_fat_tree(8, 8, 141 * (1u64 << 30), 2.0);
        assert!(fat.validate().is_ok());
        assert_eq!(fat.gpu_devices().len(), 64);
        assert!(fat.route_links(0, 8).len() < fat.route_links(0, 9).len());
        let fat_rt = ClusterTopology::from_json(&fat.to_json().unwrap()).unwrap();
        assert_eq!(fat, fat_rt);

        let asym = ClusterTopology::asymmetric_pcie_numa(80 * (1u64 << 30));
        assert!(asym.validate().is_ok());
        assert_eq!(asym.lca_domain(0, 3), Some(1));
        assert_eq!(asym.lca_domain(0, 4), Some(0));

        let nvl = ClusterTopology::nvl72_multi_rack(4, 16, 192 * (1u64 << 30));
        assert!(nvl.validate().is_ok());
        assert_eq!(nvl.gpu_devices().len(), 64);
    }

    #[test]
    fn test_two_level_deadlock_and_channel_bound_verification() {
        let topo = ClusterTopology::single_node_nvswitch(4, 80 * (1u64 << 30));

        // 1. Cross-paradigm FSDP2 gang-barrier <-> P2P cycle must be rejected statically.
        // Rank 0: P2P(1->0) then Collective(0,1)
        // Rank 1: Collective(0,1) then P2P(1->0)
        // Wait: express via explicit op.deps: Collective(0,1) depends on P2P(1->0), while
        // P2P(1->0) depends on Collective(0,1) on rank 1's stream -> cycle!
        let cyclic_timeline = vec![
            ScheduledOp {
                op_id: 0,
                kind: OpKind::Comm {
                    kind: CommKind::AllGather,
                    alg: CollectiveAlgorithm::Ring,
                    value_id: None,
                    state_id: Some(0),
                    src_devices: vec![0, 1],
                    dst_devices: vec![0, 1],
                    nbytes: 1_000_000,
                },
                devices: vec![0, 1],
                engine: EngineKind::Collective,
                start_us: 0.0,
                end_us: 10.0,
                deps: vec![1],
            },
            ScheduledOp {
                op_id: 1,
                kind: OpKind::Comm {
                    kind: CommKind::P2pSendRecv,
                    alg: CollectiveAlgorithm::DirectP2p,
                    value_id: Some(0),
                    state_id: None,
                    src_devices: vec![1],
                    dst_devices: vec![0],
                    nbytes: 1_000_000,
                },
                devices: vec![1, 0],
                engine: EngineKind::P2pBackwardChannel,
                start_us: 10.0,
                end_us: 20.0,
                deps: vec![0],
            },
        ];
        assert!(matches!(
            verify_deadlock_free(&topo, &cyclic_timeline),
            Err(PlanError::DeadlockDetected(_))
        ));

        // 2. Wrong directional P2P channel rejected.
        let wrong_dir = vec![ScheduledOp {
            op_id: 0,
            kind: OpKind::Comm {
                kind: CommKind::P2pSendRecv,
                alg: CollectiveAlgorithm::DirectP2p,
                value_id: Some(0),
                state_id: None,
                src_devices: vec![2],
                dst_devices: vec![1],
                nbytes: 1_000_000,
            },
            devices: vec![2, 1],
            engine: EngineKind::P2pForwardChannel,
            start_us: 0.0,
            end_us: 10.0,
            deps: vec![],
        }];
        assert!(matches!(
            verify_deadlock_free(&topo, &wrong_dir),
            Err(PlanError::DeadlockDetected(_))
        ));

        // 3. Hardware concurrent collective channel overflow rejected (max_concurrent_collectives = 8).
        let overloaded: Vec<ScheduledOp> = (0..10u32)
            .map(|i| ScheduledOp {
                op_id: i,
                kind: OpKind::Comm {
                    kind: CommKind::AllGather,
                    alg: CollectiveAlgorithm::Ring,
                    value_id: None,
                    state_id: Some(0),
                    src_devices: vec![0, 1],
                    dst_devices: vec![0, 1],
                    nbytes: 1_000_000,
                },
                devices: vec![0, 1],
                engine: EngineKind::Collective,
                start_us: 0.0,
                end_us: 50.0,
                deps: vec![],
            })
            .collect();
        assert!(matches!(
            verify_deadlock_free(&topo, &overloaded),
            Err(PlanError::HardwareChannelExceeded { .. })
        ));
    }

    #[test]
    fn test_flow_sim_same_rail_beats_cross_rail_and_unified_pool_strip_packing() {
        let g = sample_two_layer_graph(8);
        let topo = ClusterTopology::rail_optimized_fat_tree(2, 8, 141 * (1u64 << 30), 2.0);
        let mut oracle = OracleTable::new();
        let dist = EmpiricalDistribution::from_samples(vec![500.0, 510.0, 520.0, 560.0]).unwrap();
        oracle.insert(ProbeRecord {
            key: ProbeKey::BlockExec {
                archetype_id: 0,
                kind: ExecUnitKind::Forward,
                parallel: BlockParallelSpec::local(),
                remat_mode: "none".to_string(),
                compile_mode: BlockCompileMode::AotInductorCudaGraph,
                precision: PrecisionSpec::bf16(),
            },
            latency: dist,
            peak_mem_delta_bytes: 128 * (1u64 << 20),
            steady_mem_delta_bytes: 64 * (1u64 << 20),
            status: ProbeStatus::Ok,
        });
        oracle.joint_snapshots.push(JointStepSnapshot {
            step_index: 0,
            step_residual_ratio: 1.02,
            moe_layer_skew_ratios: BTreeMap::new(),
        });
        oracle.joint_snapshots.push(JointStepSnapshot {
            step_index: 1,
            step_residual_ratio: 1.12,
            moe_layer_skew_ratios: BTreeMap::new(),
        });

        let make_plan = |dev0: u32, dev1: u32| PlanState {
            seed_name: "pp2".to_string(),
            unit_bindings: vec![
                UnitBinding {
                    devices: vec![dev0],
                    parallel: BlockParallelSpec::local(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                UnitBinding {
                    devices: vec![dev1],
                    parallel: BlockParallelSpec::local(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
            ],
            edge_layouts: vec![EdgeLayoutSpec::default(), EdgeLayoutSpec::default()],
            state_residencies: vec![
                StateResidency::single_resident(0, dev0),
                StateResidency::single_resident(1, dev1),
            ],
            value_lifecycles: vec![ValueLifecycle::Keep, ValueLifecycle::Keep],
            schedule: ScheduleSpec {
                unit_priority: vec![10, 5],
                mb_priority_slope: 256,
                max_active_microbatches: 8,
                defer_backward_weight: true,
                slack_insertion_policy: SlackInsertionPolicy::InFlightLookaheadGuard,
                staggered_optimizer: false,
                cuda_graph_segments: vec![],
            },
        };

        // Same-rail (GPU 0 -> GPU 8) vs cross-rail (GPU 0 -> GPU 9, traverses oversubscribed Spine).
        let same_rail_plan = make_plan(0, 8);
        let cross_rail_plan = make_plan(0, 9);
        let t1_same = evaluate_tier1(&g, &topo, &oracle, &same_rail_plan, 0.05);
        let t1_cross = evaluate_tier1(&g, &topo, &oracle, &cross_rail_plan, 0.05);
        assert!(t1_same.metrics.feasible);
        assert!(t1_cross.metrics.feasible);
        assert!(t1_same.metrics.deterministic_step_us <= t1_cross.metrics.deterministic_step_us);

        // Verify 2D strip-packed offsets never overlap in both time and memory on any GPU.
        for i in 0..t1_same.memory_offsets.len() {
            for j in (i + 1)..t1_same.memory_offsets.len() {
                let a = &t1_same.memory_offsets[i];
                let b = &t1_same.memory_offsets[j];
                if a.device == b.device {
                    let time_overlap = !(a.death_op < b.birth_op || b.death_op < a.birth_op);
                    let mem_overlap = !(a.offset_bytes + a.size_bytes <= b.offset_bytes
                        || b.offset_bytes + b.size_bytes <= a.offset_bytes);
                    assert!(
                        !(time_overlap && mem_overlap),
                        "MemoryOffset collision between {} and {}",
                        a.label,
                        b.label
                    );
                }
            }
        }

        // Tier-2 CRN Monte Carlo with joint bootstrap replay produces CVaR_95 >= mean.
        let t2 = evaluate_tier2_crn(&g, &topo, &oracle, &same_rail_plan, 32, 0.15, 42, 0.05);
        assert!(t2.metrics.feasible);
        assert!(t2.metrics.cvar95_step_us >= t2.metrics.expected_step_us);
        assert!(t2.metrics.objective_us > t2.metrics.expected_step_us);

        // Verify CUDA Graph segment check catches dynamic-shape value inside a segment.
        let mut dyn_g = g.clone();
        dyn_g.values[0].is_dynamic_shape = true;
        let mut bad_cg_plan = same_rail_plan.clone();
        bad_cg_plan.schedule.cuda_graph_segments.push(CudaGraphSegment {
            segment_id: 0,
            device: 0,
            start_op_idx: 0,
            end_op_idx: 0,
        });
        assert!(matches!(
            verify_plan(&dyn_g, &topo, &oracle, &bad_cg_plan, &t1_same.timeline, 0.05),
            Err(PlanError::CodegenUnrealizable(_))
        ));
    }

    #[test]
    fn test_symbolic_wave_scales_large_microbatch_count_without_ir_explosion() {
        let g = sample_two_layer_graph(256);
        assert!(g.wave.is_symbolic_periodic());
        let topo = ClusterTopology::single_node_nvswitch(2, 141 * (1u64 << 30));
        let plan = PlanState {
            seed_name: "pp2_large_m".to_string(),
            unit_bindings: vec![
                UnitBinding {
                    devices: vec![0],
                    parallel: BlockParallelSpec::local(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                UnitBinding {
                    devices: vec![1],
                    parallel: BlockParallelSpec::local(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
            ],
            edge_layouts: vec![EdgeLayoutSpec::default(), EdgeLayoutSpec::default()],
            state_residencies: vec![
                StateResidency::single_resident(0, 0),
                StateResidency::single_resident(1, 1),
            ],
            value_lifecycles: vec![ValueLifecycle::Keep, ValueLifecycle::Keep],
            schedule: ScheduleSpec {
                unit_priority: vec![10, 5],
                mb_priority_slope: 256,
                max_active_microbatches: 32,
                defer_backward_weight: true,
                slack_insertion_policy: SlackInsertionPolicy::InFlightLookaheadGuard,
                staggered_optimizer: false,
                cuda_graph_segments: vec![],
            },
        };
        let out = evaluate_tier1(&g, &topo, &OracleTable::new(), &plan, 0.05);
        assert!(out.metrics.feasible);
        // Timeline stays compact (33 simulated mbs, not 256) while step_us scales to full M=256.
        assert!(out.timeline.len() < 150);
        assert!(out.metrics.deterministic_step_us > 20_000.0);
        assert_eq!(OffsetBucket::from_fraction(0.76), OffsetBucket::Phase75);
    }

    #[test]
    fn test_heterogeneous_layout_redistribution_and_degraded_link_sensitivity() {
        let g = sample_two_layer_graph(4);
        let topo_healthy = ClusterTopology::asymmetric_pcie_numa(80 * (1u64 << 30));
        let mut topo_degraded = topo_healthy.clone();
        // Degrade the cross-island UPI bridge link by 4x.
        for link in &mut topo_degraded.links {
            if link.domain_id == 0 {
                link.bandwidth_bytes_per_us *= 0.25;
            }
        }
        let plan = PlanState {
            seed_name: "hetero_redist".to_string(),
            unit_bindings: vec![
                UnitBinding {
                    devices: vec![0, 1],
                    parallel: BlockParallelSpec::new(1, 1, 2, 2, 1, 1),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                UnitBinding {
                    devices: vec![4, 5],
                    parallel: BlockParallelSpec::new(1, 1, 2, 2, 1, 1),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
            ],
            edge_layouts: vec![
                EdgeLayoutSpec {
                    src_layout: DataLayout::ShardSeq,
                    dst_layout: DataLayout::ShardHidden,
                    comm_alg: CollectiveAlgorithm::Hierarchical,
                },
                EdgeLayoutSpec::default(),
            ],
            state_residencies: vec![
                StateResidency::fsdp2(0, vec![0, 1], true),
                StateResidency::fsdp2(1, vec![4, 5], true),
            ],
            value_lifecycles: vec![ValueLifecycle::Keep, ValueLifecycle::Keep],
            schedule: ScheduleSpec {
                unit_priority: vec![10, 5],
                mb_priority_slope: 256,
                max_active_microbatches: 4,
                defer_backward_weight: true,
                slack_insertion_policy: SlackInsertionPolicy::InFlightLookaheadGuard,
                staggered_optimizer: false,
                cuda_graph_segments: vec![],
            },
        };
        let healthy = evaluate_tier1(&g, &topo_healthy, &OracleTable::new(), &plan, 0.05);
        let degraded = evaluate_tier1(&g, &topo_degraded, &OracleTable::new(), &plan, 0.05);
        assert!(healthy.metrics.feasible);
        assert!(degraded.metrics.feasible);
        assert!(degraded.metrics.deterministic_step_us > healthy.metrics.deterministic_step_us);
        assert!(healthy
            .timeline
            .iter()
            .any(|op| matches!(op.kind, OpKind::Comm { kind: CommKind::Redistribute, .. })));
    }

    #[test]
    fn test_cpp_aot_codegen_emits_baked_tables_and_cuda_graph_segments() {
        use crate::codegen::CppAotCodegenBackend;
        use crate::ir::plan::CompiledPlan;
        use crate::traits::CodegenBackend;

        let g = sample_two_layer_graph(4);
        let topo = ClusterTopology::single_node_nvswitch(2, 141 * (1u64 << 30));
        let mut plan = PlanState {
            seed_name: "pp2_cg".to_string(),
            unit_bindings: vec![
                UnitBinding {
                    devices: vec![0],
                    parallel: BlockParallelSpec::local(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                UnitBinding {
                    devices: vec![1],
                    parallel: BlockParallelSpec::local(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
            ],
            edge_layouts: vec![EdgeLayoutSpec::default(), EdgeLayoutSpec::default()],
            state_residencies: vec![
                StateResidency::single_resident(0, 0),
                StateResidency::single_resident(1, 1),
            ],
            value_lifecycles: vec![ValueLifecycle::Keep, ValueLifecycle::Keep],
            schedule: ScheduleSpec {
                unit_priority: vec![10, 5],
                mb_priority_slope: 256,
                max_active_microbatches: 4,
                defer_backward_weight: true,
                slack_insertion_policy: SlackInsertionPolicy::InFlightLookaheadGuard,
                staggered_optimizer: false,
                cuda_graph_segments: vec![CudaGraphSegment {
                    segment_id: 0,
                    device: 0,
                    start_op_idx: 0,
                    end_op_idx: 0,
                }],
            },
        };
        let out = evaluate_tier1(&g, &topo, &OracleTable::new(), &plan, 0.05);
        assert!(out.metrics.feasible);
        let compiled = CompiledPlan {
            fingerprint: "a1b2c3d4e5f60708".to_string(),
            plan: plan.clone(),
            metrics: out.metrics,
            timeline: out.timeline,
            memory_offsets: out.memory_offsets,
            unified_pool_bytes_per_device: out.unified_pool_bytes_per_device,
        };
        let backend = CppAotCodegenBackend::new();
        let art = backend.generate_plan_code(&g, &topo, &compiled).unwrap();
        assert_eq!(art.file_extension, "cpp");
        assert_eq!(art.entry_symbol, "PyInit_ep_plan_a1b2c3d4e5f60708");
        assert!(art.source_code.contains("cudaGraphLaunch"));
        assert!(art.source_code.contains("ep_pool_enter_scope"));
        assert!(art.source_code.contains("kCgSegments"));

        // Infeasible CompiledPlan must be rejected loudly by codegen.
        let mut bad_compiled = compiled;
        bad_compiled.metrics.feasible = false;
        assert!(matches!(
            backend.generate_plan_code(&g, &topo, &bad_compiled),
            Err(PlanError::CodegenUnrealizable(_))
        ));
        plan.seed_name.clear();
    }

    #[test]
    fn test_phase4_default_registry_batch_lazy_optimizer_and_online_calibrator() {
        use crate::engine::calibrate::{calibrate_oracle_from_samples, CalibrationSample};
        use crate::engine::{
            build_default_registry, collect_seed_missing_probes, optimize_plan_batch_lazy,
            SearchOptions,
        };

        let reg = build_default_registry();
        assert_eq!(reg.seeds.len(), 26);
        assert_eq!(reg.moves.len(), 12);
        assert_eq!(reg.solvers.len(), 9);

        // Build an 8-layer heterogeneous graph (with 1 MoE layer) on 8xH200 NVSwitch topology.
        let mut g = sample_two_layer_graph(8);
        g.archetypes.push(ArchetypeSpec {
            id: 1,
            name: "MoEBlock".to_string(),
            is_moe: true,
            num_experts: 8,
            top_k: 2,
            remat_modes: vec!["none".to_string(), "full".to_string()],
            precision: PrecisionSpec::bf16(),
        });
        g.units.clear();
        g.values.clear();
        g.states.clear();
        for l in 0..8u32 {
            let is_moe = l % 2 == 1;
            let in_vids = if l == 0 { vec![] } else { vec![l - 1] };
            g.units.push(ExecUnit {
                id: l,
                archetype_id: if is_moe { 1 } else { 0 },
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: in_vids,
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < 8 { vec![l + 1] } else { vec![] },
                shape: vec![2, 1024, 1024],
                dtype_bytes: 2,
                nbytes: 4_194_304,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: 100_000_000,
                grad_bytes: 100_000_000,
                opt_bytes: 400_000_000,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: 0,
            });
        }
        assert!(g.validate().is_ok());

        let topo = ClusterTopology::single_node_nvswitch(8, 141 * (1u64 << 30));
        let mut oracle = OracleTable::new();
        let missing = collect_seed_missing_probes(&g, &topo, &oracle, &reg, 0.05).unwrap();
        assert!(!missing.is_empty());

        let opts = SearchOptions {
            num_iterations: 3,
            beam_width: 6,
            tier2_pool_size: 10,
            tier2_mc_trials: 16,
            top_k: 4,
            cvar_weight: 0.15,
            subproblem_budget_ms: 15,
            compile_budget_ms: 5_000,
            random_seed: 7,
            fragmentation_margin: 0.05,
            use_seeds: true,
        };
        let res = optimize_plan_batch_lazy(&g, &topo, &oracle, &reg, &opts).unwrap();
        assert!(!res.top_plans.is_empty());
        assert!(res.feasible_candidates_found >= 4);
        assert!(res.total_candidates_evaluated >= 15);
        // Verify top_plans are sorted ascending by stochastic CVaR objective.
        for pair in res.top_plans.windows(2) {
            assert!(pair[0].metrics.objective_us <= pair[1].metrics.objective_us + 1e-6);
        }

        // Verify online residual calibrator reduces MAPE and populates JointStepSnapshots.
        let samples = vec![
            CalibrationSample {
                predicted_us: 1000.0,
                actual_us: 1120.0,
                moe_layer_skew_ratios: BTreeMap::new(),
            },
            CalibrationSample {
                predicted_us: 2000.0,
                actual_us: 2220.0,
                moe_layer_skew_ratios: BTreeMap::new(),
            },
            CalibrationSample {
                predicted_us: 1500.0,
                actual_us: 1680.0,
                moe_layer_skew_ratios: BTreeMap::new(),
            },
        ];
        let summary = calibrate_oracle_from_samples(&mut oracle, &samples);
        assert_eq!(summary.num_samples, 3);
        assert!(summary.calibrated_mape < summary.raw_mape);
        assert_eq!(oracle.joint_snapshots.len(), 3);
    }

    #[test]
    fn test_phase4_multinode_64gpu_fat_tree_optimization() {
        use crate::engine::{build_default_registry, optimize_plan_batch_lazy, SearchOptions};

        let g = sample_two_layer_graph(16);
        let topo = ClusterTopology::rail_optimized_fat_tree(8, 8, 141 * (1u64 << 30), 2.0);
        let reg = build_default_registry();
        let opts = SearchOptions {
            num_iterations: 2,
            beam_width: 4,
            tier2_pool_size: 6,
            tier2_mc_trials: 8,
            top_k: 3,
            cvar_weight: 0.15,
            subproblem_budget_ms: 15,
            compile_budget_ms: 4_000,
            random_seed: 11,
            fragmentation_margin: 0.05,
            use_seeds: true,
        };
        let res = optimize_plan_batch_lazy(&g, &topo, &OracleTable::new(), &reg, &opts).unwrap();
        assert!(!res.top_plans.is_empty());
        assert!(res.top_plans[0].metrics.feasible);
    }

    #[test]
    fn test_event_driven_1f1b_pipeline_interleaves_microbatches_with_low_bubble() {
        use crate::ir::probe::{EmpiricalDistribution, ProbeKey, ProbeRecord, ProbeStatus};
        use crate::seeds::classic_pp::Contiguous1F1BSeed;
        use crate::traits::SeedGenerator;
        use crate::verify::deadlock::verify_deadlock_free;

        // Build a 4-layer forward+backward DAG with 8 microbatches on 4 GPUs (1 layer per stage).
        let mut g = sample_two_layer_graph(8);
        g.units.clear();
        g.values.clear();
        g.states.clear();
        let num_layers = 4u32;
        for l in 0..num_layers {
            let in_vids = if l == 0 { vec![] } else { vec![l - 1] };
            g.units.push(ExecUnit {
                id: l,
                archetype_id: 0,
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: in_vids,
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < num_layers {
                    vec![l + 1]
                } else {
                    vec![]
                },
                shape: vec![2, 512, 1024],
                dtype_bytes: 2,
                nbytes: 2_097_152,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: 64_000_000,
                grad_bytes: 64_000_000,
                opt_bytes: 256_000_000,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: 0,
            });
        }
        // Append reverse-order BackwardCombined units chained via gradient values.
        for rev_idx in 0..num_layers {
            let l = num_layers - 1 - rev_idx;
            let bwd_uid = num_layers + rev_idx;
            let out_grad_vid = num_layers + rev_idx;
            let mut bwd_inputs = vec![l];
            if rev_idx > 0 {
                bwd_inputs.push(num_layers + rev_idx - 1);
            }
            g.units.push(ExecUnit {
                id: bwd_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: bwd_inputs,
                outputs: vec![out_grad_vid],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(bwd_uid);
            g.values.push(ValueSpec {
                id: out_grad_vid,
                name: format!("grad_h{l}"),
                kind: ValueKind::Grad,
                producer: Some(bwd_uid),
                consumers: if rev_idx + 1 < num_layers {
                    vec![bwd_uid + 1]
                } else {
                    vec![]
                },
                shape: vec![2, 512, 1024],
                dtype_bytes: 2,
                nbytes: 2_097_152,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states[l as usize].tied_unit_ids.push(bwd_uid);
        }
        assert!(g.validate().is_ok());

        let topo = ClusterTopology::single_node_nvswitch(4, 141 * (1u64 << 30));
        let mut oracle = OracleTable::new();
        for (kind, dur_us) in [
            (ExecUnitKind::Forward, 1000.0),
            (ExecUnitKind::BackwardCombined, 2000.0),
        ] {
            let key = ProbeKey::BlockExec {
                archetype_id: 0,
                kind,
                parallel: BlockParallelSpec::local(),
                remat_mode: "none".to_string(),
                precision: PrecisionSpec::bf16(),
                compile_mode: BlockCompileMode::AotInductorCudaGraph,
            };
            oracle.insert(ProbeRecord {
                key,
                latency: EmpiricalDistribution::from_samples(vec![dur_us]).unwrap(),
                peak_mem_delta_bytes: 16_000_000,
                steady_mem_delta_bytes: 8_000_000,
                status: ProbeStatus::Ok,
            });
        }

        let seeds = Contiguous1F1BSeed.generate(&g, &topo, &oracle);
        let plan = seeds
            .iter()
            .find(|p| p.seed_name == "contiguous_1f1b_pp4")
            .expect("contiguous_1f1b_pp4 seed should be generated");
        let out = evaluate_tier1(&g, &topo, &oracle, plan, 0.05);
        assert!(out.metrics.feasible);
        verify_deadlock_free(&topo, &out.timeline).expect("interleaved 1F1B must be deadlock-free");

        // Total compute work per stage is 8 * (1000 + 2000) = 24,000 us.
        // Serial execution across 4 stages would take 4 * 24,000 = 96,000 us (75% bubble).
        // True 1F1B interleaving achieves (8 + 4 - 1) * 3000 = 33,000 us (~27% bubble).
        let total_compute_us: f64 = out
            .timeline
            .iter()
            .filter(|op| matches!(op.kind, OpKind::ExecUnit { .. }))
            .map(|op| op.end_us - op.start_us)
            .sum();
        let bubble_rate = 1.0 - total_compute_us / (4.0 * out.metrics.deterministic_step_us);
        assert!(
            bubble_rate < 0.40,
            "expected interleaved 1F1B bubble rate < 40%, got {:.1}% (step_us={:.1})",
            bubble_rate * 100.0,
            out.metrics.deterministic_step_us
        );
    }

    #[test]
    fn test_defer_grad_sync_and_prefetch_distance_modeling() {
        use crate::ir::probe::{EmpiricalDistribution, ProbeKey, ProbeRecord, ProbeStatus};
        use crate::seeds::data_sharding::FsdpReplicatedSeed;
        use crate::traits::SeedGenerator;

        let mut g = sample_two_layer_graph(4);
        // Append backward units so ReduceScatter ops are emitted for FSDP2.
        for rev_idx in 0..2u32 {
            let l = 1 - rev_idx;
            let bwd_uid = 2 + rev_idx;
            let grad_vid = 2 + rev_idx;
            let mut inputs = vec![l];
            if rev_idx > 0 {
                inputs.push(grad_vid - 1);
            }
            g.units.push(ExecUnit {
                id: bwd_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs,
                outputs: vec![grad_vid],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(bwd_uid);
            g.values.push(ValueSpec {
                id: grad_vid,
                name: format!("grad_h{l}"),
                kind: ValueKind::Grad,
                producer: Some(bwd_uid),
                consumers: if rev_idx == 0 { vec![bwd_uid + 1] } else { vec![] },
                shape: vec![2, 1024, 1024],
                dtype_bytes: 2,
                nbytes: 4_194_304,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states[l as usize].tied_unit_ids.push(bwd_uid);
        }
        assert!(g.validate().is_ok());

        let topo = ClusterTopology::single_node_nvswitch(4, 141 * (1u64 << 30));
        let mut oracle = OracleTable::new();
        for (kind, dur_us) in [
            (ExecUnitKind::Forward, 2000.0),
            (ExecUnitKind::BackwardCombined, 4000.0),
        ] {
            let key = ProbeKey::BlockExec {
                archetype_id: 0,
                kind,
                parallel: BlockParallelSpec::local(),
                remat_mode: "none".to_string(),
                precision: PrecisionSpec::bf16(),
                compile_mode: BlockCompileMode::AotInductorCudaGraph,
            };
            oracle.insert(ProbeRecord {
                key,
                latency: EmpiricalDistribution::from_samples(vec![dur_us]).unwrap(),
                peak_mem_delta_bytes: 8_000_000,
                steady_mem_delta_bytes: 4_000_000,
                status: ProbeStatus::Ok,
            });
        }

        let seeds = FsdpReplicatedSeed.generate(&g, &topo, &oracle);
        let sync_plan = seeds
            .iter()
            .find(|p| p.seed_name == "fsdp2_zero3")
            .expect("fsdp2_zero3 seed");
        let nosync_plan = seeds
            .iter()
            .find(|p| p.seed_name == "fsdp2_zero3_nosync")
            .expect("fsdp2_zero3_nosync seed");

        let sync_out = evaluate_tier1(&g, &topo, &oracle, sync_plan, 0.05);
        let nosync_out = evaluate_tier1(&g, &topo, &oracle, nosync_plan, 0.05);
        assert!(sync_out.metrics.feasible);
        assert!(nosync_out.metrics.feasible);

        let count_rs = |ops: &[crate::ir::plan::ScheduledOp]| {
            ops.iter()
                .filter(|op| {
                    matches!(
                        op.kind,
                        OpKind::Comm {
                            kind: CommKind::ReduceScatter,
                            ..
                        }
                    )
                })
                .count()
        };
        assert!(
            count_rs(&nosync_out.timeline) < count_rs(&sync_out.timeline),
            "defer_grad_sync should emit fewer ReduceScatter ops ({} vs {})",
            count_rs(&nosync_out.timeline),
            count_rs(&sync_out.timeline)
        );
        assert!(
            nosync_out.metrics.bottleneck.memory_peak_bytes
                > sync_out.metrics.bottleneck.memory_peak_bytes,
            "defer_grad_sync must account for unsharded gradient accumulation HBM"
        );

        // Comparing prefetch_distance=0 vs prefetch_distance=1: prefetch_distance=1 hides AllGather.
        let mut no_prefetch = sync_plan.clone();
        for st in &mut no_prefetch.state_residencies {
            st.prefetch_distance = 0;
        }
        let no_pf_out = evaluate_tier1(&g, &topo, &oracle, &no_prefetch, 0.05);
        assert!(no_pf_out.metrics.feasible);
        assert!(
            sync_out.metrics.deterministic_step_us <= no_pf_out.metrics.deterministic_step_us,
            "prefetch_distance=1 ({:.1} us) should be <= prefetch_distance=0 ({:.1} us)",
            sync_out.metrics.deterministic_step_us,
            no_pf_out.metrics.deterministic_step_us
        );
    }

    #[test]
    fn test_unsupported_compile_mode_probe_demotes_archetype_to_explicit_python_op() {
        use crate::engine::{build_default_registry, optimize_plan_batch_lazy, SearchOptions};
        use crate::ir::probe::{EmpiricalDistribution, ProbeKey, ProbeRecord, ProbeStatus};

        let g = sample_two_layer_graph(2);
        let topo = ClusterTopology::single_node_nvswitch(2, 141 * (1u64 << 30));
        let reg = build_default_registry();
        let mut oracle = OracleTable::new();
        oracle.insert(ProbeRecord {
            key: ProbeKey::BlockExec {
                archetype_id: 0,
                kind: ExecUnitKind::Forward,
                parallel: BlockParallelSpec::local(),
                remat_mode: "none".to_string(),
                precision: PrecisionSpec::bf16(),
                compile_mode: BlockCompileMode::AotInductorCudaGraph,
            },
            latency: EmpiricalDistribution::from_samples(vec![1000.0]).unwrap(),
            peak_mem_delta_bytes: 0,
            steady_mem_delta_bytes: 0,
            status: ProbeStatus::Unsupported,
        });
        let opts = SearchOptions {
            num_iterations: 2,
            beam_width: 4,
            tier2_pool_size: 4,
            tier2_mc_trials: 4,
            top_k: 2,
            cvar_weight: 0.15,
            subproblem_budget_ms: 10,
            compile_budget_ms: 2_000,
            random_seed: 3,
            fragmentation_margin: 0.05,
            use_seeds: true,
        };
        let res = optimize_plan_batch_lazy(&g, &topo, &oracle, &reg, &opts).unwrap();
        assert!(!res.top_plans.is_empty());
        assert!(res.top_plans[0].metrics.feasible);
        for binding in &res.top_plans[0].plan.unit_bindings {
            assert_eq!(binding.compile_mode, BlockCompileMode::ExplicitPythonOp);
        }
    }

    #[test]
    fn test_generalized_slack_insertion_zero_bubble_and_v_fold_crush_pipeline_bubbles() {
        use crate::ir::probe::{EmpiricalDistribution, ProbeKey, ProbeRecord, ProbeStatus};
        use crate::seeds::zero_bubble_pp::{DualPipeVSeed, ZbVppHalfSeed, ZeroBubbleSeed};
        use crate::traits::SeedGenerator;
        use crate::verify::deadlock::verify_deadlock_free;

        // Build an 8-layer split-backward (F, B_x, B_w) DAG with 16 microbatches on 4 GPUs.
        let num_layers = 8u32;
        let num_mbs = 16u32;
        let mut g = sample_two_layer_graph(num_mbs);
        g.units.clear();
        g.values.clear();
        g.states.clear();

        // Forward units 0..8
        for l in 0..num_layers {
            let in_vids = if l == 0 { vec![] } else { vec![l - 1] };
            g.units.push(ExecUnit {
                id: l,
                archetype_id: 0,
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: in_vids,
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < num_layers {
                    vec![l + 1]
                } else {
                    vec![]
                },
                shape: vec![2, 512, 1024],
                dtype_bytes: 2,
                nbytes: 2_097_152,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: 64_000_000,
                grad_bytes: 64_000_000,
                opt_bytes: 256_000_000,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: 0,
            });
        }
        // Split BackwardInput (B_x) and BackwardWeight (B_w) in reverse layer order.
        let mut prev_grad_vid: Option<u32> = None;
        for rev in 0..num_layers {
            let l = num_layers - 1 - rev;
            let bx_uid = g.units.len() as u32;
            let grad_vid = g.values.len() as u32;
            let mut bx_inputs = vec![l];
            if let Some(pg) = prev_grad_vid {
                bx_inputs.push(pg);
            }
            g.units.push(ExecUnit {
                id: bx_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bx"),
                kind: ExecUnitKind::BackwardInput,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: bx_inputs.clone(),
                outputs: vec![grad_vid],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(bx_uid);
            if let Some(pg) = prev_grad_vid {
                g.values[pg as usize].consumers.push(bx_uid);
            }
            g.values.push(ValueSpec {
                id: grad_vid,
                name: format!("grad_h{l}"),
                kind: ValueKind::Grad,
                producer: Some(bx_uid),
                consumers: vec![],
                shape: vec![2, 512, 1024],
                dtype_bytes: 2,
                nbytes: 2_097_152,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states[l as usize].tied_unit_ids.push(bx_uid);

            // B_w depends on the same forward activation & incoming grad, with zero downstream consumers.
            let bw_uid = g.units.len() as u32;
            g.units.push(ExecUnit {
                id: bw_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bw"),
                kind: ExecUnitKind::BackwardWeight,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: bx_inputs,
                outputs: vec![],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(bw_uid);
            if let Some(pg) = prev_grad_vid {
                g.values[pg as usize].consumers.push(bw_uid);
            }
            g.states[l as usize].tied_unit_ids.push(bw_uid);
            prev_grad_vid = Some(grad_vid);
        }
        assert!(g.validate().is_ok());

        let topo = ClusterTopology::single_node_nvswitch(4, 141 * (1u64 << 30));
        let mut oracle = OracleTable::new();
        for (kind, dur_us) in [
            (ExecUnitKind::Forward, 1000.0),
            (ExecUnitKind::BackwardInput, 1000.0),
            (ExecUnitKind::BackwardWeight, 1000.0),
        ] {
            oracle.insert(ProbeRecord {
                key: ProbeKey::BlockExec {
                    archetype_id: 0,
                    kind,
                    parallel: BlockParallelSpec::local(),
                    remat_mode: "none".to_string(),
                    precision: PrecisionSpec::bf16(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                latency: EmpiricalDistribution::from_samples(vec![dur_us]).unwrap(),
                peak_mem_delta_bytes: 8_000_000,
                steady_mem_delta_bytes: 4_000_000,
                status: ProbeStatus::Ok,
            });
        }

        let measure_bubble = |plan: &PlanState| -> f64 {
            let out = evaluate_tier1(&g, &topo, &oracle, plan, 0.05);
            assert!(out.metrics.feasible, "seed {} infeasible", plan.seed_name);
            verify_deadlock_free(&topo, &out.timeline)
                .expect("zero-bubble schedule must be deadlock-free");
            let total_comp: f64 = out
                .timeline
                .iter()
                .filter(|op| matches!(op.kind, OpKind::ExecUnit { .. }))
                .map(|op| op.end_us - op.start_us)
                .sum();
            1.0 - total_comp / (4.0 * out.metrics.deterministic_step_us)
        };

        let zb_seeds = ZeroBubbleSeed.generate(&g, &topo, &oracle);
        let zb_h2 = zb_seeds
            .iter()
            .find(|p| p.seed_name == "zb_h2")
            .expect("zb_h2 seed");
        let zb_h2_staggered_bubble = measure_bubble(zb_h2);
        assert!(
            zb_h2_staggered_bubble < 0.02,
            "Staggered ZB-H2 expected steady-state bubble < 2%, got {:.2}%",
            zb_h2_staggered_bubble * 100.0
        );

        // Also verify single-step hard-barrier ZB-H2 with multi-hop InFlightLookaheadGuard.
        let mut zb_h2_sync = zb_h2.clone();
        zb_h2_sync.schedule.staggered_optimizer = false;
        let zb_h2_sync_bubble = measure_bubble(&zb_h2_sync);
        let mut zb_h2_greedy = zb_h2_sync.clone();
        zb_h2_greedy.schedule.slack_insertion_policy = SlackInsertionPolicy::WorkConserving;
        let zb_h2_greedy_bubble = measure_bubble(&zb_h2_greedy);
        assert!(
            zb_h2_sync_bubble < 0.12,
            "Single-step ZB-H2 with InFlightLookaheadGuard expected bubble < 12%, got {:.2}% (greedy={:.2}%)",
            zb_h2_sync_bubble * 100.0,
            zb_h2_greedy_bubble * 100.0
        );
        assert!(
            zb_h2_sync_bubble <= zb_h2_greedy_bubble + 1e-3,
            "InFlightLookaheadGuard ({:.2}%) should not exceed WorkConserving ({:.2}%)",
            zb_h2_sync_bubble * 100.0,
            zb_h2_greedy_bubble * 100.0
        );

        let zbv_seeds = ZbVppHalfSeed.generate(&g, &topo, &oracle);
        let zbv_best = zbv_seeds
            .iter()
            .map(measure_bubble)
            .fold(f64::INFINITY, f64::min);
        let dpv_seeds = DualPipeVSeed.generate(&g, &topo, &oracle);
        let dpv_bubble = dpv_seeds
            .iter()
            .map(measure_bubble)
            .fold(f64::INFINITY, f64::min);
        assert!(
            zbv_best < 0.08 && dpv_bubble < 0.03,
            "Single-step ZB-V ({:.2}%) expected < 8% and staggered DualPipe-V ({:.2}%) expected < 3%",
            zbv_best * 100.0,
            dpv_bubble * 100.0
        );

        // Verify oracle-weighted balanced stage partitioning adapts automatically to heavy tail layer.
        use crate::seeds::{balanced_contiguous_stage_map, balanced_v_fold_stage_map};
        let hetero_costs = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0];
        let bal = balanced_contiguous_stage_map(&hetero_costs, 4);
        assert_eq!(bal[7], 3);
        // Last stage gets solely the 5x heavy layer rather than sharing with layer 6.
        assert_eq!(bal[6], 2);

        // Verify combined-branch V-fold boundary polish balances heavy head + tail on stage 0.
        let mut v_costs = vec![1.0; 18];
        v_costs[0] = 2.0;
        v_costs[17] = 3.0;
        let (v_map, _half) = balanced_v_fold_stage_map(&v_costs, 4);
        let mut rank_totals = vec![0.0f64; 4];
        for (lid, &st) in v_map.iter().enumerate() {
            rank_totals[st] += v_costs[lid];
        }
        let max_rank = rank_totals.iter().copied().fold(0.0f64, f64::max);
        assert!(
            max_rank <= 6.0 + 1e-6,
            "Polished V-fold rank totals should balance head+tail load, got {rank_totals:?}"
        );
    }

    #[test]
    fn test_vfold_m64_per_virtual_chunk_memory_stays_bounded_not_om() {
        use crate::eval::evaluate_tier1;
        use crate::seeds::zero_bubble_pp::{DualPipeVSeed, ZbVppHalfSeed};
        use crate::traits::SeedGenerator;

        let num_layers = 32u32;
        let num_mbs = 64u32;
        let mut g = TaskGraph {
            units: vec![],
            values: vec![],
            states: vec![],
            archetypes: vec![ArchetypeSpec {
                id: 0,
                name: "QwenLayer".to_string(),
                is_moe: false,
                num_experts: 0,
                top_k: 0,
                remat_modes: vec!["none".to_string()],
                precision: PrecisionSpec::bf16(),
            }],
            wave: WaveTemplate::new(num_mbs, 128),
            shape_bucket_key: "M64_B2_S2048".to_string(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        };
        for l in 0..num_layers {
            g.units.push(ExecUnit {
                id: l,
                archetype_id: 0,
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: if l == 0 { vec![] } else { vec![l - 1] },
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < num_layers {
                    vec![l + 1]
                } else {
                    vec![]
                },
                shape: vec![2, 2048, 4096],
                dtype_bytes: 2,
                nbytes: 33_554_432,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: 400_000_000,
                grad_bytes: 400_000_000,
                opt_bytes: 1_600_000_000,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: 0,
            });
        }
        let mut prev_grad_vid: Option<u32> = None;
        for rev in 0..num_layers {
            let l = num_layers - 1 - rev;
            let bx_uid = g.units.len() as u32;
            let grad_vid = g.values.len() as u32;
            let mut bx_inputs = vec![l];
            if let Some(pg) = prev_grad_vid {
                bx_inputs.push(pg);
            }
            g.units.push(ExecUnit {
                id: bx_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bx"),
                kind: ExecUnitKind::BackwardInput,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: bx_inputs.clone(),
                outputs: vec![grad_vid],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(bx_uid);
            if let Some(pg) = prev_grad_vid {
                g.values[pg as usize].consumers.push(bx_uid);
            }
            g.values.push(ValueSpec {
                id: grad_vid,
                name: format!("grad_h{l}"),
                kind: ValueKind::Grad,
                producer: Some(bx_uid),
                consumers: vec![],
                shape: vec![2, 2048, 4096],
                dtype_bytes: 2,
                nbytes: 33_554_432,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states[l as usize].tied_unit_ids.push(bx_uid);

            let bw_uid = g.units.len() as u32;
            g.units.push(ExecUnit {
                id: bw_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bw"),
                kind: ExecUnitKind::BackwardWeight,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: bx_inputs,
                outputs: vec![],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(bw_uid);
            if let Some(pg) = prev_grad_vid {
                g.values[pg as usize].consumers.push(bw_uid);
            }
            g.states[l as usize].tied_unit_ids.push(bw_uid);
            prev_grad_vid = Some(grad_vid);
        }

        let topo = ClusterTopology::single_node_nvswitch(8, 141 * (1u64 << 30));
        let mut oracle = OracleTable::new();
        for (kind, dur_us, steady_b) in [
            (ExecUnitKind::Forward, 2500.0, 512_000_000u64),
            (ExecUnitKind::BackwardInput, 3100.0, 0u64),
            (ExecUnitKind::BackwardWeight, 2400.0, 0u64),
        ] {
            oracle.insert(ProbeRecord {
                key: ProbeKey::BlockExec {
                    archetype_id: 0,
                    kind,
                    parallel: BlockParallelSpec::local(),
                    remat_mode: "none".to_string(),
                    precision: PrecisionSpec::bf16(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                latency: EmpiricalDistribution::from_samples(vec![dur_us]).unwrap(),
                peak_mem_delta_bytes: 1_024_000_000,
                steady_mem_delta_bytes: steady_b,
                status: ProbeStatus::Ok,
            });
        }

        // Before fixing microbatch-scoped comm lifetime + per-virtual-chunk tracking,
        // ZB-V / DualPipe-V falsely hit >214 GB OOM at M=64 (O(M) instead of O(P)).
        use crate::seeds::zero_bubble_pp::ZeroBubbleSeed;
        let mut best_staggered_bubble = f64::INFINITY;
        for plan in ZeroBubbleSeed
            .generate(&g, &topo, &oracle)
            .into_iter()
            .chain(ZbVppHalfSeed.generate(&g, &topo, &oracle))
            .chain(DualPipeVSeed.generate(&g, &topo, &oracle))
        {
            let out = evaluate_tier1(&g, &topo, &oracle, &plan, 0.05);
            assert!(
                out.metrics.feasible,
                "seed {} at M=64 must stay feasible (err={:?})",
                plan.seed_name,
                out.verification_error
            );
            let max_peak_gb = (*out.metrics.per_device_peak_bytes.iter().max().unwrap_or(&0)
                as f64)
                / 1e9;
            let total_comp: f64 = out
                .timeline
                .iter()
                .filter(|op| matches!(op.kind, OpKind::ExecUnit { .. }))
                .map(|op| op.end_us - op.start_us)
                .sum();
            let bubble = 1.0 - total_comp / (8.0 * out.metrics.deterministic_step_us);
            let mut dev_first = [f64::INFINITY; 8];
            let mut dev_last = [0.0f64; 8];
            for op in &out.timeline {
                if matches!(op.kind, OpKind::ExecUnit { .. }) && op.end_us > op.start_us {
                    for &d in &op.devices {
                        let di = d as usize;
                        dev_first[di] = dev_first[di].min(op.start_us);
                        dev_last[di] = dev_last[di].max(op.end_us);
                    }
                }
            }
            let spans: Vec<String> = (0..8)
                .map(|d| format!("d{d}:{:.0}", (dev_last[d] - dev_first[d]) / 1e3))
                .collect();
            eprintln!(
                "M=64 {:<20} peak={:5.1} GB  step={:7.1} ms  bubble={:5.2}%  spans=[{}]",
                plan.seed_name,
                max_peak_gb,
                out.metrics.deterministic_step_us / 1e3,
                bubble * 100.0,
                spans.join(" ")
            );
            assert!(
                max_peak_gb < 100.0,
                "seed {} peak {:.1} GB should stay O(P) (< 100 GB), not O(M)",
                plan.seed_name,
                max_peak_gb
            );
            if plan.schedule.staggered_optimizer {
                best_staggered_bubble = best_staggered_bubble.min(bubble);
            }
        }
        assert!(
            best_staggered_bubble < 0.025,
            "Best staggered ZB at M=64 expected bubble < 2.5%, got {:.2}%",
            best_staggered_bubble * 100.0
        );
    }

    #[test]
    fn test_single_stage_fsdp_keeps_cap_one_and_optimizer_total_order() {
        use crate::engine::{build_default_registry, optimize_plan_batch_lazy, SearchOptions};
        use crate::ir::probe::{EmpiricalDistribution, ProbeKey, ProbeRecord, ProbeStatus};
        use crate::moves::schedule_overlap::ScheduleTuningMove;
        use crate::seeds::data_sharding::FsdpReplicatedSeed;
        use crate::traits::{MoveOperator, SeedGenerator};

        let mut g = sample_two_layer_graph(16);
        for rev_idx in 0..2u32 {
            let l = 1 - rev_idx;
            let bwd_uid = 2 + rev_idx;
            let grad_vid = 2 + rev_idx;
            let mut inputs = vec![l];
            if rev_idx > 0 {
                inputs.push(grad_vid - 1);
            }
            g.units.push(ExecUnit {
                id: bwd_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs,
                outputs: vec![grad_vid],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(bwd_uid);
            g.values.push(ValueSpec {
                id: grad_vid,
                name: format!("grad_h{l}"),
                kind: ValueKind::Grad,
                producer: Some(bwd_uid),
                consumers: if rev_idx == 0 { vec![bwd_uid + 1] } else { vec![] },
                shape: vec![2, 1024, 1024],
                dtype_bytes: 2,
                nbytes: 4_194_304,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states[l as usize].tied_unit_ids.push(bwd_uid);
        }
        assert!(g.validate().is_ok());

        let topo = ClusterTopology::single_node_nvswitch(8, 127 * (1u64 << 30));
        let mut oracle = OracleTable::new();
        for (kind, dur_us) in [
            (ExecUnitKind::Forward, 2400.0),
            (ExecUnitKind::BackwardCombined, 5500.0),
        ] {
            oracle.insert(ProbeRecord {
                key: ProbeKey::BlockExec {
                    archetype_id: 0,
                    kind,
                    parallel: BlockParallelSpec::local(),
                    remat_mode: "none".to_string(),
                    precision: PrecisionSpec::bf16(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                latency: EmpiricalDistribution::from_samples(vec![dur_us]).unwrap(),
                peak_mem_delta_bytes: 64_000_000,
                steady_mem_delta_bytes: 32_000_000,
                status: ProbeStatus::Ok,
            });
        }

        // 1. ScheduleTuningMove must never inflate max_active_microbatches > 1 on single-stage FSDP.
        let fsdp = FsdpReplicatedSeed
            .generate(&g, &topo, &oracle)
            .into_iter()
            .find(|p| p.seed_name == "fsdp2_zero2")
            .expect("fsdp2_zero2 seed must exist");
        assert_eq!(fsdp.schedule.max_active_microbatches, 1);
        let fsdp_eval = evaluate_tier1(&g, &topo, &oracle, &fsdp, 0.05);
        let proposals =
            ScheduleTuningMove.propose(&g, &topo, &oracle, &fsdp, &fsdp_eval.metrics.bottleneck);
        for cand in &proposals {
            assert_eq!(
                cand.schedule.max_active_microbatches, 1,
                "single-stage FSDP must never get max_active_microbatches > 1"
            );
        }

        // 2. Full Batch-Lazy optimizer must rank many near-equal plans cleanly (strict total order).
        let reg = build_default_registry();
        let opts = SearchOptions {
            num_iterations: 4,
            beam_width: 12,
            tier2_pool_size: 16,
            tier2_mc_trials: 8,
            top_k: 6,
            ..SearchOptions::default()
        };
        let res = optimize_plan_batch_lazy(&g, &topo, &oracle, &reg, &opts)
            .expect("optimizer must finish without comparator total-order panic");
        assert!(!res.top_plans.is_empty());
    }

    #[test]
    fn test_hsdp_subgroup_domain_routing_and_corun_comp_slowdown() {
        use crate::ir::probe::{
            EmpiricalDistribution, OffsetBucket, ProbeKey, ProbeRecord, ProbeStatus,
        };
        use crate::seeds::data_sharding::{FsdpReplicatedSeed, HsdpCpHybridSeed};
        use crate::traits::SeedGenerator;

        let mut g = sample_two_layer_graph(8);
        for rev_idx in 0..2u32 {
            let l = 1 - rev_idx;
            let bwd_uid = 2 + rev_idx;
            let grad_vid = 2 + rev_idx;
            let mut inputs = vec![l];
            if rev_idx > 0 {
                inputs.push(grad_vid - 1);
            }
            g.units.push(ExecUnit {
                id: bwd_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs,
                outputs: vec![grad_vid],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(bwd_uid);
            g.values.push(ValueSpec {
                id: grad_vid,
                name: format!("grad_h{l}"),
                kind: ValueKind::Grad,
                producer: Some(bwd_uid),
                consumers: if rev_idx == 0 { vec![bwd_uid + 1] } else { vec![] },
                shape: vec![2, 1024, 1024],
                dtype_bytes: 2,
                nbytes: 4_194_304,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states[l as usize].tied_unit_ids.push(bwd_uid);
        }
        // Large enough params so inter-node vs intra-node AllGather/ReduceScatter difference is clear.
        for s in &mut g.states {
            s.param_bytes = 512 * (1u64 << 20);
            s.grad_bytes = 512 * (1u64 << 20);
            s.opt_bytes = 2048 * (1u64 << 20);
        }
        assert!(g.validate().is_ok());

        let topo = ClusterTopology::rail_optimized_fat_tree(2, 8, 141 * (1u64 << 30), 2.0);
        let mut oracle = OracleTable::new();
        for (kind, dur_us) in [
            (ExecUnitKind::Forward, 2000.0),
            (ExecUnitKind::BackwardCombined, 4000.0),
        ] {
            oracle.insert(ProbeRecord {
                key: ProbeKey::BlockExec {
                    archetype_id: 0,
                    kind,
                    parallel: BlockParallelSpec::local(),
                    remat_mode: "none".to_string(),
                    precision: PrecisionSpec::bf16(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                latency: EmpiricalDistribution::from_samples(vec![dur_us]).unwrap(),
                peak_mem_delta_bytes: 64_000_000,
                steady_mem_delta_bytes: 32_000_000,
                status: ProbeStatus::Ok,
            });
        }

        // 1. On 2x8 multi-node fat-tree, HSDP (2x8) routes AllGather/ReduceScatter inside intra-node
        //    NVLink domain (`domain 1`) instead of cross-node spine (`domain 0`), beating flat 16-GPU ZeRO-3.
        let flat_zero3 = FsdpReplicatedSeed
            .generate(&g, &topo, &oracle)
            .into_iter()
            .find(|p| p.seed_name == "fsdp2_zero3")
            .expect("fsdp2_zero3 must exist");
        let hsdp_2x8 = HsdpCpHybridSeed
            .generate(&g, &topo, &oracle)
            .into_iter()
            .find(|p| p.seed_name == "hsdp_2x8")
            .expect("hsdp_2x8 must exist");
        let flat_out = evaluate_tier1(&g, &topo, &oracle, &flat_zero3, 0.05);
        let hsdp_out = evaluate_tier1(&g, &topo, &oracle, &hsdp_2x8, 0.05);
        assert!(flat_out.metrics.feasible && hsdp_out.metrics.feasible);
        assert!(
            hsdp_out.metrics.deterministic_step_us < flat_out.metrics.deterministic_step_us,
            "2x8 HSDP ({:.1} us) should beat flat 16-GPU cross-node FSDP2 ZeRO-3 ({:.1} us)",
            hsdp_out.metrics.deterministic_step_us,
            flat_out.metrics.deterministic_step_us
        );

        // 2. Empirical CoRunInterference comp_slow penalizes overlapped ReduceScatters on fsdp2_zero2
        //    vs fsdp2_zero2_nosync (which defers ReduceScatter to the final microbatch).
        let zero2 = FsdpReplicatedSeed
            .generate(&g, &topo, &oracle)
            .into_iter()
            .find(|p| p.seed_name == "fsdp2_zero2")
            .expect("fsdp2_zero2 must exist");
        let zero2_nosync = FsdpReplicatedSeed
            .generate(&g, &topo, &oracle)
            .into_iter()
            .find(|p| p.seed_name == "fsdp2_zero2_nosync")
            .expect("fsdp2_zero2_nosync must exist");
        for bucket in [
            OffsetBucket::Phase0,
            OffsetBucket::Phase25,
            OffsetBucket::Phase50,
            OffsetBucket::Phase75,
        ] {
            oracle.overlap_slowdowns.insert(
                ProbeKey::CoRunInterference {
                    archetype_id: 0,
                    comm_kind: crate::ir::plan::CommKind::ReduceScatter,
                    domain_id: 0,
                    offset_bucket: bucket,
                },
                (1.15, 1.05),
            );
        }
        let z2_out = evaluate_tier1(&g, &topo, &oracle, &zero2, 0.05);
        let z2_ns_out = evaluate_tier1(&g, &topo, &oracle, &zero2_nosync, 0.05);
        assert!(z2_out.metrics.feasible && z2_ns_out.metrics.feasible);
        assert!(
            z2_ns_out.metrics.deterministic_step_us < z2_out.metrics.deterministic_step_us,
            "fsdp2_zero2_nosync ({:.1} us) should beat fsdp2_zero2 ({:.1} us) under empirical RS contention",
            z2_ns_out.metrics.deterministic_step_us,
            z2_out.metrics.deterministic_step_us
        );
    }

    #[test]
    fn test_ep_and_tp_intra_sharding_memory_and_no_spurious_allreduce() {
        use crate::eval::evaluate_tier1;
        use crate::ir::plan::{CommKind, OpKind, StateResidency};
        use crate::seeds::hetero_moe::MoeOverlapDualSeed;
        use crate::traits::SeedGenerator;

        // 1. StateResidency::has_replica_groups must NOT misclassify TP/EP axes as DP replicas.
        let devs16: Vec<u32> = (0..16).collect();
        let mut r_ep = StateResidency::fsdp2(0, devs16.clone(), true);
        r_ep.shard_axes = vec!["ep".to_string(), "dp_shard".to_string()];
        r_ep.shard_group_size = 2;
        assert!(!r_ep.has_replica_groups());

        let mut r_tp = StateResidency::fsdp2(0, devs16.clone(), true);
        r_tp.shard_axes = vec!["dp_shard".to_string(), "tp".to_string()];
        r_tp.shard_group_size = 4;
        assert!(!r_tp.has_replica_groups());

        let mut r_hsdp = StateResidency::fsdp2(0, devs16.clone(), true);
        r_hsdp.shard_axes = vec!["dp_replicate".to_string(), "dp_shard".to_string()];
        r_hsdp.shard_group_size = 8;
        assert!(r_hsdp.has_replica_groups());

        let r_ddp = StateResidency {
            state_id: 0,
            devices: devs16.clone(),
            shard_axes: vec![],
            shard_group_size: 1,
            reshard_after_forward: false,
            cpu_offload: false,
            defer_grad_sync: false,
            prefetch_distance: 0,
        };
        assert!(r_ddp.has_replica_groups());

        // 2. 2-node 16-GPU MoE graph with 16 GB param + 64 GB opt per MoE layer.
        //    Under moe_ep8_fsdp (ep=8, dp_shard=2), persistent shard per GPU is 1/16 (~5 GB + grad),
        //    whereas ignoring ep would overestimate 1/2 (~40 GB) and fail a 32 GB HBM cap.
        let topo = ClusterTopology::rail_optimized_fat_tree(
            2,
            8,
            32 * 1024 * 1024 * 1024,
            1.0,
        );
        let g = TaskGraph {
            units: vec![
                ExecUnit {
                    id: 0,
                    archetype_id: 0,
                    fqn: "moe.0".to_string(),
                    kind: ExecUnitKind::Forward,
                    layer_id: 0,
                    loop_iter: 0,
                    state_id: Some(0),
                    paired_forward: None,
                    inputs: vec![],
                    outputs: vec![0],
                    allow_cpu: false,
                    can_split_bw: true,
                    precision: PrecisionSpec::bf16(),
                    non_exportable: false,
                },
                ExecUnit {
                    id: 1,
                    archetype_id: 0,
                    fqn: "moe.0.bx".to_string(),
                    kind: ExecUnitKind::BackwardInput,
                    layer_id: 0,
                    loop_iter: 0,
                    state_id: Some(0),
                    paired_forward: Some(0),
                    inputs: vec![0],
                    outputs: vec![],
                    allow_cpu: false,
                    can_split_bw: true,
                    precision: PrecisionSpec::bf16(),
                    non_exportable: false,
                },
                ExecUnit {
                    id: 2,
                    archetype_id: 0,
                    fqn: "moe.0.bw".to_string(),
                    kind: ExecUnitKind::BackwardWeight,
                    layer_id: 0,
                    loop_iter: 0,
                    state_id: Some(0),
                    paired_forward: Some(0),
                    inputs: vec![0],
                    outputs: vec![],
                    allow_cpu: false,
                    can_split_bw: true,
                    precision: PrecisionSpec::bf16(),
                    non_exportable: false,
                },
            ],
            values: vec![ValueSpec {
                id: 0,
                name: "h0".to_string(),
                kind: ValueKind::Transient,
                producer: Some(0),
                consumers: vec![1, 2],
                shape: vec![2, 1024, 2048],
                dtype_bytes: 2,
                nbytes: 8_388_608,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            }],
            states: vec![StateSpec {
                id: 0,
                name: "moe.0".to_string(),
                param_bytes: 16_000_000_000,
                grad_bytes: 16_000_000_000,
                opt_bytes: 64_000_000_000,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: false,
                tied_unit_ids: vec![0, 1, 2],
                expert_param_bytes: 0,
            }],
            archetypes: vec![ArchetypeSpec {
                id: 0,
                name: "MoeLayer".to_string(),
                is_moe: true,
                num_experts: 128,
                top_k: 8,
                remat_modes: vec!["none".to_string()],
                precision: PrecisionSpec::bf16(),
            }],
            wave: WaveTemplate::new(2, 16),
            shape_bucket_key: "moe_16gpu".to_string(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        };
        let oracle = OracleTable::new();
        let ep8_plan = MoeOverlapDualSeed
            .generate(&g, &topo, &oracle)
            .into_iter()
            .find(|p| p.seed_name == "moe_ep8_fsdp")
            .expect("moe_ep8_fsdp must be generated on 16-GPU MoE graph");
        let out = evaluate_tier1(&g, &topo, &oracle, &ep8_plan, 0.05);
        assert!(
            out.metrics.feasible,
            "moe_ep8_fsdp should fit under 32 GB HBM with 1/16 sharding, got peaks={:?}",
            out.metrics.per_device_peak_bytes
        );
        // Verify zero spurious cross-EP AllReduce ops and 1/ep AllGather byte volume.
        let mut saw_ag = false;
        for op in &out.timeline {
            if let OpKind::Comm { kind, nbytes, .. } = &op.kind {
                assert_ne!(
                    *kind,
                    CommKind::AllReduce,
                    "moe_ep8_fsdp must NOT emit spurious cross-EP AllReduce"
                );
                if *kind == CommKind::AllGather {
                    saw_ag = true;
                    assert_eq!(
                        *nbytes, 2_000_000_000,
                        "AllGather under ep=8 must gather only local 1/8 expert shard"
                    );
                }
            }
        }
        assert!(saw_ag, "expected FSDP2 AllGather across dp_shard=2");
    }

    #[test]
    fn test_waterfill_memory_partial_cpu_offload_and_headroom_reclaim() {
        use crate::eval::evaluate_tier1;
        use crate::seeds::data_sharding::FsdpReplicatedSeed;
        use crate::solvers::waterfill_memory::WaterfillMemorySolver;
        use crate::traits::{SeedGenerator, SubproblemSolver};

        // 8-layer model: 4 GB param + 4 GB grad + 16 GB opt = 24 GB/layer (192 GB total).
        // On a single 128 GB GPU with CPU host, pure GPU is infeasible (192 GB > 128 GB),
        // while offloading ~4 of 8 layers fits cleanly with the remaining ~4 layers on GPU!
        let topo = ClusterTopology::single_node_nvswitch(1, 128 * 1024 * 1024 * 1024);
        let mut g = TaskGraph {
            units: vec![],
            values: vec![],
            states: vec![],
            archetypes: vec![ArchetypeSpec {
                id: 0,
                name: "BigLayer".to_string(),
                is_moe: false,
                num_experts: 0,
                top_k: 0,
                remat_modes: vec!["none".to_string()],
                precision: PrecisionSpec::bf16(),
            }],
            wave: WaveTemplate::new(2, 2),
            shape_bucket_key: "oversized_1gpu".to_string(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        };
        let n_layers = 8u32;
        for l in 0..n_layers {
            g.units.push(ExecUnit {
                id: l,
                archetype_id: 0,
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: if l == 0 { vec![] } else { vec![l - 1] },
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < n_layers { vec![l + 1] } else { vec![] },
                shape: vec![1, 1024, 4096],
                dtype_bytes: 2,
                nbytes: 8_388_608,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: 4_000_000_000,
                grad_bytes: 4_000_000_000,
                opt_bytes: 16_000_000_000,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: 0,
            });
        }
        for rev in 0..n_layers {
            let l = n_layers - 1 - rev;
            let b_uid = g.units.len() as u32;
            g.units.push(ExecUnit {
                id: b_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: vec![l],
                outputs: vec![],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(b_uid);
            g.states[l as usize].tied_unit_ids.push(b_uid);
        }

        let oracle = OracleTable::new();
        let seeds = FsdpReplicatedSeed.generate(&g, &topo, &oracle);
        let ddp = seeds
            .iter()
            .find(|p| p.seed_name == "ddp")
            .expect("ddp seed must exist");
        let base_eval = evaluate_tier1(&g, &topo, &oracle, ddp, 0.05);
        assert!(!base_eval.metrics.feasible, "192 GB model must OOM on 128 GB GPU");

        let repaired = WaterfillMemorySolver
            .refine(&g, &topo, &oracle, ddp, &base_eval.metrics.bottleneck, 0.05, 500)
            .expect("WaterfillMemorySolver must repair oversized model via partial CPU offload");
        let rep_eval = evaluate_tier1(&g, &topo, &oracle, &repaired, 0.05);
        assert!(rep_eval.metrics.feasible, "repaired plan must be feasible");
        let offloaded_count = repaired
            .state_residencies
            .iter()
            .filter(|r| r.cpu_offload)
            .count();
        assert!(
            offloaded_count > 0 && offloaded_count < n_layers as usize,
            "partial CPU offload must keep feasible layers on GPU, offloaded={offloaded_count}/{n_layers}"
        );

        // Headroom reclamation: starting from full CPU offload, pull layers back onto GPU.
        let mut full_offload = ddp.clone();
        for res in &mut full_offload.state_residencies {
            res.cpu_offload = true;
            res.reshard_after_forward = false;
            res.defer_grad_sync = false;
        }
        let full_eval = evaluate_tier1(&g, &topo, &oracle, &full_offload, 0.05);
        assert!(full_eval.metrics.feasible);
        let reclaimed = WaterfillMemorySolver
            .refine(&g, &topo, &oracle, &full_offload, &full_eval.metrics.bottleneck, 0.05, 500)
            .expect("WaterfillMemorySolver must pull states back from CPU when GPU headroom exists");
        let rec_eval = evaluate_tier1(&g, &topo, &oracle, &reclaimed, 0.05);
        assert!(rec_eval.metrics.feasible);
        assert!(
            rec_eval.metrics.deterministic_step_us < full_eval.metrics.deterministic_step_us,
            "reclaimed plan ({:.1} us) must beat full CPU offload ({:.1} us)",
            rec_eval.metrics.deterministic_step_us,
            full_eval.metrics.deterministic_step_us
        );
        let remaining_offloaded = reclaimed
            .state_residencies
            .iter()
            .filter(|r| r.cpu_offload)
            .count();
        assert!(
            remaining_offloaded < n_layers as usize,
            "headroom reclamation must pull states onto GPU, remaining_offloaded={remaining_offloaded}"
        );
    }

    #[test]
    fn test_hybrid_pipe_ep_keeps_alltoall_intranode_and_beats_cross_node_ep() {
        use crate::eval::evaluate_tier1;
        use crate::ir::plan::BlockParallelSpec;
        use crate::ir::probe::OracleTable;
        use crate::ir::topology::ClusterTopology;
        use crate::ir::{
            ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PrecisionSpec, StateSpec,
            TaskGraph, ValueKind, ValueSpec, WaveTemplate,
        };
        use crate::moves::placement_layout::HeterogeneousStageBalanceMove;
        use crate::seeds::hetero_moe::MoeOverlapDualSeed;
        use crate::solvers::galvatron_dp::GalvatronDpSolver;
        use crate::traits::{MoveOperator, SeedGenerator, SubproblemSolver};

        // 2x8 H200 rail-optimized fat-tree: intra-node NVSwitch (fast) vs inter-node Spine RDMA.
        let topo = ClusterTopology::rail_optimized_fat_tree(2, 8, 141 * (1u64 << 30), 2.0);
        let mut g = TaskGraph {
            units: vec![],
            values: vec![],
            states: vec![],
            archetypes: vec![
                ArchetypeSpec {
                    id: 0,
                    name: "DenseHead".to_string(),
                    is_moe: false,
                    num_experts: 0,
                    top_k: 0,
                    remat_modes: vec!["none".to_string()],
                    precision: PrecisionSpec::bf16(),
                },
                ArchetypeSpec {
                    id: 1,
                    name: "HybridMoeLayer".to_string(),
                    is_moe: true,
                    num_experts: 128,
                    top_k: 8,
                    remat_modes: vec!["none".to_string()],
                    precision: PrecisionSpec::bf16(),
                },
            ],
            wave: WaveTemplate::new(8, 8),
            shape_bucket_key: "2x8_moe".to_string(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        };
        let n_layers = 8u32;
        for l in 0..n_layers {
            let is_moe = l > 0 && l + 1 < n_layers;
            g.units.push(ExecUnit {
                id: l,
                archetype_id: if is_moe { 1 } else { 0 },
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: if l == 0 { vec![] } else { vec![l - 1] },
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < n_layers { vec![l + 1] } else { vec![] },
                shape: vec![2, 4096, 4096],
                dtype_bytes: 2,
                nbytes: 67_108_864,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: if is_moe { 1_600_000_000 } else { 200_000_000 },
                grad_bytes: if is_moe { 1_600_000_000 } else { 200_000_000 },
                opt_bytes: if is_moe { 6_400_000_000 } else { 800_000_000 },
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: 0,
            });
        }
        for rev in 0..n_layers {
            let l = n_layers - 1 - rev;
            let b_uid = g.units.len() as u32;
            let is_moe = l > 0 && l + 1 < n_layers;
            g.units.push(ExecUnit {
                id: b_uid,
                archetype_id: if is_moe { 1 } else { 0 },
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: vec![l],
                outputs: vec![],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(b_uid);
            g.states[l as usize].tied_unit_ids.push(b_uid);
        }

        let oracle = OracleTable::new();
        let seeds = MoeOverlapDualSeed.generate(&g, &topo, &oracle);
        let pipe2_ep8 = seeds
            .iter()
            .find(|p| p.seed_name == "pipe2_ep8")
            .expect("MoeOverlapDualSeed must generate node-local pipe2_ep8 on 2x8 cluster");
        let ep16 = seeds
            .iter()
            .find(|p| p.seed_name == "moe_ep16_fsdp")
            .expect("MoeOverlapDualSeed must generate moe_ep16_fsdp");

        // Every MoE unit in `pipe2_ep8` must reside inside a single intra-node domain (`domain_id >= 1`).
        for (uid, u) in g.units.iter().enumerate() {
            if g.archetypes[u.archetype_id as usize].is_moe {
                let b = &pipe2_ep8.unit_bindings[uid];
                assert_eq!(b.parallel, BlockParallelSpec::new(1, 1, 1, 1, 1, 8));
                assert_eq!(b.devices.len(), 8);
                let dom = topo.group_lca_domain(&b.devices).unwrap();
                assert!(
                    dom >= 1,
                    "pipe2_ep8 MoE unit {uid} must stay inside intra-node NVSwitch domain, got dom={dom}"
                );
            }
        }

        let ev_pipe = evaluate_tier1(&g, &topo, &oracle, pipe2_ep8, 0.05);
        let ev_ep16 = evaluate_tier1(&g, &topo, &oracle, ep16, 0.05);
        assert!(ev_pipe.metrics.feasible, "pipe2_ep8 must be feasible on 2x8 H200");
        assert!(ev_ep16.metrics.feasible, "moe_ep16_fsdp must be feasible on 2x8 H200");
        assert!(
            ev_pipe.metrics.deterministic_step_us < ev_ep16.metrics.deterministic_step_us,
            "intra-node pipe2_ep8 ({:.1} us) must beat cross-node moe_ep16_fsdp ({:.1} us)",
            ev_pipe.metrics.deterministic_step_us,
            ev_ep16.metrics.deterministic_step_us
        );

        // Multi-GPU stage boundary balance move must propose valid shifts on `pipe2_ep8`.
        let shifted = HeterogeneousStageBalanceMove.propose(
            &g,
            &topo,
            &oracle,
            pipe2_ep8,
            &ev_pipe.metrics.bottleneck,
        );
        assert!(
            !shifted.is_empty(),
            "HeterogeneousStageBalanceMove must support multi-GPU stages like pipe2_ep8"
        );
        for cand in &shifted {
            assert!(
                cand.validate_shape(&g).is_ok(),
                "shifted multi-GPU stage candidate must remain valid"
            );
        }

        // GalvatronDpSolver must preserve `"ep"` in `shard_axes` whenever `parallel.ep > 1`.
        if let Some(refined) = GalvatronDpSolver.refine(
            &g,
            &topo,
            &oracle,
            pipe2_ep8,
            &ev_pipe.metrics.bottleneck,
            0.05,
            200,
        ) {
            for (uid, u) in g.units.iter().enumerate() {
                if refined.unit_bindings[uid].parallel.ep > 1 {
                    if let Some(sid) = u.state_id {
                        assert!(
                            refined.state_residencies[sid as usize]
                                .shard_axes
                                .iter()
                                .any(|a| a == "ep"),
                            "GalvatronDpSolver must keep 'ep' in shard_axes when parallel.ep > 1"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_sharded_cpu_offload_zero_infinity_scales_host_mem_and_pcie_bytes() {
        use crate::eval::evaluate_tier1;
        use crate::ir::plan::OpKind;
        use crate::ir::probe::OracleTable;
        use crate::ir::topology::ClusterTopology;
        use crate::ir::{
            ArchetypeSpec, ExecUnit, ExecUnitKind, NumericEquivLevel, PrecisionSpec, StateSpec,
            TaskGraph, ValueKind, ValueSpec, WaveTemplate,
        };
        use crate::seeds::data_sharding::ZeroOffloadInfinitySeed;
        use crate::traits::SeedGenerator;

        // Single 8-GPU node with 128 GB HBM/GPU and 1 TB Host RAM; 800 GB total model state
        // fits ONLY when CPU state offload shards 1/8 across dp_shard (not 8x duplicated!).
        let topo = ClusterTopology::single_node_nvswitch(8, 128 * (1u64 << 30));
        let mut g = TaskGraph {
            units: vec![],
            values: vec![],
            states: vec![],
            archetypes: vec![ArchetypeSpec {
                id: 0,
                name: "HugeBlock".to_string(),
                is_moe: false,
                num_experts: 0,
                top_k: 0,
                remat_modes: vec!["none".to_string()],
                precision: PrecisionSpec::bf16(),
            }],
            wave: WaveTemplate::new(2, 2),
            shape_bucket_key: "zero_inf_8gpu".to_string(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        };
        let n_layers = 4u32;
        for l in 0..n_layers {
            g.units.push(ExecUnit {
                id: l,
                archetype_id: 0,
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: if l == 0 { vec![] } else { vec![l - 1] },
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < n_layers { vec![l + 1] } else { vec![] },
                shape: vec![1, 512, 4096],
                dtype_bytes: 2,
                nbytes: 4_194_304,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: 32_000_000_000,
                grad_bytes: 32_000_000_000,
                opt_bytes: 128_000_000_000,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: 0,
            });
        }
        for rev in 0..n_layers {
            let l = n_layers - 1 - rev;
            let b_uid = g.units.len() as u32;
            g.units.push(ExecUnit {
                id: b_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: vec![l],
                outputs: vec![],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(b_uid);
            g.states[l as usize].tied_unit_ids.push(b_uid);
        }

        let oracle = OracleTable::new();
        let seeds = ZeroOffloadInfinitySeed.generate(&g, &topo, &oracle);
        let zoff = seeds
            .iter()
            .find(|p| p.seed_name == "zero_cpu_offload")
            .expect("zero_cpu_offload seed must exist");
        let ev = evaluate_tier1(&g, &topo, &oracle, zoff, 0.05);
        assert!(
            ev.metrics.feasible,
            "sharded ZeRO-Infinity offload (768 GB total across 8 ranks) must fit in 1 TB Host RAM"
        );
        // Each rank's PCIe H2D transfer must be 1/8 of 32 GB = 4 GB (followed by AllGather).
        let max_h2d_bytes = ev
            .timeline
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Comm {
                    kind: crate::ir::plan::CommKind::HostH2d,
                    nbytes,
                    ..
                } => Some(*nbytes),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_h2d_bytes, 4_000_000_000,
            "sharded CPU offload must transfer 1/8 param shard over PCIe H2D, got {max_h2d_bytes}"
        );
    }

    #[test]
    fn test_moe_dense_vs_expert_memory_accounting_for_ep_zero2() {
        use crate::seeds::hetero_moe::MoeOverlapDualSeed;
        use crate::traits::{SeedGenerator, SubproblemSolver};
        let topo = ClusterTopology::single_node_nvswitch(8, 141 * (1u64 << 30));
        let mut g = TaskGraph {
            units: vec![
                ExecUnit {
                    id: 0,
                    archetype_id: 0,
                    fqn: "layers.0".into(),
                    kind: ExecUnitKind::Forward,
                    layer_id: 0,
                    loop_iter: 0,
                    state_id: Some(0),
                    paired_forward: None,
                    inputs: vec![],
                    outputs: vec![0],
                    allow_cpu: false,
                    can_split_bw: false,
                    precision: PrecisionSpec::bf16(),
                    non_exportable: false,
                },
                ExecUnit {
                    id: 1,
                    archetype_id: 0,
                    fqn: "layers.0.bwd".into(),
                    kind: ExecUnitKind::BackwardCombined,
                    layer_id: 0,
                    loop_iter: 0,
                    state_id: Some(0),
                    paired_forward: Some(0),
                    inputs: vec![0],
                    outputs: vec![],
                    allow_cpu: false,
                    can_split_bw: false,
                    precision: PrecisionSpec::bf16(),
                    non_exportable: false,
                },
            ],
            values: vec![ValueSpec {
                id: 0,
                name: "act0".into(),
                kind: ValueKind::Transient,
                producer: Some(0),
                consumers: vec![1],
                shape: vec![2, 1024, 4096],
                dtype_bytes: 2,
                nbytes: 16_777_216,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            }],
            states: vec![StateSpec {
                id: 0,
                name: "layers.0".into(),
                // 8 GB routed experts + 8 GB dense attention/shared_experts = 16 GB params.
                param_bytes: 16_000_000_000,
                grad_bytes: 16_000_000_000,
                opt_bytes: 32_000_000_000,
                optimizer_kind: "AdamW".into(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![0, 1],
                expert_param_bytes: 8_000_000_000,
            }],
            archetypes: vec![ArchetypeSpec {
                id: 0,
                name: "MoEBlock".into(),
                is_moe: true,
                num_experts: 128,
                top_k: 4,
                remat_modes: vec!["none".into(), "full".into()],
                precision: PrecisionSpec::bf16(),
            }],
            wave: WaveTemplate::new(8, 32),
            shape_bucket_key: "moe_split_mem".into(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        };
        let oracle = OracleTable::new();
        let seeds = MoeOverlapDualSeed.generate(&g, &topo, &oracle);
        let z2 = seeds
            .iter()
            .find(|p| p.seed_name == "moe_ep8_zero2_nosync")
            .expect("moe_ep8_zero2_nosync must exist");
        let z3 = seeds
            .iter()
            .find(|p| p.seed_name == "moe_ep8_fsdp")
            .expect("moe_ep8_fsdp must exist");

        let ev_z2 = evaluate_tier1(&g, &topo, &oracle, z2, 0.05);
        let ev_z3 = evaluate_tier1(&g, &topo, &oracle, z3, 0.05);
        // Under EP=8 ZeRO-2 + no_sync, dense params (8 GB) stay unsharded + unsharded grads (8 GB),
        // adding ~15 GB over EP=8 FSDP (ZeRO-3 reshard_after_forward=true, defer_grad_sync=false).
        let delta = ev_z2.metrics.per_device_peak_bytes[0]
            .saturating_sub(ev_z3.metrics.per_device_peak_bytes[0]);
        assert!(
            delta >= 14_000_000_000,
            "EP=8 ZeRO-2+no_sync must account unsharded dense params/grads (~15 GB delta), got {delta}"
        );
        // Verify backward compatibility when expert_param_bytes == 0.
        g.states[0].expert_param_bytes = 0;
        let ev_compat = evaluate_tier1(&g, &topo, &oracle, z3, 0.05);
        assert!(ev_compat.metrics.feasible);

        // Verify StallEliminatorSolver optimizes pure-EP dense FSDP2 states (`dp_for_moe == 1`)
        // by enabling `defer_grad_sync` / `reshard_after_forward = false` to cut AllGather/RS.
        g.states[0].expert_param_bytes = 8_000_000_000;
        let ev_before = evaluate_tier1(&g, &topo, &oracle, z3, 0.05);
        let improved = crate::solvers::stall_eliminator::StallEliminatorSolver
            .refine(&g, &topo, &oracle, z3, &ev_before.metrics.bottleneck, 0.05, 500)
            .expect("StallEliminatorSolver must optimize pure-EP dense FSDP2 stalls");
        assert!(
            improved.state_residencies[0].defer_grad_sync
                || !improved.state_residencies[0].reshard_after_forward,
            "pure-EP dense FSDP2 state must enable defer_grad_sync or ZeRO-2"
        );
        let ev_after = evaluate_tier1(&g, &topo, &oracle, &improved, 0.05);
        assert!(ev_after.metrics.feasible);
        assert!(
            ev_after.metrics.deterministic_step_us < ev_before.metrics.deterministic_step_us,
            "eliminating repeated dense AllGather/RS must reduce step time: {} vs {}",
            ev_after.metrics.deterministic_step_us,
            ev_before.metrics.deterministic_step_us
        );
    }

    #[test]
    fn test_bisection_waterfill_and_partial_zero2_nosync_scaling() {
        use crate::ir::plan::{
            BlockCompileMode, BlockParallelSpec, EdgeLayoutSpec, PlanState, ScheduleSpec,
            SlackInsertionPolicy, StateResidency, UnitBinding, ValueLifecycle,
        };
        use crate::solvers::stall_eliminator::StallEliminatorSolver;
        use crate::solvers::waterfill_memory::WaterfillMemorySolver;
        use crate::traits::SubproblemSolver;

        // 32-layer FSDP2 model on 8x80GB GPUs: global ZeRO-2 exceeds HBM, while partial ZeRO-2
        // fits a strict subset of layers into spare HBM headroom and cuts AllGather in O(log N).
        let n_layers = 32u32;
        let topo = ClusterTopology::single_node_nvswitch(8, 80 * (1u64 << 30));
        let mut g = TaskGraph {
            units: vec![],
            values: vec![],
            states: vec![],
            archetypes: vec![ArchetypeSpec {
                id: 0,
                name: "DeepLayer".into(),
                is_moe: false,
                num_experts: 0,
                top_k: 0,
                remat_modes: vec!["none".into(), "full".into()],
                precision: PrecisionSpec::bf16(),
            }],
            wave: WaveTemplate::new(4, 16),
            shape_bucket_key: "deep_bisect".into(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        };
        for l in 0..n_layers {
            g.units.push(ExecUnit {
                id: l,
                archetype_id: 0,
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: if l == 0 { vec![] } else { vec![l - 1] },
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < n_layers { vec![l + 1] } else { vec![] },
                shape: vec![2, 1024, 4096],
                dtype_bytes: 2,
                nbytes: 64 * 1024 * 1024,
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            g.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: 1_500_000_000,
                grad_bytes: 1_500_000_000,
                opt_bytes: 3_000_000_000,
                optimizer_kind: "AdamW".into(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: 0,
            });
        }
        for rev in 0..n_layers {
            let l = n_layers - 1 - rev;
            let b_uid = g.units.len() as u32;
            g.units.push(ExecUnit {
                id: b_uid,
                archetype_id: 0,
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: vec![l],
                outputs: vec![],
                allow_cpu: false,
                can_split_bw: false,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            g.values[l as usize].consumers.push(b_uid);
            g.states[l as usize].tied_unit_ids.push(b_uid);
        }
        let devs: Vec<u32> = (0..8).collect();
        let mut plan = PlanState {
            seed_name: "deep_z3".into(),
            unit_bindings: (0..g.units.len())
                .map(|_| UnitBinding {
                    devices: devs.clone(),
                    parallel: BlockParallelSpec {
                        dp_shard: 8,
                        ..BlockParallelSpec::local()
                    },
                    compile_mode: BlockCompileMode::AotInductorEager,
                })
                .collect(),
            edge_layouts: vec![EdgeLayoutSpec::default(); g.values.len()],
            state_residencies: (0..n_layers)
                .map(|sid| StateResidency {
                    state_id: sid,
                    devices: devs.clone(),
                    shard_axes: vec!["dp_shard".into()],
                    shard_group_size: 8,
                    reshard_after_forward: true,
                    cpu_offload: false,
                    defer_grad_sync: false,
                    prefetch_distance: 1,
                })
                .collect(),
            value_lifecycles: vec![ValueLifecycle::Keep; g.values.len()],
            schedule: ScheduleSpec {
                unit_priority: (0..g.units.len()).map(|i| (g.units.len() - i) as i32).collect(),
                mb_priority_slope: 64,
                max_active_microbatches: 4,
                defer_backward_weight: false,
                slack_insertion_policy: SlackInsertionPolicy::WorkConserving,
                staggered_optimizer: false,
                cuda_graph_segments: vec![],
            },
        };
        let mut oracle = OracleTable::new();
        for (kind, rm, us, steady) in [
            (ExecUnitKind::Forward, "none", 400.0, 2_500_000_000u64),
            (ExecUnitKind::Forward, "full", 400.0, 0u64),
            (ExecUnitKind::BackwardCombined, "none", 800.0, 0u64),
            (ExecUnitKind::BackwardCombined, "full", 1200.0, 0u64),
        ] {
            oracle.insert(ProbeRecord {
                key: ProbeKey::BlockExec {
                    archetype_id: 0,
                    kind,
                    parallel: BlockParallelSpec::local(),
                    remat_mode: rm.into(),
                    precision: PrecisionSpec::bf16(),
                    compile_mode: BlockCompileMode::AotInductorEager,
                },
                status: ProbeStatus::Ok,
                latency: EmpiricalDistribution::from_samples(vec![us]).unwrap(),
                peak_mem_delta_bytes: steady + 128 * 1024 * 1024,
                steady_mem_delta_bytes: steady,
            });
        }

        // 1. Over-budget plan (32 * 2.5 GB activations = 80 GB + 24 GB state > 76 GB):
        //    O(log N) bisection WaterfillMemorySolver repairs minimal Recompute prefix cleanly.
        let ev_infeas = evaluate_tier1(&g, &topo, &oracle, &plan, 0.05);
        assert!(!ev_infeas.metrics.feasible);
        let repaired = WaterfillMemorySolver
            .refine(&g, &topo, &oracle, &plan, &ev_infeas.metrics.bottleneck, 0.05, 5_000)
            .expect("O(log N) bisection WaterfillMemorySolver must repair 32-layer plan");
        let ev_rep = evaluate_tier1(&g, &topo, &oracle, &repaired, 0.05);
        assert!(ev_rep.metrics.feasible);
        let n_remat = repaired
            .value_lifecycles
            .iter()
            .filter(|lc| matches!(lc, ValueLifecycle::Recompute))
            .count();
        assert!(
            n_remat > 0 && n_remat < n_layers as usize,
            "bisection must recompute only the minimal prefix, got {n_remat}/{n_layers}"
        );

        // 2. Starting from full Recompute + ZeRO-3 (24 GB used / 76 GB budget -> 52 GB spare,
        //    while global ZeRO-2 + no_sync needs > 76 GB):
        //    StallEliminatorSolver's O(log N) partial ZeRO-2 / no_sync must upgrade layers
        //    into spare HBM headroom and strictly reduce step latency.
        plan.value_lifecycles = vec![ValueLifecycle::Recompute; g.values.len()];
        let ev_base = evaluate_tier1(&g, &topo, &oracle, &plan, 0.05);
        assert!(ev_base.metrics.feasible);
        let upgraded = StallEliminatorSolver
            .refine(&g, &topo, &oracle, &plan, &ev_base.metrics.bottleneck, 0.05, 5_000)
            .expect("StallEliminatorSolver must upgrade partial ZeRO-2 / no_sync");
        let ev_up = evaluate_tier1(&g, &topo, &oracle, &upgraded, 0.05);
        assert!(ev_up.metrics.feasible);
        assert!(ev_up.metrics.deterministic_step_us < ev_base.metrics.deterministic_step_us);
        let n_z2 = upgraded
            .state_residencies
            .iter()
            .filter(|s| !s.reshard_after_forward)
            .count();
        let n_nosync = upgraded
            .state_residencies
            .iter()
            .filter(|s| s.defer_grad_sync)
            .count();
        assert!(
            n_z2 > 0 || n_nosync > 0,
            "partial ZeRO-2/no_sync must convert layers into spare HBM headroom (z2={n_z2}, nosync={n_nosync})"
        );
    }

    #[test]
    fn test_protobuf_roundtrip_all_core_messages() {
        use crate::engine::{build_default_registry, optimize_plan_batch_lazy, SearchOptions};
        use crate::ir::probe::TransferDirection;
        use crate::proto_codec::{
            decode_compiled_plan_pb, decode_optimization_result_pb, decode_oracle_pb,
            decode_plan_pb, decode_search_options_pb, decode_task_graph_pb, decode_topology_pb,
            encode_compiled_plan_pb, encode_optimization_result_pb, encode_oracle_pb,
            encode_plan_pb, encode_search_options_pb, encode_task_graph_pb, encode_topology_pb,
            proto_descriptor_bytes,
        };

        // 1. Descriptor bytes embedded from protox build must be non-empty.
        assert!(proto_descriptor_bytes().len() > 256);

        // 2. TaskGraph round-trip (with dense + MoE archetypes and full metadata).
        let mut graph = sample_two_layer_graph(8);
        graph.archetypes.push(ArchetypeSpec {
            id: 1,
            name: "MoEBlock".to_string(),
            is_moe: true,
            num_experts: 8,
            top_k: 2,
            remat_modes: vec!["none".to_string(), "selective".to_string(), "full".to_string()],
            precision: PrecisionSpec::bf16(),
        });
        graph.units[1].archetype_id = 1;
        graph.states[1].expert_param_bytes = 320_000_000;
        let graph_pb = encode_task_graph_pb(&graph);
        let graph_rt = decode_task_graph_pb(&graph_pb).unwrap();
        assert_eq!(graph, graph_rt);

        // 3. ClusterTopology round-trip (multi-node rail-optimized Fat-Tree with rebuilt routes).
        let topo = ClusterTopology::rail_optimized_fat_tree(2, 4, 80 * (1u64 << 30), 2.0);
        let topo_pb = encode_topology_pb(&topo);
        let topo_rt = decode_topology_pb(&topo_pb).unwrap();
        assert_eq!(topo, topo_rt);

        // 4. OracleTable round-trip covering all ProbeKey variants, snapshots, and slowdowns.
        let mut oracle = OracleTable::new();
        let dist = EmpiricalDistribution::from_samples(vec![120.0, 130.0, 145.0, 190.0]).unwrap();
        oracle.insert(ProbeRecord {
            key: ProbeKey::BlockExec {
                archetype_id: 0,
                kind: ExecUnitKind::Forward,
                parallel: BlockParallelSpec::new(2, 1, 2, 2, 1, 1),
                remat_mode: "none".to_string(),
                compile_mode: BlockCompileMode::AotInductorCudaGraph,
                precision: PrecisionSpec::bf16(),
            },
            latency: dist.clone(),
            peak_mem_delta_bytes: 64 * (1u64 << 20),
            steady_mem_delta_bytes: 32 * (1u64 << 20),
            status: ProbeStatus::Ok,
        });
        oracle.insert(ProbeRecord {
            key: ProbeKey::CommTransfer {
                comm_kind: CommKind::AllToAll,
                alg: CollectiveAlgorithm::TwoDimHierAllToAll,
                domain_id: 1,
                group_size: 4,
                nbytes_bucket: 1 << 22,
            },
            latency: dist.clone(),
            peak_mem_delta_bytes: 0,
            steady_mem_delta_bytes: 0,
            status: ProbeStatus::Ok,
        });
        oracle.insert(ProbeRecord {
            key: ProbeKey::BoundaryRedist {
                src_layout: DataLayout::ShardSeq,
                dst_layout: DataLayout::EpRouted,
                domain_id: 0,
                group_size: 4,
                nbytes_bucket: 1 << 20,
            },
            latency: dist.clone(),
            peak_mem_delta_bytes: 0,
            steady_mem_delta_bytes: 0,
            status: ProbeStatus::Ok,
        });
        oracle.insert(ProbeRecord {
            key: ProbeKey::MemoryTransfer {
                direction: TransferDirection::HostD2h,
                domain_id: 1,
                nbytes_bucket: 1 << 24,
                concurrent_compute: true,
            },
            latency: dist.clone(),
            peak_mem_delta_bytes: 0,
            steady_mem_delta_bytes: 0,
            status: ProbeStatus::Oom,
        });
        oracle.insert(ProbeRecord {
            key: ProbeKey::FullPlan {
                plan_fingerprint: "deadbeef01234567".to_string(),
            },
            latency: dist,
            peak_mem_delta_bytes: 1 << 30,
            steady_mem_delta_bytes: 1 << 29,
            status: ProbeStatus::Unsupported,
        });
        let mut skew = BTreeMap::new();
        skew.insert(1u32, 1.35);
        oracle.joint_snapshots.push(JointStepSnapshot {
            step_index: 7,
            step_residual_ratio: 1.08,
            moe_layer_skew_ratios: skew,
        });
        oracle.overlap_slowdowns.insert(
            ProbeKey::CoRunInterference {
                archetype_id: 1,
                comm_kind: CommKind::AllGather,
                domain_id: 1,
                offset_bucket: OffsetBucket::Phase50,
            },
            (1.07, 1.12),
        );
        let oracle_pb = encode_oracle_pb(&oracle);
        let oracle_rt = decode_oracle_pb(&oracle_pb).unwrap();
        assert_eq!(oracle, oracle_rt);

        // 5. PlanState round-trip covering all ValueLifecycle variants and CUDA Graph segments.
        let plan = PlanState {
            seed_name: "roundtrip_plan".to_string(),
            unit_bindings: vec![
                UnitBinding {
                    devices: vec![0, 1, 2, 3],
                    parallel: BlockParallelSpec::new(2, 1, 2, 2, 1, 1),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                UnitBinding {
                    devices: vec![4, 5, 6, 7],
                    parallel: BlockParallelSpec::new(1, 1, 1, 1, 1, 4),
                    compile_mode: BlockCompileMode::AotInductorEager,
                },
            ],
            edge_layouts: vec![
                EdgeLayoutSpec {
                    src_layout: DataLayout::ShardSeq,
                    dst_layout: DataLayout::EpRouted,
                    comm_alg: CollectiveAlgorithm::TwoDimHierAllToAll,
                },
                EdgeLayoutSpec {
                    src_layout: DataLayout::EpRouted,
                    dst_layout: DataLayout::Replicated,
                    comm_alg: CollectiveAlgorithm::Hierarchical,
                },
            ],
            state_residencies: vec![
                StateResidency {
                    state_id: 0,
                    devices: vec![0, 1, 2, 3],
                    shard_axes: vec!["dp_shard".to_string(), "tp".to_string()],
                    shard_group_size: 2,
                    reshard_after_forward: true,
                    cpu_offload: false,
                    defer_grad_sync: true,
                    prefetch_distance: 2,
                },
                StateResidency {
                    state_id: 1,
                    devices: vec![4, 5, 6, 7],
                    shard_axes: vec!["ep".to_string(), "dp_shard".to_string()],
                    shard_group_size: 1,
                    reshard_after_forward: false,
                    cpu_offload: false,
                    defer_grad_sync: false,
                    prefetch_distance: 1,
                },
            ],
            value_lifecycles: vec![
                ValueLifecycle::SelectiveRemat {
                    mode: "selective".to_string(),
                },
                ValueLifecycle::HostOffload { host_device: 8 },
            ],
            schedule: ScheduleSpec {
                unit_priority: vec![40_000, 39_992],
                mb_priority_slope: 256,
                max_active_microbatches: 4,
                defer_backward_weight: true,
                slack_insertion_policy: SlackInsertionPolicy::ReadyCriticalGuard,
                staggered_optimizer: true,
                cuda_graph_segments: vec![CudaGraphSegment {
                    segment_id: 0,
                    device: 0,
                    start_op_idx: 0,
                    end_op_idx: 3,
                }],
            },
        };
        let plan_pb = encode_plan_pb(&plan);
        let plan_rt = decode_plan_pb(&plan_pb).unwrap();
        assert_eq!(plan, plan_rt);

        // 6. SearchOptions round-trip.
        let opts = SearchOptions {
            num_iterations: 2,
            beam_width: 4,
            tier2_pool_size: 6,
            tier2_mc_trials: 8,
            top_k: 2,
            cvar_weight: 0.2,
            subproblem_budget_ms: 15,
            compile_budget_ms: 4_000,
            random_seed: 99,
            fragmentation_margin: 0.05,
            use_seeds: true,
        };
        let opts_pb = encode_search_options_pb(&opts);
        let opts_rt = decode_search_options_pb(&opts_pb).unwrap();
        assert_eq!(opts, opts_rt);

        // 7. CompiledPlan & OptimizationResult lossless round-trip.
        let reg = build_default_registry();
        let opt_res = optimize_plan_batch_lazy(&graph, &topo, &oracle, &reg, &opts).unwrap();
        assert!(!opt_res.top_plans.is_empty());

        let cp_pb = encode_compiled_plan_pb(&opt_res.top_plans[0]);
        let cp_rt = decode_compiled_plan_pb(&cp_pb).unwrap();
        assert_eq!(opt_res.top_plans[0], cp_rt);

        let opt_pb = encode_optimization_result_pb(&opt_res);
        let opt_rt = decode_optimization_result_pb(&opt_pb).unwrap();
        assert_eq!(opt_res, opt_rt);
    }

    #[test]
    fn test_pure_graph_rewrite_evolves_moe_hybrid_from_trivial_replicated_seed() {
        use crate::engine::{optimize_plan_batch_lazy, SearchOptions};
        use crate::rewrites::{register_default_rewrites, trivial_replicated_plan, RewriteEngine};
        use crate::traits::StrategyRegistry;

        // Build an 8-GPU NVSwitch cluster with 80 GiB HBM per GPU and an 8-layer heterogeneous
        // Dense + MoE model (4 dense layers + 4 heavy 8-expert MoE layers) with 4 microbatches.
        // Under trivial Replicated DDP, every GPU holds all dense + expert params/grads/optimizer
        // states (~86 GiB > 76 GiB usable HBM -> OOM!), whereas EP=8 on MoE + FSDP=8 on Dense
        // reduces per-GPU state memory by ~8x and cuts communication dramatically.
        let topo = ClusterTopology::single_node_nvswitch(8, 80 * (1u64 << 30));
        let mut graph = sample_two_layer_graph(4);
        graph.archetypes = vec![
            ArchetypeSpec {
                id: 0,
                name: "DenseBlock".to_string(),
                is_moe: false,
                num_experts: 0,
                top_k: 0,
                remat_modes: vec!["none".to_string(), "full".to_string()],
                precision: PrecisionSpec::bf16(),
            },
            ArchetypeSpec {
                id: 1,
                name: "MoEBlock".to_string(),
                is_moe: true,
                num_experts: 8,
                top_k: 2,
                remat_modes: vec!["none".to_string(), "selective".to_string(), "full".to_string()],
                precision: PrecisionSpec::bf16(),
            },
        ];
        graph.units.clear();
        graph.values.clear();
        graph.states.clear();

        let n_layers = 8u32;
        for l in 0..n_layers {
            let is_moe = l % 2 == 1;
            let in_vids = if l == 0 { vec![] } else { vec![l - 1] };
            graph.units.push(ExecUnit {
                id: l,
                archetype_id: if is_moe { 1 } else { 0 },
                fqn: format!("layers.{l}"),
                kind: ExecUnitKind::Forward,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: None,
                inputs: in_vids,
                outputs: vec![l],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            graph.values.push(ValueSpec {
                id: l,
                name: format!("h{l}"),
                kind: ValueKind::Transient,
                producer: Some(l),
                consumers: if l + 1 < n_layers { vec![l + 1] } else { vec![] },
                shape: vec![2, 2048, 2048],
                dtype_bytes: 2,
                nbytes: 16 * (1u64 << 20),
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            let (param_b, exp_b) = if is_moe {
                (6_000_000_000u64, 5_400_000_000u64)
            } else {
                (3_000_000_000u64, 0u64)
            };
            graph.states.push(StateSpec {
                id: l,
                name: format!("layers.{l}"),
                param_bytes: param_b,
                grad_bytes: param_b,
                opt_bytes: param_b * 4,
                optimizer_kind: "AdamW".to_string(),
                can_shard: true,
                can_offload_cpu: true,
                tied_unit_ids: vec![l],
                expert_param_bytes: exp_b,
            });
        }
        // Append reverse-order BackwardCombined units so DDP AllReduce vs FSDP2 + EP collectives
        // and gradient sync deferral are fully exercised during rewrite evolution.
        for rev_idx in 0..n_layers {
            let l = n_layers - 1 - rev_idx;
            let is_moe = l % 2 == 1;
            let bwd_uid = n_layers + rev_idx;
            let out_grad_vid = n_layers + rev_idx;
            let mut bwd_inputs = vec![l];
            if rev_idx > 0 {
                bwd_inputs.push(n_layers + rev_idx - 1);
            }
            graph.units.push(ExecUnit {
                id: bwd_uid,
                archetype_id: if is_moe { 1 } else { 0 },
                fqn: format!("layers.{l}.bwd"),
                kind: ExecUnitKind::BackwardCombined,
                layer_id: l,
                loop_iter: 0,
                state_id: Some(l),
                paired_forward: Some(l),
                inputs: bwd_inputs,
                outputs: vec![out_grad_vid],
                allow_cpu: false,
                can_split_bw: true,
                precision: PrecisionSpec::bf16(),
                non_exportable: false,
            });
            graph.values[l as usize].consumers.push(bwd_uid);
            graph.values.push(ValueSpec {
                id: out_grad_vid,
                name: format!("grad_h{l}"),
                kind: ValueKind::Grad,
                producer: Some(bwd_uid),
                consumers: if rev_idx + 1 < n_layers {
                    vec![bwd_uid + 1]
                } else {
                    vec![]
                },
                shape: vec![2, 2048, 2048],
                dtype_bytes: 2,
                nbytes: 16 * (1u64 << 20),
                is_dynamic_shape: false,
                precision: PrecisionSpec::bf16(),
            });
            graph.states[l as usize].tied_unit_ids.push(bwd_uid);
        }
        assert!(graph.validate().is_ok());

        // Populate empirical probes showing EP=8 accelerates MoE blocks over replicated EP=1.
        let mut oracle = OracleTable::new();
        let dense_fwd = EmpiricalDistribution::from_samples(vec![800.0, 810.0, 820.0]).unwrap();
        let dense_bwd = EmpiricalDistribution::from_samples(vec![1_600.0, 1_620.0, 1_640.0]).unwrap();
        let moe_ep1_fwd = EmpiricalDistribution::from_samples(vec![4_000.0, 4_100.0, 4_200.0]).unwrap();
        let moe_ep1_bwd = EmpiricalDistribution::from_samples(vec![8_000.0, 8_200.0, 8_400.0]).unwrap();
        let moe_ep4_fwd = EmpiricalDistribution::from_samples(vec![1_400.0, 1_450.0, 1_500.0]).unwrap();
        let moe_ep4_bwd = EmpiricalDistribution::from_samples(vec![2_800.0, 2_900.0, 3_000.0]).unwrap();
        let moe_ep8_fwd = EmpiricalDistribution::from_samples(vec![900.0, 920.0, 940.0]).unwrap();
        let moe_ep8_bwd = EmpiricalDistribution::from_samples(vec![1_800.0, 1_840.0, 1_880.0]).unwrap();
        for (kind, dist) in [
            (ExecUnitKind::Forward, dense_fwd),
            (ExecUnitKind::BackwardCombined, dense_bwd),
        ] {
            oracle.insert(ProbeRecord {
                key: ProbeKey::BlockExec {
                    archetype_id: 0,
                    kind,
                    parallel: BlockParallelSpec::local(),
                    remat_mode: "none".to_string(),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                    precision: PrecisionSpec::bf16(),
                },
                latency: dist,
                peak_mem_delta_bytes: 64 * (1u64 << 20),
                steady_mem_delta_bytes: 32 * (1u64 << 20),
                status: ProbeStatus::Ok,
            });
        }
        for (ep, fwd_d, bwd_d) in [
            (1u32, moe_ep1_fwd, moe_ep1_bwd),
            (4u32, moe_ep4_fwd, moe_ep4_bwd),
            (8u32, moe_ep8_fwd, moe_ep8_bwd),
        ] {
            for (kind, dist) in [
                (ExecUnitKind::Forward, fwd_d),
                (ExecUnitKind::BackwardCombined, bwd_d),
            ] {
                oracle.insert(ProbeRecord {
                    key: ProbeKey::BlockExec {
                        archetype_id: 1,
                        kind,
                        parallel: BlockParallelSpec::new(1, 1, 1, 1, 1, ep),
                        remat_mode: "none".to_string(),
                        compile_mode: BlockCompileMode::AotInductorCudaGraph,
                        precision: PrecisionSpec::bf16(),
                    },
                    latency: dist,
                    peak_mem_delta_bytes: 96 * (1u64 << 20),
                    steady_mem_delta_bytes: 48 * (1u64 << 20),
                    status: ProbeStatus::Ok,
                });
            }
        }

        // Start from ONLY a single trivial Replicated DDP seed (zero domain seeds!).
        let initial = trivial_replicated_plan(&graph, &topo).unwrap();
        let engine = RewriteEngine::with_default_rules();
        assert_eq!(engine.rules().len(), 4);

        let evo = engine
            .evolve(&graph, &topo, &oracle, initial, 4, 8, 0.05)
            .unwrap();

        // Trivial Replicated starting plan OOMs (> 76 GiB HBM), whereas pure GraphRewriteRules
        // evolve a feasible hybrid EP + FSDP plan with dramatically lower latency and peak memory.
        assert!(!evo.initial_outcome.metrics.feasible);
        assert!(evo.best_outcome.metrics.feasible);
        assert!(
            evo.best_outcome.metrics.objective_us
                < evo.initial_outcome.metrics.objective_us * 0.5,
            "evolved plan ({:.1} us) must beat trivial replicated ({:.1} us) by > 2x",
            evo.best_outcome.metrics.objective_us,
            evo.initial_outcome.metrics.objective_us,
        );

        let moe_uses_ep = graph.units.iter().enumerate().any(|(uid, u)| {
            graph.archetypes[u.archetype_id as usize].is_moe
                && evo.best_plan.unit_bindings[uid].parallel.ep > 1
        });
        let dense_uses_fsdp = graph.units.iter().enumerate().any(|(uid, u)| {
            !graph.archetypes[u.archetype_id as usize].is_moe
                && evo.best_plan.unit_bindings[uid].parallel.dp_shard > 1
                && evo.best_plan.unit_bindings[uid].parallel.ep == 1
        });
        assert!(moe_uses_ep, "pure graph rewrite must evolve EP > 1 on MoE archetypes");
        assert!(
            dense_uses_fsdp,
            "pure graph rewrite must evolve FSDP (dp_shard > 1, ep == 1) on dense archetypes"
        );

        // Verify `optimize_plan_batch_lazy` in pure-rewrite mode (`use_seeds: false`, empty seeds)
        // also evolves a feasible hybrid plan cleanly.
        let mut rewrite_only_reg = StrategyRegistry::new();
        register_default_rewrites(&mut rewrite_only_reg);
        let pure_opts = SearchOptions {
            num_iterations: 3,
            beam_width: 6,
            tier2_pool_size: 6,
            tier2_mc_trials: 8,
            top_k: 2,
            use_seeds: false,
            ..SearchOptions::default()
        };
        let opt_res =
            optimize_plan_batch_lazy(&graph, &topo, &oracle, &rewrite_only_reg, &pure_opts)
                .unwrap();
        assert!(!opt_res.top_plans.is_empty());
        assert!(opt_res.top_plans[0].metrics.feasible);
    }
}
