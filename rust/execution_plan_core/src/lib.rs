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
//!   [`traits::SubproblemSolver`], [`traits::CodegenBackend`]) and [`traits::StrategyRegistry`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::topology::ClusterTopology;
//!
//! let topo = ClusterTopology::single_node_nvswitch(8, 141 * (1u64 << 30));
//! assert!(topo.validate().is_ok());
//! assert_eq!(topo.gpu_devices().len(), 8);
//! ```

pub mod ir;
pub mod traits;

#[cfg(test)]
mod tests {
    use crate::ir::plan::{
        BlockCompileMode, BlockParallelSpec, DataLayout, EdgeLayoutSpec, PlanState, ScheduleSpec,
        StateResidency, UnitBinding, ValueLifecycle,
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
    use std::collections::BTreeMap;

    fn sample_two_layer_graph() -> TaskGraph {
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
            wave: WaveTemplate::new(64, 32),
            shape_bucket_key: "B1_S4096_D4096".to_string(),
            numeric_equiv: NumericEquivLevel::StrictLossless,
        }
    }

    #[test]
    fn test_task_graph_validation_and_cycle_rejection() {
        let g = sample_two_layer_graph();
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

        let fat = ClusterTopology::rail_optimized_fat_tree(4, 8, 141 * (1u64 << 30), 2.0);
        assert!(fat.validate().is_ok());
        assert_eq!(fat.gpu_devices().len(), 32);
        let same_rail = fat.route_links(0, 8);
        let cross_rail = fat.route_links(0, 9);
        assert!(same_rail.len() < cross_rail.len());
        assert_ne!(fat.lca_domain(0, 1), fat.lca_domain(0, 8));

        let asym = ClusterTopology::asymmetric_pcie_numa(80 * (1u64 << 30));
        assert!(asym.validate().is_ok());
        assert_eq!(asym.lca_domain(0, 3), Some(1));
        assert_eq!(asym.lca_domain(0, 4), Some(0));
        assert!(asym.route_links(0, 3).len() < asym.route_links(0, 4).len());

        let nvl = ClusterTopology::nvl72_multi_rack(2, 16, 192 * (1u64 << 30));
        assert!(nvl.validate().is_ok());
        assert_eq!(nvl.gpu_devices().len(), 32);
        assert!(!nvl
            .collective_links(&[0, 1, 16, 17], CollectiveAlgorithm::Hierarchical)
            .is_empty());
    }

    #[test]
    fn test_unified_five_tuple_plan_state_validation() {
        let g = sample_two_layer_graph();
        let plan = PlanState {
            seed_name: "hetero_dp_tp".to_string(),
            unit_bindings: vec![
                UnitBinding {
                    devices: vec![0, 1, 2, 3],
                    parallel: BlockParallelSpec::new(2, 1, 2, 2, 1, 1),
                    compile_mode: BlockCompileMode::AotInductorCudaGraph,
                },
                UnitBinding {
                    devices: vec![4, 5, 6, 7],
                    parallel: BlockParallelSpec::new(1, 1, 4, 4, 1, 1),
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
                StateResidency::fsdp2(vec![0, 1, 2, 3], true),
                StateResidency::fsdp2(vec![4, 5, 6, 7], false),
            ],
            value_lifecycles: vec![
                ValueLifecycle::Keep,
                ValueLifecycle::SelectiveRemat {
                    mode: "attn_only".to_string(),
                },
            ],
            schedule: ScheduleSpec {
                unit_priority: vec![10, 5],
                max_active_microbatches: 8,
                defer_backward_weight: true,
                staggered_optimizer: false,
                cuda_graph_segments: vec![],
            },
        };
        assert!(plan.validate_shape(&g).is_ok());

        let mut bad = plan.clone();
        bad.unit_bindings[0].devices.pop();
        assert!(matches!(bad.validate_shape(&g), Err(PlanError::InvalidPlan(_))));
    }

    #[test]
    fn test_oracle_table_and_empirical_distribution() {
        let dist = EmpiricalDistribution::from_samples(vec![
            100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 200.0,
        ])
        .unwrap();
        assert!((dist.p95_us - 200.0).abs() < 1e-9);
        assert!((dist.cvar95_us - 200.0).abs() < 1e-9);
        assert_eq!(OffsetBucket::from_fraction(0.26), OffsetBucket::Phase25);
        assert_eq!(OracleTable::size_bucket(100_000), 131_072);

        let mut oracle = OracleTable::new();
        let key = ProbeKey::BlockExec {
            archetype_id: 0,
            kind: ExecUnitKind::Forward,
            parallel: BlockParallelSpec::local(),
            remat_mode: "none".to_string(),
            compile_mode: BlockCompileMode::AotInductorCudaGraph,
            precision: PrecisionSpec::bf16(),
        };
        oracle.insert(ProbeRecord {
            key: key.clone(),
            latency: dist,
            peak_mem_delta_bytes: 128 * (1u64 << 20),
            steady_mem_delta_bytes: 64 * (1u64 << 20),
            status: ProbeStatus::Ok,
        });
        oracle.joint_snapshots.push(JointStepSnapshot {
            step_index: 0,
            step_residual_ratio: 1.03,
            moe_layer_skew_ratios: BTreeMap::from([(0, 1.35)]),
        });
        assert_eq!(oracle.get(&key).unwrap().status, ProbeStatus::Ok);
        assert_eq!(oracle.joint_snapshots.len(), 1);
        let oracle_rt = OracleTable::from_json(&oracle.to_json().unwrap()).unwrap();
        assert_eq!(oracle, oracle_rt);

        let topo = ClusterTopology::rail_optimized_fat_tree(2, 4, 141 * (1u64 << 30), 2.0);
        let topo_rt = ClusterTopology::from_json(&topo.to_json().unwrap()).unwrap();
        assert_eq!(topo, topo_rt);
    }
}
