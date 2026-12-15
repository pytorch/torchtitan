// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Batch-Lazy `MeasurementOracle` probe schema, empirical distributions, and joint traces.
//!
//! # Purpose and Design Rationale
//! Every latency, memory delta, rematerialization overhead, communication transfer curve,
//! and concurrent overlap slowdown consumed by the Rust evaluator comes from empirical
//! black-box measurements rather than hardcoded analytical formulas or white-box hardware
//! microarchitecture assumptions.
//!
//! To keep Rayon multi-threaded Rust search lock-free while measuring lazily on real GPUs,
//! this module defines the **Batch-Lazy Oracle Protocol**:
//! 1. During an evaluation pass, Rust queries [`OracleTable`] for typed [`ProbeKey`]s.
//! 2. Any unmeasured key is deduplicated into a missing-key set and returned in a single
//!    batch to Python/GPU `MeasurementOracle.batch_measure(missing_keys)`.
//! 3. Measured [`ProbeRecord`]s populate [`OracleTable`] and persist in a content-addressed
//!    on-disk cache so future passes and runs incur zero GPU re-measurement overhead.
//!
//! # Academic Background and Formal Definitions
//! - **Empirical Distribution ([`EmpiricalDistribution`])**: Stores the sorted raw timing
//!   samples `s_1 <= ... <= s_n` alongside exact sample mean, sample standard deviation,
//!   50th/95th percentiles, and sample Conditional Value-at-Risk `CVaR_95`, defined as the
//!   average of all samples at or above the 95th percentile.
//! - **Empirical Joint Bootstrap Replay ([`JointStepSnapshot`])**: Rather than assuming
//!   parametric correlation matrices for MoE token routing skew or cross-rank network
//!   stragglers, Tier-2 Monte Carlo resamples complete recorded step snapshots (containing
//!   observed per-layer expert token histograms and multi-rank step residuals) with
//!   replacement, preserving cross-layer, cross-expert, and cross-rank correlations without
//!   distributional assumptions.
//! - **Phase-Quantized Timed-Offset Overlap Probing ([`OffsetBucket`])**: Concurrent
//!   compute-communication overlap depends on the coarse compute phase (`0%`, `25%`, `50%`,
//!   `75%`) where communication begins; quantizing launch offset into four phase buckets
//!   keeps the unique overlap key cardinality bounded while measuring exact physical
//!   co-execution interference via a GPU clock wait kernel.
//!
//! # Public API Overview
//! - [`OffsetBucket`]: Four coarse launch-offset phase buckets for timed overlap probing.
//! - [`TransferDirection`]: Host/peer transfer direction tag (`HostD2h`, `HostH2d`, `P2p`).
//! - [`ProbeKey`]: Canonical hashable/serializable probe identifier covering block
//!   execution, collective/P2P transfers, boundary redistribution, memory transfers,
//!   co-execution overlap interference, and full-plan Tier-3 probes.
//! - [`EmpiricalDistribution`]: Sample-backed latency distribution with
//!   [`EmpiricalDistribution::from_samples`] and [`EmpiricalDistribution::sample_at`].
//! - [`ProbeStatus`], [`ProbeRecord`], [`CoRunSlowdownRecord`]: Measured latency, memory
//!   delta, overlap slowdown ratio, and OOM status.
//! - [`JointStepSnapshot`]: Coupled multi-rank residual + MoE expert histogram snapshot.
//! - [`OracleTable`]: Immutable content-addressed empirical lookup table with
//!   [`OracleTable::new`], [`OracleTable::insert`], [`OracleTable::get`],
//!   [`OracleTable::to_json`], [`OracleTable::from_json`], and [`OracleTable::size_bucket`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::probe::{EmpiricalDistribution, OracleTable, ProbeKey, ProbeRecord, ProbeStatus};
//! use execution_plan_core::ir::{ExecUnitKind, PrecisionSpec};
//! use execution_plan_core::ir::plan::{BlockCompileMode, BlockParallelSpec};
//!
//! let dist = EmpiricalDistribution::from_samples(vec![100.0, 102.0, 104.0, 120.0]).unwrap();
//! assert!(dist.cvar95_us >= dist.p95_us);
//! let mut oracle = OracleTable::new();
//! let key = ProbeKey::BlockExec {
//!     archetype_id: 0,
//!     kind: ExecUnitKind::Forward,
//!     parallel: BlockParallelSpec::local(),
//!     remat_mode: "none".to_string(),
//!     compile_mode: BlockCompileMode::AotInductorCudaGraph,
//!     precision: PrecisionSpec::bf16(),
//! };
//! oracle.insert(ProbeRecord {
//!     key: key.clone(),
//!     latency: dist,
//!     peak_mem_delta_bytes: 64 * (1u64 << 20),
//!     steady_mem_delta_bytes: 32 * (1u64 << 20),
//!     status: ProbeStatus::Ok,
//! });
//! assert!(oracle.get(&key).is_some());
//! ```
//!
//! # References
//! - Efron, "Bootstrap Methods: Another Look at the Jackknife," Annals of Statistics, 1979.
//! - Rockafellar and Uryasev, "Optimization of Conditional Value-at-Risk," Journal of Risk,
//!   2000.
//! - TROPOS: Risk-Aware Stochastic Scheduling for Distributed Training, OpenReview, 2025.

use crate::ir::plan::{BlockCompileMode, BlockParallelSpec, CommKind, DataLayout};
use crate::ir::topology::CollectiveAlgorithm;
use crate::ir::{ArchetypeId, DomainId, ExecUnitKind, PlanError, PrecisionSpec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Coarse phase bucket for GPU clock-timed compute-communication overlap microbenchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OffsetBucket {
    Phase0,
    Phase25,
    Phase50,
    Phase75,
}

impl OffsetBucket {
    /// Convert a normalized start offset fraction in `[0.0, 1.0]` to its coarse bucket.
    #[inline]
    pub fn from_fraction(frac: f64) -> Self {
        if frac < 0.125 {
            Self::Phase0
        } else if frac < 0.375 {
            Self::Phase25
        } else if frac < 0.625 {
            Self::Phase50
        } else {
            Self::Phase75
        }
    }

    /// Return the nominal fractional delay into the compute block represented by this bucket.
    #[inline]
    pub fn nominal_fraction(self) -> f64 {
        match self {
            Self::Phase0 => 0.0,
            Self::Phase25 => 0.25,
            Self::Phase50 => 0.50,
            Self::Phase75 => 0.75,
        }
    }
}

/// Direction of an asynchronous host or peer memory transfer probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TransferDirection {
    HostD2h,
    HostH2d,
    PeerP2p,
}

/// Typed, content-addressable key for every empirical measurement managed by `MeasurementOracle`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ProbeKey {
    BlockExec {
        archetype_id: ArchetypeId,
        kind: ExecUnitKind,
        parallel: BlockParallelSpec,
        remat_mode: String,
        compile_mode: BlockCompileMode,
        precision: PrecisionSpec,
    },
    CommTransfer {
        comm_kind: CommKind,
        alg: CollectiveAlgorithm,
        domain_id: DomainId,
        group_size: u32,
        nbytes_bucket: u64,
    },
    BoundaryRedist {
        src_layout: DataLayout,
        dst_layout: DataLayout,
        domain_id: DomainId,
        group_size: u32,
        nbytes_bucket: u64,
    },
    MemoryTransfer {
        direction: TransferDirection,
        domain_id: DomainId,
        nbytes_bucket: u64,
        concurrent_compute: bool,
    },
    CoRunInterference {
        archetype_id: ArchetypeId,
        comm_kind: CommKind,
        domain_id: DomainId,
        offset_bucket: OffsetBucket,
    },
    FullPlan {
        plan_fingerprint: String,
    },
}

/// Empirical latency distribution built strictly from observed GPU/cluster samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmpiricalDistribution {
    pub samples_us: Vec<f64>,
    pub mean_us: f64,
    pub std_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub cvar95_us: f64,
}

impl EmpiricalDistribution {
    /// Construct an `EmpiricalDistribution` from non-empty finite non-negative samples.
    pub fn from_samples(mut samples_us: Vec<f64>) -> Result<Self, PlanError> {
        if samples_us.is_empty() {
            return Err(PlanError::InvalidPlan(
                "EmpiricalDistribution requires at least one sample".to_string(),
            ));
        }
        for &v in &samples_us {
            if !v.is_finite() || v < 0.0 {
                return Err(PlanError::InvalidPlan(format!(
                    "EmpiricalDistribution received invalid latency sample {v}"
                )));
            }
        }
        samples_us.sort_by(|a, b| a.total_cmp(b));
        let n = samples_us.len();
        let mean_us = samples_us.iter().sum::<f64>() / (n as f64);
        let var = samples_us
            .iter()
            .map(|&x| {
                let d = x - mean_us;
                d * d
            })
            .sum::<f64>()
            / (n as f64);
        let p50_us = if n % 2 == 1 {
            samples_us[n / 2]
        } else {
            0.5 * (samples_us[n / 2 - 1] + samples_us[n / 2])
        };
        let p95_idx = (((n as f64) * 0.95).ceil() as usize).saturating_sub(1).min(n - 1);
        let p95_us = samples_us[p95_idx];
        let tail = &samples_us[p95_idx..];
        let cvar95_us = tail.iter().sum::<f64>() / (tail.len() as f64);
        Ok(Self {
            samples_us,
            mean_us,
            std_us: var.sqrt(),
            p50_us,
            p95_us,
            cvar95_us,
        })
    }

    /// Deterministically index a bootstrap draw from `samples_us`.
    #[inline]
    pub fn sample_at(&self, draw_index: usize) -> f64 {
        self.samples_us[draw_index % self.samples_us.len()]
    }
}

/// Outcome status of an OOM-isolated GPU/cluster probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProbeStatus {
    Ok,
    Oom,
    Unsupported,
}

/// One empirical probe result returned by `MeasurementOracle`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeRecord {
    pub key: ProbeKey,
    pub latency: EmpiricalDistribution,
    pub peak_mem_delta_bytes: u64,
    pub steady_mem_delta_bytes: u64,
    pub status: ProbeStatus,
}

/// Coupled multi-rank step observation used for empirical joint bootstrap replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointStepSnapshot {
    pub step_index: u64,
    /// Multiplicative step-level shock ratio `measured_step_us / predicted_step_us`.
    pub step_residual_ratio: f64,
    /// Recorded per-layer MoE token routing skew ratio `max_rank_tokens / mean_rank_tokens`.
    pub moe_layer_skew_ratios: BTreeMap<u32, f64>,
}

/// Empirical co-execution slowdown record for one `(archetype, comm, domain, offset)` tuple.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoRunSlowdownRecord {
    pub key: ProbeKey,
    pub compute_slowdown: f64,
    pub comm_slowdown: f64,
}

mod serde_records {
    use super::{BTreeMap, ProbeKey, ProbeRecord};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        map: &BTreeMap<ProbeKey, ProbeRecord>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let list: Vec<&ProbeRecord> = map.values().collect();
        list.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<BTreeMap<ProbeKey, ProbeRecord>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let list = Vec::<ProbeRecord>::deserialize(deserializer)?;
        let mut map = BTreeMap::new();
        for rec in list {
            map.insert(rec.key.clone(), rec);
        }
        Ok(map)
    }
}

mod serde_slowdowns {
    use super::{BTreeMap, CoRunSlowdownRecord, ProbeKey};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        map: &BTreeMap<ProbeKey, (f64, f64)>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let list: Vec<CoRunSlowdownRecord> = map
            .iter()
            .map(|(k, &(c, m))| CoRunSlowdownRecord {
                key: k.clone(),
                compute_slowdown: c,
                comm_slowdown: m,
            })
            .collect();
        list.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<BTreeMap<ProbeKey, (f64, f64)>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let list = Vec::<CoRunSlowdownRecord>::deserialize(deserializer)?;
        let mut map = BTreeMap::new();
        for item in list {
            map.insert(item.key, (item.compute_slowdown, item.comm_slowdown));
        }
        Ok(map)
    }
}

/// Content-addressed empirical lookup table shared across Rust Rayon worker threads.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OracleTable {
    #[serde(with = "serde_records")]
    pub records: BTreeMap<ProbeKey, ProbeRecord>,
    pub joint_snapshots: Vec<JointStepSnapshot>,
    /// Empirical `(compute_slowdown, comm_slowdown)` ratios indexed by `CoRunInterference` key.
    #[serde(default, with = "serde_slowdowns")]
    pub overlap_slowdowns: BTreeMap<ProbeKey, (f64, f64)>,
}

impl OracleTable {
    /// Construct an empty `OracleTable`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or overwrite an empirical `ProbeRecord`.
    pub fn insert(&mut self, record: ProbeRecord) {
        self.records.insert(record.key.clone(), record);
    }

    /// Look up a measured `ProbeRecord` by exact `ProbeKey`.
    #[inline]
    pub fn get(&self, key: &ProbeKey) -> Option<&ProbeRecord> {
        self.records.get(key)
    }

    /// Serialize to canonical JSON string (records and slowdowns encoded as arrays).
    pub fn to_json(&self) -> Result<String, PlanError> {
        serde_json::to_string(self).map_err(|e| PlanError::InvalidPlan(e.to_string()))
    }

    /// Deserialize from canonical JSON string.
    pub fn from_json(raw: &str) -> Result<Self, PlanError> {
        serde_json::from_str(raw).map_err(|e| PlanError::InvalidPlan(e.to_string()))
    }

    /// Quantize tensor transfer byte sizes into power-of-two buckets (minimum 64 KiB)
    /// to keep communication probe cardinality bounded while preserving accuracy.
    #[inline]
    pub fn size_bucket(nbytes: u64) -> u64 {
        let min_bucket = 64 * 1024;
        let clamped = nbytes.max(min_bucket);
        clamped.next_power_of_two()
    }
}
