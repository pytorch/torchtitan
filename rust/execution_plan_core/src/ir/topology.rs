// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

//! Arbitrary-depth hierarchical physical network topology IR (`ClusterTopology`).
//!
//! # Purpose and Design Rationale
//! Real GPU clusters are neither flat nor two-tier symmetric meshes. Intra-node GPUs may
//! sit on asymmetric PCIe switches or NUMA islands; multi-node clusters use rail-optimized
//! Leaf-Spine Clos networks (where same-rail transfers traverse 1 hop while cross-rail
//! transfers traverse oversubscribed Spine uplinks), NVL72 multi-node NVLink racks, or
//! degraded NICs; and host offloading shares PCIe Root Complex bandwidth with GPUDirect
//! RDMA and dataloaders.
//!
//! `ClusterTopology` represents any cluster uniformly as a typed physical fabric graph
//! `H = (D_gpu U D_cpu U W, L, T)` with precomputed routing paths and arbitrary-depth
//! nested domains. A single 8-GPU NVSwitch node is simply a depth-1 instance with zero
//! special-case branches in the verifier, simulator, or optimizer.
//!
//! # Academic Background and Formal Definitions
//! - **Physical Fabric Graph (`H`)**: Vertices consist of compute devices (`Gpu`, `HostCpu`)
//!   and shared fabric elements (`NvSwitch`, `PcieSwitch`, `PcieRootComplex`, `Nic`,
//!   `LeafSwitch`, `SpineSwitch`, `TorusRouter`). Directed edges `l in L` carry empirical
//!   latency-bandwidth parameters `(base_latency_us, bandwidth_bytes_per_us, jitter_cv)`.
//! - **Domain Hierarchy (`T`, [`TopologyDomain`])**: A rooted tree of nested physical
//!   domains (e.g., `Cluster -> Pod -> Spine -> Leaf -> Rack/Node -> NvlinkIsland -> Numa`).
//!   The lowest common ancestor `lca_domain(a, b)` identifies the physical boundary crossed
//!   by communication between devices `a` and `b`.
//! - **Algorithm-Parameterized Collective Routing (`route(f, alg)`)**: Collective
//!   communication primitives (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`)
//!   traverse different physical link sets depending on the chosen [`CollectiveAlgorithm`]
//!   (`Ring`, `Tree`, `Hierarchical`, `Nvls`, `TwoDimHierAllToAll`, `DirectP2p`).
//! - **Shared-Link Capacity Conservation**: Any set of concurrent flows `F_l(t)` traversing
//!   physical link `l` at time `t` shares `l`'s bandwidth (`Sum_{f in F_l(t)} rate(f, t) <= B_l`).
//!
//! # Public API Overview
//! - [`TopologyNodeKind`], [`TopologyNode`]: Physical vertex descriptors (GPUs, host CPUs,
//!   switches, NICs, PCIe Root Complexes) including `max_concurrent_collectives`.
//! - [`FabricLink`]: Directed physical link carrying empirical capacity and latency fields.
//! - [`TopologyDomain`]: Arbitrary-depth hierarchical domain node with aggregate uplink cap.
//! - [`CollectiveAlgorithm`]: Discrete collective implementation selector affecting routing.
//! - [`ClusterTopology`]: Validated topology container with:
//!   - [`ClusterTopology::to_json`], [`ClusterTopology::from_json`]
//!   - [`ClusterTopology::validate`]
//!   - [`ClusterTopology::gpu_devices`]
//!   - [`ClusterTopology::device_node`]
//!   - [`ClusterTopology::host_cpu_for_gpu`]
//!   - [`ClusterTopology::lca_domain`], [`ClusterTopology::group_lca_domain`]
//!   - [`ClusterTopology::route_links`], [`ClusterTopology::collective_links`]
//!   - [`ClusterTopology::precompute_all_routes`]
//!   - Canonical topology builders: [`ClusterTopology::single_node_nvswitch`],
//!     [`ClusterTopology::rail_optimized_fat_tree`],
//!     [`ClusterTopology::asymmetric_pcie_numa`],
//!     [`ClusterTopology::nvl72_multi_rack`].
//!
//! # Example
//! ```rust
//! use execution_plan_core::ir::topology::{ClusterTopology, CollectiveAlgorithm};
//!
//! let topo = ClusterTopology::rail_optimized_fat_tree(2, 8, 141 * (1u64 << 30), 2.0);
//! assert!(topo.validate().is_ok());
//! assert_eq!(topo.gpu_devices().len(), 16);
//! // Same-rail cross-node transfer (GPU 0 -> GPU 8) crosses fewer hops than cross-rail (0 -> 9).
//! let same_rail = topo.route_links(0, 8);
//! let cross_rail = topo.route_links(0, 9);
//! assert!(same_rail.len() < cross_rail.len());
//! assert!(!topo.collective_links(&[0, 1, 2, 3], CollectiveAlgorithm::Ring).is_empty());
//! ```
//!
//! # References
//! - Wang et al., "Blink: Fast and Generic Collectives for Distributed ML," MLSys 2020.
//! - Shah et al., "TACCL: Guiding Collective Algorithm Synthesis using Communication
//!   Sketches," NSDI 2023.
//! - Liu et al., "TE-CCL: Rethinking Machine Learning Collective Communication as Traffic
//!   Engineering," SIGCOMM 2024.
//! - Jiang et al., "MegaScale: Scaling Large Language Model Training to More Than 10,000
//!   GPUs," NSDI 2024.
//! - Wang et al., "SimAI: Unifying Architecture Design and Performance Tunning for
//!   Large-Scale Large Language Model Training with Scalability and Precision," NSDI 2025.

use crate::ir::{DeviceId, DomainId, LinkId, NodeId, PlanError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Category of a physical node in `ClusterTopology`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TopologyNodeKind {
    Gpu,
    HostCpu,
    NvSwitch,
    PcieSwitch,
    PcieRootComplex,
    CpuInterconnect,
    Nic,
    LeafSwitch,
    SpineSwitch,
    TorusRouter,
}

/// Physical compute, memory, or fabric switching element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopologyNode {
    pub id: NodeId,
    pub kind: TopologyNodeKind,
    pub name: String,
    pub device_id: Option<DeviceId>,
    pub mem_capacity_bytes: u64,
    /// Root-to-leaf domain path in `ClusterTopology.domains`.
    pub domain_path: Vec<DomainId>,
    pub rail_id: Option<u32>,
    pub numa_id: Option<u32>,
    /// Maximum safe concurrent active collective communicators/channels on this GPU.
    pub max_concurrent_collectives: u32,
    pub cpu_compute_gflops: f64,
}

/// Directed physical interconnect edge carrying empirical latency and shared capacity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FabricLink {
    pub id: LinkId,
    pub src: NodeId,
    pub dst: NodeId,
    pub domain_id: DomainId,
    /// Empirical unidirectional payload capacity in bytes per microsecond (1 GB/s = 1000 B/us).
    pub bandwidth_bytes_per_us: f64,
    pub base_latency_us: f64,
    pub jitter_cv: f64,
    /// Degradation multiplier when opposite direction carries traffic simultaneously.
    pub bidirectional_factor: f64,
}

impl FabricLink {
    /// Compute deterministic transfer time in microseconds for `nbytes` under `active_flows`.
    #[inline]
    pub fn transfer_us(&self, nbytes: u64, active_flows: f64) -> f64 {
        if nbytes == 0 {
            return 0.0;
        }
        let bw = (self.bandwidth_bytes_per_us / active_flows.max(1.0)).max(1e-6);
        self.base_latency_us + (nbytes as f64) / bw
    }
}

/// Hierarchical physical containment domain (e.g., Cluster, Pod, Leaf, Rack, Node, NvlinkIsland).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopologyDomain {
    pub id: DomainId,
    pub name: String,
    /// Depth from root (`0` = Cluster root; larger values = tighter locality).
    pub level: u32,
    pub parent: Option<DomainId>,
    pub member_devices: Vec<DeviceId>,
    /// Aggregate uplink capacity leaving this domain (bytes/us; 0.0 for root).
    pub uplink_capacity_bytes_per_us: f64,
}

/// Discrete collective communication implementation governing physical link routing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CollectiveAlgorithm {
    #[default]
    Auto,
    Ring,
    Tree,
    Hierarchical,
    Nvls,
    TwoDimHierAllToAll,
    DirectP2p,
}

/// Validated arbitrary-depth physical cluster topology graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterTopology {
    pub nodes: Vec<TopologyNode>,
    pub links: Vec<FabricLink>,
    pub domains: Vec<TopologyDomain>,
    pub device_to_node: BTreeMap<DeviceId, NodeId>,
    /// Precomputed shortest-path link sequences between addressable devices (rebuilt on deserialize).
    #[serde(skip)]
    pub routes: BTreeMap<(DeviceId, DeviceId), Vec<LinkId>>,
}

impl ClusterTopology {
    /// Serialize to canonical JSON string.
    pub fn to_json(&self) -> Result<String, PlanError> {
        serde_json::to_string(self).map_err(|e| PlanError::InvalidTopology(e.to_string()))
    }

    /// Deserialize from JSON string, validate, and rebuild all shortest-hop routes.
    pub fn from_json(raw: &str) -> Result<Self, PlanError> {
        let mut topo: Self =
            serde_json::from_str(raw).map_err(|e| PlanError::InvalidTopology(e.to_string()))?;
        topo.validate()?;
        topo.precompute_all_routes();
        Ok(topo)
    }

    /// Validate dense indices, domain hierarchy acyclicity, device bindings, and link capacities.
    pub fn validate(&self) -> Result<(), PlanError> {
        if self.nodes.is_empty() {
            return Err(PlanError::InvalidTopology(
                "ClusterTopology must contain at least one TopologyNode".to_string(),
            ));
        }
        if self.domains.is_empty() {
            return Err(PlanError::InvalidTopology(
                "ClusterTopology must contain at least one TopologyDomain".to_string(),
            ));
        }
        for (idx, d) in self.domains.iter().enumerate() {
            if d.id as usize != idx {
                return Err(PlanError::InvalidTopology(format!(
                    "domain id {} does not match dense index {idx}",
                    d.id
                )));
            }
            if let Some(p) = d.parent {
                if (p as usize) >= self.domains.len() || p == d.id {
                    return Err(PlanError::InvalidTopology(format!(
                        "domain {} has invalid parent {p}",
                        d.id
                    )));
                }
            }
        }
        for (idx, n) in self.nodes.iter().enumerate() {
            if n.id as usize != idx {
                return Err(PlanError::InvalidTopology(format!(
                    "node id {} does not match dense index {idx}",
                    n.id
                )));
            }
            if n.kind == TopologyNodeKind::Gpu && n.mem_capacity_bytes == 0 {
                return Err(PlanError::InvalidTopology(format!(
                    "GPU node {} has zero memory capacity",
                    n.id
                )));
            }
            for &dom in &n.domain_path {
                if (dom as usize) >= self.domains.len() {
                    return Err(PlanError::InvalidTopology(format!(
                        "node {} references out-of-range domain {dom}",
                        n.id
                    )));
                }
            }
        }
        for (idx, l) in self.links.iter().enumerate() {
            if l.id as usize != idx {
                return Err(PlanError::InvalidTopology(format!(
                    "link id {} does not match dense index {idx}",
                    l.id
                )));
            }
            if (l.src as usize) >= self.nodes.len() || (l.dst as usize) >= self.nodes.len() {
                return Err(PlanError::InvalidTopology(format!(
                    "link {} endpoints ({}, {}) out of range",
                    l.id, l.src, l.dst
                )));
            }
            if l.bandwidth_bytes_per_us <= 0.0 || !l.bandwidth_bytes_per_us.is_finite() {
                return Err(PlanError::InvalidTopology(format!(
                    "link {} has non-positive bandwidth {}",
                    l.id, l.bandwidth_bytes_per_us
                )));
            }
            if (l.domain_id as usize) >= self.domains.len() {
                return Err(PlanError::InvalidTopology(format!(
                    "link {} references out-of-range domain {}",
                    l.id, l.domain_id
                )));
            }
        }
        if self.gpu_devices().is_empty() {
            return Err(PlanError::InvalidTopology(
                "ClusterTopology must contain at least one GPU device".to_string(),
            ));
        }
        Ok(())
    }

    /// Return all GPU device IDs sorted in ascending order.
    pub fn gpu_devices(&self) -> Vec<DeviceId> {
        let mut gpus: Vec<DeviceId> = self
            .nodes
            .iter()
            .filter_map(|n| (n.kind == TopologyNodeKind::Gpu).then_some(n.device_id).flatten())
            .collect();
        gpus.sort_unstable();
        gpus
    }

    /// Return the `TopologyNode` corresponding to logical `device_id`.
    pub fn device_node(&self, device_id: DeviceId) -> Option<&TopologyNode> {
        let &nid = self.device_to_node.get(&device_id)?;
        self.nodes.get(nid as usize)
    }

    /// Return the nearest host CPU device sharing the deepest common domain with `gpu`.
    pub fn host_cpu_for_gpu(&self, gpu: DeviceId) -> Option<DeviceId> {
        let gpu_node = self.device_node(gpu)?;
        let mut best: Option<(usize, DeviceId)> = None;
        for node in &self.nodes {
            if node.kind != TopologyNodeKind::HostCpu {
                continue;
            }
            let Some(cpu_dev) = node.device_id else {
                continue;
            };
            let shared = gpu_node
                .domain_path
                .iter()
                .zip(node.domain_path.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if best.is_none_or(|(best_depth, _)| shared > best_depth) {
                best = Some((shared, cpu_dev));
            }
        }
        best.map(|(_, dev)| dev)
    }

    /// Return the lowest common ancestor `DomainId` containing both `a` and `b`.
    pub fn lca_domain(&self, a: DeviceId, b: DeviceId) -> Option<DomainId> {
        let na = self.device_node(a)?;
        let nb = self.device_node(b)?;
        na.domain_path
            .iter()
            .zip(nb.domain_path.iter())
            .take_while(|(da, db)| da == db)
            .map(|(&d, _)| d)
            .last()
    }

    /// Return the lowest common ancestor `DomainId` containing all devices in `devices`.
    pub fn group_lca_domain(&self, devices: &[DeviceId]) -> Option<DomainId> {
        let first = *devices.first()?;
        let mut common = self.device_node(first)?.domain_path.clone();
        for &dev in &devices[1..] {
            let path = &self.device_node(dev)?.domain_path;
            let keep = common
                .iter()
                .zip(path.iter())
                .take_while(|(a, b)| a == b)
                .count();
            common.truncate(keep);
        }
        common.last().copied()
    }

    /// Return the precomputed physical link sequence from `src` to `dst`.
    pub fn route_links(&self, src: DeviceId, dst: DeviceId) -> Vec<LinkId> {
        if src == dst {
            return Vec::new();
        }
        if let Some(cached) = self.routes.get(&(src, dst)) {
            return cached.clone();
        }
        self.compute_bfs_route(src, dst)
    }

    /// Return the union of physical links traversed by a collective over `devices` under `alg`.
    pub fn collective_links(&self, devices: &[DeviceId], alg: CollectiveAlgorithm) -> Vec<LinkId> {
        if devices.len() <= 1 {
            return Vec::new();
        }
        let mut link_set: BTreeSet<LinkId> = BTreeSet::new();
        match alg {
            CollectiveAlgorithm::Ring | CollectiveAlgorithm::Auto => {
                for idx in 0..devices.len() {
                    let src = devices[idx];
                    let dst = devices[(idx + 1) % devices.len()];
                    for l in self.route_links(src, dst) {
                        link_set.insert(l);
                    }
                }
            }
            CollectiveAlgorithm::Tree => {
                for idx in 1..devices.len() {
                    let parent = devices[(idx - 1) / 2];
                    let child = devices[idx];
                    for l in self.route_links(parent, child) {
                        link_set.insert(l);
                    }
                    for l in self.route_links(child, parent) {
                        link_set.insert(l);
                    }
                }
            }
            CollectiveAlgorithm::Hierarchical | CollectiveAlgorithm::TwoDimHierAllToAll => {
                // Group devices by deepest domain (typically node/island), ring inside each,
                // and connect domain leaders across upper domains.
                let mut by_dom: BTreeMap<DomainId, Vec<DeviceId>> = BTreeMap::new();
                for &d in devices {
                    let leaf = self
                        .device_node(d)
                        .and_then(|n| n.domain_path.last().copied())
                        .unwrap_or(0);
                    by_dom.entry(leaf).or_default().push(d);
                }
                let mut leaders = Vec::new();
                for group in by_dom.values() {
                    leaders.push(group[0]);
                    for i in 0..group.len() {
                        let s = group[i];
                        let t = group[(i + 1) % group.len()];
                        for l in self.route_links(s, t) {
                            link_set.insert(l);
                        }
                    }
                }
                for i in 0..leaders.len() {
                    if leaders.len() > 1 {
                        let s = leaders[i];
                        let t = leaders[(i + 1) % leaders.len()];
                        for l in self.route_links(s, t) {
                            link_set.insert(l);
                        }
                    }
                }
            }
            CollectiveAlgorithm::Nvls | CollectiveAlgorithm::DirectP2p => {
                for &s in devices {
                    for &t in devices {
                        if s != t {
                            for l in self.route_links(s, t) {
                                link_set.insert(l);
                            }
                        }
                    }
                }
            }
        }
        link_set.into_iter().collect()
    }

    /// Compute and cache shortest-hop routes between all addressable device pairs.
    pub fn precompute_all_routes(&mut self) {
        let devs: Vec<DeviceId> = self.device_to_node.keys().copied().collect();
        self.routes.clear();
        for &src in &devs {
            for &dst in &devs {
                if src != dst {
                    let path = self.compute_bfs_route(src, dst);
                    self.routes.insert((src, dst), path);
                }
            }
        }
    }

    fn compute_bfs_route(&self, src_dev: DeviceId, dst_dev: DeviceId) -> Vec<LinkId> {
        let (Some(&src_node), Some(&dst_node)) = (
            self.device_to_node.get(&src_dev),
            self.device_to_node.get(&dst_dev),
        ) else {
            return Vec::new();
        };
        let n = self.nodes.len();
        let mut adj: Vec<Vec<(NodeId, LinkId)>> = vec![Vec::new(); n];
        for l in &self.links {
            adj[l.src as usize].push((l.dst, l.id));
        }
        let mut prev: Vec<Option<(NodeId, LinkId)>> = vec![None; n];
        let mut visited = vec![false; n];
        let mut q = VecDeque::new();
        visited[src_node as usize] = true;
        q.push_back(src_node);

        while let Some(u) = q.pop_front() {
            if u == dst_node {
                break;
            }
            for &(v, lid) in &adj[u as usize] {
                if !visited[v as usize] {
                    visited[v as usize] = true;
                    prev[v as usize] = Some((u, lid));
                    q.push_back(v);
                }
            }
        }
        if !visited[dst_node as usize] {
            return Vec::new();
        }
        let mut path = Vec::new();
        let mut cur = dst_node;
        while let Some((p, lid)) = prev[cur as usize] {
            path.push(lid);
            cur = p;
        }
        path.reverse();
        path
    }

    fn push_bidir_link(
        links: &mut Vec<FabricLink>,
        a: NodeId,
        b: NodeId,
        domain_id: DomainId,
        bw: f64,
        lat: f64,
        jitter_cv: f64,
    ) {
        let id1 = links.len() as LinkId;
        links.push(FabricLink {
            id: id1,
            src: a,
            dst: b,
            domain_id,
            bandwidth_bytes_per_us: bw,
            base_latency_us: lat,
            jitter_cv,
            bidirectional_factor: 1.05,
        });
        let id2 = links.len() as LinkId;
        links.push(FabricLink {
            id: id2,
            src: b,
            dst: a,
            domain_id,
            bandwidth_bytes_per_us: bw,
            base_latency_us: lat,
            jitter_cv,
            bidirectional_factor: 1.05,
        });
    }

    /// Build a single-node NVSwitch topology (depth-1 special case of `ClusterTopology`).
    pub fn single_node_nvswitch(num_gpus: u32, gpu_hbm_bytes: u64) -> Self {
        let gpu_ids: Vec<DeviceId> = (0..num_gpus).collect();
        let cpu_dev = num_gpus;
        let domains = vec![TopologyDomain {
            id: 0,
            name: "node0_nvswitch".to_string(),
            level: 0,
            parent: None,
            member_devices: gpu_ids.clone(),
            uplink_capacity_bytes_per_us: 0.0,
        }];
        let mut nodes = Vec::new();
        let mut device_to_node = BTreeMap::new();
        for g in 0..num_gpus {
            let nid = nodes.len() as NodeId;
            nodes.push(TopologyNode {
                id: nid,
                kind: TopologyNodeKind::Gpu,
                name: format!("gpu{g}"),
                device_id: Some(g),
                mem_capacity_bytes: gpu_hbm_bytes,
                domain_path: vec![0],
                rail_id: Some(g),
                numa_id: Some(g / 4),
                max_concurrent_collectives: 8,
                cpu_compute_gflops: 0.0,
            });
            device_to_node.insert(g, nid);
        }
        let cpu_nid = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: cpu_nid,
            kind: TopologyNodeKind::HostCpu,
            name: "host_cpu0".to_string(),
            device_id: Some(cpu_dev),
            mem_capacity_bytes: 1024 * (1u64 << 30),
            domain_path: vec![0],
            rail_id: None,
            numa_id: Some(0),
            max_concurrent_collectives: 1,
            cpu_compute_gflops: 1500.0,
        });
        device_to_node.insert(cpu_dev, cpu_nid);

        let nvsw_nid = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: nvsw_nid,
            kind: TopologyNodeKind::NvSwitch,
            name: "nvswitch0".to_string(),
            device_id: None,
            mem_capacity_bytes: 0,
            domain_path: vec![0],
            rail_id: None,
            numa_id: None,
            max_concurrent_collectives: 0,
            cpu_compute_gflops: 0.0,
        });

        let pcie_root_nid = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: pcie_root_nid,
            kind: TopologyNodeKind::PcieRootComplex,
            name: "pcie_root0".to_string(),
            device_id: None,
            mem_capacity_bytes: 0,
            domain_path: vec![0],
            rail_id: None,
            numa_id: Some(0),
            max_concurrent_collectives: 0,
            cpu_compute_gflops: 0.0,
        });

        let mut links = Vec::new();
        for g in 0..num_gpus {
            Self::push_bidir_link(&mut links, g, nvsw_nid, 0, 450_000.0, 2.0, 0.03);
            Self::push_bidir_link(&mut links, g, pcie_root_nid, 0, 50_000.0, 6.0, 0.05);
        }
        Self::push_bidir_link(&mut links, pcie_root_nid, cpu_nid, 0, 120_000.0, 2.0, 0.04);

        let mut topo = Self {
            nodes,
            links,
            domains,
            device_to_node,
            routes: BTreeMap::new(),
        };
        topo.precompute_all_routes();
        topo
    }

    /// Build a multi-node rail-optimized Fat-Tree with configurable Spine oversubscription.
    ///
    /// Same-rail cross-node traffic (`local_rank == local_rank`) traverses a single Leaf
    /// switch; cross-rail traffic traverses the oversubscribed Spine switch.
    pub fn rail_optimized_fat_tree(
        num_nodes: u32,
        gpus_per_node: u32,
        gpu_hbm_bytes: u64,
        spine_oversubscription: f64,
    ) -> Self {
        let total_gpus = num_nodes * gpus_per_node;
        let all_gpus: Vec<DeviceId> = (0..total_gpus).collect();
        let oversub = spine_oversubscription.max(1.0);
        let nic_bw = 50_000.0; // 400 Gbps = 50 GB/s = 50,000 B/us
        let spine_uplink_bw = (num_nodes as f64 * nic_bw) / oversub;

        let mut domains = vec![TopologyDomain {
            id: 0,
            name: "cluster_spine".to_string(),
            level: 0,
            parent: None,
            member_devices: all_gpus,
            uplink_capacity_bytes_per_us: 0.0,
        }];
        for n in 0..num_nodes {
            let start = n * gpus_per_node;
            let members: Vec<DeviceId> = (start..(start + gpus_per_node)).collect();
            domains.push(TopologyDomain {
                id: 1 + n,
                name: format!("node{n}"),
                level: 1,
                parent: Some(0),
                member_devices: members,
                uplink_capacity_bytes_per_us: gpus_per_node as f64 * nic_bw,
            });
        }

        let mut nodes = Vec::new();
        let mut device_to_node = BTreeMap::new();
        let mut links = Vec::new();

        let spine_nid = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: spine_nid,
            kind: TopologyNodeKind::SpineSwitch,
            name: "spine0".to_string(),
            device_id: None,
            mem_capacity_bytes: 0,
            domain_path: vec![0],
            rail_id: None,
            numa_id: None,
            max_concurrent_collectives: 0,
            cpu_compute_gflops: 0.0,
        });

        let mut rail_leaves = Vec::new();
        for r in 0..gpus_per_node {
            let leaf_nid = nodes.len() as NodeId;
            nodes.push(TopologyNode {
                id: leaf_nid,
                kind: TopologyNodeKind::LeafSwitch,
                name: format!("leaf_rail{r}"),
                device_id: None,
                mem_capacity_bytes: 0,
                domain_path: vec![0],
                rail_id: Some(r),
                numa_id: None,
                max_concurrent_collectives: 0,
                cpu_compute_gflops: 0.0,
            });
            Self::push_bidir_link(&mut links, leaf_nid, spine_nid, 0, spine_uplink_bw, 4.0, 0.08);
            rail_leaves.push(leaf_nid);
        }

        for n in 0..num_nodes {
            let dom_id = 1 + n;
            let nvsw_nid = nodes.len() as NodeId;
            nodes.push(TopologyNode {
                id: nvsw_nid,
                kind: TopologyNodeKind::NvSwitch,
                name: format!("node{n}_nvswitch"),
                device_id: None,
                mem_capacity_bytes: 0,
                domain_path: vec![0, dom_id],
                rail_id: None,
                numa_id: None,
                max_concurrent_collectives: 0,
                cpu_compute_gflops: 0.0,
            });

            let pcie_nid = nodes.len() as NodeId;
            nodes.push(TopologyNode {
                id: pcie_nid,
                kind: TopologyNodeKind::PcieRootComplex,
                name: format!("node{n}_pcie_root"),
                device_id: None,
                mem_capacity_bytes: 0,
                domain_path: vec![0, dom_id],
                rail_id: None,
                numa_id: Some(0),
                max_concurrent_collectives: 0,
                cpu_compute_gflops: 0.0,
            });

            let cpu_dev = total_gpus + n;
            let cpu_nid = nodes.len() as NodeId;
            nodes.push(TopologyNode {
                id: cpu_nid,
                kind: TopologyNodeKind::HostCpu,
                name: format!("node{n}_cpu"),
                device_id: Some(cpu_dev),
                mem_capacity_bytes: 1024 * (1u64 << 30),
                domain_path: vec![0, dom_id],
                rail_id: None,
                numa_id: Some(0),
                max_concurrent_collectives: 1,
                cpu_compute_gflops: 1500.0,
            });
            device_to_node.insert(cpu_dev, cpu_nid);
            Self::push_bidir_link(&mut links, pcie_nid, cpu_nid, dom_id, 120_000.0, 2.0, 0.04);

            for r in 0..gpus_per_node {
                let dev_id = n * gpus_per_node + r;
                let gpu_nid = nodes.len() as NodeId;
                nodes.push(TopologyNode {
                    id: gpu_nid,
                    kind: TopologyNodeKind::Gpu,
                    name: format!("node{n}_gpu{r}"),
                    device_id: Some(dev_id),
                    mem_capacity_bytes: gpu_hbm_bytes,
                    domain_path: vec![0, dom_id],
                    rail_id: Some(r),
                    numa_id: Some(r / 4),
                    max_concurrent_collectives: 8,
                    cpu_compute_gflops: 0.0,
                });
                device_to_node.insert(dev_id, gpu_nid);

                let nic_nid = nodes.len() as NodeId;
                nodes.push(TopologyNode {
                    id: nic_nid,
                    kind: TopologyNodeKind::Nic,
                    name: format!("node{n}_nic{r}"),
                    device_id: None,
                    mem_capacity_bytes: 0,
                    domain_path: vec![0, dom_id],
                    rail_id: Some(r),
                    numa_id: Some(r / 4),
                    max_concurrent_collectives: 0,
                    cpu_compute_gflops: 0.0,
                });

                Self::push_bidir_link(&mut links, gpu_nid, nvsw_nid, dom_id, 450_000.0, 2.0, 0.03);
                Self::push_bidir_link(&mut links, gpu_nid, pcie_nid, dom_id, 50_000.0, 6.0, 0.05);
                Self::push_bidir_link(&mut links, gpu_nid, nic_nid, dom_id, nic_bw, 3.0, 0.05);
                Self::push_bidir_link(&mut links, nic_nid, rail_leaves[r as usize], 0, nic_bw, 5.0, 0.07);
            }
        }

        let mut topo = Self {
            nodes,
            links,
            domains,
            device_to_node,
            routes: BTreeMap::new(),
        };
        topo.precompute_all_routes();
        topo
    }

    /// Build an asymmetric 8-GPU dual-NUMA / dual-4-GPU-island PCIe+NVLink node.
    ///
    /// GPUs 0..4 and GPUs 4..8 each form a fast 4-GPU island; cross-island traffic traverses
    /// a slower CPU UPI/PCIe interconnect.
    pub fn asymmetric_pcie_numa(gpu_hbm_bytes: u64) -> Self {
        let domains = vec![
            TopologyDomain {
                id: 0,
                name: "node0".to_string(),
                level: 0,
                parent: None,
                member_devices: (0..8).collect(),
                uplink_capacity_bytes_per_us: 0.0,
            },
            TopologyDomain {
                id: 1,
                name: "numa0_island".to_string(),
                level: 1,
                parent: Some(0),
                member_devices: (0..4).collect(),
                uplink_capacity_bytes_per_us: 32_000.0,
            },
            TopologyDomain {
                id: 2,
                name: "numa1_island".to_string(),
                level: 1,
                parent: Some(0),
                member_devices: (4..8).collect(),
                uplink_capacity_bytes_per_us: 32_000.0,
            },
        ];

        let mut nodes = Vec::new();
        let mut device_to_node = BTreeMap::new();
        let mut links = Vec::new();

        let sw0 = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: sw0,
            kind: TopologyNodeKind::PcieSwitch,
            name: "island0_sw".to_string(),
            device_id: None,
            mem_capacity_bytes: 0,
            domain_path: vec![0, 1],
            rail_id: None,
            numa_id: Some(0),
            max_concurrent_collectives: 0,
            cpu_compute_gflops: 0.0,
        });
        let sw1 = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: sw1,
            kind: TopologyNodeKind::PcieSwitch,
            name: "island1_sw".to_string(),
            device_id: None,
            mem_capacity_bytes: 0,
            domain_path: vec![0, 2],
            rail_id: None,
            numa_id: Some(1),
            max_concurrent_collectives: 0,
            cpu_compute_gflops: 0.0,
        });
        let upi = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: upi,
            kind: TopologyNodeKind::CpuInterconnect,
            name: "upi_bridge".to_string(),
            device_id: None,
            mem_capacity_bytes: 0,
            domain_path: vec![0],
            rail_id: None,
            numa_id: None,
            max_concurrent_collectives: 0,
            cpu_compute_gflops: 0.0,
        });
        Self::push_bidir_link(&mut links, sw0, upi, 0, 32_000.0, 12.0, 0.06);
        Self::push_bidir_link(&mut links, sw1, upi, 0, 32_000.0, 12.0, 0.06);

        let cpu0_nid = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: cpu0_nid,
            kind: TopologyNodeKind::HostCpu,
            name: "host_cpu0".to_string(),
            device_id: Some(8),
            mem_capacity_bytes: 512 * (1u64 << 30),
            domain_path: vec![0, 1],
            rail_id: None,
            numa_id: Some(0),
            max_concurrent_collectives: 1,
            cpu_compute_gflops: 1200.0,
        });
        device_to_node.insert(8, cpu0_nid);
        Self::push_bidir_link(&mut links, sw0, cpu0_nid, 1, 50_000.0, 5.0, 0.04);

        for g in 0..8u32 {
            let (dom, sw, numa) = if g < 4 { (1, sw0, 0) } else { (2, sw1, 1) };
            let nid = nodes.len() as NodeId;
            nodes.push(TopologyNode {
                id: nid,
                kind: TopologyNodeKind::Gpu,
                name: format!("gpu{g}"),
                device_id: Some(g),
                mem_capacity_bytes: gpu_hbm_bytes,
                domain_path: vec![0, dom],
                rail_id: Some(g % 4),
                numa_id: Some(numa),
                max_concurrent_collectives: 8,
                cpu_compute_gflops: 0.0,
            });
            device_to_node.insert(g, nid);
            Self::push_bidir_link(&mut links, nid, sw, dom, 300_000.0, 2.5, 0.03);
        }

        let mut topo = Self {
            nodes,
            links,
            domains,
            device_to_node,
            routes: BTreeMap::new(),
        };
        topo.precompute_all_routes();
        topo
    }

    /// Build a multi-rack NVL-scale topology (e.g., 2 racks of `gpus_per_rack` NVLink-connected GPUs).
    pub fn nvl72_multi_rack(num_racks: u32, gpus_per_rack: u32, gpu_hbm_bytes: u64) -> Self {
        let total = num_racks * gpus_per_rack;
        let mut domains = vec![TopologyDomain {
            id: 0,
            name: "cluster_ib".to_string(),
            level: 0,
            parent: None,
            member_devices: (0..total).collect(),
            uplink_capacity_bytes_per_us: 0.0,
        }];
        let mut nodes = Vec::new();
        let mut device_to_node = BTreeMap::new();
        let mut links = Vec::new();

        let spine = nodes.len() as NodeId;
        nodes.push(TopologyNode {
            id: spine,
            kind: TopologyNodeKind::SpineSwitch,
            name: "ib_spine".to_string(),
            device_id: None,
            mem_capacity_bytes: 0,
            domain_path: vec![0],
            rail_id: None,
            numa_id: None,
            max_concurrent_collectives: 0,
            cpu_compute_gflops: 0.0,
        });

        for r in 0..num_racks {
            let dom_id = 1 + r;
            let start = r * gpus_per_rack;
            domains.push(TopologyDomain {
                id: dom_id,
                name: format!("nvl_rack{r}"),
                level: 1,
                parent: Some(0),
                member_devices: (start..(start + gpus_per_rack)).collect(),
                uplink_capacity_bytes_per_us: (gpus_per_rack as f64) * 50_000.0,
            });
            let nvsw = nodes.len() as NodeId;
            nodes.push(TopologyNode {
                id: nvsw,
                kind: TopologyNodeKind::NvSwitch,
                name: format!("rack{r}_nvswitch"),
                device_id: None,
                mem_capacity_bytes: 0,
                domain_path: vec![0, dom_id],
                rail_id: None,
                numa_id: None,
                max_concurrent_collectives: 0,
                cpu_compute_gflops: 0.0,
            });
            Self::push_bidir_link(
                &mut links,
                nvsw,
                spine,
                0,
                (gpus_per_rack as f64) * 50_000.0,
                6.0,
                0.06,
            );
            let cpu_dev = total + r;
            let cpu_nid = nodes.len() as NodeId;
            nodes.push(TopologyNode {
                id: cpu_nid,
                kind: TopologyNodeKind::HostCpu,
                name: format!("rack{r}_cpu"),
                device_id: Some(cpu_dev),
                mem_capacity_bytes: 4096 * (1u64 << 30),
                domain_path: vec![0, dom_id],
                rail_id: None,
                numa_id: Some(0),
                max_concurrent_collectives: 1,
                cpu_compute_gflops: 4000.0,
            });
            device_to_node.insert(cpu_dev, cpu_nid);
            Self::push_bidir_link(&mut links, nvsw, cpu_nid, dom_id, 200_000.0, 4.0, 0.04);

            for local in 0..gpus_per_rack {
                let dev = start + local;
                let nid = nodes.len() as NodeId;
                nodes.push(TopologyNode {
                    id: nid,
                    kind: TopologyNodeKind::Gpu,
                    name: format!("rack{r}_gpu{local}"),
                    device_id: Some(dev),
                    mem_capacity_bytes: gpu_hbm_bytes,
                    domain_path: vec![0, dom_id],
                    rail_id: Some(local),
                    numa_id: Some(local / 4),
                    max_concurrent_collectives: 8,
                    cpu_compute_gflops: 0.0,
                });
                device_to_node.insert(dev, nid);
                Self::push_bidir_link(&mut links, nid, nvsw, dom_id, 900_000.0, 2.0, 0.03);
            }
        }

        let mut topo = Self {
            nodes,
            links,
            domains,
            device_to_node,
            routes: BTreeMap::new(),
        };
        topo.precompute_all_routes();
        topo
    }
}
