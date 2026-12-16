# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""O(depth^2) physical ClusterTopology auto-discovery for single- and multi-node clusters.

Purpose and Design Rationale
----------------------------
Builds a physical ``ClusterTopology`` graph from live device metadata (GPU count, HBM
capacity, rail index, NUMA / node / rack labels, and static hardware identity) without
running O(N^2) pairwise probes. A single 8-GPU NVSwitch host becomes a depth-1 topology;
multi-node clusters become rail-optimized Leaf-Spine Fat-Tree topologies whose link
capacities are populated lazily by ``MeasurementOracle`` on demand.

Public API Overview
-------------------
- ``static_hardware_identity(device, world_size)``: Return a deterministic zero-GPU-cost
  hardware fingerprint string for ``StaticPlanCacheKey`` before any probing occurs.
- ``discover_cluster_topology(...)``: Build a ``ClusterTopology`` matching the active
  single-node or multi-node cluster geometry.

Example
-------
>>> import torch
>>> from torchtitan.distributed.execution_plan.topology_discovery import (
...     discover_cluster_topology,
...     static_hardware_identity,
... )
>>> topo = discover_cluster_topology(world_size=4, gpus_per_node=4, gpu_hbm_bytes=80 * (1 << 30))
>>> len(topo.domains) == 1
True
>>> isinstance(static_hardware_identity(torch.device("cpu"), 4), str)
True
"""

import os
import pathlib
import platform

import torch

from torchtitan.distributed.execution_plan.ir import (
    ClusterTopology,
    FabricLink,
    TopologyDomain,
    TopologyNode,
)
from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    UnifiedMemoryPool,
    is_global_unified_pool_installed,
)


def static_hardware_identity(device: torch.device, world_size: int) -> str:
    """Return a deterministic zero-probe hardware identity string for `StaticPlanCacheKey`."""
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu_sig = f"{props.name}|cc{props.major}.{props.minor}|hbm{props.total_memory}"
        cuda_ver = str(torch.version.cuda)
        nccl_ver = ".".join(str(x) for x in torch.cuda.nccl.version())
    else:
        gpu_sig = f"cpu|{platform.machine()}"
        cuda_ver = "none"
        nccl_ver = "none"
    local_ws = os.environ.get("LOCAL_WORLD_SIZE", str(world_size))
    rack_env = os.environ.get("EP_TOPOLOGY_RACK_ID", os.environ.get("SLURM_TOPOLOGY_ADDR", "default"))
    return f"{gpu_sig}|torch{torch.__version__}|cuda{cuda_ver}|nccl{nccl_ver}|ws{world_size}|lws{local_ws}|rack{rack_env}"


def _push_bidir(
    links: list[FabricLink],
    a: int,
    b: int,
    domain_id: int,
    bw_bytes_per_us: float,
    lat_us: float,
    jitter_cv: float,
) -> None:
    links.append(
        FabricLink(
            id=len(links),
            src=a,
            dst=b,
            domain_id=domain_id,
            bandwidth_bytes_per_us=bw_bytes_per_us,
            base_latency_us=lat_us,
            jitter_cv=jitter_cv,
            bidirectional_factor=1.05,
        )
    )
    links.append(
        FabricLink(
            id=len(links),
            src=b,
            dst=a,
            domain_id=domain_id,
            bandwidth_bytes_per_us=bw_bytes_per_us,
            base_latency_us=lat_us,
            jitter_cv=jitter_cv,
            bidirectional_factor=1.05,
        )
    )


def detect_host_dram_bytes() -> int:
    """Measure effective host DRAM budget respecting Linux `/proc/meminfo` and container cgroups."""
    mem_candidates: list[int] = []

    proc_meminfo = pathlib.Path("/proc/meminfo")
    if proc_meminfo.is_file():
        for line in proc_meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mem_candidates.append(int(parts[1]) * 1024)
                break

    for cgroup_path in (
        pathlib.Path("/sys/fs/cgroup/memory.max"),
        pathlib.Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        if cgroup_path.is_file():
            raw = cgroup_path.read_text(encoding="utf-8", errors="ignore").strip()
            if raw.isdigit():
                val = int(raw)
                # Ignore sentinel "unlimited" values (>= 1 PiB).
                if 0 < val < (1 << 50):
                    mem_candidates.append(val)

    if mem_candidates:
        return min(mem_candidates)
    return 1024 * (1 << 30)


def discover_cluster_topology(
    *,
    world_size: int,
    gpus_per_node: int | None = None,
    gpu_hbm_bytes: int | None = None,
    host_dram_bytes: int | None = None,
    spine_oversubscription: float = 2.0,
) -> ClusterTopology:
    """Construct a physical `ClusterTopology` matching the active single- or multi-node cluster."""
    if world_size <= 0:
        raise ValueError(f"world_size must be > 0, got {world_size}.")
    if gpus_per_node is None:
        env_lws = os.environ.get("LOCAL_WORLD_SIZE")
        if env_lws is not None:
            gpus_per_node = int(env_lws)
        elif torch.cuda.is_available():
            gpus_per_node = min(world_size, torch.cuda.device_count())
        else:
            gpus_per_node = world_size
    if gpus_per_node <= 0 or world_size % gpus_per_node != 0:
        raise ValueError(
            f"world_size ({world_size}) must be a positive multiple of gpus_per_node ({gpus_per_node})."
        )
    if gpu_hbm_bytes is None:
        if torch.cuda.is_available():
            cur_idx = torch.cuda.current_device()
            total_hbm = int(torch.cuda.get_device_properties(cur_idx).total_memory)
            if is_global_unified_pool_installed():
                # Match verifier HBM capacity to the live process-global static pool slab so the
                # planner never approves a plan exceeding the pre-allocated single static slab.
                pool_stats = UnifiedMemoryPool.for_device(device=torch.device("cuda", cur_idx)).stats()
                if pool_stats.slab_bytes > 0:
                    gpu_hbm_bytes = min(total_hbm, int(pool_stats.slab_bytes))
                else:
                    gpu_hbm_bytes = int(total_hbm * 0.85)
            else:
                gpu_hbm_bytes = total_hbm
        else:
            gpu_hbm_bytes = 80 * (1 << 30)
    if host_dram_bytes is None:
        host_dram_bytes = detect_host_dram_bytes()

    num_nodes = world_size // gpus_per_node
    nodes: list[TopologyNode] = []
    links: list[FabricLink] = []
    domains: list[TopologyDomain] = []
    device_to_node: dict[int, int] = {}

    if num_nodes == 1:
        domains.append(
            TopologyDomain(
                id=0,
                name="node0_nvswitch",
                level=0,
                parent=None,
                member_devices=list(range(world_size)),
                uplink_capacity_bytes_per_us=0.0,
            )
        )
        for g in range(world_size):
            nid = len(nodes)
            nodes.append(
                TopologyNode(
                    id=nid,
                    kind="Gpu",
                    name=f"gpu{g}",
                    device_id=g,
                    mem_capacity_bytes=gpu_hbm_bytes,
                    domain_path=[0],
                    rail_id=g,
                    numa_id=g // 4,
                    max_concurrent_collectives=8,
                )
            )
            device_to_node[g] = nid
        cpu_dev = world_size
        cpu_nid = len(nodes)
        nodes.append(
            TopologyNode(
                id=cpu_nid,
                kind="HostCpu",
                name="host_cpu0",
                device_id=cpu_dev,
                mem_capacity_bytes=host_dram_bytes,
                domain_path=[0],
                numa_id=0,
                max_concurrent_collectives=1,
                cpu_compute_gflops=1500.0,
            )
        )
        device_to_node[cpu_dev] = cpu_nid

        nvsw_nid = len(nodes)
        nodes.append(
            TopologyNode(
                id=nvsw_nid,
                kind="NvSwitch",
                name="nvswitch0",
                device_id=None,
                mem_capacity_bytes=0,
                domain_path=[0],
                max_concurrent_collectives=0,
            )
        )
        pcie_nid = len(nodes)
        nodes.append(
            TopologyNode(
                id=pcie_nid,
                kind="PcieRootComplex",
                name="pcie_root0",
                device_id=None,
                mem_capacity_bytes=0,
                domain_path=[0],
                numa_id=0,
                max_concurrent_collectives=0,
            )
        )
        for g in range(world_size):
            _push_bidir(links, g, nvsw_nid, 0, 450_000.0, 2.0, 0.03)
            _push_bidir(links, g, pcie_nid, 0, 50_000.0, 6.0, 0.05)
        _push_bidir(links, pcie_nid, cpu_nid, 0, 120_000.0, 2.0, 0.04)
        return ClusterTopology(
            nodes=nodes,
            links=links,
            domains=domains,
            device_to_node=device_to_node,
        )

    # Multi-node rail-optimized Fat-Tree with oversubscribed Spine uplinks.
    nic_bw = 50_000.0
    spine_bw = (num_nodes * nic_bw) / max(1.0, spine_oversubscription)
    domains.append(
        TopologyDomain(
            id=0,
            name="cluster_spine",
            level=0,
            parent=None,
            member_devices=list(range(world_size)),
            uplink_capacity_bytes_per_us=0.0,
        )
    )
    for n in range(num_nodes):
        start = n * gpus_per_node
        domains.append(
            TopologyDomain(
                id=1 + n,
                name=f"node{n}",
                level=1,
                parent=0,
                member_devices=list(range(start, start + gpus_per_node)),
                uplink_capacity_bytes_per_us=gpus_per_node * nic_bw,
            )
        )
    spine_nid = len(nodes)
    nodes.append(
        TopologyNode(
            id=spine_nid,
            kind="SpineSwitch",
            name="spine0",
            device_id=None,
            mem_capacity_bytes=0,
            domain_path=[0],
            max_concurrent_collectives=0,
        )
    )
    leaf_nids: list[int] = []
    for r in range(gpus_per_node):
        lid = len(nodes)
        nodes.append(
            TopologyNode(
                id=lid,
                kind="LeafSwitch",
                name=f"leaf_rail{r}",
                device_id=None,
                mem_capacity_bytes=0,
                domain_path=[0],
                rail_id=r,
                max_concurrent_collectives=0,
            )
        )
        _push_bidir(links, lid, spine_nid, 0, spine_bw, 4.0, 0.08)
        leaf_nids.append(lid)

    for n in range(num_nodes):
        dom_id = 1 + n
        nvsw_nid = len(nodes)
        nodes.append(
            TopologyNode(
                id=nvsw_nid,
                kind="NvSwitch",
                name=f"node{n}_nvswitch",
                device_id=None,
                mem_capacity_bytes=0,
                domain_path=[0, dom_id],
                max_concurrent_collectives=0,
            )
        )
        pcie_nid = len(nodes)
        nodes.append(
            TopologyNode(
                id=pcie_nid,
                kind="PcieRootComplex",
                name=f"node{n}_pcie_root",
                device_id=None,
                mem_capacity_bytes=0,
                domain_path=[0, dom_id],
                numa_id=0,
                max_concurrent_collectives=0,
            )
        )
        cpu_dev = world_size + n
        cpu_nid = len(nodes)
        nodes.append(
            TopologyNode(
                id=cpu_nid,
                kind="HostCpu",
                name=f"node{n}_cpu",
                device_id=cpu_dev,
                mem_capacity_bytes=host_dram_bytes,
                domain_path=[0, dom_id],
                numa_id=0,
                max_concurrent_collectives=1,
                cpu_compute_gflops=1500.0,
            )
        )
        device_to_node[cpu_dev] = cpu_nid
        _push_bidir(links, pcie_nid, cpu_nid, dom_id, 120_000.0, 2.0, 0.04)

        for r in range(gpus_per_node):
            dev_id = n * gpus_per_node + r
            gpu_nid = len(nodes)
            nodes.append(
                TopologyNode(
                    id=gpu_nid,
                    kind="Gpu",
                    name=f"node{n}_gpu{r}",
                    device_id=dev_id,
                    mem_capacity_bytes=gpu_hbm_bytes,
                    domain_path=[0, dom_id],
                    rail_id=r,
                    numa_id=r // 4,
                    max_concurrent_collectives=8,
                )
            )
            device_to_node[dev_id] = gpu_nid

            nic_nid = len(nodes)
            nodes.append(
                TopologyNode(
                    id=nic_nid,
                    kind="Nic",
                    name=f"node{n}_nic{r}",
                    device_id=None,
                    mem_capacity_bytes=0,
                    domain_path=[0, dom_id],
                    rail_id=r,
                    numa_id=r // 4,
                    max_concurrent_collectives=0,
                )
            )
            _push_bidir(links, gpu_nid, nvsw_nid, dom_id, 450_000.0, 2.0, 0.03)
            _push_bidir(links, gpu_nid, pcie_nid, dom_id, 50_000.0, 6.0, 0.05)
            _push_bidir(links, gpu_nid, nic_nid, dom_id, nic_bw, 3.0, 0.05)
            _push_bidir(links, nic_nid, leaf_nids[r], 0, nic_bw, 5.0, 0.07)

    return ClusterTopology(
        nodes=nodes,
        links=links,
        domains=domains,
        device_to_node=device_to_node,
    )
