# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dynamic DescriptorPool-backed Protobuf codec for ExecutionPlan cross-language transport.

Purpose and Design Rationale
----------------------------
Loads the compiled ``FileDescriptorSet`` binary blob directly from Rust's
``_execution_plan_core.proto_descriptor_bytes()`` into ``google.protobuf.descriptor_pool.DescriptorPool``
and materializes native ``google.protobuf`` message classes via
``google.protobuf.message_factory.GetMessageClass``. This guarantees a single source of
truth (``execution_plan.proto``) with zero checked-in ``_pb2.py`` files and zero schema
drift between Rust and Python.

All enum conversions use explicit bidirectional lookup tables matching the canonical
Rust IR variant names and ``ir.py`` dataclasses, failing loudly with ``ValueError`` on
any unknown enum or malformed wire variant.

Public API Overview
-------------------
- ``ProtoCodec``: Typed binary encoder/decoder backed by the compiled ``DescriptorPool``.
  - ``encode_task_graph(graph)`` / ``decode_task_graph(payload)``
  - ``encode_topology(topology)`` / ``decode_topology(payload)``
  - ``encode_oracle(oracle)`` / ``decode_oracle(payload)``
  - ``encode_plan(plan)`` / ``decode_plan(payload)``
  - ``encode_search_options(options, ...)``
  - ``encode_compiled_plan(compiled_plan)``
  - ``decode_optimization_result(payload)``
  - ``decode_tier1_outcome(payload)``
  - ``decode_missing_probes(payload)``
  - ``encode_calibration_samples(samples)``
  - ``decode_calibration_response(payload)``
- ``load_proto_codec()``: Factory returning a cached ``ProtoCodec`` bound to ``load_rust_core()``.

Example
-------
>>> from torchtitan.distributed.execution_plan.schema.codec import load_proto_codec
>>> codec = load_proto_codec()  # doctest: +SKIP
"""

from typing import Any

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from torchtitan.distributed.execution_plan.config import SearchConfig
from torchtitan.distributed.execution_plan.ir import (
    ArchetypeSpec,
    BlockParallelSpec,
    ClusterTopology,
    CoRunSlowdownRecord,
    CudaGraphSegment,
    EdgeLayoutSpec,
    EmpiricalDistribution,
    ExecUnit,
    FabricLink,
    JointStepSnapshot,
    OracleTable,
    PlanState,
    PrecisionSpec,
    ProbeRecord,
    ScheduleSpec,
    StateResidency,
    StateSpec,
    TaskGraph,
    TopologyDomain,
    TopologyNode,
    UnitBinding,
    ValueSpec,
    WaveTemplate,
    load_rust_core,
)

_PACKAGE = "execution_plan.v3"

_EXEC_UNIT_KIND_TO_PB: dict[str, int] = {
    "Forward": 0,
    "BackwardInput": 1,
    "BackwardWeight": 2,
    "BackwardCombined": 3,
    "Glue": 4,
    "Reduce": 5,
    "OptimizerStep": 6,
}
_PB_TO_EXEC_UNIT_KIND: dict[int, str] = {v: k for k, v in _EXEC_UNIT_KIND_TO_PB.items()}

_VALUE_KIND_TO_PB: dict[str, int] = {
    "Transient": 0,
    "AutogradCtx": 1,
    "AuxInput": 2,
    "Grad": 3,
    "PersistentState": 4,
}
_PB_TO_VALUE_KIND: dict[int, str] = {v: k for k, v in _VALUE_KIND_TO_PB.items()}

_NUMERIC_EQUIV_TO_PB: dict[str, int] = {
    "StrictLossless": 0,
    "ReassocEquiv": 1,
    "ExplicitLowPrecision": 2,
}
_PB_TO_NUMERIC_EQUIV: dict[int, str] = {v: k for k, v in _NUMERIC_EQUIV_TO_PB.items()}

_TOPO_NODE_KIND_TO_PB: dict[str, int] = {
    "Gpu": 0,
    "HostCpu": 1,
    "NvSwitch": 2,
    "PcieSwitch": 3,
    "PcieRootComplex": 4,
    "CpuInterconnect": 5,
    "Nic": 6,
    "LeafSwitch": 7,
    "SpineSwitch": 8,
    "TorusRouter": 9,
}
_PB_TO_TOPO_NODE_KIND: dict[int, str] = {v: k for k, v in _TOPO_NODE_KIND_TO_PB.items()}

_COLLECTIVE_ALG_TO_PB: dict[str, int] = {
    "Auto": 0,
    "Ring": 1,
    "Tree": 2,
    "Hierarchical": 3,
    "Nvls": 4,
    "TwoDimHierAllToAll": 5,
    "DirectP2p": 6,
}
_PB_TO_COLLECTIVE_ALG: dict[int, str] = {v: k for k, v in _COLLECTIVE_ALG_TO_PB.items()}

_COMPILE_MODE_TO_PB: dict[str, int] = {
    "AotInductorCudaGraph": 0,
    "AotInductorEager": 1,
    "FusedKernelVariant": 2,
    "ExplicitPythonOp": 3,
}
_PB_TO_COMPILE_MODE: dict[int, str] = {v: k for k, v in _COMPILE_MODE_TO_PB.items()}

_DATA_LAYOUT_TO_PB: dict[str, int] = {
    "Replicated": 0,
    "ShardSeq": 1,
    "ShardHidden": 2,
    "EpRouted": 3,
    "ShardBatch": 4,
}
_PB_TO_DATA_LAYOUT: dict[int, str] = {v: k for k, v in _DATA_LAYOUT_TO_PB.items()}

_SLACK_POLICY_TO_PB: dict[str, int] = {
    "InFlightLookaheadGuard": 0,
    "WorkConserving": 1,
    "ReadyCriticalGuard": 2,
}
_PB_TO_SLACK_POLICY: dict[int, str] = {v: k for k, v in _SLACK_POLICY_TO_PB.items()}

_POOL_REGION_TO_PB: dict[str, int] = {
    "LowPersistent": 0,
    "HighLongLivedActivation": 1,
    "ScopedDynamicHole": 2,
}
_PB_TO_POOL_REGION: dict[int, str] = {v: k for k, v in _POOL_REGION_TO_PB.items()}

_ENGINE_KIND_TO_PB: dict[str, int] = {
    "Compute": 0,
    "P2pForwardChannel": 1,
    "P2pBackwardChannel": 2,
    "Collective": 3,
    "HostD2h": 4,
    "HostH2d": 5,
    "CpuCompute": 6,
}
_PB_TO_ENGINE_KIND: dict[int, str] = {v: k for k, v in _ENGINE_KIND_TO_PB.items()}

_COMM_KIND_TO_PB: dict[str, int] = {
    "P2pSendRecv": 0,
    "AllGather": 1,
    "ReduceScatter": 2,
    "AllReduce": 3,
    "AllToAll": 4,
    "Redistribute": 5,
    "HostD2h": 6,
    "HostH2d": 7,
    "PeerOffloadSend": 8,
    "PeerOffloadReload": 9,
}
_PB_TO_COMM_KIND: dict[int, str] = {v: k for k, v in _COMM_KIND_TO_PB.items()}

_BOTTLENECK_KIND_TO_PB: dict[str, int] = {
    "ComputeImbalance": 0,
    "LinkCongestion": 1,
    "CommunicationExposed": 2,
    "MemoryExceeded": 3,
    "BubbleStraggler": 4,
}
_PB_TO_BOTTLENECK_KIND: dict[int, str] = {v: k for k, v in _BOTTLENECK_KIND_TO_PB.items()}

_OFFSET_BUCKET_TO_PB: dict[str, int] = {
    "Phase0": 0,
    "Phase25": 1,
    "Phase50": 2,
    "Phase75": 3,
}
_PB_TO_OFFSET_BUCKET: dict[int, str] = {v: k for k, v in _OFFSET_BUCKET_TO_PB.items()}

_TRANSFER_DIR_TO_PB: dict[str, int] = {
    "HostD2h": 0,
    "HostH2d": 1,
    "PeerP2p": 2,
}
_PB_TO_TRANSFER_DIR: dict[int, str] = {v: k for k, v in _TRANSFER_DIR_TO_PB.items()}

_PROBE_STATUS_TO_PB: dict[str, int] = {
    "Ok": 0,
    "Oom": 1,
    "Unsupported": 2,
}
_PB_TO_PROBE_STATUS: dict[int, str] = {v: k for k, v in _PROBE_STATUS_TO_PB.items()}


def _lookup(table: dict[Any, Any], key: Any, label: str) -> Any:
    if key not in table:
        raise ValueError(f"Unknown {label} value: {key!r}.")
    return table[key]


class ProtoCodec:
    """Dynamic Protobuf codec backed by the compiled Rust `FileDescriptorSet`."""

    def __init__(self, descriptor_bytes: bytes) -> None:
        if not descriptor_bytes:
            raise ValueError("descriptor_bytes must be non-empty.")
        fds = descriptor_pb2.FileDescriptorSet()
        fds.ParseFromString(descriptor_bytes)
        self._pool = descriptor_pool.DescriptorPool()
        for file_proto in fds.file:
            self._pool.Add(file_proto)
        self._classes: dict[str, Any] = {}

    def message_class(self, short_name: str) -> Any:
        """Return the dynamically constructed `google.protobuf.message.Message` class."""
        if short_name not in self._classes:
            full_name = f"{_PACKAGE}.{short_name}"
            desc = self._pool.FindMessageTypeByName(full_name)
            self._classes[short_name] = message_factory.GetMessageClass(desc)
        return self._classes[short_name]

    # ------------------------------------------------------------------
    # PrecisionSpec & WaveTemplate helpers
    # ------------------------------------------------------------------

    def _fill_precision(self, msg: Any, spec: PrecisionSpec | dict[str, Any]) -> None:
        if isinstance(spec, PrecisionSpec):
            msg.dtype_name = spec.dtype_name
            msg.element_bytes = int(spec.element_bytes)
            msg.is_user_opt_in_low_precision = bool(spec.is_user_opt_in_low_precision)
        else:
            msg.dtype_name = str(spec["dtype_name"])
            msg.element_bytes = int(spec["element_bytes"])
            msg.is_user_opt_in_low_precision = bool(
                spec.get("is_user_opt_in_low_precision", False)
            )

    def _decode_precision(self, msg: Any) -> PrecisionSpec:
        return PrecisionSpec(
            dtype_name=str(msg.dtype_name),
            element_bytes=int(msg.element_bytes),
            is_user_opt_in_low_precision=bool(msg.is_user_opt_in_low_precision),
        )

    def _fill_parallel(self, msg: Any, spec: BlockParallelSpec | dict[str, Any]) -> None:
        if isinstance(spec, BlockParallelSpec):
            msg.dp_shard = int(spec.dp_shard)
            msg.dp_replicate = int(spec.dp_replicate)
            msg.tp = int(spec.tp)
            msg.sp = int(spec.sp)
            msg.cp = int(spec.cp)
            msg.ep = int(spec.ep)
        else:
            msg.dp_shard = int(spec.get("dp_shard", 1))
            msg.dp_replicate = int(spec.get("dp_replicate", 1))
            msg.tp = int(spec.get("tp", 1))
            msg.sp = int(spec.get("sp", 1))
            msg.cp = int(spec.get("cp", 1))
            msg.ep = int(spec.get("ep", 1))

    def _decode_parallel_dict(self, msg: Any) -> dict[str, int]:
        return {
            "dp_shard": int(msg.dp_shard),
            "dp_replicate": int(msg.dp_replicate),
            "tp": int(msg.tp),
            "sp": int(msg.sp),
            "cp": int(msg.cp),
            "ep": int(msg.ep),
        }

    # ------------------------------------------------------------------
    # TaskGraph
    # ------------------------------------------------------------------

    def encode_task_graph(self, graph: TaskGraph) -> bytes:
        """Encode a Python `TaskGraph` dataclass into Protobuf binary wire bytes."""
        msg = self.message_class("TaskGraph")()
        for u in graph.units:
            pb_u = msg.units.add()
            pb_u.id = int(u.id)
            pb_u.archetype_id = int(u.archetype_id)
            pb_u.fqn = str(u.fqn)
            pb_u.kind = _lookup(_EXEC_UNIT_KIND_TO_PB, u.kind, "ExecUnitKind")
            pb_u.layer_id = int(u.layer_id)
            pb_u.loop_iter = int(u.loop_iter)
            if u.state_id is not None:
                pb_u.state_id = int(u.state_id)
            if u.paired_forward is not None:
                pb_u.paired_forward = int(u.paired_forward)
            pb_u.inputs.extend(int(x) for x in u.inputs)
            pb_u.outputs.extend(int(x) for x in u.outputs)
            pb_u.allow_cpu = bool(u.allow_cpu)
            pb_u.can_split_bw = bool(u.can_split_bw)
            self._fill_precision(pb_u.precision, u.precision)
            pb_u.non_exportable = bool(u.non_exportable)

        for v in graph.values:
            pb_v = msg.values.add()
            pb_v.id = int(v.id)
            pb_v.name = str(v.name)
            pb_v.kind = _lookup(_VALUE_KIND_TO_PB, v.kind, "ValueKind")
            if v.producer is not None:
                pb_v.producer = int(v.producer)
            pb_v.consumers.extend(int(x) for x in v.consumers)
            pb_v.shape.extend(int(x) for x in v.shape)
            pb_v.dtype_bytes = int(v.dtype_bytes)
            pb_v.nbytes = int(v.nbytes)
            pb_v.is_dynamic_shape = bool(v.is_dynamic_shape)
            self._fill_precision(pb_v.precision, v.precision)

        for s in graph.states:
            pb_s = msg.states.add()
            pb_s.id = int(s.id)
            pb_s.name = str(s.name)
            pb_s.param_bytes = int(s.param_bytes)
            pb_s.grad_bytes = int(s.grad_bytes)
            pb_s.opt_bytes = int(s.opt_bytes)
            pb_s.optimizer_kind = str(s.optimizer_kind)
            pb_s.can_shard = bool(s.can_shard)
            pb_s.can_offload_cpu = bool(s.can_offload_cpu)
            pb_s.tied_unit_ids.extend(int(x) for x in s.tied_unit_ids)
            pb_s.expert_param_bytes = int(s.expert_param_bytes)

        for a in graph.archetypes:
            pb_a = msg.archetypes.add()
            pb_a.id = int(a.id)
            pb_a.name = str(a.name)
            pb_a.is_moe = bool(a.is_moe)
            pb_a.num_experts = int(a.num_experts)
            pb_a.top_k = int(a.top_k)
            pb_a.remat_modes.extend(str(m) for m in a.remat_modes)
            self._fill_precision(pb_a.precision, a.precision)

        msg.wave.num_microbatches = int(graph.wave.num_microbatches)
        msg.wave.explicit_per_mb_limit = int(graph.wave.explicit_per_mb_limit)
        msg.wave.warmup_microbatches = int(graph.wave.warmup_microbatches)
        msg.wave.steady_period = int(graph.wave.steady_period)
        msg.wave.cooldown_microbatches = int(graph.wave.cooldown_microbatches)
        msg.shape_bucket_key = str(graph.shape_bucket_key)
        msg.numeric_equiv = _lookup(
            _NUMERIC_EQUIV_TO_PB, graph.numeric_equiv, "NumericEquivLevel"
        )
        return msg.SerializeToString()

    def decode_task_graph(self, payload: bytes) -> TaskGraph:
        """Decode Protobuf binary wire bytes into a Python `TaskGraph` dataclass."""
        msg = self.message_class("TaskGraph")()
        msg.ParseFromString(payload)

        units = [
            ExecUnit(
                id=int(u.id),
                archetype_id=int(u.archetype_id),
                fqn=str(u.fqn),
                kind=_lookup(_PB_TO_EXEC_UNIT_KIND, u.kind, "ExecUnitKind"),
                layer_id=int(u.layer_id),
                loop_iter=int(u.loop_iter),
                state_id=int(u.state_id) if u.HasField("state_id") else None,
                paired_forward=int(u.paired_forward)
                if u.HasField("paired_forward")
                else None,
                inputs=[int(x) for x in u.inputs],
                outputs=[int(x) for x in u.outputs],
                allow_cpu=bool(u.allow_cpu),
                can_split_bw=bool(u.can_split_bw),
                precision=self._decode_precision(u.precision),
                non_exportable=bool(u.non_exportable),
            )
            for u in msg.units
        ]
        values = [
            ValueSpec(
                id=int(v.id),
                name=str(v.name),
                kind=_lookup(_PB_TO_VALUE_KIND, v.kind, "ValueKind"),
                producer=int(v.producer) if v.HasField("producer") else None,
                consumers=[int(x) for x in v.consumers],
                shape=[int(x) for x in v.shape],
                dtype_bytes=int(v.dtype_bytes),
                nbytes=int(v.nbytes),
                is_dynamic_shape=bool(v.is_dynamic_shape),
                precision=self._decode_precision(v.precision),
            )
            for v in msg.values
        ]
        states = [
            StateSpec(
                id=int(s.id),
                name=str(s.name),
                param_bytes=int(s.param_bytes),
                grad_bytes=int(s.grad_bytes),
                opt_bytes=int(s.opt_bytes),
                optimizer_kind=str(s.optimizer_kind),
                can_shard=bool(s.can_shard),
                can_offload_cpu=bool(s.can_offload_cpu),
                tied_unit_ids=[int(x) for x in s.tied_unit_ids],
                expert_param_bytes=int(s.expert_param_bytes),
            )
            for s in msg.states
        ]
        archetypes = [
            ArchetypeSpec(
                id=int(a.id),
                name=str(a.name),
                is_moe=bool(a.is_moe),
                num_experts=int(a.num_experts),
                top_k=int(a.top_k),
                remat_modes=[str(m) for m in a.remat_modes],
                precision=self._decode_precision(a.precision),
            )
            for a in msg.archetypes
        ]
        wave = WaveTemplate(
            num_microbatches=int(msg.wave.num_microbatches),
            explicit_per_mb_limit=int(msg.wave.explicit_per_mb_limit),
            warmup_microbatches=int(msg.wave.warmup_microbatches),
            steady_period=int(msg.wave.steady_period),
            cooldown_microbatches=int(msg.wave.cooldown_microbatches),
        )
        return TaskGraph(
            units=units,
            values=values,
            states=states,
            archetypes=archetypes,
            wave=wave,
            shape_bucket_key=str(msg.shape_bucket_key),
            numeric_equiv=_lookup(
                _PB_TO_NUMERIC_EQUIV, msg.numeric_equiv, "NumericEquivLevel"
            ),
        )

    # ------------------------------------------------------------------
    # ClusterTopology
    # ------------------------------------------------------------------

    def encode_topology(self, topology: ClusterTopology) -> bytes:
        """Encode a Python `ClusterTopology` dataclass into Protobuf binary wire bytes."""
        msg = self.message_class("ClusterTopology")()
        for n in topology.nodes:
            pb_n = msg.nodes.add()
            pb_n.id = int(n.id)
            pb_n.kind = _lookup(_TOPO_NODE_KIND_TO_PB, n.kind, "TopologyNodeKind")
            pb_n.name = str(n.name)
            if n.device_id is not None:
                pb_n.device_id = int(n.device_id)
            pb_n.mem_capacity_bytes = int(n.mem_capacity_bytes)
            pb_n.domain_path.extend(int(d) for d in n.domain_path)
            if n.rail_id is not None:
                pb_n.rail_id = int(n.rail_id)
            if n.numa_id is not None:
                pb_n.numa_id = int(n.numa_id)
            pb_n.max_concurrent_collectives = int(n.max_concurrent_collectives)
            pb_n.cpu_compute_gflops = float(n.cpu_compute_gflops)

        for link in topology.links:
            pb_l = msg.links.add()
            pb_l.id = int(link.id)
            pb_l.src = int(link.src)
            pb_l.dst = int(link.dst)
            pb_l.domain_id = int(link.domain_id)
            pb_l.bandwidth_bytes_per_us = float(link.bandwidth_bytes_per_us)
            pb_l.base_latency_us = float(link.base_latency_us)
            pb_l.jitter_cv = float(link.jitter_cv)
            pb_l.bidirectional_factor = float(link.bidirectional_factor)

        for dom in topology.domains:
            pb_d = msg.domains.add()
            pb_d.id = int(dom.id)
            pb_d.name = str(dom.name)
            pb_d.level = int(dom.level)
            if dom.parent is not None:
                pb_d.parent = int(dom.parent)
            pb_d.member_devices.extend(int(dev) for dev in dom.member_devices)
            pb_d.uplink_capacity_bytes_per_us = float(dom.uplink_capacity_bytes_per_us)

        for dev_id, node_id in topology.device_to_node.items():
            msg.device_to_node[int(dev_id)] = int(node_id)

        return msg.SerializeToString()

    def decode_topology(self, payload: bytes) -> ClusterTopology:
        """Decode Protobuf binary wire bytes into a Python `ClusterTopology` dataclass."""
        msg = self.message_class("ClusterTopology")()
        msg.ParseFromString(payload)

        nodes = [
            TopologyNode(
                id=int(n.id),
                kind=_lookup(_PB_TO_TOPO_NODE_KIND, n.kind, "TopologyNodeKind"),
                name=str(n.name),
                device_id=int(n.device_id) if n.HasField("device_id") else None,
                mem_capacity_bytes=int(n.mem_capacity_bytes),
                domain_path=[int(d) for d in n.domain_path],
                rail_id=int(n.rail_id) if n.HasField("rail_id") else None,
                numa_id=int(n.numa_id) if n.HasField("numa_id") else None,
                max_concurrent_collectives=int(n.max_concurrent_collectives),
                cpu_compute_gflops=float(n.cpu_compute_gflops),
            )
            for n in msg.nodes
        ]
        links = [
            FabricLink(
                id=int(link.id),
                src=int(link.src),
                dst=int(link.dst),
                domain_id=int(link.domain_id),
                bandwidth_bytes_per_us=float(link.bandwidth_bytes_per_us),
                base_latency_us=float(link.base_latency_us),
                jitter_cv=float(link.jitter_cv),
                bidirectional_factor=float(link.bidirectional_factor),
            )
            for link in msg.links
        ]
        domains = [
            TopologyDomain(
                id=int(dom.id),
                name=str(dom.name),
                level=int(dom.level),
                parent=int(dom.parent) if dom.HasField("parent") else None,
                member_devices=[int(dev) for dev in dom.member_devices],
                uplink_capacity_bytes_per_us=float(dom.uplink_capacity_bytes_per_us),
            )
            for dom in msg.domains
        ]
        device_to_node = {int(k): int(v) for k, v in msg.device_to_node.items()}
        return ClusterTopology(
            nodes=nodes,
            links=links,
            domains=domains,
            device_to_node=device_to_node,
        )

    # ------------------------------------------------------------------
    # ProbeKey & OracleTable
    # ------------------------------------------------------------------

    def _fill_probe_key(self, msg: Any, key: dict[str, Any]) -> None:
        if "BlockExec" in key:
            d = key["BlockExec"]
            b = msg.block_exec
            b.archetype_id = int(d["archetype_id"])
            b.kind = _lookup(_EXEC_UNIT_KIND_TO_PB, d["kind"], "ExecUnitKind")
            self._fill_parallel(b.parallel, d["parallel"])
            b.remat_mode = str(d["remat_mode"])
            b.compile_mode = _lookup(
                _COMPILE_MODE_TO_PB, d["compile_mode"], "BlockCompileMode"
            )
            self._fill_precision(b.precision, d["precision"])
        elif "CommTransfer" in key:
            d = key["CommTransfer"]
            c = msg.comm_transfer
            c.comm_kind = _lookup(_COMM_KIND_TO_PB, d["comm_kind"], "CommKind")
            c.alg = _lookup(_COLLECTIVE_ALG_TO_PB, d["alg"], "CollectiveAlgorithm")
            c.domain_id = int(d["domain_id"])
            c.group_size = int(d["group_size"])
            c.nbytes_bucket = int(d["nbytes_bucket"])
        elif "BoundaryRedist" in key:
            d = key["BoundaryRedist"]
            r = msg.boundary_redist
            r.src_layout = _lookup(_DATA_LAYOUT_TO_PB, d["src_layout"], "DataLayout")
            r.dst_layout = _lookup(_DATA_LAYOUT_TO_PB, d["dst_layout"], "DataLayout")
            r.domain_id = int(d["domain_id"])
            r.group_size = int(d["group_size"])
            r.nbytes_bucket = int(d["nbytes_bucket"])
        elif "MemoryTransfer" in key:
            d = key["MemoryTransfer"]
            m = msg.memory_transfer
            m.direction = _lookup(
                _TRANSFER_DIR_TO_PB, d["direction"], "TransferDirection"
            )
            m.domain_id = int(d["domain_id"])
            m.nbytes_bucket = int(d["nbytes_bucket"])
            m.concurrent_compute = bool(d["concurrent_compute"])
        elif "CoRunInterference" in key:
            d = key["CoRunInterference"]
            c = msg.co_run_interference
            c.archetype_id = int(d["archetype_id"])
            c.comm_kind = _lookup(_COMM_KIND_TO_PB, d["comm_kind"], "CommKind")
            c.domain_id = int(d["domain_id"])
            c.offset_bucket = _lookup(
                _OFFSET_BUCKET_TO_PB, d["offset_bucket"], "OffsetBucket"
            )
        elif "FullPlan" in key:
            d = key["FullPlan"]
            msg.full_plan.plan_fingerprint = str(d["plan_fingerprint"])
        else:
            raise ValueError(f"Unknown ProbeKey variant: {key!r}.")

    def _decode_probe_key(self, msg: Any) -> dict[str, Any]:
        variant = msg.WhichOneof("variant")
        if variant == "block_exec":
            b = msg.block_exec
            return {
                "BlockExec": {
                    "archetype_id": int(b.archetype_id),
                    "kind": _lookup(_PB_TO_EXEC_UNIT_KIND, b.kind, "ExecUnitKind"),
                    "parallel": self._decode_parallel_dict(b.parallel),
                    "remat_mode": str(b.remat_mode),
                    "compile_mode": _lookup(
                        _PB_TO_COMPILE_MODE, b.compile_mode, "BlockCompileMode"
                    ),
                    "precision": {
                        "dtype_name": str(b.precision.dtype_name),
                        "element_bytes": int(b.precision.element_bytes),
                        "is_user_opt_in_low_precision": bool(
                            b.precision.is_user_opt_in_low_precision
                        ),
                    },
                }
            }
        if variant == "comm_transfer":
            c = msg.comm_transfer
            return {
                "CommTransfer": {
                    "comm_kind": _lookup(_PB_TO_COMM_KIND, c.comm_kind, "CommKind"),
                    "alg": _lookup(
                        _PB_TO_COLLECTIVE_ALG, c.alg, "CollectiveAlgorithm"
                    ),
                    "domain_id": int(c.domain_id),
                    "group_size": int(c.group_size),
                    "nbytes_bucket": int(c.nbytes_bucket),
                }
            }
        if variant == "boundary_redist":
            r = msg.boundary_redist
            return {
                "BoundaryRedist": {
                    "src_layout": _lookup(
                        _PB_TO_DATA_LAYOUT, r.src_layout, "DataLayout"
                    ),
                    "dst_layout": _lookup(
                        _PB_TO_DATA_LAYOUT, r.dst_layout, "DataLayout"
                    ),
                    "domain_id": int(r.domain_id),
                    "group_size": int(r.group_size),
                    "nbytes_bucket": int(r.nbytes_bucket),
                }
            }
        if variant == "memory_transfer":
            m = msg.memory_transfer
            return {
                "MemoryTransfer": {
                    "direction": _lookup(
                        _PB_TO_TRANSFER_DIR, m.direction, "TransferDirection"
                    ),
                    "domain_id": int(m.domain_id),
                    "nbytes_bucket": int(m.nbytes_bucket),
                    "concurrent_compute": bool(m.concurrent_compute),
                }
            }
        if variant == "co_run_interference":
            c = msg.co_run_interference
            return {
                "CoRunInterference": {
                    "archetype_id": int(c.archetype_id),
                    "comm_kind": _lookup(_PB_TO_COMM_KIND, c.comm_kind, "CommKind"),
                    "domain_id": int(c.domain_id),
                    "offset_bucket": _lookup(
                        _PB_TO_OFFSET_BUCKET, c.offset_bucket, "OffsetBucket"
                    ),
                }
            }
        if variant == "full_plan":
            return {"FullPlan": {"plan_fingerprint": str(msg.full_plan.plan_fingerprint)}}
        raise ValueError(f"ProbeKey missing oneof variant: {variant!r}.")

    def _fill_oracle_msg(self, msg: Any, oracle: OracleTable) -> None:
        for rec in oracle.records:
            pb_r = msg.records.add()
            self._fill_probe_key(pb_r.key, rec.key)
            pb_r.latency.samples_us.extend(float(x) for x in rec.latency.samples_us)
            pb_r.latency.mean_us = float(rec.latency.mean_us)
            pb_r.latency.std_us = float(rec.latency.std_us)
            pb_r.latency.p50_us = float(rec.latency.p50_us)
            pb_r.latency.p95_us = float(rec.latency.p95_us)
            pb_r.latency.cvar95_us = float(rec.latency.cvar95_us)
            pb_r.peak_mem_delta_bytes = int(rec.peak_mem_delta_bytes)
            pb_r.steady_mem_delta_bytes = int(rec.steady_mem_delta_bytes)
            pb_r.status = _lookup(_PROBE_STATUS_TO_PB, rec.status, "ProbeStatus")

        for snap in oracle.joint_snapshots:
            pb_s = msg.joint_snapshots.add()
            pb_s.step_index = int(snap.step_index)
            pb_s.step_residual_ratio = float(snap.step_residual_ratio)
            for layer_id, ratio in snap.moe_layer_skew_ratios.items():
                pb_s.moe_layer_skew_ratios[int(layer_id)] = float(ratio)

        for ov in oracle.overlap_slowdowns:
            pb_o = msg.overlap_slowdowns.add()
            self._fill_probe_key(pb_o.key, ov.key)
            pb_o.compute_slowdown = float(ov.compute_slowdown)
            pb_o.comm_slowdown = float(ov.comm_slowdown)

    def _decode_oracle_msg(self, msg: Any) -> OracleTable:
        records = [
            ProbeRecord(
                key=self._decode_probe_key(r.key),
                latency=EmpiricalDistribution(
                    samples_us=[float(x) for x in r.latency.samples_us],
                    mean_us=float(r.latency.mean_us),
                    std_us=float(r.latency.std_us),
                    p50_us=float(r.latency.p50_us),
                    p95_us=float(r.latency.p95_us),
                    cvar95_us=float(r.latency.cvar95_us),
                ),
                peak_mem_delta_bytes=int(r.peak_mem_delta_bytes),
                steady_mem_delta_bytes=int(r.steady_mem_delta_bytes),
                status=_lookup(_PB_TO_PROBE_STATUS, r.status, "ProbeStatus"),
            )
            for r in msg.records
        ]
        snapshots = [
            JointStepSnapshot(
                step_index=int(s.step_index),
                step_residual_ratio=float(s.step_residual_ratio),
                moe_layer_skew_ratios={
                    int(k): float(v) for k, v in s.moe_layer_skew_ratios.items()
                },
            )
            for s in msg.joint_snapshots
        ]
        slowdowns = [
            CoRunSlowdownRecord(
                key=self._decode_probe_key(o.key),
                compute_slowdown=float(o.compute_slowdown),
                comm_slowdown=float(o.comm_slowdown),
            )
            for o in msg.overlap_slowdowns
        ]
        return OracleTable(
            records=records,
            joint_snapshots=snapshots,
            overlap_slowdowns=slowdowns,
        )

    def encode_oracle(self, oracle: OracleTable) -> bytes:
        """Encode a Python `OracleTable` dataclass into Protobuf binary wire bytes."""
        msg = self.message_class("OracleTable")()
        self._fill_oracle_msg(msg, oracle)
        return msg.SerializeToString()

    def decode_oracle(self, payload: bytes) -> OracleTable:
        """Decode Protobuf binary wire bytes into a Python `OracleTable` dataclass."""
        msg = self.message_class("OracleTable")()
        msg.ParseFromString(payload)
        return self._decode_oracle_msg(msg)

    # ------------------------------------------------------------------
    # PlanState
    # ------------------------------------------------------------------

    def _fill_value_lifecycle(self, msg: Any, lifecycle: Any) -> None:
        if lifecycle == "Keep":
            msg.keep.SetInParent()
        elif lifecycle == "Recompute":
            msg.recompute.SetInParent()
        elif isinstance(lifecycle, dict):
            if "SelectiveRemat" in lifecycle:
                msg.selective_remat.mode = str(lifecycle["SelectiveRemat"]["mode"])
            elif "BubbleRemat" in lifecycle:
                msg.bubble_remat.mode = str(lifecycle["BubbleRemat"]["mode"])
            elif "HostOffload" in lifecycle:
                msg.host_offload.host_device = int(
                    lifecycle["HostOffload"]["host_device"]
                )
            elif "PeerOffload" in lifecycle:
                msg.peer_offload.peer_device = int(
                    lifecycle["PeerOffload"]["peer_device"]
                )
            else:
                raise ValueError(f"Unknown ValueLifecycle dict variant: {lifecycle!r}.")
        else:
            raise ValueError(f"Unknown ValueLifecycle value: {lifecycle!r}.")

    def _decode_value_lifecycle(self, msg: Any) -> Any:
        variant = msg.WhichOneof("variant")
        if variant == "keep":
            return "Keep"
        if variant == "recompute":
            return "Recompute"
        if variant == "selective_remat":
            return {"SelectiveRemat": {"mode": str(msg.selective_remat.mode)}}
        if variant == "bubble_remat":
            return {"BubbleRemat": {"mode": str(msg.bubble_remat.mode)}}
        if variant == "host_offload":
            return {
                "HostOffload": {"host_device": int(msg.host_offload.host_device)}
            }
        if variant == "peer_offload":
            return {
                "PeerOffload": {"peer_device": int(msg.peer_offload.peer_device)}
            }
        raise ValueError(f"ValueLifecycle missing oneof variant: {variant!r}.")

    def _fill_plan_msg(self, msg: Any, plan: PlanState | dict[str, Any]) -> None:
        if isinstance(plan, PlanState):
            msg.seed_name = str(plan.seed_name)
            for b in plan.unit_bindings:
                pb_b = msg.unit_bindings.add()
                pb_b.devices.extend(int(d) for d in b.devices)
                self._fill_parallel(pb_b.parallel, b.parallel)
                pb_b.compile_mode = _lookup(
                    _COMPILE_MODE_TO_PB, b.compile_mode, "BlockCompileMode"
                )
            for e in plan.edge_layouts:
                pb_e = msg.edge_layouts.add()
                pb_e.src_layout = _lookup(_DATA_LAYOUT_TO_PB, e.src_layout, "DataLayout")
                pb_e.dst_layout = _lookup(_DATA_LAYOUT_TO_PB, e.dst_layout, "DataLayout")
                pb_e.comm_alg = _lookup(
                    _COLLECTIVE_ALG_TO_PB, e.comm_alg, "CollectiveAlgorithm"
                )
            for r in plan.state_residencies:
                pb_r = msg.state_residencies.add()
                pb_r.state_id = int(r.state_id)
                pb_r.devices.extend(int(d) for d in r.devices)
                pb_r.shard_axes.extend(str(ax) for ax in r.shard_axes)
                pb_r.shard_group_size = int(r.shard_group_size)
                pb_r.reshard_after_forward = bool(r.reshard_after_forward)
                pb_r.cpu_offload = bool(r.cpu_offload)
                pb_r.defer_grad_sync = bool(r.defer_grad_sync)
                pb_r.prefetch_distance = int(r.prefetch_distance)
            for lc in plan.value_lifecycles:
                pb_lc = msg.value_lifecycles.add()
                self._fill_value_lifecycle(pb_lc, lc)
            sched = plan.schedule
            msg.schedule.unit_priority.extend(int(p) for p in sched.unit_priority)
            msg.schedule.mb_priority_slope = int(sched.mb_priority_slope)
            msg.schedule.max_active_microbatches = int(sched.max_active_microbatches)
            msg.schedule.defer_backward_weight = bool(sched.defer_backward_weight)
            msg.schedule.slack_insertion_policy = _lookup(
                _SLACK_POLICY_TO_PB,
                sched.slack_insertion_policy,
                "SlackInsertionPolicy",
            )
            msg.schedule.staggered_optimizer = bool(sched.staggered_optimizer)
            for seg in sched.cuda_graph_segments:
                pb_seg = msg.schedule.cuda_graph_segments.add()
                pb_seg.segment_id = int(seg.segment_id)
                pb_seg.device = int(seg.device)
                pb_seg.start_op_idx = int(seg.start_op_idx)
                pb_seg.end_op_idx = int(seg.end_op_idx)
        else:
            msg.seed_name = str(plan["seed_name"])
            for b in plan["unit_bindings"]:
                pb_b = msg.unit_bindings.add()
                pb_b.devices.extend(int(d) for d in b["devices"])
                self._fill_parallel(pb_b.parallel, b["parallel"])
                pb_b.compile_mode = _lookup(
                    _COMPILE_MODE_TO_PB, b["compile_mode"], "BlockCompileMode"
                )
            for e in plan["edge_layouts"]:
                pb_e = msg.edge_layouts.add()
                pb_e.src_layout = _lookup(
                    _DATA_LAYOUT_TO_PB, e["src_layout"], "DataLayout"
                )
                pb_e.dst_layout = _lookup(
                    _DATA_LAYOUT_TO_PB, e["dst_layout"], "DataLayout"
                )
                pb_e.comm_alg = _lookup(
                    _COLLECTIVE_ALG_TO_PB, e["comm_alg"], "CollectiveAlgorithm"
                )
            for r in plan["state_residencies"]:
                pb_r = msg.state_residencies.add()
                pb_r.state_id = int(r["state_id"])
                pb_r.devices.extend(int(d) for d in r["devices"])
                pb_r.shard_axes.extend(str(ax) for ax in r["shard_axes"])
                pb_r.shard_group_size = int(r["shard_group_size"])
                pb_r.reshard_after_forward = bool(r["reshard_after_forward"])
                pb_r.cpu_offload = bool(r.get("cpu_offload", False))
                pb_r.defer_grad_sync = bool(r.get("defer_grad_sync", False))
                pb_r.prefetch_distance = int(r.get("prefetch_distance", 1))
            for lc in plan["value_lifecycles"]:
                pb_lc = msg.value_lifecycles.add()
                self._fill_value_lifecycle(pb_lc, lc)
            sched = plan["schedule"]
            msg.schedule.unit_priority.extend(int(p) for p in sched["unit_priority"])
            msg.schedule.mb_priority_slope = int(sched.get("mb_priority_slope", 0))
            msg.schedule.max_active_microbatches = int(
                sched["max_active_microbatches"]
            )
            msg.schedule.defer_backward_weight = bool(
                sched.get("defer_backward_weight", True)
            )
            msg.schedule.slack_insertion_policy = _lookup(
                _SLACK_POLICY_TO_PB,
                sched.get("slack_insertion_policy", "InFlightLookaheadGuard"),
                "SlackInsertionPolicy",
            )
            msg.schedule.staggered_optimizer = bool(
                sched.get("staggered_optimizer", False)
            )
            for seg in sched.get("cuda_graph_segments", []):
                pb_seg = msg.schedule.cuda_graph_segments.add()
                pb_seg.segment_id = int(seg["segment_id"])
                pb_seg.device = int(seg["device"])
                pb_seg.start_op_idx = int(seg["start_op_idx"])
                pb_seg.end_op_idx = int(seg["end_op_idx"])

    def _decode_plan_dict(self, msg: Any) -> dict[str, Any]:
        return {
            "seed_name": str(msg.seed_name),
            "unit_bindings": [
                {
                    "devices": [int(d) for d in b.devices],
                    "parallel": self._decode_parallel_dict(b.parallel),
                    "compile_mode": _lookup(
                        _PB_TO_COMPILE_MODE, b.compile_mode, "BlockCompileMode"
                    ),
                }
                for b in msg.unit_bindings
            ],
            "edge_layouts": [
                {
                    "src_layout": _lookup(
                        _PB_TO_DATA_LAYOUT, e.src_layout, "DataLayout"
                    ),
                    "dst_layout": _lookup(
                        _PB_TO_DATA_LAYOUT, e.dst_layout, "DataLayout"
                    ),
                    "comm_alg": _lookup(
                        _PB_TO_COLLECTIVE_ALG, e.comm_alg, "CollectiveAlgorithm"
                    ),
                }
                for e in msg.edge_layouts
            ],
            "state_residencies": [
                {
                    "state_id": int(r.state_id),
                    "devices": [int(d) for d in r.devices],
                    "shard_axes": [str(ax) for ax in r.shard_axes],
                    "shard_group_size": int(r.shard_group_size),
                    "reshard_after_forward": bool(r.reshard_after_forward),
                    "cpu_offload": bool(r.cpu_offload),
                    "defer_grad_sync": bool(r.defer_grad_sync),
                    "prefetch_distance": int(r.prefetch_distance),
                }
                for r in msg.state_residencies
            ],
            "value_lifecycles": [
                self._decode_value_lifecycle(lc) for lc in msg.value_lifecycles
            ],
            "schedule": {
                "unit_priority": [int(p) for p in msg.schedule.unit_priority],
                "mb_priority_slope": int(msg.schedule.mb_priority_slope),
                "max_active_microbatches": int(msg.schedule.max_active_microbatches),
                "defer_backward_weight": bool(msg.schedule.defer_backward_weight),
                "slack_insertion_policy": _lookup(
                    _PB_TO_SLACK_POLICY,
                    msg.schedule.slack_insertion_policy,
                    "SlackInsertionPolicy",
                ),
                "staggered_optimizer": bool(msg.schedule.staggered_optimizer),
                "cuda_graph_segments": [
                    {
                        "segment_id": int(seg.segment_id),
                        "device": int(seg.device),
                        "start_op_idx": int(seg.start_op_idx),
                        "end_op_idx": int(seg.end_op_idx),
                    }
                    for seg in msg.schedule.cuda_graph_segments
                ],
            },
        }

    def encode_plan(self, plan: PlanState) -> bytes:
        """Encode a Python `PlanState` dataclass into Protobuf binary wire bytes."""
        msg = self.message_class("PlanState")()
        self._fill_plan_msg(msg, plan)
        return msg.SerializeToString()

    def decode_plan(self, payload: bytes) -> PlanState:
        """Decode Protobuf binary wire bytes into a Python `PlanState` dataclass."""
        msg = self.message_class("PlanState")()
        msg.ParseFromString(payload)
        d = self._decode_plan_dict(msg)
        return PlanState(
            seed_name=d["seed_name"],
            unit_bindings=[
                UnitBinding(
                    devices=b["devices"],
                    parallel=BlockParallelSpec(**b["parallel"]),
                    compile_mode=b["compile_mode"],
                )
                for b in d["unit_bindings"]
            ],
            edge_layouts=[EdgeLayoutSpec(**e) for e in d["edge_layouts"]],
            state_residencies=[StateResidency(**r) for r in d["state_residencies"]],
            value_lifecycles=d["value_lifecycles"],
            schedule=ScheduleSpec(
                unit_priority=d["schedule"]["unit_priority"],
                mb_priority_slope=d["schedule"]["mb_priority_slope"],
                max_active_microbatches=d["schedule"]["max_active_microbatches"],
                defer_backward_weight=d["schedule"]["defer_backward_weight"],
                slack_insertion_policy=d["schedule"]["slack_insertion_policy"],
                staggered_optimizer=d["schedule"]["staggered_optimizer"],
                cuda_graph_segments=[
                    CudaGraphSegment(**seg)
                    for seg in d["schedule"]["cuda_graph_segments"]
                ],
            ),
        )

    # ------------------------------------------------------------------
    # SearchOptions, Evaluation, Optimization, and Calibration
    # ------------------------------------------------------------------

    def encode_search_options(
        self,
        options: SearchConfig | dict[str, Any],
        *,
        compile_budget_ms: int = 30_000,
        fragmentation_margin: float = 0.05,
        use_seeds: bool = True,
    ) -> bytes:
        """Encode `SearchConfig` or an options dict into Protobuf binary wire bytes."""
        msg = self.message_class("SearchOptions")()
        if isinstance(options, SearchConfig):
            msg.num_iterations = int(options.num_iterations)
            msg.beam_width = int(options.beam_width)
            msg.tier2_pool_size = int(options.tier2_pool_size)
            msg.tier2_mc_trials = int(options.tier2_mc_trials)
            msg.top_k = int(options.top_k)
            msg.cvar_weight = float(options.cvar_weight)
            msg.subproblem_budget_ms = int(options.subproblem_budget_ms)
            msg.compile_budget_ms = int(compile_budget_ms)
            msg.random_seed = int(options.random_seed)
            msg.fragmentation_margin = float(fragmentation_margin)
            msg.use_seeds = bool(use_seeds)
        else:
            msg.num_iterations = int(options["num_iterations"])
            msg.beam_width = int(options["beam_width"])
            msg.tier2_pool_size = int(options["tier2_pool_size"])
            msg.tier2_mc_trials = int(options["tier2_mc_trials"])
            msg.top_k = int(options["top_k"])
            msg.cvar_weight = float(options["cvar_weight"])
            msg.subproblem_budget_ms = int(options["subproblem_budget_ms"])
            msg.compile_budget_ms = int(
                options.get("compile_budget_ms", compile_budget_ms)
            )
            msg.random_seed = int(options["random_seed"])
            msg.fragmentation_margin = float(
                options.get("fragmentation_margin", fragmentation_margin)
            )
            msg.use_seeds = bool(options.get("use_seeds", use_seeds))
        return msg.SerializeToString()

    def _fill_scheduled_op(self, pb_op: Any, op: dict[str, Any]) -> None:
        pb_op.op_id = int(op["op_id"])
        kind = op["kind"]
        if "ExecUnit" in kind:
            d = kind["ExecUnit"]
            pb_op.exec_unit.unit_id = int(d["unit_id"])
            pb_op.exec_unit.microbatch = int(d["microbatch"])
            pb_op.exec_unit.is_recompute = bool(d["is_recompute"])
        elif "Comm" in kind:
            d = kind["Comm"]
            pb_op.comm.kind = _lookup(_COMM_KIND_TO_PB, d["kind"], "CommKind")
            pb_op.comm.alg = _lookup(
                _COLLECTIVE_ALG_TO_PB, d["alg"], "CollectiveAlgorithm"
            )
            if d.get("value_id") is not None:
                pb_op.comm.value_id = int(d["value_id"])
            if d.get("state_id") is not None:
                pb_op.comm.state_id = int(d["state_id"])
            pb_op.comm.src_devices.extend(int(x) for x in d["src_devices"])
            pb_op.comm.dst_devices.extend(int(x) for x in d["dst_devices"])
            pb_op.comm.nbytes = int(d["nbytes"])
        elif "GlobalSyncBarrier" in kind:
            pb_op.global_sync_barrier.label = str(kind["GlobalSyncBarrier"]["label"])
        else:
            raise ValueError(f"Unknown ScheduledOp kind: {kind!r}.")
        pb_op.devices.extend(int(d) for d in op["devices"])
        pb_op.engine = _lookup(_ENGINE_KIND_TO_PB, op["engine"], "EngineKind")
        pb_op.start_us = float(op["start_us"])
        pb_op.end_us = float(op["end_us"])
        pb_op.deps.extend(int(d) for d in op["deps"])

    def _decode_scheduled_op(self, op: Any) -> dict[str, Any]:
        which = op.WhichOneof("kind")
        if which == "exec_unit":
            kind: dict[str, Any] = {
                "ExecUnit": {
                    "unit_id": int(op.exec_unit.unit_id),
                    "microbatch": int(op.exec_unit.microbatch),
                    "is_recompute": bool(op.exec_unit.is_recompute),
                }
            }
        elif which == "comm":
            c = op.comm
            kind = {
                "Comm": {
                    "kind": _lookup(_PB_TO_COMM_KIND, c.kind, "CommKind"),
                    "alg": _lookup(
                        _PB_TO_COLLECTIVE_ALG, c.alg, "CollectiveAlgorithm"
                    ),
                    "value_id": int(c.value_id) if c.HasField("value_id") else None,
                    "state_id": int(c.state_id) if c.HasField("state_id") else None,
                    "src_devices": [int(x) for x in c.src_devices],
                    "dst_devices": [int(x) for x in c.dst_devices],
                    "nbytes": int(c.nbytes),
                }
            }
        elif which == "global_sync_barrier":
            kind = {
                "GlobalSyncBarrier": {
                    "label": str(op.global_sync_barrier.label),
                }
            }
        else:
            raise ValueError(f"ScheduledOp missing oneof kind: {which!r}.")
        return {
            "op_id": int(op.op_id),
            "kind": kind,
            "devices": [int(d) for d in op.devices],
            "engine": _lookup(_PB_TO_ENGINE_KIND, op.engine, "EngineKind"),
            "start_us": float(op.start_us),
            "end_us": float(op.end_us),
            "deps": [int(d) for d in op.deps],
        }

    def _decode_memory_offset(self, off: Any) -> dict[str, Any]:
        return {
            "label": str(off.label),
            "device": int(off.device),
            "offset_bytes": int(off.offset_bytes),
            "size_bytes": int(off.size_bytes),
            "birth_op": int(off.birth_op),
            "death_op": int(off.death_op),
            "region": _lookup(_PB_TO_POOL_REGION, off.region, "PoolRegion"),
        }

    def _decode_eval_metrics(self, m: Any) -> dict[str, Any]:
        b = m.bottleneck
        return {
            "feasible": bool(m.feasible),
            "deterministic_step_us": float(m.deterministic_step_us),
            "expected_step_us": float(m.expected_step_us),
            "std_step_us": float(m.std_step_us),
            "p95_step_us": float(m.p95_step_us),
            "cvar95_step_us": float(m.cvar95_step_us),
            "objective_us": float(m.objective_us),
            "per_device_peak_bytes": [int(x) for x in m.per_device_peak_bytes],
            "per_device_peak_breakdown": [
                {
                    "static_state_bytes": int(bd.static_state_bytes),
                    "activation_bytes": int(bd.activation_bytes),
                    "grad_bytes": int(bd.grad_bytes),
                    "comm_buffer_bytes": int(bd.comm_buffer_bytes),
                    "scoped_dynamic_workspace_bytes": int(
                        bd.scoped_dynamic_workspace_bytes
                    ),
                }
                for bd in m.per_device_peak_breakdown
            ],
            "per_device_compute_us": [float(x) for x in m.per_device_compute_us],
            "per_device_comm_us": [float(x) for x in m.per_device_comm_us],
            "bottleneck": {
                "kind": _lookup(_PB_TO_BOTTLENECK_KIND, b.kind, "BottleneckKind"),
                "critical_device": int(b.critical_device),
                "lightest_device": int(b.lightest_device),
                "critical_unit_ids": [int(x) for x in b.critical_unit_ids],
                "congested_link_ids": [int(x) for x in b.congested_link_ids],
                "memory_peak_device": int(b.memory_peak_device),
                "memory_peak_bytes": int(b.memory_peak_bytes),
                "memory_limit_bytes": int(b.memory_limit_bytes),
                "exposed_comm_us": float(b.exposed_comm_us),
                "compute_imbalance_ratio": float(b.compute_imbalance_ratio),
                "bubble_fraction": float(b.bubble_fraction),
            },
        }

    def _decode_compiled_plan(self, cp: Any) -> dict[str, Any]:
        return {
            "fingerprint": str(cp.fingerprint),
            "plan": self._decode_plan_dict(cp.plan),
            "metrics": self._decode_eval_metrics(cp.metrics),
            "timeline": [self._decode_scheduled_op(op) for op in cp.timeline],
            "memory_offsets": [
                self._decode_memory_offset(off) for off in cp.memory_offsets
            ],
            "unified_pool_bytes_per_device": [
                int(x) for x in cp.unified_pool_bytes_per_device
            ],
        }

    def encode_compiled_plan(self, compiled_plan: dict[str, Any]) -> bytes:
        """Encode a compiled plan dict into Protobuf binary wire bytes."""
        msg = self.message_class("CompiledPlan")()
        msg.fingerprint = str(compiled_plan["fingerprint"])
        self._fill_plan_msg(msg.plan, compiled_plan["plan"])

        m = compiled_plan["metrics"]
        msg.metrics.feasible = bool(m["feasible"])
        msg.metrics.deterministic_step_us = float(m["deterministic_step_us"])
        msg.metrics.expected_step_us = float(m["expected_step_us"])
        msg.metrics.std_step_us = float(m["std_step_us"])
        msg.metrics.p95_step_us = float(m["p95_step_us"])
        msg.metrics.cvar95_step_us = float(m["cvar95_step_us"])
        msg.metrics.objective_us = float(m["objective_us"])
        msg.metrics.per_device_peak_bytes.extend(
            int(x) for x in m["per_device_peak_bytes"]
        )
        for bd in m["per_device_peak_breakdown"]:
            pb_bd = msg.metrics.per_device_peak_breakdown.add()
            pb_bd.static_state_bytes = int(bd["static_state_bytes"])
            pb_bd.activation_bytes = int(bd["activation_bytes"])
            pb_bd.grad_bytes = int(bd["grad_bytes"])
            pb_bd.comm_buffer_bytes = int(bd["comm_buffer_bytes"])
            pb_bd.scoped_dynamic_workspace_bytes = int(
                bd["scoped_dynamic_workspace_bytes"]
            )
        msg.metrics.per_device_compute_us.extend(
            float(x) for x in m["per_device_compute_us"]
        )
        msg.metrics.per_device_comm_us.extend(
            float(x) for x in m["per_device_comm_us"]
        )
        b = m["bottleneck"]
        msg.metrics.bottleneck.kind = _lookup(
            _BOTTLENECK_KIND_TO_PB, b["kind"], "BottleneckKind"
        )
        msg.metrics.bottleneck.critical_device = int(b["critical_device"])
        msg.metrics.bottleneck.lightest_device = int(b["lightest_device"])
        msg.metrics.bottleneck.critical_unit_ids.extend(
            int(x) for x in b["critical_unit_ids"]
        )
        msg.metrics.bottleneck.congested_link_ids.extend(
            int(x) for x in b["congested_link_ids"]
        )
        msg.metrics.bottleneck.memory_peak_device = int(b["memory_peak_device"])
        msg.metrics.bottleneck.memory_peak_bytes = int(b["memory_peak_bytes"])
        msg.metrics.bottleneck.memory_limit_bytes = int(b["memory_limit_bytes"])
        msg.metrics.bottleneck.exposed_comm_us = float(b["exposed_comm_us"])
        msg.metrics.bottleneck.compute_imbalance_ratio = float(
            b["compute_imbalance_ratio"]
        )
        msg.metrics.bottleneck.bubble_fraction = float(b["bubble_fraction"])

        for op in compiled_plan["timeline"]:
            pb_op = msg.timeline.add()
            self._fill_scheduled_op(pb_op, op)
        for off in compiled_plan["memory_offsets"]:
            pb_off = msg.memory_offsets.add()
            pb_off.label = str(off["label"])
            pb_off.device = int(off["device"])
            pb_off.offset_bytes = int(off["offset_bytes"])
            pb_off.size_bytes = int(off["size_bytes"])
            pb_off.birth_op = int(off["birth_op"])
            pb_off.death_op = int(off["death_op"])
            pb_off.region = _lookup(_POOL_REGION_TO_PB, off["region"], "PoolRegion")
        msg.unified_pool_bytes_per_device.extend(
            int(x) for x in compiled_plan["unified_pool_bytes_per_device"]
        )
        return msg.SerializeToString()

    def decode_optimization_result(self, payload: bytes) -> dict[str, Any]:
        """Decode Protobuf `OptimizationResult` wire bytes into a structured dict."""
        msg = self.message_class("OptimizationResult")()
        msg.ParseFromString(payload)
        return {
            "top_plans": [self._decode_compiled_plan(cp) for cp in msg.top_plans],
            "missing_probes": [
                self._decode_probe_key(k) for k in msg.missing_probes
            ],
            "total_candidates_evaluated": int(msg.total_candidates_evaluated),
            "feasible_candidates_found": int(msg.feasible_candidates_found),
            "elapsed_ms": int(msg.elapsed_ms),
        }

    def decode_tier1_outcome(self, payload: bytes) -> dict[str, Any]:
        """Decode Protobuf `Tier1Outcome` wire bytes into a structured dict."""
        msg = self.message_class("Tier1Outcome")()
        msg.ParseFromString(payload)
        return {
            "metrics": self._decode_eval_metrics(msg.metrics),
            "timeline": [self._decode_scheduled_op(op) for op in msg.timeline],
            "memory_offsets": [
                self._decode_memory_offset(off) for off in msg.memory_offsets
            ],
            "unified_pool_bytes_per_device": [
                int(x) for x in msg.unified_pool_bytes_per_device
            ],
            "missing_probes": [
                self._decode_probe_key(k) for k in msg.missing_probes
            ],
            "verification_error": str(msg.verification_error)
            if msg.HasField("verification_error")
            else None,
        }

    def decode_missing_probes(self, payload: bytes) -> list[dict[str, Any]]:
        """Decode Protobuf `CollectMissingProbesResponse` wire bytes into `ProbeKey` dicts."""
        msg = self.message_class("CollectMissingProbesResponse")()
        msg.ParseFromString(payload)
        return [self._decode_probe_key(k) for k in msg.missing_probes]

    def encode_calibration_samples(self, samples: list[dict[str, Any]]) -> bytes:
        """Encode calibration sample dicts into Protobuf `CalibrationSampleList` wire bytes."""
        msg = self.message_class("CalibrationSampleList")()
        for sample in samples:
            pb_s = msg.samples.add()
            pb_s.predicted_us = float(sample["predicted_us"])
            pb_s.actual_us = float(sample["actual_us"])
            for layer_id, ratio in sample.get("moe_layer_skew_ratios", {}).items():
                pb_s.moe_layer_skew_ratios[int(layer_id)] = float(ratio)
        return msg.SerializeToString()

    def decode_calibration_response(self, payload: bytes) -> dict[str, Any]:
        """Decode Protobuf `CalibrateResponse` wire bytes into oracle + summary dict."""
        msg = self.message_class("CalibrateResponse")()
        msg.ParseFromString(payload)
        oracle = self._decode_oracle_msg(msg.oracle)
        summary = {
            "num_samples": int(msg.summary.num_samples),
            "mean_ratio": float(msg.summary.mean_ratio),
            "std_ratio": float(msg.summary.std_ratio),
            "raw_mape": float(msg.summary.raw_mape),
            "calibrated_mape": float(msg.summary.calibrated_mape),
            "total_joint_snapshots": int(msg.summary.total_joint_snapshots),
        }
        return {
            "oracle": oracle,
            "summary": summary,
        }


_CACHED_CODEC: ProtoCodec | None = None


def load_proto_codec() -> ProtoCodec:
    """Return a cached `ProtoCodec` initialized from `_execution_plan_core.proto_descriptor_bytes()`."""
    global _CACHED_CODEC
    if _CACHED_CODEC is None:
        core = load_rust_core()
        _CACHED_CODEC = ProtoCodec(core.proto_descriptor_bytes())
    return _CACHED_CODEC
