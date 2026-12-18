# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Directional dual-channel P2P communicators and non-blocking transfer manager.

Purpose and Design Rationale
----------------------------
Separates point-to-point transport concerns cleanly from plan materialization and
timeline execution:

- ``DirectionalP2pChannels``: Provisions dedicated 2-rank directed pairwise process
  groups for active pipeline edges (``(src, dst)``) plus parity-indexed directional
  world process groups (``src < dst`` forward vs. ``src > dst`` backward) and matched
  CUDA streams registered with ``UnifiedMemoryPool``. Separating directed edges prevents
  NCCL head-of-line serialization across opposing forward/backward waves.
- ``P2pTransferManager``: Encapsulates all non-blocking ``isend`` / ``irecv`` handle
  tracking, ``bool <-> uint8`` wire-dtype conversion, gradient alias publication,
  on-demand ``wait_key(...)`` synchronization, and end-of-step ``drain_all(...)``.

Public API Overview
-------------------
- ``DirectionalP2pChannels``: Directed pairwise and directional world P2P channels.
- ``P2pTransferManager``: Stateful per-step non-blocking P2P send/recv manager.

Example
-------
>>> import torch
>>> from torchtitan.distributed.execution_plan.runtime.p2p import (
...     DirectionalP2pChannels,
...     P2pTransferManager,
... )
>>> channels = DirectionalP2pChannels(device=torch.device("cpu"))
>>> mgr = P2pTransferManager(channels, device=torch.device("cpu"))
>>> mgr.pending_send_count == 0 and mgr.pending_recv_count == 0
True
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    register_unified_pool_stream,
)


class DirectionalP2pChannels:
    """Directed pairwise and parity-indexed (``src < dst`` / ``src > dst``) P2P channels.

    When a compiled timeline specifies active directed P2P pairs ``{(src, dst)}``, creates
    dedicated 2-rank NCCL communicators per directed edge (up to ``max_pair_groups_per_rank``)
    in deterministic global order across all ranks. Separating ``(k -> k+1)``, ``(k-1 -> k)``,
    ``(k -> k-1)``, and ``(k+1 -> k)`` onto independent 2-rank communicators eliminates NCCL
    stream head-of-line serialization between left/right neighbors and forward/backward waves
    on 1F1B, ZB-H2, ZB-V, DualPipe-V, and multi-node pipelines. Any overflow pair or dynamic
    peer-offload op uses the parity-indexed directional world channels.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        num_channels: int = 2,
        directed_p2p_pairs: set[tuple[int, int]] | None = None,
        max_pair_groups_per_rank: int = 6,
    ) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.num_channels = max(1, int(num_channels))
        self.forward_pgs: list[dist.ProcessGroup] = []
        self.backward_pgs: list[dist.ProcessGroup] = []
        self.pair_pgs: dict[tuple[int, int], dist.ProcessGroup] = {}
        self.forward_streams: list[torch.cuda.Stream] = (
            [torch.cuda.Stream(device=device) for _ in range(self.num_channels)]
            if self.is_cuda
            else []
        )
        self.backward_streams: list[torch.cuda.Stream] = (
            [torch.cuda.Stream(device=device) for _ in range(self.num_channels)]
            if self.is_cuda
            else []
        )
        if self.is_cuda:
            for stream in self.forward_streams:
                register_unified_pool_stream(device, stream)
            for stream in self.backward_streams:
                register_unified_pool_stream(device, stream)

        # Provision directional world P2P communicators only when P2P transfers exist (or
        # when caller omitted `directed_p2p_pairs`). Single-stage DP/EP/ZeRO plans pass an
        # empty `directed_p2p_pairs=set()` and skip 4 unused world-sized NCCL communicators,
        # saving ~1.5-2 GB of raw CUDA HBM outside the unified pool.
        need_world_pgs = directed_p2p_pairs is None or bool(directed_p2p_pairs)
        if dist.is_initialized() and dist.get_world_size() > 1 and need_world_pgs:
            self._init_world_pgs()
            if directed_p2p_pairs:
                rank = dist.get_rank()
                world_size = dist.get_world_size()
                warm = torch.zeros(1, dtype=torch.int32, device=device) if self.is_cuda else None
                per_rank_count: dict[int, int] = {}
                for src, dst in sorted(directed_p2p_pairs):
                    if src == dst or not (0 <= src < world_size and 0 <= dst < world_size):
                        continue
                    if (
                        per_rank_count.get(src, 0) >= max_pair_groups_per_rank
                        or per_rank_count.get(dst, 0) >= max_pair_groups_per_rank
                    ):
                        continue
                    pair_ranks = sorted((src, dst))
                    pg = dist.new_group(ranks=pair_ranks)
                    per_rank_count[src] = per_rank_count.get(src, 0) + 1
                    per_rank_count[dst] = per_rank_count.get(dst, 0) + 1
                    if rank in pair_ranks:
                        if warm is not None:
                            dist.all_reduce(warm, group=pg)
                        self.pair_pgs[(src, dst)] = pg

        self.forward_pg: dist.ProcessGroup | None = (
            self.forward_pgs[0] if self.forward_pgs else None
        )
        self.backward_pg: dist.ProcessGroup | None = (
            self.backward_pgs[0] if self.backward_pgs else None
        )
        self.forward_stream: torch.cuda.Stream | None = (
            self.forward_streams[0] if self.forward_streams else None
        )
        self.backward_stream: torch.cuda.Stream | None = (
            self.backward_streams[0] if self.backward_streams else None
        )

    def _init_world_pgs(self) -> None:
        if self.forward_pgs and self.backward_pgs:
            return
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        world_ranks = list(range(dist.get_world_size()))
        warm = torch.zeros(1, dtype=torch.int32, device=self.device) if self.is_cuda else None
        for _ in range(self.num_channels):
            fpg = dist.new_group(ranks=world_ranks)
            bpg = dist.new_group(ranks=world_ranks)
            self.forward_pgs.append(fpg)
            self.backward_pgs.append(bpg)
            if warm is not None:
                # Eagerly initialize each directional NCCL communicator so batched P2P ops
                # never trigger lazy 2-rank communicator creation deadlocks on step 0.
                dist.all_reduce(warm, group=fpg)
                dist.all_reduce(warm, group=bpg)
        self.forward_pg = self.forward_pgs[0] if self.forward_pgs else None
        self.backward_pg = self.backward_pgs[0] if self.backward_pgs else None

    @staticmethod
    def collect_directed_pairs(timeline: Sequence[dict[str, Any]]) -> set[tuple[int, int]]:
        """Extract all directed ``(src, dst)`` P2P rank pairs present in a compiled timeline."""
        pairs: set[tuple[int, int]] = set()
        for op in timeline:
            kind = op.get("kind")
            if isinstance(kind, dict) and "Comm" in kind:
                comm = kind["Comm"]
                if comm.get("kind") == "P2pSendRecv":
                    src_devs = [int(d) for d in comm.get("src_devices", ())]
                    dst_devs = [int(d) for d in comm.get("dst_devices", ())]
                    if not src_devs or not dst_devs:
                        continue
                    n_lanes = max(len(src_devs), len(dst_devs))
                    for lane in range(n_lanes):
                        src = src_devs[lane % len(src_devs)]
                        dst = dst_devs[lane % len(dst_devs)]
                        if src != dst:
                            pairs.add((src, dst))
        return pairs

    def group_for_direction(
        self,
        src_rank: int,
        dst_rank: int,
        *,
        channel_idx: int = 0,
    ) -> dist.ProcessGroup:
        """Return the dedicated directed pairwise group if provisioned, else directional world group."""
        if src_rank == dst_rank:
            raise ValueError(f"P2P transfer requires src_rank != dst_rank, got {src_rank}.")
        pair_pg = self.pair_pgs.get((src_rank, dst_rank))
        if pair_pg is not None:
            return pair_pg
        if not self.forward_pgs or not self.backward_pgs:
            self._init_world_pgs()
        if not self.forward_pgs or not self.backward_pgs:
            raise RuntimeError(
                "DirectionalP2pChannels requires an initialized multi-rank process group."
            )
        slot = int(channel_idx) % self.num_channels
        return self.forward_pgs[slot] if src_rank < dst_rank else self.backward_pgs[slot]

    def stream_for_direction(
        self,
        src_rank: int,
        dst_rank: int,
        *,
        channel_idx: int = 0,
    ) -> torch.cuda.Stream | None:
        """Return the direction- and parity-matched P2P CUDA stream (``forward`` iff ``src < dst``)."""
        if not self.is_cuda:
            return None
        slot = int(channel_idx) % self.num_channels
        return self.forward_streams[slot] if src_rank < dst_rank else self.backward_streams[slot]


@dataclass(slots=True)
class _PendingRecvEntry:
    work: Any
    buf: torch.Tensor
    dtype: torch.dtype
    primary_key: tuple[int | str, int]
    alias_keys: tuple[tuple[int | str, int], ...]


class P2pTransferManager:
    """Manages non-blocking P2P sends, receives, key-based waits, and step-end draining."""

    def __init__(
        self,
        channels: DirectionalP2pChannels,
        *,
        device: torch.device,
    ) -> None:
        self.channels = channels
        self.device = device
        self._pending_sends: list[tuple[Any, torch.Tensor]] = []
        self._pending_recvs: dict[tuple[int | str, int], _PendingRecvEntry] = {}

    @property
    def pending_send_count(self) -> int:
        """Return the number of tracked in-flight send handles."""
        return len(self._pending_sends)

    @property
    def pending_recv_count(self) -> int:
        """Return the number of tracked pending receive keys (including aliases)."""
        return len(self._pending_recvs)

    def reset(self) -> None:
        """Clear pending transfer tracking containers at step boundaries."""
        self._pending_sends.clear()
        self._pending_recvs.clear()

    def has_pending_recv(self, key: tuple[int | str, int]) -> bool:
        """Return True if ``key`` currently has an in-flight receive."""
        return key in self._pending_recvs

    def send_tensor(
        self,
        tensor: torch.Tensor,
        *,
        src_rank: int,
        dst_rank: int,
        channel_idx: int = 0,
    ) -> Any:
        """Launch a non-blocking ``isend`` from ``src_rank`` to ``dst_rank``."""
        pg = self.channels.group_for_direction(
            src_rank,
            dst_rank,
            channel_idx=channel_idx,
        )
        wire_tensor = tensor.contiguous()
        if wire_tensor.dtype == torch.bool:
            wire_tensor = wire_tensor.to(torch.uint8)
        work = dist.batch_isend_irecv(
            [dist.P2POp(dist.isend, wire_tensor, dst_rank, group=pg)]
        )[0]
        if self._pending_sends:
            self._pending_sends = [
                item for item in self._pending_sends if not item[0].is_completed()
            ]
        self._pending_sends.append((work, wire_tensor))
        return work

    def recv_tensor(
        self,
        *,
        key: tuple[int | str, int],
        shape: tuple[int, ...],
        dtype: torch.dtype,
        src_rank: int,
        dst_rank: int,
        alias_keys: Sequence[tuple[int | str, int]] = (),
        channel_idx: int = 0,
    ) -> Any:
        """Allocate a receive buffer and launch a non-blocking ``irecv`` for ``key``."""
        pg = self.channels.group_for_direction(
            src_rank,
            dst_rank,
            channel_idx=channel_idx,
        )
        wire_dtype = torch.uint8 if dtype == torch.bool else dtype
        buf = torch.empty(shape, dtype=wire_dtype, device=self.device)
        work = dist.batch_isend_irecv(
            [dist.P2POp(dist.irecv, buf, src_rank, group=pg)]
        )[0]
        dedup_aliases = tuple(dict.fromkeys(k for k in alias_keys if k != key))
        entry = _PendingRecvEntry(
            work=work,
            buf=buf,
            dtype=dtype,
            primary_key=key,
            alias_keys=dedup_aliases,
        )
        self._pending_recvs[key] = entry
        for alias in dedup_aliases:
            self._pending_recvs[alias] = entry
        return work

    def wait_key(
        self,
        key: tuple[int | str, int],
        values: dict[tuple[int | str, int], torch.Tensor],
    ) -> torch.Tensor | None:
        """Wait for a pending receive on ``key`` and materialize its tensor into ``values``."""
        entry = self._pending_recvs.pop(key, None)
        if entry is None:
            return None
        entry.work.wait()
        tensor = entry.buf.to(torch.bool) if entry.dtype == torch.bool else entry.buf
        values[entry.primary_key] = tensor
        self._pending_recvs.pop(entry.primary_key, None)
        for alias in entry.alias_keys:
            values[alias] = tensor
            self._pending_recvs.pop(alias, None)
        return tensor

    def drain_all(
        self,
        values: dict[tuple[int | str, int], torch.Tensor] | None = None,
    ) -> None:
        """Wait for all in-flight sends and receives, optionally publishing received tensors."""
        for work, _ in self._pending_sends:
            work.wait()
        self._pending_sends.clear()

        target_values = values if values is not None else {}
        for pending_key in list(self._pending_recvs.keys()):
            self.wait_key(pending_key, target_values)
        self._pending_recvs.clear()
