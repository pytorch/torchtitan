# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lossless asynchronous activation offloading pools (Pinned HostOffload & BPipe PeerOffload).

Purpose and Design Rationale
----------------------------
Implements the runtime execution primitives for ``ValueLifecycle::HostOffload`` and
``ValueLifecycle::PeerOffload``:
- ``PinnedHostOffloadPool``: Moves activations to reusable page-locked (pinned) host
  memory over dedicated `d2h_stream` and `h2d_stream` CUDA streams with explicit CUDA
  event handoffs so PCIe transfers overlap compute kernels cleanly while respecting
  ``host_offload_budget_gb``.
- ``PeerOffloadPool``: Offloads activations to an idle peer GPU across directional
  dual-channel P2P communicators (`src < dst` forward channel vs. `src > dst` backward
  channel), realizing BPipe balanced activation memory without deadlock.

Both pools are strictly bit-for-bit lossless (zero quantization or compression).

Academic Background and Formal Definitions
------------------------------------------
- **Asynchronous Host Offload**: Pipelining D2H offload right after `Forward` and H2D
  prefetch one stage ahead of `Backward` hides PCIe transfer latency behind compute
  (PipeOffload / ZeRO-Offload).
- **Balanced Peer Offload (BPipe)**: Early pipeline stages holding excess in-flight
  activations transfer copies to lightly loaded late stages via peer-to-peer NVLink/RDMA
  and retrieve them before backward.

Public API Overview
-------------------
- ``OffloadedHandle``: Tracks an offloaded tensor's host buffer, dtype/shape, and CUDA event.
- ``PinnedHostOffloadPool``: Async pinned host D2H/H2D activation offload manager.
  - ``offload_async(key, tensor, src_stream)``
  - ``reload_async(key, device, dst_stream)``
  - ``clear()``
- ``PeerOffloadPool``: Directional dual-channel GPU-to-GPU activation offload manager.
  - ``send_to_peer(key, tensor, peer_rank, p2p_channels)``
  - ``recv_from_peer(key, shape, dtype, peer_rank, device, p2p_channels)``

Example
-------
>>> import torch
>>> from torchtitan.distributed.execution_plan.runtime.offload import PinnedHostOffloadPool
>>> pool = PinnedHostOffloadPool(budget_bytes=64 * 1024 * 1024, device=torch.device("cpu"))
>>> pool.active_host_bytes
0

References
----------
- Kim et al., "BPipe: Memory-Balanced Pipeline Parallelism for Training Large Language
  Models," ICML 2023.
- Wan et al., "PipeOffload: Improving Scalability of Pipeline Parallelism with Memory
  Optimization," arXiv:2503.01328, 2025.
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    register_unified_pool_stream,
)


@dataclass(slots=True)
class OffloadedHandle:
    """Tracks one activation tensor offloaded to pinned host memory."""

    host_tensor: torch.Tensor
    dtype: torch.dtype
    shape: tuple[int, ...]
    nbytes: int
    d2h_event: torch.cuda.Event | None


class PinnedHostOffloadPool:
    """Lossless asynchronous D2H/H2D pinned-host activation offload pool."""

    def __init__(self, *, budget_bytes: int, device: torch.device) -> None:
        if budget_bytes <= 0:
            raise ValueError(f"budget_bytes must be > 0, got {budget_bytes}.")
        self.budget_bytes = int(budget_bytes)
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.d2h_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self.h2d_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        if self.is_cuda:
            register_unified_pool_stream(device, self.d2h_stream)
            register_unified_pool_stream(device, self.h2d_stream)
        self._entries: dict[Any, OffloadedHandle] = {}
        self._reusable_buffers: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = {}
        self.active_host_bytes: int = 0

    def _acquire_host_buffer(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        bucket = self._reusable_buffers.get((shape, dtype))
        if bucket:
            return bucket.pop()
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=self.is_cuda)

    def _release_host_buffer(self, tensor: torch.Tensor) -> None:
        key = (tuple(tensor.shape), tensor.dtype)
        self._reusable_buffers.setdefault(key, []).append(tensor)

    def offload_async(
        self,
        key: Any,
        tensor: torch.Tensor,
        src_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Asynchronously copy `tensor` from GPU to pinned host memory without blocking compute."""
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if self.active_host_bytes + nbytes > self.budget_bytes:
            raise RuntimeError(
                f"Host offload budget exceeded: active={self.active_host_bytes} + "
                f"new={nbytes} > budget={self.budget_bytes}."
            )
        host_buf = self._acquire_host_buffer(tuple(tensor.shape), tensor.dtype)
        d2h_event: torch.cuda.Event | None = None

        if self.is_cuda and tensor.is_cuda:
            assert self.d2h_stream is not None
            producer_stream = src_stream or torch.cuda.current_stream(self.device)
            ready_ev = torch.cuda.Event()
            ready_ev.record(producer_stream)
            self.d2h_stream.wait_event(ready_ev)
            with torch.cuda.stream(self.d2h_stream):
                host_buf.copy_(tensor, non_blocking=True)
                d2h_event = torch.cuda.Event()
                d2h_event.record(self.d2h_stream)
        else:
            host_buf.copy_(tensor.detach().cpu())

        self._entries[key] = OffloadedHandle(
            host_tensor=host_buf,
            dtype=tensor.dtype,
            shape=tuple(tensor.shape),
            nbytes=nbytes,
            d2h_event=d2h_event,
        )
        self.active_host_bytes += nbytes

    def reload_async(
        self,
        key: Any,
        device: torch.device | None = None,
        dst_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Asynchronously reload offloaded activation `key` onto `device` before consumption."""
        if key not in self._entries:
            raise KeyError(f"Offloaded activation key {key!r} not found in PinnedHostOffloadPool.")
        handle = self._entries.pop(key)
        self.active_host_bytes -= handle.nbytes
        target_dev = device or self.device

        if target_dev.type == "cuda" and self.is_cuda:
            assert self.h2d_stream is not None
            consumer_stream = dst_stream or torch.cuda.current_stream(target_dev)
            if handle.d2h_event is not None:
                self.h2d_stream.wait_event(handle.d2h_event)
            with torch.cuda.stream(self.h2d_stream):
                gpu_tensor = torch.empty(handle.shape, dtype=handle.dtype, device=target_dev)
                gpu_tensor.copy_(handle.host_tensor, non_blocking=True)
                h2d_done = torch.cuda.Event()
                h2d_done.record(self.h2d_stream)
            consumer_stream.wait_event(h2d_done)
            gpu_tensor.record_stream(consumer_stream)
            # Synchronize before recycling pinned host buffer on next step.
            h2d_done.synchronize()
            self._release_host_buffer(handle.host_tensor)
            return gpu_tensor

        out = handle.host_tensor.to(device=target_dev)
        self._release_host_buffer(handle.host_tensor)
        return out

    def has_key(self, key: Any) -> bool:
        """Return True if `key` is currently held in pinned host memory."""
        return key in self._entries

    def clear(self) -> None:
        """Release all tracked handles and reusable pinned host buffers."""
        self._entries.clear()
        self._reusable_buffers.clear()
        self.active_host_bytes = 0


class PeerOffloadPool:
    """Lossless BPipe peer-GPU activation offload pool over directional P2P channels."""

    def __init__(self) -> None:
        self._stored_peer_tensors: dict[Any, torch.Tensor] = {}

    def offload_send(
        self,
        tensor: torch.Tensor,
        *,
        src_rank: int,
        peer_rank: int,
        forward_pg: dist.ProcessGroup,
        backward_pg: dist.ProcessGroup,
    ) -> dist.Work:
        """Send an activation tensor to `peer_rank` on the direction-matched P2P channel."""
        pg = forward_pg if src_rank < peer_rank else backward_pg
        return dist.isend(tensor.contiguous(), dst=peer_rank, group=pg)

    def offload_recv_and_store(
        self,
        key: Any,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        src_rank: int,
        local_rank: int,
        device: torch.device,
        forward_pg: dist.ProcessGroup,
        backward_pg: dist.ProcessGroup,
    ) -> dist.Work:
        """Receive and store a peer's activation tensor on the direction-matched P2P channel."""
        buf = torch.empty(shape, dtype=dtype, device=device)
        self._stored_peer_tensors[key] = buf
        pg = forward_pg if src_rank < local_rank else backward_pg
        return dist.irecv(buf, src=src_rank, group=pg)

    def reload_send_stored(
        self,
        key: Any,
        *,
        local_rank: int,
        dst_rank: int,
        forward_pg: dist.ProcessGroup,
        backward_pg: dist.ProcessGroup,
    ) -> dist.Work:
        """Return a stored peer activation tensor back to `dst_rank` and free local storage."""
        if key not in self._stored_peer_tensors:
            raise KeyError(f"PeerOffloadPool missing stored tensor for key {key!r}.")
        buf = self._stored_peer_tensors.pop(key)
        pg = forward_pg if local_rank < dst_rank else backward_pg
        return dist.isend(buf.contiguous(), dst=dst_rank, group=pg)

    def reload_recv(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        peer_rank: int,
        local_rank: int,
        device: torch.device,
        forward_pg: dist.ProcessGroup,
        backward_pg: dist.ProcessGroup,
    ) -> tuple[torch.Tensor, dist.Work]:
        """Receive a previously offloaded activation tensor back from `peer_rank`."""
        buf = torch.empty(shape, dtype=dtype, device=device)
        pg = forward_pg if peer_rank < local_rank else backward_pg
        work = dist.irecv(buf, src=peer_rank, group=pg)
        return buf, work
