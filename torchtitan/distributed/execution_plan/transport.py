# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-SM hybrid communication, PipeOffload-compliant PCIe offload, and bucketed sync transport.

Design invariants:
1. Batched non-blocking P2P (`dist.batch_isend_irecv`) avoids lazy 2-rank NCCL communicator
   creation overhead and runs on dedicated CUDA send/recv streams with zero host sync.
2. Host CPU offload follows PipeOffload (ICML'25) zero-jitter rules:
   - Single shared H2D/D2H offload stream (one-offload-one-reload serialization),
   - GPU staging buffers allocated on the compute stream with explicit `torch.cuda.Event`
     handoff (never `Tensor.record_stream`, avoiding delayed caching-allocator reclamation),
   - At most 3 power-of-2 pinned host buffer bins to eliminate host fragmentation.
3. Replicated/shared-parameter gradient synchronization uses a fixed bounded bucket
   (default 256 MiB) rather than a persistent full-model flat buffer.
"""

from collections import deque

import torch
import torch.distributed as dist

from torchtitan.distributed.execution_plan.config import TransportConfig


def _next_pow2_bin(nbytes: int, min_bin: int = 1 << 20) -> int:
    """Quantize byte sizes into bounded power-of-2 host pinned bins."""
    size = max(nbytes, min_bin)
    return 1 << (size - 1).bit_length()


class PinnedHostOffloadPool:
    """PipeOffload-compliant single-stream explicit-Event PCIe offload engine."""

    def __init__(self, device: torch.device, max_bins: int = 3) -> None:
        self.device = device
        self.max_bins = max_bins
        self.stream = torch.cuda.Stream(device=device)
        self._free_bins: dict[int, deque[torch.Tensor]] = {}
        self._bin_sizes: list[int] = []
        self._inflight_d2h: deque[tuple[torch.cuda.Event, torch.Tensor]] = deque()

    def _reap_completed_d2h(self) -> None:
        """Release source GPU tensor refs whose async D2H copy has already finished."""
        while self._inflight_d2h and self._inflight_d2h[0][0].query():
            self._inflight_d2h.popleft()

    def _acquire_host_buffer(self, nbytes: int) -> torch.Tensor:
        bin_size = _next_pow2_bin(nbytes)
        if bin_size not in self._free_bins:
            if len(self._bin_sizes) >= self.max_bins:
                largest = max(self._bin_sizes)
                if largest >= bin_size:
                    bin_size = largest
                else:
                    self._bin_sizes.remove(largest)
                    self._free_bins.pop(largest, None)
                    self._bin_sizes.append(bin_size)
                    self._free_bins[bin_size] = deque()
            else:
                self._bin_sizes.append(bin_size)
                self._free_bins[bin_size] = deque()

        pool = self._free_bins[bin_size]
        if pool:
            return pool.pop()
        return torch.empty(bin_size, dtype=torch.uint8, pin_memory=True)

    def _release_host_buffer(self, buf: torch.Tensor) -> None:
        bin_size = int(buf.numel())
        if bin_size in self._free_bins:
            self._free_bins[bin_size].append(buf)

    def offload_tensor(
        self,
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Size, torch.dtype, torch.cuda.Event]:
        """Asynchronously copy `tensor` from GPU HBM to pinned host DRAM on the single offload stream."""
        self._reap_completed_d2h()
        compute_stream = torch.cuda.current_stream(self.device)
        ready_ev = torch.cuda.Event()
        ready_ev.record(compute_stream)

        contig = tensor.contiguous()
        nbytes = contig.numel() * contig.element_size()
        host_raw = self._acquire_host_buffer(nbytes)
        host_view = host_raw[:nbytes].view(contig.dtype).view(contig.shape)

        done_ev = torch.cuda.Event()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready_ev)
            host_view.copy_(contig, non_blocking=True)
            done_ev.record(self.stream)
        self._inflight_d2h.append((done_ev, contig))
        return host_raw, contig.shape, contig.dtype, done_ev

    def start_reload(
        self,
        handle: tuple[torch.Tensor, torch.Size, torch.dtype, torch.cuda.Event],
    ) -> tuple[torch.Tensor, torch.cuda.Event, torch.Tensor]:
        """Issue non-blocking H2D reload into a compute-stream GPU buffer (prefetchable)."""
        host_raw, shape, dtype, d2h_done_ev = handle
        compute_stream = torch.cuda.current_stream(self.device)
        dst = torch.empty(shape, dtype=dtype, device=self.device)
        alloc_ready = torch.cuda.Event()
        alloc_ready.record(compute_stream)

        nbytes = dst.numel() * dst.element_size()
        host_view = host_raw[:nbytes].view(dtype).view(shape)
        reload_done = torch.cuda.Event()

        with torch.cuda.stream(self.stream):
            self.stream.wait_event(d2h_done_ev)
            self.stream.wait_event(alloc_ready)
            dst.copy_(host_view, non_blocking=True)
            reload_done.record(self.stream)

        return dst, reload_done, host_raw

    def finish_reload(
        self,
        prefetched: tuple[torch.Tensor, torch.cuda.Event, torch.Tensor],
    ) -> torch.Tensor:
        """Synchronize compute stream with a prefetched H2D reload and recycle host buffer."""
        dst, reload_done, host_raw = prefetched
        torch.cuda.current_stream(self.device).wait_event(reload_done)
        self._reap_completed_d2h()
        self._release_host_buffer(host_raw)
        return dst

    def reload_tensor(
        self,
        handle: tuple[torch.Tensor, torch.Size, torch.dtype, torch.cuda.Event],
    ) -> torch.Tensor:
        """Asynchronously reload tensor into a compute-stream GPU buffer using explicit CUDA events."""
        return self.finish_reload(self.start_reload(handle))

    def close(self) -> None:
        self._inflight_d2h.clear()
        self._free_bins.clear()
        self._bin_sizes.clear()


class BucketedGradSync:
    """Fixed-size bucketed ring AllReduce for shared or replicated parameter gradients."""

    def __init__(
        self,
        device: torch.device,
        group: dist.ProcessGroup,
        bucket_mb: int = 256,
    ) -> None:
        self.device = device
        self.group = group
        self.bucket_bytes = bucket_mb * (1 << 20)
        self.comm_stream = torch.cuda.Stream(device=device)

    def sync_parameters(self, params: list[torch.nn.Parameter]) -> None:
        """Synchronize gradients in bounded buckets without persistent full-model flat buffers."""
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return
        if dist.get_world_size(self.group) <= 1:
            return

        by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
        for g in grads:
            by_dtype.setdefault(g.dtype, []).append(g)

        compute_stream = torch.cuda.current_stream(self.device)
        ready_ev = torch.cuda.Event()
        ready_ev.record(compute_stream)

        with torch.cuda.stream(self.comm_stream):
            self.comm_stream.wait_event(ready_ev)
            for dtype, g_list in by_dtype.items():
                elem_size = g_list[0].element_size()
                max_elems = max(1, self.bucket_bytes // elem_size)
                bucket: list[torch.Tensor] = []
                cur_elems = 0
                for g in g_list:
                    ne = g.numel()
                    if bucket and cur_elems + ne > max_elems:
                        self._allreduce_bucket(bucket, cur_elems, dtype)
                        bucket = []
                        cur_elems = 0
                    bucket.append(g)
                    cur_elems += ne
                if bucket:
                    self._allreduce_bucket(bucket, cur_elems, dtype)
            done_ev = torch.cuda.Event()
            done_ev.record(self.comm_stream)

        compute_stream.wait_event(done_ev)

    def _allreduce_bucket(
        self,
        grads: list[torch.Tensor],
        total_elems: int,
        dtype: torch.dtype,
    ) -> None:
        flat = torch.empty(total_elems, dtype=dtype, device=self.device)
        offset = 0
        for g in grads:
            ne = g.numel()
            flat[offset : offset + ne].copy_(g.reshape(-1))
            offset += ne
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=self.group)
        offset = 0
        for g in grads:
            ne = g.numel()
            g.copy_(flat[offset : offset + ne].view_as(g))
            offset += ne


class HybridTransport:
    """Unified batched async P2P, Host PCIe offload, and bounded bucketed sync transport."""

    def __init__(
        self,
        device: torch.device,
        group: dist.ProcessGroup,
        cfg: TransportConfig,
        comm_bucket_mb: int = 256,
    ) -> None:
        self.device = device
        self.group = group
        self.cfg = cfg
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.comm_stream = torch.cuda.Stream(device=device)
        self.host_pool = PinnedHostOffloadPool(device, max_bins=cfg.max_pinned_host_bins)
        self.grad_sync = BucketedGradSync(device, group, bucket_mb=comm_bucket_mb)

    def isend(self, tensor: torch.Tensor, dst: int, tag: int = 0) -> dist.Work:
        """Issue batched non-blocking P2P send on the dedicated comm stream."""
        compute_stream = torch.cuda.current_stream(self.device)
        ev = torch.cuda.Event()
        ev.record(compute_stream)
        contig = tensor.contiguous()
        with torch.cuda.stream(self.comm_stream):
            self.comm_stream.wait_event(ev)
            works = dist.batch_isend_irecv(
                [dist.P2POp(dist.isend, contig, dst, group=self.group, tag=tag)]
            )
        return works[0]

    def irecv(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        src: int,
        tag: int = 0,
    ) -> tuple[torch.Tensor, dist.Work]:
        """Issue batched non-blocking P2P recv into a compute-stream-allocated tensor."""
        buf = torch.empty(shape, dtype=dtype, device=self.device)
        compute_stream = torch.cuda.current_stream(self.device)
        ev = torch.cuda.Event()
        ev.record(compute_stream)
        with torch.cuda.stream(self.comm_stream):
            self.comm_stream.wait_event(ev)
            works = dist.batch_isend_irecv(
                [dist.P2POp(dist.irecv, buf, src, group=self.group, tag=tag)]
            )
        return buf, works[0]

    def wait_recv(self, work: dist.Work) -> None:
        """Synchronize compute stream with completed recv via CUDA event (zero host stall)."""
        work.wait()
        done_ev = torch.cuda.Event()
        done_ev.record(self.comm_stream)
        torch.cuda.current_stream(self.device).wait_event(done_ev)

    def close(self) -> None:
        self.host_pool.close()
