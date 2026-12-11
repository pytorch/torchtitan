# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any, cast, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

if TYPE_CHECKING:
    from torch._C._distributed_c10d import ProcessGroupNCCL2, Window


class _RmaPlanExchange(TorchFunctionMode):
    """Replace synchronous tensor gather/scatter on this load's private group."""

    def __init__(self, group: dist.ProcessGroup, slots: torch.Tensor, window: "Window"):
        super().__init__()
        self.group = group
        self.slots = slots
        self.window = window

    def __torch_function__(self, func, types, args: tuple = (), kwargs=None) -> Any:
        kwargs = kwargs or {}
        if (
            func not in (dist.gather, dist.scatter)
            or kwargs.get("group") is not self.group
            or kwargs.get("async_op")
        ):
            return func(*args, **kwargs)

        # DCP has already serialized and padded these tensors to equal sizes.
        # The group contains the whole world, so global and group ranks agree.
        gather = func is dist.gather
        local = args[0].view(-1).view(torch.uint8)
        root_key = "dst" if gather else "src"
        root = kwargs.get("group_" + root_key)
        if root is None:
            root = kwargs.get(root_key) or 0
        rank = self.group.rank()
        peers = kwargs["gather_list" if gather else "scatter_list"]
        width = self.slots.size(1)
        for offset in range(0, local.numel(), width):
            chunk = local[offset : offset + width]
            count = chunk.numel()
            if rank == root:
                for peer, tensor in enumerate(peers):
                    peer_chunk = tensor.view(-1).view(torch.uint8)[
                        offset : offset + count
                    ]
                    slot = self.slots[peer, :count]
                    if gather:
                        if peer != root:
                            self.window.wait_signal(peer, async_op=False)
                        peer_chunk.copy_(chunk if peer == root else slot)
                    elif peer == root:
                        chunk.copy_(peer_chunk)
                    else:
                        slot.copy_(peer_chunk)
                        self.window.put(slot, peer, peer * width, async_op=False)
            elif gather:
                slot = self.slots[rank, :count]
                slot.copy_(chunk)
                self.window.put(slot, root, rank * width, async_op=False)
            else:
                self.window.wait_signal(root, async_op=False)
                chunk.copy_(self.slots[rank, :count])

            # No peer may overwrite a slot before its consumer finishes copying.
            dist.barrier(group=self.group)
        return None


@contextmanager
def _rma_mode(group: dist.ProcessGroup, device: torch.device) -> Iterator[None]:
    # TODO: use public c10d RMA APIs when available (https://github.com/pytorch/pytorch/issues/151965).
    if not hasattr(dist, "_supports_window") or not dist._supports_window(group):
        raise RuntimeError(
            "NCCL RMA requires PyTorch NCCL2 with one-sided window support"
        )
    nccl = cast("ProcessGroupNCCL2", dist.get_backend_impl(group, device=device))
    pool = torch.cuda.MemPool(nccl.mem_allocator)
    nccl.register_mem_pool(pool, symm=True)
    try:
        # Bound the additional staging buffer independently of the size of DCP's plans.
        size = group.size()
        width = max(1, (4 * 1024 * 1024) // size)
        with torch.cuda.use_mem_pool(pool):
            slots = torch.empty((size, width), dtype=torch.uint8, device=device)
        window = dist._new_window(slots, group)
        try:
            with _RmaPlanExchange(group, slots, window):
                yield
        finally:
            torch.cuda.current_stream(device).synchronize()
            window.tensor_deregister()
    finally:
        nccl.deregister_mem_pool(pool)


@contextmanager
def load_metadata_group(backend: str) -> Iterator[dist.ProcessGroup | None]:
    if backend == "default" or not dist.is_initialized() or dist.get_world_size() == 1:
        yield None
        return

    if "fake" in dist.get_backend_config():
        raise ValueError(
            "An explicit load metadata backend requires real distributed ranks"
        )
    device = None
    if backend == "nccl_rma":
        if not dist.is_nccl_available() or not torch.cuda.is_available():
            raise RuntimeError("NCCL RMA load metadata requires CUDA and NCCL")
        device = torch.device("cuda", torch.cuda.current_device())
        backend = "nccl"
    elif backend != "gloo" or not dist.is_gloo_available():
        raise RuntimeError(f"Unavailable DCP load metadata backend: {backend}")

    group = cast(dist.ProcessGroup, dist.new_group(backend=backend, device_id=device))
    try:
        with _rma_mode(group, device) if device is not None else nullcontext():
            yield group
    finally:
        dist.destroy_process_group(group)
