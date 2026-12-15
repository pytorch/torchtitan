# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A value with its tensors from one rank of a torch.distributed process group to the group's
other ranks, over the group's backend (NCCL or gloo); `rdma_object` instead lets one process read
another's registered bytes over NIXL."""

from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist


def broadcast_object_and_tensors(
    value: Any = None,
    tensors: Sequence[torch.Tensor] = (),
    *,
    group: dist.ProcessGroup,
    device: torch.device,
) -> tuple[Any, list[torch.Tensor]]:
    """Send `value` and `tensors` from rank 0 of `group` to its other ranks, which pass neither.
    Every rank returns the value and the tensors, on `device`.

    The value goes by `broadcast_object_list`, with the tensors' shapes and dtypes; then each
    tensor goes by its own `dist.broadcast` (NCCL on GPU, so `device` is this rank's GPU).
    Separate broadcasts need no host copy into one flat buffer.

        rank 0:       (value, [shapes, dtypes]) -> broadcast tensor 0 -> broadcast tensor 1 ...
        other ranks:  receive value, shapes   -> empty tensor 0, receive -> ...
    """
    is_source = dist.get_rank(group) == 0
    message = [value, [(tensor.shape, tensor.dtype) for tensor in tensors]]
    dist.broadcast_object_list(message, group=group, group_src=0)
    value, layouts = message
    received = []
    for index, (shape, dtype) in enumerate(layouts):
        tensor = (
            tensors[index].to(device, non_blocking=True)
            if is_source
            else torch.empty(shape, dtype=dtype, device=device)
        )
        dist.broadcast(tensor, group=group, group_src=0)
        received.append(tensor)
    return value, received
