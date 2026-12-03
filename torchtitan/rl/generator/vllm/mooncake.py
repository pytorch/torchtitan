# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adapt vLLM's MooncakeStoreConnector to external-launcher TP groups.

Each rank runs its own scheduler; KVOffloadScheduler (``kv_offload_scheduler.py``)
keeps their request order and transfer completions in sync. This adapter adds
the Mooncake-specific pieces:

- Lookup: only the TP leader queries the Store (its lookup checks every TP
  shard) and broadcasts the result and LoadSpec, so all ranks allocate and load
  the same blocks.

TODO(acisseJZhong): with external_launcher, vLLM has no shared TP lookup result,
so this adapter uses private connector members:
https://github.com/vllm-project/vllm/issues/69786
"""

from typing import Any

import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import (
    MooncakeStoreConnector as VllmMooncakeStoreConnector,
)
from vllm.v1.request import Request


class MooncakeStoreConnector(VllmMooncakeStoreConnector):
    """MooncakeStoreConnector with TP-leader lookups."""

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        group = get_tp_group()
        if group.world_size == 1:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        # Publish the leader's whole result, including pending status and the
        # partial-hit LoadSpec. Upstream reports lookup failures as a miss.
        payload: list[Any] = [None]
        if group.rank_in_group == 0:
            result = super().get_num_new_matched_tokens(request, num_computed_tokens)
            payload[0] = (
                result,
                self.connector_scheduler.load_specs.get(request.request_id),
            )
        dist.broadcast_object_list(payload, src=group.ranks[0], group=group.cpu_group)
        result, load_spec = payload[0]
        # Mirror the leader exactly, including a spec it dropped after an earlier hit.
        if load_spec is None:
            self.connector_scheduler.load_specs.pop(request.request_id, None)
        else:
            self.connector_scheduler.load_specs[request.request_id] = load_spec
        return result
