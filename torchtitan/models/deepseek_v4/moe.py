# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    spmd_dense_mesh,
    spmd_mesh_group,
    spmd_sparse_mesh,
)
from torchtitan.models.common.moe import TokenChoiceTopKRouter


def _build_hash_routing_table(
    vocab_size: int,
    num_experts: int,
    top_k: int,
    device=None,
    chunk_size: int = 8192,
) -> torch.Tensor:
    if top_k > num_experts:
        raise ValueError(f"top_k ({top_k}) must be <= num_experts ({num_experts})")
    tid2eid = torch.empty((vocab_size, top_k), dtype=torch.long, device=device)
    for start in range(0, vocab_size, chunk_size):
        end = min(start + chunk_size, vocab_size)
        tid2eid[start:end] = (
            torch.rand((end - start, num_experts), device=device)
            .topk(top_k, dim=-1)
            .indices
        )
    return tid2eid


class DeepSeekV4Router(TokenChoiceTopKRouter):
    """DeepSeek V4 router with optional hash-based expert selection."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        vocab_size: int
        n_hash_layers: int = 3
        layer_id: int = 0

    def __init__(self, config: Config):
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.n_hash_layers = config.n_hash_layers
        self.layer_id = config.layer_id
        self.hash = config.layer_id < config.n_hash_layers
        if self.hash:
            self.register_buffer(
                "tid2eid",
                _build_hash_routing_table(
                    self.vocab_size,
                    self.num_experts,
                    self.top_k,
                ),
                persistent=True,
            )

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None):
        super()._init_self_buffers(buffer_device=buffer_device)
        if self.hash:
            if buffer_device is None:
                buffer_device = self.tid2eid.device
            # The build below takes the device explicitly; no default-device
            # context switch is needed here.
            self.tid2eid = _build_hash_routing_table(
                self.vocab_size,
                self.num_experts,
                self.top_k,
                device=buffer_device,
            )
            # The routing table is replicated across data-parallel ranks. With
            # distinct seeds along dp_shard (required for CPU offload), local
            # draws differ per rank, so replicate rank 0's table across the DP
            # group after initialization.
            dp_group = spmd_mesh_group(MeshAxisName.DP)
            if (
                dp_group is not None
                and dist.is_initialized()
                and spmd_dense_mesh().device_type == torch.device(buffer_device).type
            ):
                dist.broadcast(
                    self.tid2eid,
                    src=dist.get_global_rank(dp_group, 0),
                    group=dp_group,
                )

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        *,
        input_ids_T: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        if self.hash:
            if input_ids_T is None:
                raise ValueError(
                    "input_ids_T is required for DeepSeek V4 hash routing."
                )
            # Hash routing must index the same TP token shard as scores_TE.
            tp_group = spmd_mesh_group(MeshAxisName.TP)
            if spmd_sparse_mesh() is not None and tp_group is not None:
                input_ids_T = spmd.redistribute(
                    input_ids_T,
                    tp_group,
                    src=spmd.R,
                    dst=spmd.S(0),
                    backward_options={"op_dtype": input_ids_T.dtype},
                )
            return self.tid2eid.to(input_ids_T.device)[input_ids_T]
        return super()._select_experts(
            scores_TE,
            expert_bias_E,
            **router_kwargs,
        )
