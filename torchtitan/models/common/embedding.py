# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from spmd_types import SpmdType

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_dense_sp_enabled, spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.base.sharding import state_shard_axis
from torchtitan.models.common.decoder_sharding import (
    dense_activation_placement,
    token_id_placement,
)

DP = MeshAxisName.DP
CP = MeshAxisName.CP
TP = MeshAxisName.TP

# Types of the masked lookup for each vocab axis. Every rank of the vocab axis
# reads the same token ids; a CP lookup reads those of the whole CP group. The
# output is Partial over the vocab axis.
_TOKEN_IDS = {
    TP: token_id_placement(),
    CP: SpmdType({DP: spmd.V, CP: spmd.I}, partition_spec=spmd.PartitionSpec(DP)),
}
_PARTIAL_OUTPUT = {
    TP: dense_activation_placement(tp=spmd.P, cp=spmd.S(0)),
    CP: SpmdType({DP: spmd.V, CP: spmd.P}, partition_spec=spmd.PartitionSpec(DP, None)),
}


class VocabParallelEmbedding(nn.Embedding, Module):
    """Token embedding whose weight may be vocab-sharded over one mesh axis.

    The vocab axis is the mesh axis that shards weight dim 0 in the sharding
    config. Each rank looks up only the token ids in its vocab shard, which
    gives an output that is ``Partial`` over the vocab axis, and reduces it:

    - TP: ``Partial -> Shard(0)`` is a reduce-scatter under sequence
      parallelism, and ``Partial -> Invariant`` is an all-reduce without it.
    - CP: CP shards the token ids, so they are all-gathered first, and
      ``Partial -> Shard(0)`` reduce-scatters the output back to the local
      tokens.

    Without a vocab axis of size > 1, it is a plain embedding lookup.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_embeddings: int
        embedding_dim: int
        padding_idx: int | None = None

    def __init__(self, config: Config):
        super().__init__(
            config.num_embeddings, config.embedding_dim, padding_idx=config.padding_idx
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        vocab_axis = state_shard_axis(self._sharding_config, "weight", dim=0)
        if vocab_axis is None or (group := spmd_mesh_group(vocab_axis)) is None:
            return F.embedding(
                input,
                self.weight,
                self.padding_idx,
                self.max_norm,
                self.norm_type,
                self.scale_grad_by_freq,
                self.sparse,
            )
        if vocab_axis == CP:
            # NOTE: this gather undoes the CP split of preprocess_inputs.
            # Skipping that split for the token ids saves too little to measure.
            # Token ids have no gradient, so they gather to CP-invariant.
            input = spmd.redistribute(input, group, src=spmd.S(0), dst=spmd.I)
            dst = spmd.S(0)
        else:
            dst = spmd.S(0) if spmd_dense_sp_enabled() else spmd.I
        output = _LOCAL_LOOKUP_VOCAB_SHARD[vocab_axis](self, input, group)
        return spmd.redistribute(
            output,
            group,
            src=spmd.P,
            dst=dst,
            backward_options={"op_dtype": output.dtype},
        )

    def _lookup_vocab_shard(
        self, input: torch.Tensor, vocab_group: dist.ProcessGroup
    ) -> torch.Tensor:
        """Return this rank's partial lookup over ``vocab_group``: the embeddings
        of the tokens in its vocab shard, and zeros for every other token."""
        num_shards = dist.get_world_size(vocab_group)
        chunk_size = (self.num_embeddings + num_shards - 1) // num_shards
        offset = dist.get_rank(vocab_group) * chunk_size
        mask = (input >= offset) & (input < offset + self.weight.shape[0])
        local_input = (input - offset).clamp(0, self.weight.shape[0] - 1)
        # padding_idx is global; only its owning shard should suppress gradients.
        local_padding_idx = None
        if (
            self.padding_idx is not None
            and offset <= self.padding_idx < offset + self.weight.shape[0]
        ):
            local_padding_idx = self.padding_idx - offset
        out = F.embedding(
            local_input,
            self.weight,
            local_padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )
        return out * mask.unsqueeze(-1).to(out.dtype)


# The masked lookup indexes the vocab shard with bare tensor arithmetic, so it
# runs as a local region.
_LOCAL_LOOKUP_VOCAB_SHARD = {
    axis: spmd.local_map(
        in_types=(None, (ids.local_type, ids.partition_spec), None),
        out_types=(
            _PARTIAL_OUTPUT[axis].local_type,
            _PARTIAL_OUTPUT[axis].partition_spec,
        ),
    )(VocabParallelEmbedding._lookup_vocab_shard)
    for axis, ids in _TOKEN_IDS.items()
}


__all__ = ["VocabParallelEmbedding"]
