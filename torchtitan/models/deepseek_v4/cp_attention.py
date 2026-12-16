# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Context-parallel variants of the DeepSeek V4 sparse attentions.

Each rank holds one contiguous shard of the packed sequence. Queries stay local;
hidden states are all-gathered once per attention layer. From them every rank builds
the compressed keys of the whole sequence, and the uncompressed keys that its sliding
windows reach. Gathering compressed keys instead would not
be enough: a compression group can start on one rank and end on the next.

Example: CP=2, 8 tokens, one document, window 3. Rank 1 owns queries 4..7::

    queries                      4 5 6 7
    uncompressed keys     2 3  | 4 5 6 7     window of query 4 starts at key 2
    rows given to the     . .  | 4 5 6 7     "." is a zero query whose output
    kernel                                   is dropped

``gather_attn`` pairs query row ``i`` with window key row ``i``, so the dummy rows
are what lets a rank's first queries reach back onto the previous rank.
"""

# Shape suffixes: T = tokens, H = heads, D = head width, K = selected slots,
# S = compressed pool size.

from dataclasses import dataclass, replace

import torch
import torch.distributed as dist
import torch_remat as remat

from torchtitan.distributed.context_parallel import cp_all_gather_tensors
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.attention.cp_attention import CPInnerAttention

from .attention import (
    CompressedSparseAttention,
    DeepSeekV4CompressedSparseAttentionMetadata,
    DSV4InnerAttention,
    HeavilyCompressedAttention,
    KeyInputs,
    SlidingWindowAttention,
)

__all__ = [
    "ContextParallelCompressedSparseAttention",
    "ContextParallelHeavilyCompressedAttention",
    "ContextParallelSlidingWindowAttention",
]


def _cp_rank() -> int:
    cp_group = spmd_mesh_group(MeshAxisName.CP)
    if cp_group is None:
        raise RuntimeError("CP attention requires an active multi-rank CP mesh axis.")
    return dist.get_rank(cp_group)


class _ContextParallelSparseAttention(
    CPInnerAttention[
        DeepSeekV4CompressedSparseAttentionMetadata,
        DeepSeekV4CompressedSparseAttentionMetadata,
    ],
    DSV4InnerAttention,
):
    """Local queries against keys built from the all-gathered sequence."""

    @dataclass(kw_only=True, slots=True)
    class Config(CPInnerAttention.Config, DSV4InnerAttention.Config):
        def build_attention_metadata(
            self, positions: torch.Tensor, **kwargs
        ) -> DeepSeekV4CompressedSparseAttentionMetadata:
            metadata = super(
                _ContextParallelSparseAttention.Config, self
            ).build_attention_metadata(positions, **kwargs)
            return replace(metadata, positions_full=positions)

    @staticmethod
    def prepare_cp_metadata(
        attention_metadata: DeepSeekV4CompressedSparseAttentionMetadata,
        *,
        permutation: torch.Tensor | None,
    ) -> DeepSeekV4CompressedSparseAttentionMetadata:
        """Restrict the query side to this rank; keys keep the global offsets."""
        # Decoder permutes tokens only for models with a full attention.
        assert permutation is None
        cp_group = spmd_mesh_group(MeshAxisName.CP)
        assert cp_group is not None
        positions_full = attention_metadata.positions_full
        assert positions_full is not None
        num_queries = positions_full.size(0) // cp_group.size()
        start = _cp_rank() * num_queries
        end = start + num_queries
        cu_seq = attention_metadata.cu_seq_k
        causal_indices = attention_metadata.compressed_causal_indices
        return replace(
            attention_metadata,
            cu_seq_q=cu_seq.clamp(min=start, max=end) - start,
            compressed_causal_indices=(
                None if causal_indices is None else causal_indices[start:end]
            ),
            seqused_k=(cu_seq[1:].clamp(max=end) - cu_seq[:-1]).clamp(min=0),
        )

    def gather_key_inputs(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        attention_metadata: DeepSeekV4CompressedSparseAttentionMetadata,
    ) -> KeyInputs:
        del positions
        (x_full,) = remat.region(
            cp_all_gather_tensors,
            self.remat_region_name("cp_all_gather"),
            recompute=self.remat_should_recompute("cp_all_gather"),
        )((x,), reduce_dtype=torch.float32)
        positions_full = attention_metadata.positions_full
        assert positions_full is not None
        kv_start, q_end = self._window_range(x.size(0))
        return KeyInputs(
            x_full,
            positions_full,
            x_full[kv_start:q_end],
            positions_full[kv_start:q_end],
        )

    def _window_range(self, num_queries: int) -> tuple[int, int]:
        """Return the tokens that this rank's sliding windows reach."""
        q_start = _cp_rank() * num_queries
        return max(0, q_start - self.window_size + 1), q_start + num_queries

    def _run_kernel(
        self,
        q_THD: torch.Tensor,
        swa_k_TD: torch.Tensor,
        cmp_k_SD: torch.Tensor,
        cmp_topk_TK: torch.Tensor,
        attn_sink: torch.Tensor,
        attention_metadata: DeepSeekV4CompressedSparseAttentionMetadata,
        *,
        return_lse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        kv_start, q_end = self._window_range(q_THD.size(0))
        num_dummy = swa_k_TD.size(0) - q_THD.size(0)
        out_THD, lse_TH = super()._run_kernel(
            torch.cat([q_THD.new_zeros(num_dummy, *q_THD.shape[1:]), q_THD]),
            swa_k_TD,
            cmp_k_SD,
            torch.cat(
                [
                    cmp_topk_TK.new_full((num_dummy, cmp_topk_TK.size(1)), -1),
                    cmp_topk_TK,
                ]
            ),
            attn_sink,
            replace(
                attention_metadata,
                cu_seq_q=attention_metadata.cu_seq_k.clamp(min=kv_start, max=q_end)
                - kv_start,
            ),
            return_lse=return_lse,
        )
        return out_THD[num_dummy:], None if lse_TH is None else lse_TH[num_dummy:]


class ContextParallelSlidingWindowAttention(
    _ContextParallelSparseAttention, SlidingWindowAttention
):
    @dataclass(kw_only=True, slots=True)
    class Config(_ContextParallelSparseAttention.Config, SlidingWindowAttention.Config):
        pass


class ContextParallelHeavilyCompressedAttention(
    _ContextParallelSparseAttention, HeavilyCompressedAttention
):
    @dataclass(kw_only=True, slots=True)
    class Config(
        _ContextParallelSparseAttention.Config, HeavilyCompressedAttention.Config
    ):
        pass


class ContextParallelCompressedSparseAttention(
    _ContextParallelSparseAttention, CompressedSparseAttention
):
    @dataclass(kw_only=True, slots=True)
    class Config(
        _ContextParallelSparseAttention.Config, CompressedSparseAttention.Config
    ):
        pass
