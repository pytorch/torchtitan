# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Context-parallel attention kernels.

Tensor suffixes: ``T`` tokens, ``H`` heads, ``K`` qk head dim, ``V`` v head dim.
"""

from abc import ABC, abstractmethod
from bisect import bisect_left
from dataclasses import dataclass, fields, replace
from typing import Generic, Literal, TYPE_CHECKING, TypeVar
from weakref import WeakValueDictionary

import spmd_types as spmd

import torch
import torch.distributed as dist
import torch_remat as remat
from torch.export import register_dataclass

from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed.context_parallel import (
    cp_all_gather_tensors,
    cp_query_ranges,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group

from .attention import (
    create_attention_mask,
    FlexAttentionMetadata,
    FlexInnerAttention,
    InnerAttention,
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenAttentionMetadata,
    VarlenInnerAttention,
)

if TYPE_CHECKING:
    from attn_gym.distributed.selective_gather import (
        BlockExchangePlan,
        CopyEngineBlockExchange,
    )

__all__ = [
    "CPInnerAttention",
    "AllGatherKVFlex",
    "AllGatherKVVarlen",
    "AllGatherKVFlexInnerAttention",
    "AllGatherKVSlidingWindowFlexInnerAttention",
    "AllGatherKVSlidingWindowVarlenInnerAttention",
    "AllGatherKVVarlenInnerAttention",
    "SelectiveGatherKVSlidingWindowVarlenInnerAttention",
    "Ulysses",
    "UlyssesInnerAttention",
    "UlyssesFlexInnerAttention",
    "UlyssesSlidingWindowFlexInnerAttention",
    "UlyssesSlidingWindowVarlenInnerAttention",
    "UlyssesVarlenInnerAttention",
]

_TOKEN_DIM = 0
_HEAD_DIM = 1

_GlobalAttentionMetadataT = TypeVar("_GlobalAttentionMetadataT")
_LocalAttentionMetadataT = TypeVar("_LocalAttentionMetadataT")
_VarlenMetadataT = TypeVar("_VarlenMetadataT", bound=VarlenAttentionMetadata)


class CPInnerAttention(
    InnerAttention,
    ABC,
    Generic[_GlobalAttentionMetadataT, _LocalAttentionMetadataT],
):
    """Inner attention that owns CP execution and metadata preparation.

    Subclasses implement the CP attention algorithm and prepare its context
    metadata for rank-local execution.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        pass

    @staticmethod
    @abstractmethod
    def prepare_cp_metadata(
        attention_metadata: _GlobalAttentionMetadataT,
        *,
        permutation: torch.Tensor | None,
    ) -> _LocalAttentionMetadataT:
        """Prepare this backend's metadata for rank-local CP execution."""
        raise NotImplementedError


class AllGatherKVFlex(CPInnerAttention[FlexAttentionMetadata, FlexAttentionMetadata]):
    """Base for K/V all-gather CP attention using FlexAttention masks."""

    @dataclass(kw_only=True, slots=True)
    class Config(CPInnerAttention.Config):
        pass

    @staticmethod
    def prepare_cp_metadata(
        attention_metadata: FlexAttentionMetadata,
        *,
        permutation: torch.Tensor | None,
    ) -> FlexAttentionMetadata:
        """Prepare a rank-local BlockMask for K/V all-gather CP.

        The returned mask covers the current rank's Q shard and the global K/V
        sequence. Its mask function maps local Q and global K/V positions from
        the permuted sequence back to their original global indices before
        applying the input mask function. The input block size and full-block
        representation are preserved.

        Args:
            attention_metadata: BlockMask for the unsharded global sequence.
            permutation: Global token permutation applied before CP sharding,
                with shape ``[1, seq_len]`` or ``[batch, seq_len]``. ``None``
                selects contiguous sharding without token reordering.

        Returns:
            A local-Q/global-KV BlockMask for the current CP rank.

        Raises:
            NotImplementedError: If the global Q length cannot be evenly
                divided into complete Q blocks across CP ranks.
            ValueError: If ``permutation`` has an invalid shape or sequence
                length.
        """
        block_mask = attention_metadata
        global_q_len, global_kv_len = block_mask.seq_lengths
        cp_group = spmd_mesh_group(MeshAxisName.CP)
        if cp_group is None:
            raise RuntimeError(
                "CP metadata preparation requires an active multi-rank CP mesh axis."
            )
        cp_size = cp_group.size()
        cp_rank = dist.get_rank(cp_group)
        q_block_size, _ = block_mask.BLOCK_SIZE
        if global_q_len % (cp_size * q_block_size) != 0:
            raise NotImplementedError(
                f"Global Q length ({global_q_len}) must be divisible by CP size "
                f"({cp_size}) * Q block size ({q_block_size})."
            )

        if permutation is not None:
            if permutation.ndim != 2:
                raise ValueError(
                    "CP permutation must have shape [1, seq_len] or "
                    f"[batch, seq_len], but got {tuple(permutation.shape)}."
                )
            if permutation.shape[1] != global_q_len:
                raise ValueError(
                    f"CP permutation length ({permutation.shape[1]}) must match "
                    f"global Q length ({global_q_len})."
                )

        local_q_len = global_q_len // cp_size
        mask_mod = block_mask.mask_mod

        def _unpermute_idx(
            batch_idx: torch.Tensor, post_permutation_idx: torch.Tensor
        ) -> torch.Tensor:
            if permutation is None:
                return post_permutation_idx
            if permutation.shape[0] == 1:
                return permutation[0][post_permutation_idx]
            return permutation[batch_idx][post_permutation_idx]

        def _local_q_idx_to_global_q_idx(local_q_idx: torch.Tensor) -> torch.Tensor:
            local_block_idx, local_block_offset = (
                local_q_idx // q_block_size,
                local_q_idx % q_block_size,
            )
            num_local_blocks = local_q_len // q_block_size
            global_block_idx = num_local_blocks * cp_rank + local_block_idx
            return global_block_idx * q_block_size + local_block_offset

        def _local_mask_mod(
            batch_idx: torch.Tensor,
            head_idx: torch.Tensor,
            local_q_idx: torch.Tensor,
            global_kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            # The original mask_mod expects indices in the pre-permutation order.
            return mask_mod(
                batch_idx,
                head_idx,
                _unpermute_idx(
                    batch_idx,
                    _local_q_idx_to_global_q_idx(local_q_idx),
                ),
                _unpermute_idx(batch_idx, global_kv_idx),
            )

        return create_attention_mask(
            _local_mask_mod,
            block_mask.kv_num_blocks.shape[0],
            block_mask.kv_num_blocks.shape[1],
            local_q_len,
            global_kv_len,
            device=block_mask.kv_num_blocks.device,
            BLOCK_SIZE=block_mask.BLOCK_SIZE,
            # Preserve whether the global mask stores full blocks separately.
            separate_full_blocks=block_mask.full_kv_num_blocks is not None,
            # Preserve the dQ write-order metadata of the deterministic FLASH backward.
            compute_dq_write_order=block_mask.dq_write_order is not None,
        )


class AllGatherKVFlexInnerAttention(
    AllGatherKVFlex,
    FlexInnerAttention,
):
    """FlexInnerAttention with sharded Q and all-gathered K/V."""

    @dataclass(kw_only=True, slots=True)
    class Config(
        AllGatherKVFlex.Config,
        FlexInnerAttention.Config,
    ):
        reduce_dtype: Literal["float32", "bfloat16"] = "float32"
        """Dtype of the backward reduce-scatter."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.reduce_dtype = TORCH_DTYPE_MAP[config.reduce_dtype]

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        k_THK, v_THV = cp_all_gather_tensors(
            (k_THK, v_THV), reduce_dtype=self.reduce_dtype
        )
        return super().forward(q_THK, k_THK, v_THV, **kwargs)


class AllGatherKVSlidingWindowFlexInnerAttention(
    AllGatherKVFlex, SlidingWindowFlexInnerAttention
):
    """SlidingWindowFlexInnerAttention with sharded Q and all-gathered K/V."""

    @dataclass(kw_only=True, slots=True)
    class Config(
        AllGatherKVFlex.Config,
        SlidingWindowFlexInnerAttention.Config,
    ):
        reduce_dtype: Literal["float32", "bfloat16"] = "float32"
        """Dtype of the backward reduce-scatter."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.reduce_dtype = TORCH_DTYPE_MAP[config.reduce_dtype]

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        k_THK, v_THV = cp_all_gather_tensors(
            (k_THK, v_THV), reduce_dtype=self.reduce_dtype
        )
        return super().forward(q_THK, k_THK, v_THV, **kwargs)


@dataclass(frozen=True, slots=True, kw_only=True)
class AllGatherKVVarlenAttentionMetadata(VarlenAttentionMetadata):
    """Varlen offsets for K/V all-gather CP.

    Without a load balancer, the offsets are global. With head-tail, they
    describe one call over this rank's Q runs (``_head_tail_varlen_metadata``),
    and ``kv_index`` selects that call's K/V rows from the all-gathered K/V.
    """

    kv_index: torch.Tensor | None


register_dataclass(AllGatherKVVarlenAttentionMetadata)


def _validate_varlen_cp_metadata(
    metadata: VarlenAttentionMetadata,
    *,
    permutation: torch.Tensor | None,
) -> None:
    if not isinstance(metadata, VarlenAttentionMetadata):
        raise ValueError(
            "K/V varlen CP requires VarlenAttentionMetadata, "
            f"but got {type(metadata).__name__}."
        )
    left, right = metadata.window_size
    if right != 0 or left < -1:
        raise ValueError("K/V varlen CP requires a causal window.")
    if metadata.cu_seq_k is not metadata.cu_seq_q:
        raise ValueError("K/V varlen CP supports only self-attention.")
    if permutation is not None and (permutation.ndim != 2 or permutation.shape[0] != 1):
        raise ValueError(
            "Head-tail varlen CP requires a permutation with shape (1, seq_len)."
        )


def _chunk_varlen_metadata(
    varlen_metadata: VarlenAttentionMetadata,
    *,
    q_start: int,
    end: int,
    kv_start: int,
) -> VarlenAttentionMetadata:
    """Describe one fixed query chunk and its contiguous K/V range."""
    global_cu_seq = varlen_metadata.cu_seq_q
    if spmd.is_type_checking():
        # Document offsets vary across DP but are shared across CP and TP.
        spmd.assert_type(
            global_cu_seq,
            spmd.R,
            {MeshAxisName.DP: spmd.V},
            partition_spec=spmd.PartitionSpec(MeshAxisName.DP),
        )
    cu_seq_q = global_cu_seq.clamp(min=q_start, max=end) - q_start
    cu_seq_k = global_cu_seq.clamp(min=kv_start, max=end) - kv_start
    if spmd.is_type_checking():
        # cu_seq_q and cu_seq_k have different values across CP ranks.
        for cu_seq in (cu_seq_q, cu_seq_k):
            spmd.mutate_type(cu_seq, MeshAxisName.CP, src=spmd.R, dst=spmd.V)
    chunk_len = end - q_start
    return VarlenAttentionMetadata(
        cu_seq_q=cu_seq_q,
        cu_seq_k=cu_seq_k,
        max_q=min(varlen_metadata.max_q, chunk_len),
        max_k=min(varlen_metadata.max_k, end - kv_start),
        window_size=varlen_metadata.window_size,
    )


def _lookback(metadata: VarlenAttentionMetadata) -> int:
    """Return how many earlier keys a query may need."""
    left = metadata.window_size[0]
    # A query needs at most one document length of earlier keys.
    return metadata.max_k if left == -1 else min(left, metadata.max_k)


def _head_tail_runs(
    global_tokens: int,
    cp_size: int,
    cp_rank: int,
    *,
    metadata: VarlenAttentionMetadata,
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Return this rank's head-tail Q runs and the K/V start of each run.

    The middle rank's head and tail are adjacent and become one run.
    """
    runs = cp_query_ranges(global_tokens, cp_size, cp_rank, head_tail=True)
    if runs[0][1] == runs[1][0]:
        runs = ((runs[0][0], runs[1][1]),)
    lookback = _lookback(metadata)
    return runs, tuple(max(0, start - lookback) for start, _ in runs)


def _head_tail_varlen_metadata(
    metadata: VarlenAttentionMetadata,
    *,
    runs: tuple[tuple[int, int], ...],
    kv_starts: tuple[int, ...],
) -> tuple[VarlenAttentionMetadata, torch.Tensor]:
    """Describe one varlen call over all of this rank's Q runs.

    Local Q holds the runs back to back. So does the call's K/V: run ``i``
    holds global tokens ``[kv_starts[i], end_i)``. Each run has one segment
    without queries, from its K/V start to its first document with queries,
    then one segment per document with queries. Every K/V row stays in a
    segment, so the kernel writes zeros to unused dK/dV rows. Unused segment
    slots move to the end with zero length, so the segment count is static:
    ``num_documents + 3 * num_runs - 2``.

    Example: global offsets ``[0, 5, 12, 16]``, Q runs ``[4, 6)`` and
    ``[10, 12)``, K/V starts ``(0, 0)``. The call's K/V holds global tokens
    ``[0, 6)`` then ``[0, 12)``::

        cu_seq_q = [0, 0, 1, 2, 2, 2, 4, 4]
        cu_seq_k = [0, 0, 5, 6, 6, 11, 18, 18]

    Segment ``k 6..11`` is document 0, which has no queries in run 1.

    Also returns a 0/1 mask over ``cu_seq_k``: the entries to shift when the
    K/V buffer has rows between runs (the boundary before a later run stays,
    so its segment without queries absorbs those rows).
    """
    # TODO: FA4's varlen backward launches CTAs for every K/V row and every
    # segment slot, and empty CTAs are not free: concatenating the runs'
    # uncompacted segments is slower than two calls. Drop the compaction once
    # its backward grid follows real tiles (upstream issue not filed yet).
    global_cu_seq = metadata.cu_seq_q
    if spmd.is_type_checking():
        # Document offsets vary across DP but are shared across CP and TP.
        spmd.assert_type(
            global_cu_seq,
            spmd.R,
            {MeshAxisName.DP: spmd.V},
            partition_spec=spmd.PartitionSpec(MeshAxisName.DP),
        )
    entries_q, entries_k, keep, shift = [], [], [], []
    q_offset = k_offset = 0
    for run, ((q_start, end), kv_start) in enumerate(zip(runs, kv_starts)):
        # Start of the document that holds the run's first query.
        doc_start = torch.where(global_cu_seq <= q_start, global_cu_seq, 0).amax()
        cu_seq_q = global_cu_seq.clamp(min=q_start, max=end) + (q_offset - q_start)
        cu_seq_k = torch.maximum(global_cu_seq, doc_start.clamp(min=kv_start))
        cu_seq_k = cu_seq_k.clamp(max=end) + (k_offset - kv_start)
        q_end, k_end = q_offset + end - q_start, k_offset + end - kv_start
        # Entries: run start, document starts, run end.
        for entries, cu_seq, first, last in (
            (entries_q, cu_seq_q, q_offset, q_end),
            (entries_k, cu_seq_k, k_offset, k_end),
        ):
            entries += [cu_seq.new_full((1,), first), cu_seq[:-1]]
            entries.append(cu_seq.new_full((1,), last))
        has_queries = cu_seq_q[1:] > cu_seq_q[:-1]
        keep += [has_queries.new_ones(1), has_queries, has_queries.new_ones(1)]
        shift += [cu_seq_k.new_zeros(1)]
        shift.append(cu_seq_k.new_full(cu_seq_k.shape, int(run > 0)))
        q_offset, k_offset = q_end, k_end
    keep_mask = torch.cat(keep)
    # Each run keeps its two ends and the starts of its documents with
    # queries. At most one document has queries in two runs.
    num_entries = global_cu_seq.shape[0] + 3 * len(runs) - 2
    slot = torch.where(keep_mask, keep_mask.cumsum(0) - 1, num_entries)
    cu_seq_q, cu_seq_k, tail_k_mask = (
        torch.cat(entries)
        .new_full((num_entries + 1,), padding)
        .scatter_(0, slot, torch.cat(entries))[:num_entries]
        for entries, padding in (
            (entries_q, q_offset),
            (entries_k, k_offset),
            (shift, int(len(runs) > 1)),
        )
    )
    if spmd.is_type_checking():
        # cu_seq_q and cu_seq_k have different values across CP ranks.
        for cu_seq in (cu_seq_q, cu_seq_k):
            spmd.mutate_type(cu_seq, MeshAxisName.CP, src=spmd.R, dst=spmd.V)
    local_metadata = VarlenAttentionMetadata(
        cu_seq_q=cu_seq_q,
        cu_seq_k=cu_seq_k,
        max_q=min(metadata.max_q, q_offset),
        max_k=min(metadata.max_k, k_offset),
        window_size=metadata.window_size,
    )
    return local_metadata, tail_k_mask


def _varlen_cp_attention(
    attention: VarlenInnerAttention[_VarlenMetadataT],
    q_THK: torch.Tensor,
    k_THK: torch.Tensor,
    v_THV: torch.Tensor,
    *,
    attention_metadata: VarlenAttentionMetadata,
    **kwargs,
) -> torch.Tensor:
    """Run one varlen call over rank-local Q and the selected K/V."""
    out_THV = VarlenInnerAttention._forward_varlen(
        attention,
        q_THK,
        k_THK,
        v_THV,
        attention_metadata=attention_metadata,
        **kwargs,
    )
    if kwargs.get("out_transform") is None and spmd.is_type_checking():
        spmd.assert_type(
            out_THV,
            spmd.get_local_type(q_THK),
            spmd.get_partition_spec(q_THK),
        )
    return out_THV


def _contiguous_shard_metadata(
    metadata: VarlenAttentionMetadata,
    *,
    num_local_tokens: int,
    cp_group: dist.ProcessGroup,
) -> tuple[VarlenAttentionMetadata, int, int]:
    """Return chunk metadata and the K/V ``[start, end)`` of a contiguous Q shard."""
    cp_size = cp_group.size()
    ((q_start, end),) = cp_query_ranges(
        num_local_tokens * cp_size, cp_size, dist.get_rank(cp_group), head_tail=False
    )
    kv_start = max(0, q_start - _lookback(metadata))
    chunk_metadata = _chunk_varlen_metadata(
        metadata, q_start=q_start, end=end, kv_start=kv_start
    )
    return chunk_metadata, kv_start, end


class AllGatherKVVarlen(
    CPInnerAttention[VarlenAttentionMetadata, AllGatherKVVarlenAttentionMetadata],
):
    """Share K/V all-gather CP logic across the varlen variants."""

    reduce_dtype: torch.dtype

    @dataclass(kw_only=True, slots=True)
    class Config(CPInnerAttention.Config):
        pass

    @staticmethod
    def prepare_cp_metadata(
        attention_metadata: VarlenAttentionMetadata,
        *,
        permutation: torch.Tensor | None,
    ) -> AllGatherKVVarlenAttentionMetadata:
        """Prepare offsets and, for head-tail, the K/V rows of one call."""
        _validate_varlen_cp_metadata(attention_metadata, permutation=permutation)
        if permutation is None:
            return AllGatherKVVarlenAttentionMetadata(
                **{
                    field.name: getattr(attention_metadata, field.name)
                    for field in fields(VarlenAttentionMetadata)
                },
                kv_index=None,
            )
        cp_group = spmd_mesh_group(MeshAxisName.CP)
        assert cp_group is not None
        seq_len = permutation.shape[1]
        runs, kv_starts = _head_tail_runs(
            seq_len,
            cp_group.size(),
            dist.get_rank(cp_group),
            metadata=attention_metadata,
        )
        local_metadata, _ = _head_tail_varlen_metadata(
            attention_metadata, runs=runs, kv_starts=kv_starts
        )
        inverse_permutation = torch.empty_like(permutation[0])
        inverse_permutation[permutation[0]] = torch.arange(
            seq_len, device=permutation.device, dtype=permutation.dtype
        )
        # Gathered rows are in permuted order; a run may repeat earlier rows.
        kv_index = inverse_permutation[
            torch.cat(
                [
                    torch.arange(kv_start, end, device=permutation.device)
                    for kv_start, (_, end) in zip(kv_starts, runs)
                ]
            )
        ]
        return AllGatherKVVarlenAttentionMetadata(
            **{
                field.name: getattr(local_metadata, field.name)
                for field in fields(VarlenAttentionMetadata)
            },
            kv_index=kv_index,
        )

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: AllGatherKVVarlenAttentionMetadata,
        **kwargs,
    ) -> torch.Tensor:
        if not isinstance(attention_metadata, AllGatherKVVarlenAttentionMetadata):
            raise ValueError(
                f"{type(self).__name__} requires AllGatherKVVarlenAttentionMetadata, "
                f"but got {type(attention_metadata).__name__}."
            )
        assert isinstance(self, VarlenInnerAttention)
        k_THK, v_THV = cp_all_gather_tensors(
            (k_THK, v_THV),
            reduce_dtype=self.reduce_dtype,
        )
        kv_index = attention_metadata.kv_index
        if kv_index is None:
            cp_group = spmd_mesh_group(MeshAxisName.CP)
            assert cp_group is not None
            metadata, kv_start, end = _contiguous_shard_metadata(
                attention_metadata, num_local_tokens=q_THK.shape[0], cp_group=cp_group
            )
            k_THK, v_THV = k_THK[kv_start:end], v_THV[kv_start:end]
        else:
            metadata = attention_metadata
            gathered_k_THK, gathered_v_THV = k_THK, v_THV
            with spmd.no_typecheck():
                k_THK = gathered_k_THK.index_select(0, kv_index)
                v_THV = gathered_v_THV.index_select(0, kv_index)
            if spmd.is_type_checking():
                spmd.assert_type_like(k_THK, gathered_k_THK)
                spmd.assert_type_like(v_THV, gathered_v_THV)
        return _varlen_cp_attention(
            self, q_THK, k_THK, v_THV, attention_metadata=metadata, **kwargs
        )


class AllGatherKVVarlenInnerAttention(
    AllGatherKVVarlen,
    VarlenInnerAttention[AllGatherKVVarlenAttentionMetadata],
):
    """Varlen attention with sharded Q and all-gathered K/V."""

    @dataclass(kw_only=True, slots=True)
    class Config(
        AllGatherKVVarlen.Config,
        VarlenInnerAttention.Config,
    ):
        reduce_dtype: Literal["float32", "bfloat16"] = "float32"
        """Dtype of the backward reduce-scatter."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.reduce_dtype = TORCH_DTYPE_MAP[config.reduce_dtype]


class AllGatherKVSlidingWindowVarlenInnerAttention(
    AllGatherKVVarlen,
    SlidingWindowVarlenInnerAttention[AllGatherKVVarlenAttentionMetadata],
):
    """Sliding-window varlen attention with sharded Q and all-gathered K/V."""

    @dataclass(kw_only=True, slots=True)
    class Config(
        AllGatherKVVarlen.Config,
        SlidingWindowVarlenInnerAttention.Config,
    ):
        reduce_dtype: Literal["float32", "bfloat16"] = "float32"
        """Dtype of the backward reduce-scatter."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.reduce_dtype = TORCH_DTYPE_MAP[config.reduce_dtype]


@dataclass(frozen=True, slots=True, kw_only=True)
class _SelectiveGatherVarlenMetadata(VarlenAttentionMetadata):
    """Global offsets, or with head-tail the offsets of one local call.

    With head-tail, ``cu_seq_k`` assumes run 1's K/V directly follows run 0's;
    ``tail_k_mask`` is 1 on the entries the selective-gather layout shifts.
    """

    tail_k_mask: torch.Tensor | None


register_dataclass(_SelectiveGatherVarlenMetadata)


# Modules keep exchanges alive; the cache does not extend their lifetime.
_copy_engine_exchanges: "WeakValueDictionary[tuple, CopyEngineBlockExchange]" = (
    WeakValueDictionary()
)


def _get_copy_engine_block_exchange(
    group: dist.ProcessGroup,
    plan: "BlockExchangePlan",
    *,
    k_token_shape: tuple[int, ...],
    v_token_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> "CopyEngineBlockExchange":
    """Return an exchange shared by layers with the same plan and K/V layout.

    Sharing reuses the transport buffers. Create it before CUDA Graph capture.
    """
    key = (group, plan, k_token_shape, v_token_shape, dtype, device)
    exchange = _copy_engine_exchanges.get(key)
    if exchange is None:
        from attn_gym.distributed.selective_gather import CopyEngineBlockExchange

        # Transport buffers do not carry model SPMD types.
        with spmd.no_typecheck():
            exchange = CopyEngineBlockExchange(
                group,
                plan,
                k_token_shape=k_token_shape,
                v_token_shape=v_token_shape,
                dtype=dtype,
                device=device,
            )
        _copy_engine_exchanges[key] = exchange
    return exchange


class SelectiveGatherKVSlidingWindowVarlenInnerAttention(
    CPInnerAttention[VarlenAttentionMetadata, _SelectiveGatherVarlenMetadata],
    SlidingWindowVarlenInnerAttention[_SelectiveGatherVarlenMetadata],
):
    """Sliding-window varlen attention with a fixed selective-gather halo."""

    @dataclass(kw_only=True, slots=True)
    class Config(
        CPInnerAttention.Config,
        SlidingWindowVarlenInnerAttention.Config,
    ):
        gather_block_size: int = 256
        """Tokens per transport block. The tested default rounds a 4096-token
        window's 4095-token lookback to a 4096-token halo.
        """

        def __post_init__(self) -> None:
            SlidingWindowVarlenInnerAttention.Config.__post_init__(self)
            if self.gather_block_size <= 0:
                raise ValueError("gather_block_size must be positive.")

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.sliding_window_size = config.sliding_window_size
        self.gather_block_size = config.gather_block_size
        self._layout: tuple[tuple[int, ...], ...] | None = None
        self._exchange: "CopyEngineBlockExchange | None" = None
        self._exchange_key: tuple[dist.ProcessGroup, bool] | None = None

    def _get_exchange(
        self,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        cp_group: dist.ProcessGroup,
        head_tail: bool,
    ) -> "CopyEngineBlockExchange":
        # Attention-gym checks the K/V shapes and dtype on every exchange.
        key = (cp_group, head_tail)
        exchange = self._exchange
        if exchange is None:
            if k_THK.is_cuda and torch.cuda.is_current_stream_capturing():
                raise ValueError("Warm up selective gather before CUDA Graph capture.")
            from attn_gym.distributed.selective_gather import build_sliding_window_plan

            cp_size = cp_group.size()
            global_tokens = k_THK.shape[0] * cp_size
            local_ranges = [
                cp_query_ranges(global_tokens, cp_size, rank, head_tail=head_tail)
                for rank in range(cp_size)
            ]
            plan, layout = build_sliding_window_plan(
                local_ranges,
                rank=cp_group.rank(),
                block_tokens=self.gather_block_size,
                sliding_window_size=self.sliding_window_size,
            )
            exchange = _get_copy_engine_block_exchange(
                cp_group,
                plan,
                k_token_shape=k_THK.shape[1:],
                v_token_shape=v_THV.shape[1:],
                dtype=k_THK.dtype,
                device=k_THK.device,
            )
            self._exchange = exchange
            self._layout = layout
            self._exchange_key = key
        elif self._exchange_key != key:
            raise ValueError("Selective gather requires a fixed CP group and layout.")
        return exchange

    def _exchange_kv(
        self,
        exchange: "CopyEngineBlockExchange",
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Unconfigured attention uses fused exchange without remat.
        recompute = bool(self._remat_module_fqn) and self.remat_should_recompute(
            "assemble_kv"
        )
        with spmd.no_typecheck():
            if recompute:
                # Keep the halo; backward repeats only local assembly.
                remote_k_RHK, remote_v_RHV = remat.region(
                    exchange.exchange,
                    self.remat_region_name("remote_kv"),
                    recompute=False,
                )(k_THK, v_THV)
                compact_k_THK, compact_v_THV = remat.region(
                    exchange.assemble,
                    self.remat_region_name("assemble_kv"),
                    recompute=True,
                )(k_THK, v_THV, remote_k_RHK, remote_v_RHV)
            else:
                compact_k_THK, compact_v_THV = remat.region(
                    exchange.exchange_and_assemble,
                    self.remat_region_name("assemble_kv"),
                    recompute=False,
                )(k_THK, v_THV)
        spmd.assert_local_type_like(compact_k_THK, k_THK)
        spmd.assert_local_type_like(compact_v_THV, v_THV)
        return compact_k_THK, compact_v_THV

    @staticmethod
    def prepare_cp_metadata(
        attention_metadata: VarlenAttentionMetadata,
        *,
        permutation: torch.Tensor | None,
    ) -> _SelectiveGatherVarlenMetadata:
        _validate_varlen_cp_metadata(attention_metadata, permutation=permutation)
        if attention_metadata.window_size[0] < 0:
            raise ValueError("Selective gather requires a sliding window.")
        metadata, tail_k_mask = attention_metadata, None
        if permutation is not None:
            cp_group = spmd_mesh_group(MeshAxisName.CP)
            assert cp_group is not None
            runs, kv_starts = _head_tail_runs(
                permutation.shape[1],
                cp_group.size(),
                dist.get_rank(cp_group),
                metadata=attention_metadata,
            )
            metadata, tail_k_mask = _head_tail_varlen_metadata(
                attention_metadata, runs=runs, kv_starts=kv_starts
            )
        return _SelectiveGatherVarlenMetadata(
            **{
                field.name: getattr(metadata, field.name)
                for field in fields(VarlenAttentionMetadata)
            },
            tail_k_mask=tail_k_mask,
        )

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: _SelectiveGatherVarlenMetadata,
        **kwargs,
    ) -> torch.Tensor:
        if not isinstance(attention_metadata, _SelectiveGatherVarlenMetadata):
            raise ValueError("Selective gather requires prepared CP metadata.")
        cp_group = spmd_mesh_group(MeshAxisName.CP)
        if cp_group is None:
            raise RuntimeError("Selective gather requires a multi-rank CP axis.")
        tail_k_mask = attention_metadata.tail_k_mask
        exchange = self._get_exchange(
            k_THK, v_THV, cp_group=cp_group, head_tail=tail_k_mask is not None
        )
        compact_k_THK, compact_v_THV = self._exchange_kv(exchange, k_THK, v_THV)
        assert self._layout is not None
        global_blocks = self._layout[dist.get_rank(cp_group)]
        remat.recompute_needs_tensor(compact_k_THK, compact_v_THV)

        def compact_offset(kv_start: int) -> int:
            block_size = self.gather_block_size
            block = bisect_left(global_blocks, kv_start // block_size)
            return block * block_size + kv_start % block_size

        if tail_k_mask is None:
            metadata, kv_start, end = _contiguous_shard_metadata(
                attention_metadata, num_local_tokens=q_THK.shape[0], cp_group=cp_group
            )
            offset = compact_offset(kv_start)
            stop = offset + end - kv_start
            return _varlen_cp_attention(
                self,
                q_THK,
                compact_k_THK[offset:stop],
                compact_v_THV[offset:stop],
                attention_metadata=metadata,
                **kwargs,
            )

        # Each run's K/V interval is contiguous in the compact buffer.
        runs, kv_starts = _head_tail_runs(
            k_THK.shape[0] * cp_group.size(),
            cp_group.size(),
            dist.get_rank(cp_group),
            metadata=attention_metadata,
        )
        intervals = [
            (compact_offset(kv_start), compact_offset(kv_start) + end - kv_start)
            for kv_start, (_, end) in zip(kv_starts, runs)
        ]
        metadata = attention_metadata
        if len(intervals) == 2 and intervals[1][0] < intervals[0][1]:
            # The window reaches back into the head run: copy both runs.
            k_THK, v_THV = (
                torch.cat([x[start:stop] for start, stop in intervals])
                for x in (compact_k_THK, compact_v_THV)
            )
        else:
            start, stop = intervals[0][0], intervals[-1][1]
            k_THK, v_THV = compact_k_THK[start:stop], compact_v_THV[start:stop]
            gap = intervals[-1][0] - intervals[0][1]
            if gap > 0:
                # Block rounding leaves rows between the runs. Shifting the
                # tail adds them to the segment without queries before it.
                metadata = replace(
                    attention_metadata,
                    cu_seq_k=attention_metadata.cu_seq_k.add(tail_k_mask, alpha=gap),
                    max_k=attention_metadata.max_k + gap,
                )
        return _varlen_cp_attention(
            self, q_THK, k_THK, v_THV, attention_metadata=metadata, **kwargs
        )


class Ulysses(CPInnerAttention[_GlobalAttentionMetadataT, _GlobalAttentionMetadataT]):
    """Base for Ulysses CP attention with global attention metadata."""

    @dataclass(kw_only=True, slots=True)
    class Config(CPInnerAttention.Config):
        pass

    @staticmethod
    def prepare_cp_metadata(
        attention_metadata: _GlobalAttentionMetadataT,
        *,
        permutation: torch.Tensor | None,
    ) -> _GlobalAttentionMetadataT:
        if permutation is not None:
            raise ValueError(
                "Ulysses CP requires contiguous token shards without a permutation."
            )
        return attention_metadata


class UlyssesInnerAttention(Ulysses[_GlobalAttentionMetadataT]):
    """Move CP sharding from tokens to heads while keeping metadata global.

    ``n_heads`` must be divisible by TP * CP. ``n_kv_heads`` must be divisible by
    TP * CP, or divide TP * CP and be divisible by TP. In the second case, each KV
    head is copied before the all-to-all.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Ulysses.Config):
        pass

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        cp_group = spmd_mesh_group(MeshAxisName.CP)
        if cp_group is None:
            raise RuntimeError(
                "CP attention requires an active multi-rank CP mesh axis."
            )
        num_kv_heads = k_THK.shape[_HEAD_DIM]
        if num_kv_heads < cp_group.size():
            # Copy each KV head to adjacent slots, so after the all-to-all each
            # rank holds the single KV head that its GQA query heads use.
            num_copies = cp_group.size() // num_kv_heads
            k_THK = k_THK.repeat_interleave(num_copies, dim=_HEAD_DIM)
            v_THV = v_THV.repeat_interleave(num_copies, dim=_HEAD_DIM)
        # Shard heads instead of tokens: (T/cp, H, *) -> (T, H/cp, *).
        q_THK, k_THK, v_THV = (
            spmd.redistribute(
                x,
                cp_group,
                src=spmd.S(_TOKEN_DIM),
                dst=spmd.S(_HEAD_DIM),
            )
            for x in (q_THK, k_THK, v_THV)
        )
        # super() follows the concrete class MRO to its inner attention.
        out_THV = super().forward(q_THK, k_THK, v_THV, **kwargs)
        # Back to sharded tokens: (T, H/cp, V) -> (T/cp, H, V).
        return spmd.redistribute(
            out_THV,
            cp_group,
            src=spmd.S(_HEAD_DIM),
            dst=spmd.S(_TOKEN_DIM),
        )


class UlyssesFlexInnerAttention(
    UlyssesInnerAttention[FlexAttentionMetadata], FlexInnerAttention
):
    """FlexInnerAttention under Ulysses CP."""

    @dataclass(kw_only=True, slots=True)
    class Config(UlyssesInnerAttention.Config, FlexInnerAttention.Config):
        pass


class UlyssesSlidingWindowFlexInnerAttention(
    UlyssesInnerAttention[FlexAttentionMetadata], SlidingWindowFlexInnerAttention
):
    """SlidingWindowFlexInnerAttention under Ulysses CP."""

    @dataclass(kw_only=True, slots=True)
    class Config(
        UlyssesInnerAttention.Config,
        SlidingWindowFlexInnerAttention.Config,
    ):
        pass


class UlyssesVarlenInnerAttention(
    UlyssesInnerAttention[VarlenAttentionMetadata], VarlenInnerAttention
):
    """VarlenInnerAttention under Ulysses CP."""

    @dataclass(kw_only=True, slots=True)
    class Config(UlyssesInnerAttention.Config, VarlenInnerAttention.Config):
        pass


class UlyssesSlidingWindowVarlenInnerAttention(
    UlyssesInnerAttention[VarlenAttentionMetadata],
    SlidingWindowVarlenInnerAttention,
):
    """Sliding-window varlen attention under Ulysses CP."""

    @dataclass(kw_only=True, slots=True)
    class Config(
        UlyssesInnerAttention.Config,
        SlidingWindowVarlenInnerAttention.Config,
    ):
        pass
