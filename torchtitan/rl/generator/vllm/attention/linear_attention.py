# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Attention Gym's paged linear attention (GDN/KDA) for the native vLLM runner.

One attention backend and metadata builder serve both linear-attention families.
``configure_hybrid_state`` attaches vLLM's model-level recurrent-state interface;
each family supplies its state shapes, dtypes and copy functions.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import auto, Enum
from typing import Any, TypeVar

import torch
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode


class LinearAttentionExecutionPath(Enum):
    SINGLE_TOKEN = auto()
    PACKED = auto()


@dataclass(kw_only=True)
class TorchTitanLinearAttentionMetadata(GDNAttentionMetadata):
    """vLLM's GDN metadata, which vLLM also uses for KDA, plus the execution path."""

    execution_path: LinearAttentionExecutionPath
    # Block-table column of each request's running state, ``[num_reqs, 1]``; the same
    # in every group, so ``update_block_table`` reuses it.
    state_block_column: torch.Tensor
    # Read by packed steps only: the decode requests' slots for the decode kernel;
    # the chunk kernel reads the inherited prefill_* fields (see `_stage_decode_split`).
    decode_state_indices: torch.Tensor | None = None
    # The packed path's query offsets, set when the build staged the packed buffers:
    # a packed step, or a FULL capture or dummy build (stage_packed), whose own path
    # can be single-token. ``update_block_table`` stages them in the next group.
    packed_query_start_loc: torch.Tensor | None = None


def get_linear_attention_metadata(
    prefix: str,
) -> TorchTitanLinearAttentionMetadata | None:
    """Return this step's metadata for the GDN/KDA layer ``prefix``, or None if vLLM built none.

    vLLM's warmup runs build no attention metadata, and its kernel-autotune runs
    (``is_profile`` dummy runs) build none for any linear-attention layer:

      no metadata at all                          -> None
      no linear-attention layer has metadata      -> None
      other linear-attention layers have it       -> RuntimeError
    """
    attn_metadata = get_forward_context().attn_metadata
    if attn_metadata is None:
        return None
    assert isinstance(attn_metadata, dict), type(attn_metadata)
    if prefix not in attn_metadata:
        if any(
            isinstance(metadata, TorchTitanLinearAttentionMetadata)
            for metadata in attn_metadata.values()
        ):
            raise RuntimeError(
                f"No attention metadata for {prefix}, but other "
                "linear-attention layers have it."
            )
        return None
    metadata = attn_metadata[prefix]
    assert isinstance(metadata, TorchTitanLinearAttentionMetadata), type(metadata)
    return metadata


class TorchTitanLinearAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "TORCHTITAN_LINEAR_ATTENTION"

    @staticmethod
    # The upstream abstract method has no return annotation.
    # pyrefly: ignore[bad-override]
    def get_builder_cls() -> type["TorchTitanLinearAttentionMetadataBuilder"]:
        return TorchTitanLinearAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True


class TorchTitanLinearAttentionMetadataBuilder(
    AttentionMetadataBuilder[TorchTitanLinearAttentionMetadata]
):
    """Stage shared request buffers before eager execution or native graph replay."""

    reorder_batch_threshold = 1
    supports_update_block_table = True

    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        parallel = vllm_config.parallel_config
        # DP>1 keeps FULL: TorchTitanCudaGraphManager.dispatch replays the mixed
        # graph for padded decode ranks. Not in batch-invariant mode: the packed kernels
        # with cached state don't match the decode kernels bitwise (measured for GDN;
        # KDA assumed).
        # TODO: once they match, drop the batch-invariant clauses here and in
        # TorchTitanCudaGraphManager.dispatch.
        if parallel.data_parallel_size != 1 and is_in_batch_invariant_mode():
            return AttentionCGSupport.UNIFORM_BATCH
        return AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        # The abstract base initializer has a concrete field-initialization body.
        # pyrefly: ignore[missing-attribute]
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.kv_cache_spec = kv_cache_spec
        compilation = vllm_config.compilation_config
        if (
            compilation.cudagraph_mode.has_full_cudagraphs()
            and compilation.cudagraph_num_of_warmups < 1
        ):
            raise ValueError(
                "Linear attention (GDN/KDA) FULL capture requires at least one kernel warmup"
            )

        if vllm_config.cache_config.use_replayssm:
            raise ValueError(
                "Linear attention (GDN/KDA) does not implement vLLM's ReplaySSM decode "
                "kernels; leave use_replayssm off"
            )

        self.num_reqs_capacity = vllm_config.scheduler_config.max_num_seqs
        # Always allocate one extra interval in query_start_loc (cu_seqlens)
        # so any tokens left in the padded buffer belong to the last, null request.
        self.query_start_loc = torch.zeros(
            self.num_reqs_capacity + 2, device=device, dtype=torch.int32
        )
        self.state_indices = torch.zeros(
            self.num_reqs_capacity + 1, device=device, dtype=torch.int32
        )
        self.has_initial_state = torch.zeros(
            self.num_reqs_capacity + 1, device=device, dtype=torch.bool
        )
        # Decode has one sequence per physical row, including null padding.
        self.decode_query_start_loc = torch.arange(
            self.num_reqs_capacity + 1, device=device, dtype=torch.int32
        )
        self.decode_state_indices = torch.zeros_like(self.state_indices)
        self.prefill_state_indices = torch.zeros_like(self.state_indices)
        self.prefill_query_start_loc = torch.zeros_like(self.query_start_loc)
        # The state column without prefix caching (always 0), built once instead of in
        # every build().
        self.zero_state_block_column = torch.zeros(
            self.num_reqs_capacity, 1, device=device, dtype=torch.long
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        *,
        stage_packed: bool = False,
    ) -> TorchTitanLinearAttentionMetadata:
        m = common_attn_metadata
        capacity = min(self.num_reqs_capacity, m.num_actual_tokens)
        if not 0 <= m.num_reqs <= capacity:
            raise ValueError(
                "Linear attention (GDN/KDA) request count exceeds the batch's metadata capacity"
            )
        if self.vllm_config.cache_config.enable_prefix_caching:
            max_state_seq_len = (
                m.block_table_tensor.shape[1] * self.kv_cache_spec.block_size
            )
            if m.max_seq_len > max_state_seq_len:
                raise ValueError(
                    "Linear attention (GDN/KDA) sequence length exceeds the state "
                    f"block-table capacity; got {m.max_seq_len} and "
                    f"{max_state_seq_len}. A request is at most max_model_len long, "
                    "and vLLM splits a capture's tokens evenly over its requests."
                )
        # vLLM's `mamba_get_block_table_tensor`, one column: prefix caching keeps the
        # running state in the request's last block, no prefix caching in its only one.
        seq_lens = m.seq_lens[: m.num_reqs]
        if self.vllm_config.cache_config.enable_prefix_caching:
            state_block_column = (seq_lens - 1) // self.kv_cache_spec.block_size
            # 0-length requests in CUDA graph capture read column 0.
            state_block_column = state_block_column.clamp_(min=0).long().unsqueeze(1)
        else:
            state_block_column = self.zero_state_block_column[: m.num_reqs]
        self._stage_state_indices(m.block_table_tensor, state_block_column)
        # If every request is processing one token, use the single-token
        # (decode-style) path. On a FULL mixed-graph replay, max_query_len is the
        # graph's captured one (TorchTitanGPUModelRunner.prepare_inputs), so the build
        # matches the capture. Building the packed step makes update_block_table
        # restage its offsets too.
        single_token = m.max_query_len == 1
        # A FULL dummy run can replay the mixed-batch graph too (stage_packed).
        need_packed_offsets = stage_packed or not single_token
        if need_packed_offsets:
            self.query_start_loc[: m.num_reqs + 1].copy_(
                m.query_start_loc[: m.num_reqs + 1]
            )
            # Under FULL, num_actual_tokens is the padded capacity, while the last
            # query offset is the real token count. The appended interval is null.
            self.query_start_loc[m.num_reqs + 1 :].fill_(m.num_actual_tokens)
        if single_token:
            # The decode kernel reads fixed decode_query_start_loc. With 1 query
            # token, a request has state to resume iff seq_len > 1.
            torch.gt(seq_lens, 1, out=self.has_initial_state[: m.num_reqs])
            num_decodes, num_prefills = m.num_reqs, 0
            num_decode_tokens, num_prefill_tokens = m.num_reqs, 0
        else:
            self.has_initial_state[: m.num_reqs].copy_(
                m.compute_num_computed_tokens()[: m.num_reqs] > 0
            )
            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
                split_decodes_and_prefills(m, decode_threshold=1)
                if m.num_reqs
                else (0, 0, 0, 0)
            )
        self.has_initial_state[m.num_reqs :].zero_()
        decode_split = (
            self._stage_decode_split(num_decodes, capacity)
            if need_packed_offsets
            else {}
        )
        return TorchTitanLinearAttentionMetadata(
            execution_path=(
                LinearAttentionExecutionPath.SINGLE_TOKEN
                if single_token
                else LinearAttentionExecutionPath.PACKED
            ),
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            # The linear attention (GDN/KDA) layer constructors reject speculative decoding.
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=m.num_actual_tokens,
            non_spec_query_start_loc=(
                self.decode_query_start_loc[: capacity + 1]
                if single_token
                else self.query_start_loc[: capacity + 2]
            ),
            non_spec_state_indices_tensor=(
                self.state_indices[:capacity]
                if single_token
                else self.state_indices[: capacity + 1]
            ),
            has_initial_state=(
                self.has_initial_state[:capacity]
                if single_token
                else self.has_initial_state[: capacity + 1]
            ),
            state_block_column=state_block_column,
            **decode_split,
        )

    def _stage_decode_split(
        self, num_decodes: int, capacity: int
    ) -> dict[str, torch.Tensor]:
        """Stage the slots and offsets that send decode requests to the decode kernel.

        vLLM puts decode requests (one token each) first. The chunk kernel sees their
        tokens as one sequence with the null slot. Example, 2 decode requests then a
        3-token prefill, slots 5, 7, 9, capacity 4:

            decode_state_indices     [5, 7, 0, 0]        null past the decode requests
            prefill_query_start_loc  [0, 2, 2, 5, 5, 5]  decode tokens as one sequence
            prefill_state_indices    [0, 0, 9, 0, 0]     ... with the null slot

        - FULL graphs need fixed extents, so prefill_* keep every row (vLLM's builder
          slices them to the prefill requests).
        - prefill_has_initial_state stays None: the chunk kernel reads the shared
          ``has_initial_state`` (null slots ignore it).
        - Restaged only by builds that can replay a packed graph (see ``build``).
        """
        prefill_query_start_loc = self.prefill_query_start_loc[: capacity + 2]
        torch.clamp(
            self.query_start_loc[: capacity + 2],
            min=num_decodes,
            out=prefill_query_start_loc,
        )
        prefill_query_start_loc[0] = 0
        self.decode_state_indices.copy_(self.state_indices)
        self.decode_state_indices[num_decodes:].zero_()
        self.prefill_state_indices.copy_(self.state_indices)
        self.prefill_state_indices[:num_decodes].zero_()
        return dict(
            decode_state_indices=self.decode_state_indices[:capacity],
            prefill_query_start_loc=prefill_query_start_loc,
            prefill_state_indices=self.prefill_state_indices[: capacity + 1],
            packed_query_start_loc=self.query_start_loc[: capacity + 2],
        )

    def update_block_table(
        self,
        metadata: TorchTitanLinearAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> TorchTitanLinearAttentionMetadata:
        """Reuse another group's metadata for this group's block table.

        vLLM calls this instead of ``build`` for the step's later groups with the same
        spec. Only the state slots differ; the other buffers are copied into this
        builder's own, which its CUDA graphs captured.
        """
        del slot_mapping
        self._stage_state_indices(blk_table, metadata.state_block_column)
        extent = metadata.has_initial_state.shape[0]
        self.has_initial_state[:extent].copy_(metadata.has_initial_state)
        # Stage the packed buffers whenever the first group did. A FULL dummy run of
        # one-token requests builds single-token metadata, but at DP>1 it can replay
        # a mixed graph, which reads them.
        decode_split = {}
        if metadata.packed_query_start_loc is not None:
            self.query_start_loc[: metadata.packed_query_start_loc.shape[0]].copy_(
                metadata.packed_query_start_loc
            )
            decode_split = self._stage_decode_split(
                metadata.num_decodes, metadata.decode_state_indices.shape[0]
            )
        # Single-token metadata runs eager or replays decode graphs, both reading the
        # static decode offsets.
        query_start_loc = (
            self.query_start_loc[: extent + 1]
            if metadata.execution_path is LinearAttentionExecutionPath.PACKED
            else self.decode_query_start_loc[: extent + 1]
        )
        return replace(
            metadata,
            non_spec_query_start_loc=query_start_loc,
            non_spec_state_indices_tensor=self.state_indices[:extent],
            has_initial_state=self.has_initial_state[:extent],
            **decode_split,
        )

    def _stage_state_indices(
        self, block_table: torch.Tensor, state_block_column: torch.Tensor
    ) -> None:
        """Write each request's state slot; zero the rows past the requests (null slot)."""
        num_reqs = state_block_column.shape[0]
        torch.gather(
            block_table[:num_reqs],
            1,
            state_block_column,
            out=self.state_indices[:num_reqs].unsqueeze(1),
        )
        self.state_indices[num_reqs:].zero_()

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> TorchTitanLinearAttentionMetadata:
        # vLLM's FULL dummy runs build here too. At DP>1 a one-token dummy can replay
        # the mixed-batch graph at any padded size, so stage the packed buffers.
        metadata = self.build(0, common_attn_metadata, stage_packed=True)
        self.state_indices.zero_()
        self.decode_state_indices.zero_()
        self.prefill_state_indices.zero_()
        self.has_initial_state.zero_()
        return metadata


_StateShapeT = TypeVar("_StateShapeT", bound=tuple)


def unique_state_shape(
    family: str, state_shapes: Iterable[_StateShapeT]
) -> _StateShapeT | None:
    """Return the one state shape shared by every layer of ``family``.

    vLLM exposes one model-level recurrent-state shape, so every field that
    determines it must match across layers. Returns None for no layers.
    """
    unique = set(state_shapes)
    if not unique:
        return None
    if len(unique) != 1:
        raise ValueError(
            f"All {family} layers must use the same state shape, got {unique}"
        )
    (state_shape,) = unique
    return state_shape


def configure_hybrid_state(
    model_cls: type,
    *,
    get_state_shape: Callable[[VllmConfig], tuple],
    get_state_dtype: Callable[[VllmConfig], tuple],
    get_state_copy_func: Callable[[], tuple],
) -> None:
    """Attach vLLM's hybrid recurrent-state interface to ``model_cls``."""

    def get_state_copy_funcs(cls, mamba_types: Iterable[Any]) -> dict[Any, tuple]:
        copy_funcs = cls.get_mamba_state_copy_func()
        return {mamba_type: copy_funcs for mamba_type in mamba_types}

    model_cls.is_hybrid = True
    model_cls.get_mamba_state_shape_from_config = classmethod(
        lambda cls, vllm_config: get_state_shape(vllm_config)
    )
    model_cls.get_mamba_state_dtype_from_config = classmethod(
        lambda cls, vllm_config: get_state_dtype(vllm_config)
    )
    model_cls.get_mamba_state_copy_func = classmethod(lambda cls: get_state_copy_func())
    model_cls.get_mamba_state_copy_funcs = classmethod(get_state_copy_funcs)
