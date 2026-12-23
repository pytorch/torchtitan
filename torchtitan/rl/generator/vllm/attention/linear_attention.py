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

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import auto, Enum
from typing import Any, TypeVar

import numpy as np
import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode


class LinearAttentionExecutionPath(Enum):
    SINGLE_TOKEN = auto()
    # Without drafts: chunk kernel + decode kernel for 1-token rows. With drafts: prefill kernels on
    # every token, verify kernels on the first S tokens (see `_build_with_drafts`).
    PACKED = auto()
    # Drafts only: every row runs the verify kernels (rows that verify drafts or resume a state).
    VERIFY = auto()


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
    # Drafts only: S, the leading tokens the verify kernels see (see
    # `TorchTitanLinearAttentionMetadataBuilder._build_with_drafts`).
    num_verify_tokens: int | None = None
    spec_read_state_indices: torch.Tensor | None = None
    spec_conv_read_slots: torch.Tensor | None = None
    spec_conv_checkpoint_slots: torch.Tensor | None = None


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


def conv_slot_stride(conv_buffer: torch.Tensor) -> int:
    """Elements between the slots of the sliding view the verify conv takes of a
    ``[num_blocks, L, C]`` conv buffer: the largest divisor of a row that also divides the
    block stride, since vLLM pads a block to the attention page, which need not be whole
    rows (``SpecDecodeCheckpoints``). Block ``b`` row ``j`` is slot
    ``(b * block_stride + j * C) // conv_slot_stride``."""
    return math.gcd(conv_buffer.stride(0), conv_buffer.shape[-1])


class TorchTitanLinearAttentionMetadataBuilder(GDNAttentionMetadataBuilder):
    """Stage shared request buffers before eager execution or native graph replay.

    A subclass of vLLM's GDN builder, so vLLM's runner passes it the draft and accepted
    counts (`MambaHybridAttnMetadata.get_extra_attn_kwargs`). Every method and buffer it uses is
    its own; the parent's `__init__` sets `num_spec` and `use_spec_decode`.
    """

    # TODO: vLLM passes draft counts only to the builder classes on a fixed isinstance list
    # (MambaHybridAttnMetadata.get_extra_attn_kwargs). Drop the GDN parent class once a
    # builder can opt in on its own.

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
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The parent turns metadata reuse off for its subclasses; this builder has its own
        # update_block_table.
        self.supports_update_block_table = True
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
        if self.use_spec_decode:
            if (
                self.num_reqs_capacity == 1
                and compilation.cudagraph_mode.mixed_mode() == CUDAGraphMode.FULL
            ):
                raise ValueError(
                    "Linear attention (GDN) with drafts and FULL CUDA graphs needs "
                    "max_num_seqs > 1: with one request, vLLM captures the 1 + k token "
                    "mixed graph with the same inputs as the 1-request decode graph, so "
                    "the builder can't tell it needs the prefill kernels"
                )
            # The parent's spec_* buffers have decode_cudagraph_max_bs rows, which can be fewer
            # than a packed graph's request rows; these replace them under the same names.
            num_rows = self.num_reqs_capacity + 1
            self.spec_query_start_loc = torch.zeros(
                num_rows + 1, device=device, dtype=torch.int32
            )
            self.spec_state_indices_tensor = torch.zeros(
                num_rows, 1 + self.num_spec, device=device, dtype=torch.int32
            )
            self.num_accepted_tokens = torch.ones(
                num_rows, device=device, dtype=torch.int32
            )
            self.spec_read_state_indices = torch.zeros(
                num_rows, device=device, dtype=torch.int32
            )
            self.forward_context = compilation.static_forward_context
            self.layer_names = layer_names
            self.conv_slots_per_block: int | None = None
            self.conv_checkpoint_offsets: torch.Tensor | None = None
            self.spec_conv_read_slots = torch.zeros(
                num_rows, device=device, dtype=torch.int32
            )
            self.spec_conv_checkpoint_slots = torch.zeros(
                num_rows, 1 + self.num_spec, device=device, dtype=torch.int32
            )
            # The verify kernels see at most this many leading tokens (see _build_with_drafts).
            self.max_verify_tokens = (1 + self.num_spec) * self.num_reqs_capacity
            # Block-table columns of a row's 1 + k slots, after its running-state column.
            self.spec_block_offsets = torch.arange(1 + self.num_spec, device=device)

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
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
                m.block_table_tensor.shape[1] - self.num_spec
            ) * self.kv_cache_spec.block_size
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
        self.query_start_loc[: m.num_reqs + 1].copy_(
            m.query_start_loc[: m.num_reqs + 1]
        )
        # Under FULL, num_actual_tokens is the padded capacity, while the last
        # query offset is the real token count. The appended interval is null.
        self.query_start_loc[m.num_reqs + 1 :].fill_(m.num_actual_tokens)
        self.has_initial_state[: m.num_reqs].copy_(
            m.compute_num_computed_tokens()[: m.num_reqs] > 0
        )
        self.has_initial_state[m.num_reqs :].zero_()
        if self.use_spec_decode:
            return self._build_with_drafts(
                m,
                capacity=capacity,
                state_block_column=state_block_column,
                num_accepted_tokens=num_accepted_tokens,
                num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
                is_capture=stage_packed,
            )
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(m, decode_threshold=1)
            if m.num_reqs
            else (0, 0, 0, 0)
        )
        # If every request is processing one token, use the single-token
        # (decode-style) path. On a FULL mixed-graph replay, max_query_len is the
        # graph's captured one (TorchTitanGPUModelRunner.prepare_inputs), so the build
        # matches the capture. Building the packed step makes update_block_table
        # restage its offsets too.
        single_token = m.max_query_len == 1
        # A FULL dummy run can replay the mixed-batch graph too (stage_packed).
        decode_split = (
            self._stage_decode_split(num_decodes, capacity)
            if stage_packed or not single_token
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
            # No drafts here: steps with drafts take _build_with_drafts; KDA rejects drafts.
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

    def _build_with_drafts(
        self,
        m: CommonAttentionMetadata,
        *,
        capacity: int,
        state_block_column: torch.Tensor,
        num_accepted_tokens: torch.Tensor | None,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
        is_capture: bool,
    ) -> TorchTitanLinearAttentionMetadata:
        """Stage a step with drafts so one graph runs any mix of rows.

        The verify kernels run the rows vLLM marks as decode rows (a draft count >= 0): rows
        that verify drafts, and 1-token rows that resume a state where the last verify left
        it. Attention Gym's prefill kernels run the other rows. Each kernel gets the null
        slot (0) on the rows it doesn't own.

        Example: k = 3, rows [verify 4, verify 4, 1-token resume, prefill 13], 24 padded
        tokens, capacity 5, so S = min(24, (1 + 3) x 5) = 20:

            query_start_loc          [0, 4, 8, 9, 22, 24, 24]   row 4: padding (null)
            spec_query_start_loc     [0, 4, 8, 9, 20, 20, 20]   clamped at S
            prefill_query_start_loc  [0, 9, 9, 9, 22, 24, 24]   rows 0-2 merged into one null interval
            spec_state_indices       rows 0-2: their 1 + k slots; others 0
            prefill_state_indices    row 3: its slot; others 0

        Every build stages all of these buffers over the same rows, so a FULL graph captured
        on either path reads valid ones. The path picks the kernels for eager steps and
        captures:

            VERIFY  a step with no prefill row, or the capture of a uniform decode graph
                    (requests of 1 + k tokens each)
            PACKED  any other step or capture: prefill kernels on every token, verify kernels
                    on the first S

        vLLM's runner passes the counts on every step, and none for captures and FULL dummy
        runs (`build_for_cudagraph_capture`), which get null slots. It orders rows with
        drafts first, then the others with rows of 1 + k tokens first and the rest by length
        (`sort_batch_req_ids`). Rows with drafts have at most 1 + k tokens, so every row
        before the last verify-kernel row does too, and the verify-kernel rows end within S.
        """
        num_reqs = m.num_reqs
        num_tokens = m.num_actual_tokens
        num_rows = capacity + 1
        num_verify_tokens = min(num_tokens, self.max_verify_tokens)
        query_start_loc_cpu = m.query_start_loc_cpu[: num_reqs + 1].numpy()
        query_lens = np.diff(query_start_loc_cpu)

        # ======== Classify rows on the CPU ========
        if is_capture:
            runs_verify_kernels = np.zeros(num_reqs, dtype=bool)
        else:
            if num_accepted_tokens is None or num_decode_draft_tokens_cpu is None:
                raise RuntimeError(
                    "Linear attention (GDN) with drafts needs vLLM's draft and accepted "
                    "counts on every step that is not a FULL capture or dummy run"
                )
            runs_verify_kernels = (
                num_decode_draft_tokens_cpu[:num_reqs].numpy() >= 0
            ) & (query_lens > 0)
            late_rows = np.flatnonzero(
                runs_verify_kernels & (query_start_loc_cpu[1:] > num_verify_tokens)
            )
            if late_rows.size:
                row = int(late_rows[0])
                raise RuntimeError(
                    f"Row {row} runs GDN's verify kernels (a decode row of vLLM's) but ends "
                    f"at token {int(query_start_loc_cpu[row + 1])}, past the "
                    f"{num_verify_tokens} tokens those kernels see. vLLM should put rows of "
                    "more than 1 + k tokens last (sort_batch_req_ids)"
                )
        runs_prefill_kernels = ~runs_verify_kernels & (query_lens > 0)

        if is_capture:
            verify_len = 1 + self.num_spec
            uniform_verify = (
                m.max_query_len == verify_len and num_tokens == num_reqs * verify_len
            )
        else:
            uniform_verify = (
                not runs_prefill_kernels.any() and num_tokens <= self.max_verify_tokens
            )
        path = (
            LinearAttentionExecutionPath.VERIFY
            if uniform_verify
            else LinearAttentionExecutionPath.PACKED
        )

        # ======== Stage the slots and accepted counts on the GPU ========
        row_masks = np.zeros((2, num_rows), dtype=bool)
        row_masks[0, :num_reqs] = runs_verify_kernels
        row_masks[1, :num_reqs] = runs_prefill_kernels
        runs_verify_kernels_gpu, runs_prefill_kernels_gpu = async_tensor_h2d(
            row_masks, device=self.device
        )
        spec_slots = torch.gather(
            m.block_table_tensor[:num_reqs],
            1,
            state_block_column + self.spec_block_offsets,
        )
        self.spec_state_indices_tensor[:num_reqs].copy_(
            torch.where(runs_verify_kernels_gpu[:num_reqs, None], spec_slots, 0)
        )
        self.spec_state_indices_tensor[num_reqs:].zero_()
        self.prefill_state_indices[:num_rows].copy_(
            torch.where(runs_prefill_kernels_gpu, self.state_indices[:num_rows], 0)
        )
        self.prefill_state_indices[num_rows:].zero_()
        self.num_accepted_tokens.fill_(1)
        if not is_capture:
            self.num_accepted_tokens[:num_reqs].copy_(
                torch.where(
                    runs_verify_kernels_gpu[:num_reqs],
                    num_accepted_tokens[:num_reqs],
                    1,
                )
            )
        self._stage_spec_read_state_indices(num_rows)

        # ======== Stage the offsets ========
        torch.clamp(
            self.query_start_loc[: num_rows + 1],
            max=num_verify_tokens,
            out=self.spec_query_start_loc[: num_rows + 1],
        )
        prefill_query_start_loc = np.full(num_rows + 1, num_tokens, dtype=np.int32)
        prefill_query_start_loc[: num_reqs + 1] = query_start_loc_cpu
        # In each run of adjacent rows that run the verify kernels, the later rows start where the
        # run ends, so the chunk kernel sees the run as one null interval (row-aligned, as in
        # _stage_decode_split).
        is_later_in_run = runs_verify_kernels & np.r_[False, runs_verify_kernels[:-1]]
        is_last_in_run = runs_verify_kernels & ~np.r_[runs_verify_kernels[1:], False]
        row_index = np.arange(num_reqs)
        run_last_row = np.minimum.accumulate(
            np.where(is_last_in_run, row_index, num_reqs)[::-1]
        )[::-1]
        prefill_query_start_loc[:num_reqs][is_later_in_run] = query_start_loc_cpu[
            run_last_row[is_later_in_run] + 1
        ]
        async_tensor_h2d(
            prefill_query_start_loc, out=self.prefill_query_start_loc[: num_rows + 1]
        )

        return TorchTitanLinearAttentionMetadata(
            execution_path=path,
            num_prefills=int(runs_prefill_kernels.sum()),
            num_prefill_tokens=int(query_lens[runs_prefill_kernels].sum()),
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=int(runs_verify_kernels.sum()),
            num_spec_decode_tokens=int(query_lens[runs_verify_kernels].sum()),
            num_actual_tokens=num_tokens,
            has_initial_state=self.has_initial_state[:num_rows],
            spec_query_start_loc=self.spec_query_start_loc[: num_rows + 1],
            spec_state_indices_tensor=self.spec_state_indices_tensor[:num_rows],
            num_accepted_tokens=self.num_accepted_tokens[:num_rows],
            prefill_query_start_loc=self.prefill_query_start_loc[: num_rows + 1],
            prefill_state_indices=self.prefill_state_indices[:num_rows],
            num_verify_tokens=num_verify_tokens,
            spec_read_state_indices=self.spec_read_state_indices[:num_rows],
            spec_conv_read_slots=self.spec_conv_read_slots[:num_rows],
            spec_conv_checkpoint_slots=self.spec_conv_checkpoint_slots[:num_rows],
            state_block_column=state_block_column,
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
        if self.use_spec_decode:
            return self._update_block_table_with_drafts(metadata, block_table=blk_table)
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

    def _update_block_table_with_drafts(
        self, metadata: TorchTitanLinearAttentionMetadata, *, block_table: torch.Tensor
    ) -> TorchTitanLinearAttentionMetadata:
        """`update_block_table` for `_build_with_drafts` metadata: this group's slots on the
        rows where the first group's slots are real, then copies of every other buffer.

            first group:  spec_state_indices [[1, 2, 3, 4], [0, 0, 0, 0]]  prefill_state_indices [0, 5]
            this group:   spec_state_indices [[7, 8, 9, 10], [0, 0, 0, 0]] prefill_state_indices [0, 11]
        """
        num_reqs = metadata.state_block_column.shape[0]
        num_rows = metadata.has_initial_state.shape[0]
        spec_slots = torch.gather(
            block_table[:num_reqs],
            1,
            metadata.state_block_column + self.spec_block_offsets,
        )
        self.spec_state_indices_tensor[:num_reqs].copy_(
            torch.where(
                metadata.spec_state_indices_tensor[:num_reqs] != 0, spec_slots, 0
            )
        )
        self.spec_state_indices_tensor[num_reqs:].zero_()
        self.prefill_state_indices[:num_rows].copy_(
            torch.where(
                metadata.prefill_state_indices != 0, self.state_indices[:num_rows], 0
            )
        )
        self.prefill_state_indices[num_rows:].zero_()
        copies = {
            "has_initial_state": self.has_initial_state[:num_rows],
            "spec_query_start_loc": self.spec_query_start_loc[: num_rows + 1],
            "num_accepted_tokens": self.num_accepted_tokens[:num_rows],
            "prefill_query_start_loc": self.prefill_query_start_loc[: num_rows + 1],
        }
        for name, buffer in copies.items():
            buffer.copy_(getattr(metadata, name))
        self._stage_spec_read_state_indices(num_rows)
        return replace(
            metadata,
            spec_state_indices_tensor=self.spec_state_indices_tensor[:num_rows],
            prefill_state_indices=self.prefill_state_indices[:num_rows],
            spec_read_state_indices=self.spec_read_state_indices[:num_rows],
            spec_conv_read_slots=self.spec_conv_read_slots[:num_rows],
            spec_conv_checkpoint_slots=self.spec_conv_checkpoint_slots[:num_rows],
            **copies,
        )

    def _stage_spec_read_state_indices(self, num_rows: int) -> None:
        if self.conv_slots_per_block is None:
            conv_buffer = self.forward_context[self.layer_names[0]].kv_cache[0]
            slot_stride = conv_slot_stride(conv_buffer)
            self.conv_slots_per_block = conv_buffer.stride(0) // slot_stride
            self.conv_checkpoint_offsets = torch.arange(
                0,
                (1 + self.num_spec) * conv_buffer.shape[-1] // slot_stride,
                conv_buffer.shape[-1] // slot_stride,
                device=conv_buffer.device,
                dtype=torch.int32,
            )
        num_accepted_tokens = self.num_accepted_tokens[:num_rows]
        spec_slots = self.spec_state_indices_tensor[:num_rows]
        self.spec_read_state_indices[:num_rows].copy_(
            torch.gather(
                spec_slots, 1, (num_accepted_tokens[:, None] - 1).long()
            ).squeeze(1)
        )
        block = spec_slots[:, 0]
        live = block > 0
        checkpoint_slots = (
            block[:, None] * self.conv_slots_per_block + self.conv_checkpoint_offsets
        )
        self.spec_conv_checkpoint_slots[:num_rows].copy_(
            torch.where(live[:, None], checkpoint_slots, 0)
        )
        self.spec_conv_read_slots[:num_rows].copy_(
            torch.gather(
                self.spec_conv_checkpoint_slots[:num_rows],
                1,
                (num_accepted_tokens[:, None] - 1).long(),
            ).squeeze(1)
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
