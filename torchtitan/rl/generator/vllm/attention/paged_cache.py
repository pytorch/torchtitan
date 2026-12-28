# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Paged K/V caches that vLLM allocates and TorchTitan modules read directly.

A ``PagedCache`` registers itself as a vLLM attention layer, so vLLM allocates its
pages and builds its step metadata; the TorchTitan module owning it writes the step's
keys and values and runs its own kernel (Flash-Next QSA, Inkling 2).
"""

from dataclasses import dataclass

import torch
from vllm._custom_ops import reshape_and_cache_flash
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    MultipleOf,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, KVCacheSpec

from torchtitan.models.base.module import Module
from torchtitan.rl.generator.vllm.attention.query_positions import vllm_query_positions

# T = packed tokens, S = requests, P = pages, N = tokens per page, H = KV heads,
# K = head dimension.


@dataclass
class PagedMetadata(AttentionMetadata):
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    _query_positions: tuple[
        int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ] | None = None

    def query_positions(
        self, num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return request indices, absolute positions and validity for packed rows,
        computed once per step for each row count."""
        if self._query_positions is None or self._query_positions[0] != num_tokens:
            self._query_positions = (
                num_tokens,
                vllm_query_positions(self.query_start_loc, self.seq_lens, num_tokens),
            )
        return self._query_positions[1]


class PagedMetadataBuilder(AttentionMetadataBuilder[PagedMetadata]):
    _cudagraph_support = AttentionCGSupport.ALWAYS
    reorder_batch_threshold = 1

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # A builder's layers share one cache group: the first layer's manager sizes all.
        cache = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        manager_config = cache.get_kv_cache_config(vllm_config).manager_config
        self.max_num_pages = manager_config.manager_cls.max_num_blocks_per_req(
            manager_config,
            kv_cache_spec.block_size,
            kv_cache_spec.dcp_sharded,
            vllm_config,
            vllm_config.model_config.max_model_len,
        )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = common_attn_metadata
        # vLLM aligns table widths for every backend. Unused columns would
        # enlarge kernel workspaces and launch grids.
        return PagedMetadata(
            block_table=metadata.block_table_tensor[
                : metadata.num_reqs, : self.max_num_pages
            ],
            slot_mapping=metadata.slot_mapping,
            query_start_loc=metadata.query_start_loc[: metadata.num_reqs + 1],
            seq_lens=metadata.seq_lens[: metadata.num_reqs],
            num_actual_tokens=metadata.num_actual_tokens,
            max_query_len=metadata.max_query_len,
            max_seq_len=metadata.max_seq_len,
        )


class PagedBackend(AttentionBackend):
    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        # Computation is owned by the TorchTitan modules using PagedCache.
        raise NotImplementedError

    @staticmethod
    def get_builder_cls():
        return PagedMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(16)]


class PagedCache(Module, AttentionLayerBase):
    """Store rank-local tensors in pages allocated and reclaimed by vLLM.

    ``sliding_window_size`` lets vLLM free pages that fall out of a causal window;
    ``None`` keeps every page.
    """

    supports_dcp = False

    def __init__(
        self,
        *,
        prefix: str,
        num_kv_heads: int,
        head_dim: int,
        sliding_window_size: int | None = None,
    ):
        super().__init__()
        config = get_current_vllm_config()
        if config.model_config.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("TorchTitan paged caches require bf16 or fp16")
        if config.cache_config.cache_dtype != "auto":
            raise ValueError("TorchTitan paged caches require an unquantized KV cache")
        if config.speculative_config is not None:
            raise ValueError(
                "TorchTitan paged caches do not support speculative decoding"
            )
        if config.parallel_config.decode_context_parallel_size != 1:
            raise ValueError("TorchTitan paged caches do not support decode CP")
        self.prefix = prefix
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sliding_window_size = sliding_window_size
        self.dtype = config.model_config.dtype
        self.kv_cache = torch.empty(0)
        self._unit_scale: torch.Tensor | None = None
        context = config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate paged cache name: {prefix}")
        context[prefix] = self

    def get_attn_backend(self):
        return PagedBackend

    def get_kv_cache_config(self, vllm_config) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            dtype=self.dtype,
        )
        if self.sliding_window_size is None:
            return FullAttentionManager.layer_config(spec)
        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.sliding_window_size
        )

    def metadata(self) -> PagedMetadata | None:
        metadata = get_forward_context().attn_metadata
        return None if metadata is None else metadata[self.prefix]

    def views(self):
        """``(key_PNHK, value_PNHK)`` views of the packed cache."""
        return self.kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)

    def write(self, key_THK, value_THK, metadata: PagedMetadata):
        key_PNHK, value_PNHK = self.views()
        # The unquantized writer ignores these scales; no persistent model state.
        if self._unit_scale is None or self._unit_scale.device != key_THK.device:
            self._unit_scale = key_THK.new_ones((), dtype=torch.float32)
        scale = self._unit_scale
        reshape_and_cache_flash(
            key_THK.contiguous(),
            value_THK.contiguous(),
            key_PNHK,
            value_PNHK,
            metadata.slot_mapping,
            "auto",
            scale,
            scale,
        )
