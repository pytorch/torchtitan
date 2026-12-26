# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn
from torch.distributed.tensor import DTensor, Replicate

from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention.sparse_indexer import InnerIndexer
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import RoPE

if TYPE_CHECKING:
    from .attention import DeepSeekV4CompressedSparseAttentionMetadata

# Shape suffixes: G = compressed groups, R = compression ratio, D = head width.


@cache
def _hadamard(dim: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if dim & (dim - 1) != 0:
        raise ValueError("Hadamard dim must be a power of two")
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def compressed_cu_seqlens(cu_seqlens: torch.Tensor, ratio: int) -> torch.Tensor:
    """Offsets of each document's compressed entries: ``len_d // ratio`` per document.

    A document's trailing partial group forms no entry, matching Attention Gym's
    packed ``cu_seqlens_k`` convention.
    """
    counts = torch.diff(cu_seqlens) // ratio
    return F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))


class Compressor(Module):
    """Compress local hidden states into lower-rate KV tokens.

    The compressor scores each token inside a compression group, forms a
    weighted sum, normalizes the result, and applies RoPE to the rope slice.
    For ``compress_ratio == 4`` it also includes the previous group's value as
    the overlapping candidate used by CSA.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        rope: RoPE.Config
        wkv: Linear.Config
        wgate: Linear.Config
        norm: RMSNorm.Config
        head_dim: int = 512
        rope_head_dim: int = 64
        compress_ratio: int = 4
        # ape is added to the float32 compression scores.
        preserve_dtype_params: tuple[str, ...] = ("ape",)

    def __init__(self, config: Config):
        super().__init__()
        cfg = config
        self.head_dim = cfg.head_dim
        self.rope_head_dim = cfg.rope_head_dim
        self.compress_ratio = cfg.compress_ratio
        self.overlap = cfg.compress_ratio == 4
        self.rope = cfg.rope.build()

        self.wkv = cfg.wkv.build()
        self.wgate = cfg.wgate.build()
        self.norm = cfg.norm.build()
        self.ape = nn.Parameter(torch.empty(cfg.compress_ratio, self.wkv.out_features))

    def _overlap_transform(self, tensor, value=0, first_G=None):
        """Append previous-token overlap candidates along the ratio dimension.

        Args:
            tensor: Grouped tensor of shape ``[G, R, D]``.
            value: Fill value for a group with no previous group.
            first_G: Optional bool mask of groups that start a packed document;
                they take ``value`` like the sequence's first group.

        Returns:
            Tensor of shape ``[G, 2 * R, D]``.
        """
        d = self.head_dim
        prev = torch.cat(
            [
                torch.full_like(tensor[:1, :, :d], value),
                tensor[:-1, :, :d],
            ],
            dim=0,
        )
        if first_G is not None:
            prev = prev.masked_fill(first_G[:, None, None], value)
        curr = tensor[:, :, d:]
        return torch.cat([prev, curr], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        attention_metadata: "DeepSeekV4CompressedSparseAttentionMetadata",
    ):
        """Compress hidden states into compressed KV states.

        Args:
            x: Hidden states of shape ``[L, D_model]``.
            positions: Position IDs of shape ``[L]``.
            attention_metadata: Compressed-pool geometry from
                ``build_attention_metadata``. Entries restart at each document
                start, a document's trailing partial group forms no entry, and
                the overlap candidate never crosses a document boundary.

        Returns:
            Compressed KV tensor of shape ``[L // compress_ratio, head_dim]``.
            Entries are packed by document; later slots are unused.
        """
        seqlen = x.size(0)
        rd = self.rope_head_dim
        ratio = self.compress_ratio
        dtype = x.dtype
        with torch.autocast(device_type=x.device.type, dtype=torch.float32):
            kv = self.wkv(x)
            score = self.wgate(x)
        # The softmax pooling below reads the wkv and wgate projection outputs
        # with bare ops.
        remat.recompute_needs_tensor(kv, score)
        if seqlen < ratio:
            # Shorter than one group: no document has a compressed entry.
            return x.new_zeros(0, self.head_dim)
        # Compressed entry j summarizes tokens [j * ratio, (j + 1) * ratio) of its
        # document and takes the position of its first token, as in the
        # DeepSeek-V4 reference.
        start_G = attention_metadata.group_start
        first_G = attention_metadata.group_first
        token_GR = start_G.unsqueeze(1) + torch.arange(ratio, device=x.device)
        kv, score = kv[token_GR], score[token_GR]
        comp_positions = positions[start_G]
        score = score + self.ape
        if self.overlap:
            kv = self._overlap_transform(kv, 0, first_G)
            score = self._overlap_transform(score, float("-inf"), first_G)
        kv = (kv * score.softmax(dim=1)).sum(dim=1)
        kv = self.norm(kv.to(dtype))
        kv_nope, kv_rope = torch.split(kv, [self.head_dim - rd, rd], dim=-1)
        kv_rope = self.rope(kv_rope.unsqueeze(1), positions=comp_positions)
        kv = torch.cat([kv_nope, kv_rope.squeeze(1)], dim=-1)
        return kv


class Indexer(Module):
    """Project CSA indexer features and return selected positions and scores."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        rope: RoPE.Config
        wq_b: Linear.Config
        weights_proj: Linear.Config
        compressor: "Compressor.Config"
        inner_indexer: InnerIndexer.Config
        num_index_heads: int = 64
        index_head_dim: int = 128
        rope_head_dim: int = 64

    def __init__(self, config: Config):
        super().__init__()
        cfg = config
        self.num_index_heads = cfg.num_index_heads
        self.head_dim = cfg.index_head_dim
        self.rope_head_dim = cfg.rope_head_dim
        self.softmax_scale = cfg.index_head_dim**-0.5
        self.rope = cfg.rope.build()

        self.wq_b = cfg.wq_b.build()
        self.weights_proj = cfg.weights_proj.build()
        self.compressor = cfg.compressor.build()
        self.inner_indexer = cfg.inner_indexer.build()

    @staticmethod
    def _rotate_activation(x):
        dim = x.size(-1)
        hadamard_mat = _hadamard(dim, dtype=x.dtype, device=x.device)
        if isinstance(x, DTensor):
            hadamard_mat = DTensor.from_local(
                hadamard_mat,
                x.device_mesh,
                [Replicate()] * x.device_mesh.ndim,
                run_check=False,
            )
        return F.linear(x, hadamard_mat) * (dim**-0.5)

    def forward(
        self,
        x,
        qr,
        *,
        positions: torch.Tensor,
        attention_metadata: "DeepSeekV4CompressedSparseAttentionMetadata",
        return_scores: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project features and return document-local selections and requested scores."""
        tp_group = spmd_mesh_group("tp")
        if tp_group is not None and spmd.is_type_checking():
            # The indexer is TP-invariant: its params only receive the aux-loss
            # gradient, which is identical on every rank.
            x = spmd.reinterpret_no_grad(x, "tp", dst=spmd.I)
            qr = spmd.reinterpret_no_grad(qr, "tp", dst=spmd.I)
        seqlen = x.size(0)
        rd = self.rope_head_dim
        q = self.wq_b(qr)
        q = q.view(seqlen, self.num_index_heads, self.head_dim)
        q_nope, q_rope = torch.split(q, [self.head_dim - rd, rd], dim=-1)
        # rope and the concat read the wq_b projection output with bare ops.
        remat.recompute_needs_tensor(q_nope, q_rope)
        q_rope = self.rope(q_rope, positions=positions)
        q = torch.cat([q_nope, q_rope], dim=-1)
        q = self._rotate_activation(q)
        k = self.compressor(
            x, positions=positions, attention_metadata=attention_metadata
        )
        k = self._rotate_activation(k)
        weights = self.weights_proj(x)
        # The scale reads the weights_proj output with bare ops.
        remat.recompute_needs_tensor(weights)
        weights = weights * (self.softmax_scale * self.num_index_heads**-0.5)
        if (
            tp_group is not None
            and spmd.is_type_checking()
            and not torch.is_grad_enabled()
        ):
            # Without grad, mixing I with R collapses to R. Restore the
            # invariant type expected by the selection boundary.
            q = spmd.reinterpret_no_grad(q, "tp", dst=spmd.I)
            k = spmd.reinterpret_no_grad(k, "tp", dst=spmd.I)
        return self.inner_indexer(
            q,
            k,
            weights,
            attention_metadata=attention_metadata,
            return_scores=return_scores,
        )
