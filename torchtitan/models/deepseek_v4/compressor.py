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
from torch.distributed._functional_collectives import all_reduce, wait_tensor
from torch.distributed.tensor import DTensor, Replicate

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.spmd_types import spmd_mesh_group, spmd_mesh_size
from torchtitan.models.base.module import Module
from torchtitan.models.common.attn_gym import lightning_indexer, paged_lightning_indexer
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import RoPE
from torchtitan.tools.utils import has_cuda_capability

if TYPE_CHECKING:
    from .attention import DeepSeekV4CompressedSparseAttentionMetadata

# Shape suffixes: T = tokens, H = heads, D = head width, K = selected slots,
# G = compressed groups, R = compression ratio, S = compressed pool size.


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


def compressed_gather_indices(
    topk_indices_TK: torch.Tensor,
    attention_metadata: "DeepSeekV4CompressedSparseAttentionMetadata",
    ratio: int,
) -> torch.Tensor:
    """Translate document-local selections into safe compressed-pool indices."""
    doc_T = torch.searchsorted(
        attention_metadata.cu_seq_q[1:],
        torch.arange(
            topk_indices_TK.size(0),
            device=topk_indices_TK.device,
            dtype=attention_metadata.cu_seq_q.dtype,
        ),
        right=True,
        out_int32=True,
    )

    # Stay in topk_indices_TK's dtype (int32): half the [T, K] memory of int64.
    gather_TK = topk_indices_TK + attention_metadata.cu_seq_compressed[doc_T, None]

    # Empty documents can start at the end of the pool; invalid slots read row 0.
    return gather_TK.masked_fill_(topk_indices_TK < 0, 0)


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
        inner_indexer: "InnerIndexer.Config"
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
        x_full: torch.Tensor,
        positions: torch.Tensor,
        positions_full: torch.Tensor,
        attention_metadata: "DeepSeekV4CompressedSparseAttentionMetadata",
        return_scores: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project features and return document-local selections and requested scores.

        ``x``, ``qr`` and ``positions`` describe the queries, ``x_full`` and
        ``positions_full`` the sequence that the keys compress. They differ only
        under context parallelism.
        """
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
            x_full, positions=positions_full, attention_metadata=attention_metadata
        )
        k = self._rotate_activation(k)
        weights = self.weights_proj(x)
        # The scale reads the weights_proj output with bare ops.
        remat.recompute_needs_tensor(weights)
        weights = weights * (self.softmax_scale * self.num_index_heads**-0.5)
        return self.inner_indexer(
            q,
            k,
            weights,
            attention_metadata=attention_metadata,
            return_scores=return_scores,
        )


@local_compile("sparse_indexer_scores", is_batch_invariant=False, is_bitwise=False)
def _weighted_relu_scores(
    logits_THK: torch.Tensor,
    idx_w_TH: torch.Tensor,
    valid_TK: torch.Tensor,
) -> torch.Tensor:
    topk_scores_TK = (logits_THK.relu() * idx_w_TH.unsqueeze(-1)).sum(dim=1)
    return topk_scores_TK.masked_fill(~valid_TK, -torch.inf)


class InnerIndexer(Module):
    """Local-SPMD boundary for discrete selection and differentiable scores."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        ratio: int
        topk: int

    def __init__(self, config: Config):
        super().__init__()
        self.ratio = config.ratio
        self.topk = config.topk

    @spmd.no_typecheck()
    def forward(
        self,
        idx_q,
        idx_k,
        idx_w,
        *,
        attention_metadata: "DeepSeekV4CompressedSparseAttentionMetadata",
        return_scores: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select top-k compressed positions per folded query token.

        Uses Attention Gym's ``lightning_indexer`` for discrete selection and
        recomputes the selected logits when the distillation loss needs them.
        With packed documents, returned indices are local to the query's
        document in the packed compressed-KV pool.

        Returns:
            ``(indices, scores)``. ``indices`` is int32
            ``[T, min(topk, max_k // ratio)]`` with ``-1`` in unusable slots,
            where ``max_k`` comes from the packed metadata.
            When requested, ``scores`` holds the selected logits with ``-inf``
            in unusable slots. Otherwise it has shape ``[T, 0]``.
        """
        # The fused kernels need fp16/bf16 on NVIDIA SM90 or newer and do not
        # fall back; CPU, fp32, ROCm, and older GPUs use the reference
        # implementation.
        fused = (
            idx_q.is_cuda
            and idx_q.dtype in (torch.float16, torch.bfloat16)
            and has_cuda_capability(9, 0)
        )
        impl = "fused" if fused else "reference"
        max_candidates = attention_metadata.max_k // self.ratio
        k = min(self.topk, max_candidates)
        with torch.no_grad():
            if attention_metadata.seqused_k is None:
                topk_indices = lightning_indexer(
                    idx_q.unsqueeze(0),
                    idx_k.unsqueeze(0),
                    idx_w.unsqueeze(0),
                    k,
                    causal=True,
                    compress_ratio=self.ratio,
                    cu_seqlens=attention_metadata.cu_seq_q,
                    cu_seqlens_k=attention_metadata.cu_seq_compressed,
                    impl=impl,
                ).squeeze(0)
            else:
                # lightning_indexer takes a document's first query as its token
                # 0, but under context parallelism a rank's queries can start
                # inside a document. With one key per page, a document's pages
                # are its entries in the packed pool.
                block_table = attention_metadata.cu_seq_compressed[
                    :-1, None
                ] + torch.arange(max_candidates, dtype=torch.int32, device=idx_k.device)
                topk_indices = paged_lightning_indexer(
                    idx_q,
                    idx_k.unsqueeze(1),
                    idx_w,
                    block_table,
                    attention_metadata.cu_seq_q,
                    attention_metadata.seqused_k,
                    topk=k,
                    compress_ratio=self.ratio,
                    impl=impl,
                )

        if not return_scores:
            return topk_indices, idx_q.new_empty((idx_q.size(0), 0))

        valid_TK = topk_indices >= 0
        gather_indices_TK = compressed_gather_indices(
            topk_indices, attention_metadata, self.ratio
        )
        # Padding (-1) slots score -inf below, so their gradient is 0 and the row they
        # read only needs to be in range. Each token's padding reads its own row t % S,
        # so the backward scatter-add has no single hot row. F.embedding's backward sums
        # repeated rows in fp32. max(S, 1) avoids % 0 when the pool is empty.
        row_ids_T1 = (
            torch.arange(
                topk_indices.size(0),
                device=topk_indices.device,
                dtype=gather_indices_TK.dtype,
            )
            % max(idx_k.size(0), 1)
        ).unsqueeze(-1)
        gather_indices_TK = torch.where(valid_TK, gather_indices_TK, row_ids_T1)
        selected_TKD = F.embedding(gather_indices_TK, idx_k)
        logits_THK = torch.einsum("thd,tkd->thk", idx_q, selected_TKD)
        topk_scores = _weighted_relu_scores(logits_THK, idx_w, valid_TK)
        return topk_indices, topk_scores


@local_compile("indexer_teacher", is_batch_invariant=False, is_bitwise=False)
def _sparse_indexer_teacher_chunk(
    *,
    logits_THK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    valid_TK: torch.Tensor,
    softmax_scale: float,
    num_heads: int,
) -> torch.Tensor:
    """Turn a chunk of raw q.k logits into head-averaged teacher target weights."""
    # attn_lse_TH is from the main attention kernel: window, compressed slots and sink.
    logits_THK = logits_THK * softmax_scale - attn_lse_TH[:, :, None].float()
    logits_THK = logits_THK.masked_fill(~valid_TK[:, None], -torch.inf)
    return logits_THK.exp().sum(dim=1) / num_heads


class SparseIndexerLoss(AuxLoss):
    """Distill selected compressed attention using the main kernel's LSE.

    The head-aggregated, L1-normalized target follows DeepSeek-V3.2 Sec. 2.1
    (https://arxiv.org/html/2512.02556v1#S2.SS1.SSS1), inherited by V4's CSA.
    Optional mass weighting multiplies each row's KL by its mean compressed
    attention mass: rows dominated by the window or sink contribute less.
    This weighting is an implementation choice, not a claim about the paper's
    objective. The default is unweighted normalized KL; set mass_weighted=True
    to enable mass weighting explicitly.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        """Aux-loss fields plus sparse-attention geometry."""

        softmax_scale: float
        num_heads: int
        compress_ratio: int = 4
        chunk_size: int = 128
        mass_weighted: bool = False

        def __post_init__(self):
            if self.num_heads <= 0 or self.chunk_size <= 0 or self.compress_ratio <= 0:
                raise ValueError(
                    "num_heads, chunk_size and compress_ratio must be positive."
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self.softmax_scale = config.softmax_scale
        self.num_heads = config.num_heads
        self.compress_ratio = config.compress_ratio
        self.chunk_size = config.chunk_size
        self.mass_weighted = config.mass_weighted

    @torch.no_grad()
    def _teacher(
        self,
        q_THD: torch.Tensor,
        cmp_k_SD: torch.Tensor,
        topk_indices_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        attention_metadata: "DeepSeekV4CompressedSparseAttentionMetadata",
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tp_size = spmd_mesh_size("tp")
        if q_THD.size(1) * tp_size != self.num_heads:
            raise ValueError("Teacher head count does not match the TP-sharded query.")
        gather_TK = compressed_gather_indices(
            topk_indices_TK, attention_metadata, self.compress_ratio
        )

        # One bf16/fp16 GEMM that sums in fp32: ~2.5x faster than the fp32 einsum below
        # (GB300), and the keys are gathered at half the size. aten::bmm.dtype has no CPU
        # kernel. cmp_k_SD already has q's dtype: gather_attn requires it.
        use_fp32_output_bmm = (
            q_THD.is_cuda
            and q_THD.dtype in (torch.bfloat16, torch.float16)
            # TODO: batch-invariant mode overrides only aten::bmm (cuBLAS's out_dtype
            # GEMM isn't batch-invariant), so it takes the fp32 einsum. A bf16-input,
            # fp32-output bmm in batch_invariant_ops would let it take this path.
            and not is_in_batch_invariant_mode()
        )
        targets = []
        # Bound gathered keys and fp32 logits by chunk_size, not context length.
        with torch.autocast(device_type=q_THD.device.type, enabled=False):
            for start in range(0, q_THD.size(0), self.chunk_size):
                stop = start + self.chunk_size
                valid_TK = topk_indices_TK[start:stop] >= 0
                if padding_mask_T is not None:
                    valid_TK = valid_TK & ~padding_mask_T[start:stop, None]
                keys_TKD = cmp_k_SD[gather_TK[start:stop]]
                if use_fp32_output_bmm:
                    logits_THK = torch.bmm(
                        q_THD[start:stop],
                        keys_TKD.transpose(-1, -2),
                        out_dtype=torch.float32,
                    )
                else:
                    logits_THK = torch.einsum(
                        "thd,tkd->thk", q_THD[start:stop].float(), keys_TKD.float()
                    )
                targets.append(
                    _sparse_indexer_teacher_chunk(
                        logits_THK=logits_THK,
                        attn_lse_TH=attn_lse_TH[start:stop],
                        valid_TK=valid_TK,
                        softmax_scale=self.softmax_scale,
                        num_heads=self.num_heads,
                    )
                )
        p_TK = torch.cat(targets)
        tp_group = spmd_mesh_group("tp")
        if tp_group is not None:
            p_TK = wait_tensor(all_reduce(p_TK, "sum", tp_group))
        return p_TK

    @staticmethod
    @local_compile("indexer_loss", is_batch_invariant=False, is_bitwise=False)
    def _logged_kl(
        p_TK: torch.Tensor,
        t_TK: torch.Tensor,
        logits_TK: torch.Tensor,
        slot_valid_TK: torch.Tensor,
        *,
        mass_weighted: bool,
    ) -> torch.Tensor:
        """Compute summed per-token KL over valid sparse-indexer slots."""
        log_student_TK = F.log_softmax(
            logits_TK.masked_fill(~slot_valid_TK, -torch.inf).masked_fill(
                ~slot_valid_TK.any(dim=-1, keepdim=True), 0.0
            ),
            dim=-1,
        )

        weight_TK = p_TK if mass_weighted else t_TK
        log_student_TK = log_student_TK.masked_fill(~slot_valid_TK, 0.0)
        weighted_TK = torch.special.xlogy(weight_TK, t_TK) - weight_TK * log_student_TK
        return weighted_TK.masked_fill(~slot_valid_TK, 0.0).sum()

    def forward(
        self,
        q_THD: torch.Tensor,
        cmp_k_SD: torch.Tensor,
        topk_indices_TK: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        attention_metadata: "DeepSeekV4CompressedSparseAttentionMetadata",
        *,
        carrier: torch.Tensor,
        denominator: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute distillation loss and inject its gradient on ``carrier``."""
        if topk_scores_TK.numel() == 0:
            return carrier

        p_TK = self._teacher(
            q_THD,
            cmp_k_SD,
            topk_indices_TK,
            attn_lse_TH,
            attention_metadata,
            padding_mask_T,
        )
        tiny = torch.finfo(torch.float32).tiny
        t_TK = p_TK / p_TK.sum(dim=-1, keepdim=True).clamp_min(tiny)

        slot_valid_TK = torch.isfinite(topk_scores_TK)
        if padding_mask_T is not None:
            slot_valid_TK = slot_valid_TK & ~padding_mask_T[:, None]
        raw_sum = self._logged_kl(
            p_TK=p_TK,
            t_TK=t_TK,
            logits_TK=topk_scores_TK.float(),
            slot_valid_TK=slot_valid_TK,
            mass_weighted=self.mass_weighted,
        )
        # TP-replicated students sum their gradients. Keep the globally correct
        # metric, but contribute only 1/TP of its gradient on each rank.
        tp_size = spmd_mesh_size("tp")
        raw_sum = raw_sum.detach() + (raw_sum - raw_sum.detach()) / tp_size
        return self.inject(raw_sum, carrier=carrier, denominator=denominator)
