# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed._functional_collectives import all_reduce, wait_tensor
from torch.export import register_dataclass

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group, spmd_mesh_size
from torchtitan.models.base.module import Module
from torchtitan.models.common.attn_gym import lightning_indexer, paged_lightning_indexer
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.tools.utils import has_cuda_capability

from .attention import VarlenAttentionMetadata

# Shape suffixes: T = queries, H = heads, D = head width, K = selected slots,
# S = candidate pool size, W = keys per page.


def packed_gather_indices(
    topk_indices_TK: torch.Tensor,
    attention_metadata: VarlenAttentionMetadata,
) -> torch.Tensor:
    """Translate document-local selections into safe packed-pool indices."""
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
    gather_TK = topk_indices_TK + attention_metadata.cu_seq_k[doc_T, None]

    # Empty documents can start at the end of the pool; invalid slots read row 0.
    return gather_TK.masked_fill_(topk_indices_TK < 0, 0)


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
        attention_metadata: VarlenAttentionMetadata,
        return_scores: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select top-k candidates per query token.

        Uses Attention Gym's ``lightning_indexer`` for discrete selection and
        recomputes the selected logits when the distillation loss needs them.
        With packed documents, returned indices are local to the query's
        document in the packed candidate pool.

        Returns:
            ``(indices, scores)``. ``indices`` is int32
            ``[T, min(topk, max_k)]`` with ``-1`` in unusable slots.
            When requested, ``scores`` holds the selected logits with ``-inf``
            in unusable slots. Otherwise it has shape ``[T, 0]``.
        """
        k = min(self.topk, attention_metadata.max_k)
        with torch.no_grad():
            topk_indices = self._select_blocks(
                idx_q,
                idx_k,
                idx_w,
                k,
                attention_metadata=attention_metadata,
            )

        if not return_scores:
            return topk_indices, idx_q.new_empty((idx_q.size(0), 0))

        valid_TK = topk_indices >= 0
        gather_indices_TK = packed_gather_indices(topk_indices, attention_metadata)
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

    def _select_blocks(
        self,
        idx_q,
        idx_k,
        idx_w,
        topk: int,
        *,
        attention_metadata: VarlenAttentionMetadata,
    ) -> torch.Tensor:
        """Return int32 ``[T, topk]`` document-local selections."""
        # The fused kernels need fp16/bf16 on NVIDIA SM90 or newer and do not
        # fall back; CPU, fp32, ROCm, and older GPUs use the reference
        # implementation.
        fused = (
            idx_q.is_cuda
            and idx_q.dtype in (torch.float16, torch.bfloat16)
            and has_cuda_capability(9, 0)
        )
        return lightning_indexer(
            idx_q.unsqueeze(0),
            idx_k.unsqueeze(0),
            idx_w.unsqueeze(0),
            topk,
            causal=True,
            compress_ratio=self.ratio,
            cu_seqlens=attention_metadata.cu_seq_q,
            cu_seqlens_k=attention_metadata.cu_seq_k,
            impl="fused" if fused else "reference",
        ).squeeze(0)


# Pages overlap (one starts at every key row); 1024 keys keeps the page table small.
_KEYS_PER_PAGE = 1024


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextParallelIndexerMetadata(VarlenAttentionMetadata):
    """Local query offsets, global key offsets and each document's query end."""

    seqused_k: torch.Tensor
    block_table: torch.Tensor

    def annotate_spmd_types(self) -> None:
        for value in (self.cu_seq_q, self.seqused_k):
            spmd.assert_type(
                value, spmd.R, {MeshAxisName.DP: spmd.V, MeshAxisName.CP: spmd.V}
            )
        for value in (self.cu_seq_k, self.block_table):
            spmd.assert_type(value, spmd.R, {MeshAxisName.DP: spmd.V})


register_dataclass(ContextParallelIndexerMetadata)


def prepare_cp_indexer_metadata(
    attention_metadata: VarlenAttentionMetadata,
    *,
    permutation: torch.Tensor | None,
) -> ContextParallelIndexerMetadata:
    """Build this CP rank's indexer metadata from global document offsets."""
    if permutation is not None:
        raise ValueError(
            "Context-parallel indexer selection requires contiguous token shards "
            "without a permutation."
        )
    cp_group = spmd_mesh_group(MeshAxisName.CP)
    if cp_group is None:
        raise RuntimeError(
            "CP metadata preparation requires an active multi-rank CP mesh axis."
        )
    cu_seq = attention_metadata.cu_seq_q
    num_local_tokens = cu_seq[-1] // cp_group.size()
    start = dist.get_rank(cp_group) * num_local_tokens
    end = start + num_local_tokens
    through_end = cu_seq.clamp(max=end)
    return ContextParallelIndexerMetadata(
        cu_seq_q=through_end.clamp(min=start) - start,
        cu_seq_k=attention_metadata.cu_seq_k,
        max_q=attention_metadata.max_q,
        max_k=attention_metadata.max_k,
        window_size=attention_metadata.window_size,
        seqused_k=torch.diff(through_end),
        block_table=attention_metadata.cu_seq_k[:-1, None]
        + torch.arange(
            0,
            attention_metadata.max_k,
            _KEYS_PER_PAGE,
            device=cu_seq.device,
            dtype=torch.int32,
        ),
    )


class ContextParallelInnerIndexer(InnerIndexer):
    """InnerIndexer for this rank's queries, which can start inside a document."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerIndexer.Config):
        pass

    def _select_blocks(
        self,
        idx_q,
        idx_k,
        idx_w,
        topk: int,
        *,
        attention_metadata: VarlenAttentionMetadata,
    ) -> torch.Tensor:
        assert isinstance(attention_metadata, ContextParallelIndexerMetadata)
        pages_SDW = F.pad(idx_k, (0, 0, 0, _KEYS_PER_PAGE - 1)).unfold(
            0, _KEYS_PER_PAGE, 1
        )
        fused = (
            idx_q.is_cuda
            and idx_q.dtype in (torch.float16, torch.bfloat16)
            and has_cuda_capability(8, 0)
        )
        return paged_lightning_indexer(
            idx_q,
            pages_SDW.transpose(1, 2),
            idx_w,
            attention_metadata.block_table,
            attention_metadata.cu_seq_q,
            attention_metadata.seqused_k,
            topk=topk,
            compress_ratio=self.ratio,
            impl="fused" if fused else "reference",
        )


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
    # Use the main kernel normalization, including any window and sink.
    logits_THK = logits_THK * softmax_scale - attn_lse_TH[:, :, None].float()
    logits_THK = logits_THK.masked_fill(~valid_TK[:, None], -torch.inf)
    return logits_THK.exp().sum(dim=1) / num_heads


class SparseIndexerLoss(AuxLoss):
    """Distill selected attention using the main kernel's LSE.

    The head-aggregated, L1-normalized target follows DeepSeek-V3.2 Sec. 2.1
    (https://arxiv.org/html/2512.02556v1#S2.SS1.SSS1), inherited by V4's CSA.
    Optional mass weighting multiplies each row's KL by its mean selected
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
        chunk_size: int = 128
        mass_weighted: bool = False

        def __post_init__(self):
            if self.num_heads <= 0 or self.chunk_size <= 0:
                raise ValueError("num_heads and chunk_size must be positive.")

    def __init__(self, config: Config):
        super().__init__(config)
        self.softmax_scale = config.softmax_scale
        self.num_heads = config.num_heads
        self.chunk_size = config.chunk_size
        self.mass_weighted = config.mass_weighted

    @torch.no_grad()
    def _teacher(
        self,
        q_THD: torch.Tensor,
        keys_SD: torch.Tensor,
        topk_indices_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        attention_metadata: VarlenAttentionMetadata,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tp_size = spmd_mesh_size("tp")
        if q_THD.size(1) * tp_size != self.num_heads:
            raise ValueError("Teacher head count does not match the TP-sharded query.")
        gather_TK = packed_gather_indices(topk_indices_TK, attention_metadata)

        # One bf16/fp16 GEMM that sums in fp32: ~2.5x faster than the fp32 einsum below
        # (GB300), and the keys are gathered at half the size. aten::bmm.dtype has no CPU
        # kernel. keys_SD already has q's dtype: gather_attn requires it.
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
                keys_TKD = keys_SD[gather_TK[start:stop]]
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
        keys_SD: torch.Tensor,
        topk_indices_TK: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        attention_metadata: VarlenAttentionMetadata,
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
            keys_SD,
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
        return self.inject(raw_sum, carrier=carrier, denominator=denominator)
