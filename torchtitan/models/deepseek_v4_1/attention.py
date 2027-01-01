# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CSA2 with explicit, differentiable state shared by Full/Reindex/Reuse layers.

T: tokens, S: compressed tokens, H: heads, D: latent width, K: selected keys,
C: candidate keys, G: output groups, R: output LoRA rank, P: pooling positions.
"""

from dataclasses import dataclass, replace

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch.export import register_dataclass

from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import Attention, VarlenAttentionMetadata
from torchtitan.models.common.attention.sparse_indexer import (
    InnerIndexer as SharedInnerIndexer,
    packed_gather_indices,
    selected_key_scores,
)
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import RoPE
from torchtitan.models.deepseek_v4.attention import (
    compressed_geometry,
    DeepSeekV4CompressedSparseAttentionMetadata,
    DSV4InnerAttention,
)

from .quantization import fp4_activation, fp8_activation


@dataclass(frozen=True, slots=True, kw_only=True)
class CSA2AttentionMetadata(VarlenAttentionMetadata):
    """Varlen offsets plus the geometry of each KV pool ratio, built once.

    Every V4.1 layer shares ``CSA2InnerAttention``, so one metadata object
    serves ratio 0 (no pool) and the pool ratios 1 and 2.
    """

    pools: dict[int, DeepSeekV4CompressedSparseAttentionMetadata]

    def annotate_spmd_types(self) -> None:
        VarlenAttentionMetadata.annotate_spmd_types(self)
        for pool in self.pools.values():
            pool.annotate_spmd_types()


register_dataclass(CSA2AttentionMetadata)


def _rotate_single_head_keys(rope: RoPE, k_SD, positions_S, *, rope_head_dim: int):
    """Rotate the RoPE slice of single-head keys; an empty pool stays empty."""
    if k_SD.size(0) == 0:
        return k_SD
    return torch.cat(
        (
            k_SD[:, :-rope_head_dim],
            rope(k_SD[:, None, -rope_head_dim:], positions=positions_S).squeeze(1),
        ),
        -1,
    )


class Compressor(Module):
    """Non-overlapping, per-feature softmax pooling; ratio one is a projection."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        ratio: int
        wkv: Linear.Config
        norm: RMSNorm.Config
        wgate: Linear.Config | None = None

        def __post_init__(self):
            if self.ratio not in (1, 2):
                raise ValueError(
                    f"CSA2 compressor ratio must be 1 or 2, got {self.ratio}."
                )
            if (self.wgate is not None) != (self.ratio == 2):
                raise ValueError("CSA2 compressors use a gate exactly when ratio is 2.")

    def __init__(self, config: Config):
        super().__init__()
        self.ratio = config.ratio
        self.wkv = config.wkv.build()
        self.norm = config.norm.build()
        self.wgate = config.wgate.build() if config.wgate is not None else None

    def forward(
        self,
        x_TD,
        positions_T,
        *,
        attention_metadata: CSA2AttentionMetadata,
    ):
        ratio = self.ratio
        if ratio == 1:
            latent_TD = self.wkv(x_TD)
            remat.recompute_needs_tensor(latent_TD)
            return self.norm(latent_TD), positions_T
        # First token of each pooled group, within its document.
        starts_S = attention_metadata.pools[ratio].group_start
        gather_SP = starts_S[:, None] + torch.arange(ratio, device=x_TD.device)
        with torch.autocast(device_type=x_TD.device.type, enabled=False):
            latent_TD = self.wkv(x_TD.float())
            remat.recompute_needs_tensor(latent_TD)
            latent_SPD = latent_TD[gather_SP]
            assert self.wgate is not None
            score_TD = self.wgate(x_TD.float())
            remat.recompute_needs_tensor(score_TD)
            score_SPD = score_TD[gather_SP]
            latent_SD = (latent_SPD * score_SPD.softmax(-2)).sum(-2).to(x_TD.dtype)
        return self.norm(latent_SD), positions_T[starts_S]


@torch.no_grad()
def hierarchical_select(
    q_THD,
    k_SD,
    weights_TH,
    positions_T,
    *,
    attention_metadata: DeepSeekV4CompressedSparseAttentionMetadata,
    topk: int,
    ratio: int,
    block_size: int,
    candidates_TC=None,
    num_candidate_blocks: int = 0,
    chunk_size: int = 1024,
):
    """Bound working scores by query/key chunks or the carried candidate pool.

    TODO: the eager chunk loops scan O(T^2 / chunk_size^2) chunks; replace them
    with a fused kernel before long-context training. Until then, chunks of 1024
    queries by 4096 keys keep launches few: smaller chunks were launch-bound.

    Candidate IDs and selected IDs are local to the query's document. The
    candidate source pins the newest reachable block before selecting blocks.
    Later Reindex layers gather and score only those candidate IDs.
    """
    width = min(k_SD.size(0), attention_metadata.max_k)
    selected_width = min(topk, width)
    candidate_width = (
        min(num_candidate_blocks, (width + block_size - 1) // block_size) * block_size
    )
    # Each query sees its document's first limit pool entries, which start at
    # offset in the packed pool.
    limits_T = (positions_T + 1) // ratio
    docs_T = torch.searchsorted(
        attention_metadata.cu_seq_q[1:],
        torch.arange(positions_T.numel(), device=positions_T.device, dtype=torch.int32),
        right=True,
    )
    offsets_T = attention_metadata.cu_seq_k[docs_T]
    selected, candidates = [], []
    if width == 0:
        return torch.empty(
            q_THD.size(0), 0, device=q_THD.device, dtype=torch.int32
        ), torch.empty(q_THD.size(0), 0, device=q_THD.device, dtype=torch.int32)
    for start in range(0, q_THD.size(0), chunk_size):
        stop = min(start + chunk_size, q_THD.size(0))
        q_QHD, w_QH = q_THD[start:stop].float(), weights_TH[start:stop].float()
        limit_Q = limits_T[start:stop]
        offset_Q = offsets_T[start:stop]
        best_QK = torch.full((stop - start, 0), -torch.inf, device=q_THD.device)
        indices_QK = torch.full_like(best_QK, -1, dtype=torch.int64)
        block_scores_QC = torch.full(
            (stop - start, 0),
            -torch.inf,
            device=q_THD.device,
        )
        blocks_QC = torch.full_like(block_scores_QC, -1, dtype=torch.int64)
        # Full scans stream keys. Reindex scans only the bounded candidates.
        scan_width = width if candidates_TC is None else candidates_TC.size(1)
        key_chunk = max(block_size, 4096 // block_size * block_size)
        for key_start in range(0, scan_width, key_chunk):
            key_stop = min(key_start + key_chunk, scan_width)
            ids_QS = (
                torch.arange(key_start, key_stop, device=q_THD.device).expand(
                    stop - start, -1
                )
                if candidates_TC is None
                else candidates_TC[start:stop, key_start:key_stop].long()
            )
            valid_QS = (ids_QS >= 0) & (ids_QS < limit_Q[:, None])
            gather_QS = (ids_QS.clamp_min(0) + offset_Q[:, None]).clamp_max(
                k_SD.size(0) - 1
            )
            logits_QHS = torch.einsum("qhd,qsd->qhs", q_QHD, k_SD[gather_QS].float())
            scores_QS = (
                (logits_QHS.relu() * w_QH[:, :, None])
                .sum(1)
                .masked_fill(~valid_QS, -torch.inf)
            )
            joined_QS = torch.cat((best_QK, scores_QS), -1)
            joined_ids_QS = torch.cat((indices_QK, ids_QS), -1)
            # Seed with actual scores. Extra -inf slots change topk's tie order.
            best_QK, picks_QK = joined_QS.topk(
                min(selected_width, joined_QS.size(-1)), -1, sorted=False
            )
            indices_QK = joined_ids_QS.gather(-1, picks_QK)
            if candidate_width:
                scores_QB = (
                    F.pad(
                        scores_QS,
                        (0, -scores_QS.size(-1) % block_size),
                        value=-torch.inf,
                    )
                    .unflatten(-1, (-1, block_size))
                    .amax(-1)
                )
                block_ids_QB = torch.arange(
                    key_start // block_size,
                    (key_stop + block_size - 1) // block_size,
                    device=q_THD.device,
                ).expand(stop - start, -1)
                scores_QB = scores_QB.masked_fill(
                    (limit_Q[:, None] > 0)
                    & (block_ids_QB == (limit_Q[:, None] - 1) // block_size),
                    torch.inf,
                )
                joined_QB = torch.cat((block_scores_QC, scores_QB), -1)
                joined_ids_QB = torch.cat((blocks_QC, block_ids_QB), -1)
                block_scores_QC, picks_QC = joined_QB.topk(
                    min(candidate_width // block_size, joined_QB.size(-1)),
                    -1,
                    sorted=False,
                )
                blocks_QC = joined_ids_QB.gather(-1, picks_QC)
        valid_QK = torch.isfinite(best_QK)
        indices_QK = indices_QK.masked_fill(~valid_QK, width).sort(-1).values
        selected.append(torch.where(indices_QK < width, indices_QK, -1).int())
        if candidate_width:
            ids_QCS = blocks_QC.unsqueeze(-1) * block_size + torch.arange(
                block_size, device=q_THD.device
            )
            valid_QCS = (block_scores_QC > -torch.inf).unsqueeze(-1) & (
                ids_QCS < limit_Q[:, None, None]
            )
            ids_QC = (
                ids_QCS.flatten(-2)
                .masked_fill(~valid_QCS.flatten(-2), width)
                .sort(-1)
                .values
            )
            candidates.append(torch.where(ids_QC < width, ids_QC, -1).int())
    selected_TK = torch.cat(selected)
    candidates_TC = (
        torch.cat(candidates)
        if candidates
        else torch.empty(q_THD.size(0), 0, device=q_THD.device, dtype=torch.int32)
    )
    return selected_TK, candidates_TC


class InnerIndexer(SharedInnerIndexer):
    """Select each query's top-k keys from the whole pool and score them.

    Selection is the shared ``InnerIndexer``'s; V4.1 sorts the selection in
    ascending key order and scores it in FP32, as DeepSeek's reference does.
    Subclasses only change how keys are selected.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(SharedInnerIndexer.Config):
        pass

    def _select(self, q_THD, index_k_SD, weights_TH, positions_T, candidates_TC, pool):
        """Return ``(indices_TK, candidates_TC)``; indices are ascending, -1 last."""
        indices_TK, _ = super().forward(
            q_THD, index_k_SD, weights_TH, attention_metadata=pool, return_scores=False
        )
        width = pool.max_k
        indices_TK = indices_TK.masked_fill(indices_TK < 0, width).sort(-1).values
        return torch.where(indices_TK < width, indices_TK, -1).int(), candidates_TC

    # V4.1 carries candidates and positions between layers.
    def forward(  # pyrefly: ignore [bad-param-name-override]
        self,
        q_THD,
        index_k_SD,
        weights_TH,
        positions_T,
        candidates_TC,
        *,
        attention_metadata: CSA2AttentionMetadata,
    ):
        """Return ``(indices_TK, scores_TK, candidates_TC)``.

        Indices are local to the query's document, with ``-1`` in unusable
        slots. Only the candidate source replaces the carried candidates.
        """
        pool = attention_metadata.pools[self.ratio]
        indices_TK, candidates_TC = self._select(
            q_THD, index_k_SD, weights_TH, positions_T, candidates_TC, pool
        )
        gather_TK = packed_gather_indices(indices_TK, pool)
        valid_TK = indices_TK >= 0
        q_THD, index_k_SD = q_THD.float(), index_k_SD.float()
        # Chunks of 128 queries bound the FP32 [T, H, K] logits.
        scores_TK = torch.cat(
            [
                selected_key_scores(
                    q_THD[start : start + 128],
                    index_k_SD,
                    weights_TH[start : start + 128],
                    gather_TK[start : start + 128],
                    valid_TK[start : start + 128],
                )
                for start in range(0, q_THD.size(0), 128)
            ]
        )
        return indices_TK, scores_TK, candidates_TC


class CandidateSourceIndexer(InnerIndexer):
    """Scan the whole pool and also keep each query's best candidate blocks.

    Later ``CandidateIndexer`` layers rescore only these candidates.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerIndexer.Config):
        num_candidate_blocks: int
        candidate_block_size: int

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_candidate_blocks = config.num_candidate_blocks
        self.candidate_block_size = config.candidate_block_size

    def _select(self, q_THD, index_k_SD, weights_TH, positions_T, candidates_TC, pool):
        return hierarchical_select(
            q_THD,
            index_k_SD,
            weights_TH,
            positions_T,
            attention_metadata=pool,
            topk=self.topk,
            ratio=self.ratio,
            num_candidate_blocks=self.num_candidate_blocks,
            block_size=self.candidate_block_size,
        )


class CandidateIndexer(CandidateSourceIndexer):
    """Rescore only the candidates carried from the candidate source."""

    @dataclass(kw_only=True, slots=True)
    class Config(CandidateSourceIndexer.Config):
        pass

    def _select(self, q_THD, index_k_SD, weights_TH, positions_T, candidates_TC, pool):
        indices_TK, _ = hierarchical_select(
            q_THD,
            index_k_SD,
            weights_TH,
            positions_T,
            attention_metadata=pool,
            topk=self.topk,
            ratio=self.ratio,
            candidates_TC=candidates_TC,
            block_size=self.candidate_block_size,
        )
        return indices_TK, candidates_TC


class Indexer(Module):
    """Own index queries, and own index keys only at a Full layer."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_heads: int
        head_dim: int
        rope_head_dim: int
        wq_b: Linear.Config
        weights_proj: Linear.Config
        rope: RoPE.Config
        inner_indexer: InnerIndexer.Config
        wk: Linear.Config | None = None
        k_norm: RMSNorm.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.wq_b, self.weights_proj = config.wq_b.build(), config.weights_proj.build()
        self.wk = config.wk.build() if config.wk is not None else None
        self.k_norm = config.k_norm.build() if config.k_norm is not None else None
        self.rope = config.rope.build()
        self.inner_indexer = config.inner_indexer.build()

    def forward(
        self,
        x_TD,
        qr_TR,
        latent_SD,
        key_positions_S,
        positions_T,
        index_k_SD,
        candidates_TC,
        *,
        attention_metadata: CSA2AttentionMetadata,
    ):
        cfg, rd = self.config, self.config.rope_head_dim
        if self.wk is not None:
            assert self.k_norm is not None
            k_SD = self.wk(latent_SD.detach())
            remat.recompute_needs_tensor(k_SD)
            k_SD = self.k_norm(k_SD)
            index_k_SD = _rotate_single_head_keys(
                self.rope, k_SD, key_positions_S, rope_head_dim=rd
            )
            index_k_SD = fp4_activation(index_k_SD)
        q_TD = self.wq_b(qr_TR.detach())
        remat.recompute_needs_tensor(q_TD)
        q_THD = q_TD.unflatten(-1, (cfg.num_heads, cfg.head_dim))
        q_THD = torch.cat(
            (q_THD[..., :-rd], self.rope(q_THD[..., -rd:], positions=positions_T)), -1
        )
        q_THD = fp4_activation(q_THD)
        weights_TH = self.weights_proj(x_TD.detach())
        remat.recompute_needs_tensor(weights_TH)
        weights_TH = weights_TH * (cfg.head_dim**-0.5 * cfg.num_heads**-0.5)
        indices_TK, scores_TK, candidates_TC = self.inner_indexer(
            q_THD,
            index_k_SD,
            weights_TH,
            positions_T,
            candidates_TC,
            attention_metadata=attention_metadata,
        )
        return index_k_SD, indices_TK, scores_TK, candidates_TC


class CSA2InnerAttention(DSV4InnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(DSV4InnerAttention.Config):
        index_topk: int

        # Returns every pool ratio's geometry, not one V4 variant's.
        def build_attention_metadata(  # pyrefly: ignore [bad-override]
            self, positions: torch.Tensor, **kwargs
        ) -> CSA2AttentionMetadata:
            """Build every pool ratio's geometry once per microbatch.

            Ratio 0 is V4's sliding-window default (an empty pool); pools use
            the ratios ``Compressor`` accepts, 1 and 2.
            """
            no_pool = DSV4InnerAttention.Config.build_attention_metadata(
                self, positions, **kwargs
            )
            pools = {0: no_pool}
            for ratio in (1, 2):
                pools[ratio] = replace(
                    no_pool, **compressed_geometry(no_pool, positions, ratio=ratio)
                )
            # The top-level offsets describe tokens; each pool describes its keys.
            return CSA2AttentionMetadata(
                cu_seq_q=no_pool.cu_seq_q,
                cu_seq_k=no_pool.cu_seq_q,
                max_q=no_pool.max_q,
                max_k=no_pool.max_q,
                window_size=no_pool.window_size,
                pools=pools,
            )

    def forward(
        self,
        q_THD,
        local_k_TD,
        global_k_SD,
        indices_TK,
        scores_TK,
        sink_H,
        *,
        attention_metadata: CSA2AttentionMetadata,
        aux_loss_denominator=None,
        padding_mask_T=None,
    ):
        return self._gather_attn(
            q_THD,
            local_k_TD,
            global_k_SD,
            indices_TK,
            sink_H,
            attention_metadata.pools[self.compress_ratio],
            topk_scores_TK=scores_TK,
            aux_loss_denominator=aux_loss_denominator,
            padding_mask_T=padding_mask_T,
        )


class DeepSeekV41Attention(Attention):
    """Local MLA plus a shared CSA2 pool. Every layer still follows the hidden chain."""

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        inner_attention: CSA2InnerAttention.Config  # pyrefly: ignore [bad-override]
        head_dim: int
        rope_head_dim: int
        num_groups: int
        o_lora_rank: int
        rope: RoPE.Config
        wq_a: Linear.Config
        q_norm: RMSNorm.Config
        wq_b: Linear.Config
        wkv: Linear.Config
        kv_norm: RMSNorm.Config
        wo_a: Linear.Config
        wo_b: Linear.Config
        # TODO: attn_sink is a per-head logit vector, not a Linear. Like V4, it
        # borrows Linear.Config for init, FP32 and TP sharding, so the weight is
        # (num_heads, 1) and is squeezed at each use; transforms that walk every
        # Linear (quantization, LoRA) also see it. Replace both models' wrapper
        # with a plain parameter in one follow-up.
        attn_sink: Linear.Config
        compressor: Compressor.Config | None = None
        indexer: Indexer.Config | None = None
        post_training_qat: bool = False
        """Fake-quantize the formats V4.1 adds in post-training: FP4 main KV, FP8
        sliding-window keys, and FP8 attention outputs."""

        @property
        def ratio(self) -> int:
            """The layer's pool ratio; 0 means a sliding-window-only layer."""
            return self.inner_attention.compress_ratio

        def __post_init__(self):
            Attention.Config.__post_init__(self)
            # Each submodule needs the ratio and top-k for its own computation.
            if self.compressor is not None and self.compressor.ratio != self.ratio:
                raise ValueError(
                    f"compressor uses pool ratio {self.compressor.ratio}, but "
                    f"the layer uses {self.ratio}."
                )
            if self.indexer is not None:
                inner_indexer = self.indexer.inner_indexer
                if (inner_indexer.ratio, inner_indexer.topk) != (
                    self.ratio,
                    self.inner_attention.index_topk,
                ):
                    raise ValueError(
                        f"indexer uses pool ratio {inner_indexer.ratio} and top-k "
                        f"{inner_indexer.topk}, but the layer uses {self.ratio} "
                        f"and {self.inner_attention.index_topk}."
                    )

        def flops(self, positions: torch.Tensor) -> int:
            from torchtitan.models.common.flops import quadratic_attention_flops

            inner_attention = self.inner_attention
            # A causal query at document position p reaches p + 1 tokens, at
            # most window_size of them uncompressed.
            num_tokens = positions + 1
            num_keys = num_tokens.clamp(max=inner_attention.window_size)
            index_flops = 0
            indexer = self.indexer
            index_dim = 0 if indexer is None else indexer.num_heads * indexer.head_dim
            if self.ratio:
                num_compressed_keys = num_tokens // self.ratio
                if indexer is not None:
                    num_scored_keys = num_compressed_keys
                    inner_indexer = indexer.inner_indexer
                    if isinstance(inner_indexer, CandidateIndexer.Config):
                        num_scored_keys = num_scored_keys.clamp(
                            max=inner_indexer.num_candidate_blocks
                            * inner_indexer.candidate_block_size
                        )
                    # Selection scores keys without grad (forward only).
                    index_flops += 2 * index_dim * int(num_scored_keys.sum())
                num_selected_keys = num_compressed_keys.clamp(
                    max=inner_attention.index_topk
                )
                if indexer is not None and inner_attention.aux_loss is not None:
                    # The indexer loss backpropagates through the top-k scores.
                    # Reuse layers also apply the loss to the carried scores, but
                    # autograd sums their gradients and runs this backward once.
                    # As in V4, the loss's teacher pass is not counted.
                    index_flops += 4 * index_dim * int(num_selected_keys.sum())
                num_keys = num_keys + num_selected_keys
            return index_flops + quadratic_attention_flops(
                num_heads=self.n_heads,
                qk_head_dim=self.head_dim,
                v_head_dim=self.head_dim,
                num_keys=num_keys,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.wq_a = config.wq_a.build()
        self.q_norm: RMSNorm = config.q_norm.build()
        self.wq_b = config.wq_b.build()
        self.wkv = config.wkv.build()
        self.kv_norm: RMSNorm = config.kv_norm.build()
        self.wo_a: Linear = config.wo_a.build()
        self.wo_b = config.wo_b.build()
        self.attn_sink: Linear = config.attn_sink.build()
        self.rope: RoPE = config.rope.build()
        # pyrefly: ignore [bad-override]
        self.inner_attention: CSA2InnerAttention = config.inner_attention.build()
        self.compressor = (
            config.compressor.build() if config.compressor is not None else None
        )
        self.indexer = config.indexer.build() if config.indexer is not None else None

    def _query(self, x_TD, positions):
        cfg, rd = self.config, self.config.rope_head_dim
        qr_TR = self.wq_a(x_TD)
        remat.recompute_needs_tensor(qr_TR)
        qr_TR = self.q_norm(qr_TR)
        q_THD = self.wq_b(qr_TR)
        remat.recompute_needs_tensor(q_THD)
        with spmd.local():
            q_THD = q_THD.view(x_TD.size(0), -1, cfg.head_dim)
            if spmd.is_type_checking():
                spmd.assert_type(
                    q_THD, {"dp": spmd.S(0), "cp": spmd.S(0), "tp": spmd.S(1)}
                )
        # V4.1 deliberately has no per-head query RMS normalization here.
        q_THD = torch.cat(
            (q_THD[..., :-rd], self.rope(q_THD[..., -rd:], positions=positions)), -1
        )
        return qr_TR, q_THD

    def _local_kv(self, x_TD, positions):
        cfg, rd = self.config, self.config.rope_head_dim
        local_k_TD = self.wkv(x_TD)
        remat.recompute_needs_tensor(local_k_TD)
        local_k_TD = self.kv_norm(local_k_TD)
        local_k_TD = _rotate_single_head_keys(
            self.rope, local_k_TD, positions, rope_head_dim=rd
        )
        if cfg.post_training_qat:
            with spmd.no_typecheck():
                local_k_TD = fp8_activation(local_k_TD)
        return local_k_TD

    def _output(self, out_THD, positions):
        cfg, rd = self.config, self.config.rope_head_dim
        num_tokens = out_THD.size(0)
        out_THD = torch.cat(
            (
                out_THD[..., :-rd],
                self.rope(out_THD[..., -rd:], positions=positions, inverse=True),
            ),
            -1,
        )
        with spmd.local():
            num_local_groups = cfg.num_groups * out_THD.size(1) // cfg.n_heads
            out_TGD = out_THD.reshape(num_tokens, num_local_groups, -1)
            weight_GRD = self.wo_a.weight.view(num_local_groups, cfg.o_lora_rank, -1)
            if spmd.is_type_checking():
                spmd.assert_type(
                    out_TGD, {"dp": spmd.S(0), "cp": spmd.S(0), "tp": spmd.S(1)}
                )
                spmd.assert_type(
                    weight_GRD, {"dp": spmd.R, "cp": spmd.R, "tp": spmd.S(0)}
                )
        if cfg.post_training_qat:
            with spmd.no_typecheck():
                out_TGD = fp8_activation(out_TGD)
            if spmd.is_type_checking():
                spmd.assert_type(
                    out_TGD, {"dp": spmd.S(0), "cp": spmd.S(0), "tp": spmd.S(1)}
                )
        out_TGR = torch.einsum("tgd,grd->tgr", out_TGD, weight_GRD)
        with spmd.local():
            out_TR = out_TGR.reshape(num_tokens, -1)
            if spmd.is_type_checking():
                spmd.assert_type(
                    out_TR, {"dp": spmd.S(0), "cp": spmd.S(0), "tp": spmd.S(1)}
                )
        return self.wo_b(out_TR)

    def forward(
        self,
        x_TD,
        global_k_SD,
        index_k_SD,
        indices_TK,
        scores_TK,
        candidates_TC,
        *,
        positions,
        attention_metadata: CSA2AttentionMetadata,
        aux_loss_denominator=None,
        padding_mask=None,
    ):
        cfg, rd = self.config, self.config.rope_head_dim
        x_TD = maybe_gather_tp_input(self, x_TD)
        qr_TR, q_THD = self._query(x_TD, positions)
        local_k_TD = self._local_kv(x_TD, positions)
        if self.compressor is not None:
            latent_SD, key_positions_S = self.compressor(
                x_TD, positions, attention_metadata=attention_metadata
            )
        else:
            latent_SD, key_positions_S = global_k_SD, None
        if self.indexer is not None:
            with spmd.no_typecheck():
                index_k_SD, indices_TK, scores_TK, candidates_TC = self.indexer(
                    x_TD,
                    qr_TR,
                    latent_SD,
                    key_positions_S,
                    positions,
                    index_k_SD,
                    candidates_TC,
                    attention_metadata=attention_metadata,
                )
        if self.compressor is not None:
            global_k_SD = _rotate_single_head_keys(
                self.rope, latent_SD, key_positions_S, rope_head_dim=rd
            )
            if cfg.post_training_qat:
                with spmd.no_typecheck():
                    global_k_SD = fp4_activation(global_k_SD, compressed_kv=True)
        out_THD = self.inner_attention(
            q_THD,
            local_k_TD,
            global_k_SD,
            indices_TK,
            scores_TK,
            self.attn_sink.weight.squeeze(-1),
            attention_metadata=attention_metadata,
            aux_loss_denominator=aux_loss_denominator,
            padding_mask_T=padding_mask,
        )
        return (
            self._output(out_THD, positions),
            global_k_SD,
            index_k_SD,
            indices_TK,
            scores_TK,
            candidates_TC,
        )
