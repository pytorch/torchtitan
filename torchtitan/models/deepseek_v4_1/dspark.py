# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DSpark, V4.1's semi-autoregressive drafter, and its training objective.

Every main token p anchors one draft block of S positions. The block's inputs
are token p + 1 followed by S - 1 noise tokens; position i predicts token
p + 2 + i, so it is MTP depth i + 1. Each draft query attends the drafter's
keys of the last ``window`` main tokens up to p and, bidirectionally, the S
keys of its own block.

T: main tokens, S: draft positions per block, N: draft tokens (T * S),
C: HC branches, D: model width, F: concatenated backbone features,
R: Markov rank, V: vocabulary, K: attended keys per draft query.
"""

import math
from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.components.loss import IGNORE_INDEX, Loss
from torchtitan.models.base.module import Module
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm

from .attention import DeepSeekV41Attention, rms_norm
from .mhc import mix_branches
from .model import DeepSeekV41TransformerBlock


def draft_attention_indices(positions_T, *, block_size: int, window: int):
    """Keys of every draft query in the pool ``[main keys; draft keys]``.

    Row ``p * S + i`` lists main keys p - window + 1 .. p of p's document (-1
    before the document start), then the S draft keys of block p.
    """
    num_tokens = positions_T.size(0)
    lookback_K = torch.arange(window - 1, -1, -1, device=positions_T.device)
    context_TK = torch.arange(num_tokens, device=positions_T.device)[:, None]
    context_TK = torch.where(
        positions_T[:, None] >= lookback_K, context_TK - lookback_K, -1
    )
    drafts_TS = num_tokens + torch.arange(
        num_tokens * block_size, device=positions_T.device
    ).view(num_tokens, block_size)
    indices_TK = torch.cat((context_TK, drafts_TS), -1).int()
    return indices_TK.repeat_interleave(
        block_size, dim=0, output_size=num_tokens * block_size
    )


class DSparkAttention(DeepSeekV41Attention):
    """Sliding-window MLA over the drafter's main-token keys and its draft block."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41Attention.Config):
        def __post_init__(self):
            super(DSparkAttention.Config, self).__post_init__()
            if self.compressor is not None or self.indexer is not None:
                raise ValueError("DSpark attention uses no compressed keys.")
            if self.inner_attention.window_size:
                raise ValueError(
                    "DSpark lists every key explicitly; set the inner "
                    "attention window_size to 0."
                )

    def forward(  # pyrefly: ignore [bad-param-name-override]
        self,
        x_ND,
        global_k_SD,
        index_k_SD,
        indices_NK,
        scores_NK,
        candidates_NP,
        *,
        positions,
        main_x_TD,
        main_positions_T,
        draft_indices_NK,
        attention_metadata=None,
        aux_loss_denominator=None,
        padding_mask=None,
    ):
        x_ND = self._gather_input(x_ND)
        _, q_NHD = self._query(x_ND, positions)
        # One wkv projects both key sets inside the same checkpoint.
        with remat.name_scope("draft_kv"):
            draft_k_ND = self._local_kv(x_ND, positions)
        with remat.name_scope("main_kv"):
            main_k_TD = self._local_kv(main_x_TD, main_positions_T)
        out_NHD = self.inner_attention(
            q_NHD,
            draft_k_ND,
            torch.cat((main_k_TD, draft_k_ND)),
            draft_indices_NK,
            scores_NK,
            self.attn_sink.weight.squeeze(-1),
        )
        return (
            self._output(out_NHD, positions),
            global_k_SD,
            index_k_SD,
            indices_NK,
            scores_NK,
            candidates_NP,
        )


class MarkovHead(Module):
    """Low-rank logit bias from the previous draft token."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        embed: VocabParallelEmbedding.Config
        head: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.embed = config.embed.build()
        self.head = config.head.build()

    def forward(self, previous_tokens_N):
        embedded_NR = self.embed(previous_tokens_N)
        return self.head(embedded_NR), embedded_NR


class ConfidenceHead(Module):
    """FP32 logit of each draft position's conditional acceptance probability."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.proj = config.proj.build()

    def forward(self, hidden_ND, markov_NR):
        return self.proj(torch.cat((hidden_ND, markov_NR), -1).float()).squeeze(-1)


class DSparkBlock(DeepSeekV41TransformerBlock):
    """A V4.1 block over draft tokens; the first and last own DSpark's extra parts.

    The first block projects the backbone features into ``main_x``; the last
    applies the final norm, the Markov head, and the confidence head. They run
    inside the block so FSDP gathers their parameters with it.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41TransformerBlock.Config):
        attention: DSparkAttention.Config  # pyrefly: ignore [bad-override]
        main_proj: Linear.Config | None = None
        main_norm: RMSNorm.Config | None = None
        norm: RMSNorm.Config | None = None
        markov_head: MarkovHead.Config | None = None
        confidence_head: ConfidenceHead.Config | None = None

        def __post_init__(self):
            super(DSparkBlock.Config, self).__post_init__()
            if self.engram is not None:
                raise ValueError("DSpark blocks have no Engram.")
            if (self.main_proj is None) != (self.main_norm is None):
                raise ValueError(
                    "DSpark main_proj and main_norm must be configured together."
                )
            heads = (self.norm, self.markov_head, self.confidence_head)
            if len({head is None for head in heads}) > 1:
                raise ValueError(
                    "DSpark norm, markov_head and confidence_head must be "
                    "configured together."
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self.main_proj = (
            config.main_proj.build() if config.main_proj is not None else None
        )
        self.main_norm: RMSNorm | None = (
            config.main_norm.build() if config.main_norm is not None else None
        )
        self.norm: RMSNorm | None = (
            config.norm.build() if config.norm is not None else None
        )
        self.markov_head = (
            config.markov_head.build() if config.markov_head is not None else None
        )
        self.confidence_head = (
            config.confidence_head.build()
            if config.confidence_head is not None
            else None
        )

    def forward(  # pyrefly: ignore [bad-param-name-override]
        self,
        x_NCD,
        pre_NC,
        main_x_TD,
        *,
        main_features_TF,
        positions,
        main_positions_T,
        draft_indices_NK,
        previous_tokens_N,
        padding_mask,
        aux_loss_denominator=None,
    ):
        """Return ``(x, pre_mix, main_x)``, or on the last block the normalized
        hidden state, the Markov logit bias, and the confidence logits."""
        if self.main_proj is not None:
            assert self.main_norm is not None
            main_x_TD = self.main_proj(main_features_TF)
            remat.recompute_needs_tensor(main_x_TD)
            main_x_TD = rms_norm(self.main_norm, main_x_TD)
        # Draft blocks carry no shared KV, index or candidate state.
        with spmd.no_typecheck():
            empty_SD = x_NCD.new_empty(0, self.attention.config.head_dim)
            empty_NK = torch.empty(
                x_NCD.size(0), 0, dtype=torch.int32, device=x_NCD.device
            )
            scores_NK = x_NCD.new_empty(x_NCD.size(0), 0, dtype=torch.float32)
        x_NCD, pre_NC, *_ = super().forward(
            x_NCD,
            pre_NC,
            empty_SD,
            empty_SD,
            empty_NK,
            scores_NK,
            empty_NK,
            positions=positions,
            padding_mask=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
            main_x_TD=main_x_TD,
            main_positions_T=main_positions_T,
            draft_indices_NK=draft_indices_NK,
        )
        if self.norm is None:
            return x_NCD, pre_NC, main_x_TD
        assert self.markov_head is not None and self.confidence_head is not None
        mixed_ND = mix_branches(x_NCD, pre_NC)
        bias_NV, markov_NR = self.markov_head(previous_tokens_N)
        remat.recompute_needs_tensor(bias_NV)
        # The confidence head reads the mixed residual before the final norm.
        confidence_N = self.confidence_head(mixed_ND, markov_NR)
        return rms_norm(self.norm, mixed_ND), bias_NV, confidence_N


class DSparkLoss(Loss[tuple[torch.Tensor, ...]]):
    """DSpark's objective (Cheng et al., 2026, arXiv:2607.05147, Eq. 8-12).

    For draft position k = 1..S, with weight w_k = exp(-(k - 1) / S):

        ce_k   = -log p_k(x_k)                         token cross entropy
        l1_k   = ||p_k - q_k||_1                       twice the total variation
        conf_k = BCE(c_k, 1 - l1_k / 2)                acceptance-rate target
        loss   = sum_k w_k (ce_weight ce_k + tv_weight l1_k
                            + confidence_weight conf_k)

    p_k is the draft distribution and q_k the backbone's distribution for the
    same token; each term is averaged over the valid tokens of depth k.
    ``pred`` is ``(main_logits_TV, draft_logits_TSV, confidence_TS)`` and
    ``labels`` the main labels plus one rolled label tensor per depth. The main
    cross entropy is reported as a metric: the backbone is frozen.

    TODO: every token anchors a block, so the draft logits and the saved FP32
    softmax terms cost about 90 * T * V bytes per microbatch (~40 GB at the
    released vocab and T = 4096). Chunk the head and loss over tokens, or
    sample anchors as the paper does, before training the released drafter.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        # Defaults are the paper's Eq. 12 weights.
        ce_weight: float = 0.1
        tv_weight: float = 0.9
        confidence_weight: float = 1.0

    def __init__(self, config: Config):
        self.ce_weight = config.ce_weight
        self.tv_weight = config.tv_weight
        self.confidence_weight = config.confidence_weight

    def __call__(
        self,
        pred: tuple[torch.Tensor, ...],
        labels: tuple[torch.Tensor, ...],
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del loss_inputs
        main_logits_TV, draft_logits_TSV, confidence_TS = pred
        num_tokens, block_size, _ = draft_logits_TSV.shape
        if len(labels) != block_size + 1:
            raise ValueError(
                f"DSparkLoss needs main labels plus {block_size} draft depths "
                f"(dataloader.num_mtp_layers={block_size}), got {len(labels)}."
            )
        if global_loss_token_counts is not None and (
            global_loss_token_counts.numel() != block_size + 1
        ):
            raise ValueError("DSparkLoss needs one token count per depth.")

        def count(depth, valid_T):
            if global_loss_token_counts is None:
                return valid_T.sum().clamp_min(1)
            return global_loss_token_counts[depth].clamp_min(1)

        main_labels_T = labels[0]
        with torch.no_grad():
            main_ce = F.cross_entropy(
                main_logits_TV.float(),
                main_labels_T,
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            ) / count(0, main_labels_T != IGNORE_INDEX)
            # The backbone's distribution for token p + 1 + k is main row p + k.
            target_logp_TV = main_logits_TV.detach().float().log_softmax(-1)
        metrics = {"dspark/main/loss/mean": main_ce}
        loss = draft_logits_TSV.new_zeros((), dtype=torch.float32)
        for depth, labels_T in enumerate(labels[1:], 1):
            rows = num_tokens - depth
            valid_P = labels_T[:rows] != IGNORE_INDEX
            draft_logp_PV = draft_logits_TSV[:rows, depth - 1].float().log_softmax(-1)
            ce_P = -draft_logp_PV.gather(
                -1, labels_T[:rows].clamp_min(0)[:, None]
            ).squeeze(-1)
            l1_P = (draft_logp_PV.exp() - target_logp_TV[depth:].exp()).abs().sum(-1)
            confidence_P = F.binary_cross_entropy_with_logits(
                confidence_TS[:rows, depth - 1],
                (1 - l1_P / 2).detach(),
                reduction="none",
            )
            denominator = count(depth, valid_P)
            terms = {
                "ce": (ce_P * valid_P).sum() / denominator,
                "l1": (l1_P * valid_P).sum() / denominator,
                "confidence_bce": (confidence_P * valid_P).sum() / denominator,
            }
            weight = math.exp(-(depth - 1) / block_size)
            loss = loss + weight * (
                self.ce_weight * terms["ce"]
                + self.tv_weight * terms["l1"]
                + self.confidence_weight * terms["confidence_bce"]
            )
            metrics.update(
                {
                    f"dspark/depth-{depth}/{name}/mean": value.detach()
                    for name, value in terms.items()
                }
            )
        return loss, metrics
