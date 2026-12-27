# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DSpine2 parallel speculative decoding config, routing guard, and static verifier.

Free of top-level SGLang imports so CPU unit tests run without SGLang installed.
Shape suffixes: B=batch, K=proposals excluding anchor, W=K+1 verify width, V=vocab.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn, Tensor

# Exact DeepSeek-V4 DSpine2 draft identity; rejects unrelated dspine2_config models.
DSPINE2_DEEPSEEK_V4_ARCHITECTURE = "DeepseekV4DSpine2DraftModel"
DSPINE2_DEEPSEEK_V4_ARCH_ID = "deepseek_v4_dspine2"
DSPINE2_SGLANG_SERVER_ARG_KEYS = frozenset(
    {
        "speculative_algorithm",
        "speculative_draft_model_path",
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
    }
)


@dataclass(kw_only=True, slots=True)
class DSpine2Config:
    """Configuration for DSpine2 parallel speculative decoding in ``SGLangEngine``."""

    draft_model_path: str
    # Default 8 proposals -> verify width 9, matching DSpine2-b8 checkpoints.
    num_proposals: int = 8
    pad_token_id: int = 0
    speculative_algorithm: Literal["DSPINE"] = "DSPINE"

    def __post_init__(self) -> None:
        if not self.draft_model_path or not self.draft_model_path.strip():
            raise ValueError("draft_model_path must be a non-empty path or repo id")
        if self.num_proposals < 1:
            raise ValueError(
                f"num_proposals must be positive, got {self.num_proposals}"
            )
        if self.pad_token_id < 0:
            raise ValueError(
                f"pad_token_id must be non-negative, got {self.pad_token_id}"
            )
        if self.speculative_algorithm != "DSPINE":
            raise ValueError(
                f"speculative_algorithm must be 'DSPINE', got {self.speculative_algorithm!r}"
            )

    @property
    def verify_width(self) -> int:
        """Number of fixed verify positions per request, including the anchor."""
        return self.num_proposals + 1

    def to_sglang_server_kwargs(self) -> dict[str, Any]:
        """Return SGLang ``ServerArgs`` fields owned by this DSpine2 config."""
        return {
            "speculative_algorithm": self.speculative_algorithm,
            "speculative_draft_model_path": self.draft_model_path,
            # Parallel DSpine2 drafts K tokens in 1 step (topk=1) and verifies W=K+1.
            "speculative_num_steps": 1,
            "speculative_eagle_topk": 1,
            "speculative_num_draft_tokens": self.verify_width,
        }


def validate_dspine2_draft_config(
    config_dict: Mapping[str, Any],
    *,
    expected_num_proposals: int | None = None,
    expected_vocab_size: int | None = None,
) -> None:
    """Validate that a draft ``config.json`` matches the DeepSeek-V4 DSpine2 contract."""
    archs = config_dict.get("architectures")
    if not isinstance(archs, list) or DSPINE2_DEEPSEEK_V4_ARCHITECTURE not in archs:
        raise ValueError(
            f"expected architecture {DSPINE2_DEEPSEEK_V4_ARCHITECTURE!r}, got {archs!r}"
        )

    dcfg = config_dict.get("dspine2_config")
    if dcfg is not None:
        if not isinstance(dcfg, Mapping):
            raise ValueError(
                f"dspine2_config must be a mapping, got {type(dcfg).__name__}"
            )
        arch_id = dcfg.get("arch")
        if arch_id is not None and arch_id != DSPINE2_DEEPSEEK_V4_ARCH_ID:
            raise ValueError(
                f"incompatible dspine2_config.arch: expected "
                f"{DSPINE2_DEEPSEEK_V4_ARCH_ID!r}, got {arch_id!r}"
            )
        if expected_num_proposals is not None:
            cfg_k = dcfg.get("num_proposals")
            if cfg_k is not None and int(cfg_k) != expected_num_proposals:
                raise ValueError(
                    f"num_proposals mismatch: expected {expected_num_proposals}, got {cfg_k}"
                )
            cfg_w = dcfg.get("verify_width")
            if cfg_w is not None and int(cfg_w) != expected_num_proposals + 1:
                raise ValueError(
                    f"verify_width mismatch: expected {expected_num_proposals + 1}, got {cfg_w}"
                )

    if expected_vocab_size is not None:
        text_cfg = config_dict.get("text_config")
        vocab = config_dict.get("vocab_size")
        if vocab is None and isinstance(text_cfg, Mapping):
            vocab = text_cfg.get("vocab_size")
        if vocab is not None and int(vocab) != expected_vocab_size:
            raise ValueError(
                f"vocab_size mismatch: target={expected_vocab_size}, draft={vocab}"
            )


def validate_dspine2_draft_dir(
    draft_model_path: str,
    *,
    expected_num_proposals: int,
    expected_vocab_size: int,
) -> dict[str, Any] | None:
    """Validate a local DSpine2 draft directory's ``config.json`` fail-closed."""
    draft_dir = Path(draft_model_path)
    if not draft_dir.exists():
        return None
    if not draft_dir.is_dir():
        raise ValueError(f"draft_model_path is not a directory: {draft_model_path!r}")
    cfg_file = draft_dir / "config.json"
    if not cfg_file.is_file():
        raise ValueError(f"draft directory missing config.json: {draft_model_path!r}")
    cfg_dict = json.loads(cfg_file.read_text(encoding="utf-8"))
    if not isinstance(cfg_dict, dict):
        raise ValueError(
            f"expected JSON object in {cfg_file}, got {type(cfg_dict).__name__}"
        )
    validate_dspine2_draft_config(
        cfg_dict,
        expected_num_proposals=expected_num_proposals,
        expected_vocab_size=expected_vocab_size,
    )
    return cfg_dict


@dataclass(slots=True)
class StaticDraftLayout:
    """Fixed-width ``[B, W]`` padded tree tensors (slot 0 is the anchor)."""

    token_ids: Tensor
    parent_ids: Tensor
    valid_mask: Tensor
    depth: Tensor
    slot_ids: Tensor
    causal_mask: Tensor | None = None


@dataclass(slots=True)
class VerificationResult:
    """Fixed-shape verification outputs returned by ``verify_static``."""

    predicted_tokens: Tensor
    match_mask: Tensor
    accepted_mask: Tensor
    selected_path_nodes: Tensor
    selected_path_mask: Tensor
    committed_tokens: Tensor
    commit_lengths: Tensor
    next_tokens: Tensor


def _compute_depths(parent_BW: Tensor, valid_BW: Tensor) -> Tensor:
    batch, width = parent_BW.shape
    cols = [torch.zeros((batch,), dtype=torch.int64, device=parent_BW.device)]
    for slot in range(1, width):
        par_B1 = parent_BW[:, slot : slot + 1].clamp(0, slot - 1)
        par_d_B = torch.gather(torch.stack(cols, dim=1), 1, par_B1).squeeze(1)
        cols.append(par_d_B + valid_BW[:, slot].to(torch.int64))
    return torch.stack(cols, dim=1)


def build_static_layout(
    anchor_B: Tensor,
    proposal_BK: Tensor,
    parent_BK: Tensor,
    valid_BK: Tensor | None = None,
) -> StaticDraftLayout:
    """Build a fixed-width ``[B, W]`` layout from anchor and proposal tensors."""
    if anchor_B.ndim != 1:
        raise ValueError("anchor_tokens must have shape [B]")
    if valid_BK is None:
        valid_BK = torch.ones_like(proposal_BK, dtype=torch.bool)
    if proposal_BK.ndim != 2 or parent_BK.shape != proposal_BK.shape:
        raise ValueError("proposal_tokens and proposal_parent must have shape [B, K]")
    if valid_BK.shape != proposal_BK.shape or valid_BK.dtype != torch.bool:
        raise ValueError("proposal_valid must be a bool tensor with shape [B, K]")
    int_dts = (torch.int32, torch.int64)
    if proposal_BK.dtype not in int_dts or parent_BK.dtype not in int_dts:
        raise ValueError("proposal_tokens and proposal_parent must be int32 or int64")
    batch, num_k = proposal_BK.shape
    if anchor_B.shape[0] != batch or num_k < 1:
        raise ValueError("batch size mismatch or empty proposals")
    width = num_k + 1
    if torch.any(parent_BK < 0) or torch.any(parent_BK >= width):
        raise ValueError("proposal_parent index is outside [0, W)")

    dev = proposal_BK.device
    par_i64_BK = parent_BK.to(torch.int64)
    child_K = torch.arange(1, width, device=dev, dtype=torch.int64)
    if torch.any(valid_BK & (par_i64_BK >= child_K.unsqueeze(0))):
        raise ValueError("every valid child must reference an earlier slot")

    ones_B1 = torch.ones((batch, 1), dtype=torch.bool, device=dev)
    zeros_B1 = torch.zeros((batch, 1), dtype=torch.int64, device=dev)
    valid_BW = torch.cat((ones_B1, valid_BK), dim=1)
    tok_BW = torch.cat((anchor_B[:, None], proposal_BK), dim=1)
    par_BW = torch.cat((zeros_B1, par_i64_BK), dim=1).clamp(0, width - 1)
    slots_W = torch.arange(width, device=dev, dtype=torch.int64)
    cur_BW = slots_W.unsqueeze(0).expand(batch, width)
    masks = [
        F.one_hot(slots_W, width).to(torch.bool).unsqueeze(0).expand(batch, -1, -1)
    ]
    for _ in range(width - 1):
        cur_BW = torch.gather(par_BW, 1, cur_BW)
        masks.append(F.one_hot(cur_BW, width).to(torch.bool))
    causal_BWW = (
        torch.stack(masks, dim=0).any(dim=0)
        & valid_BW.unsqueeze(1)
        & valid_BW.unsqueeze(2)
    )
    return StaticDraftLayout(
        token_ids=tok_BW,
        parent_ids=par_BW,
        valid_mask=valid_BW,
        depth=_compute_depths(par_BW, valid_BW),
        slot_ids=slots_W,
        causal_mask=causal_BWW,
    )


def verify_static(layout: StaticDraftLayout, logits_BWV: Tensor) -> VerificationResult:
    """Verify a fixed-width draft tree using graph-capturable tensor ops only."""
    if logits_BWV.ndim != 3 or logits_BWV.shape[:2] != layout.token_ids.shape:
        raise ValueError("target_logits must have shape [B, W, V] matching layout")
    if not logits_BWV.is_floating_point():
        raise ValueError("target_logits must be a floating-point tensor")
    batch, width = layout.token_ids.shape
    dev = logits_BWV.device
    idx_BWV = layout.parent_ids.unsqueeze(-1).expand(batch, width, logits_BWV.shape[-1])
    pred_BW = torch.argmax(torch.gather(logits_BWV, 1, idx_BWV), dim=-1)
    match_BW = pred_BW.eq(layout.token_ids) & layout.valid_mask
    acc_cols = [torch.ones((batch,), dtype=torch.bool, device=dev)]
    for slot in range(1, width):
        par_B1 = layout.parent_ids[:, slot : slot + 1].clamp(0, slot - 1)
        par_ok_B = torch.gather(torch.stack(acc_cols, dim=1), 1, par_B1).squeeze(1)
        acc_cols.append(match_BW[:, slot] & par_ok_B)
    acc_BW = torch.stack(acc_cols, dim=1) & layout.valid_mask
    ones_B1 = torch.ones((batch, 1), dtype=torch.bool, device=dev)
    acc_BW = torch.cat((ones_B1, acc_BW[:, 1:]), dim=1)

    best_n_B = torch.zeros((batch,), dtype=torch.int64, device=dev)
    best_d_B = torch.zeros((batch,), dtype=torch.int64, device=dev)
    for slot in range(1, width):
        cand_B = acc_BW[:, slot] & (layout.depth[:, slot] >= best_d_B)
        best_n_B = torch.where(cand_B, torch.full_like(best_n_B, slot), best_n_B)
        best_d_B = torch.where(cand_B, layout.depth[:, slot], best_d_B)

    cur_B = best_n_B
    rev_cols = [cur_B]
    for _ in range(width - 1):
        cur_B = torch.gather(layout.parent_ids, 1, cur_B[:, None]).squeeze(1)
        rev_cols.append(cur_B)
    rev_BW = torch.stack(rev_cols, dim=1)

    path_BW = torch.zeros_like(rev_BW)
    slots_1W = layout.slot_ids.unsqueeze(0)
    for dist in range(width):
        out_B = best_d_B - dist
        upd_BW = slots_1W.eq(out_B.unsqueeze(1)) & (out_B >= 0).unsqueeze(1)
        path_BW = torch.where(upd_BW, rev_BW[:, dist : dist + 1], path_BW)

    pmask_BW = slots_1W <= best_d_B.unsqueeze(1)
    comm_BW = torch.where(
        pmask_BW,
        torch.gather(layout.token_ids, 1, path_BW),
        layout.token_ids[:, :1].expand(-1, width),
    )
    next_BW = torch.argmax(logits_BWV, dim=-1)
    next_B = torch.gather(next_BW, 1, best_n_B[:, None]).squeeze(1)
    return VerificationResult(
        predicted_tokens=pred_BW,
        match_mask=match_BW,
        accepted_mask=acc_BW,
        selected_path_nodes=path_BW,
        selected_path_mask=pmask_BW,
        committed_tokens=comm_BW,
        commit_lengths=best_d_B,
        next_tokens=next_B,
    )


class DSpine2StaticVerifier(nn.Module):
    """Fixed-width ``nn.Module`` verifier suitable for graph capture and replay."""

    def __init__(self, config: DSpine2Config) -> None:
        super().__init__()
        self.config = config

    def forward(
        self,
        token_ids_BW: Tensor,
        parent_ids_BW: Tensor,
        valid_mask_BW: Tensor,
        target_logits_BWV: Tensor,
    ) -> VerificationResult:
        """Verify pre-padded ``[B, W]`` tree inputs and ``[B, W, V]`` target logits."""
        if token_ids_BW.ndim != 2 or parent_ids_BW.shape != token_ids_BW.shape:
            raise ValueError("token_ids and parent_ids must have shape [B, W]")
        width = self.config.verify_width
        if token_ids_BW.shape[1] != width:
            raise ValueError(
                f"expected verify width {width}, got {token_ids_BW.shape[1]}"
            )
        if (
            valid_mask_BW.shape != token_ids_BW.shape
            or valid_mask_BW.dtype != torch.bool
        ):
            raise ValueError("valid_mask must be a bool tensor with shape [B, W]")
        par_BW = parent_ids_BW.to(torch.int64)
        layout = StaticDraftLayout(
            token_ids=token_ids_BW,
            parent_ids=par_BW,
            valid_mask=valid_mask_BW,
            depth=_compute_depths(par_BW, valid_mask_BW),
            slot_ids=torch.arange(width, device=token_ids_BW.device, dtype=torch.int64),
        )
        return verify_static(layout, target_logits_BWV)
