# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""muP settings for the dense flavors, and the matching model and optimizer."""

from dataclasses import dataclass
from typing import cast

from torchtitan.components.optimizer import OptimizersContainer, ParamGroupConfig
from torchtitan.protocols.model_spec import ModelSpec

from . import model_registry, MuPConfig
from .model import GptTrainstationModel

_ADAMW_EPS = 1e-10


@dataclass(kw_only=True, slots=True)
class MuPTrainingConfig:
    """muP settings for a dense flavor, set on the CLI as ``--mup.<field>``.

    ``build_mup_dense`` turns these into both the model and the muP AdamW param
    groups, so the two always agree on ``m_width``. The init std is
    ``model_registry``'s default and AdamW eps is fixed.
    """

    m_width: float
    """Width multiplier (``dim / base_dim``). Logits scale by ``1 / m_width``;
    hidden matrices init with std ``initializer_range / sqrt(m_width)`` and train
    at ``lr / m_width``."""

    m_emb: float | None
    """Token embedding multiplier. ``None`` disables it."""

    m_residual: float | None
    """Residual branch multiplier. ``None`` disables it."""

    attention_multiplier: float | None
    """Attention logit scale. ``None`` uses the attention default."""

    lr: float
    """Base AdamW lr: norms, biases, embedding and LM head train at ``lr``,
    hidden matrices at ``lr / m_width``."""


def build_mup_dense(
    flavor: str,
    *,
    seq_len: int | None,
    mup: MuPTrainingConfig,
    vocab_size: int | None = None,
) -> tuple[ModelSpec, OptimizersContainer.Config]:
    """Build a dense flavor's ModelSpec and muP AdamW config from ``mup``.

    ``vocab_size`` is passed to ``model_registry`` as is; ``None`` keeps the
    flavor's default.
    """
    model_spec = model_registry(
        flavor,
        seq_len=seq_len,
        attention_multiplier=mup.attention_multiplier,
        mup_override=MuPConfig(
            m_width=mup.m_width, m_emb=mup.m_emb, m_residual=mup.m_residual
        ),
        vocab_size=vocab_size,
    )
    optimizer = mup_adamw_optimizer(model_spec, lr=mup.lr, eps=_ADAMW_EPS)
    return model_spec, optimizer


def mup_adamw_optimizer(
    model_spec: ModelSpec,
    *,
    lr: float,
    weight_decay: float = 0.1,
    eps: float = 1e-8,
) -> OptimizersContainer.Config:
    """AdamW with muP param groups, matching lm-engine's ``param-groups/mup.yml``.

    - Norm weights and biases: ``lr``, no weight decay.
    - Token embedding and LM head: ``lr``.
    - Everything else (hidden matrices): ``lr / m_width``.
    """
    model_config = cast(GptTrainstationModel.Config, model_spec.model)
    if model_config.m_width is None:
        raise ValueError("mup_adamw_optimizer requires a model built with muP.")

    def adamw(group_lr: float, group_weight_decay: float) -> dict:
        return {
            "lr": group_lr,
            "betas": (0.9, 0.95),
            "eps": eps,
            "weight_decay": group_weight_decay,
        }

    return OptimizersContainer.Config(
        param_groups=[
            ParamGroupConfig(
                pattern=r"(?:norm\.weight|\.bias)$",
                optimizer_name="AdamW",
                optimizer_kwargs=adamw(lr, 0.0),
            ),
            ParamGroupConfig(
                pattern=r"(?:^|\.)(?:tok_embeddings|lm_head)\.weight$",
                optimizer_name="AdamW",
                optimizer_kwargs=adamw(lr, weight_decay),
                # Middle pipeline stages hold neither.
                allow_empty=True,
            ),
            ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs=adamw(lr / model_config.m_width, weight_decay),
            ),
        ],
    )
