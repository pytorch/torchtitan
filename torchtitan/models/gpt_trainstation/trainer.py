# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from dataclasses import dataclass, replace

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.trainer import Trainer

from .mup import build_mup_dense, MuPTrainingConfig

# Embedding and LM head rows are padded to this multiple.
_VOCAB_PAD_MULTIPLE = 128


class GptTrainstationTrainer(Trainer):
    """Trainer for a dense muP flavor whose muP settings and vocab size come
    from the CLI (``--mup.*``, ``--vocab_size``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        mup: MuPTrainingConfig
        """muP settings. The model and the optimizer's param groups are rebuilt
        from these, so ``--mup.<field>`` on the CLI takes effect."""

        vocab_size: int
        """Embedding and LM head size, padded up to a multiple of 128. Must be
        at least the tokenizer's vocab size."""

        def __post_init__(self) -> None:
            super(GptTrainstationTrainer.Config, self).__post_init__()
            if self.vocab_size <= 0:
                raise ValueError(f"vocab_size must be positive, got {self.vocab_size}.")

    def __init__(self, config: Config):
        # The config registry built model_spec, the optimizer and the loss from
        # its own defaults, before the CLI was parsed. Rebuild them from
        # config.mup and config.vocab_size here, before Trainer builds anything.
        # Only the param groups depend on muP, so other --optimizer.* overrides
        # are kept.
        vocab_size = (
            math.ceil(config.vocab_size / _VOCAB_PAD_MULTIPLE) * _VOCAB_PAD_MULTIPLE
        )
        model_spec, optimizer = build_mup_dense(
            config.model_spec.flavor,
            seq_len=config.model_spec.max_context_length,
            mup=config.mup,
            vocab_size=vocab_size,
        )
        config.model_spec = model_spec
        config.optimizer = replace(
            config.optimizer, param_groups=optimizer.param_groups
        )
        assert isinstance(config.loss, ChunkedLossWrapper.Config)
        assert isinstance(config.loss.loss_fn, CrossEntropyLoss.Config)
        config.loss.loss_fn.global_vocab_size = vocab_size

        super().__init__(config)

        # The tokenizer is built inside Trainer.__init__; ids at or past
        # vocab_size would index past the embedding.
        tokenizer_vocab_size = self.tokenizer.get_vocab_size()
        if tokenizer_vocab_size > vocab_size:
            raise ValueError(
                f"vocab_size {vocab_size} (padded from {config.vocab_size}) is "
                f"smaller than the tokenizer's {tokenizer_vocab_size} ids."
            )
