# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sample-mean admission checks the resolved loss, not the pre-override recipe."""

import unittest
from dataclasses import dataclass, replace
from typing import ClassVar
from unittest.mock import patch

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.config import ConfigLoader, override
from torchtitan.rl.controller.controller import Controller
from torchtitan.rl.trainer.batcher import Batcher
from torchtitan.rl.trainer.losses import (
    CISPOLoss,
    DAPOLoss,
    DPPOLoss,
    GRPOLoss,
    IcePopLoss,
)
from torchtitan.rl.trainer.losses.policy_gradient import PolicyGradientLoss
from torchtitan_recipes.rl.alphabet_sort import rl_grpo_qwen3_0_6b_varlen


class _ExternalPolicyLoss(DAPOLoss):
    """A separately owned policy-loss config, like an out-of-tree consumer."""

    @dataclass(kw_only=True, slots=True)
    class Config(DAPOLoss.Config):
        pass


@dataclass(kw_only=True, slots=True)
class _TokenOnlyWrapperConfig(ChunkedLossWrapper.Config):
    """A wrapper-shaped config whose selected owner ignores weighted inputs."""

    _owner: ClassVar[type | None] = CrossEntropyLoss
    global_vocab_size: int | None = None
    z_loss_weight: float | None = None


@dataclass(kw_only=True, slots=True)
class _WrapperShapedPolicyConfig(_TokenOnlyWrapperConfig):
    """Config shape is not execution: this owner builds a policy loss, not a wrapper."""

    _owner: ClassVar[type | None] = _ExternalPolicyLoss
    ratio_clip_low: float = 0.2
    ratio_clip_high: float = 0.2


def sample_mean_pg_recipe():
    config = rl_grpo_qwen3_0_6b_varlen(seq_len=64)
    config.async_loop.batcher.loss_reduction = "sample_mean"
    return config


def sample_mean_ce_recipe():
    config = sample_mean_pg_recipe()
    config.trainer.loss = CrossEntropyLoss.Config()
    return config


def token_mean_ce_recipe():
    config = sample_mean_ce_recipe()
    config.async_loop.batcher.loss_reduction = "token_mean"
    return config


@override(target=Batcher.Config, fqns=["async_loop.batcher"])
def replace_batcher_with_sample_mean(config):
    return replace(config, loss_reduction="sample_mean")


@override(target=PolicyGradientLoss.Config, fqns=["trainer.loss.loss_fn"])
def replace_policy_with_ce(config):
    return CrossEntropyLoss.Config(global_vocab_size=config.global_vocab_size)


@override(target=CrossEntropyLoss.Config, fqns=["trainer.loss"])
def replace_ce_with_policy(config):
    return _ExternalPolicyLoss.Config(global_vocab_size=config.global_vocab_size)


class TestSampleMeanAdmission(unittest.TestCase):
    def test_accepts_policy_gradient_family_and_external_owner(self):
        for loss_class in (
            DAPOLoss,
            GRPOLoss,
            CISPOLoss,
            IcePopLoss,
            DPPOLoss,
            _ExternalPolicyLoss,
        ):
            for wrapped in (False, True):
                with self.subTest(loss=loss_class.__name__, wrapped=wrapped):
                    config = sample_mean_pg_recipe()
                    loss = loss_class.Config()
                    config.trainer.loss = (
                        ChunkedLossWrapper.Config(loss_fn=loss) if wrapped else loss
                    )
                    config.resolve_overrides()
        # A wrapper-shaped config with a PG owner does not execute another chunk loop.
        policy = _WrapperShapedPolicyConfig()
        self.assertIsInstance(policy.build(), _ExternalPolicyLoss)
        config = sample_mean_pg_recipe()
        config.trainer.loss = ChunkedLossWrapper.Config(loss_fn=policy)
        config.resolve_overrides()

    def test_rejects_ce_default_and_nested_wrappers(self):
        for loss in (
            CrossEntropyLoss.Config(),
            ChunkedLossWrapper.Config(),
            ChunkedLossWrapper.Config(loss_fn=ChunkedLossWrapper.Config()),
            ChunkedLossWrapper.Config(
                loss_fn=ChunkedLossWrapper.Config(loss_fn=DAPOLoss.Config())
            ),
            _TokenOnlyWrapperConfig(loss_fn=DAPOLoss.Config()),
        ):
            with self.subTest(loss=type(loss).__qualname__):
                config = sample_mean_pg_recipe()
                config.trainer.loss = loss
                with self.assertRaisesRegex(
                    ValueError, "sample_mean.*PolicyGradientLoss"
                ):
                    config.resolve_overrides()

    def test_token_default_still_accepts_ce(self):
        config = token_mean_ce_recipe()
        config.resolve_overrides()

    def test_config_loader_late_batcher_override_cannot_admit_ce(self):
        config = ConfigLoader().load(
            [
                "--module",
                __name__,
                "--config",
                "token_mean_ce_recipe",
                "--override",
                f"{__name__}.replace_batcher_with_sample_mean",
            ]
        )
        assert isinstance(config, Controller.Config)
        self.assertEqual(config.async_loop.batcher.loss_reduction, "token_mean")
        with self.assertRaisesRegex(ValueError, "sample_mean.*PolicyGradientLoss"):
            config.resolve_overrides()
        self.assertEqual(config.async_loop.batcher.loss_reduction, "sample_mean")

    def test_config_loader_late_inner_override_cannot_admit_ce(self):
        config = ConfigLoader().load(
            [
                "--module",
                __name__,
                "--config",
                "sample_mean_pg_recipe",
                "--override",
                f"{__name__}.replace_policy_with_ce",
            ]
        )
        assert isinstance(config, Controller.Config)
        assert isinstance(config.trainer.loss, ChunkedLossWrapper.Config)
        # Loader __post_init__ runs before this registered override is applied.
        self.assertIsInstance(config.trainer.loss.loss_fn, GRPOLoss.Config)
        with self.assertRaisesRegex(ValueError, "sample_mean.*PolicyGradientLoss"):
            config.resolve_overrides()
        assert isinstance(config.trainer.loss, ChunkedLossWrapper.Config)
        self.assertIsInstance(config.trainer.loss.loss_fn, CrossEntropyLoss.Config)

    def test_config_loader_pending_ce_to_policy_override_is_accepted(self):
        config = ConfigLoader().load(
            [
                "--module",
                __name__,
                "--config",
                "sample_mean_ce_recipe",
                "--override",
                f"{__name__}.replace_ce_with_policy",
            ]
        )
        assert isinstance(config, Controller.Config)
        self.assertIsInstance(config.trainer.loss, CrossEntropyLoss.Config)
        config.resolve_overrides()
        self.assertIsInstance(config.trainer.loss, _ExternalPolicyLoss.Config)

    def test_late_mutation_is_rejected_before_controller_side_effects(self):
        config = sample_mean_pg_recipe()
        config.trainer.loss = ChunkedLossWrapper.Config()
        with patch.object(
            Controller.Config,
            "maybe_log",
            side_effect=AssertionError("must reject before logging or runtime setup"),
        ):
            with self.assertRaisesRegex(ValueError, "sample_mean.*PolicyGradientLoss"):
                config.build()


if __name__ == "__main__":
    unittest.main()
