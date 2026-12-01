# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU numerical contracts for the single-update proximal policy losses."""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import torch
from torchtitan.rl.trainer.losses import (
    CISPOLoss,
    DAPOLoss,
    DPPOLoss,
    GRPOLoss,
    IcePopLoss,
    SingleUpdateProximalLoss,
    SingleUpdateProximalTISLoss,
)
from torchtitan.rl.trainer.losses.policy_gradient import ScoredTokens


class SingleUpdateProximalTest(unittest.TestCase):
    def _tokens(self, scores: torch.Tensor) -> ScoredTokens:
        reference = scores.detach() - scores.new_tensor([1.0, -1.0, 0.0, 20.0])
        return ScoredTokens(
            trainer_logprobs=scores,
            generator_logprobs=reference,
            ratio=(scores - reference).clamp(-10, 10).exp(),
            advantages=scores.new_tensor([1.0, -1.0, 0.0, 2.0]),
        )

    def _full(self, config, logits, reference, advantages, mask, count):
        return config.build()(
            pred=logits,
            labels=torch.zeros(len(logits), dtype=torch.long),
            global_loss_token_counts=torch.tensor(count),
            generator_logprobs=reference,
            temperature=torch.ones(len(logits)),
            advantages=advantages,
            loss_mask=mask,
        )

    def test_unit_ratio_retains_gradient_without_rollout_weight(self) -> None:
        scores = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
        tokens = self._tokens(scores)
        loss = SingleUpdateProximalLoss.Config(ratio_clip_high=0.28).build()
        actual = loss.token_loss(tokens)
        actual.sum().backward()
        torch.testing.assert_close(actual, -tokens.advantages, rtol=0, atol=0)
        torch.testing.assert_close(scores.grad, -tokens.advantages, rtol=0, atol=0)
        self.assertIsNone(tokens.generator_logprobs.grad)
        self.assertTrue(
            torch.equal(
                tokens.ratio.detach(),
                torch.tensor([1.0, -1.0, 0.0, 20.0]).clamp(-10, 10).exp(),
            )
        )

    def test_direct_dapo_suppression_differs_from_proximal(self) -> None:
        scores = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
        tokens = self._tokens(scores)
        DAPOLoss.Config(ratio_clip_high=0.28).build().token_loss(
            tokens
        ).sum().backward()
        self.assertEqual(scores.grad[0].item(), 0.0)
        self.assertEqual(scores.grad[1].item(), 0.0)
        self.assertEqual(scores.grad[3].item(), 0.0)

    def test_rollout_reference_only_changes_diagnostics(self) -> None:
        logits = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], requires_grad=True)
        advantages = torch.tensor([1.0, -1.0])
        mask = torch.ones(2, dtype=torch.bool)
        results = []
        for ref in [torch.tensor([-1.3, -1.3]), torch.tensor([-4.0, -0.01])]:
            value, metrics = self._full(
                SingleUpdateProximalLoss.Config(), logits, ref, advantages, mask, 2
            )
            grad = torch.autograd.grad(value, logits)[0]
            self.assertEqual(metrics["loss/proximal_ratio_mean"].item(), 1.0)
            self.assertEqual(metrics["loss/proximal_ratio_clipped_frac"].item(), 0.0)
            results.append((value.detach(), grad, metrics))
        self.assertTrue(torch.equal(results[0][0], results[1][0]))
        self.assertTrue(torch.equal(results[0][1], results[1][1]))
        self.assertFalse(
            torch.equal(
                results[0][2]["loss/ratio_mean"], results[1][2]["loss/ratio_mean"]
            )
        )
        self.assertNotIn("loss/ratio_clipped_frac", results[0][2])

    def test_gradient_matches_reinforce_oracle(self) -> None:
        logits = torch.tensor([[0.3, -0.5], [0.7, 0.2]], requires_grad=True)
        advantages = torch.tensor([0.7, -0.2])
        value, _ = self._full(
            SingleUpdateProximalLoss.Config(),
            logits,
            torch.tensor([-9.0, -0.01]),
            advantages,
            torch.ones(2, dtype=torch.bool),
            2,
        )
        actual = torch.autograd.grad(value, logits)[0]
        oracle = -(advantages * logits.log_softmax(-1)[:, 0]).sum() / 2
        expected = torch.autograd.grad(oracle, logits)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_invalid_references_and_prompt_tokens_are_excluded(self) -> None:
        logits = torch.tensor([[0.0, 1.0]] * 5, requires_grad=True)
        ref = torch.tensor([float("nan"), float("inf"), float("-inf"), -2.0, -2.0])
        value, metrics = self._full(
            SingleUpdateProximalLoss.Config(),
            logits,
            ref,
            torch.ones(5),
            torch.tensor([True, True, True, False, True]),
            1,
        )
        value.backward()
        self.assertEqual(
            logits.grad.abs().sum(-1).gt(0).tolist(), [False, False, False, False, True]
        )
        self.assertTrue(all(torch.isfinite(x) for x in metrics.values()))
        self.assertEqual(metrics["loss/proximal_ratio_mean"].item(), 1.0)

    def test_excluded_negative_infinite_score_is_sanitized(self) -> None:
        from torchtitan.rl.trainer.losses import policy_gradient

        with patch.object(
            policy_gradient,
            "compute_logprobs",
            lambda logits, labels, **kwargs: (
                logits[:, 0],
                torch.zeros_like(logits[:, 0]),
            ),
        ):
            logits = torch.tensor([[float("-inf")], [-1.0]], requires_grad=True)
            value, metrics = self._full(
                SingleUpdateProximalLoss.Config(),
                logits,
                torch.tensor([float("-inf"), -1.0]),
                torch.ones(2),
                torch.ones(2, dtype=torch.bool),
                1,
            )
            value.backward()
        self.assertTrue(torch.isfinite(value))
        self.assertEqual(logits.grad[:, 0].tolist(), [0.0, -1.0])
        self.assertTrue(all(torch.isfinite(x) for x in metrics.values()))

    def test_empty_effective_mask_has_zero_loss_gradient_and_metrics(self) -> None:
        logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]], requires_grad=True)
        value, metrics = self._full(
            SingleUpdateProximalLoss.Config(),
            logits,
            torch.full((2,), float("nan")),
            torch.ones(2),
            torch.ones(2, dtype=torch.bool),
            0,
        )
        value.backward()
        self.assertEqual(value.item(), 0.0)
        self.assertEqual(logits.grad.abs().sum().item(), 0.0)
        self.assertTrue(all(x.item() == 0.0 for x in metrics.values()))

    def test_global_denominator_preserves_chunk_and_rank_sum(self) -> None:
        torch.manual_seed(42)
        original = torch.randn(16, 8)
        advantages = torch.randn(16)
        reference = torch.full((16,), -3.0)
        mask = torch.ones(16, dtype=torch.bool)
        gradients = []
        sums = []
        for chunk in [16, 8, 4, 2]:
            logits = original.clone().requires_grad_(True)
            values = [
                self._full(
                    SingleUpdateProximalLoss.Config(),
                    logits[start : start + chunk],
                    reference[start : start + chunk],
                    advantages[start : start + chunk],
                    mask[start : start + chunk],
                    16,
                )[0]
                for start in range(0, 16, chunk)
            ]
            total = torch.stack(values).sum()
            total.backward()
            gradients.append(logits.grad)
            sums.append(total.detach())
        for grad, total in zip(gradients, sums):
            torch.testing.assert_close(grad, gradients[0], rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(total, sums[0], rtol=1e-6, atol=1e-7)

    def test_compiled_surrogate_matches_eager_gradient(self) -> None:
        loss = SingleUpdateProximalLoss.Config().build()
        compiled = torch.compile(loss.token_loss, backend="aot_eager", fullgraph=True)
        outputs = []
        for fn in [loss.token_loss, compiled]:
            scores = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
            value = fn(self._tokens(scores))
            value.sum().backward()
            outputs.append((value.detach(), scores.grad))
        self.assertTrue(torch.equal(outputs[0][0], outputs[1][0]))
        self.assertTrue(torch.equal(outputs[0][1], outputs[1][1]))

    def test_existing_losses_are_not_mutated(self) -> None:
        scores = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
        tokens = self._tokens(scores)
        configs = [DAPOLoss.Config(), CISPOLoss.Config(), IcePopLoss.Config()]
        old = [
            (cfg.to_dict(), cfg.build().token_loss(tokens).detach().clone())
            for cfg in configs
        ]
        SingleUpdateProximalLoss.Config().build().token_loss(tokens)
        for cfg, (serialized, before) in zip(configs, old):
            self.assertEqual(cfg.to_dict(), serialized)
            self.assertTrue(
                torch.equal(cfg.build().token_loss(tokens).detach(), before)
            )


class SingleUpdateProximalTISTest(unittest.TestCase):
    def _tokens(
        self, scores: torch.Tensor, reference: torch.Tensor, advantages: torch.Tensor
    ) -> ScoredTokens:
        return ScoredTokens(
            trainer_logprobs=scores,
            generator_logprobs=reference,
            ratio=(scores - reference).clamp(-10, 10).exp(),
            advantages=advantages,
        )

    def _gradient_case(self) -> tuple[ScoredTokens, torch.Tensor]:
        # Every ratio is paired with positive, negative, and zero advantages.
        scores = torch.full((12,), math.log(0.25), requires_grad=True)
        reference = (
            torch.tensor([0.5, 0.25, 0.2, 0.0625])
            .repeat_interleave(3)
            .log()
            .requires_grad_()
        )
        advantages = torch.tensor([1.25, -0.75, 0.0]).repeat(4)
        weights = torch.tensor([0.5, 1.0, 1.25, 2.0]).repeat_interleave(3)
        return self._tokens(scores, reference, advantages), -weights * advantages

    def test_score_gradient_is_capped_weight_times_advantage(self) -> None:
        tokens, expected = self._gradient_case()
        loss = SingleUpdateProximalTISLoss.Config().build().token_loss(tokens)
        score_grad, reference_grad = torch.autograd.grad(
            loss.sum(),
            (tokens.trainer_logprobs, tokens.generator_logprobs),
            allow_unused=True,
        )

        torch.testing.assert_close(loss, expected, rtol=1e-6, atol=0)
        # A live uncapped importance ratio would double the score gradient;
        # clipping the rollout ratio as in DAPO would zero some gradients.
        torch.testing.assert_close(score_grad, expected, rtol=1e-6, atol=0)
        self.assertEqual(score_grad[-3:-1].tolist(), [-2.5, 1.5])
        self.assertIsNone(reference_grad)

    def test_equal_policies_reduce_exactly_to_old_proximal_loss(self) -> None:
        scores = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
        tokens = self._tokens(scores, scores.detach(), torch.tensor([0.7, -0.2, 0.0]))
        old_proximal = SingleUpdateProximalLoss.Config().build().token_loss(tokens)
        proximal_tis = SingleUpdateProximalTISLoss.Config().build().token_loss(tokens)
        old_grad = torch.autograd.grad(old_proximal.sum(), scores)[0]
        tis_grad = torch.autograd.grad(proximal_tis.sum(), scores)[0]

        torch.testing.assert_close(proximal_tis, old_proximal, rtol=0, atol=0)
        torch.testing.assert_close(tis_grad, old_grad, rtol=0, atol=0)

    def test_raw_log_weights_cap_overflow_and_do_not_floor_underflow(self) -> None:
        scores = torch.tensor(
            [-1.0, -201.0, -2.0], dtype=torch.bfloat16, requires_grad=True
        )
        reference = torch.tensor(
            [-201.0, -1.0, -1.25], dtype=torch.bfloat16, requires_grad=True
        )
        tokens = self._tokens(scores, reference, scores.new_tensor([1.5, -1.5, -2.0]))
        loss = SingleUpdateProximalTISLoss.Config().build().token_loss(tokens)
        score_grad, reference_grad = torch.autograd.grad(
            loss.sum(), (scores, reference), allow_unused=True
        )
        expected = torch.tensor([-3.0, 0.0, 2.0 * math.exp(-0.75)], dtype=torch.float32)

        torch.testing.assert_close(loss, expected, rtol=1e-6, atol=0)
        torch.testing.assert_close(score_grad, expected.bfloat16(), rtol=0, atol=0)
        self.assertIsNone(reference_grad)

    def test_config_rejects_nonpositive_and_nonfinite_cap(self) -> None:
        for cap in (
            0.0,
            -0.5,
            1e-100,
            1e100,
            float("inf"),
            float("-inf"),
            float("nan"),
        ):
            with self.subTest(cap=cap), self.assertRaisesRegex(ValueError, "tis_clip"):
                SingleUpdateProximalTISLoss.Config(tis_clip=cap)

    def _scoring_case(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        logits = torch.tensor(
            [
                [0.2, 0.7, -0.4],
                [0.8, -0.2, 0.1],
                [0.4, 0.3, 0.5],
                [-0.9, 0.2, 0.5],
                [-0.5, 0.1, 0.6],
                [0.0, -0.1, 0.2],
                [0.1, -0.4, 0.2],
                [0.3, 0.7, 0.1],
            ],
            requires_grad=True,
        )
        labels = torch.tensor([2, 0, 1, 2, 1, 0, 1, 0])
        reference = torch.tensor(
            [-0.3, -4.0, -7.0, float("nan"), -1.2, float("inf"), float("-inf"), -1.1],
            requires_grad=True,
        )
        temperature = torch.tensor([0.5, 1.2, 1.5, 0.8, 2.0, 0.9, 0.6, 1.3])
        advantages = torch.tensor([0.75, 1.5, 3.0, -2.0, -0.4, 1.0, 2.0, -1.0])
        loss_mask = torch.tensor([True, True, False, True, True, True, True, True])
        return logits, labels, reference, temperature, advantages, loss_mask

    def _call(
        self,
        loss: SingleUpdateProximalTISLoss,
        count: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
        reference: torch.Tensor,
        temperature: torch.Tensor,
        advantages: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return loss(
            pred=logits,
            labels=labels,
            global_loss_token_counts=count,
            generator_logprobs=reference,
            temperature=temperature,
            advantages=advantages,
            loss_mask=loss_mask,
        )

    def test_full_call_matches_probability_space_oracle(self) -> None:
        case = self._scoring_case()
        logits, labels, reference, temperature, advantages, _ = case
        loss = SingleUpdateProximalTISLoss.Config().build()
        # Four local loss tokens plus five elsewhere in the global batch.
        count = 9
        value, metrics = self._call(loss, torch.tensor([count]), *case)
        grad, reference_grad = torch.autograd.grad(
            value, (logits, reference), allow_unused=True
        )

        kept = torch.tensor([0, 1, 4, 7])
        scaled = logits.detach()[kept].double() / temperature[kept, None].double()
        probabilities = scaled.softmax(dim=-1)
        target = torch.nn.functional.one_hot(labels[kept], num_classes=logits.size(-1))
        sampled_p = (probabilities * target).sum(dim=-1)
        raw_ratios = sampled_p / reference.detach()[kept].double().exp()
        weights = raw_ratios.clamp(max=2.0)
        coefficient = -weights * advantages[kept].double() / count
        expected_grad = torch.zeros_like(logits)
        expected_grad[kept] = (
            coefficient[:, None] * (target - probabilities) / temperature[kept, None]
        ).float()

        expected_value = coefficient.sum().float()
        torch.testing.assert_close(value, expected_value, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-7)
        self.assertIsNone(reference_grad)
        self.assertTrue(all(metric.isfinite() for metric in metrics.values()))
        for name, total in {
            "loss/tis_weight_mean": weights.sum(),
            "loss/tis_weight_abs_diff_mean": (weights - 1).abs().sum(),
            "loss/tis_clipped_frac": (raw_ratios > 2).sum(),
        }.items():
            with self.subTest(metric=name):
                torch.testing.assert_close(
                    metrics[name], (total / count).float(), rtol=1e-6, atol=1e-7
                )

    def test_empty_effective_mask_has_zero_loss_gradient_and_metrics(self) -> None:
        logits = torch.tensor([[0.2, 0.7], [0.8, -0.2]], requires_grad=True)
        loss = SingleUpdateProximalTISLoss.Config().build()
        value, metrics = self._call(
            loss,
            torch.tensor(0),
            logits,
            torch.tensor([0, 1]),
            torch.tensor([float("nan"), -1.0]),
            torch.tensor([0.5, 1.5]),
            torch.tensor([2.0, -3.0]),
            torch.tensor([True, False]),
        )
        grad = torch.autograd.grad(value, logits)[0]

        self.assertEqual(value.item(), 0.0)
        torch.testing.assert_close(grad, torch.zeros_like(logits), rtol=0, atol=0)
        self.assertTrue(all(metric.item() == 0.0 for metric in metrics.values()))

    def test_global_count_preserves_microbatch_and_rank_sums(self) -> None:
        case = self._scoring_case()
        logits = case[0]
        count = torch.tensor(4)
        loss = SingleUpdateProximalTISLoss.Config().build()
        full, _ = self._call(loss, count, *case)
        full_grad = torch.autograd.grad(full, logits)[0]

        # Each rank sums two microbatches. The second microbatch on rank 0
        # has no effective tokens, but shares the same global denominator.
        rank_values = []
        rank_grads = []
        for chunks in ((slice(0, 2), slice(2, 4)), (slice(4, 7), slice(7, 8))):
            values = [self._call(loss, count, *(x[s] for x in case))[0] for s in chunks]
            rank_value = torch.stack(values).sum()
            rank_values.append(rank_value.detach())
            rank_grads.append(torch.autograd.grad(rank_value, logits)[0])

        torch.testing.assert_close(
            torch.stack(rank_values).sum(), full, rtol=1e-6, atol=1e-7
        )
        torch.testing.assert_close(
            torch.stack(rank_grads).sum(dim=0), full_grad, rtol=1e-6, atol=1e-7
        )

    def test_aot_eager_token_loss_and_gradient_match_oracle(self) -> None:
        tokens, expected = self._gradient_case()
        loss = SingleUpdateProximalTISLoss.Config().build()
        compiled = torch.compile(loss.token_loss, backend="aot_eager", fullgraph=True)

        value = compiled(tokens)
        grad = torch.autograd.grad(value.sum(), tokens.trainer_logprobs)[0]

        torch.testing.assert_close(value, expected, rtol=1e-6, atol=0)
        torch.testing.assert_close(grad, expected, rtol=1e-6, atol=0)

    def test_existing_loss_values_and_gradients_remain_unchanged(self) -> None:
        scores = torch.tensor([-2.0, -3.0, -4.0, -5.0], requires_grad=True)
        reference = scores.detach() - torch.tensor([0.25, 0.75, 3.0, 8.0]).log()
        tokens = self._tokens(scores, reference, torch.tensor([-1.0, 2.0, 1.0, 2.0]))
        SingleUpdateProximalTISLoss.Config().build().token_loss(tokens)

        cases = (
            (DAPOLoss.Config(ratio_clip_high=0.28), [0.8, -1.5, -1.28, -2.56]),
            (GRPOLoss.Config(), [0.8, -1.5, -1.2, -2.4]),
            (CISPOLoss.Config(), [-0.5, 4.5, 8.0, 20.0]),
            (IcePopLoss.Config(), [0.0, 4.5, 12.0, 0.0]),
            (DPPOLoss.Config(), [0.0, 4.5, 12.0, 50.0]),
            (SingleUpdateProximalLoss.Config(), [1.0, -2.0, -1.0, -2.0]),
        )
        gradients = (
            [0, -1.5, 0, 0],
            [0, -1.5, 0, 0],
            [0.25, -1.5, -2.0, -4.0],
            [0, -1.5, -3.0, 0],
            [0, -1.5, -3.0, -10.0],
            [1, -2, -1, -2],
        )
        for (config, values), expected_grad in zip(cases, gradients, strict=True):
            loss = config.build()
            with self.subTest(loss_type=type(loss).__name__):
                value = loss.token_loss(tokens)
                grad = torch.autograd.grad(value.sum(), scores, retain_graph=True)[0]
                torch.testing.assert_close(value, scores.new_tensor(values))
                torch.testing.assert_close(grad, scores.new_tensor(expected_grad))
