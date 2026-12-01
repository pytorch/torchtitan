# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sample-mean reduction must survive packing, global accumulation and chunking."""

import asyncio
import copy
import dataclasses
import unittest
from typing import cast, Literal
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils import _pytree as pytree

from torchtitan.components.loss import ChunkedLossWrapper, combine_loss_metrics
from torchtitan.rl.actors.monarch import rdma_microbatch
from torchtitan.rl.actors.monarch.rdma_microbatch import MonarchRDMAMicrobatch
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.batcher import Batcher
from torchtitan.rl.trainer.losses import (
    CISPOLoss,
    DAPOLoss,
    DPPOLoss,
    GRPOLoss,
    IcePopLoss,
)
from torchtitan.rl.trainer.losses.policy_gradient import MAX_LOG_RATIO, ScoredTokens
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleGroup,
)


def _sample(index, advantages, *, mask=None, logprobs=None):
    num_tokens = len(advantages)
    return TrainingSample(
        min_policy_version=0,
        max_policy_version=0,
        rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
        token_ids=np.arange(num_tokens + 1, dtype=np.int64) % 16,
        loss_mask=np.array(
            [False, *(mask if mask is not None else [True] * num_tokens)]
        ),
        logprobs=np.array(
            [0.0, *(logprobs if logprobs is not None else [0.0] * num_tokens)],
            dtype=np.float32,
        ),
        advantage=np.array([0.0, *advantages], dtype=np.float32),
    )


def _batch(
    samples,
    *,
    reduction: Literal["token_mean", "sample_mean"] = "sample_mean",
    dp_degree=1,
    num_pp_microbatches=1,
    per_sample_pad_multiple=None,
    max_num_documents=None
):
    batcher = Batcher.Config(
        loss_reduction=reduction,
        per_sample_pad_multiple=per_sample_pad_multiple,
        max_num_documents=max_num_documents,
    ).build(
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=64,
        num_prompts_per_train_step=1,
        dp_degree=dp_degree,
        num_pp_microbatches=num_pp_microbatches,
        pad_id=0,
        temperature=1.0,
    )
    batch, _ = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(
            group_id=0, training_samples=samples, metrics=[]
        )
    )
    return batch


def _microbatches(batch):
    return [mb for group in batch.microbatch_groups for row in group for mb in row]


def _kwargs(microbatch, logits):
    kwargs = microbatch.as_input_dict()["loss_kwargs"]
    # On-policy references with invalid entries preserved, not replaced with on-policy values.
    logprobs = -F.cross_entropy(
        logits.detach().float(), microbatch.labels, reduction="none"
    )
    kwargs["generator_logprobs"] = torch.where(
        torch.isfinite(kwargs["generator_logprobs"]),
        logprobs,
        kwargs["generator_logprobs"],
    )
    return kwargs


class _Buffer:
    def __init__(self, data):
        self.data = data
        self.dropped = False

    async def drop(self):
        self.dropped = True


class _Action:
    def __init__(self):
        self.reads = []

    def read_remote(self, dst, src):
        self.reads.append((dst, src))

    async def submit(self):
        for dst, src in self.reads:
            dst.copy_(src.data)


class TestSampleMeanLoss(unittest.TestCase):
    def _assert_bitwise_equal(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(
            torch.equal(
                actual.contiguous().reshape(-1).view(torch.uint8),
                expected.contiguous().reshape(-1).view(torch.uint8),
            )
        )

    def test_unequal_response_lengths_differ_from_token_mean(self):
        samples = [_sample(0, [1.0]), _sample(1, [3.0] * 3)]
        batch = _batch(samples)
        mb = _microbatches(batch)[0]
        logits = torch.zeros(64, 16, requires_grad=True)
        kwargs = _kwargs(mb, logits)
        loss, metrics = DAPOLoss.Config().build()(
            logits, mb.labels, batch.global_loss_token_counts, **kwargs
        )
        loss.backward()
        self.assertEqual(loss.item(), -2.0)  # (-1 / 1 - 9 / 3) / 2
        self.assertEqual(kwargs["global_loss_sample_count"].item(), 2)
        token_logits = logits.detach().clone().requires_grad_()
        token_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in ("loss_weights", "global_loss_sample_count")
        }
        token_loss, token_metrics = DAPOLoss.Config().build()(
            token_logits, mb.labels, batch.global_loss_token_counts, **token_kwargs
        )
        token_loss.backward()
        assert logits.grad is not None and token_logits.grad is not None
        self.assertEqual(token_loss.item(), -2.5)  # (-1 - 9) / 4
        self.assertFalse(torch.equal(logits.grad, token_logits.grad))
        for key in metrics:
            if key != "loss/mean":
                self._assert_bitwise_equal(metrics[key], token_metrics[key])
        self.assertTrue(
            torch.equal(
                logits.grad[~mb.loss_mask], torch.zeros_like(logits.grad[~mb.loss_mask])
            )
        )

    def test_packing_masks_invalid_missing_references_and_padding(self):
        # Missing references are NaN, as in the generator's existing wire contract.
        # A sample can contain several trained spans: its object, not mask runs,
        # defines one sample-mean unit.
        samples = [
            _sample(
                0,
                [1.0] * 8,
                mask=[False, True, True, False, True, True, True, True],
                logprobs=[0.0, -1.0, np.nan, 0.0, -1.0, -np.inf, np.inf, -1.0],
            ),
            _sample(1, [3.0] * 3, logprobs=[np.nan, -np.inf, np.inf]),
            _sample(2, [5.0] * 2, mask=[False, False]),
            _sample(3, [7.0] * 2),
        ]
        batch = _batch(samples, per_sample_pad_multiple=8)
        mb = _microbatches(batch)[0]
        weights = mb.loss_kwargs["loss_weights"]
        valid = mb.loss_mask & torch.isfinite(mb.generator_logprobs)
        self.assertEqual(batch.global_loss_token_counts.item(), 5)
        self.assertEqual(mb.loss_kwargs["global_loss_sample_count"].item(), 2)
        self.assertEqual((weights > 0).sum().item(), 5)
        self.assertTrue(torch.equal(weights[~valid], torch.zeros_like(weights[~valid])))
        torch.testing.assert_close(
            weights[valid].sort().values, torch.tensor([1 / 3] * 3 + [1 / 2] * 2)
        )
        self.assertFalse(weights[mb.padding_mask].any())
        logits = torch.zeros(64, 16, requires_grad=True)
        loss, metrics = DAPOLoss.Config().build()(
            logits, mb.labels, batch.global_loss_token_counts, **_kwargs(mb, logits)
        )
        loss.backward()
        assert logits.grad is not None
        torch.testing.assert_close(loss, torch.tensor(-4.0))
        self.assertTrue(
            torch.equal(logits.grad[~valid], torch.zeros_like(logits.grad[~valid]))
        )
        self.assertTrue(all(torch.isfinite(value) for value in metrics.values()))

    def test_zero_eligible_samples_have_zero_loss_and_gradient(self):
        batch = _batch(
            [
                _sample(0, [1.0, 2.0], logprobs=[np.nan, -np.inf]),
                _sample(1, [3.0], mask=[False]),
            ]
        )
        for mb in _microbatches(batch):
            self.assertEqual(mb.loss_kwargs["global_loss_sample_count"].item(), 0)
            for loss_config in (
                DAPOLoss.Config(),
                GRPOLoss.Config(),
                CISPOLoss.Config(),
                IcePopLoss.Config(),
                DPPOLoss.Config(),
            ):
                with self.subTest(loss=type(loss_config).__qualname__):
                    logits = torch.zeros(64, 16, requires_grad=True)
                    kwargs = _kwargs(mb, logits)
                    # Even invalid off-mask advantages cannot resurrect a dropped token.
                    kwargs["advantages"] = torch.full((64,), torch.nan)
                    loss, metrics = loss_config.build()(
                        logits, mb.labels, batch.global_loss_token_counts, **kwargs
                    )
                    loss.backward()
                    assert logits.grad is not None
                    self.assertEqual(loss.item(), 0)
                    self.assertTrue(
                        torch.equal(logits.grad, torch.zeros_like(logits.grad))
                    )
                    self.assertTrue(
                        all(torch.isfinite(value) for value in metrics.values())
                    )

    def test_dp_global_accumulation_and_eight_chunks_match_independent_oracle(self):
        torch.manual_seed(42)
        samples = [
            _sample(i, [float(i - 2)] * length)
            for i, length in enumerate((1, 7, 17, 33, 62, 5))
        ]
        batch = _batch(samples, dp_degree=2, num_pp_microbatches=2, max_num_documents=1)
        head = torch.nn.Linear(5, 16, bias=False)
        oracle_head = copy.deepcopy(head)
        metrics_list = []
        losses = []
        oracle_losses = []
        for mb in _microbatches(batch):
            hidden = torch.randn(64, 5, requires_grad=True)
            oracle_hidden = hidden.detach().clone().requires_grad_()
            kwargs = _kwargs(mb, head(hidden))
            self.assertEqual(kwargs["global_loss_sample_count"].item(), 6)
            chunked = ChunkedLossWrapper.Config(
                num_chunks=8, loss_fn=DAPOLoss.Config()
            ).build()
            chunked.set_lm_head(head)
            loss, metrics = chunked(
                hidden, mb.labels, batch.global_loss_token_counts, **kwargs
            )
            loss.backward()
            metrics_list.append(metrics)
            losses.append(loss.detach())
            valid = mb.loss_mask & torch.isfinite(kwargs["generator_logprobs"])
            logprobs = -F.cross_entropy(
                oracle_head(oracle_hidden), mb.labels, reduction="none"
            )
            if valid.any():
                # max_num_documents=1: each nonempty packed microbatch owns one
                # whole sample. Independent within-sample mean, global / 6.
                oracle_loss = (
                    -torch.exp(logprobs[valid] - kwargs["generator_logprobs"][valid])
                    * mb.advantages[valid]
                ).mean() / 6
            else:
                oracle_loss = logprobs.sum() * 0
            oracle_loss.backward()
            oracle_losses.append(oracle_loss.detach())
            torch.testing.assert_close(
                hidden.grad, oracle_hidden.grad, rtol=2e-6, atol=1e-7
            )
        torch.testing.assert_close(
            sum(losses), sum(oracle_losses), rtol=2e-6, atol=1e-7
        )
        torch.testing.assert_close(
            head.weight.grad, oracle_head.weight.grad, rtol=2e-6, atol=1e-7
        )
        metrics = combine_loss_metrics(metrics_list)
        torch.testing.assert_close(metrics["loss/mean"], sum(oracle_losses))
        torch.testing.assert_close(metrics["loss/ratio_mean"], torch.tensor(1.0))

    def test_token_default_forward_and_gradient_are_bitwise_unchanged(self):
        torch.manual_seed(42)
        samples = [_sample(0, [1.0, -1.0, 0.0]), _sample(1, [2.0] * 9)]
        batch = _batch(samples, reduction="token_mean")
        mb = _microbatches(batch)[0]
        sample_mb = _microbatches(_batch(samples))[0]
        self.assertEqual(mb.loss_kwargs, {})
        for loss_config in (
            DAPOLoss.Config(),
            GRPOLoss.Config(),
            CISPOLoss.Config(),
            IcePopLoss.Config(),
            DPPOLoss.Config(),
        ):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(loss=type(loss_config).__qualname__, dtype=dtype):
                    logits = torch.randn(64, 16, dtype=dtype, requires_grad=True)
                    reference = logits.detach().clone().requires_grad_()
                    kwargs = _kwargs(mb, logits)
                    kwargs["generator_logprobs"] = kwargs[
                        "generator_logprobs"
                    ] + torch.linspace(-0.6, 0.6, 64)
                    loss, metrics = loss_config.build()(
                        logits, mb.labels, batch.global_loss_token_counts, **kwargs
                    )
                    _, sample_metrics = loss_config.build()(
                        logits.detach(),
                        mb.labels,
                        batch.global_loss_token_counts,
                        **kwargs,
                        **sample_mb.loss_kwargs,
                    )
                    for key in metrics:
                        if key != "loss/mean":
                            self._assert_bitwise_equal(
                                metrics[key], sample_metrics[key]
                            )
                    # Established token-default operation sequence. This oracle
                    # has no optional reduction branch or packing weights.
                    trainer_logprobs = -F.cross_entropy(
                        (reference / kwargs["temperature"].unsqueeze(-1)).float(),
                        mb.labels,
                        reduction="none",
                    )
                    effective = kwargs["loss_mask"] & torch.isfinite(
                        kwargs["generator_logprobs"]
                    )
                    log_ratio = torch.where(
                        effective,
                        trainer_logprobs - kwargs["generator_logprobs"],
                        torch.zeros_like(trainer_logprobs),
                    ).clamp(-MAX_LOG_RATIO, MAX_LOG_RATIO)
                    scored = torch.where(
                        effective, trainer_logprobs, torch.zeros_like(trainer_logprobs)
                    )
                    tokens = ScoredTokens(
                        trainer_logprobs=scored,
                        generator_logprobs=torch.where(
                            effective, kwargs["generator_logprobs"], scored.detach()
                        ),
                        ratio=torch.exp(log_ratio),
                        advantages=kwargs["advantages"],
                    )
                    expected = (
                        loss_config.build().token_loss(tokens) * effective
                    ).sum() * batch.global_loss_token_counts.reshape(-1)[0].clamp_min(
                        1
                    ).reciprocal()
                    loss.backward()
                    expected.backward()
                    assert logits.grad is not None and reference.grad is not None
                    self._assert_bitwise_equal(loss, expected)
                    self._assert_bitwise_equal(logits.grad, reference.grad)

    def test_packed_metadata_roundtrips_rdma_and_device_transfer(self):
        mb = _microbatches(_batch([_sample(0, [1.0]), _sample(1, [3.0] * 7)]))[0]
        with patch.object(rdma_microbatch, "RDMABuffer", _Buffer), patch.object(
            rdma_microbatch, "RDMAAction", _Action
        ):
            for min_bytes in (1, 1024):
                with self.subTest(min_bytes=min_bytes):
                    registered = MonarchRDMAMicrobatch.register(
                        mb,
                        min_bytes=min_bytes,
                        batch_index=0,
                        dp_rank=0,
                        microbatch_index=0,
                    )
                    restored = asyncio.run(registered.read())
                    torch.testing.assert_close(
                        dataclasses.asdict(restored),
                        dataclasses.asdict(mb),
                        rtol=0,
                        atol=0,
                    )
                    moved = restored.to_input_dict("meta")
                    self.assertEqual(
                        moved["loss_kwargs"]["loss_weights"].device.type, "meta"
                    )
                    self.assertEqual(
                        moved["loss_kwargs"]["global_loss_sample_count"].device.type,
                        "meta",
                    )
                    self.assertEqual(
                        restored.loss_kwargs["global_loss_sample_count"].shape,
                        torch.Size([]),
                    )
                    asyncio.run(registered.drop())
                    self.assertTrue(
                        all(
                            cast(_Buffer, ref.buffer).dropped
                            for ref in pytree.tree_leaves(registered.fields)
                            if isinstance(ref, rdma_microbatch._TensorRef)
                        )
                    )

    def test_weight_metadata_requires_both_weights_and_global_count(self):
        logits = torch.zeros(2, 16)
        kwargs = dict(
            generator_logprobs=torch.zeros(2),
            temperature=torch.ones(2),
            advantages=torch.ones(2),
            loss_mask=torch.ones(2, dtype=torch.bool),
        )
        for metadata in (
            {"loss_weights": torch.ones(2)},
            {"global_loss_sample_count": torch.tensor(1)},
            {
                "loss_weights": torch.ones(1),
                "global_loss_sample_count": torch.tensor(1),
            },
        ):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                DAPOLoss.Config().build()(
                    logits,
                    torch.zeros(2, dtype=torch.long),
                    torch.tensor(2),
                    **kwargs,
                    **metadata,
                )
        with self.assertRaises(ValueError):
            Batcher.Config(loss_reduction="sample_mean", num_mtp_layers=1)


if __name__ == "__main__":
    unittest.main()
