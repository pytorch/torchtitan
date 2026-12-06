# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.testing._internal.common_utils import TestCase

from torchtitan.components.loss import (
    ChunkedLossWrapper,
    cross_entropy_loss,
    IGNORE_INDEX,
    Loss,
)
from torchtitan.experiments.graph_trainer.chunked_loss import (
    ChunkedLossWrapperWithParamGrads,
)


class _FakeDecoder(nn.Module):
    """Minimal Decoder-like model for testing ChunkedLossWrapperWithParamGrads."""

    def __init__(self, dim: int, vocab_size: int):
        super().__init__()
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.layers = nn.ModuleDict()
        self.tok_embeddings = None
        self.norm = None

    def forward(self, tokens, skip_lm_head=False):
        if skip_lm_head:
            return tokens
        return self.output(tokens)


class _WeightedTwoOutputLoss(Loss[tuple[torch.Tensor, ...]]):
    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        auxiliary_weight: float = 0.25

    def __init__(self, config: Config):
        self._loss_fn = cross_entropy_loss
        self.auxiliary_weight = config.auxiliary_weight

    def __call__(
        self,
        pred: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del loss_inputs
        assert isinstance(pred, tuple) and isinstance(labels, tuple)
        loss = self._loss_fn(
            pred[0], labels[0]
        ) + self.auxiliary_weight * self._loss_fn(pred[1], labels[1])
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss, {}


def _make_model_and_loss(dim, vocab_size, num_chunks=4, with_param_grads=False):
    model = _FakeDecoder(dim, vocab_size)
    loss_cls = (
        ChunkedLossWrapperWithParamGrads if with_param_grads else ChunkedLossWrapper
    )
    chunked_loss = loss_cls(loss_cls.Config(num_chunks=num_chunks))
    chunked_loss.lm_head = model.output
    return model, chunked_loss


def _chunked_loss_and_grads(model, chunked_loss, hidden_states, labels, gvt):
    h = hidden_states.detach().requires_grad_(True)
    loss, _ = chunked_loss(h, labels, gvt)
    if isinstance(chunked_loss, ChunkedLossWrapperWithParamGrads):
        h_grad, w_grad = torch.autograd.grad(loss, [h, model.output.weight])
    else:
        loss.backward()
        h_grad = h.grad
        w_grad = model.output.weight.grad
    return loss, h_grad.clone(), w_grad.clone()


class TestChunkedLossWrapperWithParamGrads(TestCase):
    def test_bitwise_equal_with_chunked_loss(self):
        for num_tokens, num_chunks in ((16, 4), (8, 4)):
            with self.subTest(num_tokens=num_tokens, num_chunks=num_chunks):
                torch.manual_seed(42)
                D, V = 32, 64
                labels = torch.randint(0, V, (num_tokens,))
                global_loss_token_counts = float((labels != IGNORE_INDEX).sum().item())
                hidden_states = torch.randn(num_tokens, D)

                model_a, loss_a_fn = _make_model_and_loss(D, V, num_chunks)
                model_b, loss_b_fn = _make_model_and_loss(
                    D, V, num_chunks, with_param_grads=True
                )
                model_b.output.load_state_dict(model_a.output.state_dict())

                loss_a, h_grad_a, w_grad_a = _chunked_loss_and_grads(
                    model_a, loss_a_fn, hidden_states, labels, global_loss_token_counts
                )
                loss_b, h_grad_b, w_grad_b = _chunked_loss_and_grads(
                    model_b, loss_b_fn, hidden_states, labels, global_loss_token_counts
                )

                self.assertEqual(loss_b, loss_a)
                self.assertEqual(h_grad_b, h_grad_a)
                self.assertEqual(w_grad_b, w_grad_a)

    def test_does_not_touch_dot_grad(self):
        torch.manual_seed(0)
        num_tokens, D, V = 16, 32, 64
        model, chunked_loss = _make_model_and_loss(D, V, with_param_grads=True)
        h = torch.randn(num_tokens, D, requires_grad=True)
        labels = torch.randint(0, V, (num_tokens,))
        loss, _ = chunked_loss(h, labels)
        torch.autograd.grad(loss, [h, model.output.weight])
        self.assertIsNone(h.grad)  # pyrefly: ignore[missing-attribute]
        self.assertIsNone(
            model.output.weight.grad
        )  # pyrefly: ignore[missing-attribute]

    def test_multi_output_matches_base_wrapper(self):
        torch.manual_seed(42)
        num_tokens, dim, vocab_size, num_chunks = 16, 8, 32, 4
        labels = (
            torch.randint(0, vocab_size, (num_tokens,)),
            torch.randint(0, vocab_size, (num_tokens,)),
        )
        loss_config = _WeightedTwoOutputLoss.Config()

        model_a = _FakeDecoder(dim, vocab_size)
        model_b = _FakeDecoder(dim, vocab_size)
        model_b.output.load_state_dict(model_a.output.state_dict())
        loss_a = ChunkedLossWrapper(
            ChunkedLossWrapper.Config(
                num_chunks=num_chunks,
                loss_fn=loss_config,
            )
        )
        loss_b = ChunkedLossWrapperWithParamGrads(
            ChunkedLossWrapperWithParamGrads.Config(
                num_chunks=num_chunks,
                loss_fn=loss_config,
            )
        )
        loss_a.set_lm_head(model_a.output)
        loss_b.set_lm_head(model_b.output)

        hidden = torch.randn(2, num_tokens, dim)
        hidden_a = tuple(item.detach().clone().requires_grad_(True) for item in hidden)
        hidden_b = tuple(item.detach().clone().requires_grad_(True) for item in hidden)

        value_a, _ = loss_a(hidden_a, labels)
        value_a.backward()
        value_b, _ = loss_b(hidden_b, labels)
        grads_b = torch.autograd.grad(value_b, (*hidden_b, model_b.output.weight))

        self.assertEqual(value_b, value_a)
        for hidden_grad_a, hidden_grad_b in zip(
            (item.grad for item in hidden_a), grads_b[:-1], strict=True
        ):
            self.assertEqual(hidden_grad_b, hidden_grad_a)
        self.assertEqual(grads_b[-1], model_a.output.weight.grad)

    def test_fsdp2_lm_head_reduces_in_chunk_loop(self):
        import copy
        from unittest import mock

        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.tensor import DTensor
        from torch.testing._internal.distributed.fake_pg import FakeStore

        was_init = dist.is_initialized()
        if not was_init:
            dist.init_process_group(
                backend="gloo",
                store=FakeStore(),
                rank=0,
                world_size=1,
            )
        try:
            torch.manual_seed(7)
            num_tokens, dim, vocab_size, num_chunks = 16, 16, 32, 4
            labels = torch.randint(0, vocab_size, (num_tokens,))
            hidden_base = torch.randn(num_tokens, dim)

            model = _FakeDecoder(dim, vocab_size)
            ref = copy.deepcopy(model)
            mesh = init_device_mesh("cpu", (1,))
            fully_shard(model.output, mesh=mesh, reshard_after_forward=True)
            fully_shard(model, mesh=mesh)
            # Run root forward once to initialize FSDP lazy state.
            with torch.no_grad():
                model(torch.zeros(num_tokens, dim), skip_lm_head=True)

            loss_fn = ChunkedLossWrapperWithParamGrads(
                ChunkedLossWrapperWithParamGrads.Config(num_chunks=num_chunks)
            )
            loss_fn.set_lm_head(model.output)

            # autograd.grad consumer gets sharded DTensor grad matching reference.
            h = hidden_base.detach().clone().requires_grad_(True)
            loss, _ = loss_fn(h, labels)
            h_grad, w_grad = torch.autograd.grad(loss, [h, model.output.weight])
            self.assertIsInstance(w_grad, DTensor)
            self.assertIsNone(model.output.weight.grad)

            h_ref = hidden_base.detach().clone().requires_grad_(True)
            ref_loss = cross_entropy_loss(ref.output(h_ref), labels)
            ref_loss.backward()
            self.assertEqual(loss, ref_loss)
            self.assertEqual(h_grad, h_ref.grad)
            self.assertEqual(w_grad.full_tensor(), ref.output.weight.grad)

            # Outer loss.backward() consumer also works cleanly without double-sync.
            h2 = hidden_base.detach().clone().requires_grad_(True)
            loss2, _ = loss_fn(h2, labels)
            with mock.patch.object(
                model.output,
                "set_requires_gradient_sync",
                wraps=model.output.set_requires_gradient_sync,
            ) as mock_sync:
                loss2.backward()
            self.assertIsInstance(model.output.weight.grad, DTensor)
            self.assertEqual(
                model.output.weight.grad.full_tensor(), ref.output.weight.grad
            )
            self.assertEqual(mock_sync.call_count, 1)
        finally:
            if not was_init and dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
