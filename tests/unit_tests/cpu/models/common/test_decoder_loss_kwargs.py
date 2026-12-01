# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Token loss inputs follow labels; global scalar inputs survive CP unchanged."""

from unittest.mock import patch

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from spmd_types._checker import typecheck
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torch.utils import _pytree as pytree

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.context_parallel import HeadTailCPLoadBalancer
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.decoder_sharding import dense_activation_placement
from torchtitan.models.llama3 import build_model_config
from torchtitan.rl.trainer.losses import DAPOLoss


class TestDecoderLossKwargsContextParallel(DTensorTestBase):
    """CP=2 on CPU + gloo, with and without a load-balancing permutation."""

    @property
    def world_size(self):
        return 2

    @property
    def device_type(self):
        return "cpu"

    def _context_and_model(self):
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            parallelism_context = ParallelismContext(
                dp_replicate=1,
                dp_shard=1,
                cp=2,
                tp=1,
                pp=1,
                ep=1,
                world_size=2,
                enable_sequence_parallel=False,
            )
            parallelism_context.build_mesh()
        with torch.device("meta"):
            model = build_model_config(
                "debugmodel", parallelism=ParallelismConfig()
            ).build()
        return parallelism_context, model

    @with_comms
    def test_loss_kwargs_are_sharded_like_labels(self):
        parallelism_context, model = self._context_and_model()
        num_tokens = 16
        for load_balancer in (None, HeadTailCPLoadBalancer.Config()):
            with self.subTest(load_balancer=type(load_balancer).__name__):
                labels_T = torch.arange(num_tokens)
                input_dict = {
                    "input": labels_T.clone(),
                    "labels": labels_T,
                    "routed_expert_ids": labels_T.to(torch.uint8)
                    .view(-1, 1, 1)
                    .expand(-1, 2, 2),
                    "loss_kwargs": {
                        "advantages": labels_T.float() / 10,
                        "loss_mask": labels_T % 3 != 0,
                        "loss_weights": labels_T.float() / 100,
                        "global_loss_sample_count": torch.tensor(3),
                        "reduction": "sum",
                    },
                }
                with parallelism_context.activate_spmd():
                    # The batcher hands CP replicated inputs to preprocessing.
                    for value in pytree.tree_leaves(input_dict):
                        if isinstance(value, torch.Tensor):
                            spmd.assert_type(value, spmd.R)
                    with typecheck(strict_mode="strict", local=False):
                        (
                            _,
                            local_labels_T,
                            model_kwargs,
                            loss_kwargs,
                        ) = model.preprocess_inputs(
                            input_dict,
                            parallelism_context=parallelism_context,
                            parallelism=ParallelismConfig(
                                context_parallel_load_balancer=load_balancer
                            ),
                        )

                cp_rank = parallelism_context.get_mesh("cp").get_local_rank()
                local_num_tokens = num_tokens // 2
                contiguous_shard_T = torch.arange(
                    cp_rank * local_num_tokens, (cp_rank + 1) * local_num_tokens
                )
                self.assertEqual(
                    torch.equal(local_labels_T, contiguous_shard_T),
                    load_balancer is None,
                )
                torch.testing.assert_close(
                    loss_kwargs["advantages"], local_labels_T.float() / 10
                )
                torch.testing.assert_close(
                    loss_kwargs["loss_mask"], local_labels_T % 3 != 0
                )
                torch.testing.assert_close(
                    model_kwargs["routed_expert_ids"][:, 0, 0].long(), local_labels_T
                )
                torch.testing.assert_close(
                    loss_kwargs["loss_weights"], local_labels_T.float() / 100
                )
                torch.testing.assert_close(
                    loss_kwargs["global_loss_sample_count"], torch.tensor(3)
                )
                self.assertEqual(loss_kwargs["global_loss_sample_count"].ndim, 0)
                self.assertEqual(loss_kwargs["reduction"], "sum")
                self.assertFalse(model_kwargs.keys() & loss_kwargs.keys())

    @with_comms
    def test_sample_mean_loss_and_gradients_survive_cp_permutation(self):
        parallelism_context, model = self._context_and_model()
        torch.manual_seed(42)
        labels = torch.arange(64)
        logits = torch.randn(64, 64)
        generator_logprobs = -F.cross_entropy(logits, labels, reduction="none")
        generator_logprobs[20] = -torch.inf
        loss_mask = torch.zeros(64, dtype=torch.bool)
        loss_mask[4:6] = True
        loss_mask[10:35] = True  # Second response crosses the CP shard boundary.
        valid = loss_mask & torch.isfinite(generator_logprobs)
        weights = torch.zeros(64)
        weights[4:6] = 1 / 2
        weights[10:35] = valid[10:35].float() / 24
        advantages = torch.ones(64)
        advantages[10:35] = -3
        oracle_logits = logits.clone().requires_grad_()
        oracle_logprobs = -F.cross_entropy(oracle_logits, labels, reduction="none")
        # Two complete response means, independent of the transported weights.
        first = -torch.exp(oracle_logprobs[4:6] - generator_logprobs[4:6]).mean()
        second = (
            3
            * torch.exp(
                oracle_logprobs[10:35][valid[10:35]]
                - generator_logprobs[10:35][valid[10:35]]
            )
        ).mean()
        oracle = (first + second) / 2
        oracle.backward()

        for load_balancer in (None, HeadTailCPLoadBalancer.Config()):
            with self.subTest(load_balancer=type(load_balancer).__name__):
                input_dict = {
                    "input": labels.clone(),
                    "labels": labels.clone(),
                    "loss_kwargs": {
                        "generator_logprobs": generator_logprobs.clone(),
                        "temperature": torch.ones(64),
                        "advantages": advantages.clone(),
                        "loss_mask": loss_mask.clone(),
                        "loss_weights": weights.clone(),
                        "global_loss_sample_count": torch.tensor(2),
                    },
                }
                token_count = torch.tensor(26)
                with parallelism_context.activate_spmd():
                    for value in pytree.tree_leaves(input_dict):
                        spmd.assert_type(value, spmd.R)
                    spmd.assert_type(
                        token_count, {"dp": spmd.R, "cp": spmd.R, "tp": spmd.I}
                    )
                    with typecheck(strict_mode="strict", local=False):
                        _, local_labels, _, loss_kwargs = model.preprocess_inputs(
                            input_dict,
                            parallelism_context=parallelism_context,
                            parallelism=ParallelismConfig(
                                context_parallel_load_balancer=load_balancer
                            ),
                        )
                    local_logits = logits[local_labels].clone().requires_grad_()
                    # Stand in for the decoder's CP-local full-vocab lm_head output.
                    spmd.assert_type(
                        local_logits,
                        dense_activation_placement(tp=spmd.I, cp=spmd.S(0)),
                    )
                    # Policy diagnostics include MAX partials, which the current
                    # global SPMD checker cannot represent. Preprocessing above
                    # is checked strictly; loss numerics are checked below.
                    loss, _ = DAPOLoss.Config().build()(
                        local_logits, local_labels, token_count, **loss_kwargs
                    )
                loss.backward()
                global_loss = loss.detach().clone()
                dist.all_reduce(global_loss)
                grad = torch.zeros_like(logits)
                assert local_logits.grad is not None
                grad.index_copy_(0, local_labels, local_logits.grad)
                dist.all_reduce(grad)
                torch.testing.assert_close(global_loss, oracle, rtol=2e-6, atol=1e-7)
                torch.testing.assert_close(
                    grad, oracle_logits.grad, rtol=2e-6, atol=1e-7
                )
