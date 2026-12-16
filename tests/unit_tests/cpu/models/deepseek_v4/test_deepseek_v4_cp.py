# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4 context parallelism against the same model without it."""

import copy
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import ContextParallelTransform
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.deepseek_v4 import build_model_config
from torchtitan.models.deepseek_v4.attention import (
    CompressedSparseAttention,
    HeavilyCompressedAttention,
    SlidingWindowAttention,
)
from torchtitan.models.deepseek_v4.cp_attention import (
    ContextParallelCompressedSparseAttention,
    ContextParallelHeavilyCompressedAttention,
    ContextParallelSlidingWindowAttention,
)

_NUM_TOKENS = 1024
# The rank boundary (token 512) falls at position 170 of the 450-token document:
# inside its sliding window, a ratio-4 group and a ratio-128 group. The others
# cover partial groups, a document shorter than a group and a padding tail.
# No query of this batch has tied indexer scores at the top-k cutoff. A tie (often
# an exact zero, with the debug model's 8 index heads) may resolve differently
# under CP, because neither indexer kernel specifies its tie order.
_DOCUMENT_LENGTHS = (300, 37, 5, 450, 200)
_NUM_PADDING = _NUM_TOKENS - sum(_DOCUMENT_LENGTHS)


class TestDeepSeekV4ContextParallel(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @property
    def backend(self) -> str:
        return "gloo"

    def _batch(self, vocab_size: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(1)
        lengths = (*_DOCUMENT_LENGTHS, _NUM_PADDING)
        padding_mask = torch.arange(_NUM_TOKENS) >= _NUM_TOKENS - _NUM_PADDING
        labels = torch.randint(0, vocab_size, (_NUM_TOKENS,), generator=generator)
        return {
            "input": torch.randint(0, vocab_size, (_NUM_TOKENS,), generator=generator),
            "labels": labels.masked_fill(padding_mask, IGNORE_INDEX),
            "positions": torch.cat([torch.arange(n) for n in lengths]),
            "padding_mask": padding_mask,
        }

    def _forward_backward(self, model_config, parallelism: ParallelismConfig):
        """Return this rank's outputs and the gradients summed over CP."""
        cp = parallelism.context_parallel_degree
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size // cp,
            cp=cp,
            tp=1,
            pp=1,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
        num_objectives = 1 + len(model_config.mtp_layers)
        with patch.dict(AuxLoss._group_counts, clear=True), patch.dict(
            AuxLoss.group_acc, clear=True
        ), context.activate_spmd():
            torch.manual_seed(0)
            with torch.device("meta"):
                model = model_config.build()
            model.to_empty(device="cpu")
            model.init_states(buffer_device=torch.device("cpu"))
            inputs, labels, model_kwargs, _ = model.preprocess_inputs(
                self._batch(model_config.vocab_size),
                parallelism_context=context,
                parallelism=parallelism,
                max_num_documents=8,
                global_routing_token_counts=torch.full(
                    (num_objectives,), float(_NUM_TOKENS)
                ),
            )
            outputs = model(inputs, **model_kwargs)
            if not isinstance(outputs, tuple):
                outputs, labels = (outputs,), (labels,)
            loss = sum(
                torch.nn.functional.cross_entropy(
                    output, label, ignore_index=IGNORE_INDEX, reduction="sum"
                )
                for output, label in zip(outputs, labels, strict=True)
            )
            (loss / _NUM_TOKENS).backward()
        grads = {}
        for name, param in model.named_parameters():
            grad = torch.zeros_like(param) if param.grad is None else param.grad
            if cp > 1:
                dist.all_reduce(grad, group=context.get_mesh("cp").get_group())
            grads[name] = grad
        return [output.detach() for output in outputs], grads

    # Routed experts always compute in bf16, whose rounding depends on how the
    # tokens are split over ranks and would hide a 1e-4 error. Keep them in fp32.
    @patch.object(torch.Tensor, "bfloat16", torch.Tensor.float)
    @with_comms
    def test_matches_single_rank(self) -> None:
        """Logits and gradients match a run without CP, MTP and indexer loss included."""
        torch.set_num_threads(2)
        model_config = build_model_config(
            "debugmodel",
            seq_len=512,
            n_mtp_layers=1,
            parallelism=ParallelismConfig(expert_parallel_degree=1),
        )
        cp_model_config = ContextParallelTransform(
            inner_attention_map={
                SlidingWindowAttention: ContextParallelSlidingWindowAttention,
                HeavilyCompressedAttention: ContextParallelHeavilyCompressedAttention,
                CompressedSparseAttention: ContextParallelCompressedSparseAttention,
            }
        ).transform(copy.deepcopy(model_config))

        expected, expected_grads = self._forward_backward(
            model_config, ParallelismConfig(data_parallel_shard_degree=2)
        )
        actual, actual_grads = self._forward_backward(
            cp_model_config, ParallelismConfig(context_parallel_degree=2)
        )

        for output, expected_output in zip(actual, expected, strict=True):
            self.assertEqual(
                output, expected_output.chunk(2)[self.rank], rtol=1e-4, atol=1e-5
            )
        # Some hyper-connection gradients cancel to 1e-7 of the total norm, so
        # compare each gradient's error with the total, not with its own norm.
        self.assertEqual(actual_grads.keys(), expected_grads.keys())
        total_norm = torch.stack([g.norm() for g in expected_grads.values()]).norm()
        for name, expected_grad in expected_grads.items():
            error = (actual_grads[name] - expected_grad).norm()
            self.assertLess((error / total_norm).item(), 1e-5, name)
            if ".indexer." in name:
                # Trained only by the indexer loss, whose gradients are small.
                self.assertLess((error / expected_grad.norm()).item(), 1e-4, name)


if __name__ == "__main__":
    run_tests()
