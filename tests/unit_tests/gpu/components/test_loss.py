# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn.functional as F
from torchtitan.components.loss import cross_entropy_loss, IGNORE_INDEX
from torchtitan.distributed.local_compile import LocalCompileConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestCrossEntropyLossRegion:
    @pytest.mark.parametrize("reduction", ["sum", "none"])
    def test_compiled_region_matches_eager(self, reduction):
        """The compiled ``loss`` region, with its Inductor options, matches eager CE.

        ``"none"`` is the stacked multi-token-prediction path. Loss and bf16
        gradient stay within 1 bf16 ulp of eager CE, with ``IGNORE_INDEX`` rows,
        at the DeepSeek-V3 vocab size.
        """
        num_tokens, vocab_size = 64, 129280
        generator = torch.Generator(device="cuda").manual_seed(0)
        pred = (
            torch.randn(num_tokens, vocab_size, device="cuda", generator=generator) * 2
        ).bfloat16()
        labels = torch.randint(
            0, vocab_size, (num_tokens,), device="cuda", generator=generator
        )
        labels[::7] = IGNORE_INDEX
        weights = torch.rand(num_tokens, device="cuda", generator=generator)

        def objective(loss: torch.Tensor) -> torch.Tensor:
            return loss if reduction == "sum" else (loss * weights).sum()

        eager_pred = pred.clone().requires_grad_(True)
        eager_loss = F.cross_entropy(
            eager_pred.float(), labels, reduction=reduction, ignore_index=IGNORE_INDEX
        )
        objective(eager_loss).backward()

        LocalCompileConfig(regions=["loss"]).apply()
        try:
            compiled_pred = pred.clone().requires_grad_(True)

            compiled_loss = cross_entropy_loss(
                compiled_pred, labels, reduction=reduction
            )
            objective(compiled_loss).backward()
        finally:
            LocalCompileConfig(regions=[]).apply()

        torch.testing.assert_close(compiled_loss, eager_loss)
        torch.testing.assert_close(
            compiled_pred.grad, eager_pred.grad, rtol=2**-7, atol=0
        )
