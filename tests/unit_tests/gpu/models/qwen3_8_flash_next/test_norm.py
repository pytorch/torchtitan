# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.qwen3_8_flash_next.norm import GroupedOffsetRMSNorm

# The released model's hc_norm and PLE norms: 4 streams of width 2560.
_NUM_STREAMS, _GROUP_SIZE = 4, 2560


def _relative_error(value: torch.Tensor, golden: torch.Tensor) -> float:
    return ((value.double() - golden).norm() / golden.norm()).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inductor GPU kernels")
@pytest.mark.parametrize("regions", [[], ["offset_rmsnorm"]], ids=["eager", "compiled"])
def test_grouped_offset_rmsnorm_matches_fp64(regions):
    """Output, input grad and weight grad stay within 2x bf16 rounding of fp64.

    Catches a ``forward`` that normalizes the whole row instead of each stream,
    drops the ``1 +`` offset, or loses accuracy in the compiled
    ``offset_rmsnorm`` region.
    """
    torch.manual_seed(0)
    config = GroupedOffsetRMSNorm.Config(
        dim=_NUM_STREAMS * _GROUP_SIZE, group_size=_GROUP_SIZE, eps=1e-6
    )
    # Each stream gets its own scale, so a norm over the whole row fails.
    # 257 tokens leave a partial last block in the compiled kernels.
    stream_scales = torch.tensor([0.5, 1.0, 2.0, 4.0], device="cuda")
    x_TSD = torch.randn(257, _NUM_STREAMS, _GROUP_SIZE, device="cuda")
    x = (x_TSD * stream_scales[:, None]).flatten(-2).bfloat16()
    grad_output = torch.randn_like(x)
    weight = (torch.randn(config.dim, device="cuda") * 0.1).bfloat16()

    # The fp64 golden reads the same bf16 values, so only the module's own error remains.
    golden_x = x.double().requires_grad_()
    golden_weight = weight.double().requires_grad_()
    golden_x_TSD = golden_x.unflatten(-1, (-1, _GROUP_SIZE))
    golden_normed_TSD = golden_x_TSD * torch.rsqrt(
        golden_x_TSD.square().mean(-1, keepdim=True) + config.eps
    )
    golden_output = golden_normed_TSD.flatten(-2) * (1 + golden_weight)
    golden_output.backward(grad_output.double())

    torch._dynamo.reset()
    try:
        LocalCompileConfig(regions=regions).apply()
        norm = config.build().cuda().bfloat16()
        with torch.no_grad():
            norm.weight.copy_(weight)
        x.requires_grad_()
        output = norm(x)
        output.backward(grad_output)
    finally:
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    for name, value, golden in (
        ("output", output.detach(), golden_output.detach()),
        ("input grad", x.grad, golden_x.grad),
        ("weight grad", norm.weight.grad, golden_weight.grad),
    ):
        # Rounding the golden to bf16 gives the smallest error a bf16 result can have.
        bf16_floor = _relative_error(golden.bfloat16(), golden)
        assert _relative_error(value, golden) <= 2 * bf16_floor, name
