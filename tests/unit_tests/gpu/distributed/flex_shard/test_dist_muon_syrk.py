# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest import mock

import pytest
import torch
from torch._inductor.kernel import symmetric_mm
from torchtitan.distributed.flex_shard import dist_muon as dist_muon_module

pytestmark = [
    pytest.mark.multi_gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]

_NS_KWARGS = dict(ns_coefficients=(3.4445, -4.7750, 2.0315), ns_steps=5, eps=1e-7)


def _general_newton_schulz(matrices: torch.Tensor) -> torch.Tensor:
    with mock.patch.object(
        dist_muon_module, "_use_quack_symmetric_mm", return_value=False
    ):
        return dist_muon_module._zeropower_via_newtonschulz(matrices, **_NS_KWARGS)


@pytest.mark.parametrize(
    "shape",
    [
        (4096, 4608),  # wide, one matrix
        (4608, 4096),  # tall: runs on a contiguous copy of the transpose
        (8, 3072, 3584),  # below 4096 rows, batched like routed experts
    ],
)
def test_symmetric_mm_newton_schulz_matches_general_path(shape):
    """The symmetric kernel runs for these shapes and matches up to BF16 rounding."""
    torch.manual_seed(0)
    matrices = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    wide = matrices.mT if shape[-2] > shape[-1] else matrices
    if not dist_muon_module._use_quack_symmetric_mm(wide):
        pytest.skip("requires SM10x and CuTe DSL")
    expected = _general_newton_schulz(matrices)
    with mock.patch.object(
        symmetric_mm, "quack_symmetric_mm", wraps=symmetric_mm.quack_symmetric_mm
    ) as kernel:
        actual = dist_muon_module._zeropower_via_newtonschulz(matrices, **_NS_KWARGS)
    assert kernel.call_count == 2 * _NS_KWARGS["ns_steps"]
    # The paths round differently in BF16 and differ by about 1%.
    relative_error = (actual - expected).float().norm() / expected.float().norm()
    assert relative_error < 0.02


@pytest.mark.parametrize(
    "shape",
    [
        (2048, 2048),  # too small at any batch
        (4, 3072, 3584),  # 3072 rows needs a batch of 8
        (4100, 4104),  # not divisible by 8
    ],
)
def test_rejected_shapes_keep_general_path(shape):
    """Rejected shapes never reach the kernel and keep the general arithmetic."""
    torch.manual_seed(0)
    matrices = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    expected = _general_newton_schulz(matrices)
    with mock.patch.object(
        symmetric_mm, "quack_symmetric_mm", side_effect=AssertionError
    ):
        actual = dist_muon_module._zeropower_via_newtonschulz(matrices, **_NS_KWARGS)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
