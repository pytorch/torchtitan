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

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

_NS_KWARGS = dict(ns_coefficients=(3.4445, -4.7750, 2.0315), ns_steps=5, eps=1e-7)


def _general_newton_schulz(matrices: torch.Tensor) -> torch.Tensor:
    with mock.patch.object(
        dist_muon_module, "_use_quack_symmetric_mm", return_value=False
    ):
        return dist_muon_module._zeropower_via_newtonschulz(matrices, **_NS_KWARGS)


@pytest.mark.parametrize(
    "shape",
    [
        (4608, 4096),  # tall: runs on a contiguous copy of the transpose
        (4, 2, 3072, 3584),  # 8 matrices below 4096 rows, like split expert w13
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
    "shape, ns_coefficients",
    [
        ((4100, 4104), _NS_KWARGS["ns_coefficients"]),  # not divisible by 8
        ((4096, 4096), (1.5, -0.5, 0.0)),  # c == 0: the update has no G^2 term
    ],
)
def test_rejected_inputs_do_not_reach_kernel(shape, ns_coefficients):
    """The kernel needs sizes divisible by 8 and SM10x; c == 0 needs no G^2."""
    matrices = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    kwargs = {**_NS_KWARGS, "ns_coefficients": ns_coefficients}
    with mock.patch.object(
        symmetric_mm, "quack_symmetric_mm", side_effect=AssertionError
    ):
        dist_muon_module._zeropower_via_newtonschulz(matrices, **kwargs)
