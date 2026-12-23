# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.experiments.inkling import experts


@pytest.fixture(autouse=True)
def eager_by_default():
    if not torch.cuda.is_available():
        pytest.skip("Inkling local compile tests require CUDA")
    LocalCompileConfig().apply()
    yield
    LocalCompileConfig().apply()


@pytest.mark.parametrize("width", [2304, 1152], ids=["w13", "w2"])
@pytest.mark.parametrize("nvfp4", [True, False], ids=["nvfp4", "mxfp8"])
def test_compiled_quantization_matches_eager(width, nvfp4):
    torch.manual_seed(42)
    # The Spark workload routes each of its 64 tokens to eight experts.
    x = torch.randn(512, width, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].zero_()
    if nvfp4:
        # With peak 6, the two candidates reconstruct 1.25 as 1 and 1.5.
        # Both have error 0.25, so the encoder must choose the six candidate.
        x[1, :2] = x.new_tensor([6, 1.25])
    else:
        # Both sides of the E8M0 exponent boundary in adjacent MX blocks.
        x[1, :64] = 2**-9
        x[1, 0] = 448
        x[1, 32] = 450

    expected, expected_amax = experts._quantize_input(x, nvfp4)
    LocalCompileConfig(regions=["inkling_quantize_input"]).apply()
    # Trace execution after warmup so compilation and autotuning cannot supply
    # the launch. A cached compiled call must still launch a Triton kernel.
    experts._quantize_input(x, nvfp4)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        actual, amax = experts._quantize_input(x, nvfp4)
    assert any(
        event.device_type == torch.autograd.DeviceType.CUDA
        and event.name.startswith("triton_")
        for event in prof.events()
    ), "Inkling quantization did not launch a compiled Triton kernel"

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if nvfp4:
        assert amax is not None and expected_amax is not None
        torch.testing.assert_close(amax, expected_amax, atol=0, rtol=0)
        assert amax[1].item() == 6 and actual[1, 1].item() == 256
    else:
        assert amax is expected_amax is None
        assert actual[1, 1].item() == 2**-9 and actual[1, 33].item() == 0
