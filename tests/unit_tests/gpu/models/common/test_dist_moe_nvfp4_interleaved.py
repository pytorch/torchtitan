# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 canonical/interleaved preparation and FSDP refill on Blackwell."""

import pytest
import torch

pytest.importorskip("dist_moe")

from dist_moe._blockscaled import _dequantize_nvfp4_weight
from torchtitan.models.common.dist_moe import _dist_moe as dist_moe
from torchtitan.models.common.dist_moe.nvfp4_fwd_bf16_bwd import (
    _DistMoeNVFP4W13ShardedTensor,
    _DistMoeNVFP4W2ShardedTensor,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="NVFP4 preparation requires Blackwell",
)


def _interleave_reference(tensor: torch.Tensor) -> torch.Tensor:
    """Put canonical gate/up rows into independent G8 row order."""
    experts, rows, cols = tensor.shape
    return (
        tensor.view(experts, 2, rows // 16, 8, cols)
        .transpose(1, 2)
        .reshape(experts, rows, cols)
    )


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("gate_up", [False, True])
@pytest.mark.parametrize("four_over_six", [False, True])
@pytest.mark.parametrize("shape", [(2, 256, 256), (32, 768, 2048)])
def test_nvfp4_layout_and_fsdp_refill_are_exact(
    interleaved: bool, gate_up: bool, four_over_six: bool, shape: tuple[int, int, int]
) -> None:
    """Keep values, source layout and storage addresses across weight updates."""
    experts, intermediate, hidden = shape
    logical_shape = (
        (experts, 2, intermediate, hidden)
        if gate_up
        else (experts, hidden, intermediate)
    )
    rng = torch.Generator(device="cuda").manual_seed(42)
    original = torch.randn(
        logical_shape, generator=rng, device="cuda", dtype=torch.bfloat16
    )
    wrapper_cls = (
        _DistMoeNVFP4W13ShardedTensor if gate_up else _DistMoeNVFP4W2ShardedTensor
    )
    wrapper = wrapper_cls(
        original,
        use_four_over_six=four_over_six,
        interleaved_inference_weights=interleaved,
    )
    unsharded, managed = wrapper.fsdp_post_all_gather(
        (original,), original.shape, original.dtype
    )
    objects = tuple(managed)
    pointers = tuple(t.data_ptr() for t in managed)
    first_qdata = unsharded.operands.qdata.view(torch.uint8).clone()
    for source in (
        original,
        torch.randn(logical_shape, generator=rng, device="cuda", dtype=torch.bfloat16),
    ):
        if source is not original:
            wrapper.fsdp_post_all_gather(
                (source,), source.shape, source.dtype, out=unsharded
            )
        canonical_source = source.flatten(1, 2) if gate_up else source
        canonical = dist_moe.prepare_block_scaled_weight(
            canonical_source,
            dist_moe.BlockScaledConfig(
                format=dist_moe.BlockScaledFormat.NVFP4,
                use_four_over_six=four_over_six,
            ),
        )
        operands = unsharded.operands
        facade = operands.prepared(
            unsharded.flatten(1, 2) if gate_up else unsharded,
            interleaved_fc13=interleaved and gate_up,
        )
        assert facade._interleaved_fc13 is (interleaved and gate_up)
        assert facade.dgrad_data is None and facade.dgrad_scale is None
        actual_qdata = operands.qdata.view(torch.uint8)
        expected_qdata = canonical.fprop_data.view(torch.uint8)
        if interleaved and gate_up:
            expected_qdata = _interleave_reference(expected_qdata)
        torch.testing.assert_close(actual_qdata, expected_qdata, rtol=0, atol=0)
        actual_values = _dequantize_nvfp4_weight(
            operands.qdata, operands.fprop_scale, operands.global_scale_inv
        )
        expected_values = _dequantize_nvfp4_weight(
            canonical.fprop_data, canonical.fprop_scale, canonical.global_scale_inv
        )
        if interleaved and gate_up:
            expected_values = _interleave_reference(expected_values)
        torch.testing.assert_close(
            actual_values.view(torch.uint16),
            expected_values.view(torch.uint16),
            rtol=0,
            atol=0,
        )
        for actual, expected in (
            (operands.global_scale, canonical.global_scale),
            (operands.global_scale_inv, canonical.global_scale_inv),
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        current = (
            operands.qdata,
            operands.fprop_scale,
            operands.global_scale,
            operands.global_scale_inv,
        )
        assert all(a is b for a, b in zip(objects, current, strict=True))
        assert pointers == tuple(t.data_ptr() for t in current)
    assert not torch.equal(first_qdata, unsharded.operands.qdata.view(torch.uint8))
    torch.testing.assert_close(
        wrapper.__get_tensor_shard__(None), original, rtol=0, atol=0
    )
