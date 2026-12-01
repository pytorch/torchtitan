# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 inference-layout policy across tensor wrapping and weight updates."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("dist_moe")

from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.dist_moe import _dist_moe as dist_moe
from torchtitan.models.common.dist_moe.nvfp4_fwd_bf16_bwd import (
    _DistMoeNVFP4W13ShardedTensor,
    _DistMoeNVFP4W2ShardedTensor,
)

from tests.unit_tests.cpu.models.common.test_dist_moe import _stock_config


@pytest.mark.parametrize("interleaved", [False, True])
def test_nvfp4_transform_propagates_inference_layout(interleaved: bool) -> None:
    """Only the explicit flag switches the prepared weight layout."""
    module = (
        DistMoeTransform(
            expert_precision="nvfp4_fwd_bf16_bwd",
            block_scaled_config=dist_moe.BlockScaledConfig(
                format=dist_moe.BlockScaledFormat.NVFP4,
                pipeline="mega",
                use_four_over_six=True,
            ),
            nvfp4_interleaved_inference_weights=interleaved,
        )
        .transform(_stock_config())
        .build()
    )
    assert module.interleaved_inference_weights is interleaved
    for weight in (module.w13.weight, module.w2.weight):
        assert weight.interleaved_inference_weights is interleaved
        assert weight.use_four_over_six
    assert list(module.state_dict()) == ["w13.weight", "w2.weight"]


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_nvfp4_interleaving_rejects_other_precision(precision: str) -> None:
    """A layout flag cannot silently change BF16 or MXFP8 experts."""
    with pytest.raises(ValueError, match="expert_precision='nvfp4_fwd_bf16_bwd'"):
        DistMoeTransform(
            expert_precision=precision,
            nvfp4_interleaved_inference_weights=True,
        )


def test_nvfp4_interleaving_requires_mega() -> None:
    """Reject the G8 layout before preparing operands for staged execution."""
    with pytest.raises(ValueError, match="pipeline='mega'"):
        DistMoeTransform(
            expert_precision="nvfp4_fwd_bf16_bwd",
            nvfp4_interleaved_inference_weights=True,
        )
    config = DistMoeTransform(expert_precision="nvfp4_fwd_bf16_bwd").transform(
        _stock_config()
    )
    assert not config.interleaved_inference_weights
    with pytest.raises(ValueError, match="pipeline='mega'"):
        replace(config, interleaved_inference_weights=True)


def test_interleaved_weights_reject_training_runtime_before_allocation() -> None:
    """Reject an inference-only layout when resolving a training context."""
    from torchtitan.models.common.dist_moe import DistMoeRuntime

    module = (
        DistMoeTransform(
            expert_precision="nvfp4_fwd_bf16_bwd",
            block_scaled_config=dist_moe.BlockScaledConfig(
                format=dist_moe.BlockScaledFormat.NVFP4, pipeline="mega"
            ),
            nvfp4_interleaved_inference_weights=True,
        )
        .transform(_stock_config(dim=256, hidden_dim=256))
        .build()
    )
    runtime = object.__new__(DistMoeRuntime)
    runtime.config = DistMoeRuntime.Config()
    kwargs = dict(
        max_num_local_input_tokens=128,
        max_live_activation_slots=1,
        max_moe_layers_per_activation_slot=1,
    )
    with pytest.raises(ValueError, match="requires an inference runtime"):
        runtime._resolve_context_config(module, **kwargs)
    runtime.config = DistMoeRuntime.Config(inference=True)
    assert runtime._resolve_context_config(module, **kwargs).inference


@pytest.mark.parametrize(
    "wrapper_cls", [_DistMoeNVFP4W13ShardedTensor, _DistMoeNVFP4W2ShardedTensor]
)
@pytest.mark.parametrize("interleaved", [False, True])
def test_nvfp4_layout_survives_rewrapping_and_weight_copy(
    wrapper_cls, interleaved: bool
) -> None:
    """Tensor metadata operations and trainer copies preserve destination policy."""
    source = torch.ones(2, 256, 256, dtype=torch.bfloat16)
    weight = wrapper_cls(
        source,
        use_four_over_six=True,
        interleaved_inference_weights=interleaved,
    )
    names, metadata = weight.__tensor_flatten__()
    restored = wrapper_cls.__tensor_unflatten__(
        {name: getattr(weight, name) for name in names}, metadata, None, None
    )
    for value in (
        restored,
        weight.clone(),
        weight.detach(),
        weight[:1],
        weight.to(torch.float32),
        torch.empty_like(weight),
    ):
        assert type(value) is wrapper_cls
        assert value.use_four_over_six
        assert value.interleaved_inference_weights is interleaved
    incoming = wrapper_cls(torch.full_like(source, 2), use_four_over_six=True)
    weight.copy_(incoming)
    assert weight.interleaved_inference_weights is interleaved
    torch.testing.assert_close(weight.__get_tensor_shard__(None), incoming._tensor)
