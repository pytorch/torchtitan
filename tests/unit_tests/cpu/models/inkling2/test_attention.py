# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from scripts.checkpoint_conversion.numerical_tests_inkling2 import (
    use_eager_reference_attention,
)
from torchtitan.config import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.utils import set_determinism
from torchtitan.models.inkling2 import attention, build_model_config
from torchtitan.models.inkling2.attention import short_convolution
from torchtitan.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter


def _check_projected_flex_compile_options(_rank: int) -> None:
    tuning = []

    def record_compile(reference, **kwargs):
        if reference is attention._projected_flex_attention:
            options = kwargs["options"]
            tuning.append(
                (options["max_autotune"], options["coordinate_descent_tuning"])
            )
        return reference

    with patch.object(torch, "compile", record_compile), patch.object(
        torch.version, "hip", None
    ):
        for deterministic in (False, True):
            set_determinism(
                Mock(world_size=1),
                torch.device("cpu"),
                DebugConfig(deterministic=deterministic),
                [],
            )
            LocalCompileConfig().apply()
    assert tuning == [(True, True), (False, False)], tuning


def test_projected_flex_honors_deterministic_compile_options():
    # Training configures process-global determinism and rebinds every compile region.
    torch.multiprocessing.spawn(_check_projected_flex_compile_options, nprocs=1)


def test_packed_short_convolution_matches_independent_depthwise_convolutions():
    torch.manual_seed(42)
    lengths = (7, 1, 3)
    x = torch.randn(sum(lengths), 5, requires_grad=True)
    weight = torch.randn(5, 1, 4, requires_grad=True)
    positions = torch.cat([torch.arange(length) for length in lengths])
    result = short_convolution(x, weight, positions)
    expected = torch.cat(
        [
            (F.conv1d(doc.T, weight, groups=5, padding=3)[:, : len(doc)].T + doc)
            / math.sqrt(5)
            for doc in x.split(lengths)
        ]
    )
    probe = torch.randn_like(result)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result, (x, weight), probe),
        torch.autograd.grad(expected, (x, weight), probe),
    )


@pytest.mark.parametrize("full", [False, True], ids=["sliding", "full"])
def test_packed_gqa_matches_each_hf_document_and_all_gradients(full):
    """Check uncompiled Flex and eager forwards, and test-only eager backward, vs HF."""
    hf = pytest.importorskip("transformers.models.inkling2.modeling_inkling2")
    torch.manual_seed(17)
    model_config = build_model_config("debug-small", parallelism=ParallelismConfig())
    layer_id, layer = next(
        (i, layer)
        for i, layer in enumerate(model_config.layers)
        if layer.attention.inner_attention.is_full_attention == full
    )
    # Exercise clipping and logarithmic position scaling at a tractable doc length.
    c = replace(
        layer.attention,
        qk_l2_clip_threshold=1.0,
        rel_l2_clip_threshold=1.0,
        log_scaling_n_floor=2,
    )
    native = c.build()
    width = c.wq.in_features
    ref_config = hf.Inkling2TextConfig(
        hidden_size=width,
        num_hidden_layers=1,
        layer_types=["hybrid" if full else "hybrid_sliding"],
        num_attention_heads=c.n_heads,
        swa_num_attention_heads=c.n_heads,
        num_key_value_heads=c.n_kv_heads,
        swa_num_key_value_heads=c.n_kv_heads,
        head_dim=c.head_dim,
        swa_head_dim=c.head_dim,
        d_rel=c.d_rel,
        rel_extent=c.rel_extent,
        sliding_window_size=c.rel_extent,
        qk_l2_clip_threshold=c.qk_l2_clip_threshold,
        rel_l2_clip_threshold=c.rel_l2_clip_threshold,
        log_scaling_n_floor=c.log_scaling_n_floor,
        conv_kernel_size=c.conv_kernel_size,
        attn_implementation="eager",
    )
    reference = (hf.Inkling2FullAttention if full else hf.Inkling2SlidingAttention)(
        ref_config, layer_idx=0
    )
    with torch.no_grad():
        for p in reference.parameters():
            p.normal_(std=0.3)
    adapter = Inkling2StateDictAdapter(model_config, hf_assets_path=None)
    hf_prefix = f"model.layers.{layer_id}.self_attn."
    native_prefix = f"layers.{layer_id}.attention."

    def native_keys(tensors):
        translated = adapter.from_hf({hf_prefix + key: t for key, t in tensors})
        return {key.removeprefix(native_prefix): t for key, t in translated.items()}

    native.load_state_dict(native_keys(reference.named_parameters()))
    lengths = (c.rel_extent + 3, 1, c.conv_kernel_size - 1)
    positions = torch.cat([torch.arange(length) for length in lengths])
    inputs = [torch.randn(sum(lengths), width, requires_grad=True) for _ in range(3)]
    ref_inputs = [t.detach().clone().requires_grad_() for t in inputs]
    metadata = c.inner_attention.build_attention_metadata(positions)
    with torch.no_grad():
        flex_output = native(*inputs, positions, metadata)
    with use_eager_reference_attention():
        y = native(*inputs, positions, metadata)
    expected = []
    for q, k, v in zip(*(t.split(lengths) for t in ref_inputs), strict=True):
        pos = torch.arange(len(q))
        distance = hf.get_relative_distance(q.unsqueeze(0), None, not full)
        mask = torch.zeros_like(distance, dtype=q.dtype)
        mask.masked_fill_(distance < 0, -torch.inf)
        if not full:
            mask.masked_fill_(distance >= c.rel_extent, -torch.inf)
        out, _ = reference(
            hidden_states=q.unsqueeze(0),
            key_hidden_states=k.unsqueeze(0),
            value_hidden_states=v.unsqueeze(0),
            attention_mask=mask,
            relative_distance=distance,
            position_ids=pos.unsqueeze(0),
        )
        expected.append(out.squeeze(0))
    expected = torch.cat(expected)
    probe = torch.randn_like(y)
    expected.backward(probe)
    y.backward(probe)
    torch.testing.assert_close(flex_output, expected.detach())
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close([x.grad for x in inputs], [x.grad for x in ref_inputs])
    torch.testing.assert_close(
        {key: p.grad for key, p in native.named_parameters()},
        native_keys((key, p.grad) for key, p in reference.named_parameters()),
    )
