# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from batch_invariant_ops import set_batch_invariant_mode

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models import kimi_k3, qwen3_5
from torchtitan.models.common.attention import attention as attention_module

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="varlen attention needs a GPU"
)


def _qwen3_5_merged_tokens(encoder, t: int, h: int, w: int) -> int:
    return t * h * w // encoder.spatial_merge_unit


def _moonvit_merged_tokens(encoder, t: int, h: int, w: int) -> int:
    # MoonViT pools the frames of a video into one, then merges kh x kw patches.
    kh, kw = encoder.merge_kernel_size
    return (h // kh) * (w // kw)


@pytest.mark.parametrize(
    "build_model_config,merged_tokens",
    [
        (qwen3_5.build_model_config, _qwen3_5_merged_tokens),
        (kimi_k3.build_model_config, _moonvit_merged_tokens),
    ],
    ids=["qwen3_5", "kimi_k3_moonvit"],
)
def test_vision_features_do_not_depend_on_the_pack(
    monkeypatch, build_model_config, merged_tokens
):
    """In batch-invariant mode each item's vision features are bitwise the same
    encoded alone and packed with other items, in any order.

    The trainer and the generator pack different images together, so RL needs
    this. Varlen attention runs each segment (a Qwen3.5 frame, a MoonViT item) as
    its own sequence; FlexInnerAttention splits the whole packed sequence into
    128-patch blocks from its start, so an item's blocks, and its features, would
    change with the patches packed before it.
    """
    # Pins num_splits=1 in the varlen kernel, as batch-invariant mode does.
    monkeypatch.setattr(attention_module, "is_in_batch_invariant_mode", lambda: True)
    torch.manual_seed(0)
    config = build_model_config(
        "debugmodel_mm", seq_len=1024, parallelism=ParallelismConfig()
    ).vision_encoder
    encoder = config.build().cuda()
    encoder.init_states()
    for parameter in encoder.parameters():
        parameter.data = parameter.data.bfloat16()
    patch_dim = encoder.patch_embed.in_features
    # [t, h, w] patch grids: images of 140, 60 and 12 patches, and a two-frame video.
    grids = {"A": [1, 10, 14], "B": [1, 6, 10], "C": [1, 2, 6], "V": [2, 6, 8]}
    pixel_values = {
        name: torch.randn(t * h * w, patch_dim, device="cuda", dtype=torch.bfloat16)
        for name, (t, h, w) in grids.items()
    }
    num_merged_tokens = {
        name: merged_tokens(encoder, *grid) for name, grid in grids.items()
    }

    def encode(names: list[str]) -> dict[str, torch.Tensor]:
        merged = encoder(
            torch.cat([pixel_values[name] for name in names]),
            grid_thw=torch.tensor([grids[name] for name in names], device="cuda"),
        )
        sizes = [num_merged_tokens[name] for name in names]
        # Pooling video frames leaves the encoder's trailing rows unused.
        return dict(zip(names, merged[: sum(sizes)].split(sizes)))

    with torch.no_grad(), set_batch_invariant_mode(True):
        alone = {name: encode([name])[name] for name in grids}
        for names in (
            ["A", "B"],
            ["C", "B", "A"],
            ["A", "B", "C", "V"],
            ["V", "C", "B", "A"],
        ):
            for name, features in encode(names).items():
                torch.testing.assert_close(
                    features, alone[name], atol=0, rtol=0, msg=f"{name} in {names}"
                )
