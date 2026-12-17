# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from torchtitan.config import DebugConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.utils import set_determinism
from torchtitan.models.common.attention import create_varlen_metadata_for_document
from torchtitan.models.inkling2 import attention
from torchtitan.models.inkling2.attention import short_convolution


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
    cu_seqlens = create_varlen_metadata_for_document(positions).cu_seq_q
    result = short_convolution(x, weight, positions, cu_seqlens=cu_seqlens)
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
