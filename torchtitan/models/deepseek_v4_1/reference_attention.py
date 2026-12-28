# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Eager PyTorch block-diagonal attention for CPU comparisons of the ViT.

T: packed patches, H: heads, K: query/key width, V: value width.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from torchtitan.models.common.attention import InnerAttention


class ReferenceVarlenInnerAttention(InnerAttention):
    """Full attention within each ``cu_seq_q`` segment, with the SDPA math kernel."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()

    def forward(self, q_THK, k_THK, v_THV, *, attention_metadata):
        offsets = attention_metadata.cu_seq_q.tolist()
        outputs = []
        with sdpa_kernel(SDPBackend.MATH):
            for start, end in zip(offsets[:-1], offsets[1:], strict=True):
                q_1HTK, k_1HTK, v_1HTV = (
                    x[start:end].transpose(0, 1)[None] for x in (q_THK, k_THK, v_THV)
                )
                outputs.append(
                    F.scaled_dot_product_attention(q_1HTK, k_1HTK, v_1HTV)
                    .squeeze(0)
                    .transpose(0, 1)
                )
        return torch.cat(outputs)
