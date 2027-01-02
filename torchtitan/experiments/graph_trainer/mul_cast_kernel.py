# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CUDA fast path for one FP32 multiply followed by BF16 rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mul_cast_kernel(X, S, Out, N, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    x = tl.load(X + i, valid, 0).to(tl.float32)
    s = tl.load(S + i // C, valid, 0).to(tl.float32)
    tl.store(Out + i, (x * s).to(tl.bfloat16), valid)


def launch(x, scale, divisor):
    y = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    _mul_cast_kernel[(triton.cdiv(x.numel(), 1024),)](
        x, scale, y, x.numel(), divisor, 1024, num_warps=4
    )
    return y
