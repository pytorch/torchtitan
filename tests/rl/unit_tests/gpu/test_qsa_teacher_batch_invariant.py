# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qsa_teacher_real_batch_invariant_bitwise():
    """Run real set_batch_invariance(True) in an isolated subprocess."""
    pytest.importorskip("batch_invariant_ops")
    pytest.importorskip("vllm")

    repo_root = Path(__file__).resolve().parents[4]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    script = """
import torch
from torchtitan.distributed.batch_invariant import set_batch_invariance
from torchtitan.models.qwen3_8_flash_next.attention import QSAInnerAttention

set_batch_invariance(True)
torch.manual_seed(0)
inner = QSAInnerAttention.Config(compress_ratio=4).build()
num_tokens, num_heads, num_kv_heads, head_dim = 529, 8, 2, 64
num_blocks = 4
num_selected = num_blocks * inner.compress_ratio
scale = head_dim ** -0.5

q = torch.randn(num_tokens, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
k = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
sel = torch.randint(0, num_tokens, (num_tokens, num_selected), device="cuda", dtype=torch.int64)
sel[:, -3:] = -1
sel[::5] = -1

full = inner._teacher(q, k, sel, num_blocks, scale=scale)
sub = inner._teacher(q[:17], k, sel[:17], num_blocks, scale=scale)
torch.testing.assert_close(sub, full[:17], atol=0, rtol=0)
"""
    subprocess.run([sys.executable, "-c", script], cwd=repo_root, env=env, check=True)
