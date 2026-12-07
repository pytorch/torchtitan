# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verify batch-invariant @local_compile regions in an isolated subprocess.

Runs `set_batch_invariance(True)` in a subprocess so global ATen overrides,
NCCL env vars, and cuDNN flags cannot leak into or collide with peer tests.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types
import unittest
from pathlib import Path

import pytest
import torch


def _assert_region_batch_invariant(
    region: str,
    region_fn,
    uncompiled_fn,
    inputs_big: list[torch.Tensor],
    small_tokens: int = 16,
) -> None:
    """Assert `region_fn` gives the same bits for the first `small_tokens` rows in every graph:
    (a) dynamic T: T=2048 vs T=16, forward and backward,
    (b) static T: T=2048 vs T=16, forward,
    (c) grad vs no_grad, and dynamic vs static.
    """
    from torchtitan.distributed.local_compile import LocalCompileConfig

    torch._dynamo.reset()
    LocalCompileConfig(regions=[region]).apply()

    # Warm up two distinct token counts so automatic dynamic shapes compile a
    # genuine dynamic-T graph before running T=2048 and T=16.
    with torch.no_grad():
        region_fn(*[tensor[:128].detach().clone() for tensor in inputs_big])
        region_fn(*[tensor[:512].detach().clone() for tensor in inputs_big])
        out_nograd_big = region_fn(*[tensor.detach().clone() for tensor in inputs_big])

    big_grad = [tensor.detach().clone().requires_grad_(True) for tensor in inputs_big]
    small_grad = [
        tensor[:small_tokens].detach().clone().requires_grad_(True)
        for tensor in inputs_big
    ]

    out_big = region_fn(*big_grad)
    out_small = region_fn(*small_grad)

    torch.testing.assert_close(
        out_big[:small_tokens],
        out_small,
        atol=0,
        rtol=0,
        msg=f"{region}: dynamic T forward",
    )
    torch.testing.assert_close(
        out_big[:small_tokens].detach(),
        out_nograd_big[:small_tokens],
        atol=0,
        rtol=0,
        msg=f"{region}: grad vs no_grad",
    )

    grad_out = torch.zeros_like(out_big)
    grad_out[:small_tokens] = torch.randn_like(out_small)
    grads_big = torch.autograd.grad(out_big, big_grad, grad_out)
    grads_small = torch.autograd.grad(out_small, small_grad, grad_out[:small_tokens])

    for grad_big, grad_small in zip(grads_big, grads_small, strict=True):
        torch.testing.assert_close(
            grad_big[:small_tokens],
            grad_small,
            atol=0,
            rtol=0,
            msg=f"{region}: dynamic T backward",
        )

    # Static T, as vLLM's CUDA graphs compile it: one graph per T, from the undecorated function.
    inputs_small = [tensor[:small_tokens].detach().clone() for tensor in inputs_big]
    torch._dynamo.reset()
    compiled_small = torch.compile(uncompiled_fn, fullgraph=True, dynamic=False)
    with torch.no_grad():
        out_stat_small = compiled_small(*inputs_small)

    torch._dynamo.reset()
    compiled_big = torch.compile(uncompiled_fn, fullgraph=True, dynamic=False)
    with torch.no_grad():
        out_stat_big = compiled_big(*inputs_big)

    torch.testing.assert_close(
        out_stat_big[:small_tokens],
        out_stat_small,
        atol=0,
        rtol=0,
        msg=f"{region}: static T forward",
    )
    torch.testing.assert_close(
        out_big[:small_tokens].detach(),
        out_stat_small,
        atol=0,
        rtol=0,
        msg=f"{region}: dynamic grad vs static no_grad",
    )
    LocalCompileConfig().apply()


def _run_worker() -> None:
    import torchtitan.models.kimi_k3.model  # noqa: F401
    from torchtitan.distributed.batch_invariant import set_batch_invariance
    from torchtitan.distributed.local_compile import LocalCompileConfig
    from torchtitan.models.common.activation import SiLU
    from torchtitan.models.common.norm import GatedRMSNorm
    from torchtitan.models.muse_spark.model import (
        MuseSparkAttention,
        MuseSparkRMSNorm,
        MuseSparkRMSNormWithInputScale,
    )
    from torchtitan.models.qwen3_5.model import OffsetRMSNorm
    from torchtitan.models.qwen3_8_flash_next.norm import (
        GroupedOffsetRMSNorm,
        InputDtypeGatedRMSNorm,
    )

    set_batch_invariance(True)

    # attention_residual is marked batch_invariant=False and must be rejected.
    with pytest.raises(ValueError, match="attention_residual"):
        LocalCompileConfig(regions=["attention_residual"]).apply()
    LocalCompileConfig().apply()

    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    big_tokens = 2048

    # bf16 weights, as batch-invariant RL runs; GatedRMSNorm keeps an fp32 weight, as in Qwen3.5.
    modules = [
        (
            "offset_rmsnorm",
            OffsetRMSNorm(OffsetRMSNorm.Config(dim=4096)).to(device, dtype=dtype),
            [torch.randn(big_tokens, 4096, device=device, dtype=dtype)],
        ),
        (
            "offset_rmsnorm",
            OffsetRMSNorm(OffsetRMSNorm.Config(dim=5120)).to(device, dtype=dtype),
            [torch.randn(big_tokens, 5120, device=device, dtype=dtype)],
        ),
        (
            "offset_rmsnorm",
            GroupedOffsetRMSNorm(
                GroupedOffsetRMSNorm.Config(dim=4 * 2560, group_size=2560)
            ).to(device, dtype=dtype),
            [torch.randn(big_tokens, 4 * 2560, device=device, dtype=dtype)],
        ),
        (
            "gated_rmsnorm",
            GatedRMSNorm(
                GatedRMSNorm.Config(dim=128, eps=1e-6, activation_fn=SiLU.Config())
            ).to(device),
            [
                torch.randn(big_tokens, 16, 128, device=device, dtype=dtype),
                torch.randn(big_tokens, 16, 128, device=device, dtype=dtype),
            ],
        ),
        (
            "gated_rmsnorm",
            InputDtypeGatedRMSNorm(
                InputDtypeGatedRMSNorm.Config(
                    dim=128, eps=1e-6, activation_fn=SiLU.Config()
                )
            ).to(device, dtype=dtype),
            [
                torch.randn(big_tokens, 16, 128, device=device, dtype=dtype),
                torch.randn(big_tokens, 16, 128, device=device, dtype=dtype),
            ],
        ),
        (
            "muse_spark_rmsnorm",
            MuseSparkRMSNorm(MuseSparkRMSNorm.Config(normalized_shape=8192)).to(
                device, dtype=dtype
            ),
            [torch.randn(big_tokens, 8192, device=device, dtype=dtype)],
        ),
        (
            "muse_spark_input_scaled_rmsnorm",
            MuseSparkRMSNormWithInputScale(
                MuseSparkRMSNormWithInputScale.Config(normalized_shape=8192)
            ).to(device, dtype=dtype),
            [torch.randn(big_tokens, 8192, device=device, dtype=dtype)],
        ),
    ]

    for region, module, inputs_big in modules:
        torch.nn.init.normal_(module.weight, mean=1.0, std=0.1)
        _assert_region_batch_invariant(
            region,
            module,
            lambda *args, target_module=module: target_module.forward.__wrapped__(
                target_module, *args
            ),
            inputs_big,
        )

    attn_stub = types.SimpleNamespace(
        output_norm=torch.nn.RMSNorm(64, elementwise_affine=False).to(device)
    )
    attn_fn = MuseSparkAttention._flatten_attention_output
    _assert_region_batch_invariant(
        "muse_spark_attention_output",
        lambda out_tnh, gate_to: attn_fn(attn_stub, out_tnh, gate_to),
        lambda out_tnh, gate_to: attn_fn.__wrapped__(attn_stub, out_tnh, gate_to),
        [
            torch.randn(big_tokens, 128, 64, device=device, dtype=dtype),
            torch.randn(big_tokens, 128 * 64, device=device, dtype=dtype),
        ],
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestLocalCompileBatchInvariance(unittest.TestCase):
    def test_norm_and_attention_output_regions_are_batch_invariant(self) -> None:
        repo_root = Path(__file__).resolve().parents[4]

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}"
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

        completed = subprocess.run(
            [sys.executable, __file__, "--worker"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        if completed.returncode != 0:
            self.fail(
                f"Batch-invariant local_compile worker failed (rc={completed.returncode}):\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _run_worker()
    else:
        unittest.main()
