# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Forward-only batch invariance: same logprobs as full batch invariance, and
gradients that repeat exactly."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_forward_only_keeps_logprobs_and_repeats_gradients(tmp_path: Path) -> None:
    """Trainer/generator parity needs the logprobs of full batch invariance, and the
    native GEMMs in the backward must not make a training run irreproducible."""
    root = Path(__file__).resolve().parents[4]
    results = []
    # Batch-invariant mode is process-wide and cannot be turned off again.
    for run, forward_only in enumerate((False, True, True)):
        output = tmp_path / f"{run}.pt"
        subprocess.run(
            [sys.executable, __file__, str(output), str(int(forward_only))],
            check=True,
            cwd=root,
            env={
                **os.environ,
                "PYTHONPATH": str(root),
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            },
        )
        results.append(torch.load(output, weights_only=True))
    full, first, second = results
    # The mode took effect: the backward left the batch-invariant kernel.
    assert first["num_batch_invariant_gemms"] < full["num_batch_invariant_gemms"]
    assert torch.equal(full["logprobs"], first["logprobs"])
    assert torch.equal(first["logprobs"], second["logprobs"])
    assert first["grads"]
    assert first["grads"].keys() == second["grads"].keys()
    for name, grad in first["grads"].items():
        assert torch.equal(grad, second["grads"][name]), name


def run_forward_backward(output: Path, forward_only: bool) -> None:
    import batch_invariant_ops.batch_invariant_ops as batch_invariant_kernels

    from torchtitan.components.loss import compute_logprobs
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.config.transform import LMHeadFP32OutputTransform
    from torchtitan.distributed.activation_remat import FullActivationRematConfig
    from torchtitan.distributed.batch_invariant import set_batch_invariance
    from torchtitan.models.qwen3 import build_model_config

    num_batch_invariant_gemms = 0
    matmul_persistent = batch_invariant_kernels.matmul_persistent

    def counted_matmul(*args, **kwargs):
        nonlocal num_batch_invariant_gemms
        num_batch_invariant_gemms += 1
        return matmul_persistent(*args, **kwargs)

    # The mm and addmm overrides look this name up on every call.
    batch_invariant_kernels.matmul_persistent = counted_matmul
    set_batch_invariance(True, forward_only=forward_only)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)

    config = build_model_config(
        "debugmodel", seq_len=512, parallelism=ParallelismConfig()
    )
    config = LMHeadFP32OutputTransform().transform(config)
    config.local_compile.regions = []
    with torch.device("cuda"):
        model = config.build()
        model.init_weights(buffer_device=None)
    for parameter in model.parameters():
        parameter.data = parameter.data.bfloat16()
    # Replays every block's forward in the backward.
    FullActivationRematConfig().apply(model)

    tokens = torch.randint(0, config.vocab_size, (1025,), device="cuda")
    positions = torch.arange(512, device="cuda").repeat(2)
    logits = model(
        tokens[:-1],
        attention_metadata=model._get_attention_metadata(positions),
        positions=positions,
    )
    logprobs = compute_logprobs(logits, tokens[1:], vocab_parallel_group=None)
    logprobs.mean().backward()
    torch.save(
        {
            "num_batch_invariant_gemms": num_batch_invariant_gemms,
            "logprobs": logprobs.detach().cpu(),
            "grads": {
                name: parameter.grad.cpu()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            },
        },
        output,
    )


if __name__ == "__main__":
    run_forward_backward(Path(sys.argv[1]), bool(int(sys.argv[2])))
