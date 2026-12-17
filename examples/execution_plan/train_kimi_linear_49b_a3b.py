# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-boilerplate training of unmodified HuggingFace Kimi-Linear-49B-A3B (2H 2026).

Architecture: 27 hybrid layers (21 Kimi Delta Attention linear layers + 6 MLA full
attention layers), 256 routed experts (top-8) + 1 shared expert, vocab_size=163840.

Run on 8xH200 or 16xH200:
    torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_kimi_linear_49b_a3b.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import torchtitan.distributed.execution_plan.unified_pool_bootstrap  # noqa: F401
from hf_models.configuration_kimi_linear import KimiLinearConfig
from hf_models.modeling_kimi_linear import KimiLinearForCausalLM
from torchtitan.distributed.execution_plan import auto_plan_and_compile


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)

    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = KimiLinearForCausalLM(KimiLinearConfig())

    input_ids = torch.randint(0, 163840, (4, 1024), device=device)
    targets = torch.randint(0, 163840, (4, 1024), device=device)

    bridge = auto_plan_and_compile(
        model, input_ids[:1], num_microbatches=4, device=device
    )
    optimizer = bridge.build_optimizer(torch.optim.AdamW, lr=1e-4)

    for step in range(5):
        res = bridge.train_step(
            (input_ids, targets),
            num_microbatches=4,
            loss_fn=lambda logits, tgt: F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1)
            ),
            optimizer=optimizer,
            enable_cuda_graphs=False,
        )
        if rank == 0 and res.loss is not None:
            print(
                f"[Kimi-Linear-49B-A3B] step={step} winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
