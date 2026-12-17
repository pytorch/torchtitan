# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-boilerplate training of unmodified HuggingFace Mistral-4-119B (2H 2026).

Architecture: 36 MLA + YaRN layers (hidden_size=4096, 32 heads) with 128 routed experts
(top-4) + 1 shared expert, vocab_size=131072.

Run on 16xH200 (or 8xH200 with automatic partial CPU offload):
    torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_mistral4_119b.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import torchtitan.distributed.execution_plan.unified_pool_bootstrap  # noqa: F401
from hf_models.configuration_mistral4 import Mistral4Config
from hf_models.modeling_mistral4 import Mistral4ForCausalLM
from torchtitan.distributed.execution_plan import auto_plan_and_compile


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)

    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Mistral4ForCausalLM(Mistral4Config())

    input_ids = torch.randint(0, 131072, (2, 512), device=device)
    targets = torch.randint(0, 131072, (2, 512), device=device)

    bridge = auto_plan_and_compile(
        model, input_ids[:1], num_microbatches=2, device=device
    )
    optimizer = bridge.build_optimizer(torch.optim.AdamW, lr=2e-5)

    for step in range(5):
        res = bridge.train_step(
            (input_ids, targets),
            num_microbatches=2,
            loss_fn=lambda logits, tgt: F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1)
            ),
            optimizer=optimizer,
            enable_cuda_graphs=False,
        )
        if rank == 0 and res.loss is not None:
            print(
                f"[Mistral-4-119B] step={step} winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
