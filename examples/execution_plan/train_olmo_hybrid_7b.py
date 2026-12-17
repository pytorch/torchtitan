# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-boilerplate training of unmodified HuggingFace OLMo-Hybrid-7B (2H 2026).

Architecture: 32 hybrid dense layers (24 Gated DeltaNet linear attention + 8 full
attention layers, hidden_size=3840, 30 heads, vocab_size=100352).

Run on 8xH200:
    torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_olmo_hybrid_7b.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import torchtitan.distributed.execution_plan.unified_pool_bootstrap  # noqa: F401
from hf_models.configuration_olmo_hybrid import OlmoHybridConfig
from hf_models.modeling_olmo_hybrid import OlmoHybridForCausalLM
from torchtitan.distributed.execution_plan import auto_plan_and_compile


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)

    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = OlmoHybridForCausalLM(OlmoHybridConfig())

    input_ids = torch.randint(0, 100352, (16, 2048), device=device)
    targets = torch.randint(0, 100352, (16, 2048), device=device)

    bridge = auto_plan_and_compile(
        model, input_ids[:2], num_microbatches=8, device=device
    )
    optimizer = bridge.build_optimizer(torch.optim.AdamW, lr=1e-4)

    for step in range(5):
        res = bridge.train_step(
            (input_ids, targets),
            num_microbatches=8,
            loss_fn=lambda logits, tgt: F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1)
            ),
            optimizer=optimizer,
            enable_cuda_graphs=False,
        )
        if rank == 0 and res.loss is not None:
            print(
                f"[OLMo-Hybrid-7B] step={step} winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
