# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-boilerplate 30B MoE training of unmodified HuggingFace Qwen3-MoE-30B-A3B (128 experts).

Run on 8xH200:
    torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_qwen3_moe_30b_a3b.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from hf_models.configuration_qwen3_moe import Qwen3MoeConfig
from hf_models.modeling_qwen3_moe import Qwen3MoeForCausalLM
from torchtitan.distributed.execution_plan import auto_plan_and_compile, install_global_unified_pool


def main() -> None:
    install_global_unified_pool()
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)

    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(
            Qwen3MoeConfig(
                num_hidden_layers=48,
                hidden_size=2048,
                intermediate_size=6144,
                moe_intermediate_size=768,
                num_attention_heads=32,
                num_key_value_heads=4,
                num_experts=128,
                num_experts_per_tok=8,
                vocab_size=151936,
            )
        )

    input_ids = torch.randint(0, 151936, (2, 512), device=device)
    targets = torch.randint(0, 151936, (2, 512), device=device)

    bridge = auto_plan_and_compile(
        model, input_ids[:1], num_microbatches=2, device=device
    )
    optimizer = bridge.build_optimizer(torch.optim.AdamW, lr=1e-4)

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
                f"[Qwen3-MoE-30B-A3B] step={step} winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
