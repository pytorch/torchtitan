# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Full-parameter training of unmodified HuggingFace Qwen3-235B-A22B (231.74B MoE) on 8xH200+.

Run on 8xH200 (single node, pure GPU HBM FSDP2 ZeRO-3):
    torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_qwen3_235b_a22b.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from hf_models.configuration_qwen3_moe import Qwen3MoeConfig
from hf_models.modeling_qwen3_moe import Qwen3MoeForCausalLM
from torchtitan.distributed.execution_plan import OptimizerSpec, auto_plan_and_compile, install_global_unified_pool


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
                num_hidden_layers=94,
                hidden_size=4096,
                intermediate_size=12288,
                moe_intermediate_size=1536,
                num_attention_heads=64,
                num_key_value_heads=4,
                num_experts=128,
                num_experts_per_tok=8,
                vocab_size=151936,
            )
        )

    vocab = int(model.config.vocab_size)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    targets = torch.randint(0, vocab, (1, 128), device=device)

    bridge = auto_plan_and_compile(
        model,
        input_ids,
        num_microbatches=1,
        device=device,
        optimizer_spec=OptimizerSpec(kind="SGD", bytes_per_param=0),
    )
    optimizer = bridge.build_optimizer(torch.optim.SGD, lr=1e-4)

    for step in range(3):
        res = bridge.train_step(
            (input_ids, targets),
            num_microbatches=1,
            loss_fn=lambda logits, tgt: F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1)
            ),
            optimizer=optimizer,
            enable_cuda_graphs=False,
        )
        if rank == 0 and res.loss is not None:
            print(
                f"[Qwen3-235B-A22B] step={step} "
                f"winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
