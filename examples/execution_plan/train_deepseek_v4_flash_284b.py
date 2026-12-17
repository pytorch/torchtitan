# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Extreme small-cluster full-parameter training of unmodified HuggingFace DeepSeek-V4-Flash (284.33B).

Demonstrates full-parameter training of the published 284.33B-parameter DeepSeek-V4-Flash
architecture (43 layers, 256 routed experts, top-6, mHC Sinkhorn-Knopp Hyper-Connections,
CSA/HCA compressed sparse attention, Hash-MoE + MoE) on a single 8xH200 node by combining
zero-memory meta-device capture, layer-wise single-block probing, and automatic pipeline +
CPU state offload + full activation checkpointing.

Run on 8xH200:
    torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_deepseek_v4_flash_284b.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import torchtitan.distributed.execution_plan.unified_pool_bootstrap  # noqa: F401
from hf_models.configuration_deepseek_v4 import DeepseekV4Config
from hf_models.modeling_deepseek_v4 import DeepseekV4ForCausalLM
from torchtitan.distributed.execution_plan import OptimizerSpec, auto_plan_and_compile


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)

    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = DeepseekV4ForCausalLM(DeepseekV4Config())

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
                f"[DeepSeek-V4-Flash-284B] step={step} "
                f"winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
