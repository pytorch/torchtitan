# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Full-parameter training of unmodified HuggingFace DeepSeek-V3 (671.03B MLA + 256E MoE).

Demonstrates automatic topology-aware scaling of the published 671.03B-parameter DeepSeek-V3
architecture (61 layers, Multi-head Latent Attention, 256 routed experts + shared expert) with
zero parallelism configuration:
- On 16xH200 (2 nodes): automatically selects ``pipe_cpu_offload_pp16`` (~43 GiB/GPU HBM).
- On 32xH200 (4 nodes): automatically drops CPU offload for pure-GPU ``pipe4_fsdp8`` (~113 GiB/GPU).

Run on 2x8 H200:
    torchrun --nnodes=2 --nproc_per_node=8 examples/execution_plan/train_deepseek_v3_671b.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from hf_models.configuration_deepseek_v3 import DeepseekV3Config
from hf_models.modeling_deepseek_v3 import DeepseekV3ForCausalLM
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
        model = DeepseekV3ForCausalLM(DeepseekV3Config())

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
                f"[DeepSeek-V3-671B] step={step} "
                f"winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
