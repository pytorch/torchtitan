# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-boilerplate training of unmodified HuggingFace Qwen4-35B-A3B (Dec 2026).

Architecture: 40 hybrid layers (30 Gated DeltaNet linear attention + 10 QSA indexed
sparse attention), 4-stream hyper-connections (mHC), and 256 routed experts (top-8).

Run on 8xH200 or 16xH200:
    torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_qwen4_35b_a3b.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import torchtitan.distributed.execution_plan.unified_pool_bootstrap  # noqa: F401
from hf_models.configuration_qwen4_exp import Qwen4ExpTextConfig
from hf_models.modeling_qwen4_exp import Qwen4ExpForCausalLM
from torchtitan.distributed.execution_plan import auto_plan_and_compile


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)

    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(
            Qwen4ExpTextConfig(
                num_hidden_layers=40,
                hidden_size=2048,
                moe_intermediate_size=512,
                num_attention_heads=16,
                num_key_value_heads=2,
                head_dim=256,
                num_experts=256,
                num_experts_per_tok=8,
                rope_parameters={
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                    "partial_rotary_factor": 0.25,
                },
                indexer_head_dim=128,
                indexer_kv_heads=1,
                indexer_n_heads=16,
                indexer_budget=2048,
                indexer_compress_ratio=4,
            )
        )

    input_ids = torch.randint(0, 248320, (4, 1024), device=device)
    targets = torch.randint(0, 248320, (4, 1024), device=device)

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
                f"[Qwen4-35B-A3B] step={step} winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
