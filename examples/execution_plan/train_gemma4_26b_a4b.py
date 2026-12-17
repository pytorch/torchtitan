# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-boilerplate training of unmodified HuggingFace Gemma-4-26B-A4B MoE (2H 2026).

Architecture: 30 hybrid sliding/full attention layers, 128 routed experts (top-8),
cross-layer KV-sharing across the final 6 layers (side-channel mapping), and weight-tied
`embed_tokens` / `lm_head` (262,144 vocabulary).

Run on 8xH200:
    torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_gemma4_26b_a4b.py
"""

import os

import torchtitan.distributed.execution_plan.unified_pool_bootstrap  # noqa: F401
import torch
import torch.distributed as dist
import torch.nn.functional as F

from hf_models.configuration_gemma4 import Gemma4TextConfig
from hf_models.modeling_gemma4 import Gemma4ForCausalLM
from torchtitan.distributed.execution_plan import auto_plan_and_compile


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)
    torch.set_default_dtype(torch.bfloat16)

    layer_types = [
        "full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(30)
    ]
    cfg = Gemma4TextConfig(
        vocab_size=262144,
        vocab_size_per_layer_input=262144,
        hidden_size=2816,
        hidden_size_per_layer_input=0,
        intermediate_size=2112,
        num_hidden_layers=30,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=256,
        global_head_dim=512,
        num_global_key_value_heads=2,
        num_kv_shared_layers=6,
        layer_types=layer_types,
        sliding_window=1024,
        tie_word_embeddings=True,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
        use_cache=False,
    )
    with torch.device("meta"):
        model = Gemma4ForCausalLM(cfg)

    input_ids = torch.randint(0, 262144, (16, 1024), device=device)
    targets = torch.randint(0, 262144, (16, 1024), device=device)

    bridge = auto_plan_and_compile(model, input_ids[:2], num_microbatches=8, device=device)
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
                f"[Gemma-4-26B-A4B] step={step} winner={bridge.planned.search_summary.get('seed_name')} "
                f"loss={res.loss.item():.4f} step_ms={res.step_time_us / 1e3:.1f}",
                flush=True,
            )

    bridge.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
