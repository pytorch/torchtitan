# DeepSeek V4

This folder contains the TorchTitan implementation of DeepSeek V4.

The model entry point is `torchtitan.models.deepseek_v4.build_model_config`. Debug
training configurations used by CI live in
`torchtitan_recipes.tests.models.deepseek_v4`:

- `deepseek_v4_debugmodel`
- `deepseek_v4_mtp_debugmodel`

The `deepseek_v4_flash` and `deepseek_v4_pro` architecture flavors remain
available through `build_model_config`; no unverified full training recipes are
shipped for them.

## Components

- `model.py`: decoder model and transformer block definitions.
- `attention.py`: DeepSeek V4 sparse attention variants, including sliding
  window attention, heavily compressed attention, and compressed sparse
  attention.
- `compressor.py`: KV compression and sparse-index selection helpers.
- `mhc.py`: multi-token/head-coupled branch mixing modules.
- `moe.py`: DeepSeek V4 MoE router and expert wrapper.
- `sharding.py`: declarative sharding config for TP, SP, EP, FSDP, DTensor, and
  `spmd_types`.
- `state_dict_adapter.py`: checkpoint key mapping for DeepSeek V4.

## LoRA

`LoRATransform()` includes the grouped output projection `wo_a`. To adapt
only that projection, use `LoRATransform(target_modules=["wo_a"], rank=8, alpha=16)`.

The groups share A and each group uses the rows of B corresponding to its
base weight. The adapter rank is independent of the model's `o_lora_rank`
(output width per group). Under TP, A is replicated and B is sharded by
output group with the base weight.

## Smoke Test

Run the DistMuon + AdamW debug model on 4 GPUs with FSDP4 and EP4:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NGPU=4 \
  MODULE=torchtitan_recipes.tests.models.deepseek_v4 CONFIG=deepseek_v4_debugmodel_fsdp4_ep4 \
  ./run_train.sh
```

## Status

The AdamW debug model has been smoke-tested with 4 GPUs using FSDP2, TP2, EP2,
and the `spmd_types` backend. CI trains it on 8 GPUs with FSDP2, TP2, EP2, and
Interleaved1F1B PP2. Pipeline parallelism requires a real process group and
does not support MTP layers. The optional MTP path is available through
`deepseek_v4_mtp_debugmodel`. Checkpoint compatibility and larger-scale
convergence validation should be completed before adding production recipes.
