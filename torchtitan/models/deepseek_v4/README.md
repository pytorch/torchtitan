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
- `cp_attention.py`: context-parallel variants of the three attentions.
- `compressor.py`: KV compression and sparse-index selection helpers.
- `mhc.py`: multi-token/head-coupled branch mixing modules.
- `moe.py`: DeepSeek V4 MoE router and expert wrapper.
- `sharding.py`: declarative sharding config for TP, SP, EP, FSDP, DTensor, and
  `spmd_types`.
- `state_dict_adapter.py`: checkpoint key mapping for DeepSeek V4.

## Smoke Test

Run the DistMuon + AdamW debug model on 4 GPUs with FSDP4 and EP4:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NGPU=4 \
  MODULE=torchtitan_recipes.tests.models.deepseek_v4 CONFIG=deepseek_v4_debugmodel_fsdp4_ep4 \
  ./run_train.sh
```

## Context Parallelism

Map each sparse attention to its context-parallel variant:

```python
ContextParallelTransform(
    inner_attention_map={
        SlidingWindowAttention: ContextParallelSlidingWindowAttention,
        HeavilyCompressedAttention: ContextParallelHeavilyCompressedAttention,
        CompressedSparseAttention: ContextParallelCompressedSparseAttention,
    }
)
```

Queries stay on their rank. Each attention layer all-gathers the hidden states.
Every rank compresses the whole sequence, so the compressed keys do not shrink with
the CP degree; uncompressed keys cover only the rank's sliding windows. Shards are contiguous: `context_parallel_load_balancer` is ignored
with a warning, as for every decoder without a full attention.

## Status

The AdamW debug model has been smoke-tested with 4 GPUs using FSDP2, TP2, EP2,
and the `spmd_types` backend. CI trains it on 8 GPUs with FSDP2, TP2, EP2, and
Interleaved1F1B PP2. Pipeline parallelism requires a real process group and
does not support MTP layers. Context parallelism is tested on CPU only. The
optional MTP path is available through `deepseek_v4_mtp_debugmodel`. Checkpoint
compatibility and larger-scale convergence validation should be completed
before adding production recipes.
