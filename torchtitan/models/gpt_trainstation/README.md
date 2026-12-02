# GptTrainstation

A muP GQA decoder. It has no released checkpoint and no state-dict adapter.

The `debugmodel` flavor exists for test coverage. It uses GQA (CosSin RoPE, QK
norm) in every layer and mixes every shared FFN type, repeating a four-layer
pattern so every stage of a 2-stage pipeline split sees each type:

| layer % 4 | FFN |
|---|---|
| 0 | dense MLP |
| 1 | MoE, softmax router, routed experts only |
| 2 | MoE, sigmoid router, shared experts, aux loss |
| 3 | dense MLP |

The `130m` flavor is a dense 24-layer model for real training runs: dim 640,
10 query / 5 KV heads of dim 64, SwiGLU hidden 2176, and a 128,256-token vocab
for the `trainstation-project/deepseek-v4-d1-tokenizer-digit-split` tokenizer.
It has 129.8M non-embedding parameters plus 82.1M in the embedding, which is
tied to the LM head (211.9M total). It follows lm-engine's muP recipe.

The `2b` flavor is a dense 32-layer model with the same tokenizer: dim 2560,
20 query / 5 KV heads of dim 128, SwiGLU hidden 6912. It has 2.22B
non-embedding parameters plus a 328.3M tied embedding (2.55B total). It uses
standard parametrization (no muP): normal init with std 0.02 and plain AdamW.
Its attention runs FlashAttention 4 (FlexAttention's FLASH backend), which needs
a Hopper or Blackwell GPU and `pip install --pre flash-attn-4`.

Launch either with the data passed on the command line (`CONFIG` defaults to
`gpt_trainstation_130m`; set `CONFIG=gpt_trainstation_2b` for the 2b run):

```bash
DATA_PATHS=/data/shard_00000,/data/shard_00001 DATA_WEIGHTS="0.6 0.4" \
  scripts/gpt_trainstation/pretrain.sh --training.steps 5000
```

The script downloads the tokenizer if needed, puts `ninja` on `PATH`, and calls
`run_train.sh` (`NGPU`, default 8). Without it, pass
`--dataloader.data_paths a,b` and optionally `--dataloader.data_weights 0.6 0.4`
yourself.

Sharding and parallelize both reuse Qwen3's.

`gpt_trainstation_debugmodel_megatron` trains the debug model on Megatron
`.bin`/`.idx` data through `MegatronDataLoader`, configured like lm-engine's
`MegatronDataset` (`data_paths`, optional `data_weights`, `split`,
`data_cache_path`). Its default data is a small tokenized C4 sample in
`tests/assets/c4_test_megatron`; make your own with
`scripts/data/megatron_preprocess.py`. The loader compiles C++ helpers on first
use, which needs `ninja` on `PATH`.

Integration tests live in `tests/integration_tests/models.py` (`gpt_trainstation_*`)
and cover FSDP, TP+SP, CP (KV all-gather, ptrr load balancing), PP
(1F1B, Interleaved1F1B), EP, compile, selective AC, varlen attention, SPMD type
checking, and DistMuon (`config_registry.dist_muon_optimizer`).
