# Mixture-of-Transformers decoder

This experiment implements the homogeneous decoder in [RFC #6826](https://github.com/pytorch/torchtitan/issues/6826).
The [Mixture-of-Transformers paper](https://arxiv.org/abs/2411.04996) describes modality-specific
weights with shared attention. The clean and noisy image spans follow the
visibility rules used by [BAGEL](https://arxiv.org/abs/2505.14683).

```python
import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.mixture_of_transformers import SplitMode, build_model_config

config = build_model_config(
    parallelism=ParallelismConfig(), dim=32, hidden_dim=64, num_heads=4,
    num_layers=2, vocab_size=128, latent_dim=8, max_context_length=256,
)
model = config.build()
model.init_states()
causal, full, noise = SplitMode
logits, predictions = model(
    torch.tensor([10, -1, -1, 42, -1, -1, 13]),
    latents=torch.randn(7, 8),
    positions=torch.tensor([0, 1, 1, 2, 3, 3, 4]),
    modality_ids=torch.tensor([0, 1, 1, 0, 1, 1, 0]),
    doc_ids=torch.zeros(7, dtype=torch.long),
    split_ids=torch.tensor([0, 1, 1, 2, 3, 3, 4]),
    split_modes=torch.tensor([causal, full, full, causal, noise, noise, causal]),
)
```

## Packed inputs

Each row describes one token. Use valid modality IDs in `[0, num_modalities)`
on every row, including padding. ID 0 selects the text embedding. Higher IDs
share the continuous input and output adapters and use independent decoder
weights. Supply finite latent rows of the same width for all tokens. Text IDs
on continuous rows are ignored. The two outputs have shapes `[T, local_vocab]`
and `[T, latent_dim]`. Select text and noisy rows for their respective losses.

Give each document a unique ID in the pack. Each split occupies one contiguous
span with a single mode and a unique ID within its document. RoPE positions can
repeat within an image. Visibility depends on pack order, independent of RoPE.

| Query mode | Visible keys in the same document |
| --- | --- |
| CAUSAL | Earlier non-noisy tokens and the query itself |
| FULL | Earlier non-noisy tokens and every token in this clean span |
| NOISE | Earlier non-noisy tokens and every token in this noisy span |

In the example, token 13 sees the clean image and both earlier text tokens.
It cannot see either noisy token. Optional boolean `padding_mask=True` removes
a row from both queries and keys. Exclude padding from the loss as well.

## Execution and sharding

A single stable sort groups local rows for all layers. RMSNorm, QKV, output
projections and SwiGLU use the selected expert. Attention runs in pack order.
The bfloat16 accelerator path uses GroupedLinear. The CPU and fp32 fallback
computes all expert outputs and gathers one per row, so its work grows with
the modality count.

| Parallelism | Layout and limits |
| --- | --- |
| FSDP2 | If `dp_shard * cp > num_modalities`, split each `[E, out, in]` projection on dimension 1. Choose evenly divisible local row counts for balanced storage. |
| TP | Set `enable_sequence_parallel=False`. Split QKV, W1 and W3 by output rows and WO and W2 by input columns. TP must divide the head count, FFN width and vocabulary. |
| CP | Call `preprocess_inputs` with the global pack, using `input` and `labels`. The CP hook partitions queries and keeps global key visibility. Use a multiple of the CP degree times the query block size. |

Use the standard model `parallelize` entry point with the same parallelism
config used to build the model. Pipeline and expert parallelism are unsupported.
For unsharded training, `freeze_modality(i)` zeros the gradients of decoder
expert `i`, including its final norm. The adapters and text embedding and head
remain trainable. Use a fresh optimizer with zero weight decay to keep the
frozen rows unchanged.

## Validation

```sh
python -m pytest -q tests/unit_tests/cpu/test_mixture_of_transformers.py
# On CUDA
python -m pytest -q torchtitan/experiments/mixture_of_transformers/tests/test_cuda.py
```

The tests compare layer and decoder outputs and gradients against a per-expert
loop in fp32. They also check split visibility, routing under graph capture,
FSDP2 and TP local shards, and CP permutations. CPU runs use SDPA with the same
predicate as FlexAttention. The CUDA tests compare narrow heads with SDPA and
check bfloat16 norm gradients when many rows select one modality. This experiment
has no pretrained checkpoint mapping. Hugging Face checkpoint parity is unverified.
