# Inkling 2

## Architecture

[Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) is a
text-only MoE decoder. Five sliding-window attention layers alternate with one global layer.
They use learned relative position bias and short convolutions instead of RoPE.
Block Attention Residuals mix snapshots from six-layer blocks. Attention runs
on FlexAttention: the relative bias is gathered inside the kernel, and the kernel's
log-sum-exp sets the weight of the per-query sink.

| Flavor | Text parameters | Stored layers | Hidden size | Routed experts (selected per token) |
| --- | ---: | ---: | ---: | ---: |
| `2-small` | 593.7B | 48 | 4,608 | 384 (8) |

## Supported Parallelisms

| Feature | Status |
| --- | --- |
| FSDP2 | Verified on a debug model, 2 GPUs |
| Expert parallelism (all-to-all) | Verified on a debug model with FSDP2 + EP2, 2 GPUs |
| TP / SP, CP, PP | Not supported (`ValueError`) |

## Numerical Parity

Reference: HF eager (Transformers 5.25.0). In FP32, with the expert GEMMs also
in FP32, the debug decoder matches HF to FP32 rounding. In BF16 on GB200, with the first 16 tokens of a
[C4 document](../../../tests/assets/c4_test/data.json):

| Checkpoint | Logit rel-L2 | CE (native / HF) | Worst selected grad rel-L2 | Top-1 |
| --- | ---: | ---: | ---: | ---: |
| Small slice (layer 0, all experts) | 0.42% | 17.8601 / 17.8557 | 2.68% | 16/16 |

Most of the difference comes from Flex's BF16 softmax rounding (unnormalized
exponentials rounded before the value matmul, sink applied afterwards); the block
mix also sums snapshots in a different order than HF. CI's Transformers predates
Inkling 2, so the HF checks run offline:
`python -m scripts.checkpoint_conversion.numerical_tests_inkling2 --device cuda`
checks the debug decoder's logits and all parameter gradients, each attention
type on packed documents, and HF checkpoint import, export and conversion.

## Attention Memory

Compiled Flex stores no dense `[T, T]` scores; BlockMask index tables are O((T/128)^2),
about 1.25 MiB per mask at 32K. The BF16 relative-bias table
`[T, H, min(T, 1024)]` is rebuilt in backward from its rank-16 factors rather
than saved.

The training recipe lists the attention core, `attention.inner_attention`, in
`recompute_regions`, so backward reruns FlexAttention and the sink scaling
rather than retaining what they save for backward (e.g. the attention output
and log-sum-exp) in every layer.

## Fine-tuning from HF weights

Convert the published NVFP4/MXFP8 weights once with `transformers==5.25.0`, then
pass the output directory as both `hf_assets_path` and `initial_load_path` to
`build_training_config("2-small", ...)` in
[torchtitan_recipes/inkling2.py](../../../torchtitan_recipes/inkling2.py):

```bash
python scripts/checkpoint_conversion/convert_inkling2_checkpoint.py /data/Inkling-2-Small /data/inkling-small-text
```

The debug model trains on the bundled C4 fixture:
`MODULE=torchtitan_recipes.tests.models.inkling2 CONFIG=inkling2_small_debug NGPU=2 ./run_train.sh`.

HF import and export support unsharded or expert-axis-sharded weights, not
feature-sharded W13; for larger grids, import on a supported grid and reshard
from native DCP. BF16 export rounds the FP32 router correction bias;
`export_dtype="float32"` keeps it exact.
