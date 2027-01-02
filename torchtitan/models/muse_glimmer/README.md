# Muse Glimmer

This is a Torchtitan implementation of Muse Glimmer.
It ports both the **text** decoder (`MuseGlimmerModel`) and the
**vision/multimodal** model (`MuseGlimmerMultimodalModel`, which owns a vision
encoder + adapter and runs them inside `forward`).

## Quick start

```bash
# 8 GPUs
NGPU=8 MODULE="torchtitan_recipes.tests.models.muse_glimmer" CONFIG="muse_glimmer_debugmodel" ./run_train.sh
```

The debug config uses the `c4_test` dataset, so make sure the test tokenizer
assets exist (`./tests/assets/tokenizer`).

## Model flavors

The verified text pretraining recipe lives in
[`torchtitan_recipes/models/muse_glimmer.py`](../../../torchtitan_recipes/models/muse_glimmer.py).
Debug configurations live under `torchtitan_recipes.tests`; model flavors are
built in [`__init__.py`](./__init__.py).

| flavor | dim | layers | heads (Q/KV) | head_dim | vocab | vision |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `debugmodel` | 256 | 8 | 4 / 2 | 64 | 2048 | No |
| `30B` | 6656 | 52 | 32 / 2 | 128 | 202048 | No |
| `debugmodel_mm` | 256 | 8 | 4 / 2 | 64 | 2048 | Yes |
| `30B_mm` | 6656 | 52 | 32 / 2 | 128 | 202048 | Yes |

## Architecture highlights

- **Gain-centered RMSNorm** (`RMSGainCenterNorm`): effective scale is
  `weight + gain_center`, `weight` initialized to 0.
- **Scaleless RMSNorm** for QK-norm and the token-embedding norm.
- **GQA attention** with QK-norm before RoPE, a tuned query scale, and a sigmoid
  output gate applied before `wo`.
- **iRoPE**: RoPE skipped on NoPE layers (`every_n_layers_nope = 4`), complex
  RoPE backend with `theta = 500_000`.
- **Per-layer sliding-window vs global attention** from a cyclic pattern.
  The default `attn_backend` is `varlen`, which uses
  `SlidingWindowVarlenInnerAttention`. `flex` uses
  `SlidingWindowFlexInnerAttention`.
- **Post-norm residuals** and a SwiGLU FFN.
- **`SoftCappedLinear` lm_head** applying the output multiplier + tanh soft-cap
  inside the head (so it stays correct under `ChunkedLossWrapper`).

## Multimodal (vision)

The `*_mm` flavors build `MuseGlimmerMultimodalModel`, which owns a vision encoder + adapter
([shared Spark implementation](../muse_spark/vision_encoder.py)) and runs them inside `forward`,
building packed vision features and gathering them into token embeddings using
bank indices prepared before token sharding. Multimodal fusion is TP-replicated;
the first decoder layer restores the standard decoder layout (sequence-parallel
when enabled).

Vision positions: `xy` (`legacy_spark`), as in the released 1.0 checkpoint.
Muse Glimmer 1.5 uses raster (ij) order.

## Parallelism support

Parallelism is applied by [`model.py`](./model.py) through the shared model
lifecycle (FSDP, HSDP, TP, SP, CP, `torch.compile`, and PP). Sharding for Muse
Glimmer-specific modules is defined in [`sharding.py`](./sharding.py). The multimodal path supports CP,
TP+CP+SP, and TP+CP+PP+SP while keeping vision computation replicated across
CP.
