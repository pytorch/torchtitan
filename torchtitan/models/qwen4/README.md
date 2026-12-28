# Qwen4-MoE

This is a lightweight version-specific package for Qwen4-MoE (`qwen4_moe`)
checkpoints. The model architecture, modules, state dict adapter, PLE and
optimizer policy remain in [Qwen3.8-Flash-Next](../qwen3_8_flash_next/README.md);
this directory owns only the Qwen4 flavors and documentation.

## Prerequisites

Same as Qwen3.8-Flash-Next.

## Model Variants

| Variant | Decoder width | Layers | QSA heads / KV heads | Experts / top-k | Vision |
| --- | ---: | ---: | --- | --- | --- |
| `35B-A3B` | 2,048 | 40 | 16 / 2 | 256 / 8 | no |
| `35B-A3B_mm` | 2,048 | 40 | 16 / 2 | 256 / 8 | yes |

`35B-A3B` is the text-only decoder and `35B-A3B_mm` is the released
multimodal model: the plain name is the text variant and `_mm` adds the vision
encoder, following the Qwen3.5 and Kimi K3.1 flavor naming. Relative to
`125B-A6B`, width is 2,560 -> 2,048 (not half) and the expert count is halved
(512 -> 256). Layers are 48 -> 40, top-k is 10 -> 8, GDN value heads are
48 -> 32, QSA heads are 24 -> 16, and the hyper-connection rank is 320 -> 256.
The PLE hash tables use `ple_vocab_base` 10,000,000 (125B uses 20,000,000)
and 16 heads (`heads_per_ngram * 2`). Those sizes sum to 160,003,086 and pad
to a multiple of `ple_table_divisible_by` 512 (125B uses 128), which is
160,003,584 rows. The embedding dim is 2,048 // 16 = 128, so the table is
20,480,458,752 parameters, about 20.5B. It raises the positional limit
to 1,048,576 tokens. The 248,320-entry vocabulary is unchanged. The released
checkpoint is about 57B BF16 parameters, including the ~20B PLE table and one
MTP draft layer that this model does not build.

## Recipes

| Recipe | GPUs | Parallelism | Tokens per step | Tokens/s per GPU | TFLOP/s per GPU | MFU | Peak memory |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [`qwen4_35b_a3b`](../../../torchtitan_recipes/models/qwen4.py) | 4 GB300 (1 host) | FSDP4 + EP4, Dist-MoE | 512K (4 x 32K per GPU) | 17,978 | 368.8 | 14.8% | 259 GiB |

The recipe loads the released HF checkpoint and trains the decoder on C4, with
PLE rows sharded over the same 4 ranks and one accelerator graph for
forward/backward.

## Numerical Parity

The modules are Flash-Next's, whose HF parity is checked there. On the released
weights, the full 35B-A3B text decoder's next-token loss on 4,096 C4 tokens is
2.3241 in torchtitan vs. 2.3264 in HF FP32.

## Supported Parallelisms

Parallelism support is inherited from Qwen3.8-Flash-Next; the features listed
here are the same as in
[`torchtitan/models/qwen3_8_flash_next/README.md`](../qwen3_8_flash_next/README.md).

| Feature | Notes |
| --- | --- |
| FSDP | Per-layer backbone sharding; persistent row ownership for PLE |
| EP | Existing routed-expert placements; the recipe runs EP4, 64 experts per rank, with Dist-MoE |
| TP / SP | Inherited from Flash-Next; degree must divide the 2 QSA KV heads; not run at 35B-A3B |
