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
encoder, following the Qwen3.5 and Kimi K3.1 flavor naming. Relative to `125B-A6B` it halves the width and the expert count
(2,560 -> 2,048, 48 -> 40 layers, 512 -> 256 experts top-8, 48 -> 32 GDN value
heads, 24 -> 16 QSA heads, hyper-connection rank 320 -> 256), uses a 10M-base
PLE table padded to 512 rows (from 20M / 128), and raises the positional limit
to 1,048,576 tokens. The 248,320-entry vocabulary is unchanged. The released
checkpoint is about 57B BF16 parameters, including the ~20B PLE table and one
MTP draft layer that this model does not build.

## Recipes

| Recipe | GPUs | Parallelism | Tokens per step | Tokens/s per GPU | TFLOP/s per GPU | MFU | Peak memory |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [`qwen4_35b_a3b`](../../../torchtitan_recipes/models/qwen4.py) | 4 GB300 (1 host) | FSDP4 + EP4, Dist-MoE | 512K (4 x 32K per GPU) | 17,978 | 368.8 | 14.8% | 259 GiB |

The recipe loads the released HF checkpoint and trains the decoder on C4, with
PLE rows sharded over the same 4 ranks and one accelerator graph for
forward/backward. Throughput is measured with expert routing forced to
round-robin (perfect load balance).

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
