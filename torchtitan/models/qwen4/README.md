# Qwen4-MoE

Qwen4-MoE (`qwen4_moe` on Hugging Face) keeps the Qwen3.8-Flash-Next decoder:
three Gated DeltaNet layers per Qwen Sparse Attention layer, four residual
streams, hashed n-gram embeddings (PLE), a routed + shared expert MoE with a
sigmoid gate, and a vision encoder. This folder holds only the Qwen4 flavors
and documentation; the modules and the state dict adapter live in
[`torchtitan/models/qwen3_8_flash_next/`](../qwen3_8_flash_next/README.md).

## Prerequisites

Same as [Qwen3.8-Flash-Next](../qwen3_8_flash_next/README.md). For multimodal
recipes, install the additional dependencies with
`pip install -r .ci/docker/requirements-vlm.txt`.

## Model Variants

| Variant | Decoder width | Layers | QSA heads / KV heads | Experts / top-k | Vision |
| --- | ---: | ---: | --- | --- | --- |
| `debugmodel` | 256 | 8 | 4 / 2 | 8 / 2 | no |
| `debugmodel_mm` | 256 | 8 | 4 / 2 | 8 / 2 | yes |
| `35B-A3B` | 2,048 | 40 | 16 / 2 | 256 / 8 | yes |
| `35B-A3B-text` | 2,048 | 40 | 16 / 2 | 256 / 8 | no |

`35B-A3B` is the released model. Relative to Qwen3.8-Flash-Next it halves the
decoder width and the expert count, keeps the 248,320-entry vocabulary, pads
the n-gram table to a multiple of 512 rows, and raises the positional limit to
1,048,576 tokens. The released checkpoint totals about 56B parameters: 35B in
the decoder, about 20B in the PLE table, and one MTP draft layer.

## Supported Parallelisms

Same as Flash-Next: FSDP/HSDP, tensor and sequence parallelism, expert
parallelism, and pipeline parallelism. Context parallelism is not supported,
and CPU offload is rejected because the PLE table is row-owned.

## Recipes

`torchtitan_recipes/models/qwen4.py` provides `qwen4_35b_a3b_text` (C4 text,
decoder loaded from the multimodal checkpoint) and `qwen4_35b_a3b_mm` (CC12M
image-text with the vision tower), both on FSDP8 + EP8. Reduced debug
fixtures live in `torchtitan_recipes/tests/models/qwen4.py`, which is where
the repository keeps test-only configurations.

## Numerical Parity

`Qwen38FlashNextStateDictAdapter` loads the released safetensors unchanged: the
checkpoint uses the same key layout as Qwen3.8-Flash-Next, and the adapter
drops the `mtp.*` draft head. The released index has 1,466 keys; the adapter
emits the remaining 1,435, and a unit test pins the key and shape digests.
