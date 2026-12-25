# Muse Glimmer 1.5

Muse Glimmer 1.5 keeps the Muse Glimmer architecture and checkpoint layout
(`../muse_glimmer/`). This folder adds what 1.5 changes:

- **Video**: images and videos share one encoder pass; video features are
  average-pooled 2x2 (compression ratio 4, default) or 4x4 (ratio 16) before
  the pixel shuffle. The video processor's `compression_ratio` must match the
  model's.
- **Vision positions**: raster (ij) order.

Flavors: `debugmodel` and `30B` (text only, the same as Muse Glimmer's),
`debugmodel_mm` and `30B_mm` (with video). Parallelisms are the same as Muse
Glimmer's (see `../muse_glimmer/README.md`).

## SFT

[`torchtitan_recipes/sft/slake.py`](../../../torchtitan_recipes/sft/slake.py) holds LoRA
SFT recipes on SLAKE (medical image question answering):
`muse_glimmer1_5_30b_slake_lora_decoder_sft` (LoRA on the language model) and
`muse_glimmer1_5_30b_slake_lora_vision_decoder_sft` (LoRA on the language model and the
vision tower). To train on your own image-chat data, replace `_slake_dataset` (source,
filters and `messages_fn`; image parts are `{"type": "image", "image": <path>}`) and
re-measure the recipe's `min_sample_tokens` and `validation_steps` for that data.

## RL

[`torchtitan_recipes/rl/muse_glimmer1_5.py`](../../../torchtitan_recipes/rl/muse_glimmer1_5.py) holds the 1.5 RL configs, rendered with the
1.5 chat template by [`renderer.py`](./renderer.py):

```bash
python -m torchtitan.rl.train --module torchtitan_recipes.rl.muse_glimmer1_5 \
    --config rl_grpo_muse_glimmer1_5_30b_search_r1
```
