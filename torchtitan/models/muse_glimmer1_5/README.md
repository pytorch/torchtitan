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

`rl_grpo_muse_glimmer1_5_30b_search_r1` drafts with the DFlash 2 assistant (below), so
it also needs `meta-models/Muse-Glimmer-1.5-30B-assistant` in
`./assets/hf/Muse-Glimmer-1.5-30B-assistant`.

## DFlash 2 speculative decoding

Muse Glimmer 1.5 ships with a DFlash 2 draft
([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)).
Each step it predicts a block of tokens in one forward from the target's hidden
states, and the target verifies the whole block in one forward:

```
target hidden states (5 layers) ---> context K/V (draft KV cache)
[last token, mask x 15]  --draft--> 15 draft tokens  --target--> keep up to the first miss
```

The RL generator runs vLLM's draft model on the TorchTitan target
([`rl/generator/vllm/model/dflash.py`](../../rl/generator/vllm/model/dflash.py)).
The draft is frozen, and it needs generator TP 1. To use it, set the engine's drafter:

```python
VLLMEngine.Config(
    drafter=DFlash2Drafter.Config(
        hf_assets_path="./assets/hf/Muse-Glimmer-1.5-30B-assistant",
        block_size=8,
    ),
)
```

`block_size` shortens the block; without it, the checkpoint's 16 slots are used. Each
step verifies the whole block for every sequence and discards the drafts after the
first rejected one, so long blocks cost more the more sequences a generator decodes.
Output tokens/s on one GB300 (multi-turn coding prompts, 30k-60k context, T=1):

| Sequences | No drafts | `block_size=8` | `block_size=16` |
| --- | --- | --- | --- |
| 4 | 286 | 633 | 663 |
| 16 | 918 | 1,848 | 1,800 |
| 40 | 1,705 | 2,886 | 1,838 |
