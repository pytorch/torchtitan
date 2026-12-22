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

[`dflash.py`](./dflash.py) is the DFlash 2 draft that ships with Muse Glimmer
1.5 ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)).
Each step it predicts a block of 16 tokens in one forward: the last accepted
token plus 15 mask tokens, attending bidirectionally, within a sliding window,
to the target's hidden states (the outputs of 0-based layers 1, 13, 25, 37 and
49, as K/V) and to the block itself. The target verifies the whole block in one
forward.

```
target hidden states --fc--> context K/V (draft KV cache)
[anchor, mask x 15]  --5 draft layers--> top-16 candidates per slot
                     --candidate selector walk--> 15 draft tokens
```

It serves in vLLM through
[`rl/generator/vllm/model/dflash.py`](../../rl/generator/vllm/model/dflash.py),
which runs vLLM's DFlash 2 speculator with this draft and TorchTitan's paged
attention backend. The draft is inference only (no training or weight init) and
TP 1 only. To draft in the RL generator, set the engine's drafter, as
`rl_grpo_muse_glimmer1_5_30b_search_r1` does:

```python
VLLMEngine.Config(
    drafter=DFlash2Drafter.Config(
        hf_assets_path="./assets/hf/Muse-Glimmer-1.5-30B-assistant",
    ),
)
```
