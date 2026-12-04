# Inkling 2 text training

The native [Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) and
[Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) decoders train with the
standard TorchTitan `Trainer`. Both optimize all text parameters, including the router and
routed experts. Small stores 48 decoder layers. Mini stores 24 and visits the middle 12
three times per forward, sharing their weights. Both use 201,024 embedding rows and
predict the 200,058-token output vocabulary. The training model does not use the
Transformers modeling backend. These recipes do not train vision, MTP or LoRA adapters.

## Pretrain from scratch

The [training configurations](../../../torchtitan_recipes/models/inkling.py) use C4 text,
next-token cross entropy, AdamW, and one 1,024-token document segment per rank and
microbatch. The published tokenizers end documents with EOS (ID 200006) and have no
BOS token. Download the tokenizer for the desired model; no weights are needed. For
example, for Mini:

```bash
python scripts/download_hf_assets.py --repo_id thinkingmachines/Inkling-2-Mini --assets tokenizer
MODULE=torchtitan_recipes.models.inkling CONFIG=inkling_2_mini NGPU=4 ./run_train.sh
```

`inkling_2_small` builds the 594B architecture but is not a verified public training
recipe. A four-GPU Mini run is not a sizing reference for full Small.
To exercise either architecture on one GPU without downloading assets, use the
[CI recipes](../../../torchtitan_recipes/tests/models/inkling.py):

```bash
MODULE=torchtitan_recipes.tests.models.inkling CONFIG=inkling_debug_small NGPU=1 ./run_train.sh
MODULE=torchtitan_recipes.tests.models.inkling CONFIG=inkling_debug_mini NGPU=1 ./run_train.sh --output-dir ./outputs-mini
```

## Fine-tune all text weights

Start from a **canonical, unquantized HF text checkpoint**, not the published mixed
NVFP4/MXFP8 shards. If you only have the published weights, run this one-time conversion
in a separate environment with `transformers==5.25.0` and the TorchTitan dependencies:

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir /data/Inkling-2-Mini
python scripts/checkpoint_conversion/convert_inkling_checkpoint.py /data/Inkling-2-Mini /data/inkling-mini-text
```

Choose a new output directory on a filesystem with space for the converted weights
(about 52 GB for Mini, 1.19 TB for Small). This dequantizes weights for training; it
does not reproduce the original packed format. Training itself does not require that
version of Transformers. Point the tokenizer and first weight load at the converted
directory in an importable recipe, e.g. `my_inkling.py` in the repository root:

```python
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes.models.inkling import inkling_2_mini


def finetune():
    return inkling_2_mini(
        hf_assets_path="/data/inkling-mini-text",
        initial_load_path="/data/inkling-mini-text",
        parallelism=ParallelismConfig(expert_parallel_degree=4),
    )
```

```bash
MODULE=my_inkling CONFIG=finetune NGPU=4 ./run_train.sh --output-dir ./outputs-mini-ft
```

`initial_load_path` initializes only model weights. The objective remains next-token
prediction on C4; replace `config.dataloader.dataset` for your own text. Start with a
fresh output directory. Later launches with that directory resume the latest native
DCP checkpoint, including optimizer, scheduler and Grain cursor, rather than reloading
HF weights. HF export preserves the FP32 router correction bias even when the model
weights are exported as BF16. Canonical HF import and export support unsharded or
expert-axis-sharded weights, not feature-sharded W13: each rank would own two disjoint
HF row ranges. If FSDP needs more expert shards than there are experts, first import
on a smaller grid, save native DCP, then reshard from DCP on the larger grid. See the
[checkpoint guide](../../components/checkpointer/README.md).

## Parallelism and input layout

- Use FSDP, optionally with standard all-to-all expert parallelism. Set the EP degree
  **when building the recipe**, not afterwards: it determines how expert weights are
  sharded. TP (including sequence parallelism), CP and PP are not supported.
- Both native attention and short convolution respect position resets at document
  boundaries. The recipes retain one document segment per microbatch by default;
  Grain emits the standard positions and padding mask. Padding targets are ignored
  by the loss and padding tokens do not count towards router load balancing.
- On NVIDIA GPUs, Attention Gym runs the fixed depthwise filters after attention and
  the MLP, and on sliding-window keys and values. Full-attention keys and values
  use different taps per token and KV head, so they use the PyTorch implementation.
  On CPU, ROCm, and XPU, all short convolutions use PyTorch. The CUDA kernel accumulates
  in FP32 in a different order; small rounding differences can change expert selection
  and training gradients.
- Eager attention materializes the per-head score matrix even for sliding-window
  layers. Its memory grows quadratically with the local token count; the published
  checkpoint's maximum context is not a tested training length.
- Accelerator graphs are disabled by default. All-to-all EP synchronizes token counts
  with the host and cannot run inside graph capture. These recipes do not configure
  Dist-MoE, activation rematerialization or quantized training.

## Running the numerical checks

The native training and packing tests do not require Transformers. To compare logits,
gradients, and checkpoint conversion against the independent HF implementation, use
`transformers==5.25.0` in your test environment:

```bash
pytest -q tests/unit_tests/cpu/models/inkling
```

The [model integration suite](../../../tests/integration_tests/models.py) exercises
`inkling_mini_fsdp+ep` on two GPUs using real process groups and SPMD type checking.
