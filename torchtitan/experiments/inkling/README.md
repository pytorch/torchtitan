# Inkling 2 Mini LoRA

Fine-tune the text model's query projections (`layers.*.attn.wq_du`) on one
DGX Spark. Only the FP32 LoRA adapters are trained; expert weights stay in
the checkpoint's NVFP4 and MXFP8 formats. Distributed training, full fine-tuning,
and vision inputs are not supported.

## Train

Follow the [TorchTitan installation instructions](../../../README.md#installation)
and activate that environment. From the checkout, download the tested snapshot:

```bash
export INKLING_SNAPSHOT="$(hf download thinkingmachines/Inkling-2-Mini --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195)"
```

Create an importable recipe, for example `inkling_run.py` in the checkout:

```python
import os
from pathlib import Path

from torchtitan_recipes.inkling import inkling_2_mini_lora


def spark():
    checkpoint = Path(os.environ["INKLING_SNAPSHOT"])
    config = inkling_2_mini_lora(
        checkpoint=checkpoint, text=Path("train.txt"), seq_len=8, steps=10
    )
    return config
```

```bash
run="$HOME/checkpoints/inkling-query-lora"
torchrun --standalone --nproc-per-node=1 \
  --module torchtitan.train --module inkling_run --config spark --output-dir "$run"
```

Use a UTF-8 text file with one document per line. To compile expert activation
quantization, set `config.model.local_compile.regions = ["inkling_quantize_input"]`
before returning the config. The default is eager. Compare runs in separate
output directories to avoid resuming an earlier run.

## Batching and resume

`contexts_per_microbatch=4` processes four independent contexts per forward
pass (default: one). With `config.dataloader.repeat = False` and no gradient
accumulation, set `steps = ceil(num_context_rows / contexts_per_microbatch)`.
Long documents can span several rows. Padding in the last microbatch does not
contribute to the loss.

Resume from the same output directory with a higher step limit. Keep the source
snapshot, corpus, context length, microbatch size, and repeat policy unchanged.
An exhausted finite corpus does not restart. Keep inputs outside
`$run/checkpoint`: retention deletes old step directories.

## Use the trained checkpoint in WarpDrive

The trainer merges the adapters into a new HF checkpoint at `$run/merged-step-N`
(about 19 GiB). Run WarpDrive against that directory from its own environment
(tested with attention-gym `5c2e8d594`). Training does not require WarpDrive.

```bash
cd ../attention-gym
.venv/bin/python -m attn_gym.warpdrive.examples.inkling_megakernel.chat \
  --model "$run/merged-step-10" --backend megakernel-spec --verify-tokens 4 \
  --prompt 'What is the capital of France?' --reasoning-effort low --max-new-tokens 64
```

The speculative backend requires `mtp.safetensors` in the merged directory.
If the source snapshot contains only the target model, use `--backend megakernel`
and omit `--verify-tokens 4`.
