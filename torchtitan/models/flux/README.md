# FLUX model in torchtitan

## Overview
This directory contains the implementation of the [FLUX](https://github.com/black-forest-labs/flux/tree/main) model in torchtitan. In torchtitan, we showcase the pre-training process of text-to-image part of the FLUX model.

## Prerequisites
Install the required dependencies:
```bash
pip install -r .ci/docker/requirements-flux.txt
```

## Usage
First, download the autoencoder model from HuggingFace with your own access token:
```bash
python scripts/download_hf_assets.py --repo_id black-forest-labs/FLUX.1-dev --additional_patterns ae.safetensors --hf_token <your_access_token>
```

This step will download the autoencoder model from HuggingFace and save it to the `assets/hf/FLUX.1-dev/ae.safetensors` file.

Run the following command to train the debug model on a single GPU:
```bash
MODULE=torchtitan_recipes.tests.models.flux CONFIG=flux_debugmodel ./run_train.sh
```

If you want to train with other configs, run the following command:
```bash
MODULE=torchtitan_recipes.models.flux CONFIG=flux_schnell ./run_train.sh
```

To generate images from a trained checkpoint, launch the inference entrypoint
with the same launcher. Prompts are read from `config.inference.prompts_path`
(default: [`inference/prompts.txt`](inference/prompts.txt)):
```bash
ENTRYPOINT=torchtitan.models.flux.inference.infer \
MODULE=torchtitan_recipes.tests.models.flux CONFIG=flux_debugmodel_inference \
./run_train.sh
```


## Supported Features
- Parallelism: The model supports FSDP, HSDP, CP for training on multiple GPUs.
- Activation checkpointing: The model uses activation checkpointing to reduce memory usage during training.
- `torch.compile`: Regional compilation via `local_compile` (`loss`, `flux_rope`, `flux_adaln`, `flux_single_cat_gelu`). See [torch.compile](#torchcompile) below.
- MXFP8 quantization: Dynamic MXFP8 quantization for linear layers on SM100+ (Blackwell) hardware. See [MXFP8 Quantization](#mxfp8-quantization) below.
- Distributed checkpointing and loading.
    - Notes on the current checkpointing implementation: To keep the model weights are sharded the same way as checkpointing, we need to shard the model weights before saving the checkpoint. This is done by checking each module at the end of evaluation, and sharding the weights of the module if it is a FSDPModule.
- CI for FLUX model. Supported periodically running integration tests on 8 GPUs, and unittests.

## torch.compile

By default Flux compiles `loss`, `flux_rope`, `flux_adaln`, and `flux_single_cat_gelu`. Setting `regions` overrides the defaults — for example, to compile only the loss:

```python
config.model.local_compile.regions = ["loss"]
```

The rest of the model is not compiled by the standard Trainer.

## MXFP8 Quantization

The Flux model supports MXFP8 (Microscaling FP8) quantization for accelerating training on SM100+ hardware (B200, B100). This uses the existing `MXFP8LinearTransform` from torchtitan, which dynamically quantizes linear layers to MXFP8 precision.

**Requirements:**
- SM100+ GPU (e.g., NVIDIA B200, B100)
- `torchao` nightly

### Using Config Presets

Pre-configured MXFP8 presets:

```bash
# Flux schnell with MXFP8
MODULE=torchtitan_recipes.models.flux CONFIG=flux_schnell_mxfp8 ./run_train.sh

# Flux dev with MXFP8
MODULE=torchtitan_recipes.models.flux CONFIG=flux_dev_mxfp8 ./run_train.sh
```

### Custom Configuration

To create a custom MXFP8 config, define a new function in a recipe module.
`apply_transforms` returns a copy of the config with the quantized model config:

```python
from torchtitan.config.transform import apply_transforms, MXFP8LinearTransform
from torchtitan.models.flux.trainer import FluxTrainer
from torchtitan_recipes.models.flux import flux_dev, flux_schnell


def my_custom_mxfp8() -> FluxTrainer.Config:
    config = flux_schnell()  # or flux_dev()
    return apply_transforms(
        config,
        [
            MXFP8LinearTransform(
                fqns=[
                    "double_blocks",
                    "single_blocks",
                    "img_in",
                    "txt_in",
                    "time_in",
                    "vector_in",
                    "final_layer",
                ],
            ),
        ],
    )
```

The `fqns` parameter specifies which fully qualified module names to quantize. The listed names cover all the linear-layer-containing submodules in the Flux transformer. Dimensions must be aligned to 32 bytes for MXFP8; Flux's default hidden sizes satisfy this requirement.

## TODO
- [ ] More parallelism support (Tensor Parallelism, Pipeline Parallelism, etc)
