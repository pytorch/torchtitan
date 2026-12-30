## Download Tokenizer

```bash
# DeepSeek 671B tokenizer (automatically downloads tokenizer.json and tokenizer_config.json)
python scripts/download_hf_assets.py --repo_id deepseek-ai/DeepSeek-V3.1-Base --assets tokenizer
```

```bash
# DeepSeek 16B tokenizer:
python scripts/download_hf_assets.py --repo_id deepseek-ai/deepseek-moe-16b-base --assets tokenizer
```

> **Note:** We are reusing the tokenizer from deepseek-ai/deepseek-moe-16b-base to help users test and run the 16B model. This is not the official tokenizer for the DeepSeek-V3-16B model. The DeepSeek-V3 model has a different architecture from the deepseek-moe models (different attention implementation, MoE router implementation, etc.), making it not feasible to load deepseek-moe-16b model weights into DeepSeek-V3-16B.


## Training

```bash
# Quick debug run with small model
MODULE=torchtitan_recipes.tests.models.deepseek_v3 CONFIG=deepseek_v3_debugmodel ./run_train.sh
```

```bash
# 16B parameter model: adapted from older 16B parameter model from https://huggingface.co/deepseek-ai/deepseek-moe-16b-base
MODULE=torchtitan_recipes.tests.models.deepseek_v3 CONFIG=deepseek_v3_16b ./run_train.sh
```

```bash
# 671B parameter model
MODULE=torchtitan_recipes.models.deepseek_v3 CONFIG=deepseek_v3_671b ./run_train.sh
```

### Performance-optimized option

For better performance, DeepSeek-V3 models can opt into fused Triton kernels
for MLA Q/KV assembly, ComplexRoPE, and SwiGLU. The overrides preserve the
existing model parameters and checkpoint layout.

```bash
MODULE=torchtitan_recipes.models.deepseek_v3 CONFIG=deepseek_v3_671b ./run_train.sh \
  --override torchtitan_recipes.overrides.fused_mla.fused_mla \
  --override torchtitan_recipes.overrides.fused_swiglu.fused_swiglu
```

## Checkpoint conversion

`DeepSeekV3StateDictAdapter` converts between Hugging Face safetensors and DCP offline, on CPU plain tensors. Both directions are supported.

The released checkpoints are FP8. Pass `--from_quantized` to apply their block scales, or set `checkpointer.initial_load_in_hf_quantized` to load them directly in training. Keep `model.safetensors.index.json` next to the shards: it pairs each weight with its `weight_scale_inv` tensor.

HF to DCP:
```bash
python scripts/checkpoint_conversion/convert_from_hf.py <hf_checkpoints_dir> <dcp_output_dir> --model_name deepseek_v3 --model_flavor 671B --from_quantized
```

DCP to HF. Pass `--hf_assets_path` for this model. The script default is a Llama assets directory, and the adapter reads `model.safetensors.index.json` from the path you pass:
```bash
python scripts/checkpoint_conversion/convert_to_hf.py <dcp_checkpoint_dir> <hf_output_dir> \
  --model_name deepseek_v3 --model_flavor 671B \
  --hf_assets_path <hf_assets_dir>
```
