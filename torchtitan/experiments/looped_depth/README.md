# Looped depth

A frozen decoder runs a middle block of its layers two or three times per forward. Small trained modules
carry the hidden state from one pass to the next. This follows Jason Titus's
[Looped Qwen3.8-27B](https://github.com/jasontitus/loopedqwen) release (MIT), and Qwen3.8-27B is the worked
example: an adapter trained here is served by that release's vLLM plugin.

```text
stock:            layers 0-23 -> layers 24-39 -> layers 40-63
looped, 3 passes: layers 0-23 -> layers 24-39 (base weights, LoRA off)
                              -> entry -> layers 24-39 again (mixers, LoRA on)   x 2
                              -> layers 40-63 (LoRA on 40-51)
```

## Loop your model

Any dense decoder that keeps `Decoder`'s own layer loop works: Llama 3, Qwen3 and Qwen3.5 (3.6, 3.8) today.
MoE layers in the core raise for now, so GPT-OSS and the MoE variants can't loop yet. Decoders with their own
loop or forward (DeepSeek, Kimi, Muse, Qwen3.8 Flash Next, the multimodal classes) raise.

```python
base = build_model_config(...)                         # your model
model = looped_config_from(base, core_start=24, core_end=40)   # the block that runs 2-3 times
model = LoopedLoRATransform(
    rank=16,
    alpha=32,
    target_modules=[...],                              # your model's projection names, from core_start on
    trainable_modules=["workspace_entry", "cross_pass_mixers"],
).transform(model)
```

`get_looped_decoder(parent_cls)` makes the looped class (`Looped<parent>`), as `get_lora_linear(parent_cls)`
makes a LoRA projection class. What stays model-specific:

| Part | Where |
|---|---|
| The block, the LoRA targets, the HF assets path and the chat renderer | the recipe (`torchtitan_recipes/looped_depth/qwen3_8.py` for Qwen3.8) |
| The release's checkpoint format and its LoRA targets | `export.py` (looped Qwen3.5-architecture models only) |
| The release's training mix | `prepare_data.py` |

Only Qwen3.8-27B was trained. The tests build and run Qwen3.5 and Llama 3 debug models.

## What trains (Qwen3.8-27B, 44.1M parameters, all other weights frozen)

| Part | Where | Parameters |
|---|---|---|
| `WorkspaceEntry` (rank 128) | input of passes 1, 2, ... | 2.1M |
| `CrossPassMixer` (rank 128) | before each core layer in passes 1, 2, ... | 23.5M |
| LoRA rank 16 on attention q/k/v/o, GatedDeltaNet out, MLP down | layers 24-51 | 18.5M |

The entry and the mixers are the only parts that read the previous pass. The LoRA is ordinary LoRA on the
block's own projections; the core's LoRA is off in pass 0 and on in every later pass. Every gate and every
LoRA B starts at zero, so the untrained model equals the base model bit for bit at any pass count
(`tests/test_model_gpu.py`, run by hand on one GPU).

## Run it

1. Build the release's training mix with its own script (CPU only, about 8 minutes), then turn it into
   chat rows. `prepare_data` drops rows that share 13 words in a row with a LiveCodeBench problem.

   ```bash
   python <loopedqwen>/scripts/build_v3_dataset.py --out-dir mix --workers 16   # -> mix/sft_train_4k.jsonl
   python -m torchtitan.experiments.looped_depth.prepare_data --mix mix/sft_train_4k.jsonl \
       --benchmark livecodebench_test6.jsonl --out assets/datasets/looped_depth
   ```

2. Stage the base model at `./assets/hf/Qwen3.8-27B` (or set `LOOPED_DEPTH_HF_ASSETS_PATH`), then train on
   one GPU (the control trains only LoRA: `CONFIG=looped_qwen3_8_27b_lora_only_sft`):

   ```bash
   NGPU=1 MODULE=torchtitan_recipes.looped_depth.qwen3_8 CONFIG=looped_qwen3_8_27b_sft ./run_train.sh
   ```

3. Export the adapter and serve it with the release's plugin (`vllm_looped_qwen38`, installed next to vLLM).
   Use one `VLLM_CACHE_ROOT` per pass count, as the release's eval scripts do: vLLM's compile cache
   does not see `VLLM_LOOPED_NUM_PASSES`.

   ```bash
   python -m torchtitan.experiments.looped_depth.export \
       --module torchtitan_recipes.looped_depth.qwen3_8 --config looped_qwen3_8_27b_sft \
       --checkpoint outputs/looped_depth/step-1000 --out adapter/ckpt_1000.safetensors
   VLLM_LOOPED_CKPT=adapter/ckpt_1000.safetensors VLLM_LOOPED_NUM_PASSES=2 VLLM_CACHE_ROOT=vllm_cache_t2 \
       vllm serve ./assets/hf/Qwen3.8-27B --hf-overrides '{"architectures": ["LoopedQwen3_5ForCausalLM"]}'
   ```

On GB300, training needs `nvidia-cutlass-dsl` 4.8. With 4.7.1 (which some vLLM builds pin), the
GatedDeltaNet varlen kernels fail with `'tuple' object has no attribute 'atom'`.

## Status

- Verified: one GB300, bf16 mixed precision, 8,192 tokens per step: 0.72 s per 2-pass step and 0.93 s
  per 3-pass step (0.81 s on average), 162 GiB peak.
- Numerics: on 1,936 tokens of LiveCodeBench text, the release's plugin and this model give log-probs
  0.0147 apart on average with the release's tensors (2 and 3 passes), and 0.0145-0.0154 with the
  adapters trained here. Stock vLLM vs TorchTitan on the same tokens: 0.0140. An adapter itself moves them
  0.05-0.08.
- Activation remat, pipeline parallel, more than one GPU and MoE layers in the core raise (not verified yet).
- Training uses cross entropy only.

## Differences from the release

| | Release (v3.1 `ckpt_200`) | Here |
|---|---|---|
| LoRA targets | also GatedDeltaNet in_proj q/k/v/a/b rows and the MLP up rows | whole projections only: TorchTitan fuses those rows with others |
| Trainable parameters | 62.85M | 44.1M |
| Per-pass LoRA gates | yes (they change the LoRA scale by 0.4% on average, 2% at most) | no (the plugin uses 1) |
| Learning rate of the entry and mixer gates | 1e-4 | 2e-3: at 1e-4 they stay near zero, and the model barely uses its loop |
| Loss | cross entropy + KL to the base model | cross entropy |
| Passes in training | up to 4 | 2 (65%) or 3 |
| Schedule | stages 1A, 1B, then RL | one SFT run of 1,000 steps |

## Results

LiveCodeBench v6, 175 problems, effort xhigh, one sample per problem, 65,536-token cap. The two adapters
trained here ran 1,000 steps on the release's mix. Every adapter is served by the release's vLLM plugin at
2 passes. Problems solved:

```text
                                solved within:  8k    16k    32k    64k    tokens per answer   time per answer
stock Qwen3.8-27B                               70    87     111    143    23.5k               256 s
release v3.1 adapter                            86    110    118    132    15.7k               227 s
LoRA only (looped_qwen3_8_27b_lora_only_sft)    89    105    118    127    16.5k               180 s
loop + LoRA (looped_qwen3_8_27b_sft)            90    103    118    125    17.5k               253 s
```

- We measured no accuracy gain from the loop over a LoRA of the same size: 125 vs 127 (95% CI -6.9 to +4.6
  points, exact McNemar p 0.85). Each arm is one training run and one sample per problem, so the p-values
  cover sampling noise only.
- The model does use its loop. On the recipe's validation rows, setting the entry and mixer gates to zero
  raises the loss from 0.158 to 0.197 nats per token. LoRA only reaches 0.155.
- The adapters write 26-33% fewer tokens than stock, the loop's and LoRA only alike. So that comes from the
  fine-tune. They solve more problems within 8k-32k tokens. Within 64k they solve fewer: p 0.035 (release),
  0.002 (LoRA only), 0.001 (loop + LoRA). The release adapter trained with its KL loss and still loses at 64k.
- Time per answer is tokens x decode time per token, at 1 request on one GB300 (contexts past 32k use the 32k
  rate). Per token, 2 passes cost 1.33x stock and 3 passes 1.64x. LoRA only is costed at stock's rate: merged,
  it runs the stock model. It was evaluated through the 2-pass plugin, where it takes 239 s.
- 3 passes on the same weights: the validation loss doesn't change (0.1584 vs 0.1582). On LiveCodeBench, the
  slow-gate adapter below solved 117 at 3 passes vs 124 at 2 (32k cap, exact McNemar p 0.25).
- With the gates at the entry's and mixers' rate (1e-4), the loop stays nearly shut: zeroing the gates raises the
  loss by only 0.006. That adapter solved 130 at 64k, and 3.6 points more than LoRA only over 3 samples at a
  32k cap (exact sign-flip p 0.052). That gap is not evidence for the loop: its loop is nearly shut, the two
  arms also differ in LoRA rank (16 vs 38), and the adapter that does use its loop shows no gain.

## Tests

```bash
pytest torchtitan/experiments/looped_depth/tests/test_model.py       # 11 CPU tests
pytest torchtitan/experiments/looped_depth/tests/test_model_gpu.py   # 4 tests on one GPU
```
