# Bitwise Numerics and Batch Invariance

This document describes the sources of numerical non-determinism in the RL
training loop and the mechanisms used to eliminate them, with pointers to where
each mechanism lives in the code. For user-facing setup and run instructions,
see the "Batch-invariant mode" and "Verifying generator/trainer logprob parity"
sections of `torchtitan/rl/README.md`.

## Problem

In RL for LLMs, the generator computes log-probs for completions in one batch
composition (e.g. 8 completions), while the trainer recomputes them in a
different batch composition (e.g. 2 completions after DP sharding). Without
special care, the same input can produce different log-probs in different batch
contexts due to floating-point accumulation order differences in GEMM, softmax,
reductions, and collective ops. Even tiny drift can flip top-k expert routing in
MoE models, so the two paths must match op-for-op.

## Where it is wired

Batch-invariant mode is gated by `DebugConfig(batch_invariant=True,
deterministic=True)` on both the trainer and generator configs. The shared
toggle is `set_batch_invariance()` in `torchtitan/distributed/batch_invariant.py`, called
from:

- `torchtitan/rl/trainer/trainer.py` (trainer)
- `torchtitan/rl/generator/generator.py` (generator)
- `torchtitan/rl/generate.py` (standalone generation)

## Sources of non-batch-invariance

For the same input, the trainer and generator must run the same ops with the
same accumulation order. Three groups of fixes make that hold.

**Shared op overrides** -- applied by `set_batch_invariance()`
(`torchtitan/distributed/batch_invariant.py`), which both actors call:

- **`mm` / `addmm` / `_log_softmax` / `mean.dim`:** cuBLAS and the default
  reduction kernels pick tile/block schedules from the input shape, so the
  accumulation order (and rounding) changes with batch size. Overridden with the
  upstream
  [`batch_invariant_ops`](https://github.com/thinking-machines-lab/batch_invariant_ops)
  Triton kernels, which use a fixed tile iteration order.
- **Flash attention split-k:** FA3 picks `num_splits` from the sequence length,
  changing the partial-sum reduction tree. Forced to `num_splits=1` when
  `is_in_batch_invariant_mode()` is True
  (`torchtitan/models/common/attention/attention.py`, `VarlenInnerAttention.forward`); FA2 is
  already batch-invariant.
- **NCCL collectives:** all-reduce may use ring/tree algorithms with varying
  channel counts, reordering the cross-rank reduction. Forced to single-channel
  tree (`NCCL_ALGO=allreduce:tree`, `NCCL_MAX_NCHANNELS=1`); must be set
  before `dist.init_process_group`.
- **Reduced-precision reductions and TF32:** disabled
  (`allow_bf16/fp16_reduced_precision_reduction = False`,
  `torch.backends.cuda.matmul.allow_tf32 = False`,
  `torch.backends.cudnn.allow_tf32 = False`).

**Forward-only mode** -- `DebugConfig(batch_invariant_forward_only=True)` on the
trainer, next to `batch_invariant=True`, runs the backward's bf16 `mm` / `addmm` on
cuBLAS. Parity compares only forward logprobs, so gradients have to repeat from run to
run but do not have to be batch-invariant. The rest stays on the batch-invariant
kernels:

```
forward                                   batch_invariant_ops
forward replayed by activation remat      batch_invariant_ops
backward, bf16 mm / addmm                 cuBLAS
backward, fp32 mm (fp32 LM head)          batch_invariant_ops (runs it in TF32)
```

**Generator-only patches** (`torchtitan/rl/generator/vllm/batch_invariance.py`) --
the generator runs the same model inside vLLM, whose fused kernels must be routed
back to the trainer's ops:

- **Attention (Varlen / Flex / GPT-OSS):** the generator must run the same
  attention kernel as the trainer for whichever backend the config uses.
  - *Varlen* (Qwen3, the default): the generator runs torchtitan's own
    `VarlenInnerAttention` through vLLM's `CUSTOM` backend -- the same FA3 varlen
    kernel as the trainer. The shared `num_splits=1` fix above removes the only
    batch-dependent split-k, so the two match bitwise.
    Not yet on H100 at head dim 192 (MLA models such as Kimi K3): FA3 gives the
    trainer's unpaged call 128-key tiles and the generator's paged calls 96, which
    likely explains why their logprobs differ there (TODO in `kv_page_size`).
  - *Flex* (Qwen3 flex): the generator runs vLLM's `FLEX_ATTENTION` backend.
    `BatchInvariantFlexTransform` (a `ModelConfigTransform` the recipe applies
    to both the trainer and generator model configs) pins
    `BLOCK_M = 16`, `BLOCK_N = 64` and `BACKEND = "TRITON"` on every
    `FlexInnerAttention` layer, so both sides use the same Triton tile sizes and
    avoid the `flex_decode` kernel. vLLM tiles keys by its KV cache block size (64
    by default), so `BLOCK_N` follows that default.
  - *GPT-OSS* (varlen + per-layer sliding window + attention sinks): the same
    `CUSTOM` varlen path and `num_splits=1` as Varlen, with the sliding-window
    size baked into each layer's `VarlenInnerAttention` config (identical on both
    sides). The attention sinks are a post-softmax rescale
    (`apply_attention_sink_rescale`, `sigmoid(lse - sinks)`); the vLLM wrapper's
    `_inject_attention_sinks` installs that same rescale as the generator
    attention's `out_transform`, so the sink math matches the trainer.
- **`force_trainer_logprobs_for_batch_invariance`:** vLLM's v2 GPU sampler computes
  per-token logprobs with a fused Triton kernel that inlines
  `log(softmax(logits))` and never calls PyTorch ops. Replaced with the trainer's
  `compute_logprobs`, so both share one logprob code path. The sampler's Triton
  temperature kernel (`apply_temperature`) is replaced too: its fp32 division
  differs from PyTorch's by up to 1 ulp.

**RoPE cache dtype (`freqs_cis`):** `freqs_cis` is stored in fp32 and passed as a
forward input to each `TransformerBlock`. FSDP2's
`MixedPrecisionPolicy(cast_forward_inputs=True)` would cast it to bf16 at each
FSDP boundary, so the bf16 `cos`/`sin` in `apply_rotary_emb_cos_sin` lose
precision (the multiply promotes back to fp32, but the bf16 rounding already
happened). torchtitan sets `cast_forward_inputs=False` in the canonical
`apply_fsdp` (`torchtitan/distributed/fsdp.py`) so `freqs_cis` stays fp32 in all
paths -- required for bitwise-identical numerics across parallelism configs (e.g.
TP-only vs FSDP+TP). Safe for LLMs whose float inputs are already `param_dtype`;
image models (Flux, VLM) with external fp32 inputs (e.g. pixel values) may still
need `cast_forward_inputs=True`.

## Precision requirements

Batch-invariant mode requires bfloat16 computation in both trainer and
generator so they operate at the same precision (`precision.param_dtype="bfloat16"`,
the default). The generator computes in `precision.param_dtype`. The trainer
reaches the same precision with FSDP mixed precision: it keeps fp32 master
weights and FSDP's `MixedPrecisionPolicy` casts them to bf16 before the forward,
so the forward is numerically identical to the generator's bf16 path.
Parameters listed in `preserve_dtype_params` stay in their master dtype on both
sides. The trainer always wraps the model in FSDP
(`Decoder._apply_fsdp` applies `FullyShardConfig.apply_to_decoder` for the trainer), so this
cast happens even at `data_parallel_shard_degree=1`, where FSDP
acts purely as a mixed-precision boundary (the degree-1 all-gather is a no-op but
still casts to bf16). No extra GPUs are required relative to TP-only. With
`data_parallel_shard_degree > 1` the same cast happens during the sharded
all-gather.

The batch-invariant configs keep fp32 master weights (`PrecisionConfig()` with
default `dtype="float32"`) and rely on FSDP mixed precision for the bf16 forward,
so the optimizer updates fp32 weights while the forward stays bitwise identical
to the generator.

## Current limitations

- Trainer and generator must use the same tensor parallelism degree (logprob
  bitwise parity is only supported under matched parallelism).
- Sequence parallelism is not supported in batch-invariant mode because
  reduce-scatter lacks a tree-based implementation, and the ring-based
  implementation is non-deterministic.

## Usage

Run a batch-invariant config via the RL entrypoint, e.g.:

```bash
python -m torchtitan.rl.train \
    --module torchtitan_recipes.rl.alphabet_sort \
    --config rl_grpo_qwen3_0_6b_varlen_batch_invariant
```

Batch-invariant configs in
`torchtitan_recipes/rl/alphabet_sort.py` and its debug-model counterpart
`torchtitan_recipes/tests/rl/alphabet_sort.py` all use
FSDP mixed precision (fp32 master weights, bf16-cast forward) on the trainer:

## Performance: cost of batch-invariant mode

Batch-invariant mode swaps in deterministic kernels (the `batch_invariant_ops`
Triton mm/addmm/log_softmax and flash attention forced to `num_splits=1`) and
disables TF32 + reduced-precision reductions, so the raw compute is slower.
Whether that slowdown shows up end-to-end depends on how compute-bound the
workload is.

**Experiment setup.** Dense Qwen3-8B on the Search-R1 recipe
(`rl_grpo_qwen3_8b_search_r1` with and without the `_batch_invariant` variant),
8xH100, matched TP2/TP2 (trainer `tensor_parallel_degree=2` + generator
`tensor_parallel_degree=2`), on-policy (`target_offpolicy_steps=0`), generator
CUDA graph ON (`FULL_DECODE_ONLY`) in BOTH runs, 30 training steps, 4 groups x
group_size 8 = 32 rollouts/step. The two runs differ ONLY in
`DebugConfig(batch_invariant=...)`. All values are per-step medians.

| metric (median)               | BI OFF             | BI ON     | effect of BI    |
|-------------------------------|--------------------|-----------|-----------------|
| wall-clock / step             | 136.4 s            | 133.6 s   | ~1.0x (no cost) |
| generator ITL (per-token)     | 9.6 ms             | 22.8 ms   | 2.4x slower     |
| generator decode time         | 177 ms             | 460 ms    | 2.6x slower     |
| trainer fwd/bwd throughput    | 370 tok/s          | 127 tok/s | 2.9x slower     |
| trainer full-step throughput  | 11.1 tok/s         | 9.2 tok/s | 1.2x slower     |
| kl_div max / logprob_diff max | 0.0084 / 1.56 (>0) | 0 / 0     | bitwise parity  |

**Takeaways.**

- Batch-invariant mode makes the raw *compute* ~2.4-2.9x slower (generator
  per-token latency and trainer fwd/bwd), the cost of the deterministic kernels.
- End-to-end wall-clock per step is essentially unchanged (~1.0x) for this
  workload: a Search-R1 step is dominated by non-compute work -- multi-turn
  rollout orchestration, CPU retrieval round-trips, and on-policy sync waiting
  for the slowest straggler rollout -- which masks the compute slowdown. On a
  compute-bound workload (long generations, little retrieval/orchestration) the
  ~2.5x would surface in wall-clock.
- The cost buys exact trainer/generator agreement: `kl_div` and `logprob_diff`
  are 0 at every step with BI ON, versus > 0 (up to 0.008 / 1.56) with BI OFF.

### Forward-only mode

**Experiment setup.** Trainer forward/backward only, on synthetic packed
microbatches (4 x 4096 tokens per step) with the model and trainer settings of
`rl_grpo_qwen3_0_6b_varlen_batch_invariant`: fp32 master weights, bf16 compute, fp32
LM head, `deterministic=True`, no `local_compile` regions. 80 GB H100s; TP2 on
2 GPUs. Qwen3-8B has random weights, and on 1 GPU 28 of its 36 layers to fit in
memory. Median step time; tokens/s over all GPUs in parentheses.

| trainer fwd/bwd      | BI OFF          | BI ON           | BI ON, forward-only | forward-only vs BI ON |
|----------------------|-----------------|-----------------|---------------------|-----------------------|
| Qwen3-8B dims, 1 GPU | 1731 ms (9465)  | 4249 ms (3856)  | 2493 ms (6572)      | 1.70x faster          |
| Qwen3-8B, 2 GPUs     | 1765 ms (9283)  | 4099 ms (3998)  | 2949 ms (5557)      | 1.39x faster          |
| Qwen3-0.6B, 1 GPU    | 1113 ms (14725) | 1454 ms (11266) | 1426 ms (11488)     | 1.02x faster          |
| Qwen3-0.6B, 2 GPUs   | 1445 ms (11339) | 1731 ms (9467)  | 1707 ms (9601)      | 1.01x faster          |

**Takeaways.**

- The gain grows with the model width. At 0.6B the step is bound by the host, not by
  the GEMMs.
- The mode does not speed up the forward, the fp32 LM head, or the TP collectives.
  For Qwen3-8B on 2 GPUs the collectives (single-channel tree all-reduce and logits
  gather) take 1.4 s of the step in both BI modes, so the gain is smaller there.
- In every row, loss and gradients are bitwise identical to BI ON: at these shapes
  cuBLAS picks kernels without split-K on H100. That is not guaranteed for other
  shapes or GPUs; only run-to-run determinism is.
