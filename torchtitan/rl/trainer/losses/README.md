# Policy-gradient loss reduction

## Single-update proximal surrogates

Select the surrogate with its public config; both classes inherit DAPO's
`ratio_clip_low`, `ratio_clip_high` and scoring configuration:

```python
from torchtitan.rl.trainer.losses import (
    SingleUpdateProximalLoss,
    SingleUpdateProximalTISLoss,
)

plain = SingleUpdateProximalLoss.Config(ratio_clip_high=0.28)
corrected = SingleUpdateProximalTISLoss.Config(ratio_clip_high=0.28, tis_clip=2.0)
```

Both require **one optimizer update per freshly consumed batch**. The current
forward's detached trainer logprobs supply the proximal reference; there is no
cached old policy or extra scoring forward. For trainer logprob `p_log`, the
proximal ratio is `exp(p_log - detach(p_log))`: its value is one, but the
numerator retains its gradient. DAPO clipping applies to this proximal ratio,
not the trainer/rollout ratio. With the default nonnegative clip widths, plain
proximal token loss is `-advantage` and its score gradient is `-advantage`.
With finite rollout references, disagreement affects diagnostics only, not plain
proximal weighting.

`SingleUpdateProximalTISLoss` additionally multiplies that token loss by a
**detached FP32** truncated importance-sampling (TIS) weight:

```text
raw_ratio = exp(float32(detach(p_log)) - float32(detach(q_log)))
weight = min(raw_ratio, tis_clip)
token_loss = proximal_token_loss * weight
```

Here `q_log` is the generator's rollout logprob. `tis_clip` defaults to `2.0`
and must be positive, finite and representable in FP32 (including subnormals).
The weight has no lower floor and uses raw scores, not the inherited diagnostic
log-ratio clamp `[-10, 10]`: underflow can produce zero weight; overflow is capped.
Neither score is differentiated through the weight. For example, rollout ratios
`[0.5, 1, 4]` with advantages `[1, -1, 2]` and cap `2` yield corrected losses and
score gradients `[-0.5, 1, -4]` under default proximal clipping.

Both retain the base loss's sampling-temperature scoring, prompt/padding mask
and exclusion of non-finite generator logprobs. They support the token-mean and
sample-mean reductions below without an importance-weighted denominator.
All diagnostics except `loss/mean` remain normalized by the global valid token
count. Proximal diagnostics replace DAPO's `loss/ratio_clipped_frac` with:

- `loss/proximal_ratio_mean`
- `loss/proximal_ratio_clipped_frac`
- `loss/rollout_ratio_outside_bounds_frac`

TIS additionally reports `loss/tis_weight_mean`,
`loss/tis_weight_abs_diff_mean` and `loss/tis_clipped_frac`. The inherited
`loss/ratio_mean`, entropy and logprob-disagreement metrics remain unchanged.
These surrogates are not multi-update PPO or an on-policy guarantee:
asynchronous rollouts can still come from a different policy and execution path.

## Token-mean and sample-mean reduction

`PolicyGradientLoss` subclasses (DAPO, GRPO, CISPO, IcePop, DPPO and the
single-update proximal losses) default to
summing valid token losses and dividing by the optimizer batch's global valid
loss-token count. Selecting a different surrogate does not change this reduction.

For equal weight per complete training sample, configure the RL batcher:

```python
Batcher.Config(loss_reduction="sample_mean")
```

Keep the existing policy-loss and `ChunkedLossWrapper` configuration. The RL
controller's `Config.resolve_overrides()` validates the selected loss owner after
applying overrides and before controller runtime setup or launcher planning. Only
`PolicyGradientLoss` implementations, optionally inside `ChunkedLossWrapper`, are
admitted in sample-mean mode; CE (including the wrapper's default CE) is rejected.
At most one native chunk wrapper is supported: the engine wires `lm_head` only
on the outer wrapper, so nested native wrappers are rejected even with a PG leaf.
A wrapper-shaped config owned by a PG implementation is not a native chunk loop.
`ConfigLoader.load()` returns an unresolved recipe, so this check deliberately
uses the resolved selection rather than the initial constructor's loss.

No change to the surrogate, sampling temperature, clipping or old-policy
reference is needed.
A custom policy loss that inherits the base reduction gets the same optional
weighting; one that overrides `__call__` must forward the two additional loss
inputs without changing its policy-reference calculation.

For sample `s`, let `valid_s` be its shifted response mask intersected with finite
generator logprobs, and `n_s = sum(valid_s)`. The batcher supplies fixed FP32
`loss_weights[t] = valid_s[t] / max(n_s, 1)` and a scalar int64
`global_loss_sample_count = sum_s(n_s > 0)` across all retained samples in the
complete optimizer batch. The policy loss becomes:

```text
L = sum_s sum_t (token_loss[s,t] * valid_s[t] / max(n_s, 1))
    / max(global_loss_sample_count, 1)
```

Example: response losses `[1]` and `[3, 3, 3]` give sample mean `2`, versus token
mean `2.5`. Prompt, padding and invalid-reference tokens contribute zero weight;
empty or invalid-only responses add no denominator mass. An all-ineligible batch
has zero loss and gradients for finite logits. Surrogate clipping or importance
bands do not change the eligibility denominator.

```text
TrainingSample identity -> batcher filters -> whole-sample weights + global count
    -> packing / optional RDMA -> device transfer -> model preprocessing
    -> CP permutation/sharding of weights (scalar count stays replicated)
    -> ChunkedLossWrapper splits weights (scalar count stays unchanged)
    -> weighted policy loss / global sample count
```

There is no per-microbatch, per-rank or per-chunk renormalization and no new
collective. The opt-in metadata costs one FP32 token vector and one scalar per
microbatch; the token-default path creates neither tensor. Ratio, clipping,
entropy and logprob diagnostics still use the original global **token** count.
`loss/mean` reports the chosen objective, and `train_batch/num_loss_samples`
reports the eligible-sample count in sample-mean mode.

The averaging unit is a `TrainingSample`, which can contain multiple assistant
turns in a single prefix-preserving branch. Single-turn samples correspond to
individual responses. This is not a per-assistant-turn mean or a rollout mean
across branches. Boundaries are never reconstructed from advantages or mask runs.
MTP objectives are rejected in sample-mean mode. GraphTrainer already rejects
per-microbatch loss inputs and does not support this mode.

GPU validation must cover the consumer's compiled/captured loss path and actual
DP/FSDP, CP and TP layouts before using this reduction in a training experiment.
The CPU loss oracles use simulated DP accumulation, synthetic CP tensors over
gloo, eager FP32/BF16 byte-exact token-default controls and meta-device transfer.
The existing RDMA suite owns the nested vector/scalar metadata roundtrip tests;
mock transport coverage is not proof of live RDMA. None of these CPU checks
establishes FSDP or accelerator-graph equivalence.
The current global SPMD checker cannot represent the existing policy diagnostic
MAX partial; strict preprocessing and numerical policy-loss checks are separate.
