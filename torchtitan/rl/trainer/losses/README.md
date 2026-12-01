# Policy-gradient loss reduction

`PolicyGradientLoss` subclasses (DAPO, GRPO, CISPO, IcePop and DPPO) default to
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
