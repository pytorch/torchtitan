# RL policy losses

Every policy loss is a `PolicyGradientLoss`: a per-token surrogate on the tokens the
generator sampled. The generator's logprobs are the old policy, so each token's importance
ratio is `r = p / q`, trainer over generator. A subclass defines

- `token_loss(tokens)`: the per-token loss from the token's `ScoredTokens` (trainer and
  generator logprobs, their ratio, the advantage), and
- `log_token_weight(log_ratio, advantages, trainer_logprobs)`: `log w`, where
  `-A * w * grad(log p)` is the gradient of `token_loss` (`-inf` where the loss has no
  gradient). Every loss but DPPO ignores `trainer_logprobs`.

| Loss | Weight `w` on a token's score | Score centering |
| --- | --- | --- |
| `DAPOLoss` | `r`, 0 where the PPO clip binds in the advantage's direction (separate lower and upper bounds, "clip-higher") | yes |
| `GRPOLoss` | `DAPOLoss` with one symmetric bound | yes |
| `CISPOLoss` | `min(r, max_ratio)`: truncated IS | yes |
| `IcePopLoss` | `r` inside `[ratio_mask_low, ratio_mask_high]`, 0 outside: masked IS | yes |
| `DPPOLoss` | `min(r, max_ratio)`, 0 once `sign(A) * (p - q)` passes a threshold | yes (tail caveat below) |

## Score centering

The trainer's `p` and the generator's `q` always differ a little (kernels, quantization, MoE
routing, stale weights). A token's gradient `-A * w(r) * grad(log p)` then gives, at every
prefix, an expected update `V * sum_v q_v w(r_v) grad(log p_v)` that holds no reward
information: it distills the trainer toward the generator, scaled by how promising the prefix
is (`V`), and weight syncs copy the moved trainer back into the generator, so it compounds.
Where a loss's weight is the ratio itself, `q_v * r_v = p_v` and `sum_v p_v grad(log p_v) = 0`,
so the term is 0: it comes only from the tokens whose weight is clipped (DAPO/GRPO), truncated
(CISPO) or masked (IcePop), and these grow with the mismatch (`loss/ratio_clipped_frac`,
`loss/ratio_truncated_frac`, `loss/ratio_masked_frac`). Score centering
([arXiv 2609.20807](https://arxiv.org/abs/2609.20807)) subtracts that term at every position.
It composes with any `PolicyGradientLoss`:

```python
loss_fn=GRPOLoss.Config(
    global_vocab_size=decoder_vocab_size(trainer_model),
    score_centering=ScoreCentering.Config(num_topk_logprobs=32),
)
```

The controller then asks the generator for its top-k logprobs on every training request
(validation requests get none) and the loss receives them as `[T, k]` inputs:

```
generator (vLLM, SGLang)    TrainingBatchBuilder             PolicyGradientLoss
  top-k ids, logprobs  -->    one row per loss token   -->     correction = sum_H c_v * log p_v
  [num_generated, k]          scattered to [T, k] on device    token_loss += A * correction
```

The coefficients `c_v` use the loss's `log_token_weight` (see `ScoreCentering`'s docstring
for the formula and a worked example). They are 0 when the generator's top-k logprobs equal
the trainer's, which batch-invariant mode guarantees: `rl_grpo_qwen3_0_6b_varlen_batch_invariant`
enables score centering, and the RL loss golden checks that it stays a no-op there.

Requirements and limits:

- `VLLMEngine` and `SGLangEngine`, with the message-env and Verifiers rollouters (with top-k/top-p
  sampling, see the next section). A Verifiers head can be shorter than k: `renderers` drops the
  tokens tied with the k-th, and the rollouter pads the head with -inf logprobs, which score
  centering ignores.
- Transport costs 8 * k bytes per generated token (k int32 ids and k fp32 logprobs).
- Trainer cost: the top-k logprobs come from the label's logprob and k + 1 gathered logits
  (`compute_topk_logprobs`). For one loss chunk of 4,096 tokens and a 151,936-token vocabulary
  on one GB300 without TP, with the compiled loss region the recipes use, score centering
  (k = 32) raises the loss's peak memory from 1.16 to 2.32 GiB (about one more bf16
  `[T, V_local]`) and its forward + backward from 2.1 to 2.7 ms (eager: 9.27 GiB either way,
  15 -> 16 ms).
- The paper evaluates score centering with REINFORCE, truncated IS (`CISPOLoss`) and masked
  IS (`IcePopLoss`), not PPO clipping; its composition with `DAPOLoss`/`GRPOLoss` follows the
  same formula. With stale rollouts, the paper finds it best combined with truncated or
  masked IS.
- `DPPOLoss`: its trust region reads each tail token's own `p_v`, so the tail fold is exact
  only while no tail token can move past `divergence_threshold` (see `ScoreCentering`'s
  docstring). With k = 32 and the default threshold 0.2, that needs `rho < 0.14` with `A > 0`.

Metrics: `score_centering/generator_topk_mass/mean` and `score_centering/trainer_topk_mass/mean`
(the probability mass the top-k covers; the tail model approximates the rest) and
`score_centering/coefficient_l1/mean` (the correction's size before the advantage).

## Top-k / top-p sampling: kept-set replay

With `SamplingConfig.top_k` (and optionally `top_p < 1`), the generator samples each token
from its kept set `S`, the tokens the filters keep, with probabilities renormalized over `S`:
`q_S`. The loss replays `S`: the trainer's logprob is renormalized over the same tokens,
`log p_S(y) = logits_y / T - logsumexp_{v in S}(logits_v / T)`, so the importance ratio
`p_S(y) / q_S(y)` compares the two distributions over the tokens the generator could sample,
and is 1 when the trainer and the generator agree. Without replay, a full-vocabulary `p(y)`
against `q_S(y)` would put every ratio below 1 by the mass the filters drop.

Example (one position, top-p 0.8, trainer equal to the generator):

```
p           = [A 0.50, B 0.30, C 0.15, D 0.05]      S = {A, B}
q_S         = [0.625, 0.375, 0, 0]                  sampled: B
p_S(B)      = 0.30 / 0.80 = 0.375                   ratio p_S(B) / q_S(B) = 1
gradient    : B up, A down; C and D get none
```

The kept set travels as the generator's top-k rows, with `k = top_k`: the top-`top_k` logprobs
of `q_S` are `S` (at most `top_k` tokens) followed by -inf entries. The sampled token's
logprob is `log q_S(y)`. The training batch builder hands the rows to the loss as
`generator_kept_*` instead of `generator_topk_*`:

```
generator                    TrainingBatchBuilder            PolicyGradientLoss
  top-k rows of q_S     -->    one row per loss token   -->    log p_S over each kept set
  [num_gen, top_k], -inf       [T, top_k]                      score centering over S
```

- vLLM: `logprobs_mode="processed_logprobs"` takes the logprobs after the top-k/top-p masks, so
  `logprobs=top_k` returns exactly these rows (its top-k kernel keeps `top_k` tokens at most,
  even at ties).
- SGLang: its sampling mask in "support" mode returns each kept set and `q_S` over it; the
  engine writes them into the rows (a kept set wider than the rows raises).
- Verifiers: the generation server sends the rows and the kept sets (`sampling_mask`) to
  `renderers`, which returns each token's kept set as its sampler support.

With score centering, the head is the kept set: it holds all of the generator's probability,
so no tail model is needed and the centering is exact.
`score_centering/generator_topk_mass/mean` and `trainer_topk_mass/mean` then read 1 by
construction; `coefficient_l1/mean` is the informative metric. The rows are `top_k` wide, so
`ScoreCentering.Config.num_topk_logprobs` is None (see the table below).

Requirements and limits:

- `top_p < 1` needs `top_k`, which bounds each kept set: top-p alone can keep most of the
  vocabulary on a flat distribution. The model's recommended `top_k` is a good default; it only
  binds where top-p would keep more.
- A `PolicyGradientLoss`; `min_p` is not supported.
- Batch-invariant mode: both generators' logprob hooks score the kept sets with the trainer's
  `compute_kept_set_logprobs`, over the same ids in the same order, so `q_S` matches the
  trainer's `p_S` bitwise.
- `trainer/entropy/mean` is the entropy of `p_S`, the policy the loss trains.
- Costs: 8 * top_k bytes per generated token, as for a top-k of the same k. The trainer gathers
  `top_k + 1` logits per token (one TP all-reduce) instead of a log-softmax over the
  vocabulary.
- The gradient reaches only the kept tokens' logits; the LM-head backward is still a dense
  matmul over the vocabulary (TODO in `PolicyGradientLoss`).

What to set in each mode (the controller's `__post_init__` raises on any other combination):

| Sampling | Score centering | `generator.sampling` | `ScoreCentering.Config.num_topk_logprobs` | Top-k logprobs per training token |
| --- | --- | --- | --- | --- |
| Full vocabulary | off | `top_k=None`, `top_p=1.0` | - (no `ScoreCentering`) | 0 |
| Full vocabulary | on | `top_k=None`, `top_p=1.0` | int (default 32) | that int |
| Top-k / top-p | off | `top_k=...`, optionally `top_p < 1` | - (no `ScoreCentering`) | `top_k` |
| Top-k / top-p | on | `top_k=...`, optionally `top_p < 1` | `None` | `top_k` |

Leave `generator.sampling.num_topk_logprobs` at 0 in recipes: the controller sets it on each
training request to the last column's value, and validation requests ask for 0.

## On-policy distillation

`OnPolicyDistillation` (https://thinkingmachines.ai/blog/on-policy-distillation/) trains the
student on its own rollouts against a frozen teacher with the same tokenizer. The trainer's
`Teacher` scores each packed microbatch and the loss adds the teacher's per-token reverse KL to
the advantage of each loss token:

```
A_t = reward_advantage_coef * A_reward_t + kl_coef * (log p_T(y_t) - sg(log p_S(y_t)))
```

It composes with every `PolicyGradientLoss` and with score centering. `kl_coef=1,
reward_advantage_coef=0` is pure distillation; set both to mix in the task reward:

```python
trainer=Trainer.Config(
    model=student_model,
    teacher=Teacher.Config(model=teacher_model, hf_assets_path="./assets/hf/Qwen3-8B"),
    loss=ChunkedLossWrapper.Config(
        loss_fn=GRPOLoss.Config(
            global_vocab_size=decoder_vocab_size(student_model),
            distillation=OnPolicyDistillation.Config(kl_coef=1.0, reward_advantage_coef=0.0),
        ),
    ),
    ...
)
```

Groups whose rollouts all get the same reward have zero reward advantage but still carry the
teacher's per-token signal, so keep them (the controller raises otherwise):

```python
async_loop=AsyncLoopConfig(
    training_batch_builder=TrainingBatchBuilder.Config(
        training_sample_builder=TrainingSampleBuilder.Config(drop_zero_std_reward_groups=False)
    ),
    ...
)
```

`teacher_model` is built like the student's model config (trainer parallelism, same
transforms such as `LMHeadFP32OutputTransform`). The teacher runs a no-grad forward on the
student's preprocessed microbatch, so it must use the student's tokenizer (identical token ids,
checked when the teacher is built) and attention backends (checked at config time). Not
supported: pipeline parallelism, top-k/top-p sampling (the student's logprobs would be
renormalized over each kept set, the teacher's would not). Example recipe:
`rl_opd_qwen3_0_6b_varlen` in `torchtitan_recipes/tests/rl/alphabet_sort.py`.

Metrics: `distill/reverse_kl_mean` (the k1 estimate of `KL(p_S || p_T)` over loss tokens) and
`distill/advantage_mean`.
