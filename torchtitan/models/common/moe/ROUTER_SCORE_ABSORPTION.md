# Router-score absorption

[`RoutedExperts`](moe.py) absorbs DeepEP and HybridEP router scores into W2's
input when `output_postprocess` is absent. Local and AllToAll keep post-expert
scoring; Dist-MoE owns its compute and communication optimizations.

`R` is the number of routed rows on this rank, `D` the model dimension, `F` the
expert intermediate dimension, and `E` the number of local experts. Dispatch
groups rows by expert, so W2 consumes `h_RF` with per-row scores `s_R`.

## Scoring before W2

Without absorption, each expert output is multiplied by its router score:

```mermaid
flowchart LR
    H["h [R,F]"] --> W["W2"] --> A["Add expanded bias B [R,D]"]
    A --> S["Multiply by router scores"]
    S --> C["Unpermute + EP combine"]
```

For a linear W2, scores can instead multiply its input:

```mermaid
flowchart LR
    H["h [R,F]"] --> S["FP32 score multiply + cast back"] --> W["W2"]
    B["Expanded bias B [R,D]"] --> BS["FP32 score multiply + cast back"]
    W --> A["Add"]
    BS --> A
    A --> C["Unpermute + EP combine"]
```

Each score multiplication broadcasts scores as `[R, 1]`. The bias branch is
present only
for biased experts, such as GPT-OSS. W13's bias is added before the activation
and is not scaled separately.

An expert's stored bias has shape `[E, D]`, whereas the diagram uses a bias
expanded over routed rows:

```text
B_RD[r, :] = b_ED[expert_for_row(r), :]
y_RD       = s_R[:, None] * (W2(h_RF) + B_RD)
           = W2(s_R[:, None] * h_RF) + s_R[:, None] * B_RD
```

[`GptOssGroupedLinear._expand_grouped_bias`](../../gpt_oss/moe.py) constructs
this row-aligned bias using the same expert offsets as grouped GEMM. Scores
therefore scale the selected expert's bias for each row, not the expert axis.
Padding rows receive zero bias.

## Output postprocessing

A postprocess such as expert-output normalization need not commute with score
multiplication. Both backends retain post-expert scoring when it is configured:

```mermaid
flowchart LR
    H["h [R,F]"] --> W["W2"] --> A["Add expanded bias B [R,D]"]
    A --> P["Output postprocess"] --> S["Multiply by router scores"]
    S --> C["Unpermute + EP combine"]
```

Thus `s * output_postprocess(W2(h) + B)` keeps the original operation order.
The combine backend receives weighted outputs in both paths.

## Precision

After W2 and any output postprocessing, the local, all-to-all, and TorchAO dispatchers use the same weighted sum. The inverse permutation from dispatch restores each token's rows to router order. Combine multiplies and sums in FP32, then casts once to the input dtype. Eager combine materializes the weighted rows in FP32. The score gradient needs the unscaled rows.

For example, one token has BF16 scores `[0.375, 0.5, 0.125]` and expert outputs `[171, -128, 0]` in router order. In FP32 the products sum to `64.125 - 64 + 0 = 0.125`. Rounding each product to BF16 first gives `64 - 64 + 0 = 0`.

With DeepEP and HybridEP, each FP32 score product is cast to the activation dtype.
For example, [`GroupedLinear`](../linear/linear.py) uses type promotion:

```python
scaled_RF = (h_RF * s_R.float().reshape(-1, 1)).to(h_RF.dtype)
```

Leaving the activation operand in its original dtype avoids materializing an
FP32 activation copy that multiplication would otherwise save for backward.
The algebra above holds in exact arithmetic. Casting the scaled input before
W2 changes rounding relative to scoring W2's output; FP32 multiplication does
not guarantee identical BF16 outputs, losses, or gradients.

## Compiling score multiplication

MoE model defaults include `score_scale` in `model.local_compile.regions`. When `output_postprocess` is absent, DeepEP and HybridEP use it to scale W2's input in `GroupedLinear`. Otherwise, they scale the postprocessed expert output.

The local, all-to-all, and TorchAO dispatchers don't use this region: they weight expert outputs inside the eager FP32 weighted sum described above. Dist-MoE uses its own scoring kernel. GPT-OSS scales its expert bias outside this region.

With BF16 activations, eager execution writes an FP32 product before the cast. At 262,144 rows and 2,048 features, that temporary alone is 2 GiB. Inductor can fuse the multiply and cast in forward and avoid storing an FP32 matrix in backward. Peak memory may stay the same if another operation sets the peak. For small tensors, the compiled call can be slower.

The score gradient is the FP32 dot product of the unscaled row and the gradient of the scaled row. Inductor's summation order can differ from eager execution and vary with the row count. If scores are close at the top-k cutoff, even a small difference in the score gradient can change expert selection and loss after a router update. To run score multiplication eagerly or use batch-invariant mode, remove `score_scale` from `model.local_compile.regions`.

`score_scale` has no independent [remat policy](../../../distributed/ACTIVATION_REMAT.md). DeepEP and HybridEP scoring replays with the block even when W2's `grouped_mm` is saved.

## Checkpoint dependencies

Post-W2 scoring needs the unscaled expert output for the score gradient.
Absorption moves that dependency to W2's input and input gradient. Its biased
branch adds pointwise multiplication and reductions, not another GEMM.

DeepEP wraps all of `combine_tokens`, including unpermute, in a SAVE region.
Replaying unpermute would require retaining or rebuilding W2's output. Saving
it instead retains the routing indices needed by unpermute backward: `R`
int64 indices occupy `8R` bytes, or 256 KiB at `R = 32768`. This counts index
storage, not the opaque DeepEP handle or other retained tensors.

HybridEP also saves its complete combine region; backward uses the forward
dispatch handle instead of W2's output.

Scores are supplied by replayed dispatch/permutation or retained dispatch
outputs. With the FullAC preset, a native W2 with absorbed scores skips
its forward GEMM during replay. Replay rebuilds the scored input and any BF16
weight copy. W2's output cast (after the bias addition for GPT-OSS) is in
the saved region, and combine also skips forward replay, so neither needs to
retain the routed output. Both gradient GEMMs still run.

An explicit `ActivationRematConfig` uses its normal region rules, including
`recompute_regions=["*w2*"]`. GPT-OSS's bias addition follows W2's
`grouped_mm` decision. Quantized and LoRA projections and experts with
output postprocessing keep their configured replay behavior.
