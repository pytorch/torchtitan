# Numerical Parity

## Pin the reference and inputs

Choose a reference that implements the variant and the path being checked.
Candidates include Hugging Face Transformers, the model author's code,
Megatron-LM/Megatron Core, vLLM, and SGLang. Pin the reference code and prefer
the official open weights on HF when available. Use the immutable revision for
the weights, tokenizer, processor, and chat template (including any standalone
`chat_template.jinja`). Pin separate revisions if they come from different
repositories. Verify the rendered training or inference prompt and token IDs
under TorchTitan's renderer. Jinja extensions such as `{% generation %}` can
differ across renderers and template revisions.

Use the same checkpoint, inputs, masks, positions, packing, padding, dtype,
mode, and backend settings. Record any intentional differences. For vLLM or
SGLang also match prefill/decode, quantization, and KV-cache state. Use the
[checkpoint conversion tools](../../../../scripts/checkpoint_conversion/README.md)
when needed. Start with
[numerical_tests_example.py](../../../../scripts/checkpoint_conversion/numerical_tests_example.py)
or a tracked family-specific comparison in that directory.

## Compare components and the model

- Start with an unsharded config and high precision where supported. Check
  individual components, one block, any encoder/projector, then the whole model.
  Compare forward in eval and training where supported. Include normalized
  loss and auxiliary objectives when the reference exposes matching values.
  Keep an independent model comparison even when the eager attention path uses
  an upstream reference primitive.
- Check shapes, finite values, and tensor errors with explicit absolute and
  relative tolerances justified by dtype, magnitude, and accumulation. Use
  higher precision and a same-dtype eager baseline to calibrate. For logits,
  KL divergence, cosine similarity, and top-k agreement supplement direct
  errors. Softmax can hide a constant shift in logits.
- For MoE, compare router scores, bias, selected expert IDs and mixing weights,
  and check the margin around the top-k cutoff. A separate run with reference
  expert IDs can isolate expert math. Report normal learned routing too. If
  weights are overridden, check the bypassed router outputs separately.
- Verify HF import/export and a current native save/load round trip. Include
  persistent buffers, tied parameters, and relevant optimizer moments. For
  nonstandard layouts, compare logical rows/slices and optimizer state after
  reload, including any supported reshard. Compare the next optimizer step
  with an uninterrupted run under matched settings. Check initialization and
  tied storage after materialization and loading. Watch for dtype conversions
  on complex RoPE buffers and differences in norm offsets or QKV layouts.

## Compare across parallelisms

Use real communication for the distributed baseline. Compare evaluation outputs,
recorded training metrics, and state against a validated TorchTitan layout
when available, such as an unsharded run. If the port adds parallelisms,
extend the offline matrix to cover the new layouts and important combinations.
Match the logical checkpoint, effective batch, loss normalization, microbatch
accumulation, and optimizer and scheduler state. Investigate large differences
in grad_norm using the actual reduction and accumulation contract. For
computation changes, include convergence on representative data.

For non-computation changes under identical hardware and parallelism, use
`scripts/loss_compare.py <base> <head> --metrics=loss,grad_norm --assert-equal`
with matching recipes and GPU counts. Compare full-precision TensorBoard
metrics with seed 42 and strict determinism. Pass `--no-seed-checkpoint` when
both runs reproducibly initialize to the same weights on the test layout.
The script defaults to a single-GPU seed run using the baseline recipe. If
that recipe needs multiple GPUs, select an equivalent
[seed recipe](test_coverage.md#select-the-recipe-and-initialization) with
`--seed-module` and `--seed-config`.
Different layouts or external implementations usually need justified tolerances.
See [numerics_debugging](../../numerics_debugging/SKILL.md) to localize drift.

Keep the evidence compact. Record component or model, mode, reference revision,
recipe and layout, checked tensors and tolerances, and result or pending reason.
Commit only fixtures used by tests. Keep comparison reports, scripts specific
to the offline matrix, and traces out of the PR diff, and summarize numerical
evidence in the PR description.
