---
name: add_model
description: Add or port a model to TorchTitan using shared components, model flavors, Python recipes, forward parity, CPU feature tests, parallelism validation, numerical goldens, and local PR review. Use when the user requests a new model or invokes /add_model.
---

# Adding a Model to TorchTitan

## Before starting

The baseline is FSDP+EP for MoE models and FSDP for dense models. If the request
leaves the scope open, ask which additional parallelisms the port should
support, if any. Record the answer and any requested performance or scale work
beyond the baseline.

## Step 1: Review the design

Identify the variant and training and inference paths. Use
[numerical parity](references/numerical_parity.md) to pin a reference and HF
assets. Review and record the design, hardware requirements, memory estimate,
and test plan using the [enablement checkpoints](references/enablement_checkpoints.md).

Plan the baseline PR. Identify any prerequisite fixes and agree on the model
flavor, recipe, hardware topology, and training steps during the design review.

## Step 2: Implement and validate the baseline

Follow [CLAUDE.md](../../CLAUDE.md), [the applicable rules](../../rules/),
and the [model guide](../../../torchtitan/models/README.md) for placement,
flavors, component APIs, initialization, and checkpoint adapters. Use the
reviewed reuse plan for new computation and keep the debug flavor representative
of the features being enabled. Reuse existing attention and remat integrations.

Follow [numerical parity](references/numerical_parity.md) for component and model
forward comparisons, routing, and checkpoint compatibility. Complete the
[pre-validation checkpoints](references/enablement_checkpoints.md#simplify-before-large-validation-runs).

Use Python recipes and the [config guide](../../../torchtitan/config/README.md).
Build the model config for the recipe's parallelism. Measure memory, complete the
[baseline training run](references/enablement_checkpoints.md#run-the-training-baseline)
with a non-debug flavor when a suitable size fits the available hardware, and
verify its [numerics](references/numerical_parity.md#compare-across-parallelisms).

## Step 3: Validate the CI recipes

Follow [test coverage](references/test_coverage.md) for feature tests, real-GPU
training, production defaults, and golden registration. Keep broader analysis
out of the test suite.

## Step 4: Review the baseline PR

Run the required lint and review workflow in the
[enablement checkpoints](references/enablement_checkpoints.md#qualify-and-review-each-pr).
Apply the same workflow to any prerequisite or follow-up PRs.

## Optional follow-ups

Stack follow-up PRs only when a dependent change needs review before its parent
PR lands.

- Add the requested parallelisms in working increments. TP+SP, then PP, then
  CP is a starting order. Adjust it to the model's dependencies. Extend the
  offline numerical comparisons and CI coverage for each increment.
- For requested scale validation beyond the baseline, run the agreed recipe at
  the larger model size or target topology. Record the recipe, hardware,
  launcher, software, data, completed steps, results, and untested combinations
  in the relevant PR.
- After qualifying the recipe at the target model size and topology, follow
  [performance validation](references/performance.md) to benchmark it and
  verify any requested optimizations.

## Baseline PR checklist

- [ ] Design and validation records cover the scope of the PR.
- [ ] The end-to-end baseline run, memory measurements, numerical parity, and
      checkpoint checks meet the agreed criteria.
- [ ] CI exercises the intended features and hardware. Golden coverage or its
      limitation is recorded.
- [ ] Required local checks and review pass.
