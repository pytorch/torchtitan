# Model Enablement Checkpoints

Keep the records in the port plan or PR description. Review the design before
implementing and update decisions and evidence when the design or recipe changes.

## Design before implementation

- Inventory components and parameter groups. Record how each is implemented,
  logical shapes and storage layout, dtype, initialization and sharing, state
  ownership, checkpoint mapping, and optimizer and trainability policy. Follow
  the model report when available and justify assignments such as Muon versus
  AdamW from the parameter's role and layout.
- Search shared components, other model packages, and upstream libraries for the
  algorithm. Compare individual functions as well as classes. Record candidate
  symbols and paths, what can be reused, and why any new code is needed. Extract
  only the shared primitive when both models can use it. Keep model-specific
  code in its model package and follow the
  [design rules](../../../rules/design.md) for placement and affected callers.
- For eager/reference attention, use the compatible attn-gym reference API when
  available. Start with `torchtitan/models/common/attn_gym.py` and sibling calls.
  Check layout, masks, scaling, auxiliary outputs, and backward support. Record
  any gap before implementing new attention math. For example, inspect DeepSeek
  V4's index selection and loss separately from its compressor and sink.
- Record each hardware-dependent feature's supported device and minimum GPU
  capability, including the selected backend and dtype. Pick the smallest CI
  suite and topology that exercise it. Raise `ValueError` at config validation
  for unsupported hardware when the target is known. Resolve device capabilities
  at recipe build or validation without making CPU config inspection require a GPU.
- For each parameter outside FSDP, record the owning mesh axes and process
  group, weight and gradient placements and reductions, optimizer state, and
  incompatible FSDP options such as offload or deferred reduction. Identify
  the owning PP stage when supported, include its rank-local memory in the
  budget, and describe how native checkpoints restore or reshard parameters
  and optimizer state across supported layouts.

Review the [test plan](test_coverage.md) with the design.

### CUDA graphs

For graph support, inventory shapes, host reads, and collective sizes that
depend on input data before coding. Include routing, table lookups, and sparse
attention metadata. Plan fixed-capacity buffers and device-side masks or counts
where needed, with an explicit capacity bound and overflow behavior. Specify
which tensors are refreshed in place before each replay and which storage must
stay stable. Put capture and replay in the early [test plan](test_coverage.md#cuda-graph-coverage).

## Estimate and measure training memory

Estimate peak per rank for the intended recipe, including sequence length,
microbatch size, mesh, dtype, optimizer, compile, and remat. Account for
parameters and buffers, gradients, optimizer moments and master weights,
transient FSDP gathers and copies, tensors saved for backward, activations
between PP stages, workspaces, communication, and graph pools where used.
Count shared storage once and account for overlapping lifetimes and headroom.
Check scaling with sequence length and the worst PP stage.

Inspect saved tensors on reduced inputs to find retained copies and unexpected
scaling before large runs. When supported, dry-run logical ranks with the
[fake distributed backend](../../fake_distributed_backend/SKILL.md) before
reserving the full topology. Fake communication can check storage ownership
and allocation. Real collectives, transport allocations, and throughput
require a real run.

Before claiming the recipe fits or launching long training, measure at least
one short real run on the intended topology. Include forward, backward,
optimizer state allocation, and steady-state steps after compile or graph
warmup. Compare peak allocated and reserved memory on the worst rank with the
estimate and budget. Explain any material difference.

## Simplify before large validation runs

Review new wrappers, overrides, files, and shared APIs against the existing
alternatives. Try ordinary module composition before custom autograd and check
what it retains for backward. Preserve relevant compile decorators, remat
annotations, sharding, and lifecycle hooks when overriding methods.

## Run the training baseline

Choose a supported non-debug model flavor that exercises the intended training
path. A smaller size from the model family qualifies when it covers that path.
Validate the chosen flavor on its planned hardware topology.

After the short memory check, run the agreed baseline recipe on real GPUs
through its final planned optimizer step. Use representative data and the
intended training features. Record the recipe, hardware, layout, completed
steps, and loss. Include checkpoint save and resume when the baseline requires
them.

If all suitable non-debug flavors exceed the available hardware, record the
intended flavor and topology, the limiting resource, and which checks remain
unverified. Run a representative debug recipe on real GPUs in this case. The
[end-to-end debug-model test](test_coverage.md#feature-tests-and-combined-training)
can supply the run evidence when it uses that recipe.

### Distributed lifecycle cases

- Define expected gradient participation, including ranks with empty work. Use
  graph-connected zeros when required by the collective contract. Freeze
  parameters that have no remaining objective consistently across ranks, and
  preserve gradients for parameters shared with active objectives.
- Check auxiliary losses and balancing statistics through trainer and optimizer
  boundaries. Verify accumulation, updates, resets, evaluation, and that remat
  does not count statistics twice.
- Match packed inputs with documents run separately. Verify position and
  recurrence resets, masks, modality metadata, and loss normalization across
  ranks. For PP, exercise splits that use cross-stage state, its gradient path,
  and cleanup between microbatches, optimizer steps, and evaluation.

## Qualify and review each PR

Record actual base and head, prerequisites, supported features and parallelisms,
completion criteria, and evidence. Qualify the current increment on that base.
Link surviving evidence from previous increments and rerun affected checks when
code or prerequisites change. Mark unavailable checks as pending.

Run `pre-commit run --all-files` before local [pr-review](../../pr-review/SKILL.md).
Supply `git diff <base>...<head>` and `git log <base>..<head>` as review input,
using the immediate parent for a stacked PR. Revise and rerun review on each
changed increment and any dependent PR whose base changed. Finish when the
current versions have local approval, no open must-fix findings, and passing
required checks. Prepare descriptions with [pr-description](../../pr-description/SKILL.md)
and follow [repository approval rules](../../../CLAUDE.md#pr-expectations)
before submitting the PR or stack upstream.
