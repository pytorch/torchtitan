# Model Port Test Coverage

Follow the [test rules](../../../rules/tests.md) and [test guide](../../../../tests/README.md).
In the design plan, name the silent regression each proposed test catches,
the gap in existing coverage, independent expected result, owning increment,
and hardware. Use a reduced flavor that still runs the new computation and
updates its state. Extend existing coverage first. Revisit the plan before
expensive validation and check which tests CI actually selects.

## Feature tests and combined training

- Use focused CPU cases for uncovered math and state transitions where
  possible. For example, check quantile balancing's updates and reset timing
  or compare new attention with an independent implementation. Use focused GPU
  checks when the relevant kernel or execution mode requires them.
- Run an end-to-end debug-model training test on real GPUs with the baseline
  parallelisms. The trainer checks that loss and grad_norm are finite. When
  gradient participation needs coverage, assert which parameters receive
  gradients or update in the integration test or an existing feature test.
  If the port adds parallelisms, extend the recipe to combine the in-scope axes
  where practical.
  Pick the cheapest lane and smallest rank count that exercise the features
  and collectives. Flash-Next's fused QSA with separate values and grouped KV
  heads needs SM100/SM103, so its FSDP2+EP2 case uses two GPUs in
  [b200.py](../../../../tests/integration_tests/b200.py).
- Register an importable recipe and confirm the suite, GPU type and count,
  mode and filters in the workflow. Set `use_real_pg=True` for cases that
  require real collectives, such as PP or checkpoint tests in a suite that
  also runs with fake process groups. Check model state updates when they are
  part of the tested feature.
- Compare the CI recipes against production defaults. For each disabled
  default, record why and name a test that exercises it on compatible hardware.
  Verify the named test runs in CI. For example, cover production
  `local_compile` regions with a non-golden test that exercises the affected
  training path and compares the affected outputs or state updates with an
  eager run on the same inputs.

### CUDA graph coverage

When the recipe supports graphs, add an early capture/replay check and extend the
training integration when it exercises the same path. Change inputs across
replays to exercise different routes, lookups, padding, or document lengths
at the same configured capacity. Check outputs and gradients where applicable.
For checkpoint resume, load into a fresh process, capture a new graph after
restore, and check replay and state updates. The B200 Flash-Next Dist-MoE
save/load case demonstrates capture in both runs.

## Numerical goldens

Use a small remote debug run on the selected CI hardware for a golden when
the path can be made exactly repeatable. Reuse a suitable integration recipe
or choose a narrower deterministic recipe that retains the important math.
If there is no repeatable eligible path, report the gap and retain behavior
coverage for the path.

### Select the recipe and initialization

Register one importable config with `golden_numerics_path`. The runner requires
`model.local_compile.regions = []` for goldens. Inventory dependencies that
can affect the result, including kernels, libraries, runtime, and input assets.
Pin their versions in the golden lane where supported. Keep optional code
installed from moving revisions off the golden path and cover it separately
with behavior checks. Flash-Next uses the default dispatcher in the golden and
tests Dist-MoE separately because the B200 lane installs it from `@main`.
When a required runtime such as PyTorch tracks nightlies, record the exact
resolved build and treat runtime updates as possible sources of drift.

Use `loss_compare_seed_config=None` (the default) for reproducible in-place
initialization on the test layout. Set a seed factory only if a real-PG recipe
needs a seed checkpoint for reproducible initialization. It must produce
equivalent weights in the runner's single-GPU launch without parallel transforms
or an optimizer layout that needs multiple GPUs. DistMuon can require EP even
when the seed runner disables parallelism. Fake-PG runs skip the seed checkpoint.

### Prove repeatability, then commit and replay

Match the selected CI lane's software and environment for export and replay,
including settings that affect kernel math. Run two independent jobs with fresh
state and separate output directories on the target hardware with the same mesh,
input order, and pinned versions. Use seed 42 and strict deterministic mode, with
`deterministic_warn_only` disabled. Use at least 10 optimizer steps for a new
golden. Check the expected steps, finite values, and bitwise equality of
full-precision loss and grad_norm at every step before committing a golden.
Check initialization too by recreating any generated seed checkpoint for each run.

When runs differ, check data and RNG state, routing ties, atomics, and collective
ordering. Timing-based Triton autotuning can pick different kernels across
runs. When divergence starts after resume, also compare compile guards and
shapes before and after loading. A vision encoder's compiled FlexAttention can
specialize differently for the first batch seen after restart. Diagnose the
first divergent operation before changing the recipe or accepting new values.

This two-GPU Flash-Next example uses the FP fusion setting from the
[B200 workflow](../../../../.github/workflows/integration_test_b200.yaml).
Adapt the suite, test, hardware, and execution mode to the target lane.

```bash
for run in run-a run-b; do
  TRITON_DEFAULT_FP_FUSION=1 python -m tests.integration_tests.run_tests \
    "outputs/golden-$run" --test_suite b200 --test_name qwen3_8_flash_next_fsdp \
    --execution_mode real_pg --gpu_arch_type cuda --gpu_arch b200 \
    --ngpu 2 --no-parallel --export-numerics || exit
done
cmp outputs/golden-run-{a,b}/real_pg/qwen3_8_flash_next_b200.txt
```

The runner exports both metrics under the output directory, using the golden
path relative to `tests/assets/losses/`. Put the verified file at its registered
path and rerun into a fresh directory with the same environment and the export
flag removed. Check that the log shows an exact comparison against the intended
file. Supply separate golden files for each applicable hardware and process
group mode. Use the runner's `{gpu_arch}` and `{execution_mode}` substitutions
if the entry runs in multiple environments. Fake-PG numerics only cover the
synthetic path.

Commit the small loss file with the generated header. Put publicly shareable
provenance (recipe, commit, hardware, software and data revisions, initialization,
and export/replay results) in the PR description. Keep logs and private job
identifiers out of committed files. Investigate unexpected drift before
regenerating affected goldens.
