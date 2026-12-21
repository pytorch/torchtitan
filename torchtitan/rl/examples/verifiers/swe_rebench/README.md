# SWE-rebench V2.1 with Verifiers and TitanRL

This example trains a coding agent with TitanRL on the
[SWE-rebench V2.1 RL dataset](https://hub.harborframework.com/datasets/ibragim-badertdinov/swe-rebench-v2.1-rl):
GitHub issues from repositories in 20 languages. Each rollout is one attempt at one issue.
The model edits the repository through Verifiers' `bash` harness, in a container of the
issue's image. Every model call goes to TitanRL's generators, and the issue's held-out tests
grade the result. Verifiers runs the agent and the grading through the
[Verifiers bridge](../README.md).

> **Toy sandbox.** Local Docker keeps this example self-contained; it is not a sandbox
> for real training. Containers run untrusted task code on the controller host and, by
> default, share its network. For real training, plug in a mature sandbox as the
> Verifiers runtime (`runtime=` in the recipe). Do not use `SubprocessConfig`: it runs
> the agent on the host.

## How it works

V2.1 is a Harbor dataset, so the task is Verifiers' Harbor task, as in
[Terminal-Bench](../terminal_bench). [`taskset.py`](./taskset.py) adds partial credit, two
grading safeguards, and a train/validation split. One rollout:

```text
 rollout worker                                  task container
 --------------                                  --------------
 1. setup    delete /swebench_matterhorn  ---->   some images ship the reference solution there
             record HEAD                  <----   the commit the agent starts from
 2. agent    bash harness, model calls    ---->   the agent edits the repository
 3. grade    copy tests/ to /tests        ---->   (and delete /logs/verifier)
             git reset <start commit>     ---->   the index again holds the start commit
             bash /tests/test.sh          ---->   restore the test files, apply test.patch,
                                                  run the tests, grade.py -> report.json
             read report.json             <----   pass/fail of each expected test
 4. reward   fail_to_pass * (0.5 + 0.5 * pass_to_pass)
```

- **Reward.** `fail_to_pass` and `pass_to_pass` are the shares of the task's FAIL_TO_PASS
  and PASS_TO_PASS tests that pass. A partial fix earns partial credit, and breaking every
  PASS_TO_PASS test halves the reward. Validation scores the same way, so
  `validation_reward` is not V2.1's resolve rate. That rate is
  `validation_verifiers/metric/resolved/mean`: the share of graded validation rollouts
  with every listed test passing. A rollout that failed before grading is not in it.
- **Safeguards.** `test.sh` restores the test files from git's index, so without the reset a
  test file the agent committed would be graded. `test.sh` writes no report when the test
  patch fails to apply, so a report the agent left in `/logs/verifier` would be read as the
  grade; staging deletes it.
- **Not covered.** The tests run in the agent's container, so an agent can still change what
  they report, e.g. with a `conftest.py` the test patch doesn't touch. V2.1's own grading
  has the same gap.

| What | Where |
| --- | --- |
| Recipe: model, parallelism, generator, training loop, and the Verifiers setup (taskset, harness, Docker runtime, timeouts) | `torchtitan_recipes/rl/verifiers_swe_rebench.py` |
| Harbor task with partial credit, the split, and the filters | [`taskset.py`](./taskset.py) |
| Bridge: task dataset, rollout worker, generation server, trace to turns | [Verifiers integration](../README.md) |
| CPU tests | `tests/rl/unit_tests/cpu/test_verifiers_swe_rebench.py` |

## Run

Install the TorchTitan RL dependencies and this directory's `requirements.txt` in one
Python 3.12 environment, and let the user run Docker on the controller host. Then:

```bash
python -m torchtitan.rl.train \
  --module torchtitan_recipes.rl.verifiers_swe_rebench \
  --config rl_grpo_qwen35_9b_swe_rebench
```

The recipe trains Qwen3.5-9B on V2.1's Python tasks at 64K context on one 8-GPU host:
4 trainer GPUs (FSDP=4) and 4 one-GPU generators. It reads the checkpoint from
`./assets/hf/Qwen3.5-9B`. Each rollout in flight runs in its own container. Each task has
its own image (1-3.5 GB), and Verifiers removes the containers but not the images, so prune
images during long runs.

## Datasets

The taskset loads revision 3 of the V2.1 Harbor dataset (13,337 tasks), pinned in
`taskset.py`. Verifiers downloads it into `~/.cache/harbor` with the `harbor` CLI on first
use. Set the taskset's `dataset_dir` to read a local copy instead. Rollout workers read each
task's `tests/` from that directory, so every host that runs them needs it at the same path.

- **Languages.** 3,990 tasks are Python, 2,269 Go, 1,798 TypeScript, 1,687 JavaScript,
  1,129 Rust, and 2,464 in 15 other languages. `languages` keeps only some (`task.toml`'s
  `language`); the recipe keeps `["python"]`.
- **Split.** V2.1 has no split. `partition="train"` and `"validation"` split the projects by a
  hash of the project name: about 1 in 10 is validation, and a project stays on its side
  however the dataset is filtered. With `languages=["python"]`: 3,579 training tasks and 400
  validation tasks.
- **Quality flags.** Tasks that V2.1 flags `weak_f2p` (their FAIL_TO_PASS tests barely
  check the fix) are skipped.
- **Resources.** Every V2.1 `task.toml` asks for 6 CPUs, 24 GB of memory and 32 GB of disk.
  The recipe asks for 4, 8 and 10 (`resources`), so more sandboxes fit on a host. Raise memory
  if tests run out of it.

## If every reward is 0

- **Check the gold patch first.** Verifiers' `vf-validate` applies each task's gold patch
  and grades it (`--only-gold`); every task you train on should come out valid. The
  taskset is a local module, so register its alias before calling the CLI:

  ```bash
  python -c '
  import sys
  from torchtitan.rl.examples.verifiers.worker_setup import register_local_taskset_alias
  from verifiers.v1.cli.validate import main
  main([register_local_taskset_alias("torchtitan.rl.examples.verifiers.swe_rebench.taskset"), *sys.argv[1:]])
  ' --only-gold --runtime.type docker --taskset.languages '["python"]' \
    --taskset.tasks '["aio-libs__aiohttp-7889"]'
  ```

  The command checks one side of the split, `train` by default. A named task on the other
  side is an error that lists it: check those with `--taskset.partition validation`.
- **The run fails after 10 untrainable batches.** A group whose samples all get the same
  reward is dropped (`TrainingSampleBuilder.drop_zero_std_reward_groups`). The training batch
  builder raises "consecutive untrainable batches" after 10 in a row. Gold-check the tasks, and
  check that the model solves some of them, before a long run.
