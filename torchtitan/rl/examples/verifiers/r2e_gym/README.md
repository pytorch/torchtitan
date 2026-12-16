# R2E-Gym + OpenHands CodeActAgent on TitanRL

This example runs the R2E-Gym SWE splits (700 train / 251 val) with the 5-tool
OpenHands CodeActAgent harness on TitanRL via Verifiers 0.5.0 (`verifiers.v1`).

## What is included

- `taskset.py`: `R2EGymTaskset` and `R2EGymTask`. Loads the MLPerf R2E-Gym JSONL
  splits (`benchmark_r2e_gym_easy_train.jsonl`, 700 tasks;
  `benchmark_r2e_gym_easy_val.jsonl`, 251 tasks), hides `/testbed/run_tests.sh`,
  `/r2e_tests`, and test metadata from the container in `setup()`, and restores
  and runs `/root/run_tests.sh` offline in `@vf.reward resolved` using
  `parse_log_pytest`.
- `harness.py`: `OpenHandsCodeActHarness`, an in-process Verifiers v1 harness
  implementing the 5 MLPerf OpenHands CodeActAgent tools (`execute_bash`,
  `think`, `finish`, `task_tracker`, `str_replace_editor`). It runs inside the
  rollout worker process, calls Verifiers' loopback interception server, and
  executes container operations through `runtime.run` / `runtime.read` /
  `runtime.write` with zero in-container network egress.
- `prompts/`: prompt templates (`system_prompt.j2`, `user_prompt.j2`,
  `security_risk_assessment.j2`) and tool schemas (`tools.json`).
- `torchtitan_recipes/rl/verifiers_r2e_gym.py`: verified `main`-compatible Qwen3.5
  recipes (`rl_grpo_qwen3_5_35b_a3b_r2e_gym` on 32 GPUs and
  `rl_grpo_qwen3_5_397b_a17b_r2e_gym` on 64 GPUs).

## Dataset setup

Download the MLPerf v6.1 R2E-Gym splits from MLCommons:

```bash
mkdir -p ./assets/mlperf_r2e_gym
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) \
  -d ./assets/mlperf_r2e_gym \
  https://training.mlcommons-storage.org/metadata/benchmark-r2e-gym-easy.uri
```

Expected SHA-256 checksums:

- `benchmark_r2e_gym_easy_train.jsonl` (700 rows):
  `e772af09599270ab16a04ccbbcef395bcb2929607f050478033a84b087a606fc`
- `benchmark_r2e_gym_easy_val.jsonl` (251 rows):
  `2d5bddf717afb4389510a7d197f26ce5eb7f610aab4b20d6af6e0150de6f2c79`

## Run

Install the optional dependencies alongside `torchtitan/rl/requirements.txt`:

```bash
pip install -r torchtitan/rl/examples/verifiers/r2e_gym/requirements.txt
```

Stage the Qwen3.5 checkpoint under `./assets/hf/Qwen3.5-35B-A3B` and the JSONL splits
under `./assets/mlperf_r2e_gym/`, then launch:

```bash
python -m torchtitan.rl.train \
  --module torchtitan_recipes.rl.verifiers_r2e_gym \
  --config rl_grpo_qwen3_5_35b_a3b_r2e_gym
```

There is no CLI flag for dataset or checkpoint paths; edit `hf_assets_path`,
`DEFAULT_TRAIN_JSONL`, and `DEFAULT_VAL_JSONL` in
`torchtitan_recipes/rl/verifiers_r2e_gym.py` to use other paths.

> Note: `OpenHandsCodeActHarness` and `R2EGymTaskset` have been validated end-to-end
> on OCI container runtimes; the default `vf.DockerConfig()` runtime path has only
> been unit-tested against Verifiers' `EgressProxy` (not yet run end-to-end on a
> local Docker daemon).

## Differences from the MLPerf reference

- **Shell persistence:** `execute_bash` tracks `cwd` across calls, but each call
  runs in a fresh `bash -c` process rather than a persistent PTY/tmux session, so
  `export`ed variables and background jobs do not persist across calls. Calls with
  `is_input=true` return a message instructing the agent to run a fresh command,
  and the tool text's 10 s soft timeout behaves as a 60 s hard timeout.
- **Single-container grading:** `setup()` snapshots and removes `run_tests.sh`
  and `r2e_tests` into host memory, then `resolved()` restores and invokes
  `/usr/bin/timeout ... /bin/bash /root/run_tests.sh` in the same container
  instead of extracting a git diff into a second container. Note: single-container
  grading still trusts the agent-writable `/testbed/.venv` site-packages.
- **Policy loss & sampling on `main`:** on `main` today, the recipes train with
  `DAPOLoss(ratio_clip_low=0.2, ratio_clip_high=0.28)`, group-mean GRPO advantages
  (`AdvantageEstimator(should_std_normalize=True)`), overlong rollouts kept in the batch,
  and validation `top_p=1.0`. Full MLPerf Closed parity flips on the standalone PRs
  tracked inline (`#6812` leave-one-out advantage, `#6811` overlong masking,
  `#6813` validation `top_p=0.95`, `#6810` sequence-level IS masking, `#6808` DP>1
  result reader, `#6809` frozen-param sync).
- **Validation schedule:** MLPerf evaluates checkpoints offline (from step 18 at
  GBS 256, or step 10 at GBS 512); `rl_grpo_qwen3_5_35b_a3b_r2e_gym` runs
  overlapped `pass@4` validation every 10 steps, while
  `rl_grpo_qwen3_5_397b_a17b_r2e_gym` validates once after its last step.
- **MoE router gate:** `rl_grpo_qwen3_5_35b_a3b_r2e_gym` and
  `rl_grpo_qwen3_5_397b_a17b_r2e_gym` follow TitanRL's RL default
  (`build_rl_model_configs` freezes `expert_bias` and removes `aux_loss`,
  keeping `router.freeze_gate=False`). MLPerf's reference sets
  `freeze_moe_router: true`; override `moe.router.freeze_gate = True` if exact
  router freezing is needed (for `397B-A17B`, also set
  `generator.checkpointer = CheckpointManager.Config(initial_load_in_hf=True)`
  so frozen gates load on generators).
- **Prefix KV cache across weight loads:** `rl_grpo_qwen3_5_397b_a17b_r2e_gym`
  keeps generator KV across weight loads
  (`reset_kv_cache_on_model_state_dict_load=False`), whereas the MLPerf
  reference resets its prefix cache each step.

## Provenance

- Prompt templates (`prompts/*.j2`) and tool schemas (`prompts/tools.json`):
  adapted from the MLPerf Training v6.1 `qwen35_397b_grpo` reference
  (`mlcommons/training` @ `e309244f7f81`, `llm_post_training/README.md`, Apache-2.0)
  and its pinned upstream sources `NVIDIA-NeMo/Gym` (`610a08ab5fe9`, `0.4.0rc0`,
  Apache-2.0) and `sdevare-nv/nv-OpenHands` (`0d766ad06b2b`, MIT).
- Pytest log parsing (`parse_log_pytest`, `decolor_dict_keys`): adapted from
  `R2E-Gym/R2E-Gym` @ `0d94c4eb` (`src/r2egym/repo_analysis/execution_log_parser.py`,
  MIT).
