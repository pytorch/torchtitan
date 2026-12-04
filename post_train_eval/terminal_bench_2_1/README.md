# Reproducing Terminal-Bench 2.1 (post_train_eval)

How to run post-trained models on Terminal-Bench 2.1, one self-contained folder per model. Each folder's `run.sh` does two
jobs: launch vLLM for that model, and launch the eval against it. Every setting is in the folder's `model.env`.

```text
terminal_bench_2_1/
├── env.sh, setup.sh          the environment: pins (vLLM 0.33.0, as in SkyRL @ 30535ce), paths, one-time host setup
├── pyproject.toml, uv.lock   the eval client: Harbor 0.27.0, LiteLLM (uv)
├── captured_env/             the host and exact package versions this setup was validated on
└── <model>/                  run.sh · model.env · README.md (+ the model's own extras, e.g. a chat template)
```

## Run

On a host with AMD Instinct GPUs (validated: MI355X; the ROCm user-space comes from pip, so the host needs only the
amdgpu driver), Linux, Python 3.12, outbound HTTPS and root for apt.

```bash
bash setup.sh
```

```bash
cd qwen3.5-9b && ./run.sh --gpu 0 --label r1
```

`setup.sh` (once per host) builds the vLLM venv, or restores it from `$PTE_VENV_TARBALL`, and the client venv. One run
uses one GPU: `run.sh` serves the model, runs Terminal-Bench 2.1, reruns infrastructure errors, prints the score and a
queueing check, and stops vLLM. Each model's README shows three runs side by side. `./run.sh serve` and `./run.sh eval`
run the two jobs separately.

Paths (`PTE_ROOT` local disk, `PTE_SHARED` persistent disk for jobs and the dataset) are in `env.sh`. Credentials:
`$PTE_SECRETS` holds `export DAYTONA_API_URL=...` and `export DAYTONA_API_KEY=...` for the Dune sandboxes (mode 600),
and the Llama models need `HF_TOKEN` with Meta access.

## Dataset

The repaired Terminal-Bench 2.1 ([wxzhengberkeley/terminal-bench-2.1-fixed](https://huggingface.co/datasets/wxzhengberkeley/terminal-bench-2.1-fixed)
@ `08f2bae0`, pinned in `env.sh`): upstream's reference solutions no longer pass on 8 of the 89 tasks because of
environment drift; `PATCHES.md` in the dataset lists the fixes. `run.sh eval` downloads it once.

## Rules

- **All 89 tasks count:** a trial without a valid reward is a fail (Harbor's own mean drops errored trials).
- **Infrastructure errors** (sandbox, download, connection) are rerun; the failed attempts are kept next to the job
  (`<job>.failed/`). Agent and verifier timeouts and parse failures are model outcomes and count.
- **A run counts only if the server did not queue:** at most 5% of 30-s samples may show waiting requests, because the
  2-hour task limit is wall-clock. `run.sh` prints this; if a run fails it, lower `TRIALS_AT_ONCE` in `model.env`.
- Every sampling value is sent explicitly on every call; `run.sh` refuses a `model.env` that leaves one empty.

## Gotchas

- **vLLM ROCm attention above a 128K context** falls back to a slow Triton kernel (decided at CUDA-graph capture), so
  long-context models pin `--attention-backend ROCM_AITER_UNIFIED_ATTN` in `VLLM_ARGS`. Same in vLLM v0.34.0 and main.
- **Harbor's retry and resume delete trial folders**, so `max_retries` is 0, failed attempts are copied out before a
  rerun, and a `--label` that already exists is refused.
- **Dune enforces declared CPU and disk** (Docker doesn't), and cuts a synchronous sandbox command at ~10 minutes.
- **Logprobs on vLLM ROCm returned invalid token ids** (SkyRL AMD notes): keep them off.

## Adding a model

Copy a model folder and set `model.env`: the HF repo at a pinned revision, the card's vLLM flags, every sampling
field from the card, and `TRIALS_AT_ONCE`. Then do one run and check that its queueing line says valid. Pre-train
checkpoints need a chat template file in the folder (`CHAT_TEMPLATE=plain_text.jinja`) and
`STOP_SEQUENCES='["\nUser:", "\nSystem:"]'`.
