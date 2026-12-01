# Sample-mean GPU admission fixture

`sample_mean_admission.py` is an explicit standalone probe, not an automatically
collected GPU test. **Preparing the fixture or passing its CPU self-test does not
admit training.** The parent owns allocation, launch, artifact publication and
interpretation of the eventual GPU result.

## What a successful GPU run establishes

- One host, **four real NCCL/FSDP ranks**, DP-shard 4, TP1/CP1/PP1/EP1.
- A tiny FP32 embedding/projection/norm/linear-head model; FP32 and BF16 **scored
  logits**. This is not a production BF16 decoder or NVFP4 expert-kernel test.
- Two microbatches per optimizer-batch probe, with eight actual chunked head/loss
  backward passes per microbatch. FSDP automatic gradient averaging is disabled
  exactly as in Titan's global-normalization path.
- Real Inductor `local_compile("loss")`, then actual physical CUDA graph capture
  and repeated replay. Missing capture, fallback, re-entering Python, recompiling,
  or changing captured input storage fails the run.
- CUDA `loss_weights[2,128]` and scalar int64 `global_loss_sample_count` are replay
  inputs. Cases have eligible counts **8, 2, 8, 3, 0, 8**. The second case leaves
  rank 0's numerator/weights/mask unchanged while changing the global denominator.
- Every packed/moved input, shifted label, advantage, loss mask, generator
  reference (including NaN and signed infinities), position, padding mask and
  weight is checked against its raw TrainingSample before reference substitution.
  Both microbatch count scalars and the global token count are checked against
  raw eligible/valid counts. The sample oracle rebuilds its entire numerator and
  denominator from raw samples and consumes no packed payload.
- All metric key sets must match: sample-mode `loss/mean` matches the raw oracle;
  every other diagnostic matches current-token-mode normalization with FP32
  reduction tolerance `rtol=3e-5, atol=3e-6` for both score dtypes. Zero eligibility
  and missing/invalid references are included. Token-default controls stay byte-exact.
- DAPO and the SHA-verified external
  `mast_rl.single_update_proximal.SingleUpdateProximalLoss`. The consumer uses
  deliberately disagreeing rollout references while its proximal ratio remains
  one, with a nonzero derivative.
- Token-default loss, metrics, full reduced gradients and grad norm compare
  **byte-for-byte** against the real pinned f895 policy scorer/normalizer and
  unchanged DAPO/consumer surrogates. Both use the current chunk/FSDP harness;
  this is not an old full-engine or old-model checkpoint comparison.
- Sample mean compares to an independent whole-TrainingSample unsharded oracle,
  not to the old token-mean loss value. Fixed score-dtype tolerances are recorded
  in the code. The valid unequal-length case must change loss and gradients
  relative to token mean.

This does **not** qualify other DP sizes, HSDP, TP/CP/PP combinations, production
model mixed precision, optimizer/checkpoint behavior, V19 reward convergence,
NVFP4 kernels, or live Monarch RDMA. The toy model uses no optimizer updates.

## Required input assets

Publish these two files as input assets; keep their `.py` extensions. The fixture
checks hashes and refuses a mismatched asset. Do not edit the consumer file.

| Asset | Required source | SHA256 |
|---|---|---|
| `policy_gradient_f895.py` | `f89543252bf40734aba56de4bd523853e584d42f:torchtitan/rl/trainer/losses/policy_gradient.py` | `e260df4cfb1eb49c1932378a70595a8943cad9824d0a5d7d3bd33adb549bc500` |
| `single_update_proximal.py` | Read-only pinned/current `fb/mast_rl/single_update_proximal.py` | `597600a38251cb191b4467024815abb6fad704ef84b62fa43b559d31ce234ec2` |

The current DAPO source must also retain SHA256
`bdf21a8c4dcc4481748a310cb803d7dd6fd1081272017a97f54f4a4825804736`.
The baseline module is loaded in an isolated namespace; no imports are stubbed
or rebound, and no test AST is extracted. Before-token subclasses retain the
actual consumer's `super()` calls while using the pinned pre-change policy call.

Example **artifact setup**, performed by the parent on its source checkout:

```bash
# W is the published fixture/source tree; OUT is a fresh user-owned directory.
mkdir -m 700 "$OUT"
mkdir -m 700 "$OUT/assets" "$OUT/driver-tmp" "$OUT/driver-inductor" \
  "$OUT/driver-triton" "$OUT/driver-cuda" "$OUT/elastic"
git -C "$W" show \
  f89543252bf40734aba56de4bd523853e584d42f:torchtitan/rl/trainer/losses/policy_gradient.py \
  > "$OUT/assets/policy_gradient_f895.py"
cp /data/users/vasiliy/fbsource/fbcode/pytorch/torchtitan/fb/mast_rl/single_update_proximal.py \
  "$OUT/assets/single_update_proximal.py"
sha256sum "$OUT/assets/"*.py
```

On MAST, download/publish those exact assets into the owned output directory
instead of requiring Git history or the fbsource checkout on the controller.
The fixture must remain in its published source tree, and `PYTHONPATH` must point
to that same tree. `P` below is that job's governed Python executable with the
matching Torch/Titan/FSDP/CUDA graph APIs; no package installation is needed.

## Native command (parent only; do not run during preparation)

Use the four **allocated** GPU ordinals. The fixture requires exactly four
visible NVIDIA GPUs and BF16 support.

```bash
PYTHONDONTWRITEBYTECODE=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
TMPDIR="$OUT/driver-tmp" \
TORCHINDUCTOR_CACHE_DIR="$OUT/driver-inductor" \
TRITON_CACHE_DIR="$OUT/driver-triton" CUDA_CACHE_PATH="$OUT/driver-cuda" \
PYTHONPATH="$W" \
"$P" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
  --log-dir="$OUT/elastic" \
  "$W/tests/rl/unit_tests/gpu/sample_mean_admission.py" \
  --output-dir="$OUT" \
  --baseline-policy-file="$OUT/assets/policy_gradient_f895.py" \
  --consumer-file="$OUT/assets/single_update_proximal.py" \
  --timeout-seconds=180
```

The controller/driver cache paths above are owned. Each rank redirects import,
compiler, Triton, CUDA driver, debug and temporary caches to its own directories
under `OUT`, before the relevant work. Bytecode writing is disabled for read-only
assets. A fresh output directory is mandatory; old rank evidence is never reused.
No production/training dataset writes occur.

A successful run has process exit 0 and `OUT/result.json` with
`status="passed"`, `gpu_validation_passed=true`, complete matching source hashes
and all four rank verdicts. It still sets `production_model_admitted=false`.
Any missing/incomplete verdict, nonzero process exit, `failure.json`, or absent
final result is **not a pass**. Failures preserve rank-local JSON and traceback;
a rank dying during a collective can leave the global result incomplete, which
is deliberately fail-closed. No polling or retry loop is included.

## CPU-only preparation check

Use a separate fresh output directory and the same published assets:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH="$W" "$P" "$W/tests/rl/unit_tests/gpu/sample_mean_admission.py" \
  --cpu-self-test --output-dir="$CPU_OUT" \
  --baseline-policy-file="$OUT/assets/policy_gradient_f895.py" \
  --consumer-file="$OUT/assets/single_update_proximal.py"
```

The six CPU helper methods cover raw counts/rank0 numerator stability,
FP32/BF16 eager token-baseline and raw sample-oracle checks, all metric
normalization/key sets, the actual consumer's proximal value/derivative, and
fail-closed rank aggregation. Negative subcases corrupt input/labels, masks,
advantages, finite/NaN/signed-infinite references, padding, positions, weights,
the second microbatch scalar and token count; separate negatives corrupt a
metric denominator, objective metric, key sets and finiteness. Every corruption
must fail before being treated as numerical evidence. The JSON explicitly
says `gpu_executed=false` and `gpu_validation_passed=false`.

## Planned footprint

Four GPUs/processes; vocabulary 32, hidden width 16, 128 tokens/rank/microbatch;
12 small physical graphs per rank (two score dtypes x two loss families x three
modes), one compiler worker per rank. No optimizer, checkpoint, attention, MoE,
rollout generation, or live RDMA service. Model/gradient payloads are small;
CUDA/NCCL/Inductor overhead dominates. GPU peak allocation is reported by the
actual run and is **unmeasured during preparation**; allow roughly 2 GiB/GPU as
an estimate, not a demonstrated bound. The parent must still use a fresh census
and its launch budget before executing the command.
