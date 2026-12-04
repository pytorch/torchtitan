# Reproducing K2-Horizon-3.7B on Terminal-Bench 2.1

`run.sh` does two jobs, with every setting in `model.env`:
1. launch vLLM 0.33.0 with `IFM/K2-Horizon-3.7B` @ `364e884e27fa` (context 262,144);
2. launch the eval: Harbor, Terminus 2, the repaired Terminal-Bench 2.1, 24 trials at once, then
   the score and a queueing check.

```bash
bash ../setup.sh
./run.sh --gpu 0 --label r1
for k in 1 2 3; do setsid -f ./run.sh --gpu $((k - 1)) --port $((8000 + k)) --label r$k > r$k.log 2>&1; done
```

The first line is once per host. The second runs one run on one GPU (serve, eval, stop). The third runs three
runs on three GPUs side by side. `./run.sh serve` and `./run.sh eval` run the two jobs separately.

Needs `--attention-backend ROCM_AITER_UNIFIED_ATTN` (in `model.env`): above a 128K context vLLM's default ROCm kernel is 4-6x slower. Uses the Terminus 2 variant in `terminus2_keep_empty_reasoning.py`, which sends the empty reasoning field the model's chat template requires, and a 3600 s per-call timeout. `TRIALS_AT_ONCE=24` is untested (88 overflowed two GPUs' KV cache), so check the queueing line; a run takes several waves, roughly 8 h.
