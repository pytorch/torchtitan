# Reproducing Qwen3.5-2B on Terminal-Bench 2.1

`run.sh` does two jobs, with every setting in `model.env`:
1. launch vLLM 0.33.0 with `Qwen/Qwen3.5-2B` @ `15852e8c1636` (context 262,144);
2. launch the eval: Harbor, Terminus 2, the repaired Terminal-Bench 2.1, 88 trials at once, then
   the score and a queueing check.

```bash
bash ../setup.sh
./run.sh --gpu 0 --label r1
for k in 1 2 3; do setsid -f ./run.sh --gpu $((k - 1)) --port $((8000 + k)) --label r$k > r$k.log 2>&1; done
```

The first line is once per host. The second runs one run on one GPU (serve, eval, stop). The third runs three
runs on three GPUs side by side. `./run.sh serve` and `./run.sh eval` run the two jobs separately.

The model tends to loop toward the 250-turn cap, so a run takes about 4-5 h.
