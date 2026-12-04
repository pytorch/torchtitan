# Reproducing Llama-3.2-3B on Terminal-Bench 2.1

`run.sh` does two jobs, with every setting in `model.env`:
1. launch vLLM 0.33.0 with `meta-llama/Llama-3.2-3B` @ `13afe5124825` (context 131,072);
2. launch the eval: Harbor, Terminus 2, the repaired Terminal-Bench 2.1, 32 trials at once, then
   the score and a queueing check.

```bash
bash ../setup.sh
./run.sh --gpu 0 --label r1
for k in 1 2 3; do setsid -f ./run.sh --gpu $((k - 1)) --port $((8000 + k)) --label r$k > r$k.log 2>&1; done
```

The first line is once per host. The second runs one run on one GPU (serve, eval, stop). The third runs three
runs on three GPUs side by side. `./run.sh serve` and `./run.sh eval` run the two jobs separately.

Gated weights: `HF_TOKEN` must have Meta's Llama 3.2 access. Pre-train checkpoint: served with the plain-text prompt format in `plain_text.jinja` and the stop sequences in `model.env`. A run takes about 3 h.
