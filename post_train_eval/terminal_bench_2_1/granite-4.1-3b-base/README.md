# Reproducing granite-4.1-3b-base on Terminal-Bench 2.1

`run.sh` does two jobs, with every setting in `model.env`:
1. launch vLLM 0.33.0 with `ibm-granite/granite-4.1-3b-base` @ `dacb9cb9157b` (context 131,072);
2. launch the eval: Harbor, Terminus 2, the repaired Terminal-Bench 2.1, 32 trials at once, then
   the score and a queueing check.

```bash
bash ../setup.sh
./run.sh --gpu 0 --label r1
for k in 1 2 3; do setsid -f ./run.sh --gpu $((k - 1)) --port $((8000 + k)) --label r$k > r$k.log 2>&1; done
```

The first line is once per host. The second runs one run on one GPU (serve, eval, stop). The third runs three
runs on three GPUs side by side. `./run.sh serve` and `./run.sh eval` run the two jobs separately.

Pre-train checkpoint of Granite 4.2 3B: served with the plain-text prompt format in `plain_text.jinja` and the stop sequences in `model.env`. `TRIALS_AT_ONCE=32` is untested (44 queued), so check the queueing line `run.sh` prints. A run takes about 5 h (estimate).
