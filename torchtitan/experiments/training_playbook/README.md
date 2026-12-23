# Training Playbook: Rank Parallelism Configs Before the Hero Run

A performance model for one training step, from memory to step time, and a
search that uses it to rank parallelism configs. It formalizes the method of
the post [What Is the Fastest Way to Train Kimi K3 on 512
GB300s?](https://anijain2305.github.io/posts/kimi-k3-roofline/). Everything
runs on one machine: the weights on the meta device, the activations under
`FakeTensorMode`, the latency from formulas and a cluster file.

```
   model config + recipe                     cluster file (cluster/gb300.json)
          |                                          |
  1. weights:     ShardingConfig walk                |
                  (memory/params.py, weights.py)     |
  2. activations: FakeTensorMode stash, cheapest     |
                  remat setting that fits            |
                  (memory/activations.py, fit.py)    |
  3. latency:     per-layer compute (model plug-in) + comm bytes x cluster
                  + overlap penalties + PP simulation (latency/)
  4. rank:        enumerate -> fit -> step time -> report (search.py)
```

## The Four Steps

1. **Weights** (`memory/params.py`, `memory/weights.py`). Build the model on
   the meta device and record each parameter: routed expert or dense, and
   TP-sharded or whole, both read from its `ShardingConfig` placements; its
   optimizer from the recipe's `OptimizersContainer` patterns. The weight
   footprint per GPU is the persistent state (master weights, gradients,
   optimizer state, per ZeRO stage) plus the working set (compute weights and
   unsharded gradients): ZeRO-1 (under PP) keeps the stage's whole, ZeRO-3
   two FSDP units in flight. EP is carved from the stage's GPUs, TP has its
   own axis, PP holds one stage.
2. **Activations** (`memory/activations.py`, `memory/fit.py`). One forward +
   loss of the full-size model under `FakeTensorMode`, with the model's
   `local_compile` regions on a fake-tensor backend and the recipe's remat
   policy, under a `torch_remat` saved-tensor hook: every stashed storage,
   deduplicated, billed to the module that saved it. A config's peak is its
   weights + the in-flight share of the stash (1 without PP; on PP rank 0,
   the schedule's microbatches in flight x the layers per chunk) + extras
   (recompute working set, loss, allocator slack). The fit tries
   `no remat -> default remat -> full remat` and picks the first
   setting that fits.
3. **Latency** (`latency/`). Per-layer forward / backward compute comes from
   a model plug-in (`latency.step.ModelCosts`). Communication comes from
   generic formulas: FSDP gathers each layer's dense parameters (TP-sharded
   at `1 / tp`) and each EP rank's experts; EP moves
   `tokens x top-k x dispatch width`; TP (sequence parallel) gathers and
   reduce-scatters `tokens x dim` around attention and the feed-forward; CP
   and the PP hop payload are model hooks. Collective times come from the
   cluster file: NCCL's measured bus bandwidth at the message size on
   NVLink, and the group's NICs across NVLink domains. A collective
   overlapping compute slows both down (measured factors). PP is an event
   simulation of 1F1B / Interleaved 1F1B.
4. **Rank** (`search.py`). Enumerate PP / VPP / CP / TP / EP / sequences per
   microbatch under TorchTitan's constraints, fit each config, time the ones
   that fit, and rank them by step time.

## Example: DeepSeek-V3 671B on 512 GB300s

`examples/deepseek_v3/explore.py` runs the playbook on the verified 671B
Dist-MoE bf16 recipe (`deepseek_v3_671b_dist_moe_bf16`): the model config,
optimizer, precision and batch all come from it. On top of that it uses the
generic weight walk, the fake-tensor stash (no remat, default remat, full
remat) and `latency/roofline.py`, which times layers from FLOPs and bytes at
assumed kernel efficiencies.

```bash
python -m torchtitan.experiments.training_playbook.examples.deepseek_v3.explore
```

At the verified 671B recipe's batch (512 GPUs, 4K sequences, 63M tokens per
step), 480 configs fit. It takes about a minute on one GPU:

| Rank | Config | Remat | Step | tok/s/GPU |
|---|---|---|---|---|
| 1 | PP 2 v=4, EP 64 | none | 28.4 s | 4,326 |
| 2 | PP 2 v=2, EP 64 | none | 28.5 s | 4,314 |
| 3 | PP 2 1F1B, EP 64 | none | 28.7 s | 4,283 |
| 4 | PP 4 v=4, EP 64 | none | 29.2 s | 4,214 |

The recipe's own config (PP 4 v=4, EP 64, no remat) ranks 4th, 3% behind
the top. The roofline's efficiencies are assumptions, so treat this as a
first ranking: measure the top configs (fake-PG runs or kernel benchmarks at
their shapes) and replace the roofline's pieces before trusting the order.

## Using It for Another Model or Cluster

- **Model**: weights and activations need nothing model-specific beyond the
  model config and the recipe. The latency model needs a `ModelCosts`
  plug-in: per-layer compute at a config's shapes, the memory-bound work, CP
  communication, the PP hop payload, what runs outside the decoder layers
  and the optimizer step. `latency/roofline.py` needs no measurements and is
  the place to start. Copy `examples/deepseek_v3/explore.py` for the rest.
- **Cluster**: write `cluster/<name>.json` with the same keys as
  `gb300.json`. The NCCL curves come from nccl-tests (all-gather,
  reduce-scatter, all-to-all, send/recv) on 4 GPUs and on 16 / 32 GPUs of
  one NVLink domain; the overlap factors from running a GEMM and a
  memory-bound kernel under each collective.

## Caveats

- **GB300 numbers** hold with NCCL's default 32 channels. 64-GPU groups use
  the 32-GPU NVLink curve.
- **PP** is an ideal event simulation: send / receive kernels, CPU gaps and
  rank skew are not modeled. Layers are split as evenly as possible over the
  virtual stages; PP hops always cross the NICs.
- **CP communication** is modeled as exposed.
- **The DeepSeek-V3 stash** is measured on the stock MoE layers (Dist-MoE's
  forward needs real process groups) and without the recipe's fused MLA and
  SwiGLU overrides.
- **Default remat** (`DefaultActivationRematConfig`) recomputes the routed
  experts' w13 output; the roofline charges the whole expert forward.
- **Not modeled**: activation offload, fused collective-matmul TP (async TP
  is modeled), MoE routing imbalance, the FSDP traffic of the embedding and
  LM head.
- **Absolute step times** are not the point: the model is for ranking. The
  post's last section compares it with measured Kimi K3 runs.
