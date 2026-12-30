# Performance Validation

Benchmark the qualified recipe on the target workload. Record steady-state
step time, throughput, and peak memory. For optimization work, profile the
recipe before changing it. Use
[cuda_graph_trace_compaction](../../cuda_graph_trace_compaction/SKILL.md) to
inspect busy replay traces and use the original trace for measurement. Try
compile regions, remat placement, and optimizer bucketing where the profile
shows a cost. See [local-compile-perf](../../local_compile_perf/SKILL.md) for
profiling and tuning compile regions.

Compare one change at a time on the same workload, GPU count, mesh, dtype,
backend, and software versions. Measure at least ten optimizer steps after
warmup. Keep one row per experiment, including discarded variants and the reason
they were dropped.

| Change | TFLOPS and tokens/s | Peak memory per rank (worst rank) | Bitwise loss/grad_norm | Decision |
| --- | --- | --- | --- | --- |
| Baseline or one variant | Include step time and per-GPU or total units | Allocated/reserved | Result against the matched baseline | Keep or drop, with reason |

For MoE, report learned routing and a forced round-robin run on the same
workload. Compare expert loads as well as throughput. The gap estimates the
cost of load imbalance for that configuration. Use learned routing for the
training numerics check.

If a handwritten kernel is needed after profiling, follow the upstream
ownership rules and start with an opt-in
[recipe override](../../../../torchtitan/config/OVERRIDE.md) in
`torchtitan_recipes/overrides/`. Call the model's existing methods for unchanged
math to preserve its dtype, compile, and remat contracts. Check kernel forward
and backward with [kernel-numerics-verifier](../../kernel-numerics-verifier/SKILL.md)
and check end-to-end training. Require bitwise loss and grad_norm on matching
supported layouts before promoting it into the model as an optimization.

For requested external comparisons, match training workloads with HF or
Megatron, and inference with HF, vLLM, or SGLang. Match sequence length, batch,
prefill/decode scope, and cache settings. Record hardware, compilation, kernels,
and backend differences alongside the measurements.
