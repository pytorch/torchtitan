## GraphTrainer

[![integration and numerics tests](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_8gpu_graph_trainer.yaml/badge.svg?branch=main)](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_8gpu_graph_trainer.yaml?query=branch%3Amain) [![GraphTrainer H100 8 GPU Integration Tests](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_8gpu_graph_trainer_h100.yaml/badge.svg?branch=main)](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_8gpu_graph_trainer_h100.yaml?query=branch%3Amain)

This experiment demonstrates graph-based distributed training in torchtitan through toolkit-style usage of PyTorch's compiler technologies. The goal is to give users explicit control over the compiler stack in terms of performance, numerics, and debuggability during large-scale distributed training. See the [Manifesto](MANIFESTO.md) for the motivation and design philosophy behind GraphTrainer.

> [!NOTE]
> GraphTrainer users and developers are welcome to join the [public PyTorch Slack channel](https://pytorch.slack.com/archives/C0C4ZRE5BL7) for questions, discussion, and updates.

**Key features:**
- **Full train step graph capture** — `make_fx`-based `minimal_fx_tracer` traces forward + loss + backward (and, with `compile.trace_optimizer_step = True`, gradient clipping and `optimizer.step`) into a single FX graph, without AOTAutograd partitioning, giving full visibility and control over the entire computation.
- **[SimpleFSDP](https://arxiv.org/abs/2411.00284)** — A compiler-based FSDP that represents sharding as parameterized collectives within the computation graph, making it fully tracer-friendly while achieving memory and throughput improvements over eager FSDP2.
- **Tensor-granularity memory policy** — Each activation can independently be saved, recomputed, or offloaded to the CPU, unlike module-level eager SAC. Different strategies mix freely within a single layer.
- **Graph pass pipeline** — Structured into default (numerics-preserving) and opt-in performance passes: bucketing for comm/compute overlap, async TP, regional/full Inductor compilation, CUDA graphs, CPU offload, and selective activation remat.
- **Pre-compile (Compile-on-One-Rank)** — Compile on a single GPU, serialize the artifact, and load on all ranks at training time — skipping compilation entirely. Config fingerprinting detects stale artifacts.
- **Composable parallelism** — FSDP + TP + EP in the graph, with async tensor parallel (micro-pipeline TP via symmetric memory) as an opt-in graph pass.
- **Debug tooling** — tlparse integration for browser-based graph inspection, and CUDA graph kernel annotations in profiler traces.

### Prerequisites

GraphTrainer requires the latest PyTorch nightly, which can be installed (e.g., for CUDA 13.0) via:
```bash
pip3 install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu130 --force-reinstall
```
You can replace `cu130` with another version of CUDA.

### Quick Start

#### Training Llama3-8B

```bash
MODULE=torchtitan_recipes.graph_trainer.llama3 CONFIG=graph_trainer_llama3_8b ./run_train.sh
```
#### Training DeepSeek-V3 671B Dist-MoE

```bash
MODULE=torchtitan_recipes.graph_trainer.deepseek_v3 CONFIG=graph_trainer_deepseek_v3_671b_dist_moe_bf16 ./run_train.sh
```

#### Training Qwen3-14B

```bash
MODULE=torchtitan_recipes.graph_trainer.qwen3 CONFIG=graph_trainer_qwen3_14b ./run_train.sh
```

### Configuring Parallelism

Put parallelism choices in a recipe. For example:

```python
from torchtitan_recipes.graph_trainer.llama3 import (
    graph_trainer_llama3_8b,
)

def llama3_8b_fsdp4_tp2():
    config = graph_trainer_llama3_8b()
    config.parallelism.data_parallel_shard_degree = 4
    config.parallelism.tensor_parallel_degree = 2
    return config
```

Launch it with `NGPU=8 MODULE=my_graph_configs
CONFIG=llama3_8b_fsdp4_tp2 ./run_train.sh`. Use the same pattern for EP and
other parallel axes.

### GraphPP Pipeline Parallelism

GraphPP is the pipeline-parallel path for GraphTrainer models.
It reuses TorchTitan's eager PP module splitting and PyTorch PP schedules, then
traces one representative microbatch per local stage with GraphTrainer's
`minimal_fx_tracer`. The resulting per-stage graph bundles are reused for later
microbatches; `GraphPipelineRuntime` only executes the prebuilt callable for each PP
schedule action.

Design references:
- GraphPP RFC: https://github.com/pytorch/torchtitan/issues/3780
- CUDA-graph-compatible GraphPP RFC: https://github.com/pytorch/torchtitan/issues/3820

```python
config.training.disable_accelerator_graphs = True
config.parallelism.pipeline_parallel_degree = 2
config.parallelism.num_pp_microbatches = 8
config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
config.parallelism.data_parallel_shard_degree = 4
config.parallelism.expert_parallel_degree = 2
```

Supported runtime schedules include `Interleaved1F1B`, `ZBVZeroBubble`, and
`DualPipeV`. GraphPP builds stage-local forward/backward graphs, optional FSDP
`UNSHARD` / `REDUCE_GRAD` graphs, optional dI/dW graphs for split backward
schedules, and multiplexed graphs for `OVERLAP_F_B` actions. Regional and full
Inductor compilation reuse the existing GraphTrainer compilation passes on the
extracted GraphPP callables; GraphPP-specific handling stays in the GraphPP
stack before those passes are invoked. Multiplexed graphs keep the forward graph
as the destination module and ShapeEnv, insert backward placeholders/compute
before it, and transfer backward metadata into that ShapeEnv. This preserves
forward collective-size provenance for full Inductor without changing the shared
compiler passes.

GraphPP follows the same subclass boundary as the non-PP GraphTrainer tracer.
Extracted graphs run on flat plain tensor leaves. Values exposed to the PP
runtime are rewrapped from tracer metadata: stage forward outputs, input
gradients sent to previous stages, and parameter gradients before assignment to
live `param.grad`. Internal values remain flat because they never leave GraphPP
graph execution: saved-for-backward tensors, unsharded FSDP params, raw grad
leaves, reduce-grad inputs, and multiplexed intermediate outputs.

Current limitations: GraphPP does not load precompile artifacts yet, and
EP-overlap annotations will be composed with GraphPP in a later PR.

### Compiler Optimizations

GraphTrainer has a built-in pass pipeline controlled by its compile config.

```python
config.compile.inductor_compilation = "full"
config.compile.numerics_changing_optim = True
config.compile.memory_policy = "full"
config.compile.full_recompute_save_ops = (
    "layers.*.feed_forward.router.gate::aten.mm.dtype | "
    "layers.*.attention.wkv_a::aten.mm.default"
)
config.compile.disable_passes = ["custom_codegen_pass"]
# To disable every optional pass:
config.compile.enable_passes = False
```

The graph-level CUDA graph and kernel annotation passes remain available in
`cuda_graph.py`, but are not part of the built-in pass pipeline. Custom callers
can apply them explicitly with `construct_cuda_graph_passes`. By default, CUDA
graph capture is owned by the client around the complete forward/backward
execution. Users can disable CUDA graphs with
`config.training.disable_accelerator_graphs = True`.

#### Registered Graph Passes

Model- or shape-specialized rewrites, such as replacing a subgraph with a
handwritten kernel, are registered graph passes. Register one with
`@register_graph_pass` from `registry.py` in any module, including one outside
torchtitan, and enable it by name in the recipe that imports it:

```python
# my_pkg/fusions.py
from torchtitan.experiments.graph_trainer.registry import register_graph_pass


@register_graph_pass
def my_kernel_fusion_pass(gm, example_inputs):
    ...  # replace matched subgraphs with calls to a custom op
    return gm


# recipe
from my_pkg.fusions import my_kernel_fusion_pass

config.compile.extra_passes = [my_kernel_fusion_pass.__name__]
```

Selected passes run in list order on the joint forward/backward graph, after
the other GraphTrainer passes and right before Inductor compilation:

```
... -> tag_with_memory_policy -> selective_activation_remat -> bucketing/reordering
  -> [async_tensor_parallel] -> [compile.extra_passes]
  -> annotate_flex_attention -> regional_inductor
```

GraphPP and SPMD gradient accumulation run them on the joint graph before
splitting it into per-action graphs. A pass sees the graph as the earlier
passes left it: recomputed forward ops are already duplicated in front of their
backward users, and collectives are bucketed and reordered. An unregistered or
repeated name in `compile.extra_passes` raises at trainer init. A replacement
node should copy the meta of the node it replaces, which carries the fake
value, module FQN, and forward/backward marker that later passes read.

### Generic communication overlap

GraphTrainer registers a single `comm_overlap_pass` after the communication
rewrites and before Inductor. The pass is opt-in and uses data dependencies,
not model names or module paths. For example, to schedule supported operations
with the default wait-sinking strategy:

```python
config.compile.inductor_compilation = "regional"
config.compile.comm_overlap.enabled = True
# Optional: restrict the operations and the search window.
config.compile.comm_overlap.ops = ["all_reduce", "deepep_combine_bwd"]
config.compile.comm_overlap.max_scan_nodes = 256
```

- `sink_wait` places independent later work before the wait.
- `hoist_launch` places independent earlier work after the launch.
- `both` searches both sides. Configure these with
  `config.compile.comm_overlap.strategy`.

By default the pass recognizes direct single-use functional C10d
`all_reduce`, `all_gather_into_tensor`, `reduce_scatter_tensor` and
`all_to_all_single` results consumed by `wait_tensor`. In-place and out variants
are excluded. It also supports `deepep_combine_bwd`, a cached gradient
dispatch, which is split only if independent work can be scheduled.
Unrecognized calls, mutations, random operations and other collectives
bound the search. A graph without matching windows is unchanged.

Set `config.compile.comm_overlap.parallel_ffn = True` with the pass enabled
to schedule independent feed-forward branches on CUDA streams. This option
defaults to off. Within a pure region of at most `max_scan_nodes` operations,
the pass looks for disconnected components with at least two matrix
multiplications and a GELU, SiLU or corresponding backward op. All components
must use the same device. Connected operations stay together.

The pass uses one stream per eligible component up to `max_ffn_streams`
(default 4, including the caller). Three independent branches can use three
streams. Five branches with a limit of three share three streams in round-robin
order. A single component stays unchanged even if it processes multiple
modalities. All side streams rejoin the caller before any result is used.

This option requires regional compilation of an unpartitioned joint graph
without precompiled artifacts. Benchmark representative shapes before enabling
it, since the branches can compete for GPU resources.

The independent `deepep_dispatch_overlap` and `deepep_backward_overlap`
options still select the original forward dispatch and backward combine
schedules. They share the same pipeline entry and do not require enabling
`comm_overlap`. Use `config.compile.disable_passes = ["comm_overlap_pass"]`
to disable the entire entry. The separate chunked EP schedule below has its
own partitioning contract.

### Expert Parallel Overlap

EP overlap is an experimental graph-trainer optimization for MoE models with
real expert-parallel collectives. Enable it only with
`expert_parallel_degree > 1`:

```python
config.compile.ep_overlap.enabled = True
config.compile.ep_overlap.chunk_dim = "batch"
config.compile.ep_overlap.module_fqn = "layers.*"
config.parallelism.data_parallel_shard_degree = 4
config.parallelism.expert_parallel_degree = 2
```

Supported chunking selections are:

- `chunk_dim="batch", module_fqn="layers.*"`
  for transformer-block chunking.
- `chunk_dim="batch", module_fqn="layers.*.feed_forward"`
  for MoE-only batch chunking.
- `chunk_dim="seq", module_fqn="layers.*.feed_forward"`
  for MoE-only sequence chunking.

Selected module forwards are wrapped with eager chunking before tracing; the
chunk annotations recorded during tracing are the contract consumed by the
EP-overlap scheduler.

Current limitations:

- EP overlap is only meaningful when `expert_parallel_degree > 1`.
- Sequence chunking is restricted to `layers.*.feed_forward`; chunking attention over
  sequence is not supported.
- EP overlap is validated against the tested DP/EP configurations in the
  graph-trainer numerics and integration suites. Composability with additional
  overlap or sharding modes should be validated with loss comparison before use.

### DeepEP Dispatch Overlap

With the DeepEP token dispatcher, the compact training dispatch waits on the
host for the receive counts before the received tokens exist, and eager code
queues nothing in between. With DeepEP v2.5 or newer, enable overlap with:

```python
config.compile.deepep_dispatch_overlap = True
```

GraphTrainer automatically splits dispatch into `deepep.launch_dispatch` and
`deepep.wait_dispatch` before tracing, then moves independent forward work
(the shared experts in the common MoE layout) between the two nodes so it runs
while dispatch is in flight. The feature defaults to off.
`graph_trainer_deepseek_v3_debugmodel_deepep` in the test recipes shows the setup.
For tuning, compare the following configurations with the same model and inputs:

| Configuration | Dispatch | Shared-expert scheduling |
| --- | --- | --- |
| `deepep_dispatch_overlap = False` | Original compact op | Unchanged |
| `deepep_dispatch_overlap = True`, `disable_passes = ["deepep_dispatch_overlap_pass"]` | Split launch/wait | Unchanged |
| `deepep_dispatch_overlap = True` | Split launch/wait | Between launch and wait |

The split-only configuration isolates dispatch overhead; comparing it with the
full feature isolates the scheduling benefit. Append to `disable_passes` if
other passes are already disabled. The pass is forward-only and is independent
of `ep_overlap`: DeepEP has one communication buffer, so the second in-flight
exchange that `ep_overlap` chunking needs is not available.

### DeepEP Backward Overlap

```python
config.compile.deepep_backward_overlap = True
```

splits each traced `deepep.dispatch_bwd` into an asynchronous combine launch and
a deferred epilogue wait. Within the matching backward interval, the pass queues
the activation and routing-score gradient dependencies first, launches the
combine, then runs independent compute such as expert weight gradients before
waiting. Mutation, random operations, collectives, and opaque calls are scheduling
barriers. The ordered effect chain prevents another exchange from reusing the
single DeepEP buffer before the wait.

This experimental option requires DeepEP v2.5 or newer and regional Inductor
compilation; full compilation may reorder the overlap window. It is disabled by
default and can be enabled independently of forward dispatch overlap. Validate exact
loss/gradient equivalence and profile communication overlap on the target
configuration before measuring speedup. For an API-only diagnostic, call
`deepep_backward_overlap_pass(..., schedule_compute=False)` to split launch/wait
without moving compute.

### Experimental AutoParallel Sharding

GraphTrainer can use AutoParallel to solve SPMD placement for supported models,
then trace and compile the placed model through the regular GraphRuntime flow.
Enable it with `config.compile.enable_autoparallel = True` in the recipe.

Llama 3 debug model:

The tested Llama 3 layout also sets data-parallel sharding and tensor
parallelism to 2 in that recipe.

DeepSeek V3 debug model:

The tested DeepSeek V3 layout uses data-parallel sharding 4 and expert
parallelism 2.

AutoParallel is only responsible for producing the placed model. After that,
GraphTrainer captures the full train step with `minimal_fx_tracer` and applies
the normal graph pass pipeline: the configured memory policy, selective
activation remat, CPU offload, bucketing and overlap passes, regional or full
Inductor compilation, CUDA graph compatibility checks, and any other enabled
GraphTrainer passes. This keeps AutoParallel placement composable with the same
compiler options used by manually parallelized GraphTrainer models.

AutoParallel can choose different sharding, collective schedules, and operator
lowerings from the manual parallelization path. This can change numerics, so
AutoParallel numerics tests check tight agreement with the eager baseline rather
than requiring bitwise-identical losses.

### Pre-compile (Compile-on-One-Rank)

Pre-compile lets you compile AOT graphs on a single GPU and save them to disk,
then load them on all ranks during training — skipping compilation entirely.
This uses compile-on-one-rank (CooR) to produce a rank-agnostic artifact.
Setting `compile.precompile_artifact_dir` in the selected recipe enables
precompile in both steps.

**Artifact ephemerality:** Precompiled artifacts are tied to the exact PyTorch
version, CUDA version, model architecture, and parallelism configuration used
to create them. Changing any of these requires regenerating the artifacts.
Stale artifacts are detected automatically via config fingerprinting and
will raise an error at load time. Delete old artifacts and re-run
precompile when upgrading PyTorch or changing the model/parallelism setup.

The integration runner contains complete Llama 3 and DeepSeek V3 precompile
recipes and runs both the single-process compile and distributed training
phases:

```bash
python -m torchtitan.experiments.graph_trainer.tests.run_precompile_tests \
    /tmp/precompile_test --ngpu 8
```

<details>
<summary><code>--virtual-local-rank</code> explained</summary>

This torchrun flag makes every worker process see `LOCAL_RANK=0` and target
`cuda:0`. torchrun isolates each worker's GPU via `CUDA_VISIBLE_DEVICES`, so
`cuda:0` maps to a different physical GPU per worker. This is required for
CooR because the precompiled artifact was compiled on a single process
targeting `cuda:0`, and CooR handles rank-specific computation dynamically
at runtime via `_runtime_compute_coordinate_on_dim`.
</details>

Pre-compile works with any compiler pass that produces serializable output,
including `full_inductor_compilation` and `regional_inductor`. Use a shared
filesystem path for the artifact directory in multi-node setups.

### Composability Support

GraphRuntime composability status:

| Feature | Support |
| :--------: | :--------: |
|Meta Initialization| ✅ |
|Activation Checkpointing| ✅ |
|Activation Offloading| 🚧 |
|Mixed Precision Training| ✅ |
|Tensor Parallelism| ✅ |
|Context Parallelism| ✅ |
|Distributed Checkpointing| ✅ |
|CUDA Graphs| ✅ |
|MXFP8 Training| 🚧 |
|Expert Parallelism| ✅ |
|Expert Parallelism + Activation Checkpointing| 🚧 |
|Expert Parallelism + Pipeline Parallelism| 🚧 |
|Graph-based Pipeline Parallelism| 🚧 |
|Micro-batch overlap| 🚧 |
|Pre-compile| 🚧 |

### Supported Models

GraphTrainer traces one static-shape training step, so multimodal models run
text-only flavors without a vision encoder.

| Model | Notes |
| :-------- | :-------- |
| Llama 3 | |
| DeepSeek V3 | |
| Qwen3 (dense and MoE) | |
| Muse Glimmer | Text-only flavors; FSDP, TP, and PP; no CP |
| GPT-OSS | FSDP, TP, EP, and PP; no CP |
| Kimi K3 | Text-only flavors; FSDP, TP, EP, Ulysses CP, and PP; no Ulysses CP with PP |

### Citation

If you find SimpleFSDP useful, please kindly consider citing the following paper:

```latex
@article{zhang2024simplefsdp,
  title={SimpleFSDP: Simpler Fully Sharded Data Parallel with torch. compile},
  author={Zhang, Ruisi and Liu, Tianyu and Feng, Will and Gu, Andrew and Purandare, Sanket and Liang, Wanchao and Massa, Francisco},
  journal={arXiv preprint arXiv:2411.00284},
  year={2024}
}
```
