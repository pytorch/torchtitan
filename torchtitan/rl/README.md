# TitanRL

TitanRL is a hackable RL library built for scaling and debugging experiments where correctness and numerics are not optional. Main advantages:

- **Unified model definition:** Most RL stacks connect a training model to a separate inference implementation. TitanRL runs (mostly) the same TorchTitan model inside the trainer and vLLM (the attention modules differ, but use the same underlying kernels), so new models and kernels generally need to be implemented only once. This makes new architecture research easier and removes a major source of potential training/inference mismatch bugs.
- **Batch invariance:** Trainer and inference engines can produce different logits for the same input. In batch-invariant mode, supported configurations produce **bitwise-identical** log probabilities across different data-parallel layouts. This lets developers debug correctness during on-policy training, where numerical differences would otherwise make bugs difficult to isolate.
- **One stack from pretraining to post-training.** Fork TorchTitan once and reuse its model definitions, kernels, and training components across the model lifecycle. This avoids wiring the same model across different libraries and enables faster development.

Together, the unified model, batch-invariant mode, and single training stack provide a base that developers can verify, reshape, and optimize for their needs.

Note: Unified-model performance varies by model, input shape, and parallelism: it can trail native vLLM in inference-only workloads but outperform it end to end in some RL configurations. Batch invariance trades throughput for exact numerics and can be used for debugging or controlled on-policy studies.

[Test status](#test-status) · [Model support](#model-support) · [Architecture](#architecture) · [Write an experiment](#write-an-experiment) · [DAPO Math](./examples/dapo_math) · [Verifiers](./examples/verifiers/dapo_math) · [Observability](#observability) · [Quick Start](#quick-start)

> **Note:** TitanRL is under active development. APIs and configurations may change.

## Test status

| Hardware | Integration Tests | Unit Tests |
| --- | --- | --- |
| CPU | - | [![RL CPU Unit Tests](https://github.com/pytorch/torchtitan/actions/workflows/unit_test_cpu_rl.yaml/badge.svg?branch=main)](https://github.com/pytorch/torchtitan/actions/workflows/unit_test_cpu_rl.yaml?query=branch%3Amain) |
| NVIDIA GPU | [![RL Integration Tests](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_8gpu_rl.yaml/badge.svg?branch=main)](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_8gpu_rl.yaml?query=branch%3Amain) [![RL H100 Tests](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_rl_h100.yaml/badge.svg?branch=main)](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_rl_h100.yaml?query=branch%3Amain) [![RL B200 Tests](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_rl_b200.yaml/badge.svg?branch=main)](https://github.com/pytorch/torchtitan/actions/workflows/integration_test_rl_b200.yaml?query=branch%3Amain) | [![RL GPU Unit Tests](https://github.com/pytorch/torchtitan/actions/workflows/unit_test_gpu_rl.yaml/badge.svg?branch=main)](https://github.com/pytorch/torchtitan/actions/workflows/unit_test_gpu_rl.yaml?query=branch%3Amain) |

See the [RL test cadence and manual-run instructions](../../tests/README.md#running-unit-tests)
for the H100/B200 standalone checks and daily GRPO suites.

## Model support

Supported entries completed a two-step end-to-end RL run with a representative
debug model, including rollout generation, training, and the model state dict transfer to the generators.
Generator DP and TP were tested together at degree 2; EP was tested at degree 4
for MoE models. DeepSeek V3 and
Kimi K3 were tested on H100 with two generators at TP=1 and no EP; their MLA decode
and KDA kernels need SM90+. Image prompts were run end to end with Qwen3.5-0.8B on
Geometry3K (`rl_grpo_qwen3_5_0_8b_geometry3k`) and Muse Spark 816B-A42B on SLAKE
(`rl_muse_spark_816b_a42b_slake_lora_gb300`).

| Model | RL support |
|---|---|
| Llama 3 | ✅ Supported |
| Muse Glimmer | ✅ Supported |
| Muse Spark | ✅ Supported (text and image) |
| Qwen 3 | ✅ Supported |
| Qwen 3.5/3.6/3.8 | ✅ Supported (text and image) |
| GPT-OSS | ✅ Supported |
| DeepSeek V3 | ✅ Supported (SM90+) |
| DeepSeek V4 | Support coming soon |
| FLUX | Not supported |
| Kimi K2.7 | Not supported |
| Kimi K3 | ✅ Supported (SM90+) |

## Architecture

![TitanRL async rollout pipeline](../../assets/images/rl_async_rollout_pipeline.png)

The pipeline has three layers.

**1. Experiment logic.** A `Rollouter` composes training/validation data, a `MessageEnv`, a rubric, and a function to run rollouts. It should be flexible enough to express most custom patterns.

**2. Controller and dataflow.** Independent loops load data, produce rollouts, pack batches, and update the policy. `RolloutGroupWorkBuffer` connects them: `target_offpolicy_steps` sets its depth and so the mean policy age, `windowed_fifo_batches` bounds how far one slow group may exceed it (`None`, the default, leaves it unbounded; `1` is FIFO by batch; see [controller/WINDOWED_FIFO.md](controller/WINDOWED_FIFO.md)). Set `target_offpolicy_steps=0` for synchronous execution.

**3. Distributed execution.** A router picks one of the vLLM generator replicas for each request, and the caller sends the request to it directly. `Trainer` runs on a separately configured TorchTitan mesh, and `ModelStateDictTransport` (see [MODEL_STATE_DICT_TRANSPORT.md](transport/MODEL_STATE_DICT_TRANSPORT.md)) publishes new weights back to the generators. Training and generation can be scaled independently for the workload.

Core and RL each expose a workflow-specific `Trainer`. Both compose the shared
`torchtitan.training_engine.TrainingEngine`, which owns distributed model execution,
optimization, checkpointing, profiling, GC, SDC replay, and CUDA graphs.

The distributed layer builds on two core components:

- **[Monarch](https://github.com/meta-pytorch/monarch) as the controller:** orchestrates trainers and generators on separate GPU meshes with asynchronous communication.
- **[`ModelStateDictTransport`](transport/MODEL_STATE_DICT_TRANSPORT.md) for model state dict transfer:** generators read the trainer's model state dict with one-sided RDMA reads over `torch.distributed._transport` (NIXL or Mooncake). `model_state_dict_load_mode="gpu_fetch"` requires `model_state_dict_transport=None`, which uses [TorchStore](https://github.com/meta-pytorch/torchstore) instead.

### Package organization

The package is organized by responsibility and dependency boundary:

- `controller/` contains the controller: the async rollout and training loop
  (which also schedules the trainer's model state dict push and the
  generators' pull), the bounded work buffer, and controller metrics.
- `trainer/` contains the standalone trainer service, its batching,
  training-sample construction, losses, and the controller state it
  checkpoints. Each component defines the data types it produces (e.g.
  `TrainingSample` in `training_sample_builder.py`, `TrainingBatch` in
  `training_batch_builder.py`).
- `generator/` contains the standalone generator service (`generator.py`), the
  SPMD engine loop that drives it (`engine_loop.py`), request dispatch across
  data-parallel replicas (`dispatcher.py`), the inference engine interface
  (`engine.py`, `GenerationEngine`), engine-agnostic types (`types.py`), the
  generator model's build and model state dict loads (`model.py`),
  and inference parallelism. `generator/vllm/` holds everything vLLM-specific: the
  `VLLMEngine` implementation and its config (`Generator.Config.engine`), and
  the model-side adapters that run TorchTitan models in vLLM. `generator/sglang/`
  holds the same for SGLang (`SGLangEngine`).
- `rollout/` contains rollout execution (`rollouter.py`), the user extension
  APIs for environments (`message_env.py`, `token_env.py`) and rewards
  (`rubric.py`), advantages, data loading, rollout recording, and the rollout
  data types including the generation contract (`types.py`: `GenerateFn`, `Prompt`,
  `Completion`). Renderers are shared with SFT and live in core
  `torchtitan/components/renderer.py`.
- `routing/` contains request routing across and within generators.
- `transport/` contains data movement between actors: `ModelStateDictTransport`
  (`model_state_dict.py`), which moves the trainer's model state dict to the
  generators, and `RDMAMicrobatch` (`rdma_microbatch.py`), which the
  training batch builder and trainer use to move microbatches over RDMA.
- `actors/` contains the `ActorSystem` interface (`system.py`), which places
  the services on processes and is selected by `Controller.Config.actor_system`,
  and its implementations; `actors/monarch/` holds the Monarch actor system and
  actor wrappers. Actor wrappers should contain endpoint adaptation rather than
  domain behavior. See [actors/monarch/README.md](actors/monarch/README.md).
- `observability/` contains the RL metrics library.
- `examples/` contains datasets, environments, rewards, integrations, and
  complete configuration recipes. Examples should configure reusable
  components directly; they should define subclasses only when behavior is
  actually customized.

Dependencies flow from domain components to standalone services, then to
actor adapters and the controller. Rollout domain components must not
depend on Monarch or TorchStore, standalone services must not depend on
Monarch, and core TorchTitan must not acquire RL-only optional dependencies.

## Write an experiment

Most experiments configure four pieces:

- training and validation datasets;
- a `MessageEnv` for interaction, tools, and termination;
- a rubric for per-rollout or group reward;
- a `Rollouter` that composes them.

```python
rollouter = Rollouter.Config(
    training_dataloader=IterableRolloutDataLoader.Config(dataset=MyDataset.Config()),
    validation_dataset=MyValidationDataset.Config(),
    worker=MessageEnvRolloutWorker.Config(
        message_env=MyEnv.Config(),
        token_env=TokenEnv.Config(max_rollout_tokens=32768),
        rubric=Rubric.Config(
            reward_fns=[RewardCorrect.Config(weight=1.0)]
        ),
    ),
)
```

Subclass `MessageEnvRolloutWorker` or `Rollouter` only when an experiment changes their
behavior; a worker whose env isn't a `MessageEnv` subclasses `BaseRolloutWorker`.
For example, the Verifiers integration keeps a custom
`VerifiersRolloutWorker` (no `MessageEnv` or `TokenEnv`)
because Verifiers runs the env and its agent loop.

The default path handles rollout, scoring, batching, training, and model state dict transfer.

That's it. Wire the rollouter into a recipe function:

```python
# my_project/my_experiment/recipe module
def my_experiment() -> Controller.Config:
    trainer_parallelism = ParallelismConfig(tensor_parallel_degree=2)
    generator_parallelism = InferenceParallelismConfig(tensor_parallel_degree=4)
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        "0.6B",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    return Controller.Config(
        rollouter=rollouter,
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        trainer=Trainer.Config(
            model=trainer_model, parallelism=trainer_parallelism, loss=..., ...
        ),
        generator=Generator.Config(
            model=generator_model, parallelism=generator_parallelism, ...
        ),
    )
```

The trainer and generator each own a model config, built and sharded for that
role's parallelism. They must use the same model class; keeping them otherwise
aligned (same architecture, same weights layout) is the recipe's job, and
`build_rl_model_configs` builds both from one call. Per-role differences, such
as a CUDA-graph-compatible MoE dispatcher for the generator, are model config
transforms applied to one role (`apply_transforms(config.generator, ...)`).
`Controller.Config.override` applies registered overrides to both models.

Then run it by module and config name. `--output-dir` sets the output directory:

```bash
python -m torchtitan.rl.train \
  --module my_project.my_experiment \
  --config my_experiment \
  --output-dir outputs/rl/my_experiment
```

## Experiments

### DAPO Math: reference experiment

Train on verifiable math with DAPO loss and Math-Verify rewards.

[Run DAPO Math](./examples/dapo_math)

### Verifiers: optional integration example

Run the DAPO Math workload with Verifiers managing the local rollout environment.

[Run Verifiers](./examples/verifiers/dapo_math)

### Search-R1: multi-turn tool use

Train a model to issue search queries, consume tool responses, and answer with an exact-match reward.

[Run Search-R1](./examples/search_r1)

## Quick Start
### Prerequisites

0. Create and activate environment with uv:
```bash
pip install uv
uv venv --python 3.12 titan-rl
source titan-rl/bin/activate
```

1. Install the RL environment from the TorchTitan repository root:
```bash
scripts/install_rl_env.sh
```

The script installs the core and RL requirements (Monarch, OpenTelemetry, ...),
PyTorch and torchvision CUDA nightlies, a vLLM release, TorchStore and
batch-invariant ops (git main, without dependencies so they cannot replace the
nightly torch), Mooncake and NIXL for `ModelStateDictTransport` (NIXL also for RDMA microbatches), and the Flash
Attention build for the local GPU: FA4 on Blackwell (SM100+), FA3 on Hopper
(SM90). TorchTitan uses the FA2 implementation bundled with PyTorch on older
GPUs such as A100. Flags documented in the script header select another CUDA
tag (`--cuda`), force Flash Attention versions (`--flash-attn`), or install
`nvcc` for FlashInfer's JIT when no CUDA toolkit is present (`--nvcc`).

Gated DeltaNet (Qwen3.5) runs Attention Gym's warpdrive chunk kernels on Blackwell
(SM100/SM103) and its fused kernels elsewhere. TorchTitan's pinned
`attn-gym[linear]` dependency installs them.

**NOTE:** The pinned vLLM release (`vllm_version` in `scripts/install_rl_env.sh`)
is a CUDA 13 wheel. It pins an older PyTorch, but its compiled kernels use only
torch's stable ABI, so they load on the PyTorch nightly.

2. From the TorchTitan repository root, add the checkout to `PYTHONPATH`. Monarch-spawned RL worker processes inherit this environment variable, so they can import the local `torchtitan` package:
```bash
cd {your_local_torchtitan_root_path}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

3. Follow the [DAPO Math setup](./examples/dapo_math#setup) to install Math-Verify and download the Qwen3-4B checkpoint.

4. Run the DAPO Math reference experiment:
```bash
python -m torchtitan.rl.train \
  --module torchtitan_recipes.rl.dapo_math \
  --config rl_dapo_qwen3_4b_math_8k
```

**NOTE:** The DAPO Math README documents checkpoint paths, expected outputs, and configuration variants.

**Metrics:** W&B is on by default. Run `wandb login` first, or set
`config.metrics.loggers = []` in your recipe. Append
`TensorBoardLogger.Config()` to `config.metrics.loggers` to also write TensorBoard metrics.

## Run on SLURM

See [Launchers](./actors/monarch/README.md#launchers).

## Run on Intel XPU

The stock RL path runs on Intel GPUs (XPU) with flex attention models. Off CUDA,
the generator rejects at startup what only CUDA supports: varlen attention, MLA
with a compressed cache, GDN/KDA linear attention, vLLM CUDA graphs (set
`cuda_graph.mode="NONE"`) and `debug.batch_invariant`. Flex attention on XPU
also needs vLLM's XPU platform to accept `FLEX_ATTENTION`
(vllm-project/vllm#69044). Set `PYTORCH_ALLOC_CONF=expandable_segments:False`
and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` in the launch
environment: expandable segments invalidate the memory oneCCL registers.

## Trainer/generator consistency

Install the batch-invariant kernels shown in [Prerequisites](#prerequisites), then follow the [bitwise parity guide](./BITWISE_PARITY.md) for configuration, supported layouts, verification, and limitations.

For background, see [train/inference mismatch in asynchronous RL](https://yichuan-w.github.io/blog/GDN-train-inference-mismatch-asyncRL/) and [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).

## Generator fault tolerance

By default the first generator failure ends the run. With `generator_fault_tolerance` set, a generator that fails any call from the router leaves routing, `GeneratorFaultTolerance` stops it off the training path, and the run fails once fewer than `min_healthy_generators` generators are healthy, meaning in routing and holding the trainer's weights. It requires `model_state_dict_transport`, whose reads give up at a deadline, and a minimum below `num_generators`:

```python
from torchtitan.rl.controller.generator_fault_tolerance import GeneratorFaultTolerance

config.num_generators = 3
config.generator_fault_tolerance = GeneratorFaultTolerance.Config(min_healthy_generators=2)
```

- A failed pull, load or other router call, or a crashed engine loop, takes that generator out while the others keep training, down to `min_healthy_generators`.
- An engine loop that is busy but makes no progress for 60s, or a weight load from pinned CPU memory that runs past 60s, takes its generator out of routing like a crash. This stall check runs only with fault tolerance on.
- A turn whose generator is gone gets one more attempt with the same inputs, as a new sample, if another generator is healthy. A request's own error fails its turn without taking the generator out.
- A generator process that dies leaves routing like a crash, and its owner actor absorbs Monarch's report of the death.
- A stop that fails or runs past 60s leaves the generator out for the rest of the run, and ends the run if a reservation on it is still recorded 30s after the stop failed.
- With `max_restarts_per_generator` above 0, a stopped generator restarts on its own GPUs and takes turns again once its first pull succeeds. That pull is the one the other generators run too, so the trainer's next push and new groups wait for it. Each rank's prefetch has the transport's read deadline, and the load decision's broadcast and the active pinned load each have 60s. Work queued ahead of the load can add delay.
- A restart attempt whose spawn and transport connect run past the larger of 60s and three times what that generator took from spawn to connect at setup fails and spends one restart.

## Observability

TitanRL exposes four complementary views of a run:

- **System timelines.** The structured logger emits per-rank JSONL events. Its Gantt generator turns trace spans into a cross-actor timeline for finding idle time, overlap, and bottlenecks. [Read the structured logger guide](../observability/structured_logger/README.md).
- **Training curves.** Typed metrics from the rollout, controller, trainer, and loss are reduced once per step and sent to the console. [Read the RL metrics guide](./observability/metrics/README.md).
- **Inference engine health.** vLLM engine metrics can be written to JSONL or exported to an OTLP collector. [Read the vLLM engine metrics guide](./observability/metrics/README.md#vllm-engine-metrics).
- **Rollout inspection.** The rollout logger (`RolloutSampleRecorder`) writes selected training and validation rollouts to `rollout_samples.jsonl`. [Inspect the rollout recorder](./rollout/recorder.py).

Together these answer four different debugging questions: what the distributed system was doing, how the run was learning, how the inference engine was performing, and what the model actually produced.

Reference recipes enable W&B by default. Run `wandb login` before launch, or
disable it in the recipe with `config.metrics.loggers = []`. Append
`TensorBoardLogger.Config()` to `config.metrics.loggers` to also write TensorBoard metrics under
the output directory.

The trainer supports the core `Profiler.Config`, including Kineto traces and
memory snapshots. Configure it under `config.trainer.profiler` in the recipe.

## Monarch specifics

### Actor endpoints use `@concurrent_endpoint`

**Every endpoint on a Monarch actor, e.g. `TrainerActor`, `GeneratorActor`, and `RolloutWorkerActor`, is declared with `@concurrent_endpoint`, not `@endpoint`.** New endpoints follow the same rule. The standalone `Trainer` and `Generator` classes contain no Monarch dependency; their actor subclasses are thin transport adapters under `actors/monarch/`.

When messages are sent to an actor, the messages are put on this actor's internal queue first, and then dispatched to the corresponding endpoints sequentially. When a plain `@endpoint` is processing a message, it will block the actor from processing the next next message. `@concurrent_endpoint` on the other hand allows the actor to process messages concurrently. Under the hood, `@concurrent_endpoint` is a wrapper of `@endpoint`, but it runs each message in its own asyncio task, in order to avoid the blocking. The caveat is when an actor has both `@endpoint` and `@concurrent_endpoint` endpoints, `@endpoint` will block all the other endpoints, including `@concurrent_endpoint`. This could lead to surprising behaviors. More details can be found in [Monarch's documentation](https://meta-pytorch.org/monarch/stable/actors.html#concurrent-endpoints).

To avoid surprises, and since TorchTitanRL currently does not has a need for sequential processing, we require all endpoints to use `@concurrent_endpoint`. Note this does not bar us from using `@endpoint` in the future, as far as its usage can be justified. When we do that, the reason should be clearly stated in the endpoint's docstring.
