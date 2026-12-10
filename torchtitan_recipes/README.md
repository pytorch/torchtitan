# TorchTitan recipes

This package contains complete, runnable training configurations. Core model
packages under `torchtitan.models` contain architecture definitions and model
flavors, but do not select datasets, optimizers, parallelism, or cluster paths.

Public recipes are limited to configurations that have been exercised by the
project in training, convergence, performance, or maintained feature workflows.
Configurations used only for CI live under `torchtitan_recipes.tests` and are
not recommendations for real training.

The package is organized by ownership:

- `models/` contains verified recipes for core models.
- `sft/` contains supervised fine-tuning recipes, one module per dataset.
- `graph_trainer/`, `torchft/`, and `rl/` mirror their owning experimental or
  training subsystem.
- `perf_benchmark/` contains throughput benchmarks that mirror published
  reference configurations (MLPerf) or measured torchtitan runs (Kimi K3).
- `overrides/` contains opt-in component implementations.
- `tests/` contains CI-only model fixtures (integration-suite configurations
  live with their test definitions in the repository's `tests/integration_tests/`).

| Module | Scope | Validation reference |
| --- | --- | --- |
| `torchtitan_recipes.models.llama3` | Llama 3 pretraining | `torchtitan/models/llama3/README.md`, `docs/benchmarks/` |
| `torchtitan_recipes.models.deepseek_v3` | DeepSeek V3 pretraining | `torchtitan/models/deepseek_v3/README.md` |
| `torchtitan_recipes.models.kimi_k3` | K3 pretraining | `torchtitan/models/kimi_k3/README.md` |
| `torchtitan_recipes.models.qwen3` | Qwen3 pretraining and SFT | `torchtitan/models/qwen3/README.md` |
| `torchtitan_recipes.models.flux` | Flux pretraining | `torchtitan/models/flux/README.md` |
| `torchtitan_recipes.models.muse_glimmer` | Muse Glimmer pretraining | `torchtitan/models/muse_glimmer/README.md` |
| `torchtitan_recipes.models.muse_spark` | Muse Spark pretraining | `torchtitan/models/muse_spark/README.md` |
| `torchtitan_recipes.graph_trainer.llama3` | GraphTrainer Llama 3 | `torchtitan/experiments/graph_trainer/README.md` |
| `torchtitan_recipes.graph_trainer.qwen3` | GraphTrainer Qwen3 | `torchtitan/experiments/graph_trainer/README.md` |
| `torchtitan_recipes.graph_trainer.deepseek_v3` | GraphTrainer DeepSeek V3 | `torchtitan/experiments/graph_trainer/README.md` |
| `torchtitan_recipes.graph_trainer.kimi_k3` | GraphTrainer Kimi K3 throughput benchmarks | `torchtitan_recipes/graph_trainer/kimi_k3.py` |
| `torchtitan_recipes.perf_benchmark.pretrain` | Pretraining throughput benchmarks matched to MLPerf | `torchtitan_recipes/perf_benchmark/pretrain.py` |
| `torchtitan_recipes.perf_benchmark.kimi_k3` | Kimi K3 throughput benchmarks matched to measured GB300 runs | `torchtitan_recipes/perf_benchmark/kimi_k3.py` |
| `torchtitan_recipes.rl.alphabet_sort` | RL alphabet sort | `torchtitan/rl/examples/alphabet_sort/` |
| `torchtitan_recipes.rl.dapo_math` | RL DAPO math | `torchtitan/rl/examples/dapo_math/` |
| `torchtitan_recipes.rl.search_r1` | RL Search-R1 | `torchtitan/rl/examples/search_r1/` |
| `torchtitan_recipes.rl.verifiers_dapo_math` | RL verifiers DAPO math | `torchtitan/rl/examples/verifiers/dapo_math/` |
| `torchtitan_recipes.rl.verifiers_terminal_bench` | RL verifiers terminal bench | `torchtitan/rl/examples/verifiers/terminal_bench/` |
| `torchtitan_recipes.sft.slake` | SLAKE medical VQA LoRA SFT (Muse Spark, Muse Glimmer) | `torchtitan_recipes/sft/slake.py` |
| `torchtitan_recipes.decision.qwen3` | Typed-decision (Jev-style) fine-tuning | `torchtitan_recipes/decision/README.md` |
| `torchtitan_recipes.torchft.llama3` | TorchFT replicated training | `torchtitan/experiments/torchft/README.md` |

Select a recipe by its exact import path:

```bash
MODULE=torchtitan_recipes.models.llama3 CONFIG=llama3_8b ./run_train.sh
```

Bundled opt-in component overrides live under `torchtitan_recipes.overrides`.
The generic override mechanism is documented in `torchtitan/config/OVERRIDE.md`
and accepts external modules as well.
