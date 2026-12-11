We support automatically collecting metrics such as
1. High level system metrics such as MFU, average loss, max loss and words per second along with some
2. Memory metrics to measure max VRAM consumption and the number of OOMs
3. Timing metrics to measure data loading bottlenecks

Those metrics can then be visualized in a TensorBoard, W&B, or MLflow dashboard.

## TensorBoard

To visualize TensorBoard metrics of models trained on a remote server via a local web browser:

1. Add `TensorBoardLogger.Config()` to `metrics.loggers` in your training recipe.

2. Set up SSH tunneling, by running the following from local CLI
```
ssh -L 6006:127.0.0.1:6006 [username]@[hostname]
```

3. Inside the SSH tunnel that logged into the remote server, go to the torchtitan repo, and start the TensorBoard backend
```
tensorboard --logdir=./outputs/tb
```

4. In the local web browser, go to the URL it provides OR to http://localhost:6006/.

## Weights and Biases

Weights and Biases will automatically send metrics to a remote server if you login with `wandb login`

Add `WandBLogger.Config()` to `metrics.loggers` in your recipe. Set
`WANDB_PROJECT` to select the W&B project; the default is `torchtitan`.

Plot metrics against `trainer/step`, the training step. Generated charts already
do; in a saved panel, pick it as the x-axis. W&B's own `Step` (`_step`) counts
log calls instead. Example: training and validation both log at step 10. That
makes two rows, both with `trainer/step` 10, and with two different `Step` values.

`WANDB_RESUME_FROM` and `WANDB_FORK_FROM` take `<run>?_step=N`, so N is a `Step`
value. To start from training step S, use the `Step` of the row whose
`trainer/step` is S.

For an example you can inspect the Llama 3 [recipe](../../torchtitan_recipes/models/llama3.py)

## MLflow

Install the optional tracking client with `pip install mlflow-skinny`
(or the full `mlflow` package).

Add `MLFlowLogger.Config()` to `metrics.loggers` in your recipe and set `MLFLOW_TRACKING_URI`
and `MLFLOW_EXPERIMENT_NAME` to select the tracking server and experiment.

## Configure metric exporters

```python
from torchtitan.observability.metrics import (
    MetricsProcessor,
    TensorBoardLogger,
    WandBLogger,
)

metrics = MetricsProcessor.Config(
    loggers=[WandBLogger.Config(), TensorBoardLogger.Config()],
)
```

Loggers are built and called in list order. An empty list disables metric
export while preserving console reporting. The supervised processor writes
files under `dump_folder/save_tb_folder`; `save_for_all_ranks=True` exports
from every rank, except MLflow always uses the rank that owns the loss.
Logger construction errors propagate to the caller.

Custom exporters subclass `BaseLogger`, define a nested
`Config(BaseLogger.Config)`, and implement `log(metrics, step)` and `close()`.
Their constructors receive their own config and the runtime arguments
`log_dir`, `config_dict`, and `tag`. Set `Config.metrics_rank_only = True`
when an exporter must only run on the metrics rank.

The RL metrics processor accepts the same `loggers` list, builds it on the
controller, and retains its own aggregation and console filters. RL uses the
same W&B project default without changing environment variables.

## Expert balance of MoE layers

Set `expert_balance_metrics` on the trainer config to log, at every
`metrics.log_freq`, how evenly each MoE layer loaded its experts in the
optimizer step being logged. It is off by default:

```python
config.expert_balance_metrics = ExpertBalanceMetrics.Config()
```

The load of an expert is the number of tokens routed to it, summed over the
microbatches of the step and over all ranks.

| Metric | Definition over the experts of one layer |
| --- | --- |
| `expert_balance/<layer>/load_cv` | Population standard deviation of the load over its mean |
| `expert_balance/<layer>/peak_load_factor` | Maximum load over the mean load |
| `expert_balance/<layer>/cold_expert_fraction` | Fraction of experts with less than a tenth of the mean load |
| `expert_balance/<layer>/ep_rank_peak_load_factor` | With expert parallelism: the busiest EP rank's load over the mean rank load |

`<layer>` is the module path of the MoE, such as `layers.3.feed_forward`.
Example: a layer of four experts that receive `[0, 10, 10, 20]` tokens logs
`load_cv` 0.707, `peak_load_factor` 2 and `cold_expert_fraction` 0.25. A layer
that received no tokens logs NaN for all statistics.

Under expert parallelism every token of a MoE layer waits for the layer's
busiest EP rank. EP rank `r` owns the `r`-th `1/ep` of the experts. With EP 2,
the example's ranks load `[10, 30]`, so `ep_rank_peak_load_factor` is 1.5. The
counts are summed over the step and all ranks, so a single dispatch is on
average at least this skewed. No placement of whole experts on ranks gets below
`max(1, peak_load_factor * ep / num_experts)`, 1.0 in the example. Re-placing
experts can recover at most the gap down to it; getting below it needs a hot
expert split over ranks.

Every MoE layer of the model is logged, whichever way its load is balanced
and whether or not the layers have the same number of experts. On a logged
step the trainer sums the routers' token counts over all ranks before the
optimizer step, with one all-reduce per mesh for all layers. The sum is exact while one rank routes
fewer than 2^24 tokens to one expert in one step. With the option set, an
optimizer step post-hook zeroes the counts at every step, so that layers
without a balancing hook (`load_balance_coeff=None` or
`freeze_expert_bias=True`) also report a single step.

The option raises a `ValueError` for a model without MoE layers, with pipeline
parallelism, where a rank only holds the counts of its own stages, and with
the TorchFT trainer.
