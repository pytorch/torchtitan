# Enabling Fault Tolerance with TorchFT in TorchTitan

## Why Use TorchFT with TorchTitan?

TorchFT is designed to provide fault tolerance when training with replicated weights, such as in DDP or HSDP. By enabling TorchFT in TorchTitan, we can ensure that our training process can continue even if some machines fail. For more information on TorchFT, please refer to the [TorchFT repository](https://github.com/pytorch/torchft/).

**Note:** This is an ongoing development effort, and everything is subject to change.

## Prerequisites for Using TorchFT with TorchTitan

Before using TorchFT with TorchTitan, you need to install TorchFT by following the instructions in the [TorchFT README](https://github.com/pytorch/torchft/blob/main/README.md) to install TorchFT.

Alternatively, you can install TorchFT with `pip install torchft-nightly`.

Training with a per-step quorum (without `fault_tolerance.semi_sync_method`) needs a TorchFT that recovers a replica group whose ranks are at different steps, which [meta-pytorch/torchft#416](https://github.com/meta-pytorch/torchft/pull/416) added: `torchft-nightly` 2026.12.10 or later, or a source build that includes it (TorchFT release 0.3.1 and earlier don't). With a per-step quorum, TorchTitan advances its step and learning rate only when TorchFT commits a step, and a replica group that heals takes them from the train state it recovers, so without that change a recovery that works on some ranks of a replica group only can leave its ranks at different steps.

## Configuring TorchTitan for Using TorchFT

When using TorchFT with TorchTitan, you need to launch multiple replica groups, each of which is a separate TorchTitan instance. Each replica group is responsible for maintaining a copy of the model weights. In case of a failure, the other replica groups can continue training without losing weight information.

For example, if you want to run HSDP on a single machine with eight GPUs, where weights are sharded within four GPUs with two replica groups (2, 4 device mesh), set `data_parallel_replicate_degree=2` and `data_parallel_shard_degree=4` in the selected recipe. However, to utilize TorchFT, you will need to launch two TorchTitan instances, each managing four GPUs and communicating with each other through TorchFT.

## Example Configuration

Let's consider an example where we want to run HSDP on a single machine with eight GPUs, where weights are sharded within four GPUs with two replica groups (2, 4 device mesh). Without using TorchFT, set the corresponding fields on `config.parallelism`. However, in the event of a trainer failure (emulating a real-world machine failure), the entire training process would need to stop and recover from the last checkpoint. This can lead to significant downtime and wasted resources.

With TorchFT, we can tolerate one replica group failure, ensuring that the training process continues uninterrupted. To achieve this, we can launch two TorchTitan instances, each managing four GPUs and communicating with each other through TorchFT. This setup allows for seamless fault tolerance and minimizes the impact of individual trainer failures.
### Launching TorchFT with TorchTitan (Example 1)

To launch TorchFT with TorchTitan, you need to execute the following three commands in different shell sessions:

1. Launch TorchFT lighthouse:

```bash
RUST_BACKTRACE=1 torchft_lighthouse --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000
```

2. Launch the first TorchTitan instance:

```bash
NGPU=4 CUDA_VISIBLE_DEVICES=0,1,2,3 MODULE=torchtitan_recipes.torchft.llama3 CONFIG=llama3_torchft_replica_0 ./run_train.sh
```
3. Launch the second TorchTitan instance:

```bash
NGPU=4 CUDA_VISIBLE_DEVICES=4,5,6,7 MODULE=torchtitan_recipes.torchft.llama3 CONFIG=llama3_torchft_replica_1 ./run_train.sh
```

### Explanation

* We limit the visibility of GPUs for each TorchTitan instance using environment variables `NGPU` and `CUDA_VISIBLE_DEVICES`, as we are running on a single machine. In reality, each TorchTitan instance will not share machines, so these variables are not required.
* `fault_tolerance.enable` in each recipe enables TorchFT functionality.
* `fault_tolerance.group_size=2` tells TorchTitan that there are two replica groups.
* `fault_tolerance.replica_id` identifies each instance.
* Note that the alive replica group with the smallest replica ID will perform checkpointing saving.
* With a per-step quorum (without `semi_sync_method`), the full checkpoint also holds TorchFT's Manager state (its step), so a resumed replica group reports its checkpoint's step to the lighthouse, and a group resumed from an older checkpoint (or started without one) heals from the groups ahead instead of TorchFT's step-0 sync. A checkpoint saved without TorchFT (including by earlier versions) doesn't have this state, so loading it with a per-step quorum fails with `Missing key in checkpoint state_dict: torchft.step`, also through `checkpointer.initial_load_path` with `initial_load_model_only=False`. To resume from one, add `"torchft"` to `checkpointer.exclude_from_loading` for that resume, and start every replica group from the same checkpoint.
* `fault_tolerance.max_retries` (default 10; `None` retries without a bound) bounds the failed commit votes in a row with a per-step quorum (not with `semi_sync_method`): once a replica group has failed `max_retries` votes in a row, its next failed vote raises instead of retrying the step forever, for example when it retries the final step alone after the other groups finished. The default can also end a run while a replica group is down: with `fault_tolerance.min_replica_size` above 1 and the lighthouse's `--min_replicas` below it, the survivors form a quorum that is too small and fail every vote, so with the default they raise on the 11th. Set `--min_replicas` to `min_replica_size` (the quorum then waits for the missing group) or raise `max_retries`. With the defaults (`min_replica_size` 1), a lone surviving group commits its steps.
* `fault_tolerance.init_sync` (default: `true`) is passed to TorchFT's Manager: at TorchFT's step 0 the replica groups load the train state of one source group. `false` skips that transfer, so every replica group must start from identical weights: the same checkpoint, or the same `debug.seed` (the default `None` draws a different seed in each group). Every replica group must use the same value.

In a real-world scenario, `torchft_lighthouse` would likely be on a different machine. The `TORCHFT_LIGHTHOUSE` environment variable is used to tell TorchFT how to communicate with `torchft_lighthouse`. The default value is `http://localhost:29510`.

### Using semi-synchronous training (Example 2)

TorchFT provides algorithms that do not require per-step synchronization and
the replica groups can synchronize weights every N steps.

**Note on Token Counts**: For DiLoCo, there is an important distinction in token-count terminology:

`training.num_tokens_per_train_step` controls the global token budget. The
number of forward/backward iterations accumulated before each optimizer step is
derived from that budget.

- **Tokens per step**: The total token count across all DiLoCo islands/replica groups
- **Inner tokens per step**: The token count within each individual DiLoCo island. This is determined by dividing tokens per step by the number of replica groups.

#### Replica Group 0
```bash
MODULE=torchtitan_recipes.torchft.llama3 CONFIG=llama3_torchft_replica_0 CUDA_VISIBLE_DEVICES=0,1,2,3 NGPU=4 ./run_train.sh
```

#### Replica Group 1
```bash
MODULE=torchtitan_recipes.torchft.llama3 CONFIG=llama3_torchft_replica_1 CUDA_VISIBLE_DEVICES=4,5,6,7 NGPU=4 ./run_train.sh
```

### Training GraphTrainer models (Example 3)

GraphTrainer models (SimpleFSDP with the whole-step graph) train with TorchFT through `torchtitan.experiments.torchft.graph_trainer.FaultTolerantGraphTrainer`. Its config is `FaultTolerantTrainer.Config` with GraphTrainer's `compile` field, and `fault_tolerance` is set as for the other trainers. Launch the Lighthouse and the replica groups as in Example 1.

* SimpleFSDP reduces the gradients inside the graph, where TorchFT has no all-reduce hook. So this trainer averages them over the replica groups after the backward, before the optimizer step (`TorchFTManager.allreduce_gradients`).

## Fault Tolerance Configuration Options

Configure fault tolerance in the selected Python recipe.

For all training modes:

- `config.fault_tolerance.use_async_quorum = False` runs a synchronous quorum:
  the step waits for quorum, including state export/load for healing, before
  forward/backward. The field is ignored when `semi_sync_method` is set, because
  semi-sync training always uses a synchronous quorum. The default (`True`) runs
  the quorum in the background of the step.
- `config.fault_tolerance.process_group = NativeProcessGroup.Config(store_host=..., store_port=...)` gives the Manager a native PyTorch process group instead of a torchft one. See [Native process group](#native-process-group).

[Optional] Only for semi-synchronous training:

- `config.fault_tolerance.sync_steps`: The number of training steps before synchronization.
- `config.fault_tolerance.semi_sync_method`: Synchronization method (e.g., "local_sgd", "diloco")

For more semi-synchronous configuration options, see [config/job_config.py](config/job_config.py).

### Native process group

`NativeProcessGroup` creates a PyTorch process group with `enable_reconfigure=True` across the replica groups, for torchft's [native reconfiguration](https://github.com/meta-pytorch/torchft/blob/main/docs/source/process_group.rst). Use it for a backend that torchft has no wrapper for, such as `nccl2` or an out-of-tree accelerator's backend. It uses private c10d APIs until PyTorch has a public constructor for such a group ([pytorch/pytorch#210709](https://github.com/pytorch/pytorch/issues/210709)).

* `store_host` and `store_port` name a TCPStore that every replica group reaches. Start it before the replica groups, next to the Lighthouse, and keep it up for the whole job, through replica group failures, so it cannot be the store of a replica group's own launch. One store serves one job and one Lighthouse: a backend may refuse a quorum ID already used on it (Gloo does). For example:

  ```python
  # On the Lighthouse host, before the replica groups start. <private-ip> is
  # the host's address on the cluster's private network.
  import socket, threading
  import torch.distributed as dist

  sock = socket.socket()
  sock.bind(("<private-ip>", 29600))
  store = dist.TCPStore(
      "<private-ip>", 29600, is_master=True, wait_for_workers=False,
      master_listen_fd=sock.detach(),
  )
  threading.Event().wait()  # serve until the job ends
  ```

  The replica groups then set `store_host="<private-ip>"` and `store_port=29600`.
* A TCPStore server has no authentication and by default listens on all interfaces. Start it on the cluster's private network only, as above: bind a socket to a private address and pass it with `TCPStore(..., master_listen_fd=sock.detach())`.
* `backend` defaults to the default c10d backend of the available accelerator, or `"gloo"` without one. On CUDA that is `"nccl"`, which is the reconfigurable `nccl2` unless `TORCH_DIST_USE_NCCL2=0`. A backend that can't reconfigure raises a `ValueError`.

### Timeout configuration

For TorchFT to heal correctly, the timeouts below must form a strict hierarchy:
each layer must be longer than the one above it, so that lower-level timeouts
trigger recovery before higher-level timeouts kill the process.

| Parameter | Recommended value | Purpose |
| --- | --- | --- |
| `fault_tolerance.process_group_timeout_ms` | 60000 (60s) | Shortest timeout -- detects a stalled inter-replica collective (e.g. an allreduce hanging because a peer died). TorchFT catches it and marks the step as errored. Must be shorter than `comm.train_timeout_seconds`: TorchFT's FSDP all-reduce hook runs inline within FSDP ops, blocking the default process-group collectives. |
| `comm.train_timeout_seconds` | 120s | Default process-group timeout for intra-replica FSDP collectives during steady-state training. Must exceed `process_group_timeout_ms` so the TorchFT process group can time out and recover before the watchdog kills the process. |
| `comm.init_timeout_seconds` | 180s | Same as above, for initialization, with extra buffer for lazy init, data loading, and JIT compilation. |
| `TORCH_NCCL_NONBLOCKING_TIMEOUT` | 200s | NCCL's internal C++ timeout for non-blocking process-group ops. Must exceed the Python-level timeouts so PyTorch's timeout fires first, allowing graceful handling before NCCL aborts at the C++ level. |
| `TORCHFT_TIMEOUT_SEC` | 180s | Overall deadline for `ft.Manager` operations (quorum, should_commit, ...). Must be shorter than `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`. |
| `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` | 900s | Must exceed all of the above so NCCL doesn't kill the process while TorchFT is still handling a timeout. Set via environment variable. |
| `TORCHFT_QUORUM_TIMEOUT_SEC` | 3600s | Longest timeout — how long a replica waits to join a quorum. Must cover node provisioning time. |

Note: `TORCH_NCCL_NONBLOCKING_TIMEOUT` only needs to beat the Python-level
timeouts above it, so its ordering relative to `TORCHFT_TIMEOUT_SEC` can be relaxed.

## Environment Variables

- `TORCHFT_LIGHTHOUSE`: URL of the lighthouse service
- `TORCHFT_MANAGER_PORT`: Port for the TorchFT manager
- `REPLICA_GROUP_ID`: Identifier for the replica group
- `RUST_LOGS`: Logging level for Rust components
- `RUST_BACKTRACE`: Enable backtrace for debugging
