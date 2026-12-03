# Silent data corruption

TorchTitan can detect silent data corruption (SDC) by re-executing a
deterministic forward/backward and comparing all of its observable effects.
The feature is disabled by default.

Replay-based detection is one of several SDC strategies: alternatives include
shadow computation on redundant hardware and algorithm-level checks such as
checksummed matmuls. Replay trades extra forward/backward time on checked
steps for an in-training, hardware-agnostic check, and requires fully
deterministic execution.

## Configuration

The feature has no CLI flags; enable it programmatically in a config/recipe
by assigning a config (`config.sdc_replayer` is `None` by default, which
disables replay):

```python
from torchtitan.observability.sdc_replayer import SDCReplayer

config.debug.deterministic = True
config.sdc_replayer = SDCReplayer.Config(
    num_steps=1,    # optimizer steps checked after each (re)start; -1 checks every step
    num_replays=1,  # re-executions compared against the reference
)
```

`num_steps` counts optimizer steps from trainer start and restarts after every
checkpoint load, so the default checks the first step after every (re)start,
where corruption from a bad restore or initialization is most likely. Every
`forward_backward` call of a checked step is checked, including a step that
spans several calls.
`num_replays` is the number of times the checked forward/backward is
re-executed and compared against the initial reference execution; it must be
at least one, and higher values catch intermittent corruption a single replay
can miss.

Replay requires `debug.deterministic=True`,
`debug.deterministic_warn_only=False`, and uses `torch.hash_tensor`.

## What is replayed

Each `forward_backward` call of a checked optimizer step is replayed on its
own. A call includes every gradient accumulation step and every pipeline
microbatch it was given. State is restored before every execution. The
reference and intermediate executions are discarded. Only the final
execution's gradients, registered buffers, RNG advancement, and loss are
committed.

A call can start with gradients from the step's earlier calls. The snapshot
copies them, and restore copies the values back in place, preserving their
storage addresses for accelerator graphs. Parameters that entered without a
gradient return to `None`. The step's first call starts with `None` gradients,
so it copies nothing; each later checked call holds one copy of this rank's
gradients while it runs.

Register module-owned tensors that accumulate across microbatches, for example
with `self.register_buffer("pending_grad", None, persistent=False)`. Replay can
then restore the accumulator before each execution and check its final value.
A plain attribute would accumulate the same gradients again on every replay.

Eager execution, `torch.compile`, accelerator graphs, symmetric-memory FSDP,
distributed GEMM, async TP, DeepEP v2, and HybridEP can
participate in replay. GraphTrainer uses the same replay boundary. Execution
backends do not need their internal scratch state restored as long as one
forward/backward invocation completes before it returns and later invocations
overwrite that state before reading it. Such scratch state is neither
snapshotted nor included in the replay signature.

## Limitations

Per-microbatch-group accelerator graphs
(`training.accelerator_graph_per_microbatch_group=True`) do not support replay.

Accelerator graphs currently require `sdc_replayer.num_replays=1`. With more
replays, a graph replay is checked against an eager first execution, and no CI
config has checked that yet. Also, a forward that replaces a registered buffer
would keep writing to the buffer its graph captured, not the restored one.

Tensors with the `torch.sparse_coo` layout are coalesced before their indices and
values are hashed separately, without a dense copy. Both layouts use the
XOR-based `torch.hash_tensor` mode, so permutations and some repeated-value
corruptions can collide.

## Failure reporting

A mismatch raises `SDCReplayMismatch` on every rank before gradient clipping,
the optimizer, the learning-rate scheduler, or checkpoint saving. The checked
signature includes the loss, local parameter gradients, registered buffers,
Python RNG state, and torch RNG state. The exception identifies the optimizer
step, the step's position in the current check schedule (`local_step`), the
replay number, the originating rank, and the first differing signature entry.

The expected checked-step cost is `1 + num_replays` forward/backward
executions. Unchecked steps do not compute replay signatures.
