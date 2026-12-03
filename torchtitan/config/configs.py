# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Shared configuration dataclasses for torchtitan.

Some configs live near their owner instead of here:
  - Profiler.Config                 (in observability/profiler.py)
  - Optim.Config                    (in components/optim/optim.py)
  - OptimizersContainer.Config      (in components/optim/optimizer.py)
  - LRSchedulersContainer.Config    (in components/optim/lr_scheduler.py)
  - MetricsProcessor.Config         (in observability/metrics.py)
  - CheckpointManager.Config        (in components/checkpointer/dcp.py)

Configs without a clear single owner (or with circular-import constraints)
live here.

Most knobs belong to a component or to the model, not here. But some options
have no suitable home, e.g. the training token-budget settings, and those can
be placed here. Discuss with the maintainers first if you intend to add one.

Configuration is provided by Python recipe functions. See
``torchtitan/config/README.md``.
"""

from dataclasses import dataclass, field
from typing import Literal, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    # Runtime import would be circular: torchtitan.distributed imports
    # torchtitan.config.
    from torchtitan.distributed.process_group_options import ProcessGroupOptions

CommBackend = Literal["default", "fake", "real_pp_fake_spmd"]


@dataclass(kw_only=True, slots=True)
class TrainingConfig:
    num_tokens_per_microbatch_per_dp_rank: int = 16384
    """
    Number of input-token slots processed per data-parallel rank in one model
    forward, before context or tensor parallel sharding.
    """

    num_tokens_per_train_step: int = -1
    """
    Global number of input-token slots across data-parallel ranks, pipeline
    microbatches, and gradient accumulation steps. Defaults to
    `training.num_tokens_per_microbatch_per_dp_rank * num_pp_microbatches *
    data-parallel degree`.
    """

    def __post_init__(self) -> None:
        if self.num_tokens_per_microbatch_per_dp_rank <= 0:
            raise ValueError(
                "num_tokens_per_microbatch_per_dp_rank must be greater than 0."
            )
        if self.num_tokens_per_train_step != -1 and self.num_tokens_per_train_step <= 0:
            raise ValueError("num_tokens_per_train_step must be -1 or greater than 0.")

    steps: int = 10000
    """How many train steps to run"""

    disable_accelerator_graphs: bool = False
    """
    Disable accelerator graph capture and replay for the forward and backward
    pass. Accelerator graphs require fixed-shape inputs and no CPU<->GPU synchronization during
    the captured region. Expert parallelism is supported only with HybridEP
    when ``non_blocking_capacity_factor`` is set. Other EP backends synchronize
    with the host during dispatch. For pipeline parallelism, TorchTitan
    configures the schedule-derived directed-edge process groups required by
    looped and split-backward schedule replay. Accelerator graphs are
    independent of ``torch.compile(mode="reduce-overhead")``, which performs its
    own CUDA graph capture.
    """

    accelerator_graph_per_microbatch_group: bool = False
    """Capture and replay one uniform microbatch group.

    Every group must have the same input structure, tensor metadata, and set of
    parameters receiving gradients. Each replay performs its own FSDP gradient
    reduction and reshard. With HSDP, each replay also performs the replica
    all-reduce. This costs one all-reduce per group and may not be bitwise
    identical to eager accumulation, which all-reduces once.
    This mode supports RL workloads where the number of microbatch groups can
    change.
    """
    # TODO: Remove this option when multiple accelerator graphs support variable group
    # counts without duplicating the gradient accumulation logic.

    preprocess_microbatch_groups_lazily: bool = False
    """Preprocess each microbatch group (host-to-device copy, masks) just before its
    forward/backward, not all groups up front, so RL can read the next microbatches
    during training. Requires ``disable_accelerator_graphs=True`` and no SDC replay.
    """


@dataclass(kw_only=True, slots=True)
class PrecisionConfig:
    """Parameter, compute, and gradient-reduction dtypes of the model.

    Owned by the root config of a job (``Trainer.Config``, RL ``Controller.Config``)
    and passed to the training engine.
    """

    dtype: Literal["bfloat16", "float32"] = "float32"
    """
    torch dtype of parameters, gradients, and optimizer states. In contrast to mixed
    precision training, setting dtype=bfloat16 will put all parameters, gradients, and
    optimizer states in bfloat16, without an extra copy of fp32 weights.
    In the case of full bf16 training, RoPE calculations and logits will still be in fp32.
    Frozen parameters, except preserve_dtype_params, are stored in param_dtype when
    it is narrower than dtype.
    """

    param_dtype: Literal["bfloat16", "float32"] = "bfloat16"
    """
    torch dtype to use for parameters when applying mixed precision via fully_shard or torch.autocast.
    This feature takes effect via fully_shard when data_parallel_shard_degree > 1 or
    context_parallel_degree > 1; it takes effect via torch.autocast when data_replicate_degree >= 1
    and no other parallelism is enabled, i.e. under DDP or single-device training.
    """

    reduce_dtype: Literal["bfloat16", "float32"] = "float32"
    """
    torch dtype to use for reductions when applying mixed precision via FSDP.
    This feature only takes effect when data_parallel_shard_degree > 1
    """

    def __post_init__(self) -> None:
        if self.dtype == "bfloat16" and self.param_dtype == "float32":
            raise ValueError(
                "fp32 compute needs fp32 parameters. Set precision.dtype='float32'."
            )


@dataclass(kw_only=True, slots=True)
class CommConfig:
    init_timeout_seconds: int = 300
    """Timeout for communication operations, during initialization and first train step."""

    train_timeout_seconds: int = 100
    """
    Timeout for communication operations after the first train step --
    usually a tighter bound than during initialization.
    """

    trace_buf_size: int = 20000
    """Flight recorder ring buffer size, >0 means recording by default, 0 means disabled"""

    save_traces_folder: str = "comm_traces"
    """Flight recorder trace files location"""

    save_traces_file_prefix: str = "rank_"
    """Flight recorder trace files prefix"""

    process_group_options: "dict[str, ProcessGroupOptions]" = field(
        default_factory=dict
    )
    """Process-group options per mesh axis name, e.g.
    ``{"dp_shard": NCCLProcessGroupOptions(min_ctas=16, max_ctas=16)}``; other
    axes keep the backend's defaults. Under context parallelism FSDP shards over
    the flattened ``dp_shard`` x ``cp`` group, named ``dp_shard_cp`` here. Raises
    for any other name, for ``dp_shard_cp`` without context parallelism, and
    with ``parallelism.fsdp_enable_cpu_offloading`` (an axis override would drop
    the CPU gloo backend of that axis)."""

    sm_carveout: int = 0
    """SMs that GEMMs leave free for communication kernels (0: off), set with
    ``torch._C._set_sm_carveout_experimental``. Kernels that do not read the
    setting ignore it; measured on cuBLAS bf16 matmuls and ``torch._grouped_mm``.
    Requires a CUDA build; raises otherwise."""

    backend: CommBackend = "default"
    """Communication topology used for training or distributed debugging.

    Options:
    - ``"default"`` uses real process groups for every configured mesh axis.
    - ``"fake"`` represents PP coordinate ``FAKE_PP_RANK`` and SPMD coordinate
      zero in a completely fake logical mesh. It validates configuration,
      shapes, ownership, and PyTorch-managed memory without real transport.
    - ``"real_pp_fake_spmd"`` runs one physical process per PP rank and
      uses a real NCCL PP group while DP, TP, CP, and EP remain fake. It
      exercises pipeline transport, buffers, and accelerator graphs without allocating
      the complete logical world.

    ``NGPU`` is the complete logical world size. ``FAKE_PP_RANK`` applies only
    to ``"fake"``; ``"real_pp_fake_spmd"`` uses physical ``RANK`` as its PP
    coordinate. See ``docs/debugging.md`` for launch examples and limitations.
    """

    def __post_init__(self) -> None:
        if self.process_group_options and self.backend != "default":
            raise ValueError(
                "comm.process_group_options requires comm.backend='default', "
                f"got {self.backend!r}"
            )
        if self.sm_carveout and torch.version.cuda is None:
            raise ValueError("comm.sm_carveout requires a CUDA build of PyTorch")


@dataclass(kw_only=True, slots=True)
class DebugConfig:
    seed: int | None = None
    """Choose the base RNG seed used for training"""

    distinct_seed_mesh_axes: list[str] = field(default_factory=lambda: ["pp"])
    """Mesh axes whose ranks each get a distinct RNG seed."""

    spmd_typechecking: bool = False
    """Enable global SPMD type checking."""

    deterministic: bool = False
    """Use deterministic algorithms wherever possible, may be slower"""

    deterministic_warn_only: bool = False
    """Only warns about ops without deterministic implementations rather than erroring out  """

    detect_anomaly: bool = False
    """Enable torch.autograd anomaly detection to help track down NaN/Inf gradients.
    Note: incurs significant overhead; for debugging only."""

    batch_invariant: bool = False
    """Enable batch-invariant mode to use batch-invariant ops in model
    forward and deterministic NCCL collective reduction order"""

    print_config: bool = False
    """Print the job configs to terminal"""

    save_config_file: str | None = None
    """Path to save job config into"""

    enable_structured_logging: bool = True
    """Whether to enable the structured per-rank trace logger (see
    ``torchtitan.observability.structured_logger``). When False, all
    ``log_trace_span`` / ``log_trace_instant`` / ``log_trace_scalar`` calls
    are no-ops. Disable to fully eliminate trace overhead."""

    def __post_init__(self):
        # dp_replicate ranks hold replicated params, so distinct seeds there
        # would initialize each replica differently.
        if "dp_replicate" in self.distinct_seed_mesh_axes:
            raise ValueError(
                "debug.distinct_seed_mesh_axes must not contain 'dp_replicate': "
                "its ranks hold replicated parameters and would be initialized "
                "differently."
            )
