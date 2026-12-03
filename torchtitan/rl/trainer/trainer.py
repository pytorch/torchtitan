# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import logging
import os
import pickle
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torchstore as ts
from torch.distributed.checkpoint.stateful import Stateful
from torchstore import RankRole

from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.config import Configurable, PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.validation import validate_model_training_config
from torchtitan.distributed import utils as dist_utils
from torchtitan.models.base.model import BaseModel
from torchtitan.models.common.aux_loss import collect_aux_loss_metrics
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.logging import init_logger
from torchtitan.observability.metrics import compute_training_performance_metrics
from torchtitan.rl.controller.metrics import combine_microbatch_metrics
from torchtitan.rl.trainer.batcher import TrainingMicrobatch
from torchtitan.rl.transport.model_state_dict import (
    ModelStateDictTransport,
    TensorShard,
    TrainerSource,
)
from torchtitan.rl.transport.rdma_microbatch import (
    RDMAMicrobatch,
    RDMAMicrobatchPrefetcher,
)
from torchtitan.tools import utils
from torchtitan.training_engine import TrainingEngine

logger = logging.getLogger(__name__)


class MirroredState(Stateful):
    """Checkpoint state produced elsewhere and mirrored into the trainer.

    ``value`` is replaced by the controller before saving the next trainer
    checkpoint. ``loaded`` holds the value restored by the checkpointer so the
    controller can retrieve it after actor startup. Separate fields prevent a
    fresh value from being mistaken for restored state.
    """

    def __init__(self) -> None:
        self.value: Any = None
        self.loaded: Any = None

    def state_dict(self) -> dict[str, bytes]:
        return {"state": pickle.dumps(self.value)}

    def load_state_dict(self, state_dict: dict[str, bytes]) -> None:
        self.loaded = pickle.loads(state_dict["state"])


@dataclass(frozen=True, slots=True)
class OptimizerStepOutput:
    """Result returned by `Trainer.optim_step` to the controller."""

    policy_version: int
    metrics: dict[str, float]


class Trainer(Configurable):
    """Updates policy based on collected TrainingSample using TorchTitan components.

    Exposes separate `forward_backward` and `optim_step` endpoints, called
    explicitly by the controller.

    Args:
        config: Trainer.Config with all model/optimizer/parallelism settings.
        precision: Parameter, compute, and gradient-reduction dtypes, from
            ``Controller.Config.precision``.
        max_num_documents: Fixed varlen metadata capacity configured by the batcher.
        hf_assets_path: Path to HF assets folder for checkpoint loading.
            Shared with the generator (both load from the same HF checkpoint).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TrainingEngine.Config):
        """Trainer configuration for model, optimizer, training, and parallelism."""

        model: BaseModel.Config
        """Trainer model config, built for ``parallelism``."""

    def __init__(
        self,
        config: Config,
        *,
        precision: PrecisionConfig,
        max_num_documents: int | None,
        hf_assets_path: str = "",
        output_dir: str,
    ):
        init_logger()
        # Quiet torchstore's per-op transport-resolve INFO spam (very noisy in CI).
        logging.getLogger("torchstore.transport").setLevel(logging.WARNING)
        sl.init_structured_logger(
            source="rl_trainer",
            output_dir=output_dir,
            rank=int(os.environ.get("RANK", "0")),
            enable=config.debug.enable_structured_logging,
        )
        sl.log_trace_instant("structured_logger_started")

        self.config = config
        validate_model_training_config(
            config.model,
            parallelism=config.parallelism,
            training=config.training,
            debug=config.debug,
            activation_remat=config.activation_remat,
            max_num_documents=max_num_documents,
        )

        self.engine = TrainingEngine(
            config,
            model_config=config.model,
            precision=precision,
            max_num_documents=max_num_documents,
            output_dir=output_dir,
        )
        engine = self.engine
        self._resume_state = MirroredState()

        # Send parameters in the dtype the generator computes with, as FSDP casts
        # them for the trainer's forward. Only cast when it differs.
        self._transfer_dtype = (
            TORCH_DTYPE_MAP[precision.param_dtype]
            if precision.param_dtype != precision.dtype
            else None
        )
        # Set by `register_model_state_dict_source`; None pushes through TorchStore.
        self._model_state_dict_transport: ModelStateDictTransport | None = None

        self.gpu_peak_flops = utils.get_peak_flops(
            engine.device_memory_monitor.device_name
        )
        engine.initialize(
            hf_assets_path=hf_assets_path,
            extra_states={"resume": self._resume_state},
        )

        if self.gpu_peak_flops is not None:
            logger.info(f"Peak FLOPS used for computing MFU: {self.gpu_peak_flops:.3e}")
        logger.info(
            f"{engine.device.type.upper()} memory usage for model: "
            f"{engine.model_device_mem_stats.max_reserved_gib:.2f}GiB"
            f"({engine.model_device_mem_stats.max_reserved_pct:.2f}%)"
        )

        engine.load_checkpoint()
        if engine.device.type == "cpu":
            self._push_model_state_dict_stream = None
        else:
            self._push_model_state_dict_stream = torch.Stream(device=engine.device)
            self._mark_model_state_dict_ready_for_push()
        if config.checkpointer is None:
            logger.warning(
                "Checkpoint disabled, skip weight loading and use random-initialized weights. "
                "Configure checkpointer to load from a checkpoint."
            )

        engine.start_profiler()
        engine.device_memory_monitor.reset_peak_stats()

        # Data parallelism: mesh is available after model construction builds it.
        self.dp_enabled = engine.parallelism_context.dp_enabled
        dp_mesh = engine.parallelism_context.get_optional_mesh("dp")
        if dp_mesh is not None:
            self.dp_size = dp_mesh.size()
            self.dp_rank = dp_mesh.get_local_rank()
        else:
            self.dp_size = 1
            self.dp_rank = 0
        # Batches read over RDMA so far; the next batch's `batch_index` must equal it.
        self._num_rdma_batches_read = 0
        # forward_backward calls run their engine work and metric collectives one at a time,
        # in arrival order (asyncio.Lock wakes waiters first in, first out).
        self._forward_backward_lock = asyncio.Lock()
        # This step's totals over its forward_backward calls; optim_step resets them.
        self._step_forward_backward_s = 0.0
        self._step_num_tokens_per_dp_rank = 0
        self._step_num_flops = 0
        self._step_read_microbatches_s = 0.0

    @property
    def policy_version(self) -> int:
        """Number of completed optimizer steps, restored with engine state."""
        return self.engine.num_completed_steps

    async def get_resume_state(self) -> dict[str, Any] | None:
        """Return controller resume state restored with the trainer checkpoint."""
        return self._resume_state.loaded

    def _mark_model_state_dict_ready_for_push(self) -> None:
        """Order the push stream after the latest model-weight updates."""
        if self._push_model_state_dict_stream is None:
            return

        # Capture the dependency when weights become final: the push must wait
        # for the optimizer updates. optim_step syncs the host before the push
        # starts, so the stream saves nothing today; it is kept for the TODO in
        # `Controller._trainer_loop` that overlaps the push with forward/backward.
        self._push_model_state_dict_stream.wait_stream(
            torch.accelerator.current_stream(self.engine.device)
        )

    async def close(self) -> None:
        """Close actor-local resources before the process mesh stops.

        The trainer does not own the distributed process group lifecycle here:
        Monarch created it for the actor mesh, and ``ProcMesh.stop()`` performs
        the final teardown. Destroying it from this endpoint can race with mesh
        shutdown and hang at process exit.
        """
        self.engine.close()
        logger.debug("Trainer close requested; ProcMesh.stop owns PG teardown.")

    async def sync_log_step(self, step: int, relative_step: int | None = None) -> None:
        """Sync the structured-logger step counter from the controller."""
        sl.set_step(step, relative_step=relative_step)

    def _reduce_forward_backward_metrics(
        self,
        *,
        sum_reduced_metrics: dict[str, torch.Tensor],
        max_reduced_metrics: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """Reduce forward/backward metrics across the loss mesh.

        Args:
            sum_reduced_metrics: Per-rank token sums (mean/frac keys) to be
                SUM-reduced; the controller divides them by the step's
                loss-token count.
            max_reduced_metrics: Per-rank values to be MAX-reduced.

        Returns:
            {key: float} after collective reduction.
        """
        # TODO: switch from plain tensors to DTensor / spmd_types so the
        # reduction op is encoded in the placement instead of split across
        # `sum_reduced_metrics` / `max_reduced_metrics` dicts.
        loss_mesh = self.engine.parallelism_context.get_optional_mesh("loss")

        out: dict[str, float] = {
            key: dist_utils.dist_sum(value.detach(), loss_mesh)
            for key, value in sum_reduced_metrics.items()
        }
        out.update(
            {
                key: dist_utils.dist_max(value.detach(), loss_mesh)
                for key, value in max_reduced_metrics.items()
            }
        )
        return out

    @sl.log_trace_span("forward_backward")
    async def forward_backward(
        self,
        microbatch_groups: (
            list[list[TrainingMicrobatch]] | list[list[RDMAMicrobatch]]
        ),
        aux_loss_denominators: torch.Tensor,
    ) -> dict[str, float] | None:
        """Run one optimizer step's forward/backward microbatches, or part of them when the batcher
        streams microbatches.

        Args:
            microbatch_groups: This rank's column of the batcher's
                `[num_groups][num_microbatches_per_group][dp_degree]` grid. Under PP, each group runs
                as one pipeline step. `RDMAMicrobatch`es unless `rdma_min_tensor_bytes` is None. With
                `preprocess_microbatch_groups_lazily`, they are read a few ahead of training.
            aux_loss_denominators: R / N (routed tokens per loss token, over every DP rank) of
                the step's batches sent so far, this one included, one per routing depth
                (`aux_loss.aux_loss_denominators`), computed by the controller.

        Returns:
            dict[str, float] | None: Globally-reduced metrics, or ``None`` on
                ranks without the last pipeline stage, which compute no loss.
                /mean and /frac metrics are token sums: the caller divides them
                by the step's loss-token count.

        Example:
            # dp_degree=2, tp=2, one microbatch per group,
            # grid = [[[mb_00, mb_01]], [[mb_10, mb_11]]]
            # ranks 0, 1 (DP rank 0) get microbatch_groups = [[mb_00], [mb_10]]
            # ranks 2, 3 (DP rank 1) get microbatch_groups = [[mb_01], [mb_11]]
        """
        logger.debug(
            f"{os.getpid()=} Trainer forward_backward "
            f"policy_version={self.policy_version}"
        )
        engine = self.engine
        microbatches = [
            microbatch for group in microbatch_groups for microbatch in group
        ]
        # The batcher pads every microbatch to the same token count.
        self._step_num_tokens_per_dp_rank += (
            len(microbatches)
            * self.config.training.num_tokens_per_microbatch_per_dp_rank
        )
        uses_rdma = bool(microbatches) and isinstance(microbatches[0], RDMAMicrobatch)
        if uses_rdma:
            # A wrong column, or a batch read twice or out of order, fails here instead of training.
            # Both counters start at 0 in their own process, and every registered batch trains in order.
            for microbatch_index, microbatch in enumerate(microbatches):
                identity = (
                    microbatch.batch_index,
                    microbatch.dp_rank,
                    microbatch.microbatch_index,
                )
                expected = (self._num_rdma_batches_read, self.dp_rank, microbatch_index)
                if identity != expected:
                    raise ValueError(
                        "RDMA microbatch (batch_index, dp_rank, microbatch_index) is "
                        f"{identity}, expected {expected}."
                    )
            self._num_rdma_batches_read += 1
        # With graphs, the engine replays the step's first call as one graph, so that call needs
        # the same group count every step. Packing changes a step's group count, so the step's
        # first group goes in its own call. That adds a gradient reduction per step only under
        # HSDP or deferred reduction, which reduce once per call.
        # `step_started` is current here. The controller sends the step's first call after
        # optim_step returns, and call k only after call k-2 returned. By then call k-1 holds the
        # lock and has run its engine call.
        if (
            len(microbatch_groups) > 1
            and engine.uses_forward_backward_accelerator_graphs
            and not engine.step_started
        ):
            engine_calls = [microbatch_groups[:1], microbatch_groups[1:]]
        else:
            engine_calls = [microbatch_groups]
        # One per engine call. Their first reads start now, while the previous call may still run
        # on the GPU. A split first call's two prefetchers share the link for their first reads.
        # The controller rejects RDMA with PP, so every group holds one microbatch.
        # TODO: the cp * tp ranks of a DP replica read the same column. Read it once per replica
        # and broadcast it, to cut the trainer's reads by cp * tp. Needs a per-replica group.
        prefetchers = (
            [
                RDMAMicrobatchPrefetcher(
                    [microbatch for group in call_groups for microbatch in group]
                )
                for call_groups in engine_calls
            ]
            if uses_rdma
            else []
        )
        if not uses_rdma:
            # Image files become pixel values now; RDMA prefetchers do it on their read thread.
            engine_calls = [
                [
                    [microbatch.preprocess_images() for microbatch in group]
                    for group in groups
                ]
                for groups in engine_calls
            ]
        try:
            # One call at a time, so every rank issues its metric collectives in the same order.
            async with self._forward_backward_lock:
                # Busy time starts here: the wait for the lock is the previous call's busy time.
                forward_backward_start = time.perf_counter()
                loss_metrics_by_group: list[list[dict[str, torch.Tensor]]] = []
                for call_inputs in prefetchers if uses_rdma else engine_calls:
                    result = engine.forward_backward(
                        microbatch_groups=call_inputs,
                        aux_loss_denominators=aux_loss_denominators,
                    )
                    loss_metrics_by_group += result.loss_metrics
                    self._step_num_flops += result.num_flops
                self._step_read_microbatches_s += sum(
                    prefetcher.read_s for prefetcher in prefetchers
                )
                # Wait for the GPU off the event loop, so a queued call can check its microbatches
                # and start its reads meanwhile. The loss metrics below need the GPU results anyway.
                await asyncio.to_thread(
                    torch.accelerator.current_stream(engine.device).synchronize
                )
                if not engine.pp_has_last_stage:
                    # Ranks without the last stage compute no loss metrics.
                    self._step_forward_backward_s += (
                        time.perf_counter() - forward_backward_start
                    )
                    return None
                microbatch_metrics: list[dict[str, float]] = []
                # TODO: pick the cross-rank reduce with loss_metric_reduce_op, so /min keys take
                # the min across ranks too (no RL loss emits /min today).
                for group_metrics in loss_metrics_by_group:
                    for loss_metrics in group_metrics:
                        microbatch_metrics.append(
                            self._reduce_forward_backward_metrics(
                                sum_reduced_metrics={
                                    key: value
                                    for key, value in loss_metrics.items()
                                    if not key.endswith("/max")
                                },
                                max_reduced_metrics={
                                    key: value
                                    for key, value in loss_metrics.items()
                                    if key.endswith("/max")
                                },
                            )
                        )

                metrics = combine_microbatch_metrics(microbatch_metrics)
                if uses_rdma:
                    # The slowest rank's read time this step so far, hidden or not (max over the loss mesh).
                    # Each call reports the step's running total, so the controller's max over the step's
                    # calls (`combine_microbatch_metrics`) is the step total.
                    read_microbatches_s = torch.tensor(
                        self._step_read_microbatches_s, device=engine.device
                    )
                    metrics.update(
                        self._reduce_forward_backward_metrics(
                            sum_reduced_metrics={},
                            max_reduced_metrics={
                                "timing/trainer/read_microbatches/max": read_microbatches_s
                            },
                        )
                    )
                self._step_forward_backward_s += (
                    time.perf_counter() - forward_backward_start
                )
                return metrics
        finally:
            for prefetcher in prefetchers:
                # Cancels the reads of a call that failed before its engine read them all.
                prefetcher.close()

    @sl.log_trace_span("optim_step")
    async def optim_step(
        self, *, resume_state: dict[str, Any], last_step: bool = False
    ) -> OptimizerStepOutput:
        """Clip gradients, step optimizer + LR scheduler, return updated state."""
        # TODO: Accept optional optimizer params (e.g. learning rate)
        # to allow controller-owned schedules.

        engine = self.engine
        # Capture the learning rates used by this optimizer update before the
        # scheduler advances in engine.optim_step().
        lr_metrics = engine.optim.lr_schedulers.get_metrics()

        optim_start = time.perf_counter()
        grad_norm = engine.optim_step()
        self._mark_model_state_dict_ready_for_push()
        self._resume_state.value = resume_state

        # TODO: Move performance, LR, and auxiliary-loss reporting into a shared
        # trainer metrics interface while preserving controller-side aggregation.
        mean_num_flops = self._step_num_flops
        if engine.parallelism_context.dp_enabled:
            mean_num_flops = dist_utils.dist_mean_tensor(
                torch.tensor(mean_num_flops, dtype=torch.float64, device=engine.device),
                engine.parallelism_context.get_mesh("dp"),
            ).item()

        # Busy time only: the forward_backward calls plus this update, not the waits between them.
        performance = compute_training_performance_metrics(
            num_tokens=self._step_num_tokens_per_dp_rank,
            elapsed_time=(
                self._step_forward_backward_s + time.perf_counter() - optim_start
            ),
            non_data_parallel_size=engine.parallelism_context.non_data_parallel_size,
            num_flops=mean_num_flops,
            gpu_peak_flops=self.gpu_peak_flops,
            has_quantization=engine.has_quantization,
        )
        self._step_forward_backward_s = 0.0
        self._step_num_tokens_per_dp_rank = 0
        self._step_num_flops = 0
        self._step_read_microbatches_s = 0.0

        engine.save_checkpoint(last_step=last_step)
        engine.step_profiler()
        device_mem_stats = engine.device_memory_monitor.get_peak_stats()
        engine.device_memory_monitor.reset_peak_stats()

        logger.debug(
            f"{os.getpid()=} Trainer optim_step done, "
            f"policy_version={self.policy_version}"
        )

        return OptimizerStepOutput(
            policy_version=self.policy_version,
            metrics={
                "trainer/grad_norm/mean": float(grad_norm.item()),
                **{f"trainer/{key}": value for key, value in lr_metrics.items()},
                "trainer/policy_version": float(self.policy_version),
                "trainer/tokens_per_second": performance["tokens_per_second"],
                "trainer/tflops": performance["tflops"],
                "trainer/memory/max_active_gib": device_mem_stats.max_active_gib,
                "trainer/memory/max_active_percent": device_mem_stats.max_active_pct,
                "trainer/memory/max_reserved_gib": device_mem_stats.max_reserved_gib,
                "trainer/memory/max_reserved_percent": (
                    device_mem_stats.max_reserved_pct
                ),
                "trainer/memory/num_alloc_retries": float(
                    device_mem_stats.num_alloc_retries
                ),
                "trainer/memory/num_ooms": float(device_mem_stats.num_ooms),
                **{
                    key: value.item()
                    for key, value in collect_aux_loss_metrics(
                        engine.parallelism_context,
                        num_loss_tokens=engine.global_loss_token_count,
                    ).items()
                },
                **(
                    {"trainer/mfu_percent": performance["mfu_percent"]}
                    if "mfu_percent" in performance
                    else {}
                ),
            },
        )

    @sl.log_trace_span("push_model_state_dict")
    async def push_model_state_dict(self) -> None:
        """Publish model weights for generators to pull.

        With TorchStore, the live GPU tensors are put directly, so the trainer
        keeps no CPU snapshot of its own. With the colocated SharedMemory transport,
        TorchStore copies (and casts) each tensor straight into StorageVolume
        memory; other transports make a GPU cast copy of each batch first.

        Ordering (see `Controller._trainer_loop`):
        - The worker synchronizes the push stream and runs the put with it
          current, so TorchStore reads weights after the last optimizer step.
        - The TorchStore put runs in an `asyncio.to_thread` worker, so it
          doesn't block this actor's event loop.
        - The controller awaits this push before the next forward/backward,
          which blocks this actor's event loop while it launches GPU work and
          would delay the push's reply.
        - The controller awaits the generators' pull of this push before the
          next push overwrites the TorchStore key.

        Every push carries the trainable parameters and the buffers. Generators load the
        frozen parameters from `generator.checkpointer`: for LoRA the base, so a push
        carries only the adapters (`lora_a`, `lora_b`) and the buffers.

        With a ``ModelStateDictTransport``, the push instead stages the tensors in
        its pinned staging buffer, which generators read directly; the same
        ordering applies, and the next push overwrites the staging buffer.
        Staging enqueues its copies on the push stream from this thread; only
        the wait for them is off the event loop.
        """
        transport = self._model_state_dict_transport
        if transport is not None:
            stream = self._push_model_state_dict_stream
            with stream if stream is not None else nullcontext():
                transport.stage(self._trainable_model_state_dict())
            # Generators read the staging buffer outside stream order.
            if stream is not None:
                await asyncio.to_thread(stream.synchronize)
            return
        model_state_dict = self._trainable_model_state_dict()
        await asyncio.to_thread(
            self._put_model_state_dict,
            model_state_dict,
            self._preserve_dtype_keys(model_state_dict),
        )

    def _put_model_state_dict(
        self,
        model_state_dict: dict[str, torch.Tensor],
        preserve_dtype_keys: frozenset[str],
    ) -> None:
        """Publish without blocking the actor event loop."""
        # The current stream is thread-local; set it in this worker so TorchStore
        # copies wait on the optimizer step rather than on later default-stream
        # work. Synchronize because RDMA transports read outside stream order.
        stream = self._push_model_state_dict_stream
        with stream if stream is not None else nullcontext():
            if stream is not None:
                stream.synchronize()
            asyncio.run(
                ts.put_state_dict(
                    model_state_dict,
                    "model_state_dict",
                    direct_rdma=False,
                    transfer_dtype=self._transfer_dtype,
                    # Buffers and `preserve_dtype_params` keep their dtype when
                    # weights are cast.
                    preserve_dtype_keys=preserve_dtype_keys,
                )
            )

    def register_model_state_dict_source(
        self,
        config: ModelStateDictTransport.Config,
        *,
        generator_rank_layouts: list[dict[str, TensorShard]],
    ) -> TrainerSource:
        """Allocate and register the staging buffer generators read pushes from.

        Args:
            config: The transport config.
            generator_rank_layouts: The layout of each rank of a generator, in
                rank order.
        """
        self._model_state_dict_transport = config.build()
        model_state_dict = self._trainable_model_state_dict()
        return self._model_state_dict_transport.register_trainer_source(
            model_state_dict,
            generator_rank_layouts=generator_rank_layouts,
            transfer_dtype=self._transfer_dtype,
            preserve_dtype_keys=self._preserve_dtype_keys(model_state_dict),
        )

    def _trainable_model_state_dict(self) -> dict[str, torch.Tensor]:
        """Merge the state dicts of this rank's model parts, leaving out the parameters
        that do not train.

        Under PP each rank holds only its own stages, so every stage publishes
        a partial state dict.
        """
        frozen = frozenset(
            canonical_fqn(name)
            for model_part in self.engine.model_parts
            for name, param in model_part.named_parameters(remove_duplicate=False)
            if not param.requires_grad
        )
        return {
            name: tensor
            for model_part in self.engine.model_parts
            for name, tensor in model_part.state_dict().items()
            if canonical_fqn(name) not in frozen
        }

    def _preserve_dtype_keys(
        self, model_state_dict: dict[str, torch.Tensor]
    ) -> frozenset[str]:
        """Return the `model_state_dict` keys sent in their own dtype: this rank's
        buffers and `preserve_dtype_params`.

        Non-persistent buffers (e.g. RoPE caches) are not in the state dict.
        """
        return frozenset(
            canonical_fqn(name)
            for model_part in self.engine.model_parts
            for name, _ in (
                *model_part.named_buffers(),
                *model_part.named_preserve_dtype_params(),
            )
        ).intersection(model_state_dict)

    async def initialize_torchstore_client(self) -> None:
        """Initialize this process as a TorchStore routing publisher."""
        await ts.client(role=RankRole.PUBLISHER)
