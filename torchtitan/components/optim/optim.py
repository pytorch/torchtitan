# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from torchtitan.config import Configurable
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.accelerator_graph import (
    accelerator_graphs_supported,
    NUM_ACCELERATOR_GRAPH_WARMUP_STEPS,
    wrap_with_accelerator_graph,
)
from torchtitan.tools.utils import device_module, device_type

from .ema import EMA
from .lr_scheduler import LRSchedulersContainer
from .optimizer import Adam, AdamW, OptimizersContainer
from .update_overlap import UpdateOverlap


logger = logging.getLogger(__name__)


class GradientClipper(Configurable):
    """Default optimizer-owned gradient clipping implementation."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def clip_grad_norm_(
        self,
        parameters: list[nn.Parameter],
        max_norm: float | int,
        *,
        parallelism_context: ParallelismContext,
    ) -> torch.Tensor:
        """Clip gradients with ``parallelism_context.storage_sharding``, which
        knows how the parameters are sharded.

        Use ``foreach=True``.
        Return the pre-clip global L2 norm as a local zero-dimensional tensor
        with an equivalent value on every rank. Preserve non-finite values and
        do not reuse the returned norm as the clip coefficient or scratch.
        """
        from torchtitan.distributed.fsdp import resolve_sparse_fsdp_mesh

        # The mesh the routed experts were sharded over, as Decoder._apply_fsdp
        # resolves it for apply_to_decoder.
        edp_mesh, _ = resolve_sparse_fsdp_mesh(parallelism_context)
        return parallelism_context.storage_sharding.clip_grad_norm_(
            parameters,
            max_norm,
            foreach=True,
            edp_mesh=edp_mesh,
            pp_mesh=parallelism_context.get_optional_mesh("pp"),
        )


class Optim(Configurable):
    """Own the parameter update and its eager state."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        optimizer: OptimizersContainer.Config = field(
            default_factory=OptimizersContainer.Config
        )
        lr_scheduler: LRSchedulersContainer.Config = field(
            default_factory=LRSchedulersContainer.Config
        )
        ema: EMA.Config | None = None
        """Optional online EMA of model weights."""
        max_norm: float | int = 1.0
        """Maximum norm used for gradient clipping."""
        gradient_clipper: GradientClipper.Config = field(
            default_factory=GradientClipper.Config
        )
        """Optimizer-owned gradient clipping implementation."""
        enable_accelerator_graph: bool = False
        """Capture gradient clipping and optimizer updates in one accelerator graph."""
        overlap_update_with_forward: bool = False
        """Run the Adam/AdamW update on a side stream, so it overlaps the next
        step's first forward; each unit's forward waits for the updates it
        reads. Parameters and optimizer state stay bitwise identical. Worth it
        when the update is slow, e.g. with CPU-offloaded moments; see
        ``CPU_OFFLOADED_MOMENTS.md``."""

        def __post_init__(self) -> None:
            if self.max_norm < 0:
                raise ValueError("max_norm must be greater than or equal to 0.")
            if self.overlap_update_with_forward and self.enable_accelerator_graph:
                raise ValueError(
                    "overlap_update_with_forward does not support "
                    "enable_accelerator_graph."
                )
            if self.overlap_update_with_forward and self.ema is not None:
                # EMA reads the parameters right after the update is issued.
                raise ValueError("overlap_update_with_forward does not support ema.")
            if self.overlap_update_with_forward and not all(
                isinstance(optimizer, (Adam.Config, AdamW.Config))
                for optimizer in self.optimizer.optimizers
            ):
                # The update steps one unit's parameters at a time. DistMuon,
                # for one, steps all of its parameters on every call.
                raise ValueError(
                    "overlap_update_with_forward supports only Adam and AdamW."
                )

    optimizers: OptimizersContainer
    lr_schedulers: LRSchedulersContainer
    ema: EMA | None
    gradient_clipper: GradientClipper

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        parallelism_context: ParallelismContext,
        training_steps: int,
        pp_has_last_stage: bool,
        persistent_gradients: bool,
        cuda_graph_annotation_config: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.parallelism_context = parallelism_context
        self.pp_has_last_stage = pp_has_last_stage
        self.parameters = [
            parameter
            for model_part in model_parts
            for parameter in model_part.parameters()
        ]
        self._is_first_step_call = True
        enable_accelerator_graph = (
            config.enable_accelerator_graph
            and accelerator_graphs_supported()
            and all(
                parameter.device.type == device_type for parameter in self.parameters
            )
        )
        if config.enable_accelerator_graph and not enable_accelerator_graph:
            logger.warning(
                "Optim graph capture is disabled because the runtime or model "
                "parameter device does not support graph capture."
            )
        self.optimizers = config.optimizer.build(
            model_parts=model_parts,
            parallelism_context=parallelism_context,
            enable_accelerator_graph=enable_accelerator_graph,
        )
        self.lr_schedulers = config.lr_scheduler.build(
            optimizers=self.optimizers,
            training_steps=training_steps,
        )
        self.ema = (
            config.ema.build(model_parts=model_parts)
            if config.ema is not None
            else None
        )
        self.gradient_clipper = config.gradient_clipper.build()
        if config.overlap_update_with_forward:
            # TrainingEngine.Config rejects pipeline parallelism.
            assert len(model_parts) == 1
            # persistent_gradients: gradients persist across steps and are zeroed
            # in place (accelerator graphs per microbatch group), so the engine
            # calls zero_grad(set_to_none=False).
            self.optimizers.update_overlap = UpdateOverlap(
                model_parts[0],
                self.optimizers.optimizers,
                persistent_gradients=persistent_gradients,
            )

        self._run_update = self._update
        if enable_accelerator_graph:
            self._run_update = wrap_with_accelerator_graph(
                self._update,
                num_warmup_iterations=NUM_ACCELERATOR_GRAPH_WARMUP_STEPS,
                name="optimizer",
                annotation_config=cuda_graph_annotation_config,
            )

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        """Clear gradients owned by the optimizers."""
        self.optimizers.zero_grad(set_to_none=set_to_none)

    def step(self, loss: torch.Tensor, *, current_step: int) -> torch.Tensor:
        """Validate loss and gradients, update parameters, then advance eager state."""
        # TODO(https://github.com/intel/torch-xpu-ops/issues/6125): skip on XPU
        # until XCCL lets the driver reclaim memory that empty_cache() releases
        # after XCCL collectives. Today that memory stays allocated, and later
        # steps run out of device memory.
        if self._is_first_step_call and device_type != "xpu":
            # Finish GPU work before freeing cached memory for NCCL buffers.
            # https://github.com/pytorch/torchtitan/issues/5019
            # The sync is skipped while a lazily initialized device (CUDA)
            # is untouched, so a model on CPU never creates a device context.
            # torch.mps has no is_initialized(): MPS is not lazily initialized.
            if torch.accelerator.is_available() and (
                not hasattr(device_module, "is_initialized")
                or device_module.is_initialized()
            ):
                device_module.synchronize()
            device_module.empty_cache()
        self._is_first_step_call = False
        grad_norm = self._run_update(loss)
        self.lr_schedulers.step()
        if self.ema is not None:
            self.ema.step(current_step)
        return grad_norm

    def _update(self, loss: torch.Tensor) -> torch.Tensor:
        """Clip gradients, check loss and gradient norm, then update parameters."""
        grad_norm = self.gradient_clipper.clip_grad_norm_(
            self.parameters,
            self.config.max_norm,
            parallelism_context=self.parallelism_context,
        )
        loss_is_finite = torch.isfinite(loss).all().to(torch.int32)
        if not self.parallelism_context.pp_enabled or self.pp_has_last_stage:
            loss_mesh = self.parallelism_context.get_optional_mesh("loss")
            if loss_mesh is not None:
                torch.distributed.all_reduce(
                    loss_is_finite,
                    op=torch.distributed.ReduceOp.MIN,
                    group=loss_mesh.get_group(),
                )
        pp_mesh = self.parallelism_context.get_optional_mesh("pp")
        if pp_mesh is not None:
            torch.distributed.all_reduce(
                loss_is_finite,
                op=torch.distributed.ReduceOp.MIN,
                group=pp_mesh.get_group(),
            )
        step_is_finite = loss_is_finite.logical_and(torch.isfinite(grad_norm).all())
        torch._assert_async(
            step_is_finite,
            "Loss or gradient norm is not finite. Stopping before the update.",
        )
        self.optimizers.step()
        return grad_norm
