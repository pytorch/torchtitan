# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import torch
import torch.nn as nn

from torchtitan.components.optim import Adam, AdamW, Optim, OptimizersContainer
from torchtitan.components.optim.utils import (
    get_flat_optim_state_dict,
    init_optim_state,
)
from torchtitan.tools.utils import device_module, device_type

if TYPE_CHECKING:
    from torchtitan.distributed.parallelism_context import ParallelismContext
    from torchtitan.experiments.torchft.manager import TorchFTManager

__all__ = ["TorchFTOptim", "TorchFTOptimizersContainer"]

logger = logging.getLogger(__name__)


class TorchFTOptimizersContainer(OptimizersContainer):
    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        def __post_init__(self) -> None:
            if any(
                isinstance(optimizer, (Adam.Config, AdamW.Config))
                and optimizer.moment_cpu_offload_fraction > 0
                for optimizer in self.optimizers
            ):
                raise ValueError(
                    "TorchFT does not support CPU-offloaded Adam moments. Replica "
                    "recovery would replace them with device tensors."
                )

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        parallelism_context: "ParallelismContext | None" = None,
        enable_accelerator_graph: bool = False,
    ) -> None:
        super().__init__(
            config,
            model_parts=model_parts,
            parallelism_context=parallelism_context,
            enable_accelerator_graph=enable_accelerator_graph,
        )

        # Force to initialize the optimizer state so that `optim.step()`
        # won't be called by state_dict() and load_state_dict().
        for optim in self.optimizers:
            init_optim_state(optim)
        self.cache_state_dict: dict[str, Any] = {}
        self._quorum_manager = None
        self._pre_quorum_hooks: list[Callable[[], None]] = []
        # What the last step's should_commit() returned. It is the same on every
        # rank of a replica group, unlike the Manager's step after a recovery
        # that worked on some ranks only.
        self.step_committed = True
        # The learning rate of the first optimizer's first param group in the
        # last committed step, read right before the optimizer stepped, after
        # any recovery in should_commit() or start_quorum().
        self.step_lr: float | None = None

    def configure_fault_tolerance(self, ft_manager: "TorchFTManager") -> None:
        """Configure quorum handling after the optimizer is built."""
        # Semi-sync algorithms manage quorum in their own synchronization hooks.
        self._quorum_manager = (
            ft_manager.manager if ft_manager.use_async_quorum else None
        )

    def register_pre_quorum_hook(self, hook: Callable[[], None]) -> None:
        """Run ``hook`` in :meth:`zero_grad` right before it starts the quorum.

        The hook runs on the training thread while no forward or backward is
        running, and the optimizer doesn't update the parameters until this
        step commits, so the hook can capture the state the quorum sends to a
        recovering replica.
        """
        # Semi-sync training starts the quorum itself, so the hook would never
        # run.
        assert self._quorum_manager is not None, (
            "pre-quorum hooks need zero_grad() to start the quorum; call "
            "configure_fault_tolerance() first, without semi-sync training"
        )
        self._pre_quorum_hooks.append(hook)

    def init_cache_state_dict(self) -> None:
        self.cache_state_dict = super().state_dict()

    def state_dict(self) -> dict[str, Any]:
        return self.cache_state_dict

    def _refresh_cached_state_dict(self) -> None:
        if not self.cache_state_dict:
            return

        # Refresh scalar metadata while preserving the cache and tensor references.
        for optimizer in self.optimizers:
            self.cache_state_dict.update(get_flat_optim_state_dict(optimizer))

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # We have to invalidate the `cache_state_dict` because optimizer uses
        # assign instead of copy when doing `load_state_dict()`. Without
        # invalidating the `cache_state_dict`, there will be memory leakage.
        self.cache_state_dict = {}
        super().load_state_dict(state_dict)
        self.init_cache_state_dict()

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        assert closure is None, "OptimizersContainer does not support closures"
        if self._quorum_manager is not None:
            # should_commit() votes, so it is called once per step.
            self.step_committed = self._quorum_manager.should_commit()
        if not self.step_committed:
            return None
        self.step_lr = self.optimizers[0].param_groups[0]["lr"]
        # Call inner optimizers directly to avoid re-entering container hooks.
        for optimizer in self.optimizers:
            optimizer.step()
        return None

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._quorum_manager is not None:
            for hook in self._pre_quorum_hooks:
                hook()
            self._quorum_manager.start_quorum()
        super().zero_grad(set_to_none=set_to_none)


class TorchFTOptim(Optim):
    """Vote out non-finite steps instead of asserting."""

    # A divergence that persists across retries is not a communication fault.
    MAX_CONSECUTIVE_NON_FINITE_STEPS = 10

    @dataclass(kw_only=True, slots=True)
    class Config(Optim.Config):
        optimizer: OptimizersContainer.Config = field(
            default_factory=TorchFTOptimizersContainer.Config
        )

    def __init__(self, config: Config, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._quorum_manager = None
        self._consecutive_non_finite_steps = 0

    def configure_fault_tolerance(self, ft_manager: "TorchFTManager") -> None:
        """Configure quorum handling after the optimizer is built."""
        # Semi-sync algorithms manage quorum in their own synchronization hooks.
        self._quorum_manager = (
            ft_manager.manager if ft_manager.use_async_quorum else None
        )

    def step(
        self, loss: torch.Tensor, *, current_step: int | Callable[[], int]
    ) -> torch.Tensor:
        """Optim.step, except that a step TorchFT votes out leaves the LR
        schedule and the EMA as they are, for its retry.

        ``current_step`` may be a callable so the caller can read the step
        after a recovery in ``should_commit()`` replaces the train state.
        """
        if self._quorum_manager is None:
            step = current_step() if callable(current_step) else current_step
            return super().step(loss, current_step=step)
        # Matches Optim.step's first-step block.
        # TODO(https://github.com/intel/torch-xpu-ops/issues/6125): skip on XPU
        # until XCCL lets the driver reclaim memory that empty_cache() releases
        # after XCCL collectives.
        if self._is_first_step_call and device_type != "xpu":
            if torch.accelerator.is_available() and (
                not hasattr(device_module, "is_initialized")
                or device_module.is_initialized()
            ):
                device_module.synchronize()
            device_module.empty_cache()
        self._is_first_step_call = False
        grad_norm = self._run_update(loss)
        # A voted-out step runs again: its LR epoch, the param groups' LRs and
        # the EMA stay as they are, or as a recovery in should_commit() or
        # start_quorum() loaded them.
        if self.optimizers.step_committed:
            self.lr_schedulers.step()
            if self.ema is not None:
                step = current_step() if callable(current_step) else current_step
                self.ema.step(step)
        return grad_norm

    def _update(self, loss: torch.Tensor) -> torch.Tensor:
        if self._quorum_manager is None:
            return super()._update(loss)
        # Matches Optim._update except for the finite check.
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
        # Gradients are garbage after a swallowed communication error. Vote the
        # step out so the replica heals instead of killing its CUDA context.
        if step_is_finite.item():
            self._consecutive_non_finite_steps = 0
        else:
            self._consecutive_non_finite_steps += 1
            if (
                self._consecutive_non_finite_steps
                > self.MAX_CONSECUTIVE_NON_FINITE_STEPS
            ):
                raise RuntimeError(
                    "Loss or gradient norm is not finite for "
                    f"{self._consecutive_non_finite_steps} consecutive steps."
                )
            logger.warning(
                "Loss or gradient norm is not finite; skipping step "
                f"({self._consecutive_non_finite_steps} consecutive)."
            )
            self._quorum_manager.report_error(
                RuntimeError("Loss or gradient norm is not finite.")
            )
        # should_commit() in the container step returns False after report_error.
        self.optimizers.step()
        return grad_norm
