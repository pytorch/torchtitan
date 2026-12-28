# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Optimizer step traced into the SPMD joint train-step graph."""

from typing import Any

import torch
from torch.fx.traceback import annotate

from torchtitan.components.optim import Optim
from torchtitan.components.optim.utils import init_optim_state
from torchtitan.experiments.graph_trainer.common_utils import OPTIMIZER_STEP_META


def make_optimizer_capturable(optimizer: torch.optim.Optimizer) -> None:
    """Keep ``step`` and ``lr`` as device tensors so the traced step reads them.

    Must run after the LR schedulers are built: they have already stored the
    host ``initial_lr`` that ``_HostLRScheduler`` reads. The scheduler then
    updates the tensor ``lr`` in place, and checkpoints save it as a float.
    """
    if any("capturable" not in group for group in optimizer.param_groups):
        raise ValueError(
            f"compile.trace_optimizer_step requires capturable optimizers; "
            f"{type(optimizer).__name__} does not support capturable=True."
        )
    # TODO: Reject capturable single-tensor Adam here as OptimizersContainer
    # does for optimizer graphs: at a zero tensor LR it writes NaN wherever the
    # second moment is zero.
    for group in optimizer.param_groups:
        group["capturable"] = True
        group["lr"] = torch.tensor(
            group["lr"], dtype=torch.float32, device=group["params"][0].device
        )

    def save_host_lr(
        _optimizer: torch.optim.Optimizer, state_dict: dict[str, Any]
    ) -> dict[str, Any]:
        for group in state_dict["param_groups"]:
            if isinstance(group["lr"], torch.Tensor):
                group["lr"] = float(group["lr"])
        return state_dict

    optimizer.register_state_dict_post_hook(save_host_lr)


class TracedOptimizerStep:
    """Trace ``Optim``'s update into the GraphTrainer train-step graph.

    ``Optim._update`` clips gradients, checks that the loss and gradient norm
    are finite, and calls ``optimizer.step()``, so all three are traced.

    ``minimal_fx_tracer`` swaps the traced parameters and state into every
    optimizer, so ``Optim._update`` traces into graph ops on those inputs.
    ``Optim.parameters`` still holds the live parameters, so it points at the
    traced ones while the update is traced.

    The finite check is a ``torch._assert_async``, which GraphTrainer's
    dead-code elimination removes by default. The update's ops are annotated
    with ``OPTIMIZER_STEP_META`` so that pass keeps it, and a non-finite step
    still stops training before the parameters change.

    The learning rate scheduler and EMA stay eager in ``Optim.step``.
    Capturable optimizers keep ``lr`` as a device tensor that the scheduler
    updates in place, so the graph reads the current value on every replay.

    The graph returns the pre-clip gradient norm. The bound executor records
    it with :meth:`record_grad_norm`, and ``Optim.step`` returns it through
    :meth:`recorded_grad_norm` in place of its eager update.
    """

    def __init__(self, optim: Optim) -> None:
        hooked = [
            type(optimizer).__name__
            for optimizer in (optim.optimizers, *optim.optimizers)
            if optimizer._optimizer_step_pre_hooks
            or optimizer._optimizer_step_post_hooks
        ]
        if hooked:
            raise ValueError(
                "Tracing the optimizer step does not support optimizer step "
                f"hooks (registered on: {hooked}), e.g. MoE "
                "load balancing, qk_clip, or bf16 moments."
            )
        self.optim = optim
        self._grad_norm: torch.Tensor | None = None

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return list(self.optim.optimizers)

    def initialize_state(self) -> None:
        """Materialize optimizer state, which the tracer requires to exist."""
        for optimizer in self.optimizers:
            init_optim_state(optimizer)

    def __call__(
        self,
        loss: torch.Tensor,
        parameters: list[torch.Tensor],
    ) -> torch.Tensor:
        live_parameters = self.optim.parameters
        self.optim.parameters = parameters
        try:
            with annotate({OPTIMIZER_STEP_META: True}):
                return self.optim._update(loss)
        finally:
            self.optim.parameters = live_parameters

    def record_grad_norm(self, grad_norm: torch.Tensor) -> None:
        self._grad_norm = grad_norm

    def recorded_grad_norm(self, loss: torch.Tensor) -> torch.Tensor:
        """Return the gradient norm of the update the graph applied."""
        assert self._grad_norm is not None
        return self._grad_norm
