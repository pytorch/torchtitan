# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, cast, Literal

from torch import Tensor
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torchtitan.config import Configurable

from .optimizer import OptimizersContainer

logger = logging.getLogger(__name__)


__all__ = [
    "LRSchedulersContainer",
]


class _HostLRScheduler(LRScheduler):
    """Expose the latest learning rates as host floats."""

    host_lrs: list[float]

    def get_lr(self) -> list[float | Tensor]:
        # Capturable optimizers keep initial_lr on the host, so scheduler
        # calculations do not read the device lr tensor.
        lrs = super().get_lr()
        self.host_lrs = cast(list[float], list(lrs))
        return lrs

    def get_last_host_lrs(self) -> list[float]:
        return list(self.host_lrs)


class _HostLambdaLR(_HostLRScheduler, LambdaLR):
    pass


class LRSchedulersContainer(Stateful, Configurable):
    """Container for multiple learning rate schedulers.

    This class is used to wrap multiple LRSchedulers into a single object that can be
    used to reduce the complexity of the training loop. This mimics the behavior of
    ``torch.optim.lr_scheduler.LRScheduler``. The design concept is the same as
    ``OptimizersContainer``. This class currently only supports ``LambdaLR``.

    **Note**
    Users who want to customize the lr_scheduler behavior can inherit from this class and
    extend the functionality as needed. The following methods must follow the same
    signature as ``torch.optim.lr_scheduler.LRScheduler`` class: ``step()``, ``state_dict()``,
    ``load_state_dict()``.

    **Checkpoint behavior**
    All schedulers share the same lambda and step together. On save, only
    ``last_epoch`` is saved. On load, ``last_epoch`` is restored and each
    scheduler recomputes its lr from its own optimizer's ``base_lrs`` (taken
    from the current config) and writes it into the param groups. This
    handles mixed optimizers (different base lrs) and resharding (different
    number of schedulers between save and load).

    Args:
        config (Config): Warmup, decay, and schedule horizon settings.
        optimizers (OptimizersContainer): The corresponding optimizers for the lr_schedulers.
        training_steps (int): Training horizon used when config.total_steps is unset.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        warmup_steps: int = 200
        """
        Steps for lr scheduler warmup, normally 1/5 of training.steps.
        """

        warmup_start_factor: float | None = None
        """
        LR multiplier of the first warmup step, following Megatron's
        ``lr_warmup_init`` convention: step ``s`` of warmup uses
        ``warmup_start_factor + (1 - warmup_start_factor) * s / warmup_steps``
        and the peak is reached on the first step after warmup. ``None`` keeps
        TorchTitan's ``(s + 1) / warmup_steps``, which reaches the peak on the
        last warmup step; no factor reproduces it, since the peak lands one step
        later. With ``0.0`` the first optimizer step changes no
        parameters, weight decay included, but still advances the AdamW moments
        and bias-correction step count.
        """

        total_steps: int | None = None
        """
        Total steps for LR schedule calculation. If None, defaults to training.steps.
        This allows decoupling the LR schedule from the actual training steps,
        which is useful for debugging with fewer steps while maintaining the same LR curve,
        or for early stopping scenarios. If smaller than training.steps, the LR is held
        at its final value for the remaining steps.
        """

        decay_ratio: float | None = None
        """
        Controls the proportion of the training steps allocated to the learning rate decay phase.
        If `None`, the learning rate will begin decaying immediately after the warmup period.
        Otherwise, the learning rate will remain stable after the warmup period and
        only start decaying during the last `decay_ratio` portion of the total training steps.
        This is known as the Warmup-Stable-Decay (WSD) schedule, as described in https://arxiv.org/abs/2404.06395.
        """

        decay_type: Literal["linear", "sqrt", "cosine"] = "linear"
        """
        Learning rate decay type to use during training:
        - 'linear': linearly decays learning rate from initial to final value
        - 'sqrt': decays learning rate following a 1 minus square root curve
        - 'cosine': smoothly decays learning rate following a cosine curve
        """

        min_lr_factor: float = 0.0
        """
        Min lr ratio for lr scheduler.
        If provided, the range of decay factor is scaled from 1 to `min_lr_factor`
        to ensure the learning rate does not drop below `optimizer.lr * lr_scheduler.min_lr_factor`.
        """

        def __post_init__(self) -> None:
            if self.warmup_steps < 0:
                raise ValueError(
                    "lr_scheduler.warmup_steps must be non-negative, "
                    f"got {self.warmup_steps}"
                )
            if self.warmup_start_factor is not None:
                if not 0.0 <= self.warmup_start_factor <= 1.0:
                    raise ValueError(
                        "lr_scheduler.warmup_start_factor must be in [0, 1], "
                        f"got {self.warmup_start_factor}"
                    )
                if self.warmup_steps == 0:
                    raise ValueError(
                        "lr_scheduler.warmup_start_factor requires positive warmup_steps"
                    )
            if self.total_steps is not None and self.total_steps < 1:
                raise ValueError(
                    f"lr_scheduler.total_steps must be positive, got {self.total_steps}"
                )
            if self.decay_ratio is not None and not 0.0 <= self.decay_ratio <= 1.0:
                raise ValueError(
                    f"lr_scheduler.decay_ratio must be in [0, 1], got {self.decay_ratio}"
                )
            if not 0.0 <= self.min_lr_factor <= 1.0:
                raise ValueError(
                    "lr_scheduler.min_lr_factor must be in [0, 1], "
                    f"got {self.min_lr_factor}"
                )

    schedulers: list[_HostLRScheduler]

    def __init__(
        self,
        config: Config,
        *,
        optimizers: OptimizersContainer,
        training_steps: int,
    ) -> None:
        # Use total_steps from config if set, otherwise fall back to training_steps
        total_steps = (
            config.total_steps if config.total_steps is not None else training_steps
        )

        if total_steps < training_steps:
            logger.warning(
                f"lr_scheduler.total_steps ({total_steps}) < training.steps "
                f"({training_steps}); the LR is held at its final value for the "
                f"last {training_steps - total_steps} steps."
            )

        warmup_steps = int(config.warmup_steps)

        if warmup_steps > total_steps:
            logger.warning(
                f"Warmup steps ({warmup_steps}) exceed total steps ({total_steps}). "
                f"Adjusting warmup steps to {total_steps}."
            )
            warmup_steps = total_steps

        if config.decay_ratio is not None:
            decay_steps = round(total_steps * config.decay_ratio)
            if warmup_steps + decay_steps > total_steps:
                logger.warning(
                    f"Warmup ({warmup_steps}) + decay ({decay_steps}) steps exceed "
                    f"total steps ({total_steps}). "
                    f"Adjusting decay steps to {total_steps - warmup_steps}."
                )
                decay_steps = total_steps - warmup_steps
        else:
            decay_steps = total_steps - warmup_steps
        # Add a virtual last step to prevent the learning rate from dropping to 0
        stable_steps = total_steps + 1 - warmup_steps - decay_steps
        lr_decay_type = config.decay_type
        min_lr_factor = config.min_lr_factor
        warmup_start_factor = config.warmup_start_factor

        def linear_warmup_stable_decay(
            current_step: int,
            warmup_steps: int,
            stable_steps: int,
            decay_steps: int,
            lr_decay_type: str,
            min_lr_factor: float,
        ):
            """
            Computes linear warmup followed by stable learning rate for a while,
            then some type of decay.

            Per LambdaLR requirement, this is accomplished by returning
            a multiplicative factor `curr_adjustment` ranging from 1 to 0
            to adjust the learning rate to create the desired schedule.

            We offer three types of learning rate decay schedules:
            1. `linear`: decays linearly from 1 to 0 over the decay period.
            2. `sqrt`: decays as 1 minus the square root of the decay progress.
            3. `cosine`: follows a cosine curve, decaying according to the values of the half-period of the cosine function.

            If `min_lr_factor` is specified, the decay range is scaled from 1 to `min_lr_factor`
            to ensure the learning rate does not drop below this minimum value.
            """
            warmup_stable_steps = warmup_steps + stable_steps
            # Hold the final LR when training.steps exceeds lr_scheduler.total_steps.
            current_step = min(current_step, warmup_stable_steps + decay_steps - 1)
            if current_step < warmup_steps:
                # linear warmup
                assert (
                    warmup_steps != 0
                ), "warmup_steps must not be zero to reach this branch"
                if warmup_start_factor is None:
                    # 0-indexed step, hence + 1 adjustments
                    curr_adjustment = float((current_step + 1) / warmup_steps)
                else:
                    curr_adjustment = (
                        warmup_start_factor
                        + (1.0 - warmup_start_factor) * current_step / warmup_steps
                    )
            elif current_step < warmup_stable_steps:
                curr_adjustment = 1.0
            else:
                # 0-indexed step, hence + 1 adjustments
                current_step += 1
                assert (
                    decay_steps != 0
                ), "decay_steps must not be zero to reach this branch"
                progress = float(current_step - warmup_stable_steps) / decay_steps

                if lr_decay_type == "linear":
                    curr_adjustment = 1 - progress
                elif lr_decay_type == "sqrt":
                    curr_adjustment = 1 - math.sqrt(progress)
                elif lr_decay_type == "cosine":
                    curr_adjustment = 0.5 * (1.0 + math.cos(math.pi * progress))
                else:
                    raise ValueError(f"Unknown lr_decay_type: {lr_decay_type}")
                curr_adjustment = min_lr_factor + (1 - min_lr_factor) * curr_adjustment
            return curr_adjustment

        lr_lambda = functools.partial(
            linear_warmup_stable_decay,
            warmup_steps=warmup_steps,
            stable_steps=stable_steps,
            decay_steps=decay_steps,
            lr_decay_type=lr_decay_type,
            min_lr_factor=min_lr_factor,
        )
        assert (
            len(optimizers) > 0
        ), "Must have at least one optimizer to create LRScheduler"
        self.schedulers = [
            _HostLambdaLR(optimizer, lr_lambda) for optimizer in optimizers
        ]

    def __iter__(self) -> Iterator[LRScheduler]:
        return iter(self.schedulers)

    def __len__(self) -> int:
        return len(self.schedulers)

    def get_host_lrs_per_scheduler(self) -> list[list[float]]:
        """Return host learning rates for each scheduler."""
        return [scheduler.get_last_host_lrs() for scheduler in self.schedulers]

    def get_metrics(self) -> dict[str, float]:
        """Return learning rates keyed by optimizer (and param-group index)."""
        metrics = {}
        optimizer_counts = Counter(
            type(scheduler.optimizer).__name__ for scheduler in self.schedulers
        )
        optimizer_indices: defaultdict[str, int] = defaultdict(int)
        for scheduler in self.schedulers:
            opt_name = type(scheduler.optimizer).__name__
            optimizer_index = optimizer_indices[opt_name]
            optimizer_indices[opt_name] += 1
            last_lrs = scheduler.get_last_host_lrs()
            for i, lr_val in enumerate(last_lrs):
                if optimizer_counts[opt_name] > 1:
                    key = f"lr/{opt_name}/{optimizer_index}"
                    if len(last_lrs) > 1:
                        key = f"{key}/{i}"
                else:
                    key = (
                        f"lr/{opt_name}" if len(last_lrs) == 1 else f"lr/{opt_name}/{i}"
                    )
                metrics[key] = lr_val
        return metrics

    def step(self) -> None:
        for scheduler in self.schedulers:
            scheduler.step()

    def state_dict(self) -> dict[str, Any]:
        # Only last_epoch is needed — each scheduler recomputes its lr from
        # its own optimizer's base_lrs on load. Per-scheduler state (base_lrs,
        # _last_lr) is not saved because it's reconstructed from the optimizer
        # config at construction time.
        return {"last_epoch": self.schedulers[0].last_epoch}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # Only restore last_epoch. Each scheduler recomputes _last_lr from its
        # own optimizer's base_lrs and the shared lambda. This is correct for
        # mixed optimizers (different base_lrs) and resharding (different number
        # of schedulers between save and load).
        #
        # NOTE: torchtitan's LR schedules are stateless functions
        # of (last_epoch, base_lr) — LambdaLR with a pure lambda. If a stateful
        # scheduler (e.g. ReduceLROnPlateau) is added, this method must be updated
        # to restore additional state.
        #
        # The optimizer steps before the scheduler, so write the lr now or the
        # first resumed step uses a stale one.
        last_epoch = state_dict["last_epoch"]
        for scheduler in self.schedulers:
            scheduler.last_epoch = last_epoch
            scheduler._step_count = last_epoch + 1
            scheduler._last_lr = scheduler.get_lr()
            for param_group, lr in zip(
                scheduler.optimizer.param_groups, scheduler._last_lr
            ):
                if isinstance(param_group["lr"], Tensor):
                    param_group["lr"].fill_(lr)
                else:
                    param_group["lr"] = lr
