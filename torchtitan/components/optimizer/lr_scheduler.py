# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
import logging
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import tyro
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torchtitan.config import Configurable

from .optimizer import OptimizersContainer

logger = logging.getLogger(__name__)


__all__ = [
    "LRSchedulersContainer",
    "PowerLRSchedulersContainer",
]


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
    scheduler recomputes its lr from its own optimizer's ``base_lrs``. This
    handles mixed optimizers (different base lrs) and resharding (different
    number of schedulers between save and load).

    Args:
        optimizers (OptimizersContainer): The corresponding optimizers for the lr_schedulers.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        warmup_steps: int = 200
        """
        Steps for lr scheduler warmup, normally 1/5 of --training.steps
        """

        total_steps: int | None = None
        """
        Total steps for LR schedule calculation. If None, defaults to training.steps.
        This allows decoupling the LR schedule from the actual training steps,
        which is useful for debugging with fewer steps while maintaining the same LR curve,
        or for early stopping scenarios.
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

        # pyrefly: ignore [bad-override]
        def build(self, *, optimizers, training_steps):
            """Build a LRSchedulersContainer from this config.

            Args:
                optimizers: The corresponding OptimizersContainer.
                training_steps: The total number of training steps.

            Returns:
                A LRSchedulersContainer for the given optimizers.
            """
            # Use total_steps from config if set, otherwise fall back to training_steps
            total_steps = (
                self.total_steps if self.total_steps is not None else training_steps
            )

            warmup_steps = int(self.warmup_steps)

            if warmup_steps > total_steps:
                logger.warning(
                    f"Warmup steps ({warmup_steps}) exceed total steps ({total_steps}). "
                    f"Adjusting warmup steps to {total_steps}."
                )
                warmup_steps = total_steps

            if self.decay_ratio is not None:
                decay_steps = round(total_steps * self.decay_ratio)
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
            lr_decay_type = self.decay_type
            min_lr_factor = self.min_lr_factor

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
                if current_step < warmup_steps:
                    # linear warmup
                    # 0-indexed step, hence + 1 adjustments
                    current_step += 1
                    assert (
                        warmup_steps != 0
                    ), "warmup_steps must not be zero to reach this branch"
                    curr_adjustment = float(current_step / warmup_steps)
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
                    curr_adjustment = (
                        min_lr_factor + (1 - min_lr_factor) * curr_adjustment
                    )
                return curr_adjustment

            lr_lambda = functools.partial(
                linear_warmup_stable_decay,
                warmup_steps=warmup_steps,
                stable_steps=stable_steps,
                decay_steps=decay_steps,
                lr_decay_type=lr_decay_type,
                min_lr_factor=min_lr_factor,
            )
            return LRSchedulersContainer(optimizers, lr_lambda)

    schedulers: list[LRScheduler]

    def __init__(self, optimizers: OptimizersContainer, lr_lambda: Callable) -> None:
        assert (
            len(optimizers) > 0
        ), "Must have at least one optimizer to create LRScheduler"

        self.schedulers = [LambdaLR(optimizer, lr_lambda) for optimizer in optimizers]

    def __iter__(self) -> Iterator[LRScheduler]:
        return iter(self.schedulers)

    def __len__(self) -> int:
        return len(self.schedulers)

    def get_metrics(self) -> dict[str, float]:
        """Return learning rates keyed by optimizer (and param-group index)."""
        metrics = {}
        for scheduler in self.schedulers:
            opt_name = type(scheduler.optimizer).__name__
            last_lrs = scheduler.get_last_lr()
            for i, lr_val in enumerate(last_lrs):
                key = f"lr/{opt_name}" if len(last_lrs) == 1 else f"lr/{opt_name}/{i}"
                metrics[key] = float(lr_val)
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
        last_epoch = state_dict["last_epoch"]
        for scheduler in self.schedulers:
            scheduler.last_epoch = last_epoch
            scheduler._step_count = last_epoch + 1
            scheduler._last_lr = scheduler.get_lr()


def _power_with_exponential_decay(
    current_step: int,
    *,
    warmup_steps: int,
    decay_start_step: int | None,
    total_steps: int,
    power_scale_over_lr: float,
    power_exponent: float,
    tokens_per_step: int,
    min_lr_factor: float,
) -> float:
    """LR factor of lm-engine's ``power`` schedule, with an optional final
    exponential decay (lm-engine's ``exponential`` schedule).

    ``power(n) = min(1, power_scale / lr * (n * tokens_per_step) ** power_exponent)``,
    i.e. the LR is ``min(lr, a * tokens_seen ** b)``. Warmup is linear up to
    ``power(warmup_steps)``. The decay goes from ``power(decay_start_step)`` to
    ``min_lr_factor`` along lm-engine's exponential curve.
    """
    # 0-indexed step; n is the number of optimizer steps taken after this one.
    n = current_step + 1

    def power(num_steps: int) -> float:
        tokens_seen = num_steps * tokens_per_step
        return min(1.0, power_scale_over_lr * tokens_seen**power_exponent)

    if n <= warmup_steps:
        return power(warmup_steps) * n / warmup_steps
    if decay_start_step is None or n <= decay_start_step:
        return power(n)

    start = power(decay_start_step)
    num_decay_steps = total_steps - decay_start_step
    progress = min(n - decay_start_step, num_decay_steps)
    e = math.e
    return (start - min_lr_factor) * e / (e - 1) * math.exp(
        -progress / num_decay_steps
    ) + (min_lr_factor * e - start) / (e - 1)


class PowerLRSchedulersContainer(LRSchedulersContainer):
    """lm-engine's power-law LR schedule (``lr_decay_style: power``).

    The LR is ``min(lr, a * tokens_seen ** b)``: flat at the peak until the
    power law drops below it, then decaying with the number of tokens seen
    (https://arxiv.org/abs/2408.13359). With ``decay_ratio`` set, the last
    ``decay_ratio`` of the steps instead decay exponentially to
    ``min_lr_factor``, as lm-engine's ``exponential`` schedule does in a final
    phase. ``decay_type`` does not apply.

    ``a`` is taken relative to the largest base LR across param groups (the
    peak; lm-engine uses param group 0, which is the peak-LR group under muP),
    so every group scales by the same factor.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(LRSchedulersContainer.Config):
        power_scale: Annotated[float, tyro.conf.Suppress]
        """lm-engine ``a``: by convention 4 x the global batch size in samples."""

        power_exponent: Annotated[float, tyro.conf.Suppress] = -0.51
        """lm-engine ``b``."""

        tokens_per_step: Annotated[int, tyro.conf.Suppress]
        """lm-engine ``c``: global batch size in tokens
        (``training.num_tokens_per_train_step``)."""

        def __post_init__(self) -> None:
            if self.power_scale <= 0:
                raise ValueError("power_scale must be positive")
            if self.power_exponent >= 0:
                raise ValueError("power_exponent must be negative")
            if self.tokens_per_step <= 0:
                raise ValueError("tokens_per_step must be positive")
            if self.warmup_steps <= 0:
                raise ValueError("the power schedule needs warmup_steps > 0")

        # pyrefly: ignore [bad-override]
        def build(self, *, optimizers, training_steps):
            total_steps = (
                self.total_steps if self.total_steps is not None else training_steps
            )
            warmup_steps = min(self.warmup_steps, total_steps)
            decay_start_step = None
            if self.decay_ratio is not None:
                decay_start_step = total_steps - round(total_steps * self.decay_ratio)
                if decay_start_step < warmup_steps:
                    raise ValueError(
                        f"warmup ({warmup_steps}) overlaps the decay phase, which "
                        f"starts at step {decay_start_step}"
                    )
            peak_lr = max(
                group["lr"] for optimizer in optimizers for group in optimizer.param_groups
            )
            lr_lambda = functools.partial(
                _power_with_exponential_decay,
                warmup_steps=warmup_steps,
                decay_start_step=decay_start_step,
                total_steps=total_steps,
                power_scale_over_lr=self.power_scale / peak_lr,
                power_exponent=self.power_exponent,
                tokens_per_step=self.tokens_per_step,
                min_lr_factor=self.min_lr_factor,
            )
            return PowerLRSchedulersContainer(optimizers, lr_lambda)
