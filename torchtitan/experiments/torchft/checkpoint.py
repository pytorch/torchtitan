# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FT-aware CheckpointManager subclass.

Adds TorchFT fault tolerance support on top of the base CheckpointManager:
- Per-replica dataloader checkpointing (``_ft_save`` / ``_ft_load``)
- ``participating_rank`` guards so only one replica saves the full checkpoint
- ``ft_manager.set_state_dict_fns`` for in-memory state transfer between replicas
"""

from __future__ import annotations

import logging

import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.components.checkpointer import (
    AsyncMode,
    CheckpointManager,
    DATALOADER,
    EMA,
    LR_SCHEDULER,
    MODEL,
    ModelWrapper,
    OPTIMIZER,
    TRAIN_STATE,
)
from torchtitan.components.checkpointer.base import _shares_storage
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.components.optim import (  # noqa: N811
    EMA as EMAContainer,
    LRSchedulersContainer,
    OptimizersContainer,
)
from torchtitan.experiments.torchft.manager import TorchFTManager
from torchtitan.experiments.torchft.optimizer import TorchFTOptimizersContainer
from torchtitan.models.base.state_dict_adapter import BaseStateDictAdapter
from torchtitan.tools import filesystem
from torchtitan.tools.garbage_collector import GarbageCollector


logger = logging.getLogger(__name__)


def _check_recovery_model_state(model: ModelWrapper) -> None:
    """Raise unless every cached model state entry tracks the live model.

    TorchFT recovery sends ``ModelWrapper.cached_state_dict`` without calling
    ``state_dict()``, so an entry is only current if it shares storage with a
    parameter or buffer that training updates in place. An entry that a
    ``state_dict`` hook or ``get_extra_state`` produces is a copy made at
    construction, and a recovering replica would receive its stale values.

    Args:
        model: The checkpoint manager's model state.

    Raises:
        ValueError: If a cached entry is not a tensor sharing storage with a
            parameter or buffer of the model.
    """
    tensors: dict[str, torch.Tensor] = {}
    for part in model.model:
        for name, tensor in (
            *part.named_parameters(remove_duplicate=False),
            *part.named_buffers(remove_duplicate=False),
        ):
            tensors[canonical_fqn(name)] = tensor

    def tracks_model(key: str, value: Any) -> bool:
        if not isinstance(value, torch.Tensor):
            return False
        # Most keys name their parameter or buffer; scan the rest, e.g. a view
        # of a parameter under a new key.
        same_name = tensors.get(key)
        if same_name is not None and _shares_storage(value, same_name):
            return True
        return any(_shares_storage(value, tensor) for tensor in tensors.values())

    stale = [
        key
        for key, value in model.cached_state_dict.items()
        if not tracks_model(key, value)
    ]
    if stale:
        raise ValueError(
            "TorchFT recovery sends the model state dict cached when the "
            "checkpoint manager is built, without calling model.state_dict(), "
            "so each entry must share storage with a parameter or buffer of "
            f"the model. These entries do not: {stale}. They are likely "
            "produced by a state_dict hook or get_extra_state(), whose values "
            "TorchFT recovery cannot serve from the cache."
        )


class TorchFTCheckpointManager(CheckpointManager):
    """CheckpointManager with TorchFT fault tolerance support.

    There are two types of checkpoints when TorchFT is enabled:

    1. **Full persistent checkpoint** — saved by the replica with
       ``ft_manager.participating_rank() == 0``. Contains model, optimizer,
       lr_scheduler, dataloader, and train_state.

    2. **Per-replica checkpoint** — contains only the dataloader and is
       saved/loaded by all replicas to/from their own folder, prefixed with
       the ``ft_replica_id``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        enable_ft_dataloader_checkpoints: bool = True
        """
        Warning: Disabling this can have fault tolerant replicas training
        over the same data multiple times. Use it with caution if training
        over the same data is acceptable.

        Used to enable checkpointing the dataloader index for fault tolerant
        training with torchft. If enabled, data loader state is checkpointed.
        Otherwise, replicas will train over the same data multiple times,
        which can result in overfitting.
        """

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        optimizers: OptimizersContainer,
        lr_schedulers: LRSchedulersContainer,
        ema: EMAContainer | None,
        extra_states: dict[str, Any],
        sd_adapter: BaseStateDictAdapter | None,
        base_folder: str = "",
        ft_manager: TorchFTManager | None = None,
    ) -> None:
        # Initialize the base checkpoint manager (without FT)
        super().__init__(
            config,
            model_parts=model_parts,
            optimizers=optimizers,
            lr_schedulers=lr_schedulers,
            ema=ema,
            extra_states=extra_states,
            sd_adapter=sd_adapter,
            base_folder=base_folder,
        )

        self.ft_manager = (
            ft_manager.manager if ft_manager and ft_manager.enabled else None
        )
        self.enable_ft_dataloader_checkpoints = (
            self.ft_manager and config.enable_ft_dataloader_checkpoints
        )

        if self.ft_manager and not self.enable_ft_dataloader_checkpoints:
            logger.warning(
                "Fault tolerance is enabled but enable_ft_dataloader_checkpoints "
                "is False. This means replicas can retrain over the same data "
                "multiple times, which can result in overfitting."
            )

        if self.ft_manager:
            model_state = self.states[MODEL]
            assert isinstance(model_state, ModelWrapper)
            _check_recovery_model_state(model_state)
            optimizers.init_cache_state_dict()

            def state_dict():
                assert isinstance(optimizers, TorchFTOptimizersContainer)
                optimizers._refresh_cached_state_dict()
                ret = {}
                for k, v in self.states.items():
                    if k == MODEL:
                        assert isinstance(v, ModelWrapper)
                        # TorchFT calls this on its quorum thread, while the
                        # training thread runs the step. model.state_dict()
                        # would run FSDP2's pre-save hook, which reshards the
                        # parameters a running forward or backward uses. The
                        # state dict cached at construction holds the sharded
                        # parameters and needs no hook (checked above by
                        # _check_recovery_model_state).
                        ret[k] = v.cached_state_dict
                    elif k in {OPTIMIZER, LR_SCHEDULER, TRAIN_STATE, EMA}:
                        ret[k] = v.state_dict()
                return ret

            def load_state_dict(state_dict):
                assert state_dict is not None
                for k, v in state_dict.items():
                    self.states[k].load_state_dict(v)

            # pyrefly: ignore [missing-attribute]
            self.ft_manager.set_state_dict_fns(load_state_dict, state_dict)
            assert ft_manager is not None
            self.ft_replica_id = ft_manager.replica_id

        # FT may need staging even without async_with_pinned_mem
        if self.enable_ft_dataloader_checkpoints:
            if DATALOADER not in extra_states:
                raise ValueError(
                    "fault-tolerant dataloader checkpointing requires "
                    f"extra_states[{DATALOADER!r}]"
                )
            self.enable_staging = True
            self.ft_states = {DATALOADER: extra_states[DATALOADER]}

            # FT needs gloo pg for async dataloader checkpoints
            if self.pg is None:
                self.pg = cast(dist.ProcessGroup, dist.new_group(backend="gloo"))

    def _save(self, curr_step: int, last_step: bool = False) -> bool:
        # FT dataloader checkpoint is saved every step (not gated by interval)
        # to minimize data replay on replica failure.
        if self.enable_ft_dataloader_checkpoints:
            self._ft_save(curr_step)

        if self._is_checkpoint_owner():
            return super()._save(curr_step, last_step)
        assert self.ft_manager is not None
        logger.info(
            "Replica %s doesn't save the full checkpoint.",
            # pyrefly: ignore [missing-attribute]
            self.ft_manager.participating_rank(),
        )
        # The per-replica dataloader checkpoint above is a side channel, not the
        # checkpoint this return value describes, so a replica that skipped the
        # full save reports False.
        return False

    def _load_checkpoint(
        self,
        states: dict[str, Any],
        checkpoint_id: str,
        *,
        from_hf: bool,
        from_quantized: bool,
    ) -> None:
        # The dataloader comes from the per-replica checkpoint instead, and only
        # when this load includes it (not excluded, not a model-only load).
        load_ft_dataloader = bool(self.enable_ft_dataloader_checkpoints) and (
            DATALOADER in states
        )
        if load_ft_dataloader:
            states = {k: v for k, v in states.items() if k != DATALOADER}
        super()._load_checkpoint(
            states,
            checkpoint_id,
            from_hf=from_hf,
            from_quantized=from_quantized,
        )
        if load_ft_dataloader and not from_hf:
            load_step = self._parse_step(checkpoint_id.rsplit("/", 1)[-1])
            if load_step is not None:
                self._ft_load(load_step)

    def _wait_for_saving(self) -> None:
        # _ft_save() always uses AsyncMode.ASYNC (regardless of self.async_mode),
        # so save_future can exist even when self.async_mode is DISABLED. The DCP
        # manager would incorrectly raise in that case, so we override to handle
        # it. BaseCheckpointManager.maybe_wait_for_saving has already checked
        # that save_future is set; assert to narrow it for the type checker.
        assert self.save_future is not None
        self.save_future.result()
        # ASYNC_WITH_PINNED_MEM: the stager manages the future's lifecycle;
        # all other modes (ASYNC, DISABLED with FT) should clear the future.
        if self.async_mode != AsyncMode.ASYNC_WITH_PINNED_MEM:
            self.save_future = None

    def _is_checkpoint_owner(self) -> bool:
        if self.ft_manager is None:
            return True
        # A missing participating rank does not grant checkpoint ownership.
        # pyrefly: ignore [missing-attribute]
        return self.ft_manager.participating_rank() == 0

    def _should_purge(self) -> bool:
        return super()._should_purge() and self._is_checkpoint_owner()

    def _ft_folder(self) -> str:
        return filesystem.join(self.folder, f"ft-replicat-{self.ft_replica_id}")

    def _ft_save(self, step: int) -> None:
        begin = time.monotonic()
        self.maybe_wait_for_saving()
        checkpoint_id = self._create_checkpoint_id(step, folder=self._ft_folder())
        result = self.dcp_save(
            self.ft_states, checkpoint_id=checkpoint_id, async_mode=AsyncMode.ASYNC
        )
        # AsyncMode.ASYNC always yields a plain Future; the AsyncSaveResponse and
        # None arms of dcp_save's return type belong to the other modes.
        assert isinstance(result, Future)
        self.save_future = result
        logger.info(f"Staging torchft checkpoint took {time.monotonic() - begin} secs.")

    def _ft_load(self, max_step: int) -> None:
        step = self._find_load_step(folder=self._ft_folder(), max_step=max_step)
        if step == -1:
            return

        begin = time.monotonic()
        logger.info(f"Loading the FT checkpoint at step {step}.")
        checkpoint_id = self._create_checkpoint_id(step, folder=self._ft_folder())
        super()._load_checkpoint(
            self.ft_states,
            checkpoint_id=checkpoint_id,
            from_hf=False,
            from_quantized=False,
        )
        GarbageCollector.collect("GC collection for checkpoint loading.")
        logger.info(
            f"Finished loading the torchft checkpoint in "
            f"{time.monotonic() - begin:.2f} seconds."
        )
