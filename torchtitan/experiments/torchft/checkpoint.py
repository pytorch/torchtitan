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
            assert ft_manager is not None
            model_state = self.states[MODEL]
            assert isinstance(model_state, ModelWrapper)
            assert isinstance(optimizers, TorchFTOptimizersContainer)
            optimizers.init_cache_state_dict()

            # zero_grad() starts the quorum, and with an async quorum TorchFT
            # calls state_dict() on its quorum thread while the training thread
            # runs the forward and backward. model.state_dict() would run FSDP2's
            # pre-save hook there, which reshards the parameters they use. So
            # the training thread snapshots the model state right before each
            # quorum starts. Semi-sync training (LocalSGD, DiLoCo) starts the
            # quorum from its own sync hooks, outside zero_grad(), and the
            # training thread waits for it there, so it reads model.state_dict()
            # when asked.
            recovery_model_state: dict[str, Any] | None = None
            if ft_manager.use_async_quorum:
                recovery_model_state = model_state.snapshot_state_dict()

                def snapshot_model_state() -> None:
                    nonlocal recovery_model_state
                    recovery_model_state = model_state.snapshot_state_dict()

                optimizers.register_pre_quorum_hook(snapshot_model_state)

            def state_dict():
                optimizers._refresh_cached_state_dict()
                ret = {}
                for k, v in self.states.items():
                    if k == MODEL and recovery_model_state is not None:
                        ret[k] = recovery_model_state
                    elif k in {MODEL, OPTIMIZER, LR_SCHEDULER, TRAIN_STATE, EMA}:
                        ret[k] = v.state_dict()
                return ret

            def load_state_dict(state_dict):
                # TorchFT's recovery; the checkpoint load at startup goes
                # through load() instead.
                assert state_dict is not None
                assert ft_manager is not None
                # TODO(meta-pytorch/torchft#421): TorchFT's step-0 init_sync
                # recovers each rank of a replica group from a primary that it
                # picks per rank, so replica groups started from checkpoints of
                # different steps would leave the ranks of a group at different
                # steps, and the group would hang at its first step-dependent
                # collective. Raise before loading anything. Not checked with
                # LocalSGD/DiLoCo, whose TorchTitan step also advances on inner
                # steps, nor for a later recovery (a relaunched group healing
                # from live ones). Checkpoints of the same step with different
                # weights are not detected. current_step() is the quorum's max
                # step here: TorchFT sets it on its quorum thread and calls this
                # function after waiting for that thread.
                # TODO(https://github.com/aws-neuron/private-torchft-neuron/issues/69):
                # TorchFT does not document this order.
                loaded_step = self.states[TRAIN_STATE].state_dict()["step"]
                recovered_step = state_dict[TRAIN_STATE]["step"]
                if (
                    ft_manager.use_async_quorum
                    and ft_manager.manager.current_step() == 0
                    and recovered_step != loaded_step
                ):
                    raise RuntimeError(
                        "TorchFT's step-0 sync recovered the train state of step "
                        f"{recovered_step} into this rank, which loaded step "
                        f"{loaded_step}: the replica groups started from "
                        "different checkpoints. Start every replica group from "
                        "the same checkpoint."
                    )
                for k, v in state_dict.items():
                    self.states[k].load_state_dict(v)

            # pyrefly: ignore [missing-attribute]
            self.ft_manager.set_state_dict_fns(load_state_dict, state_dict)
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
