# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging

import queue
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast, Literal, Protocol, runtime_checkable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer.utils import canonical_fqn

from torchtitan.config import CallableFunction, Configurable
from torchtitan.models.base.module import Module
from torchtitan.models.base.state_dict_adapter import BaseStateDictAdapter
from torchtitan.observability import structured_logger as sl
from torchtitan.tools import filesystem
from torchtitan.tools.garbage_collector import GarbageCollector

logger = logging.getLogger(__name__)


MODEL = "model"
OPTIMIZER = "optimizer"
LR_SCHEDULER = "lr_scheduler"
DATALOADER = "dataloader"
TRAIN_STATE = "train_state"
EMA = "ema"

# The file each checkpoint manager writes last to mark a step-N complete.
_COMPLETION_FILE_TO_MANAGER = {
    ".metadata": "CheckpointManager",
    "metadata.pkl": "TorchCheckpointingManager",
}


class ParamCheckpointType(StrEnum):
    """Where a model parameter is loaded from and saved to; see
    ``BaseCheckpointManager.Config.model_param_checkpoint_type_map``."""

    BASE = "base"
    """Not saved; every load reads it from the base, e.g. frozen pretrained
    weights."""

    CHECKPOINT = "checkpoint"
    """Saved; a fresh start reads it from the base, a resume from the checkpoint,
    e.g. pretrained weights that are trained."""

    NEW = "new"
    """Saved; a fresh start keeps its initial value, a resume reads it from the
    checkpoint, e.g. LoRA adapters."""


def purge_thread(
    purge_queue: queue.Queue[str | None],
    remove_path: Callable[[str], None],
) -> None:
    """Thread to purge the old checkpoints.

    This is only used when keep_latest_k > 0.

    Args:
        purge_queue (queue.Queue): The queue to receive paths to purge and the
            ``None`` shutdown sentinel.
    """
    try:
        while True:
            path = purge_queue.get()
            if path is None:
                return
            logger.info("Checkpointer is deleting %s.", path)
            begin = time.monotonic()
            # A single failed deletion (e.g. a transient remote error) must not
            # kill this daemon thread; otherwise keep_latest_k would silently
            # stop purging for the rest of the run.
            try:
                remove_path(path)
            except Exception as error:
                logger.warning(
                    "Checkpointer failed to delete %s: %s. Skipping.", path, error
                )
                continue
            logger.info(
                "Checkpointer deleted %s in %.2f seconds.",
                path,
                time.monotonic() - begin,
            )
    finally:
        logger.info("Destroying the purge thread.")


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``a`` and ``b`` are backed by the same storage.

    For ``DTensor`` the local shard is compared via ``_local_tensor`` rather
    than ``to_local()``, which is autograd-aware. The dispatcher-level alias
    check also supports wrapper subclasses without directly accessible storage.
    """
    if isinstance(a, DTensor):
        a = a._local_tensor
    if isinstance(b, DTensor):
        b = b._local_tensor
    return torch._C._is_alias_of(a, b)


class ModelWrapper(Stateful):
    """
    A wrapper for `nn.Module` (or a list of modules) that provides a unified `Stateful`
    interface for distributed checkpointing.

    This class serves two purposes:
        1. Flattening/Aggregation: It combines the state dicts of multiple
           different modules (like individual chunks in Pipeline Parallelism)
           into a single flat view so checkpointing code can interact
           with them through a unified interface.
        2. Stable-storage caching: It caches the flattened state dict and, on
           every `state_dict()` call, returns tensors backed by the same
           storage. Async DCP staging may cache pinned host buffers keyed by the
           source storage, so keeping the storage stable lets it reuse those
           buffers across saves (the fast checkpoint path). Parameter tensors
           already satisfy this because the cached view shares the parameter
           storage; tensors produced by module `state_dict` hooks (e.g. one that
           splits a fused parameter) may be freshly allocated each call, so they
           are refreshed in place to keep their storage stable while their values
           track the current parameters.

    With ``state_dict_key_filter``, the wrapper holds only the state dict keys
    it accepts.

    Notes:
        - Calling `load_state_dict` updates the underlying modules and
        refreshes the cached state_dict.
        - The model architecture should not be structurally modified (e.g.,
        changing keys or replacing tensor references) after wrapping, or the
        cache will become stale.
    """

    def __init__(
        self,
        model: nn.Module | list[nn.Module],
        *,
        state_dict_key_filter: Callable[[str], bool] | None = None,
    ) -> None:
        self.model = [model] if isinstance(model, nn.Module) else model
        self.state_dict_key_filter = state_dict_key_filter
        self.cached_state_dict = self.snapshot_state_dict()

    def snapshot_state_dict(self) -> dict[str, Any]:
        """Return a new flattened state dict of the current model state.

        Unlike ``state_dict()``, it leaves ``cached_state_dict`` untouched, so
        it never writes to tensors an async checkpoint may be staging.
        """
        # TorchTitan already makes model state_dict keys canonical.
        return {
            k: v
            for model in self.model
            for k, v in model.state_dict().items()
            if self.state_dict_key_filter is None or self.state_dict_key_filter(k)
        }

    def state_dict(self) -> dict[str, Any]:
        # Recompute the state dict so hook-produced tensors reflect the current
        # parameters, then merge into the cache without changing storage objects.
        for key, value in self.snapshot_state_dict().items():
            cached = self.cached_state_dict.get(key)
            if (
                cached is None
                or cached.shape != value.shape
                or cached.dtype != value.dtype
            ):
                self.cached_state_dict[key] = value
            elif not _shares_storage(cached, value):
                cached.copy_(value)
        return self.cached_state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # strict=False because state_dict is the flattened checkpoint dict, which
        # mixes model FQN keys with non-model keys (optimizer, lr_scheduler, ...).
        for model in self.model:
            model.load_state_dict(state_dict, strict=False)
        # Refresh the cache so state_dict() reflects the freshly loaded values.
        self.cached_state_dict = self.snapshot_state_dict()


def export_state_dict(
    state_dict: dict[str, Any], *, dtype: torch.dtype, model_parts: list[nn.Module]
) -> dict[str, Any]:
    """Cast the floating-point tensors of a model state dict to ``dtype``.

    Parameters of ``model_parts`` listed in ``preserve_dtype_params`` are never
    cast to a lower precision. Model parts that are not a ``Module`` list none.
    """
    preserve_dtype_keys = {
        canonical_fqn(key)
        for model in model_parts
        if isinstance(model, Module)
        for key, _ in model.named_preserve_dtype_params()
    }
    exported = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            value = value.to(
                torch.promote_types(value.dtype, dtype)
                if key in preserve_dtype_keys
                else dtype
            )
        exported[key] = value
    return exported


@runtime_checkable
class CheckpointStorage(Protocol):
    """The path operations a checkpoint manager needs from its storage.

    Managers differ in how they read and write checkpoint bytes, but they ask
    the same handful of questions about paths: is this a checkpoint directory,
    did this metadata file land, which steps are on disk, delete this one. This
    protocol is the whole of that surface, so policies like retention and
    latest-step discovery can live on ``BaseCheckpointManager`` without knowing
    which backend answers them.

    Paths are ``str`` rather than ``Path`` because a checkpoint id may be a
    remote URI (``gs://...``) that ``Path`` would mangle -- it collapses the
    double slash. Carrying ``str`` keeps the vocabulary lossless; whether a
    given implementation can actually reach a remote URI is up to that
    implementation, which should reject what it cannot address rather than
    silently rewrite it.

    ``runtime_checkable`` so implementations can assert conformance in their
    tests. It only checks that the method names exist, which is enough to catch
    a rename that would otherwise surface as an ``AttributeError`` mid-save.
    """

    def isdir(self, path: str) -> bool:
        """Whether ``path`` is an existing directory."""
        ...

    def isfile(self, path: str) -> bool:
        """Whether ``path`` is an existing entry that is not a directory."""
        ...

    def listdir(self, path: str) -> list[str]:
        """The entry names directly under the directory ``path``."""
        ...

    def remove(self, path: str) -> None:
        """Recursively delete the directory ``path``."""
        ...


class FilesystemCheckpointStorage:
    """``CheckpointStorage`` backed by ``torchtitan.tools.filesystem``.

    Local paths go through ``os``/``shutil`` and remote fsspec URIs through
    fsspec.
    """

    def isdir(self, path: str) -> bool:
        return filesystem.isdir(path)

    def isfile(self, path: str) -> bool:
        return filesystem.isfile(path)

    def listdir(self, path: str) -> list[str]:
        return filesystem.listdir(path)

    def remove(self, path: str) -> None:
        filesystem.rmtree(path)


class BaseCheckpointManager(Configurable, ABC):
    """Contract every TorchTitan checkpoint manager implements.

    Subclasses must declare their own nested ``Config``, even an empty one:
    ``Configurable.__init_subclass__`` sets ``Config._owner`` on the class that
    declares it and ``build()`` constructs ``_owner``, so a subclass that
    inherited ``Config`` unchanged would build this abstract base instead.
    """

    load_only: bool
    interval: int
    enable_first_step_checkpoint: bool
    staging_future: Future | None
    save_future: Future | None
    folder: str
    keep_latest_k: int
    states: dict[str, Any]
    exclude_from_loading: list[str]
    initial_load_path: str | None
    initial_load_model_only: bool
    initial_load_in_hf: bool
    initial_load_in_hf_quantized: bool
    last_save_model_only: bool
    sd_adapter: BaseStateDictAdapter | None
    purge_exempt: Callable[[int], bool] | None = None
    purge_thread: threading.Thread | None
    purge_queue: queue.Queue[str | None]
    _storage: CheckpointStorage
    # What a resume and a fresh start read from the base with
    # model_param_checkpoint_type_map, or None when it is not set.
    _resume_base_model_view: ModelWrapper | None = None
    _fresh_start_model_view: ModelWrapper | None = None

    _STEP_DIR_PATTERN = r"step-(0|[1-9]\d*)"

    @staticmethod
    def _validate_extra_state_keys(extra_states: dict[str, Any]) -> None:
        """Reject workflow state keys owned by the checkpoint manager."""
        collisions = extra_states.keys() & {MODEL, OPTIMIZER, LR_SCHEDULER, EMA}
        if collisions:
            raise ValueError(
                "extra_states contains checkpoint-manager-owned keys: "
                f"{sorted(collisions)}"
            )

    @staticmethod
    def _validate_hf_export(
        model_parts: list[nn.Module], *, last_save_in_hf: bool
    ) -> None:
        """Reject an HF export of a model with frozen parameters, e.g. a LoRA model.

        State dict adapters do not map LoRA adapters to HF keys, so the export would
        hold only the base weights.
        """
        # TODO: export LoRA adapters in PEFT format.
        if last_save_in_hf and any(
            not p.requires_grad for part in model_parts for p in part.parameters()
        ):
            raise ValueError(
                "checkpointer.last_save_in_hf does not support models with frozen "
                "parameters (e.g. LoRA) yet: the export would drop the LoRA adapters."
            )

    @staticmethod
    def _build_model_views(
        model_parts: list[nn.Module], config: BaseCheckpointManager.Config
    ) -> tuple[ModelWrapper, ModelWrapper | None, ModelWrapper | None]:
        """Split the model state by ``config.model_param_checkpoint_type_map``.

        Returns three views, each with every buffer:
        - what step checkpoints hold and a resume reads: CHECKPOINT and NEW
          params;
        - what a resume reads from the base first: BASE params;
        - what a fresh start reads from the base: BASE and CHECKPOINT params.
        The last two are None when ``model_param_checkpoint_type_map`` is None.
        """
        if config.model_param_checkpoint_type_map is None:
            return ModelWrapper(model_parts), None, None
        # Checked here, not in Config.__post_init__: recipes set the field after
        # building the config.
        if not (config.initial_load_path or config.initial_load_in_hf):
            raise ValueError(
                "model_param_checkpoint_type_map requires initial_load_path or "
                "initial_load_in_hf to load the BASE parameters."
            )
        if not config.initial_load_model_only:
            raise ValueError(
                "model_param_checkpoint_type_map requires initial_load_model_only=True."
            )
        param_checkpoint_type = config.model_param_checkpoint_type_map.build()
        params = {
            canonical_fqn(name): param
            for part in model_parts
            for name, param in part.named_parameters(remove_duplicate=False)
        }
        keys: dict[ParamCheckpointType, set[str]] = {
            checkpoint_type: set() for checkpoint_type in ParamCheckpointType
        }
        for key in params:
            keys[ParamCheckpointType(param_checkpoint_type(key))].add(key)
        trainable = sorted(
            key for key in keys[ParamCheckpointType.BASE] if params[key].requires_grad
        )
        if trainable:
            raise ValueError(
                "model_param_checkpoint_type_map puts trainable parameters in BASE, "
                f"so checkpoints would not save them: {trainable[:5]}"
            )
        base = keys[ParamCheckpointType.BASE]
        new = keys[ParamCheckpointType.NEW]
        saved = keys[ParamCheckpointType.CHECKPOINT] | new
        return (
            ModelWrapper(
                model_parts, state_dict_key_filter=lambda key: key not in base
            ),
            ModelWrapper(
                model_parts, state_dict_key_filter=lambda key: key not in saved
            ),
            ModelWrapper(model_parts, state_dict_key_filter=lambda key: key not in new),
        )

    @torch.no_grad()
    def load(self, step: int = -1) -> bool:
        """Restore state from ``step``, or the latest checkpoint when ``-1``.

        With ``model_param_checkpoint_type_map``, a fresh start reads every param
        that is not NEW from the base. A resume reads the BASE params from the
        base, then the rest from the folder checkpoint. Both read buffers from the
        base.
        """
        with sl.log_trace_span("checkpoint_load"):
            has_checkpoint_folder = self._storage.isdir(self.folder)
            load_step = -1
            if has_checkpoint_folder:
                self._raise_on_other_manager_checkpoints()
                load_step = self._find_load_step() if step == -1 else step

            if step != -1 and not has_checkpoint_folder:
                raise FileNotFoundError(
                    f"checkpointer.load_step={step} not found because "
                    f"checkpointer.folder {self.folder} does not exist"
                )

            # Each entry: (checkpoint_id, from_hf, states to restore).
            loads: list[tuple[str, bool, dict[str, Any]]] = []
            if load_step == -1:
                base = self._resolve_base()
                if base is None:
                    logger.info("No checkpoint was provided, this is a fresh start.")
                    return False
                # The "new" params keep their initialized values.
                states = (
                    self._states_to_load(self.initial_load_model_only)
                    if self._fresh_start_model_view is None
                    else {MODEL: self._fresh_start_model_view}
                )
                loads.append((*base, states))
            else:
                checkpoint_id = self._create_checkpoint_id(load_step)
                if not self._storage.isdir(checkpoint_id):
                    raise FileNotFoundError(
                        f"checkpointer.load_step={load_step} not found at "
                        f"{checkpoint_id}"
                    )
                if self._resume_base_model_view is not None:
                    # Checked before any collective; every rank sees the same
                    # folder and config.
                    if load_step == 0:
                        raise ValueError(
                            "model_param_checkpoint_type_map cannot load a step-0 seed "
                            "checkpoint. Remove step-0 from the folder; the base "
                            "supplies the initial weights."
                        )
                    # _build_model_views requires a base.
                    base = cast(tuple[str, bool], self._resolve_base())
                    loads.append((*base, {MODEL: self._resume_base_model_view}))
                # Fault-tolerance restart: an existing folder checkpoint wins
                # over initial_* so the same job args can be reused. This is
                # the normal restart path, so it is logged, not warned about.
                elif (
                    self.initial_load_path
                    or self.initial_load_in_hf
                    or self.initial_load_in_hf_quantized
                ):
                    logger.info(
                        "Resuming from checkpointer.folder %s at step %s "
                        "(fault-tolerance restart); ignoring "
                        "initial_load_path / initial_load_in_hf / "
                        "initial_load_in_hf_quantized.",
                        self.folder,
                        load_step,
                    )
                # Step 0 is a seed checkpoint, which holds model state only.
                states = self._states_to_load(load_step == 0)
                loads.append((checkpoint_id, False, states))

            # Explicit load_step and initial_load_path are only checked to be
            # directories above; automatic selection already filtered on this.
            for checkpoint_id, from_hf, _ in loads:
                if not from_hf and not self._is_resumable_checkpoint(checkpoint_id):
                    completion_file = self._other_manager_completion_file(checkpoint_id)
                    if completion_file is not None:
                        raise ValueError(
                            f"Checkpoint {checkpoint_id} holds {completion_file}, so "
                            f"{_COMPLETION_FILE_TO_MANAGER[completion_file]} wrote it, "
                            f"and {type(self).__name__} can't read it. Load it with "
                            f"{_COMPLETION_FILE_TO_MANAGER[completion_file]}."
                        )
                    raise ValueError(
                        f"Checkpoint {checkpoint_id} is not a complete checkpoint: "
                        "it has no completed checkpoint metadata, so its save never "
                        "finished, or it is a Hugging Face checkpoint. Load a full "
                        "checkpoint instead, or set checkpointer.initial_load_in_hf "
                        "to load Hugging Face weights."
                    )

            for checkpoint_id, from_hf, states in loads:
                logger.info("Loading the checkpoint from %s.", checkpoint_id)
                begin = time.monotonic()
                self._load_checkpoint(
                    states,
                    checkpoint_id,
                    from_hf=from_hf,
                    from_quantized=from_hf and self.initial_load_in_hf_quantized,
                )
                GarbageCollector.collect("GC collection for checkpoint loading.")
                logger.info(
                    "Finished loading the checkpoint in %.2f seconds.",
                    time.monotonic() - begin,
                )
            # Reseed EMA from the just-loaded weights if it wasn't itself
            # restored (excluded, or a model_only load).
            if EMA in self.states and EMA not in loads[-1][2]:
                self.states[EMA].load_state_dict({})
            return True

    def _resolve_base(self) -> tuple[str, bool] | None:
        """The ``(checkpoint_id, from_hf)`` a fresh start loads, or None.

        With ``model_param_checkpoint_type_map``, every resume also loads the BASE
        params from it.
        """
        from_hf = self.initial_load_in_hf
        if from_hf:
            assert self.initial_load_model_only, (
                "Only model can be loaded when loading from "
                "HF's safetensors checkpointer."
            )
        if self.initial_load_in_hf_quantized:
            assert from_hf, "Quantized checkpoint can only be loaded from HF format"

        if self.initial_load_path:
            checkpoint_id = self.initial_load_path
            if not self._storage.isdir(checkpoint_id):
                raise ValueError(
                    f"Checkpoint.initial_load_path is invalid: {checkpoint_id}"
                )
            if from_hf:
                logger.info(
                    "Loading from HF safetensors from "
                    f"checkpointer.initial_load_path: {checkpoint_id}"
                )
            return checkpoint_id, from_hf
        if from_hf:
            assert (
                self.sd_adapter and self.sd_adapter.hf_assets_path
            ), "from_hf=True requires sd_adapter and hf_assets_path."
            checkpoint_id = self.sd_adapter.hf_assets_path
            if not self._storage.isdir(checkpoint_id):
                raise ValueError(
                    "model.hf_assets_path is being used to load HF weights "
                    "but the path is not valid. Either make sure hf_assets_path "
                    "is correct or provide a valid checkpointer.initial_load_path"
                )
            logger.info(f"Loading HF safetensors from hf_assets_path: {checkpoint_id}")
            return checkpoint_id, True
        return None

    def _full_model(self) -> ModelWrapper:
        """The whole model state, for model-only exports."""
        if self._resume_base_model_view is None:
            return self.states[MODEL]
        return ModelWrapper(self.states[MODEL].model)

    @torch.no_grad()
    def save(self, curr_step: int, last_step: bool = False) -> bool:
        """Persist state for ``curr_step``."""
        with sl.log_trace_span("checkpoint_save"):
            return self._save(curr_step, last_step)

    def maybe_wait_for_staging(self) -> None:
        """Block until asynchronous staging for the last save completes."""
        self._maybe_wait_for_staging()

    def close(self) -> None:
        """Release background threads and other resources."""
        try:
            self.maybe_wait_for_staging()
            self.maybe_wait_for_saving()
        finally:
            self._close()

    def maybe_wait_for_saving(self) -> None:
        """Block until the last asynchronous save completes.

        A manager with no asynchronous save in flight leaves ``save_future`` at
        ``None`` and never reaches ``_wait_for_saving``.
        """
        if getattr(self, "save_future", None) is None:
            return
        self._wait_for_saving()

    @abstractmethod
    def _wait_for_saving(self) -> None:
        """Await ``save_future`` and clear it. Only called when it is set."""

    # Policies shared by every manager. These depend only on config fields that
    # BaseCheckpointManager.Config declares, not on how a backend reads or
    # writes bytes, so they live here rather than once per backend.

    def _should_save(self, curr_step: int, last_step: bool = False) -> bool:
        """Whether ``curr_step`` is a checkpointing step."""
        if self.load_only:
            return False
        if curr_step == 1 and self.enable_first_step_checkpoint:
            return True
        return last_step or curr_step % self.interval == 0

    def _create_checkpoint_id(self, step: int, folder: str = "") -> str:
        """Standardized checkpoint path, e.g. ``checkpoints/step-100``."""
        folder = folder or self.folder
        return filesystem.join(folder, f"step-{step}")

    def _create_last_step_id(self, step: int) -> str:
        """Path for the final save of a training run.

        A model-only final save is an export that cannot restore the training
        state, so it goes to ``exports/step-N``, where automatic loading never
        looks. Step 0 is the seed checkpoint (``create_seed_checkpoint``), which
        ``load()`` restores as model-only, so it stays at ``step-0``.
        """
        if self.last_save_model_only and step > 0:
            return self._create_checkpoint_id(
                step, folder=filesystem.join(self.folder, "exports")
            )
        return self._create_checkpoint_id(step)

    @abstractmethod
    def _load_checkpoint(
        self,
        states: dict[str, Any],
        checkpoint_id: str,
        *,
        from_hf: bool,
        from_quantized: bool,
    ) -> None:
        """Restore ``states`` from a resolved checkpoint source."""

    def _states_to_load(self, model_only: bool) -> dict[str, Any]:
        """Select the live state objects that must be restored."""
        if model_only:
            return {MODEL: self.states[MODEL]}

        for exclude_key in self.exclude_from_loading:
            if exclude_key not in self.states:
                raise ValueError(f"{exclude_key} not found in state_dict.")
        return {
            key: value
            for key, value in self.states.items()
            if key not in self.exclude_from_loading
        }

    @abstractmethod
    def _save(self, curr_step: int, last_step: bool = False) -> bool:
        """Implement ``save``. Only called when checkpointing is enabled."""

    @abstractmethod
    def _maybe_wait_for_staging(self) -> None:
        """Implement ``maybe_wait_for_staging``. Only called when enabled."""

    @abstractmethod
    def _close(self) -> None:
        """Implement ``close``. Only called when checkpointing is enabled."""

    def _should_purge(self) -> bool:
        """Whether this rank should purge stale checkpoints."""
        return (
            self.keep_latest_k > 0
            and dist.get_rank() == 0
            and self._storage.isdir(self.folder)
        )

    def _is_purge_exempt(self, step: int) -> bool:
        """Whether the configured exemption protects ``step`` from deletion."""
        return self.purge_exempt is not None and self.purge_exempt(step)

    def _parse_step(self, dirname: str) -> int | None:
        """Parse a canonical ``step-N`` checkpoint directory name."""
        match = re.fullmatch(self._STEP_DIR_PATTERN, dirname)
        return None if match is None else int(match.group(1))

    @abstractmethod
    def _is_valid_checkpoint(self, checkpoint_dir: str) -> bool:
        """Whether ``checkpoint_dir`` holds a completed checkpointer.

        This includes model-only exports that retention must preserve even
        when they cannot restore the full training state. Final model-only
        saves go under ``exports/``, which retention does not scan, so the
        only model-only ``step-N`` it sees are seed checkpoints (step 0)
        and exports left by older TorchTitan versions.
        """

    @abstractmethod
    def _is_resumable_checkpoint(self, checkpoint_dir: str) -> bool:
        """Whether ``checkpoint_dir`` is a completed checkpoint in this manager's
        native format, which every non-Hugging Face load requires."""

    def _find_load_step(self, folder: str = "", max_step: int | None = None) -> int:
        """The highest step in ``folder`` that can actually be loaded.

        Args:
            folder: Directory to scan. Defaults to ``self.folder``.
            max_step: Ignore checkpoints after this step when provided.

        Returns:
            The step number, or -1 when the folder holds no loadable checkpointer.

        Note:
            This is not remote friendly: it issues one listdir plus a metadata
            probe per step folder, each a network round trip on remote (fsspec)
            storage instead of a single batched listing. Acceptable for now
            since it only runs once at load time.
        """
        folder = folder or self.folder
        if not self._storage.isdir(folder):
            return -1

        resumable_steps = []
        for dirname in self._storage.listdir(folder):
            step = self._parse_step(dirname)
            if step is None:
                continue
            if max_step is not None and step > max_step:
                continue
            if self._is_resumable_checkpoint(filesystem.join(folder, dirname)):
                resumable_steps.append(step)
        return max(resumable_steps) if resumable_steps else -1

    def _other_manager_completion_file(self, checkpoint_dir: str) -> str | None:
        """The completion file another manager wrote in ``checkpoint_dir``, if any.

        step-2/.metadata, seen by TorchCheckpointingManager  -> ".metadata"
        step-2/.metadata, seen by CheckpointManager          -> None (its own)
        step-3/ with neither file (an unfinished save)       -> None
        """
        if self._is_resumable_checkpoint(checkpoint_dir):
            return None

        for completion_file in _COMPLETION_FILE_TO_MANAGER:
            if self._storage.isfile(filesystem.join(checkpoint_dir, completion_file)):
                return completion_file
        return None

    def _raise_on_other_manager_checkpoints(self) -> None:
        """Raise if ``self.folder`` holds a ``step-N`` that another manager wrote.

            step-2/.metadata, seen by TorchCheckpointingManager         -> raises
            the same step-2 next to its own step-0/metadata.pkl         -> raises
            step-3/ with neither file (an unfinished save)              -> no raise

        Without it, this manager would start fresh and retention would delete them.
        """
        other_checkpoints = []
        for dirname in sorted(self._storage.listdir(self.folder)):
            if self._parse_step(dirname) is None:
                continue

            checkpoint_dir = filesystem.join(self.folder, dirname)
            completion_file = self._other_manager_completion_file(checkpoint_dir)
            if completion_file is not None:
                other_checkpoints.append(
                    f"{dirname} ({completion_file}: "
                    f"{_COMPLETION_FILE_TO_MANAGER[completion_file]})"
                )

        # TODO: convert those checkpoints instead of raising, once a converter
        # between the DCP and torch_checkpointing formats exists.
        if other_checkpoints:
            raise ValueError(
                f"checkpointer.folder {self.folder} holds checkpoints that "
                f"{type(self).__name__} can't read: {', '.join(other_checkpoints)}. "
                "Use the manager that wrote them, use a new checkpointer.folder, or "
                f"move those step-N folders out of {self.folder}."
            )

    def _purge_stale_checkpoints(
        self,
        *,
        saving_step: int,
        staging_dir_prefix: str | None = None,
    ) -> None:
        """Delete abandoned entries and reserve one retained slot for this save."""
        if self._should_purge():
            checkpoints: list[tuple[int, str]] = []
            abandoned: list[str] = []

            for dirname in self._storage.listdir(self.folder):
                step = self._parse_step(dirname)
                is_staging = False
                if (
                    step is None
                    and staging_dir_prefix
                    and dirname.startswith(staging_dir_prefix)
                ):
                    # torch_checkpointing stages under <staging_dir_prefix>step-N.
                    step = self._parse_step(dirname.removeprefix(staging_dir_prefix))
                    is_staging = step is not None
                # Directories at or past saving_step (e.g. left by a run resumed
                # from an earlier step) may be rewritten by this or a later save,
                # and deletes run in the background, so a queued delete could
                # remove the new checkpoint. Leave them until saving_step passes.
                if step is None or step >= saving_step:
                    continue

                checkpoint_dir = filesystem.join(self.folder, dirname)
                if is_staging:
                    abandoned.append(checkpoint_dir)
                elif self._is_valid_checkpoint(checkpoint_dir):
                    checkpoints.append((step, checkpoint_dir))
                elif self._other_manager_completion_file(checkpoint_dir) is not None:
                    # Keep another manager's step-N. load() refuses the folder, but a
                    # seed-checkpoint save runs without a load.
                    logger.warning(
                        "Checkpointer is keeping %s: another checkpoint manager "
                        "wrote it.",
                        checkpoint_dir,
                    )
                else:
                    abandoned.append(checkpoint_dir)

            checkpoints.sort()
            num_to_keep = self.keep_latest_k - 1
            num_to_purge = max(0, len(checkpoints) - num_to_keep)
            for step, checkpoint_dir in checkpoints[:num_to_purge]:
                if self._is_purge_exempt(step):
                    logger.info(
                        "Checkpointer is preserving checkpoint %s outside "
                        "keep_latest_k.",
                        checkpoint_dir,
                    )
                    continue
                assert self.purge_thread is not None
                self.purge_queue.put(checkpoint_dir)

            for checkpoint_dir in abandoned:
                assert self.purge_thread is not None
                self.purge_queue.put(checkpoint_dir)

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        """Checkpoint policies shared by concrete TorchTitan checkpoint managers."""

        folder: str = "checkpoint"
        """Checkpoint folder, relative to the trainer dump folder."""

        interval: int = 500
        """Checkpointing interval in steps."""

        initial_load_path: str | None = None
        """Optional checkpoint path used when the output checkpoint folder is empty.

        With ``model_param_checkpoint_type_map``, every load also reads the BASE
        params from it.
        """

        initial_load_model_only: bool = True
        """Whether an initial checkpoint restores only model state."""

        initial_load_in_hf: bool = False
        """Whether the initial checkpoint uses Hugging Face safetensors."""

        initial_load_in_hf_quantized: bool = False
        """Whether the initial Hugging Face checkpoint uses quantized keys."""

        model_param_checkpoint_type_map: CallableFunction.Config | None = None
        """Where each model parameter is loaded from and saved to: a function from
        the canonical FQN to a ``ParamCheckpointType``. The base is
        ``initial_load_path``, or HF weights with ``initial_load_in_hf``, and is
        required.

        - BASE: not saved; every load reads it from the base, e.g. frozen
          pretrained weights.
        - CHECKPOINT: saved; a fresh start reads it from the base, a resume from
          the checkpoint, e.g. pretrained weights that are trained.
        - NEW: saved; a fresh start keeps its initial value, a resume reads it
          from the checkpoint, e.g. LoRA adapters.

        Buffers are saved in step checkpoints. Base loads also read them, so a
        fresh start takes them from the base and a resume from the checkpoint.
        None saves and loads the whole model as usual. Model-only exports keep
        every parameter. A step-0 seed checkpoint in the folder cannot be loaded,
        since the base supplies the initial weights.
        """

        last_save_model_only: bool = True
        """Whether the final checkpoint contains only model state."""

        last_save_in_hf: bool = False
        """Whether the final model-only checkpoint uses Hugging Face safetensors."""

        export_dtype: Literal["float16", "bfloat16", "float32"] = "float32"
        """Model dtype used by a final model-only checkpointer."""

        keep_latest_k: int = 10
        """Number of recent checkpoints to retain, or zero to retain all."""

        purge_exempt: CallableFunction.Config | None = None
        """Optional predicate that exempts checkpoint steps from purging."""

        load_step: int = -1
        """Load the checkpoint at the specified step. If -1, load the latest
        checkpointer."""

        exclude_from_loading: list[str] = field(default_factory=list)
        """Non-model state keys excluded from loading."""

        enable_first_step_checkpoint: bool = False
        """Whether to save immediately after the first training step."""

        load_only: bool = False
        """Whether to permit loads while disabling all saves."""

        async_mode: Literal["disabled", "async", "async_with_pinned_mem"] = "disabled"
        """Save mode: synchronous, threaded async, or pinned-memory async. A
        checkpoint manager raises on a mode it does not support."""

        def __post_init__(self) -> None:
            async_lowered = self.async_mode.lower()
            if async_lowered not in ("disabled", "async", "async_with_pinned_mem"):
                raise ValueError(f"Invalid async_mode: {async_lowered}")
            self.async_mode = async_lowered
            if not self.folder.strip():
                raise ValueError("The 'folder' field cannot be empty.")
            if self.interval < 1:
                raise ValueError("Checkpoint interval needs to be at least 1 step.")
            if self.load_step < -1:
                raise ValueError("load_step must be -1 or non-negative.")
            if self.keep_latest_k < 0:
                raise ValueError("keep_latest_k cannot be negative.")
            if self.keep_latest_k == 1:
                raise ValueError(
                    "We need to maintain at least 2 checkpoint replicas, "
                    "as the last one may be in the process of being saved."
                )
            if MODEL in self.exclude_from_loading:
                raise ValueError(f"{MODEL} key shouldn't be in exclude_from_loading.")
            if (
                OPTIMIZER in self.exclude_from_loading
                and LR_SCHEDULER not in self.exclude_from_loading
            ):
                raise ValueError(
                    f"{LR_SCHEDULER} must be excluded when {OPTIMIZER} is excluded."
                )

            if self.initial_load_path:
                self.initial_load_path = self.initial_load_path.strip()
                if not (
                    self.initial_load_path.startswith("/")
                    or filesystem.is_remote(self.initial_load_path)
                ):
                    raise ValueError(
                        "initial_load_path must be an absolute path or a remote "
                        f"URI (e.g. gs://...): {self.initial_load_path}"
                    )
            if self.initial_load_in_hf and not self.initial_load_model_only:
                raise ValueError("initial_load_in_hf requires initial_load_model_only.")
            if self.initial_load_in_hf_quantized and not (
                self.initial_load_in_hf and self.initial_load_path
            ):
                raise ValueError(
                    "initial_load_in_hf_quantized requires initial_load_in_hf "
                    "and initial_load_path."
                )
            if self.last_save_in_hf and not self.last_save_model_only:
                raise ValueError("last_save_in_hf requires last_save_model_only=True.")

            if self.load_only and self.enable_first_step_checkpoint:
                logger.warning(
                    "checkpointer.load_only is True; enable_first_step_checkpoint "
                    "will be ignored."
                )
