# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.checkpoint.state_dict_saver import _stateful_to_state_dict
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor
from torch.utils import _pytree as pytree
from torch_checkpointing.barriers import DefaultStoreBarrierConfig
from torch_checkpointing.checkpoint_layout import LayoutInfo, SafetensorsSerialization
from torch_checkpointing.checkpoint_manager import (
    CheckpointManager as BackendCheckpointManager,
)
from torch_checkpointing.checkpoint_writer import CallbackArgs, CheckpointWriterConfig
from torch_checkpointing.config import (
    AsyncCheckpointSaverConfig,
    CheckpointSaverConfig,
    SyncCheckpointSaverConfig,
)
from torch_checkpointing.default_resharder import DefaultResharder
from torch_checkpointing.hf.consolidation import consolidate_hf_safetensors_checkpoint
from torch_checkpointing.hf.metadata import (
    HF_SAFETENSORS_INDEX_FILE_TEMPLATE,
    HuggingFaceSafetensorsDistributedMetadataFormat,
)
from torch_checkpointing.logging_utils import checkpoint_logging_context
from torch_checkpointing.metadata_serialization import (
    METADATA_FILE_NAME as TORCH_CHECKPOINTING_METADATA_FILE_NAME,
)
from torch_checkpointing.schema import ItemSpec
from torch_checkpointing.staging import CheckpointStagerConfig
from torch_checkpointing.storage.base_storage import StorageConfig
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig
from torch_checkpointing.storage.fsspec_storage import FsspecStorageConfig
from torch_checkpointing.types import RankInfo
from torchtitan.components.optim import (  # noqa: N811
    EMA as EMAContainer,
    LRSchedulersContainer,
    OptimizersContainer,
)
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.models.base.state_dict_adapter import BaseStateDictAdapter
from torchtitan.observability import structured_logger as sl
from torchtitan.tools import filesystem
from torchtitan.tools.garbage_collector import GarbageCollector

from .base import (
    BaseCheckpointManager,
    EMA,
    export_state_dict,
    FilesystemCheckpointStorage,
    LR_SCHEDULER,
    MODEL,
    OPTIMIZER,
    purge_thread,
)

logger = logging.getLogger(__name__)


_DEFAULT_BARRIER_INIT_TIMEOUT_SEC = 60
_DEFAULT_BARRIER_TIMEOUT_SEC = 600
_DEFAULT_ITEM_SPEC = ItemSpec(requires_copy=False)

# Logger the backend emits its checkpoint events and metrics on.
CHECKPOINTING_LOGGER_NAME = "torch_checkpointing"


def _unwrap_tensor_shards(states: dict[str, Any]) -> dict[str, Any]:
    """Flatten ``states`` and unwrap each quantized FSDP parameter to its shard.

    A quantized FSDP parameter (``_ShardedFSDPTensor`` or
    ``DTensor(_ShardedFSDPTensor)``) has no storage: ``data_ptr()`` is 0.
    Its data is the shard that ``__get_tensor_shard__`` returns.
    DCP honors ``__get_tensor_shard__``, while torch_checkpointing requires a
    plain DTensor and does not support ``__get_tensor_shard__``.

    Without the unwrap:

    - HF load: torch_checkpointing dedupes aliases by ``data_ptr()``, so only
      one of the wrappers gets loaded.
    - HF export: an MXFP8 export fails with "invalid python storage".
    - Native save and load work, because async staging keeps the wrapper
      (``new_empty`` is in ``_FSDP_SHARDED_OPS``). But the checkpoint pickles
      the private wrapper classes.

    All load and save paths unwrap, so torch_checkpointing only sees plain
    tensors.
    """

    def unwrap_tensor_shard(tensor: torch.Tensor) -> torch.Tensor:
        local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
        if not hasattr(local, "__get_tensor_shard__"):
            return tensor
        shard = local.__get_tensor_shard__(None)
        if not isinstance(tensor, DTensor):
            return shard
        return DTensor.from_local(
            shard,
            tensor.device_mesh,
            tensor.placements,
            run_check=False,
            shape=tensor.shape,
            stride=tensor.stride(),
        )

    return pytree.tree_map_only(
        torch.Tensor, unwrap_tensor_shard, _stateful_to_state_dict(states)
    )


# TODO: torch_checkpointing wraps checkpoint ids in Path(), which collapses the
# "//" of a URI, and a backend manager takes a single StorageConfig. So a path
# reaches it without its scheme, on a storage built from its protocol. Delete
# _split_uri, _backend_path, the URI branch of _storage_config and the
# path-segment check in __init__ once torch_checkpointing settles on
# scheme-preserving paths or per-path storage:
# https://github.com/meta-pytorch/torch_checkpointing/issues/12#issuecomment-6967273963
def _split_uri(path: str) -> tuple[str | None, str]:
    """Split a checkpoint path into its protocol and the path the backend uses.

    ``gs://bucket/run`` -> ``("gs", "bucket/run")``; a local path ->
    ``(None, path)``. The backend wraps every path in ``Path``, which would
    collapse the double slash of a URI, so the protocol travels in the storage
    config instead.
    """
    if not filesystem.is_remote(path):
        return None, path
    protocol, _, backend_path = path.partition("://")
    return protocol, backend_path


def _backend_path(path: str) -> str:
    return _split_uri(path)[1]


def _storage_config(path: str, *, file_write_direct_io: bool) -> StorageConfig:
    """Backend storage for ``path``.

    gs://bucket/run   -> FsspecStorageConfig(protocol="gs")
    /checkpoint/run   -> LocalFileSystemStorageConfig(use_direct_io=file_write_direct_io)
    """
    protocol, _ = _split_uri(path)
    if protocol is None:
        return LocalFileSystemStorageConfig(use_direct_io=file_write_direct_io)
    return FsspecStorageConfig(protocol=protocol)


def _init_subprocess_logging(
    structured_logger_init_fn: Callable[[], None],
    init_fn: Callable[..., None] | None,
    init_args: tuple[Any, ...],
) -> None:
    """Re-establish structured logging inside the async save subprocess.

    The subprocess does not inherit the parent's logging handlers, so its
    checkpoint records would otherwise be lost.
    """
    if init_fn is not None:
        init_fn(*init_args)

    structured_logger_init_fn()

    backend_logger = logging.getLogger(CHECKPOINTING_LOGGER_NAME)
    if backend_logger.level == logging.NOTSET and not backend_logger.isEnabledFor(
        logging.INFO
    ):
        backend_logger.setLevel(logging.INFO)


# TODO: torch_checkpointing writes one file per item, so write threads stop at the
# item count, and OPTIMIZER (2/3 of the bytes with Adam) is one stream. Split it
# into parts once the library can (a num_parts layout). If it can't, splitting
# OPTIMIZER by state name here works too, but changes TorchTitan's on-disk format.
def _item_specs() -> dict[str, ItemSpec]:
    resharder = DefaultResharder()
    return {
        MODEL: ItemSpec(
            requires_copy=True,
            resharder=resharder,
            required=False,
        ),
        OPTIMIZER: ItemSpec(
            requires_copy=True,
            resharder=resharder,
            required=False,
        ),
        EMA: ItemSpec(
            requires_copy=True,
            resharder=resharder,
            required=False,
        ),
    }


def _writer_config(
    *, use_barrier: bool, file_write_workers: int = 1
) -> CheckpointWriterConfig:
    return CheckpointWriterConfig(
        checkpoint_write_barrier_timeout_sec=_DEFAULT_BARRIER_TIMEOUT_SEC,
        file_write_max_threads=file_write_workers,
        barrier_config=(
            # Runs over the store the default process group already serves, so
            # no second store or port is needed.
            DefaultStoreBarrierConfig(
                timeout_barrier_init_sec=_DEFAULT_BARRIER_INIT_TIMEOUT_SEC
            )
            if use_barrier
            else None
        ),
    )


def _async_save_config(*, file_write_workers: int = 1) -> AsyncCheckpointSaverConfig:
    return AsyncCheckpointSaverConfig(
        writer_config=_writer_config(
            use_barrier=True, file_write_workers=file_write_workers
        ),
        staging_config=CheckpointStagerConfig(use_pinned_memory=True),
        wait_timeout_secs=_DEFAULT_BARRIER_TIMEOUT_SEC,
    )


def _sync_save_config(
    *, file_write_workers: int = 1, use_barrier: bool = True
) -> SyncCheckpointSaverConfig:
    return SyncCheckpointSaverConfig(
        writer_config=_writer_config(
            use_barrier=use_barrier, file_write_workers=file_write_workers
        ),
        wait_timeout_secs=_DEFAULT_BARRIER_TIMEOUT_SEC,
    )


def _is_fake_process_group() -> bool:
    return dist.is_initialized() and dist.get_backend() == "fake"


def _default_backend_config(
    save_config: CheckpointSaverConfig,
    *,
    storage_config: StorageConfig | None = None,
    items: dict[str, ItemSpec] | None = None,
    default: ItemSpec | None = _DEFAULT_ITEM_SPEC,
    subprocess_init_fn: Callable[..., None] | None = None,
    subprocess_init_args: tuple[Any, ...] = (),
    pre_finalize_callback: Callable[[CallbackArgs], None] | None = None,
) -> BackendCheckpointManager.Config:
    if isinstance(save_config, AsyncCheckpointSaverConfig):
        structured_logger_init_fn = sl.get_structured_logger_subprocess_init_fn()
        if structured_logger_init_fn is not None:
            subprocess_init_args = (
                structured_logger_init_fn,
                subprocess_init_fn,
                subprocess_init_args,
            )
            subprocess_init_fn = _init_subprocess_logging
    return BackendCheckpointManager.Config(
        items=_item_specs() if items is None else items,
        default=default,
        save=save_config,
        storage_config=storage_config,
        subprocess_init_fn=subprocess_init_fn,
        subprocess_init_args=subprocess_init_args,
        pre_finalize_callback=pre_finalize_callback,
        # A fake process group has no peers to write shards or join barriers, so
        # each process saves its own shards as a one-rank checkpoint.
        rank_info=(
            RankInfo(global_rank=0, global_world_size=1, role_rank=0, role_world_size=1)
            if _is_fake_process_group()
            else None
        ),
    )


class TorchCheckpointingManager(BaseCheckpointManager):
    """TorchTitan checkpoint manager backed by ``torch_checkpointing``.

    Each path is saved to and loaded from the storage its own scheme names:
    the local filesystem for a local path, fsspec storage for a URI such as
    ``gs://bucket/run``. So ``initial_load_path``, or the local
    ``hf_assets_path`` an HF initial load reads, may be on other storage than
    ``checkpointer.folder``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseCheckpointManager.Config):
        file_write_direct_io: bool = True
        """Open local checkpoint files for writing with O_DIRECT, which skips the
        page cache.

            True:   O_DIRECT where the filesystem accepts it, e.g. NFS.
                    ext4 and XFS fall back to buffered writes.
            False:  buffered writes, which are faster on NFS.

        Remote paths (gs://...) ignore it. torch_checkpointing doesn't fsync, so on
        a local disk a crash right after a save can lose data.
        """

        def __post_init__(self) -> None:
            BaseCheckpointManager.Config.__post_init__(self)
            # Async saves stage into pinned memory and write from a background
            # process; there is no threaded mode.
            if self.async_mode == "async":
                raise ValueError(
                    "TorchCheckpointingManager does not support async_mode='async'; "
                    "use 'disabled' or 'async_with_pinned_mem'."
                )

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
    ) -> None:
        self.save_future: Future[Any] | None = None
        self.purge_thread: threading.Thread | None = None

        self.folder = filesystem.join(base_folder, config.folder)
        if _is_fake_process_group():
            # Each process writes a one-rank checkpoint, so it needs its own
            # folder. The fake rank is unique per process, also under
            # real-PP/fake-SPMD, where each PP process has a distinct logical rank.
            self.folder = filesystem.join(self.folder, f"rank_{dist.get_rank()}")
            # The one-rank RankInfo makes the backend read rank 0's shards from a
            # native multi-rank checkpoint. HF loads reshard by the process group rank.
            if config.initial_load_path and not config.initial_load_in_hf:
                raise ValueError(
                    "A native checkpoint in checkpointer.initial_load_path cannot "
                    "be loaded under a fake process group. Use a Hugging Face "
                    "checkpoint instead."
                )
        # The backend wraps a path in Path(), which drops empty and "." segments,
        # while probes and retention use the URI as written. With such a segment
        # a save lands where a later resume does not look.
        for label, path in (
            ("checkpointer.folder", self.folder),
            ("checkpointer.initial_load_path", config.initial_load_path),
        ):
            if path and filesystem.is_remote(path):
                backend_path = _backend_path(path).removesuffix("/")
                if str(Path(backend_path)) != backend_path:
                    raise ValueError(
                        f"{label} ({path!r}) must not contain empty or '.' "
                        "path segments, such as '//' or '/./'."
                    )
        # fsspec expands glob characters in the path of a recursive delete, so
        # retention would delete what the pattern matches instead of the stale
        # checkpoint. The backend also refuses to commit a save to such a path.
        if filesystem.is_remote(self.folder) and any(c in self.folder for c in "*?["):
            raise ValueError(
                f"checkpointer.folder ({self.folder!r}) must not contain the "
                "glob characters '*', '?' or '['."
            )
        self._storage = FilesystemCheckpointStorage()
        self.interval = config.interval
        self._validate_extra_state_keys(extra_states)
        (
            model,
            self._resume_base_model_view,
            self._fresh_start_model_view,
        ) = self._build_model_views(model_parts, config)
        self.states = dict(extra_states)
        self.states.update(
            {
                MODEL: model,
                OPTIMIZER: optimizers,
                LR_SCHEDULER: lr_schedulers,
            }
        )
        if ema is not None:
            self.states[EMA] = ema

        self.load_only = config.load_only
        self.exclude_from_loading = config.exclude_from_loading
        self.initial_load_path = config.initial_load_path
        self.initial_load_model_only = config.initial_load_model_only
        self.initial_load_in_hf = config.initial_load_in_hf
        self.initial_load_in_hf_quantized = config.initial_load_in_hf_quantized
        self.enable_first_step_checkpoint = config.enable_first_step_checkpoint
        self.last_save_model_only = config.last_save_model_only
        self.last_save_in_hf = config.last_save_in_hf
        self.export_dtype = TORCH_DTYPE_MAP[config.export_dtype]
        self.keep_latest_k = config.keep_latest_k
        self.purge_exempt = (
            config.purge_exempt.build() if config.purge_exempt is not None else None
        )
        self.file_write_workers = config.file_write_workers
        self.file_write_direct_io = config.file_write_direct_io

        if self.load_only:
            save_config = _sync_save_config(
                use_barrier=False, file_write_workers=self.file_write_workers
            )
        elif config.async_mode == "disabled":
            save_config = _sync_save_config(file_write_workers=self.file_write_workers)
        else:
            save_config = _async_save_config(file_write_workers=self.file_write_workers)
        manager_config = _default_backend_config(
            save_config,
            storage_config=_storage_config(
                self.folder, file_write_direct_io=self.file_write_direct_io
            ),
        )
        self._manager_config = manager_config
        self._prewarmed = False

        self.sd_adapter = sd_adapter
        if self.last_save_in_hf and self.sd_adapter is None:
            raise ValueError(
                "checkpointer.last_save_in_hf is True, but sd_adapter is not provided."
            )
        self._validate_hf_export(model_parts, last_save_in_hf=self.last_save_in_hf)

        self._manager = self._manager_config.build()

        if self.keep_latest_k > 0:
            self.purge_queue: queue.Queue[str | None] = queue.Queue()
            self.purge_thread = threading.Thread(
                target=purge_thread,
                args=(self.purge_queue, self._storage.remove),
                daemon=True,
            )
            self.purge_thread.start()

        logger.info(
            "Checkpointing active. Checkpoints will be loaded from and saved "
            f"to {self.folder}"
        )

    def __del__(self) -> None:
        # __init__ can fail before the backend manager is built. In that case,
        # this object owns no backend resources to close.
        if hasattr(self, "_manager"):
            self.close()

    def _load_checkpoint(
        self,
        states: dict[str, Any],
        checkpoint_id: str,
        *,
        from_hf: bool,
        from_quantized: bool,
    ) -> None:
        if from_quantized:
            raise ValueError(
                "TorchCheckpointingManager does not support loading "
                "quantized Hugging Face checkpoints."
            )
        if from_hf and self.sd_adapter is None:
            raise ValueError(
                "checkpoint.initial_load_in_hf is True, but sd_adapter "
                "is not provided."
            )

        is_valid_checkpoint = (
            self._is_hf_checkpoint(checkpoint_id, MODEL)
            if self.sd_adapter is not None and from_hf
            else self._is_resumable_checkpoint(checkpoint_id)
        )
        if not is_valid_checkpoint:
            raise ValueError(
                f"Checkpoint {checkpoint_id!r} is not a supported "
                "torch_checkpointing checkpointer."
            )
        # strict: the backend defaults to skipping anything the checkpoint does
        # not carry, which would silently leave parameters at their initialized
        # values and resume from a model that is not the one that was saved.
        # exclude_from_loading is applied by _states_to_load, so anything still
        # in `states` here is genuinely required.
        state_dict = _unwrap_tensor_shards(states)
        if from_hf:
            assert self.sd_adapter is not None
            # TODO: Load exports named after another item, e.g. diffusers' Flux
            # writes diffusion_pytorch_model.safetensors.index.json.
            item_key = MODEL
            hf_state = self.sd_adapter.to_hf(state_dict[MODEL])
            model_spec = self._manager_config.items[MODEL]
            hf_model_spec = ItemSpec(
                requires_copy=model_spec.requires_copy,
                layout=model_spec.layout,
                resharder=model_spec.resharder,
                required=model_spec.required,
            )
            hf_manager = _default_backend_config(
                _sync_save_config(
                    use_barrier=False, file_write_workers=self.file_write_workers
                ),
                storage_config=_storage_config(
                    checkpoint_id, file_write_direct_io=self.file_write_direct_io
                ),
                items={item_key: hf_model_spec},
                default=None,
            ).build()
            try:
                hf_manager.load(
                    _backend_path(checkpoint_id),
                    into={item_key: hf_state},
                    # Covers only the weights to_hf maps. Parameters an export
                    # does not carry, such as new LoRA adapters, are not in
                    # hf_state and keep their initialized values.
                    strict=True,
                    metadata_format=HuggingFaceSafetensorsDistributedMetadataFormat,
                )
            finally:
                hf_manager.close()
            states[MODEL].load_state_dict(self.sd_adapter.from_hf(hf_state))
        else:
            # An initial_load_path may be on other storage than the folder,
            # which the folder's manager cannot read.
            manager = self._manager
            if _split_uri(checkpoint_id)[0] != _split_uri(self.folder)[0]:
                manager = _default_backend_config(
                    _sync_save_config(
                        use_barrier=False, file_write_workers=self.file_write_workers
                    ),
                    storage_config=_storage_config(
                        checkpoint_id, file_write_direct_io=self.file_write_direct_io
                    ),
                ).build()
            try:
                loaded = manager.load(
                    _backend_path(checkpoint_id), into=state_dict, strict=True
                )
            finally:
                if manager is not self._manager:
                    manager.close()
            for key, target in states.items():
                if isinstance(target, Stateful):
                    target.load_state_dict(state_dict[key])
                elif loaded[key] is not target:
                    raise TypeError(
                        f"Cannot restore non-Stateful checkpoint state {key!r} of type "
                        f"{type(target).__name__}"
                    )

    def _save(self, curr_step: int, last_step: bool = False) -> bool:
        should_save = self._should_save(curr_step, last_step)
        # Prewarm on a step we are not saving, so the first real save does not
        # pay for pinned-buffer allocation.
        if not should_save and self._should_prewarm():
            self._manager.prewarm_staging(_unwrap_tensor_shards(self.states))
            self._prewarmed = True
        if not should_save:
            return False

        sl.add_step_tag("checkpoint_save")
        # The backend stamps its own events from this context and carries it
        # into the async save subprocess, so without it every forwarded backend
        # metric reports step=None.
        checkpoint_logging_context.update(step=curr_step)
        self.maybe_wait_for_saving()
        # Preserve the published and staging directories of this and later steps.
        self._purge_stale_checkpoints(
            saving_step=curr_step,
            staging_dir_prefix=(
                self._manager_config.save.writer_config.temp_dir_prefix
            ),
        )

        if last_step:
            self._save_last_step(curr_step)
        else:
            self.save_future = self._manager.save(
                _backend_path(self._create_checkpoint_id(curr_step)),
                _unwrap_tensor_shards(self.states),
            )
            self._prewarmed = True

        return True

    def _is_resumable_checkpoint(self, checkpoint_dir: str) -> bool:
        """Whether automatic loading may select ``checkpoint_dir``.

        Unlike ``_is_valid_checkpoint``, this excludes final Hugging Face exports.
        Hugging Face checkpoint loading has not landed in torch_checkpointing yet,
        so automatic loading cannot select those exports.
        """
        # TODO: On a flat (non-HNS) GCS bucket the commit rename copies each
        # object and is not atomic, so a preempted commit can leave a step-N that
        # has metadata.pkl but not all of its shards, and this accepts it. Fixed
        # once torch_checkpointing's fsspec backend moves metadata.pkl last:
        # https://github.com/meta-pytorch/torch_checkpointing/issues/17
        return self._storage.isfile(
            filesystem.join(checkpoint_dir, TORCH_CHECKPOINTING_METADATA_FILE_NAME)
        )

    def _is_hf_checkpoint(self, checkpoint_dir: str, item_key: str) -> bool:
        return any(
            self._storage.isfile(
                filesystem.join(checkpoint_dir, template.format(item_key=item_key))
            )
            for template in (
                HF_SAFETENSORS_INDEX_FILE_TEMPLATE,
                "{item_key}.safetensors",
            )
        )

    def _is_valid_checkpoint(self, checkpoint_dir: str) -> bool:
        # Either published layout counts as valid:
        #
        #   step-3/                     step-5/  (HF export)
        #   ├── metadata.pkl            ├── model.safetensors.index.json
        #   ├── model_0.pt              ├── model-00001-of-00002.safetensors
        #   ├── model_1.pt              ├── model-00002-of-00002.safetensors
        #   ├── optimizer_0.pt          └── sharded/
        #   └── optimizer_1.pt              ├── metadata.pkl
        #                                   ├── model_0.safetensors
        #                                   └── model_1.safetensors
        #
        # Without the HF shape, a finished export looks abandoned and
        # retention deletes it on the next run.
        # Final model-only saves go under exports/, which retention does
        # not scan, so an HF step-N here is an HF seed checkpoint (step-0)
        # or an export left by an older TorchTitan version.
        # Exports this checkpointer writes are named after MODEL.
        return self._is_resumable_checkpoint(checkpoint_dir) or self._is_hf_checkpoint(
            checkpoint_dir, MODEL
        )

    def _should_purge(self) -> bool:
        # Under a fake process group, each process is the only writer of its own
        # rank_<r> folder, so each one runs its own retention.
        if _is_fake_process_group():
            return self.keep_latest_k > 0 and self._storage.isdir(self.folder)
        return super()._should_purge()

    def _maybe_wait_for_staging(self) -> None:
        # BaseCheckpointManager.close() calls this to wait for in-flight staging.
        # If _save_last_step already closed the backend manager, that close drained
        # staging but left this lock usable, so acquiring it here cannot hang.
        with self._manager.lock():
            pass

    def _wait_for_saving(self) -> None:
        # Clear the active save before waiting so close() does not retry a failure.
        save_future = self.save_future
        assert save_future is not None
        self.save_future = None
        save_future.result(timeout=self._manager_config.save.wait_timeout_secs)

    def _close(self) -> None:
        try:
            self.maybe_wait_for_saving()
        finally:
            try:
                if self.purge_thread is not None and self.purge_thread.is_alive():
                    self.purge_queue.put(None)
                    self.purge_thread.join()
            finally:
                # _save_last_step may already have closed the manager; the
                # backend's close() returns immediately when it has.
                self._manager.close()

    def _save_last_step(self, curr_step: int) -> None:
        checkpoint_id = self._create_last_step_id(curr_step)
        if self.last_save_model_only:
            model = self._full_model()
            model_state = export_state_dict(
                model.state_dict(), dtype=self.export_dtype, model_parts=model.model
            )
            states: dict[str, Any] = {MODEL: model_state}
            logger.info(
                f"Saving a model only checkpoint in {self.export_dtype} "
                f"at last step, step {curr_step}, to {checkpoint_id}."
            )
        else:
            states = self.states
            logger.info(f"Saving a full checkpoint at last step, step {curr_step}.")

        # The final save must land before the process exits, so retire the
        # training manager, which may be async, and write synchronously through
        # a fresh one.
        self._manager.close()
        storage_config = self._manager_config.storage_config
        input_checkpoint_id = checkpoint_id
        item_specs: dict[str, ItemSpec] | None = None
        pre_finalize_callback: Callable[[CallbackArgs], None] | None = None
        if self.last_save_in_hf:
            assert self.sd_adapter is not None
            states = {MODEL: self.sd_adapter.to_hf(states[MODEL])}
            # Ranks write safetensors shards into a nested directory; the
            # pre-finalize callback consolidates them up into checkpoint_id, so
            # the published checkpoint is HF-layout rather than sharded.
            input_checkpoint_id = filesystem.join(checkpoint_id, "sharded")
            item_specs = _item_specs()
            model_spec = item_specs[MODEL]
            item_specs[MODEL] = ItemSpec(
                requires_copy=model_spec.requires_copy,
                layout=LayoutInfo(
                    f"{MODEL}_{{rank}}.safetensors",
                    SafetensorsSerialization(),
                ),
                resharder=model_spec.resharder,
                required=model_spec.required,
            )
            fqn_to_index_mapping = self.sd_adapter.fqn_to_index_mapping
            hf_storage_config = _storage_config(self.folder, file_write_direct_io=False)
            output_dir = _backend_path(checkpoint_id)

            # The backend invokes the callback after each rank finishes writing
            # but before the write barrier and the atomic rename of the
            # temp dir to its final path, passing the directory the shards
            # were actually written to. Consolidation repacks the per-rank
            # shards into HF-layout files in the checkpoint directory.
            def pre_finalize_callback(args: CallbackArgs) -> None:  # noqa: F811
                # Need all ranks to finish writing before any rank starts consolidating
                if dist.is_initialized():
                    dist.barrier()
                consolidate_hf_safetensors_checkpoint(
                    args.path,
                    output_dir=output_dir,
                    item_key=MODEL,
                    fqn_to_index_mapping=fqn_to_index_mapping,
                    storage_config=hf_storage_config,
                )

        manager_config = _default_backend_config(
            _sync_save_config(file_write_workers=self.file_write_workers),
            storage_config=storage_config,
            items=item_specs,
            pre_finalize_callback=pre_finalize_callback,
        )
        manager = manager_config.build()
        try:
            manager.save(
                _backend_path(input_checkpoint_id),
                _unwrap_tensor_shards(states),
            )
        finally:
            manager.close()
        GarbageCollector.collect("GC collection invoked by checkpointer.")

    def _should_prewarm(self) -> bool:
        # Only async saves stage into pinned buffers.
        return not self._prewarmed and isinstance(
            self._manager_config.save, AsyncCheckpointSaverConfig
        )
