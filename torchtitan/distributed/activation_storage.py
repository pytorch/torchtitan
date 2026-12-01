# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Saved-tensor hooks for the activations remat retains for backward.

``ActivationRematConfig.apply`` installs an ``ActivationStorageManager`` on a
model part when its policy moves retained tensors. Each call of a transformer
block is one group: forward hooks on the block install torch_remat saved-tensor
hooks around its remat checkpoint, so ``pack`` sees exactly what the checkpoint
keeps for backward, with its kind and save region.

The manager decides, per storage, whether a retained tensor stays as it is or
goes to a storage backend, and at unpack rebuilds each saved view from the
backend's copy of the whole storage. It knows nothing about streams or copies:
the backend owns which storages it takes, when they move and when they come
back. The only backend is CPU offload (activation_offload.py). See
torchtitan/distributed/ACTIVATION_REMAT.md for the saved-tensor hook contract.
"""

import contextlib
import functools
import logging
import weakref
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import torch
import torch.nn as nn
import torch_remat as remat
from torch.utils._python_dispatch import is_traceable_wrapper_subclass
from torch.utils._pytree import tree_flatten

from torchtitan.distributed.activation_offload import ActivationCpuOffload
from torchtitan.models.base.module import Module

if TYPE_CHECKING:
    from torchtitan.distributed.activation_remat import (
        ActivationRematConfig,
        BlockRematPolicy,
    )


logger = logging.getLogger(__name__)

# Smaller storages stay on GPU: routing metadata, loss scalars, attention
# log-sum-exps. Offloading them saves no measurable memory (43 MiB per forward
# on Qwen3 30B-A3B, out of 15.5 GB offloaded) for many small copies.
_MIN_STORED_BYTES = 1 << 20


@dataclass
class SavedActivationStats:
    """Byte counts for one forward of one model part."""

    # GPU storage pinned by saved tensors kept on GPU, by reason. Each storage
    # counts once, at its real size: an expanded or sliced view pins its
    # storage, not its logical size.
    skipped_bytes: dict[str, int] = field(default_factory=dict)
    _skipped_storages: set[int] = field(default_factory=set)


@dataclass(eq=False)
class SaveGroup:
    """The storages stored by one call of one transformer block."""

    module_fqn: str
    # Storages of the block's parameters during this call, including the
    # inner tensors of subclass parameters, which are never stored (see
    # _store_or_keep). Collected when the group opens, after FSDP2's
    # pre-forward hook has unsharded them.
    parameter_storages: set[int]
    # The backend's record of each stored storage, keyed by storage pointer
    # so repeated saves share one record.
    storages: dict[int, Any] = field(default_factory=dict)
    # Storages a save of this call kept on GPU because its region was not
    # selected. Storing another save of them would free nothing.
    kept_storages: set[int] = field(default_factory=set)


@dataclass(frozen=True, eq=False)
class _StoredView:
    """The payload autograd holds in place of one stored tensor: where the
    tensor sits in its stored storage."""

    # The backend's record of the whole storage.
    storage: Any
    dtype: torch.dtype
    size: torch.Size
    stride: tuple[int, ...]
    # In elements of ``dtype``, as Tensor.storage_offset() reports it.
    storage_offset: int | torch.SymInt
    # The saved tensor and its version when saved, for the in-place check
    # (see _check_version). A weak reference, so the payload never keeps the
    # GPU storage alive.
    tensor_ref: weakref.ReferenceType[torch.Tensor]
    version: int


@dataclass(frozen=True, eq=False)
class _KeptTensor:
    """The payload autograd holds for a save kept on GPU, with its version
    when saved, for the in-place check (see _check_version)."""

    tensor: torch.Tensor
    version: int


class ActivationStorageManager:
    """Saved-tensor hooks for the transformer blocks of one model part.

    Installed by ``ActivationRematConfig.apply`` when the policy offloads
    anything; the forward hooks it registers keep it alive. Registers forward
    hooks on the model part and, at its first forward, on every transformer
    block under it that ``apply`` checkpointed: the decoder blocks, and those
    of any encoder within it. Each block's forward runs under this manager's
    saved-tensor hooks, and the block's remat policy chooses what is stored.

    Diagnostics: ``forward_stats`` holds the byte counts of the latest forward
    (logged after the first one).
    """

    def __init__(self, model_part: nn.Module, *, remat_config: "ActivationRematConfig"):
        self._cpu_offload = ActivationCpuOffload(model_part)
        # The group whose block forward is running, and its saved-tensor
        # hooks: the block's pre-hook enters them and its post-hook exits
        # them, so they cannot be one ``with`` statement.
        self._current_group: SaveGroup | None = None
        self._current_hooks = contextlib.ExitStack()
        # Storages of this model-part forward's inputs. The caller (e.g. a
        # pipeline stage) retains them, so storing them would free nothing.
        self._model_part_input_storages: set[int] = set()
        # Stats of the latest (or in-progress) forward of this model part.
        self.forward_stats = SavedActivationStats()
        self._logged_summary = False
        self._remat_config = remat_config
        # Which retained tensors each hooked block stores; empty until the
        # first forward hooks the blocks.
        self._block_policies: dict[str, "BlockRematPolicy"] = {}
        model_part.register_forward_pre_hook(
            self._model_part_pre_forward, with_kwargs=True
        )
        model_part.register_forward_hook(self._model_part_post_forward)

    def _hook_blocks(self, model_part: nn.Module) -> None:
        """Hook every block under ``model_part`` that apply checkpointed.

        Runs at the first forward, after apply has run for the model part.
        That is after fully_shard, so the post-hook is prepended to run before
        FSDP2's (which reshards); the pre-hook runs after FSDP2's either way,
        since FSDP2 prepends its.
        """
        blocks = [
            (module._remat_block_fqn, module)
            for module in model_part.modules()
            if isinstance(module, Module) and module._remat_block_fqn
        ]
        logger.info(
            "Activation storage hooked %d transformer blocks: %s",
            len(blocks),
            ", ".join(fqn for fqn, _ in blocks),
        )
        for fqn, block in blocks:
            self._block_policies[fqn] = self._remat_config.block_policy(fqn)
            block.register_forward_pre_hook(
                functools.partial(self._group_pre_forward, fqn)
            )
            # always_call: exit the saved-tensor hooks even if forward raises.
            block.register_forward_hook(
                self._group_post_forward, prepend=True, always_call=True
            )

    # ------------------------------------------------------------ forward
    def _group_pre_forward(self, fqn: str, module: nn.Module, args: Any) -> None:
        """Block pre-forward hook: open the block's group and enter the
        saved-tensor hooks, so ``_pack`` sees the block's saves."""
        # Under remat, the checkpoint's replay in backward calls the block's
        # forward again; that replay saves nothing to store.
        if not torch.is_grad_enabled() or remat.is_recomputing():
            return
        assert (
            self._current_group is None
        ), f"transformer block {fqn} started inside {self._current_group.module_fqn}"
        group = SaveGroup(
            module_fqn=fqn, parameter_storages=_parameter_storages(module)
        )
        self._current_group = group
        # capture_context snapshots the group where a tensor is produced; see
        # _store_or_keep for why a save remat defers must still land in it.
        self._current_hooks.enter_context(
            remat.saved_tensors_hooks(
                self._pack, self._unpack, capture_context=lambda: group
            )
        )

    def _group_post_forward(self, module: nn.Module, args: Any, output: Any) -> None:
        """Block post-forward hook: close the group's saved-tensor hooks."""
        group = self._current_group
        # No group was opened: grad disabled, or remat's replay.
        if group is None:
            return
        self._current_hooks.close()
        self._current_group = None

    def _model_part_pre_forward(
        self, module: nn.Module, args: Any, kwargs: Any
    ) -> None:
        """Model-part pre-forward hook: hook the blocks at the first forward,
        reset the per-forward state and record the model part's input
        storages, which are never stored."""
        if not self._block_policies:
            self._hook_blocks(module)
        self._model_part_input_storages = {
            t.untyped_storage().data_ptr()
            for t in tree_flatten((args, kwargs))[0]
            if isinstance(t, torch.Tensor)
        }
        self.forward_stats = SavedActivationStats()

    def _model_part_post_forward(
        self, module: nn.Module, args: Any, output: Any
    ) -> None:
        """Model-part post-forward hook: log the first forward's stats."""
        if not self._logged_summary and torch.is_grad_enabled():
            self._logged_summary = True
            self._log_first_forward_summary()

    def _log_first_forward_summary(self) -> None:
        logger.info(
            "Activation storage, first forward of this model part: kept on GPU %s",
            {
                k: f"{v / 2**20:.1f} MiB"
                for k, v in self.forward_stats.skipped_bytes.items()
            },
        )

    def _pack(self, tensor: torch.Tensor) -> Any:
        packed = self._store_or_keep(tensor)
        if packed is tensor:
            return _KeptTensor(tensor, tensor._version)
        return packed

    def _store_or_keep(self, tensor: torch.Tensor) -> Any:
        """Return a ``_StoredView`` for a tensor to store, or the tensor
        itself to keep it on GPU."""
        info = remat.current_saved_tensor_info()
        group = self._current_group
        if group is None:
            return tensor
        # A save region's output is packed only once a consumer needs it for
        # backward, so remat may defer its pack past the region; it then
        # passes the group captured where the output was produced
        # (info.context), while self._current_group is the consumer's block.
        # In the same block the two agree. A consumer in a later block would
        # need the producer's group, which the backend already closed when
        # its block's forward returned (for offload, it recorded the group's
        # copy_done_event: a copy queued now runs after that event, so the
        # group's free point would drop the GPU storage while the copy still
        # reads it). Filing it under the consumer's group instead would store
        # it under another block's policy and schedule.
        #
        # This is unlikely because of how remat applies to transformer
        # blocks: each block is one checkpoint, and its save regions
        # (attention, MLP projections) are consumed inside it. The block's
        # output is the residual add, outside any region, and reaches the
        # next block as that block's checkpoint input, not as a deferred
        # region output. Raise rather than guess if a model breaks this.
        assert info.context is None or info.context is group, (
            f"a save produced in {info.context.module_fqn} was deferred to "
            f"{group.module_fqn}; save groups do not support saves deferred "
            "across transformer blocks"
        )
        kind = info.kind
        if type(tensor) is not torch.Tensor or tensor.device.type != "cuda":
            # A subclass parameter (FSDP2's unsharded MXFP8 weight) is a weight,
            # not a retained activation: all its storages are parameter storages.
            if _storages(tensor).issubset(group.parameter_storages):
                return tensor
            return self._skip(tensor, "not a plain CUDA tensor")
        policy = self._block_policies[group.module_fqn]
        storage_ptr = tensor.untyped_storage().data_ptr()
        if kind is remat.SavedTensorKind.CHECKPOINT_INPUT:
            if not tensor.requires_grad:
                return tensor
            region = "block input"
        elif info.region is None:
            region = None
        else:
            region = info.region
        # An already-stored storage is stored for every save of it. A tensor
        # retained for recomputation (recompute_needs_tensor), not by a save
        # region, is never stored; large ones show up in the summary.
        selected = storage_ptr in group.storages or (
            region is not None and self._cpu_offload.selects(region, policy)
        )
        if region is None:
            region = "outside any region"
        if not selected:
            group.kept_storages.add(storage_ptr)
            return self._skip(tensor, f"{region} not selected")
        if storage_ptr in group.kept_storages:
            return self._skip(tensor, "storage kept on GPU by another save")
        if storage_ptr in self._model_part_input_storages:
            return self._skip(tensor, "model-part input")
        storage = tensor.untyped_storage()
        # Never store a parameter: it frees nothing (the module holds it),
        # and under FSDP2 an async D2H copy would race reshard freeing the
        # unsharded storage. A save region that uses a weight internally
        # keeps it for backward; the nn.Parameter itself is declined above as
        # not a plain tensor, and plain-tensor aliases of its storage (a view,
        # a TP weight's local tensor, the MXFP8 qdata and scales that MXFP8
        # Dist-MoE saves) are caught here.
        if storage.data_ptr() in group.parameter_storages:
            return tensor
        if storage.nbytes() < _MIN_STORED_BYTES:
            return self._skip(tensor, "smaller than 1 MiB")
        # Store the whole storage, even for a partial view: other saves
        # often view the rest (e.g. q, k and v slices of a fused QKV output),
        # and only once all are stored does dropping the GPU copy free it.
        stored = group.storages.get(storage.data_ptr())
        if stored is None:
            stored = self._cpu_offload.store(storage, kind, region)
            group.storages[storage.data_ptr()] = stored
        return _StoredView(
            stored,
            tensor.dtype,
            tensor.size(),
            tensor.stride(),
            tensor.storage_offset(),
            weakref.ref(tensor),
            tensor._version,
        )

    def _skip(self, tensor: torch.Tensor, reason: str) -> torch.Tensor:
        stats = self.forward_stats
        if type(tensor) is torch.Tensor:
            storage = tensor.untyped_storage()
            if storage.data_ptr() in stats._skipped_storages:
                return tensor
            stats._skipped_storages.add(storage.data_ptr())
            nbytes = storage.nbytes()
        else:
            nbytes = tensor.nbytes
        stats.skipped_bytes[reason] = stats.skipped_bytes.get(reason, 0) + nbytes
        return tensor

    # ----------------------------------------------------------- backward
    def _unpack(self, packed: Any) -> torch.Tensor:
        if isinstance(packed, _KeptTensor):
            _check_version(packed.tensor, packed.version)
            return packed.tensor
        assert isinstance(packed, _StoredView)
        tensor = packed.tensor_ref()
        if tensor is not None:
            _check_version(tensor, packed.version)
        # The backend's copy holds the whole storage, so the saved tensor is
        # the same view of it as of the original.
        return (
            self._cpu_offload.load(packed.storage)
            .view(packed.dtype)
            .as_strided(packed.size, packed.stride, packed.storage_offset)
        )


def _check_version(tensor: torch.Tensor, saved_version: int) -> None:
    """Raise autograd's error for a saved tensor modified in place since it
    was saved.

    Autograd checks a saved tensor's version when backward reads it, but
    skips the check for tensors that saved-tensor hooks pack; pack records
    the version and unpack runs the check here instead. A stored tensor
    is checked only while something still references it; once it is gone,
    nothing can modify it through it.
    """
    if tensor._version != saved_version:
        raise RuntimeError(
            "one of the variables needed for gradient computation has been "
            f"modified by an inplace operation: [{tensor.type()} "
            f"{list(tensor.shape)}] is at version {tensor._version}; expected "
            f"version {saved_version} instead. Activation storage's "
            "saved-tensor hooks bypass autograd's own check of this."
        )


def _storages(tensor: torch.Tensor) -> set[int]:
    """Storage pointers of ``tensor``, or of a wrapper subclass's inner
    tensors (a DTensor's local tensor, FSDP2's unsharded MXFP8 operands),
    which have no storage of their own."""
    if not is_traceable_wrapper_subclass(tensor):
        return {tensor.untyped_storage().data_ptr()}
    inner_names, _ = tensor.__tensor_flatten__()
    return set().union(*(_storages(getattr(tensor, name)) for name in inner_names))


def _parameter_storages(module: nn.Module) -> set[int]:
    return set().union(*(_storages(p) for p in module.parameters()))
