# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from typing import cast, Literal, TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn as nn
from torch._C._distributed_c10d import ErrorType
from torch.distributed._composable.fsdp.fully_shard import FSDPModule
from torch.distributed.distributed_c10d import GroupName, ReduceOp
from torch.distributed.tensor import DTensor

from torchtitan.config import Configurable

logger = logging.getLogger(__name__)


if importlib.util.find_spec("torchft") is not None:
    import torchft

    if TYPE_CHECKING:
        from torchft import local_sgd

    has_torchft = True
else:
    has_torchft = False


def _default_backend() -> str:
    """The default c10d backend of the available accelerator, or "gloo" without one."""
    # Without check_available, a build for an accelerator reports it also on a
    # host that has none.
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is None:
        return "gloo"
    return dist.get_default_backend_for_device(accelerator.type)


class NativeProcessGroup(Configurable):
    """A native PyTorch process group across the replica groups, for
    torchft.Manager(pg=...), created with enable_reconfigure=True.

    Rank r of every replica group joins the same group, so its initial rank is
    the replica ID and its initial size the number of replica groups. Like
    torchft's own process groups, it lives until the process exits.

    TODO(https://github.com/pytorch/pytorch/issues/210709): c10d has no public
    API to create a group whose members come from separate launches, so this
    one is assembled from private c10d names. Replace them with
    torch.distributed._new_reconfigurable_group once it lands.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        store_host: str
        """
        Host of a TCPStore that every replica group reaches. It must stay up
        for the whole job and serves one job and one Lighthouse; see the README.
        """

        store_port: int
        """Port of that TCPStore."""

        backend: str | None = None
        """
        A c10d backend whose Backend supports reconfigure, e.g. "gloo",
        "nccl2", or an out-of-tree backend. None (the default): the default
        backend of the available accelerator, or "gloo" without one.
        """

    def __init__(
        self, config: Config, *, replica_id: int, group_size: int, timeout: timedelta
    ) -> None:
        name = (config.backend or _default_backend()).lower()
        # Loads a backend exposed through the torch.distributed.backends entry
        # point, which registers on first use.
        dist.Backend._ensure_backend_registered(name)
        plugin = dist.Backend._plugins[name.upper()]

        rank, world_size = dist.get_rank(), dist.get_world_size()
        store = dist.PrefixStore(
            f"torchtitan_ft_native/{rank}",
            dist.TCPStore(
                config.store_host,
                config.store_port,
                is_master=False,
                wait_for_workers=False,
                timeout=timeout,
            ),
        )
        from torch._C._distributed_c10d import _DistributedBackendOptions, Backend

        pg = dist.ProcessGroup(store, replica_id, group_size)
        opts = _DistributedBackendOptions()
        opts.store = store
        opts.group_rank = replica_id
        opts.group_size = group_size
        opts.timeout = timeout
        opts.group_id = GroupName(f"torchtitan_ft_native_{name}")
        opts.global_ranks_in_group = [r * world_size + rank for r in range(group_size)]
        opts.process_group = pg
        opts.enable_reconfigure = True
        # Creators registered with extended_api=True, as PyTorch's own are,
        # return a c10d Backend.
        backend = cast(Backend, plugin.creator_fn(opts, None))
        if not backend.supports_reconfigure:
            raise ValueError(
                f"c10d backend {name!r} does not support reconfigure; set "
                "fault_tolerance.process_group.backend to one that does"
            )
        backend_type = dist.Backend.backend_type_map.get(
            name, dist.ProcessGroup.BackendType.CUSTOM
        )
        for device in dist.Backend.backend_capability[name]:
            pg._register_backend(torch.device(device), backend_type, backend)
        pg._set_default_backend(backend_type)
        pg._set_group_name(opts.group_id)
        pg._set_group_desc("torchtitan_ft_native")
        logger.info(
            "Created the native TorchFT process group: backend=%s, replica %d of %d",
            name,
            replica_id,
            group_size,
        )
        self.pg = pg


class TorchFTManager(Configurable):
    # The timeout of the Manager's process group, which allreduce_gradients
    # waits each all-reduce with. Set by __init__ when TorchFT is enabled; a
    # subclass that replaces __init__ must set it too.
    _process_group_timeout: timedelta

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        enable: bool = False
        """
        Enable TorchFT integration. When TorchFT is enabled, HSDP will be used.
        Also, fault_tolerance.data_parallel_replicate_degree should be 1 and
        fault_tolerance.group_size controls the maximum
        replicate group size as the replicate group size is dynamic.
        Note that this is still an experimental feature.
        """

        process_group: Literal["gloo", "nccl"] | NativeProcessGroup.Config = "gloo"
        """
        The process group for fault tolerance: "gloo" or "nccl" for torchft's
        ProcessGroupGloo or ProcessGroupNCCL, or a NativeProcessGroup.Config for
        a native PyTorch process group (see torchft's "Native reconfiguration").
        """

        process_group_timeout_ms: int = 10000
        """
        The process group will abort if operations don't succeed within this duration.
        Note: This currently only works with the gloo process group or a native
        process group.
        """

        timeout_ms: int = 60000
        """
        Timeout for torchft manager operations, including process group
        reconfiguration. Keep it below comm.train_timeout_seconds: a rank blocked
        in reconfiguration stops issuing its intra-replica collectives, so its
        peers' watchdog aborts the replica if this timeout is longer. It also
        bounds checkpoint transfer during recovery, so leave room for that.
        TORCHFT_TIMEOUT_SEC overrides it.
        """

        replica_id: int = 0
        """The TorchFT replica ID of this run."""

        group_size: int = 0
        """
        The number of TorchFT replicate groups. This number will be used for
        dataloader to split the dataset across the replicate groups and FSDP
        dimension
        """

        min_replica_size: int = 1
        """The minimum number of FT replica for each step."""

        max_retries: int | None = 10
        """
        With a per-step quorum, once a replica group has failed max_retries
        commit votes in a row, TorchFT's Manager raises on its next failed
        vote, so a group that cannot commit exits instead of retrying the step
        forever. None retries without a bound. The default matches
        TorchFTOptim.MAX_CONSECUTIVE_NON_FINITE_STEPS. Not applied with
        semi_sync_method, whose training continues past a failed sync.
        """

        init_sync: bool = True
        """
        Passed to torchft.Manager(init_sync=...). True: at TorchFT's step 0
        the replica groups load the train state of one source group. False
        skips that transfer, so every replica group must start from identical
        weights: the same checkpoint, or the same debug.seed (the default None
        draws a different seed in each group). Groups that fall behind later
        still heal. Every replica group must use the same value.
        """

        semi_sync_method: str | None = None
        """
        The algorithm to use for semi-sync training. Currently, only "local_sgd" and "diloco" from
        torchft are supported
        (https://github.com/pytorch/torchft/blob/360c5c534bdeac959507e9d238ba9f3902d3fda9/torchft/local_sgd.py#L41)
        """

        use_async_quorum: bool = True
        """
        Whether to run the quorum asynchronously, in the background of the step.
        When False, the step blocks until the quorum, including any state export
        or load it performs for healing, completes before the forward and
        backward passes run. This serializes the quorum with training but keeps
        the state export from overlapping the model's forward pass.

        This is ignored when semi_sync_method is set, since semi-sync training
        manages the quorum through its own synchronization hooks and always
        requires a synchronous quorum.
        """

        def __post_init__(self) -> None:
            Configurable.Config.__post_init__(self)
            if self.max_retries is not None and self.max_retries < 0:
                raise ValueError(
                    "fault_tolerance.max_retries must be None or at least 0, "
                    f"not {self.max_retries}."
                )
            if (
                self.enable
                and isinstance(self.process_group, NativeProcessGroup.Config)
                and not 0 <= self.replica_id < self.group_size
            ):
                raise ValueError(
                    "a native process group needs 0 <= replica_id < group_size, "
                    f"got replica_id={self.replica_id} group_size={self.group_size}"
                )

    def __init__(
        self,
        config: Config,
    ) -> None:
        if not config.enable:
            self._manager = None
            return

        if not has_torchft:
            raise ImportError("torchft is not installed. Please install it.")

        process_group_timeout = timedelta(milliseconds=config.process_group_timeout_ms)
        if isinstance(config.process_group, NativeProcessGroup.Config):
            pg = config.process_group.build(
                replica_id=config.replica_id,
                group_size=config.group_size,
                timeout=process_group_timeout,
            ).pg
        elif config.process_group == "gloo":
            pg = torchft.ProcessGroupGloo(timeout=process_group_timeout)
        elif config.process_group == "nccl":
            pg = torchft.ProcessGroupNCCL(timeout=process_group_timeout)
        else:
            raise ValueError(f"Unsupported process group: {config.process_group}")

        # If the training method is specific, then the quorum should be synchronous
        self.use_async_quorum = config.semi_sync_method is None

        self._manager = torchft.Manager(
            pg=pg,
            min_replica_size=config.min_replica_size,
            max_retries=config.max_retries if self.use_async_quorum else None,
            init_sync=config.init_sync,
            load_state_dict=None,
            state_dict=None,
            use_async_quorum=config.use_async_quorum and self.use_async_quorum,
            replica_id=f"torchtitan_ft_{config.replica_id}",
            timeout=timedelta(milliseconds=config.timeout_ms),
        )
        self.group_size = config.group_size
        self.replica_id = config.replica_id
        self._process_group_timeout = process_group_timeout

        if self.use_async_quorum:
            self.replicate_pg = torchft.process_group.ManagedProcessGroup(self._manager)
            self.replicate_pg.register("dp_replicate")

    @property
    def enabled(self) -> bool:
        return self._manager is not None

    @property
    def manager(self) -> "torchft.Manager":
        assert self._manager is not None
        return self._manager

    def get_dp_info(self, dp_degree: int, dp_rank: int) -> tuple[int, int]:
        if self.enabled:
            return dp_degree * self.group_size, dp_degree * self.replica_id + dp_rank
        else:
            return dp_degree, dp_rank

    def maybe_set_all_reduce_hook(self, model_parts: list[torch.nn.Module]) -> None:
        if self.enabled and self.use_async_quorum:

            def all_reduce_hook(output):
                dist.all_reduce(output, group=self.replicate_pg, op=ReduceOp.AVG)

            def apply_set_all_reduce_hook(m):
                if isinstance(m, FSDPModule):
                    param_groups = m._get_fsdp_state()._fsdp_param_groups
                    for param_group in param_groups:
                        param_group._all_reduce_hook = all_reduce_hook

            for model_part in model_parts:
                model_part.apply(apply_set_all_reduce_hook)

    @torch.no_grad()
    def allreduce_gradients(self, model_parts: list[torch.nn.Module]) -> None:
        """Average the gradients of ``model_parts`` over the replica groups.

        For models whose gradient reduction has no TorchFT hook (SimpleFSDP
        reduces inside the traced graph). Call it after the backward and before
        the optimizer step. Each rank reduces its local gradient shards with the
        same rank of the other groups through Manager.allreduce: one all-reduce
        per dtype and device, waited for with the process group timeout.
        Splitting a large all-reduce is left to the process group. Each packs
        into one buffer, kept between steps, except that the step after a
        failed all-reduce packs into new storage. An error fails the commit
        vote instead of raising, and the remaining all-reduces are skipped.

        A parameter without a gradient contributes zeros, so every group posts
        the same buffers, and keeps no gradient. Each all-reduce also carries one
        has-gradient flag per parameter: a parameter that has no gradient here
        but has one in another participating group raises, since the replicas
        would drift; so does, in a group that is not participating (it posts
        zeros), a gradient that no participating group has.
        """
        if not (self.enabled and self.use_async_quorum):
            return
        # Wait for the quorum, as Manager.allreduce does. With an error set
        # (by the quorum, say) the step is voted out and Manager.allreduce
        # sends nothing, so don't pack anything.
        self.manager.wait_quorum()
        if self._errored():
            return
        # The buffers of the all-reduces that failed are kept until this
        # quorum, and no step packs into them again (see below).
        self.__dict__.pop("_failed_grad_buffers", None)
        # Per (dtype, device): (local parameter, local gradient or None).
        groups: dict[
            tuple[torch.dtype, torch.device],
            list[tuple[torch.Tensor, torch.Tensor | None]],
        ] = {}
        seen: set[int] = set()
        for model_part in model_parts:
            for param in model_part.parameters():
                if not param.requires_grad or id(param) in seen:
                    continue
                seen.add(id(param))
                local_param = param.to_local() if isinstance(param, DTensor) else param
                grad = param.grad
                # Under no_grad, to_local() is the gradient's storage.
                local_grad = grad.to_local() if isinstance(grad, DTensor) else grad
                if local_grad is not None and (
                    local_grad.shape != local_param.shape
                    or local_grad.dtype != local_param.dtype
                ):
                    raise ValueError(
                        "a gradient's local shard must match its parameter's: "
                        f"{tuple(local_grad.shape)} {local_grad.dtype} vs "
                        f"{tuple(local_param.shape)} {local_param.dtype}"
                    )
                groups.setdefault((local_param.dtype, local_param.device), []).append(
                    (local_param, local_grad)
                )
        # Created here, not in __init__, so a subclass that builds the Manager
        # without TorchFTManager.__init__ still gets it.
        grad_buffers: dict[
            tuple[torch.dtype, torch.device], torch.Tensor
        ] = self.__dict__.setdefault("_grad_buffers", {})
        for (dtype, device), params in groups.items():
            # One buffer per dtype and device, kept between steps.
            sizes = [p.numel() for p, _ in params] + [len(params)]
            buffer = grad_buffers.get((dtype, device))
            if buffer is None or buffer.numel() < sum(sizes):
                buffer = torch.empty(sum(sizes), dtype=dtype, device=device)
                grad_buffers[(dtype, device)] = buffer
            flat_grad = buffer[: sum(sizes)]
            *slots, has_grad = torch.split(flat_grad, sizes)
            grads = [(g, slot) for (_, g), slot in zip(params, slots) if g is not None]
            if grads:
                torch._foreach_copy_(
                    [slot for _, slot in grads], [g.reshape(-1) for g, _ in grads]
                )
            for (_, g), slot in zip(params, slots):
                if g is None:
                    slot.zero_()
            has_grad.copy_(
                torch.tensor([g is not None for _, g in params], dtype=dtype)
            )
            # Without a timeout, torchft's ProcessGroupNCCL returns at once
            # and a dead peer hangs the next device sync.
            self.manager.allreduce(flat_grad).wait(timeout=self._process_group_timeout)
            # After an error the step is voted out. Stop, and set the buffer
            # aside: a failed collective may still use it after its error,
            # and a quorum does not cancel that on every process group (the
            # Neuron group keeps a failed batch's posted sends until they
            # complete), so a live peer could receive what is packed into it
            # next. It stays alive and unchanged until a quorum without an
            # error; from then on the process group keeps what it still
            # uses (NCCL and gloo work holds its tensors, and a failed
            # Neuron batch keeps its allocation). The next step packs into
            # new storage. The gradients of this and later dtypes stay
            # local, so the step's logged gradient norm mixes reduced and
            # local values.
            if self._errored():
                self.__dict__.setdefault("_failed_grad_buffers", []).append(
                    grad_buffers.pop((dtype, device))
                )
                return
            missing = [i for i, (_, g) in enumerate(params) if g is None]
            # A recovering group posts zeros, flags too, so the reduced
            # flags are the participants' alone: a gradient here that no
            # participant has would step this group only.
            present = [i for i, (_, g) in enumerate(params) if g is not None]
            if (
                present
                and not self.manager.is_participating()
                and not bool(has_grad[present].all())
            ):
                raise RuntimeError(
                    "a parameter has a gradient in this recovering replica "
                    "group but none in the participating groups: this group "
                    "would apply an update that the others skip, and the "
                    "replicas would drift. The parameters without a gradient "
                    "must be the same in every replica group."
                )
            if missing and bool(has_grad[missing].any()):
                raise RuntimeError(
                    "a parameter has no gradient in this replica group but has "
                    "one in another: this group would skip an update that the "
                    "others apply, and the replicas would drift. The parameters "
                    "without a gradient must be the same in every replica group."
                )
            if grads:
                torch._foreach_copy_(
                    [g for g, _ in grads],
                    [slot.view(g.shape) for g, slot in grads],
                )

    def _errored(self) -> bool:
        """Whether this step has an error: the Manager's, or the process
        group's. A process group can fail a collective with no error at the
        wait (torchft's ProcessGroupNCCL aborts itself on its timeout), and the
        Manager then learns of it only in should_commit. This asks the group
        the way should_commit does: a torchft process group through
        ``errored()`` (ProcessGroupNCCL's synchronizes the device, so on NCCL
        each all-reduce costs a host sync), a native c10d group through each
        backend's ``get_error()``. The error is reported to the Manager, so
        the vote fails."""
        if self.manager.errored() is not None:
            return True
        pg = getattr(self.manager, "_pg", None)
        error = None
        if callable(getattr(pg, "errored", None)):
            error = pg.errored()
        elif pg is not None:
            for device in pg._device_types:
                code = pg._get_backend(device).get_error()
                if code != ErrorType.SUCCESS:
                    error = dist.DistBackendError(f"Native process group error: {code}")
                    break
        if error is None:
            return False
        self.manager.report_error(error)
        return True

    @property
    def loss_sync_pg(
        self,
    ) -> "torchft.process_group.ManagedProcessGroup" | None:
        if self.enabled and self.use_async_quorum:
            return self.replicate_pg
        else:
            # skip loss sync when using semi-sync training
            return None


def maybe_semi_sync_training(
    ft_config: "TorchFTManager.Config",
    ft_manager: TorchFTManager,
    model: torch.nn.Module,
    n_layers: int,
    optimizer: torch.optim.Optimizer,
    fragment_fn: Callable[..., list[nn.Module]] | None = None,
) -> AbstractContextManager["local_sgd.DiLoCo" | "local_sgd.LocalSGD" | None]:
    """
    If TorchFT is enabled and the config is set, use semi_sync_method
    """
    from torchtitan.experiments.torchft.config import (
        FaultTolerance as ExtendedTorchFTConfig,
    )

    extend_ft_config = cast(ExtendedTorchFTConfig, ft_config)
    semi_sync_method = extend_ft_config.semi_sync_method
    if extend_ft_config.enable and semi_sync_method is not None:
        from torchft import local_sgd

        assert (
            ft_manager._manager is not None
        ), "TorchFTManager must be enabled to use semi-sync training."
        logger.info(
            f"using fragment function to split model: {fragment_fn is not None}"
        )
        if semi_sync_method.lower() == "diloco":
            if fragment_fn:
                model_parts = fragment_fn(model, extend_ft_config, n_layers)
            else:
                model_parts = [model]

            # Create the outer optimizer based on the inner optimizer parameters.
            outer_optimizers = []
            for model in model_parts:
                params = [p for p in model.parameters() if p.requires_grad]
                outer_optimizer = torch.optim.SGD(
                    params, lr=0.7, momentum=0.9, nesterov=True
                )
                outer_optimizers.append(outer_optimizer)

            return local_sgd.DiLoCo(
                manager=ft_manager._manager,
                model_fragments=model_parts,
                inner_optimizer=optimizer,
                outer_optimizer=outer_optimizers,
                sync_every=extend_ft_config.sync_steps,
                should_quantize=extend_ft_config.should_quantize,
                fragment_sync_delay=extend_ft_config.fragment_sync_delay,
                fragment_update_alpha=extend_ft_config.fragment_update_alpha,
            )
        elif semi_sync_method.lower() == "local_sgd":
            return local_sgd.LocalSGD(
                manager=ft_manager._manager,
                model=model,
                optimizer=optimizer,
                sync_every=extend_ft_config.sync_steps,
            )
        else:
            raise ValueError(
                f"Unknown training method: {semi_sync_method}, only 'diloco' and 'local_sgd' are supported."
            )
    return nullcontext()
