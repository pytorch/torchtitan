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
from torch.distributed._composable.fsdp.fully_shard import FSDPModule
from torch.distributed.distributed_c10d import ReduceOp

from torchtitan.config import Configurable

logger = logging.getLogger(__name__)


if importlib.util.find_spec("torchft") is not None:
    import torchft

    if TYPE_CHECKING:
        from torchft import local_sgd

    has_torchft = True
else:
    has_torchft = False


def _store_host_port(store: str) -> tuple[str, int]:
    """Splits host:port; an IPv6 host may be in brackets ("[::1]:29500")."""
    host, _, port = store.rpartition(":")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if not host or not port.isdigit():
        raise ValueError(f"native process group store must be host:port, got {store!r}")
    return host, int(port)


def _default_backend() -> str:
    """The default c10d backend of the available accelerator, or "gloo" without one."""
    # Without check_available, a build for an accelerator reports it also on a
    # host that has none. c10d's own default checks availability too.
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is None:
        return "gloo"
    device = accelerator.type
    try:
        return dist.get_default_backend_for_device(device)
    except ValueError as error:
        raise ValueError(
            f"no default c10d backend for the current accelerator {device!r}; set "
            "fault_tolerance.native_process_group.backend"
        ) from error


class NativeProcessGroup(Configurable):
    """A native PyTorch process group across the replica groups, for
    torchft.Manager(pg=...), created with enable_reconfigure=True.

    Rank r of every replica group joins the same group, so its initial rank is
    the replica ID and its initial size the number of replica groups. The group lives until
    the process exits.

    TODO: torch.distributed has no public API to create a group outside
    init_process_group and new_group, and this group spans the separate worlds
    of the replica groups. So it is assembled with private c10d names
    (Backend._ensure_backend_registered, Backend._plugins,
    _DistributedBackendOptions, ProcessGroup._register_backend,
    _set_default_backend, _set_group_name and _set_group_desc) until c10d has a
    public constructor for such a group.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        store: str
        """
        host:port (an IPv6 host may be in brackets) of a TCPStore that every
        replica group reaches. It must stay up for the whole job and serves one
        job and one Lighthouse; see the README.
        """

        backend: str | None = None
        """
        A c10d backend registered with Backend.register_backend(...,
        extended_api=True) whose factory returns a c10d Backend that supports
        reconfigure, e.g. "gloo" or "nccl2". None (the default): the default
        backend of the available accelerator, or "gloo" without one; see the
        README for "nccl".
        """

        def __post_init__(self) -> None:
            if not hasattr(dist.ProcessGroup, "reconfigure"):
                raise ValueError(
                    "a native TorchFT process group needs process group reconfigure "
                    f"(PyTorch 2.14 or newer), torch is {torch.__version__}"
                )
            _store_host_port(self.store)

    def __init__(
        self, config: Config, *, replica_id: int, group_size: int, timeout: timedelta
    ) -> None:
        defaulted = config.backend is None
        name = (_default_backend() if defaulted else config.backend).lower()
        # For an error about a backend the user did not name.
        hint = (
            " (the current accelerator's default backend; set "
            "fault_tolerance.native_process_group.backend)"
            if defaulted
            else ""
        )
        # Loads a backend exposed through the torch.distributed.backends entry
        # point, which registers lazily on first use. PyTorch's own backends
        # (gloo, nccl, ...) are registered the same way, with extended_api=True.
        dist.Backend._ensure_backend_registered(name)
        plugin = dist.Backend._plugins.get(name.upper())
        if plugin is None or not plugin.extended_api:
            raise ValueError(
                f"native process group backend {name!r} is not a backend registered "
                f"with Backend.register_backend(..., extended_api=True){hint}"
            )

        host, port = _store_host_port(config.store)
        rank, world_size = dist.get_rank(), dist.get_world_size()
        store = dist.PrefixStore(
            f"torchtitan_ft_native/{rank}",
            dist.TCPStore(
                host,
                port,
                is_master=False,
                wait_for_workers=False,
                timeout=timeout,
            ),
        )
        from torch._C._distributed_c10d import _DistributedBackendOptions

        opts = _DistributedBackendOptions()
        opts.store = store
        opts.group_rank = replica_id
        opts.group_size = group_size
        opts.timeout = timeout
        opts.group_id = f"torchtitan_ft_native_{name}"
        opts.global_ranks_in_group = [r * world_size + rank for r in range(group_size)]
        opts.enable_reconfigure = True
        if hasattr(opts, "group_desc"):  # PyTorch 2.16 or newer
            opts.group_desc = "torchtitan_ft_native"
        pg = dist.ProcessGroup(store, replica_id, group_size)
        opts.process_group = pg
        backend_type = dist.Backend.backend_type_map.get(
            name, dist.ProcessGroup.BackendType.CUSTOM
        )
        backend = plugin.creator_fn(opts, None)
        if backend is None:
            raise ValueError(
                f"native process group backend {name!r} returned None, not a c10d "
                f"Backend{hint}"
            )
        error = None
        if isinstance(backend, dist.ProcessGroup):
            error = (
                f"native process group backend {name!r} returned a ProcessGroup, not "
                f"a c10d Backend: its factory must return the Backend to register{hint}"
            )
        elif not backend.supports_reconfigure:
            error = f"c10d backend {name!r} does not support reconfigure{hint}"
        if error is not None:
            # Nothing else holds the rejected backend. Best effort: the
            # rejection is the error to report.
            try:
                backend.shutdown()
            except Exception:
                logger.warning(
                    "Could not shut down the rejected backend %r", name, exc_info=True
                )
            raise ValueError(error)
        # The devices the backend was registered for. For gloo these are CPU and
        # CUDA only: c10d's Gloo rejects tensors of any other device, so on
        # another accelerator use a backend registered for that device.
        devices = [torch.device(d) for d in dist.Backend.backend_capability[name]]
        for device in devices:
            pg._register_backend(device, backend_type, backend)
        pg._set_default_backend(backend_type)
        pg._set_group_name(opts.group_id)
        pg._set_group_desc("torchtitan_ft_native")
        logger.info(
            "Created the native TorchFT process group: backend=%s%s, replica %d of %d",
            name,
            " (accelerator default)" if defaulted else "",
            replica_id,
            group_size,
        )
        self.pg = pg


class TorchFTManager(Configurable):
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

        process_group: Literal["gloo", "nccl"] = "gloo"
        """
        The process group to use for fault tolerance. Currently, only "gloo" and "nccl" are supported.
        Must stay "gloo" when native_process_group is set, which replaces it. An
        explicit "gloo" cannot be told apart from the default, so it is accepted.
        """

        native_process_group: NativeProcessGroup.Config | None = None
        """
        A native PyTorch process group (created with enable_reconfigure=True) for
        the Manager instead of a torchft one; see torchft's "Native
        reconfiguration". None: the torchft process group of process_group.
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
            if self.enable and self.native_process_group is not None:
                if self.process_group != "gloo":
                    raise ValueError(
                        "native_process_group replaces the torchft process group, "
                        'so process_group must stay at its default "gloo", got '
                        f"process_group={self.process_group!r}"
                    )
                if not 0 <= self.replica_id < self.group_size:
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
        if config.native_process_group is not None:
            pg = config.native_process_group.build(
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
            load_state_dict=None,
            state_dict=None,
            use_async_quorum=config.use_async_quorum and self.use_async_quorum,
            replica_id=f"torchtitan_ft_{config.replica_id}",
            timeout=timedelta(milliseconds=config.timeout_ms),
        )
        self.group_size = config.group_size
        self.replica_id = config.replica_id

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
