# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Monarch proc meshes for RL roles: GPU meshes (trainer, generators), host selection
(`batcher_host`, `rollout_worker_hosts`), and Monarch client shutdown."""

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from monarch.actor import (
    default_bootstrap_cmd,
    HostMesh,
    ProcMesh,
    shutdown_context,
    this_host,
)

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.rl._env import apply_env_defaults
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.tools.utils import get_visible_devices_env_var

if TYPE_CHECKING:
    from torchtitan.rl.rollout.rollouter import RolloutWorkerRoles

logger = logging.getLogger(__name__)


def _preimport_torch() -> None:
    """``bootstrap`` setup callable: pre-import torch on the spawned proc."""
    # Env defaults must be set before torch initializes CUDA in this proc.
    apply_env_defaults()
    # TODO: Remove once Monarch/PyTorch fixes concurrent import during unpickling.
    import torch  # noqa: F401


def _bootstrap_generator() -> None:
    """``bootstrap`` setup callable for Generator."""
    import os

    # TODO: this can be removed if it is addressed upstream in: https://github.com/tile-ai/tvm/issues/55
    # Generator encounters the following issue:
    # 1. vLLM's jit_monitor transitively imports readline through the following chain:
    #      vLLM -> tilelang  -> tvm  -> tvm's base.py -> import readline
    #      https://github.com/vllm-project/vllm/blob/b23bd73f540175f9e117eaee5029cd7d8df63964/vllm/utils/jit_monitor.py#L451
    #      https://github.com/tile-ai/tvm/blob/28a0d34420d2fa9bc71fc891445a3f1396fca759/python/tvm/base.py#L71
    #    readline does tcsetattr on its import, which touches the controlling terminal.
    # 2. Monarch spawns procs in a background process group.
    #
    # As a result, when spawning the Generator mesh, readline-import touches the
    # controlling terminal in background processes, and kernel sends SIGTTOU, which stops
    # the process.
    #
    # Strictly speaking this should be a tvm bug, since it should not assume the import
    # happens in a foreground process. To workaround it, we do a proactive readline-import
    # warmup here with SIGTTOU being temporarily blocked. Then the subsequent readline-import
    # in tvm will not do tcsetattr again since it is already done here.
    if os.isatty(0):
        import signal

        _prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
        try:
            import readline  # noqa: F401
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, _prev_mask)

    _preimport_torch()


class PerHostProvisioner:
    """Allocates non-overlapping GPU ranges within a single host.

    On the same host, the trainer and generator run on separate GPU
    meshes (e.g. GPUs 0-3 for training, GPUs 4-7 for generation). Each
    call to `allocate(n)` reserves the next *n* GPUs and returns the launch
    env (the visible-devices mask) for those GPUs. The
    returned env vars are applied to the spawned process via ``bootstrap_command``.
    The mask's variable comes from this (the controller's) device type, so the
    controller runs on a node with the same accelerator as the workers, as the
    Monarch launchers do.

    Args:
        device_ids: The host's device ids to hand out, in order.
    """

    def __init__(self, device_ids: Sequence[str]):
        self.env_var = get_visible_devices_env_var()
        self.device_ids = list(device_ids)
        self.total_gpus = len(self.device_ids)
        self.next_gpu = 0

    @property
    def available(self) -> int:
        return self.total_gpus - self.next_gpu

    def allocate(self, num_gpus: int) -> dict[str, str]:
        if num_gpus > self.available:
            raise RuntimeError(
                f"Requested {num_gpus} GPUs but only {self.available} "
                f"available (total={self.total_gpus}, allocated={self.next_gpu})"
            )
        gpu_ids = self.device_ids[self.next_gpu : self.next_gpu + num_gpus]
        self.next_gpu += num_gpus

        return {self.env_var: ",".join(gpu_ids)}


@dataclass
class HostMeshes:
    trainer: HostMesh
    generators: list[HostMesh]
    gpus_per_node: int
    controller_on_first_trainer_host: bool
    """True if trainer host 0 also runs the controller; False if the controller is outside the job."""


def generator_role_names(num_generators: int) -> list[str]:
    """Generator mesh and actor names: ``generator``, or ``generator_<i>`` for several."""
    if num_generators == 1:
        return ["generator"]
    return [f"generator_{i}" for i in range(num_generators)]


def compute_trainer_world_size(p: ParallelismConfig) -> int:
    """Compute world size from all parallel dimensions."""
    dp_shard = max(p.data_parallel_shard_degree, 1)
    return (
        p.data_parallel_replicate_degree
        * dp_shard
        * p.tensor_parallel_degree
        * p.pipeline_parallel_degree
        * p.context_parallel_degree
    )


def compute_generator_world_size(p: InferenceParallelismConfig) -> int:
    """Number of GPU processes for one generator (vLLM) instance."""
    return p.data_parallel_degree * p.tensor_parallel_degree


def _spawn_proc_mesh(
    host_mesh: HostMesh,
    role_world_size: int,
    provisioner: PerHostProvisioner,
    *,
    bootstrap: Callable[[], None],
) -> ProcMesh:
    """Spawn one role's proc mesh on ``host_mesh``, splitting ``role_world_size``
    evenly across the mesh's hosts.

    Assumes ``_check_gpus_per_host`` passed: the split is even and the GPUs fit.
    """
    nodes = len(host_mesh)
    role_gpus_per_node = role_world_size // nodes
    env = provisioner.allocate(role_gpus_per_node)
    return host_mesh.spawn_procs(
        per_host={"gpus": role_gpus_per_node},
        bootstrap=bootstrap,
        bootstrap_command=default_bootstrap_cmd().with_env(env),
    )


def _check_gpus_per_host(
    host_meshes: HostMeshes, trainer_world_size: int, per_generator_world_size: int
) -> None:
    """Fail before spawning anything if the requested GPUs don't fit on the hosts.

    A role's GPUs are split equally across the hosts of its mesh:

        trainer, 4 GPUs, 2-host mesh -> 2 GPUs on each host           OK
        trainer, 3 GPUs, 2-host mesh -> 1.5 GPUs on each host         fails

    Roles given the same mesh object share its GPUs, trainer first:

        meshes A and B: one host with 4 GPUs each
        trainer=A (2 GPUs), generators=[A, A, B, B, B, B] (1 GPU each)
            A: trainer 0,1 | gen0 2 | gen1 3
            B: gen2 0 | gen3 1 | gen4 2 | gen5 3          OK
        generators=[A, A, A, B, B, B]
            A: trainer 0,1 | gen0 2 | gen1 3 | gen2 ?     5 > 4 GPUs: fails

    It has to be the same object: two `this_host()` calls make two meshes, and each
    starts at GPU 0.
    """
    trainer_roles = [("trainer", host_meshes.trainer, trainer_world_size)]
    generator_roles = [
        (f"generator{i}", host_mesh, per_generator_world_size)
        for i, host_mesh in enumerate(host_meshes.generators)
    ]
    roles = trainer_roles + generator_roles
    # For each mesh object (by id), the GPUs per host each of its roles needs.
    role_gpus_by_mesh: dict[int, dict[str, int]] = {}
    for role, host_mesh, role_world_size in roles:
        nodes = len(host_mesh)
        if role_world_size % nodes != 0:
            raise ValueError(
                f"{role} world size ({role_world_size}) must be evenly divisible by "
                f"its host count ({nodes})"
            )
        role_gpus_by_mesh.setdefault(id(host_mesh), {})[role] = role_world_size // nodes

    # Check that the roles on each mesh fit in its GPUs per host.
    for role_gpus in role_gpus_by_mesh.values():
        total_gpus = sum(role_gpus.values())
        if total_gpus > host_meshes.gpus_per_node:
            raise ValueError(
                f"Roles on one host mesh need {total_gpus} GPUs per host, but "
                f"gpus_per_node is {host_meshes.gpus_per_node}: {role_gpus}"
            )


def spawn_proc_mesh(
    trainer_world_size: int,
    per_generator_world_size: int,
    host_meshes: HostMeshes | None = None,
    *,
    num_generators: int = 1,
) -> tuple[ProcMesh, list[ProcMesh]]:
    """Spawn the trainer and generator proc meshes.

    Args:
        trainer_world_size: Number of GPU procs to spawn for the trainer.
        per_generator_world_size: Number of GPU procs to spawn for each generator.
        host_meshes: Caller-provided trainer/generator host meshes. When
            provided, each role is spawned on its provided host mesh; roles given
            the same host mesh object get non-overlapping GPU ranges on it. None means
            both roles are spawned on ``this_host()`` by using non-overlapping
            GPU ranges.
        num_generators: Number of generator proc meshes to spawn.

    Returns:
        The ``(trainer_mesh, generator_meshes)`` proc meshes.
    """
    total_generator_gpus = num_generators * per_generator_world_size
    total_gpus = trainer_world_size + total_generator_gpus
    logger.info(
        f"{num_generators} generator(s) * {per_generator_world_size} GPUs + "
        f"{trainer_world_size} trainer GPUs = {total_gpus} total"
    )

    if host_meshes is not None:
        trainer_host_mesh = host_meshes.trainer
        generator_host_meshes = host_meshes.generators
        gpus_per_node = host_meshes.gpus_per_node

        assert len(generator_host_meshes) == num_generators, (
            f"expected {num_generators} generator host mesh(es), "
            f"got {len(generator_host_meshes)}"
        )

        _check_gpus_per_host(host_meshes, trainer_world_size, per_generator_world_size)
        # Roles on the same mesh share one provisioner, which hands out the next free GPUs:
        #   mesh A: trainer -> 0,1 | gen0 -> 2 | gen1 -> 3
        # Keyed by id(mesh) because a HostMesh can't be a dict key.
        provisioners: dict[int, PerHostProvisioner] = {}
        for host_mesh in [trainer_host_mesh, *generator_host_meshes]:
            provisioners.setdefault(
                id(host_mesh),
                PerHostProvisioner([str(index) for index in range(gpus_per_node)]),
            )
        trainer_mesh = _spawn_proc_mesh(
            trainer_host_mesh,
            trainer_world_size,
            provisioners[id(trainer_host_mesh)],
            bootstrap=_preimport_torch,
        )
        generator_meshes = [
            _spawn_proc_mesh(
                gen_host_mesh,
                per_generator_world_size,
                provisioners[id(gen_host_mesh)],
                bootstrap=_bootstrap_generator,
            )
            for gen_host_mesh in generator_host_meshes
        ]
    else:
        # Single-node mode: partition GPUs on this_host() via the visible-devices mask,
        # handing out the GPUs this process may use in the order its own mask lists them:
        # CUDA_VISIBLE_DEVICES=4,5,6,7 runs on GPUs 4-7, and
        # CUDA_VISIBLE_DEVICES=0,1,4,5,2,3,6,7 gives the trainer GPUs 0,1,4,5.
        host_mesh = this_host()
        env_var = get_visible_devices_env_var()
        visible_devices = os.environ.get(env_var)
        if visible_devices is None:
            # Hand out only GPUs that exist: CUDA drops a missing id and every later
            # id from a child's mask, so a role would fail inside its engine instead.
            device_ids = [
                str(index) for index in range(torch.accelerator.device_count())
            ]
        else:
            # An empty mask means this process sees no GPUs; the check below rejects it.
            device_ids = [device for device in visible_devices.split(",") if device]
        if len(device_ids) < total_gpus:
            raise ValueError(
                f"The run needs {total_gpus} GPUs, but only {len(device_ids)} are "
                f"visible ({env_var}={visible_devices!r})"
            )
        provisioner = PerHostProvisioner(device_ids)
        trainer_mesh = host_mesh.spawn_procs(
            per_host={"gpus": trainer_world_size},
            bootstrap=_preimport_torch,
            bootstrap_command=default_bootstrap_cmd().with_env(
                provisioner.allocate(trainer_world_size)
            ),
        )
        generator_meshes = [
            host_mesh.spawn_procs(
                per_host={"gpus": per_generator_world_size},
                bootstrap=_bootstrap_generator,
                bootstrap_command=default_bootstrap_cmd().with_env(
                    provisioner.allocate(per_generator_world_size)
                ),
            )
            for _ in range(num_generators)
        ]

    return trainer_mesh, generator_meshes


def batcher_host(*, host_meshes: HostMeshes | None) -> HostMesh:
    """Return the last trainer host for the RDMA batcher, or `this_host()` without a launcher.

    With RDMA, the batcher holds packed batches until every trainer rank reads them. Placing it
    on the last trainer host keeps those batches off the controller's host when there are 2+
    trainer hosts:

        no launcher (`host_meshes` is None)                     this_host()
        trainer hosts [t0, t1, t2], controller on t0            t2
        trainer hosts [t0], controller on t0                    t0 (same host as controller)
        trainer hosts [t0], controller outside the job          t0
    """
    if host_meshes is None:
        return this_host()

    # `flatten("hosts")` gives the mesh one "hosts" axis to slice, as in `rollout_worker_hosts`.
    return host_meshes.trainer.flatten("hosts").slice(
        hosts=len(host_meshes.trainer) - 1
    )


def rollout_worker_hosts(
    *, host_meshes: HostMeshes | None, worker_roles: "RolloutWorkerRoles"
) -> list[HostMesh]:
    """Return single-host `HostMesh`es picked by `worker_roles` in job order (trainer, generator,
    then `this_host()` if the controller runs outside the job).

    The controller's host always returns `this_host()`, even when it is trainer host t0:

        controller on t0:       t0: trainer+controller | t1: trainer | g0, g1: generator
        controller outside job: t0, t1: trainer | g0, g1: generator | this_host(): controller

        trainer=True, generator=None, controller=None,  controller on t0   -> [this_host(), t1]
        trainer=True, generator=None, controller=False, controller on t0   -> [t1]
        trainer=True, generator=None, controller=False, controller outside -> [t0, t1]
        trainer=None, generator=None, controller=True,  controller on t0   -> [this_host()]
        trainer=None, generator=None, controller=True,  controller outside -> [this_host()]
        no launcher (`host_meshes` is None), any roles                     -> [this_host()]
    """
    if host_meshes is None:
        return [this_host()]

    # ======== Give each job host its roles ========
    # Deduplicate shared hosts by `(id(mesh), index)` (`HostMesh` isn't hashable).
    # `flatten("hosts")` gives 0-D `this_host()` meshes a `"hosts"` axis to slice.
    single_hosts: dict[tuple[int, int], HostMesh] = {}
    roles_by_host: dict[tuple[int, int], set[str]] = {}
    role_meshes = [("trainer", host_meshes.trainer)] + [
        ("generator", mesh) for mesh in host_meshes.generators
    ]
    for role, mesh in role_meshes:
        for index in range(len(mesh)):
            key = (id(mesh), index)
            single_hosts.setdefault(key, mesh.flatten("hosts").slice(hosts=index))
            roles_by_host.setdefault(key, set()).add(role)

    if host_meshes.controller_on_first_trainer_host:
        controller_host_key = (id(host_meshes.trainer), 0)
        roles_by_host[controller_host_key].add("controller")

        # Spawn through `this_host()`, the controller's own machine: a service at 127.0.0.1 on it
        # stays reachable even if the launcher started the controller on another node.
        single_hosts[controller_host_key] = this_host()

    # ======== Pick the hosts ========
    # TODO: move this rule into `RolloutWorkerRoles` (e.g. a `picks_host(roles)` method), so a second
    #   actor system doesn't copy it. Monarch is the only one today.
    hosts: list[HostMesh] = []
    for key, roles in roles_by_host.items():
        values = {getattr(worker_roles, role) for role in roles}
        if True in values and False not in values:
            hosts.append(single_hosts[key])

    # A controller outside the job: its machine has no other role, so no other role can veto it.
    if not host_meshes.controller_on_first_trainer_host and worker_roles.controller:
        hosts.append(this_host())

    if not hosts:
        raise ValueError(
            f"rollouter.worker_roles ({worker_roles}) picks no host: each host with a role set to "
            "True also has a role set to False. The job's hosts have these roles: "
            f"{[sorted(roles) for roles in roles_by_host.values()]}. Please set each role that "
            "should not veto a host to None."
        )
    return hosts


def shutdown() -> None:
    """Shut down the Monarch client (normally an atexit hook) and wait for it."""
    shutdown_context().get()
