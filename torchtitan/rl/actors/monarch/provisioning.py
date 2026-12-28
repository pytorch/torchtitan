# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Monarch proc meshes for the RL roles: GPU meshes for the trainer and generators,
CPU meshes on the controller host, and the Monarch client's shutdown."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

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
from torchtitan.rl.actors.monarch.actor import BootIdActor, read_boot_id
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.tools.utils import get_visible_devices_env_var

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
    by_role: dict[str, HostMesh]
    """Role -> its hosts, e.g. {"trainer": ..., "generator_0": ..., "generator_1": ...}, in the
    order of `all_hosts`. Roles that share hosts share one mesh object."""

    gpus_per_node: int

    all_hosts: HostMesh
    """Every host of the job, each host once, as one mesh. If the controller runs on one of
    them, it is host 0."""

    def hosts_of(self, roles: tuple[str, ...]) -> list[int]:
        """Return the indices in `all_hosts` of the hosts that run any of `roles`.

        A name also covers its numbered roles. Example: the trainer on h0..h1, generator_0 on h2,
        generator_1 on h3:

            ("trainer",)               -> [0, 1]
            ("generator",)             -> [2, 3]
            ("trainer", "generator")   -> [0, 1, 2, 3]
        """
        hosts: list[int] = []
        # Keyed by id(mesh): roles that share hosts share one mesh object.
        hosts_by_mesh: dict[int, range] = {}
        num_hosts = 0
        for role, mesh in self.by_role.items():
            if id(mesh) not in hosts_by_mesh:
                hosts_by_mesh[id(mesh)] = range(num_hosts, num_hosts + len(mesh))
                num_hosts += len(mesh)
            if any(role == name or role.startswith(f"{name}_") for name in roles):
                hosts.extend(hosts_by_mesh[id(mesh)])
        return sorted(set(hosts))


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
    host_meshes: HostMeshes, role_world_sizes: dict[str, int]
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
    # For each mesh object (by id), the GPUs per host each of its roles needs.
    role_gpus_by_mesh: dict[int, dict[str, int]] = {}
    for role, role_world_size in role_world_sizes.items():
        host_mesh = host_meshes.by_role[role]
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
        gpus_per_node = host_meshes.gpus_per_node
        generator_roles = generator_role_names(num_generators)
        role_world_sizes = {
            "trainer": trainer_world_size,
            **dict.fromkeys(generator_roles, per_generator_world_size),
        }
        if missing := role_world_sizes.keys() - host_meshes.by_role.keys():
            raise ValueError(
                f"No hosts for {sorted(missing)}; got hosts for {list(host_meshes.by_role)}"
            )

        _check_gpus_per_host(host_meshes, role_world_sizes)
        trainer_host_mesh = host_meshes.by_role["trainer"]
        generator_host_meshes = [host_meshes.by_role[role] for role in generator_roles]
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


def spawn_cpu_procs(num_procs: int) -> ProcMesh:
    """Spawn ``num_procs`` CPU procs on the controller host."""
    return this_host().spawn_procs(per_host={"cpus": num_procs})


async def is_this_machine(host: HostMesh) -> bool:
    """Whether one-host mesh ``host`` is the machine this process runs on.

    Example: both sides read ``/proc/sys/kernel/random/boot_id`` (shared across containers
    on the same kernel even when hostnames differ)::

        this process        boot id 3f2a9c1e-...
        proc on ``host``    boot id 3f2a9c1e-...  -> True (same machine)
    """
    procs = host.spawn_procs()
    try:
        boot_id = await procs.spawn("boot_id", BootIdActor).boot_id.call_one()
    finally:
        # Nothing else holds this temporary proc mesh, so stop it on error too.
        await procs.stop()
    return boot_id == read_boot_id()


async def rollout_worker_hosts(
    *,
    host_meshes: HostMeshes | None,
    colocate_with: tuple[str, ...],
    exclude_controller_node: bool,
    num_workers: int,
) -> HostMesh:
    """Return the hosts that run rollout workers as one mesh of at most ``num_workers`` hosts.

    Example: nodes h0..h5; h0 and h1 run the trainer, h2..h5 run the generators, and h0 also
    runs the controller::

        no launcher (`host_meshes` is None)                              -> this_host()
        ("trainer", "generator"),  exclude=True,  num_workers=5          -> h1..h5
        ("trainer", "generator"),  exclude=True,  num_workers=2          -> h4..h5
        ("trainer", "generator"),  exclude=False, num_workers=6          -> h0..h5
        ("generator",),            exclude=True,  num_workers=5          -> h3..h5 (2 each = 6)
        ("trainer",),              exclude=True,  num_workers=2          -> h1
        1-node job (h0 only),      exclude=True,  num_workers=2          -> h0
    """
    if host_meshes is None:
        return this_host()

    # `flatten` names the axis "hosts", whatever shape the launcher gave the mesh.
    all_hosts = host_meshes.all_hosts.flatten("hosts")
    num_hosts = len(all_hosts)

    hosts = host_meshes.hosts_of(colocate_with)
    # One proc mesh needs one slice of `all_hosts`, so the hosts can't have a gap.
    if not hosts or len(hosts) != hosts[-1] - hosts[0] + 1:
        raise ValueError(
            f"rollouter.colocate_workers_with={colocate_with} must name roles on neighboring "
            f"hosts, got hosts {hosts}. The job's roles, in host order: {list(host_meshes.by_role)}"
        )
    first_host, end_host = hosts[0], hosts[-1] + 1

    # Fewer workers than hosts: one worker on each of the last hosts (also skips host 0's probe).
    first_host = max(first_host, end_host - num_workers)

    # Keep the controller's node free on multi-node jobs; if it runs in the job, it is host 0.
    if (
        exclude_controller_node
        and first_host == 0
        and num_hosts > 1
        and await is_this_machine(all_hosts.slice(hosts=slice(0, 1)))
    ):
        first_host = 1
        if first_host == end_host:
            raise ValueError(
                "rollouter.exclude_controller_node=True leaves no node for the rollout workers: "
                f"rollouter.colocate_workers_with={colocate_with} names only the controller's "
                "node. Include 'generator' in rollouter.colocate_workers_with or set "
                "rollouter.exclude_controller_node=False."
            )

    # Equal workers per host, using only as many hosts as that needs:
    # 33 workers on 32 hosts -> 2 per host on the last 17 hosts (34), not all 32 (64).
    workers_per_host = math.ceil(num_workers / (end_host - first_host))
    first_host = end_host - math.ceil(num_workers / workers_per_host)

    return all_hosts.slice(hosts=slice(first_host, end_host))


def shutdown() -> None:
    """Shut down the Monarch client (normally an atexit hook) and wait for it."""
    shutdown_context().get()
