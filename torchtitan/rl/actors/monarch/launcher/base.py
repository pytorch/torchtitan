# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The scheduler-neutral launcher interface and the logic every scheduler shares."""

from __future__ import annotations

import abc
import dataclasses
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field

from monarch.actor import HostMesh

from torchtitan.config import Configurable
from torchtitan.rl.actors.monarch.provisioning import (
    compute_generator_world_size,
    compute_trainer_world_size,
    generator_role_names,
    HostMeshes,
)
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.controller.controller import Controller

logger = logging.getLogger(__name__)

SUBMIT_COMMAND = "python -m torchtitan.rl.actors.monarch.launcher.submit"

# Carries the layout computed by ``plan`` on the submit host to the job.
LAYOUT_ENV = "TORCHTITAN_RL_LAUNCH_LAYOUT"


@dataclass(frozen=True, slots=True)
class Layout:
    """Where the trainer and generators run."""

    gpus_per_node: int
    mesh_nodes: dict[str, int]
    """Host mesh name -> node count."""
    role_mesh: dict[str, str]
    """Role -> host mesh name; roles may share a mesh."""

    def host_meshes(self, job_hosts: HostMesh) -> HostMeshes:
        """Cut the job's hosts into this layout's meshes in role order: the trainer's mesh
        takes the first hosts, then each generator's mesh in generator order.

        Example: 8 GPUs per node, a 32-GPU trainer and two 16-GPU generators::

            mesh_nodes       {"trainer": 4, "generator_0": 2, "generator_1": 2}
            job_hosts        h0 h1 h2 h3 | h4 h5       | h6 h7
            meshes           trainer     | generator_0 | generator_1
            generator_hosts                h4 h5         h6 h7

        Example: the same node size, a 4-GPU trainer and three 4-GPU generators packed
        onto two nodes. Roles on one node share its mesh object, so they share its GPUs::

            mesh_nodes       {"node_0": 1, "node_1": 1}
            job_hosts        h0                   | h1
            meshes           node_0               | node_1
            roles            trainer, generator_0 | generator_1, generator_2
            generator_hosts  h0                     h1
        """
        # `flatten` names the axis "hosts", whatever shape the launcher's mesh has.
        job_hosts = job_hosts.flatten("hosts")

        # Monarch's slice clamps silently past the end, so verify the node count up front.
        num_job_hosts = sum(self.mesh_nodes.values())
        if len(job_hosts) != num_job_hosts:
            raise ValueError(
                f"The layout needs {num_job_hosts} hosts ({self.mesh_nodes}), "
                f"but the job has {len(job_hosts)}."
            )

        generator_roles = generator_role_names(len(self.role_mesh) - 1)
        generator_mesh_names = [self.role_mesh[role] for role in generator_roles]

        # ======== Cut the job's hosts: trainer first, then each generator ========
        # `dict.fromkeys` keeps each mesh once so packed roles share one mesh object.
        meshes: dict[str, HostMesh] = {}
        num_hosts = 0
        for mesh_name in dict.fromkeys(
            [self.role_mesh["trainer"], *generator_mesh_names]
        ):
            num_nodes = self.mesh_nodes[mesh_name]
            meshes[mesh_name] = job_hosts.slice(
                hosts=slice(num_hosts, num_hosts + num_nodes)
            )
            num_hosts += num_nodes

        # ======== Map sliced meshes to roles ========
        # Generator meshes are cut last (or all of them when one is shared with the trainer).
        num_generator_hosts = sum(
            self.mesh_nodes[name] for name in set(generator_mesh_names)
        )
        return HostMeshes(
            trainer=meshes[self.role_mesh["trainer"]],
            generators=[meshes[name] for name in generator_mesh_names],
            gpus_per_node=self.gpus_per_node,
            generator_hosts=job_hosts.slice(
                hosts=slice(num_hosts - num_generator_hosts, num_hosts)
            ),
            all_hosts=job_hosts.slice(hosts=slice(0, num_hosts)),
        )

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_env(cls) -> Layout:
        """Read the layout that ``plan`` passed to the job in ``LAYOUT_ENV``."""
        value = os.environ.get(LAYOUT_ENV)
        if value is None:
            raise ValueError(
                f"{LAYOUT_ENV} is not set; submit the job with `{SUBMIT_COMMAND}`."
            )
        return cls(**json.loads(value))


@dataclass(frozen=True, slots=True)
class LaunchPlan:
    """Everything resolved on the submit host."""

    job_name: str
    layout: Layout
    controller_args: list[str]
    """Arguments for ``python -m torchtitan.rl.train`` inside the job."""
    env: dict[str, str]
    """Set on every host of the job."""
    dump_folder: str


class MonarchLauncher(Configurable, abc.ABC):
    """Gets an RL job's hosts from a cluster scheduler as Monarch host meshes.

    Where the controller runs is up to the scheduler; each launcher documents it.
    If any role fails, the controller exits non-zero and the job releases all of
    its hosts; after a clean finish, no worker keeps holding hosts.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        job_name: str = "torchtitan-rl"
        """Prefix of the unique job name."""

        env: dict[str, str] = field(default_factory=dict)
        """Environment variables set on every host of the job. They are part of
        the config the controller may log and save, so keep secrets out; set
        those in the submit shell, which the job inherits."""

        def __post_init__(self) -> None:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", self.job_name):
                raise ValueError(
                    "launcher.job_name must be non-empty and contain only letters, "
                    f"digits, '_' or '-', got {self.job_name!r}"
                )

    def __init__(self, config: Config) -> None:
        self.config = config

    def plan(self, config: Controller.Config, args: list[str]) -> LaunchPlan:
        layout = self._layout(
            compute_trainer_world_size(config.trainer.parallelism),
            compute_generator_world_size(config.generator.parallelism),
            config.num_generators,
        )
        return LaunchPlan(
            job_name=f"{self.config.job_name}-{uuid.uuid4().hex[:6]}",
            layout=layout,
            controller_args=list(args),
            env={**self.config.env, LAYOUT_ENV: layout.to_json()},
            dump_folder=config.dump_folder,
        )

    def _layout(
        self, trainer_world_size: int, generator_world_size: int, num_generators: int
    ) -> Layout:
        """Place the trainer, then each generator, filling one node before the next.

        Rules and examples: the "Layout" section of
        ``torchtitan/rl/actors/monarch/README.md``. A role using whole nodes gets a
        mesh named after the role; a smaller role goes on a one-node mesh
        ``node_<k>``, which other smaller roles may share.
        """
        gpus_per_node = self.gpus_per_node()
        role_world_sizes = {
            "trainer": trainer_world_size,
            **dict.fromkeys(generator_role_names(num_generators), generator_world_size),
        }
        mesh_nodes: dict[str, int] = {}
        role_mesh: dict[str, str] = {}
        # The one-node mesh that smaller roles are filling, and its free GPUs.
        num_shared_meshes, shared_mesh, free_gpus = 0, "", 0
        for role, world_size in role_world_sizes.items():
            if world_size >= gpus_per_node:
                # Monarch spawns the same number of procs on every host of a mesh,
                # and each node belongs to one mesh, so a multi-node role takes
                # whole nodes.
                if world_size % gpus_per_node:
                    raise ValueError(
                        f"{role} world size ({world_size}) is larger than a node "
                        f"and not a multiple of gpus_per_node ({gpus_per_node})."
                    )
                mesh_nodes[role] = world_size // gpus_per_node
                role_mesh[role] = role
                # Roles placed after this one start a new node, so the free GPUs
                # of the node being filled stay idle.
                free_gpus = 0
                continue
            if world_size > free_gpus:
                shared_mesh = f"node_{num_shared_meshes}"
                num_shared_meshes += 1
                mesh_nodes[shared_mesh] = 1
                free_gpus = gpus_per_node
            role_mesh[role] = shared_mesh
            free_gpus -= world_size
        total_gpus = sum(mesh_nodes.values()) * gpus_per_node
        idle_gpus = total_gpus - sum(role_world_sizes.values())
        if idle_gpus:
            logger.warning(
                f"{idle_gpus} of {total_gpus} GPUs stay idle; role -> mesh: {role_mesh}"
            )
        return Layout(
            gpus_per_node=gpus_per_node, mesh_nodes=mesh_nodes, role_mesh=role_mesh
        )

    @abc.abstractmethod
    def gpus_per_node(self) -> int:
        """GPUs on each allocated node."""

    @abc.abstractmethod
    def submit(self, plan: LaunchPlan) -> str:
        """Submit a job that sets ``plan.env`` on every host and runs
        ``python -m torchtitan.rl.train`` with ``plan.controller_args``; return
        its job handle."""

    @abc.abstractmethod
    async def acquire_hosts(self, layout: Layout) -> HostMeshes:
        """Inside the job, attach to its hosts and map them to ``layout``'s roles.
        The scheduler ends the workers when the controller exits."""


class MonarchControllerWithLauncher(Controller):
    """A ``Controller`` that runs the RL services on the hosts of a submitted job.

    A launch recipe returns its ``Config``: an RL recipe plus the launcher that
    runs it on a cluster. ``Controller.Config`` knows nothing about launchers;
    this ``Config`` adds one at the root, so ``--override`` and the other
    ``torchtitan.rl.train`` arguments work unchanged, and ``build()`` builds this
    class. Example::

        def my_rl_slurm() -> MonarchControllerWithLauncher.Config:
            return MonarchControllerWithLauncher.Config.from_controller_config(
                my_rl(), launcher=SlurmLauncher.Config(gpus_per_node=8)
            )
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Controller.Config):
        launcher: MonarchLauncher.Config
        """The scheduler launcher, e.g. ``SlurmLauncher.Config``."""

        def __post_init__(self) -> None:
            Controller.Config.__post_init__(self)
            # The launcher's hosts are passed as host_meshes, which only
            # MonarchActorSystem takes.
            if not isinstance(self.actor_system, MonarchActorSystem.Config):
                raise ValueError(
                    "MonarchControllerWithLauncher needs actor_system to be a "
                    "MonarchActorSystem.Config, got "
                    f"{type(self.actor_system).__qualname__}."
                )

        @classmethod
        def from_controller_config(
            cls, config: Controller.Config, *, launcher: MonarchLauncher.Config
        ) -> MonarchControllerWithLauncher.Config:
            """Wrap ``config``; its field values are shared, not copied."""
            return cls(
                **{f.name: getattr(config, f.name) for f in dataclasses.fields(config)},
                launcher=launcher,
            )

    async def _build_actor_system(self) -> MonarchActorSystem:
        # Raises unless submit started this job.
        layout = Layout.from_env()
        host_meshes = await self.config.launcher.build().acquire_hosts(layout)
        return self.config.actor_system.build(host_meshes=host_meshes)
