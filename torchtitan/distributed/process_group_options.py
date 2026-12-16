# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch.distributed as dist
from torch._C._distributed_c10d import Backend as C10dBackend


@dataclass(kw_only=True, slots=True)
class ProcessGroupOptions:
    """Options for the process group of one mesh axis. Each subclass names its
    ``backend`` and builds that backend's ``backend_options``."""

    @property
    def backend(self) -> str:
        """The process-group backend these options are for, e.g. ``"nccl"``."""
        raise NotImplementedError

    @property
    def backend_options(self) -> C10dBackend.Options | None:
        """The backend's options object; None: the backend's defaults."""
        return None

    @property
    def backend_override(self) -> str | tuple[str, C10dBackend.Options]:
        """The backend, or ``(backend, options)``, that DeviceMesh takes for one axis."""
        options = self.backend_options
        return self.backend if options is None else (self.backend, options)


@dataclass(kw_only=True, slots=True)
class NCCLProcessGroupOptions(ProcessGroupOptions):
    """NCCL communicator options for the process group of one mesh axis."""

    min_ctas: int | None = None
    """Lower bound on the CTAs (channels) per collective; None: NCCL's choice."""

    max_ctas: int | None = None
    """Upper bound on the CTAs per collective; None: NCCL's choice."""

    split_share: bool | None = None
    """Whether a communicator split from a parent shares the parent's resources;
    False gives it its own channels and buffers (DistMuon's capped transport
    groups). None: NCCL's choice."""

    @property
    def backend(self) -> str:
        return "nccl"

    @property
    def backend_options(self) -> C10dBackend.Options:
        if not dist.is_nccl_available():
            raise ValueError("NCCLProcessGroupOptions requires PyTorch built with NCCL")
        options = dist.ProcessGroupNCCL.Options()
        if self.min_ctas is not None:
            options.config.min_ctas = self.min_ctas
        if self.max_ctas is not None:
            options.config.max_ctas = self.max_ctas
        if self.split_share is not None:
            # pyrefly: ignore [missing-attribute]
            options.config.split_share = int(self.split_share)
        return options
