# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared process environment defaults for TorchTitan RL jobs."""

from __future__ import annotations

import os
import sys
import warnings


RL_ENV_DEFAULTS: dict[str, str] = {
    # Expandable segments prevent reserved but unallocated memory from blocking
    # DeepEP buffers and CUDA graph pools.
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "NCCL_DEBUG": "WARN",
}


def apply_env_defaults() -> None:
    """Apply TorchTitan RL defaults without replacing existing values."""
    allocator_conf = os.environ.get("PYTORCH_ALLOC_CONF")
    legacy_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    if legacy_conf is not None and legacy_conf != allocator_conf:
        raise ValueError(
            "Use PYTORCH_ALLOC_CONF and unset PYTORCH_CUDA_ALLOC_CONF; "
            "the legacy variable is only supported as an identical compatibility copy."
        )
    if allocator_conf is None and "torch" in sys.modules:
        warnings.warn(
            "The 'torch' module has already been imported. Setting "
            "the default PYTORCH_ALLOC_CONF may not have an effect. "
            "Set PYTORCH_ALLOC_CONF before importing torch.",
            stacklevel=2,
        )
    for key, value in RL_ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)
    # TODO: remove this mirror once vLLM's KV-connector check reads expandable_segments
    # from PYTORCH_ALLOC_CONF too: https://github.com/vllm-project/vllm/pull/54351
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        os.environ["PYTORCH_ALLOC_CONF"],
    )


def apply_cpu_proc_env_defaults() -> None:
    """Default ``OMP_NUM_THREADS`` to 1 in a CPU proc; an explicit value wins.

    unset:      torch starts one OpenMP thread per physical core for large elementwise ops
    default 1:  torch and BLAS math stay on 1 core, leaving cores for co-located GPU actors
    """
    # Read once when torch or numpy loads: this module and its parent packages import neither.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
