# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Top-of-file import hook installing TorchTitan's single static GPU memory pool.

Purpose and Design Rationale
----------------------------
Some third-party model libraries (for example ``fla`` / Triton linear-attention kernels
imported by ``OLMo-Hybrid``, ``Qwen4``, and ``Kimi-Linear``) query CUDA device capability
at module import time, initializing PyTorch's default CUDA caching allocator before
``main()`` executes. Importing this module at the top of a training script (before model
imports) installs the process-global single static GPU memory pool deterministically
while keeping all imports cleanly at the top of the file.
"""

import torch

from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    install_global_unified_pool,
)

if torch.cuda.is_available():
    install_global_unified_pool()
