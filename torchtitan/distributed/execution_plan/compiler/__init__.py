# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native binary plan compiler and AOTAutograd F/Bx/Bw block compilation layer.

Purpose and Design Rationale
----------------------------
Bridges verified Rust execution plans (`CompiledPlan`) and PyTorch module blocks to
native compiled binaries:
- ``native_build``: compiles the C++20 unified memory pool (`ep_unified_pool.so`) and
  Rust-generated native execution plans (`ep_plan_<hash>.so`) with atomic content-addressed
  caching across distributed ranks.
- ``aot_blocks``: splits arbitrary PyTorch blocks into exact `Forward` (`F`),
  `BackwardInput` (`B_x`), and `BackwardWeight` (`B_w`) executables (with selective
  activation checkpointing and AOTInductor / FX joint-graph compilation).

Public API Overview
-------------------
- ``CudaToolchainPaths``: Resolved CUDA/Python include and library directories.
- ``resolve_cuda_toolchain()``: Discover CUDA headers and `libcudart.so` or fail loudly.
- ``build_unified_pool_so(...)``: Compile and cache `ep_unified_pool.so`.
- ``compile_and_load_plan_module(...)``: Invoke Rust `generate_native_plan_code`, compile
  `ep_plan_<hash>.so`, and dynamically load the native C++20 execution module.
- ``AotJointSplitGraph``, ``SplitBackwardContext``, ``SplitBlockRunner``, ``AotBlockCompiler``:
  AOTAutograd joint-graph `1.0x`-FLOP `F/Bx/Bw` splitting and native Inductor block compilation.

Example
-------
>>> from torchtitan.distributed.execution_plan.compiler import SplitBlockRunner
>>> import torch.nn as nn
>>> runner = SplitBlockRunner(nn.Linear(8, 8), remat_mode="none")
>>> runner.remat_mode
'none'
"""

from torchtitan.distributed.execution_plan.compiler.aot_blocks import (
    AotBlockCompiler,
    AotJointSplitGraph,
    SplitBackwardContext,
    SplitBlockRunner,
)
from torchtitan.distributed.execution_plan.compiler.native_build import (
    CudaToolchainPaths,
    build_native_plan_so,
    build_unified_pool_so,
    compile_and_load_plan_module,
    load_native_extension,
    resolve_cuda_toolchain,
)

__all__ = [
    "AotBlockCompiler",
    "AotJointSplitGraph",
    "CudaToolchainPaths",
    "SplitBackwardContext",
    "SplitBlockRunner",
    "build_native_plan_so",
    "build_unified_pool_so",
    "compile_and_load_plan_module",
    "load_native_extension",
    "resolve_cuda_toolchain",
]
