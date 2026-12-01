# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Two precision-specific Dist-MoE contexts for the mixed Qwen3 RL recipe.

The standard runtime owns one uniform-precision context. This recipe-level
composition keeps NVFP4 and BF16 scratch/activation storage independent without
changing that runtime or the model's parameter and checkpoint layout. Pipeline
parallelism and GraphTrainer are not supported by this recipe runtime.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from torchtitan.config import Configurable, derive
from torchtitan.models.common.dist_moe import (
    DistMoeRoutedExperts,
    DistMoeRuntime,
    NVFP4FwdBF16BwdDistMoeRoutedExperts,
)

if TYPE_CHECKING:
    from torch.distributed.pipelining.schedules import PipelineScheduleMulti
    from torchtitan.distributed.parallelism_context import ParallelismContext


class MixedQwen3DistMoeRuntime(Configurable):
    """Compose uniform runtimes for NVFP4 experts and the BF16 final blocks."""

    @dataclass(kw_only=True, slots=True)
    class Config(DistMoeRuntime.Config):
        """Use the existing memory policy independently for each precision group."""

    def __init__(
        self,
        config: Config,
        *,
        model_parts: Sequence[torch.nn.Module],
        parallelism_context: ParallelismContext,
        device: torch.device,
        num_tokens_per_microbatch_per_dp_rank: int,
        pp_schedule: PipelineScheduleMulti | None,
    ) -> None:
        if parallelism_context.pp_enabled or pp_schedule is not None:
            raise ValueError("Mixed Qwen3 Dist-MoE runtime does not support PP")
        modules = tuple(
            dict.fromkeys(
                module
                for part in model_parts
                for module in part.modules()
                if isinstance(module, DistMoeRoutedExperts)
            )
        )
        types = (NVFP4FwdBF16BwdDistMoeRoutedExperts, DistMoeRoutedExperts)
        if any(type(module) not in types for module in modules):
            raise ValueError("Mixed Qwen3 runtime requires only NVFP4 and BF16 experts")
        groups = [
            [module for module in modules if type(module) is cls] for cls in types
        ]
        if not all(groups):
            raise ValueError("Mixed Qwen3 runtime requires both precision groups")
        self._runtimes: list[DistMoeRuntime] = []
        with ExitStack() as resources:
            for group in groups:
                # The view references existing modules; it does not copy or replace
                # model weights. Each standard runtime sees only its own group.
                view = torch.nn.ModuleList(group)
                runtime = derive(config, DistMoeRuntime.Config).build(
                    model_parts=[view],
                    parallelism_context=parallelism_context,
                    device=device,
                    num_tokens_per_microbatch_per_dp_rank=(
                        num_tokens_per_microbatch_per_dp_rank
                    ),
                    pp_schedule=None,
                )
                self._runtimes.append(runtime)
                resources.callback(runtime.close)
            self._resources = resources.pop_all()

    def set_num_local_input_tokens_per_call(self, num_tokens: int) -> None:
        """Give both rollout contexts the same per-step EP row count."""
        for runtime in self._runtimes:
            runtime.set_num_local_input_tokens_per_call(num_tokens)

    def close(self) -> None:
        """Close both contexts, including when one cleanup raises."""
        self._resources.close()
