# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit DeepEP v2 Expert Parallelism communication backend.

Purpose and Design Rationale
----------------------------
Explicitly wraps TorchTitan's DeepEP v2 primitives
(``torchtitan.distributed.deepep.deepep.dispatch_tokens``, ``combine_tokens``, and
``sync_combine``) behind the ``ExpertCommBackend`` interface. Imported ONLY when the
user explicitly configures ``expert_comm_backend="deepep"``; if ``deep_ep`` is not
installed, importing this module fails loudly with ``ImportError`` (zero silent fallback
to NCCL).

Academic Background and Formal Definitions
------------------------------------------
- **NVLink + RDMA Asymmetric Low-Latency All-to-All (DeepEP)**: Uses hardware-direct
  NVSHMEM / IBGDA symmetric buffers to execute token dispatch and combine asynchronously
  with minimal SM occupancy, enabling fine-grained DualPipe / MoE compute-comm overlap.

Public API Overview
-------------------
- ``DeepEpDispatchState``: Wraps TorchTitan's ``deepep.DispatchState`` and router scores.
- ``DeepEpBackend``: Explicit ``ExpertCommBackend`` implementation backed by DeepEP v2.
  - ``dispatch(hidden_states, topk_indices, topk_weights, num_experts, ep_group)``
  - ``combine(expert_outputs, state)``

Example
-------
>>> # Only import when deep_ep >= 2.0.0 is installed in the environment:
>>> # from torchtitan.distributed.execution_plan.parallel.ep_deepep import DeepEpBackend

References
----------
- DeepSeek-AI, "DeepSeek-V3 Technical Report," arXiv:2412.19437, 2024.
- DeepSeek-AI, "DeepEP: An Efficient Expert-Parallel Communication Library," 2025.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from torchtitan.distributed.deepep.deepep import (
    DispatchState,
    combine_tokens,
    dispatch_tokens,
    sync_combine,
)


@dataclass(slots=True)
class DeepEpDispatchState:
    """Wraps DeepEP v2 `DispatchState` and permuted router weights for `combine`."""

    inner_state: DispatchState
    permuted_scores: torch.Tensor


class DeepEpBackend:
    """Explicit DeepEP v2 Expert Parallelism backend wrapping `torchtitan.distributed.deepep`."""

    name: str = "deepep"

    @torch.compiler.disable
    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        num_experts: int,
        ep_group: dist.ProcessGroup,
    ) -> tuple[torch.Tensor, torch.Tensor, DeepEpDispatchState]:
        """Dispatch routed tokens through DeepEP v2 `ElasticBuffer`."""
        routed_input, tokens_per_local_expert, permuted_scores, inner = dispatch_tokens(
            hidden_states=hidden_states,
            selected_experts_indices=topk_indices,
            top_scores=topk_weights,
            num_experts=num_experts,
            group=ep_group,
        )
        return (
            routed_input,
            tokens_per_local_expert.to(dtype=torch.int64),
            DeepEpDispatchState(inner_state=inner, permuted_scores=permuted_scores),
        )

    @torch.compiler.disable
    def combine(
        self,
        expert_outputs: torch.Tensor,
        state: DeepEpDispatchState,
    ) -> torch.Tensor:
        """Apply router scores and combine expert outputs back via DeepEP v2."""
        weighted = expert_outputs * state.permuted_scores.to(dtype=expert_outputs.dtype).unsqueeze(-1)
        out = combine_tokens(weighted, state.inner_state)
        sync_combine()
        return out
