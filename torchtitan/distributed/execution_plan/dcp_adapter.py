# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Transparent logical-FQN Distributed Checkpoint (DCP) adapter for Execution Plans.

Purpose and Design Rationale
----------------------------
Ensures checkpoints saved under ANY compiled execution plan (e.g. 8-stage Zero-Bubble
pipeline with `CpuOffload` or 2D `HSDP` + `EP`) are 100% portable and reloadable under
ANY OTHER topology or parallelism plan (e.g. 16-GPU `FSDP2` + `TP=4`) by mapping every
materialized state back to its canonical unparallelized logical module FQN:
- For `FSDP2` / `HSDP` / `TP` `DTensor` parameters, exposes the `DTensor` directly under
  its canonical logical FQN (`torch.distributed.checkpoint.state_dict` resharding handles
  arbitrary mesh topology changes natively!).
- For `CpuStateOffloadManager` slots, exports and restores the pinned CPU master
  parameters directly under the exact same logical FQNs without requiring GPU HBM.
- For tied / looped weights sharing one `StateId`, deduplicates canonical parameter keys
  using the primary FQN (`state_id_to_fqns[sid][0]`) while keeping tied references intact.

Public API Overview
-------------------
- ``ExecutionPlanDcpAdapter``: Implements PyTorch DCP ``Stateful`` protocol
  (``state_dict()`` and ``load_state_dict(state_dict)``) over logical FQNs.
  - ``save_checkpoint(checkpoint_dir)``: Save distributed checkpoint via ``torch.distributed.checkpoint.save``.
  - ``load_checkpoint(checkpoint_dir)``: Load distributed checkpoint via ``torch.distributed.checkpoint.load``.

Example
-------
>>> import torch, torch.nn as nn
>>> from torchtitan.distributed.execution_plan.capture import capture_model_graph
>>> from torchtitan.distributed.execution_plan.dcp_adapter import ExecutionPlanDcpAdapter
>>> m = nn.Sequential(nn.Linear(8, 8))
>>> cap = capture_model_graph(m, (torch.randn(2, 8),))
>>> adapter = ExecutionPlanDcpAdapter(captured=cap, materialized=None)
>>> sorted(adapter.state_dict().keys())
['0.bias', '0.weight']
"""

from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp

from torchtitan.distributed.execution_plan.capture import CapturedModelGraph
from torchtitan.distributed.execution_plan.runtime.materialize import MaterializedPlan


class ExecutionPlanDcpAdapter:
    """Logical-FQN checkpoint adapter supporting transparent cross-plan DCP resharding."""

    def __init__(
        self,
        *,
        captured: CapturedModelGraph,
        materialized: MaterializedPlan | None,
    ) -> None:
        self.captured = captured
        self.materialized = materialized

    def state_dict(self) -> dict[str, Any]:
        """Collect all local-rank parameter tensors keyed strictly by canonical logical FQN."""
        out: dict[str, Any] = {}
        if self.materialized is None:
            for sid, fqns in enumerate(self.captured.state_id_to_fqns):
                _ = sid
                canonical_fqn = fqns[0]
                mod = self.captured.fqn_to_module[canonical_fqn]
                for pname, param in mod.named_parameters():
                    out[f"{canonical_fqn}.{pname}"] = param.detach()
            return out

        for sid, handle in sorted(self.materialized.state_handles.items()):
            if not handle.is_local_rank_member:
                continue
            canonical_fqn = handle.fqns[0]
            if handle.kind == "cpu_offload":
                slot = self.materialized.cpu_state_offload.slots[sid]
                pnames = [n for n, _ in handle.module.named_parameters()]
                for pname, cpu_p in zip(pnames, slot.cpu_params, strict=True):
                    out[f"{canonical_fqn}.{pname}"] = cpu_p.detach()
            else:
                for pname, param in handle.module.named_parameters():
                    out[f"{canonical_fqn}.{pname}"] = param.detach()
        return out

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore logical-FQN tensors into materialized GPU DTensors or pinned CPU slots."""
        if self.materialized is None:
            for fqns in self.captured.state_id_to_fqns:
                canonical_fqn = fqns[0]
                mod = self.captured.fqn_to_module[canonical_fqn]
                with torch.no_grad():
                    for pname, param in mod.named_parameters():
                        key = f"{canonical_fqn}.{pname}"
                        if key in state_dict:
                            param.copy_(state_dict[key].to(device=param.device, dtype=param.dtype))
            return

        with torch.no_grad():
            for sid, handle in sorted(self.materialized.state_handles.items()):
                if not handle.is_local_rank_member:
                    continue
                canonical_fqn = handle.fqns[0]
                if handle.kind == "cpu_offload":
                    slot = self.materialized.cpu_state_offload.slots[sid]
                    pnames = [n for n, _ in handle.module.named_parameters()]
                    for pname, cpu_p in zip(pnames, slot.cpu_params, strict=True):
                        key = f"{canonical_fqn}.{pname}"
                        if key in state_dict:
                            cpu_p.copy_(state_dict[key].to(device="cpu", dtype=cpu_p.dtype))
                else:
                    for pname, param in handle.module.named_parameters():
                        key = f"{canonical_fqn}.{pname}"
                        if key in state_dict:
                            src = state_dict[key]
                            if hasattr(param, "to_local") and hasattr(src, "to_local"):
                                param.to_local().copy_(src.to_local())
                            else:
                                param.copy_(src.to(device=param.device, dtype=param.dtype))

    def save_checkpoint(self, checkpoint_dir: str | Path) -> Path:
        """Persist distributed logical-FQN checkpoint to `checkpoint_dir` via PyTorch DCP."""
        out_dir = Path(checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dcp.save(
            state_dict={"model": self},
            checkpoint_id=str(out_dir),
        )
        return out_dir

    def load_checkpoint(self, checkpoint_dir: str | Path) -> None:
        """Restore distributed logical-FQN checkpoint from `checkpoint_dir` via PyTorch DCP."""
        dcp.load(
            state_dict={"model": self},
            checkpoint_id=str(Path(checkpoint_dir)),
        )
