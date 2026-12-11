# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parameter inventory: every parameter of a meta-device model with what the
memory model needs to know about it.

The inventory is built from the model config's declarative ``ShardingConfig``
placements, so it needs no per-model formulas:

- a parameter sharded on the ``ep`` axis is a routed-expert parameter: EP
  splits it, and FSDP shards it over the ``edp_shard`` axis;
- a parameter sharded on the ``tp`` axis is split ``tp`` ways; every other
  dense parameter is whole on each TP rank;
- the optimizer that owns it comes from the recipe's ``OptimizersContainer``
  patterns (first match wins, as in ``OptimizersContainer``).

Build the model config with ``tensor_parallel_degree > 1`` and
``expert_parallel_degree > 1`` so that the TP and EP placements are declared;
the degrees themselves don't matter, the footprint formulas take them from a
``MeshShape``.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal
from unittest import mock

import torch

from torchtitan.distributed.parallelism_context import MeshAxisName


# Bytes per element of each compute precision. DistMoE's MXFP8 expert weights
# share one quantized copy between forward and backward but keep two e8m0
# scale tensors (FPROP and DGRAD layouts), each one byte per 32 elements.
COMPUTE_BYTES = {"bf16": 2.0, "fp32": 4.0, "mxfp8": 1.0 + 2.0 / 32}
DTYPE_BYTES = {"bfloat16": 2, "float32": 4}
# State tensors per parameter, each in the parameter dtype.
_OPTIMIZER_STATES = {"AdamW": 2, "Adam": 2, "DistMuon": 1, "Muon": 1}

Precision = Literal["bf16", "mxfp8"]


@dataclass(frozen=True, slots=True)
class ParamRecord:
    """One parameter at its global (unsharded) shape.

    Attributes:
        fqn: Fully qualified name.
        shape: Global shape.
        unit: FSDP unit / pipeline position: the decoder layer index; -1 for
            parameters registered before the decoder layers (embedding);
            ``num_layers`` for those after them (final norm, LM head).
        is_expert: Sharded on the EP axis (routed experts).
        tp_dim: Tensor dim TP shards, or None if whole on every TP rank.
        compute_bytes: Bytes per element of the copy the matmuls run on.
        optimizer_state_bytes: Optimizer state bytes per element.
    """

    fqn: str
    shape: tuple[int, ...]
    unit: int
    is_expert: bool
    tp_dim: int | None
    compute_bytes: float
    optimizer_state_bytes: int

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


def _sharded_dims(layout) -> dict[str, int]:
    """Mesh axis name -> the tensor dim it shards, for one SPMD layout."""
    out = {}
    for axis, axis_type in layout.local_type.items():
        dim = getattr(axis_type, "dim", None)
        if dim is not None:
            out[str(axis)] = dim
    if layout.partition_spec is not None:
        for dim, entry in enumerate(layout.partition_spec):
            axes = (
                () if entry is None else entry if isinstance(entry, tuple) else (entry,)
            )
            for axis in axes:
                out[str(axis)] = dim
    return out


def _optimizer_state_bytes(
    fqn: str, optimizer_configs: Sequence, master_dtype: str
) -> int:
    """State tensors x bytes of the first optimizer whose pattern matches;
    states follow the parameter dtype unless the optimizer sets
    ``moment_dtype``."""
    for cfg in optimizer_configs:
        if re.search(cfg.pattern, fqn):
            name = type(cfg).__qualname__.split(".")[0]
            if name not in _OPTIMIZER_STATES:
                raise ValueError(f"unknown optimizer {name!r} for {fqn}")
            moment = getattr(cfg, "moment_dtype", "parameter")
            dtype = master_dtype if moment == "parameter" else moment
            return _OPTIMIZER_STATES[name] * DTYPE_BYTES[dtype]
    raise ValueError(f"no optimizer pattern matches {fqn}")


def build_param_inventory(
    model_config,
    *,
    optimizer_configs: Sequence,
    master_dtype: str,
    param_dtype: str,
    expert_precision: Precision,
) -> list[ParamRecord]:
    """Build the model on the meta device and record every parameter.

    Args:
        model_config: A model config built with TP > 1 and EP > 1.
        optimizer_configs: ``OptimizersContainer.Config.optimizers`` of the recipe.
        master_dtype: ``PrecisionConfig.dtype``, the stored parameters.
        param_dtype: ``PrecisionConfig.param_dtype``, the compute copy of
            parameters that are not quantized.
        expert_precision: Compute precision of the routed experts.
    """
    with torch.device("meta"), without_flash_attention_kernels():
        model = model_config.build()

    param_bytes = {"bfloat16": "bf16", "float32": "fp32"}[param_dtype]
    records = []
    seen_layers = False
    for mod_name, mod in model.named_modules():
        # TODO: Module keeps its ShardingConfig in a private attribute; read
        # it through a public accessor once Module has one.
        sharding = getattr(mod, "_sharding_config", None)
        for name, p in mod.named_parameters(recurse=False):
            fqn = f"{mod_name}.{name}" if mod_name else name
            dims = {}
            if sharding is not None and name in sharding.state_shardings:
                dims = _sharded_dims(sharding.state_shardings[name])
            is_expert = MeshAxisName.EP.value in dims
            if is_expert and dims[MeshAxisName.EP.value] != 0:
                raise ValueError(f"{fqn}: EP must shard dim 0 (experts)")
            m = re.match(r"layers\.(\d+)\.", fqn)
            seen_layers |= m is not None
            compute_bytes = COMPUTE_BYTES[
                expert_precision if is_expert else param_bytes
            ]
            records.append(
                ParamRecord(
                    fqn=fqn,
                    shape=tuple(p.shape),
                    unit=int(m.group(1)) if m else (_AFTER if seen_layers else -1),
                    is_expert=is_expert,
                    tp_dim=dims.get(MeshAxisName.TP.value),
                    compute_bytes=compute_bytes,
                    optimizer_state_bytes=_optimizer_state_bytes(
                        fqn, optimizer_configs, master_dtype
                    ),
                )
            )
    num_layers = 1 + max(r.unit for r in records if r.unit != _AFTER)
    return [r if r.unit != _AFTER else replace(r, unit=num_layers) for r in records]


_AFTER = -2  # placeholder for parameters after the decoder layers


def without_flash_attention_kernels():
    """Build a model without picking a FlashAttention kernel.

    TODO: VarlenInnerAttention picks its kernel at build time, which needs
    flash_attn installed on Blackwell even when no kernel will run (a meta or
    fake-tensor build). The memory model never launches attention.
    """
    return mock.patch(
        "torchtitan.tools.utils.get_cuda_flash_attention_impl", return_value=None
    )
