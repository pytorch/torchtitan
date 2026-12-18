# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Call-signature adapters, side-channel mappings, glue wrappers, and optimizer specs.

Purpose and Design Rationale
----------------------------
Extracts the reusable adapter and metadata primitives out of ``capture.py`` into a
focused single-responsibility module:
- ``OptimizerSpec``: Exact per-parameter optimizer state byte accounting inspected from
  any concrete ``torch.optim.Optimizer`` or dtype-scaled default.
- ``_ArgSlot`` & ``StepCallAdapter``: Reconstructs structured ``(*args, **kwargs)`` for
  multi-input atomic modules (e.g. ``attention_mask``, ``position_embeddings=(cos, sin)``,
  ``use_cache=False``) and functionalizes in-place mutated side-channel mappings (e.g.
  Gemma-4 ``shared_kv_states``) into explicit tuple outputs.
- ``_SideChannelMapping``: Slotted by-reference mapping container compatible with both
  native sharding and TorchDynamo ``DictGuardManager``.
- ``GlueRegionModule``: Executable ``fx.GraphModule`` wrapper for coalesced inter-block
  functional glue operators.

Public API Overview
-------------------
- ``OptimizerSpec``
- ``StepCallAdapter``
- ``GlueRegionModule``
"""

from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
from torch.utils._pytree import tree_flatten


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    """Exact per-parameter optimizer state byte accounting derived from parameter dtypes.

    PyTorch optimizers (``AdamW``, ``Adam``, ``SGD(momentum>0)``, ``Muon``) allocate moment
    state tensors via ``torch.zeros_like(p)``, so each moment occupies ``p.element_size()``
    bytes per element (2 bytes for BF16/FP16, 4 bytes for FP32) rather than a hardcoded FP32
    constant. When ``bytes_per_param`` is explicitly provided (e.g. ``0`` for stateless SGD
    or a custom FP32 master-weight optimizer), it overrides the dtype-scaled calculation.
    """

    kind: str
    bytes_per_param: int | None = None
    state_tensors_per_param: int = 2

    def opt_bytes_for_param(self, param: torch.Tensor) -> int:
        """Compute exact optimizer state bytes for ``param``."""
        if self.bytes_per_param is not None:
            return int(param.numel()) * int(self.bytes_per_param)
        return int(param.numel()) * int(param.element_size()) * int(self.state_tensors_per_param)

    @classmethod
    def from_optimizer(cls, optimizer: torch.optim.Optimizer | None) -> "OptimizerSpec":
        """Inspect a concrete PyTorch optimizer to determine exact state memory per parameter."""
        if optimizer is None:
            return cls(kind="AdamW", bytes_per_param=None, state_tensors_per_param=2)
        name = type(optimizer).__name__
        elem_sizes = {
            int(p.element_size())
            for g in optimizer.param_groups
            for p in g.get("params", ())
            if isinstance(p, torch.Tensor)
        }
        uniform_elem = next(iter(elem_sizes)) if len(elem_sizes) == 1 else None
        if name == "SGD":
            momentum = any(float(g.get("momentum", 0.0)) > 0.0 for g in optimizer.param_groups)
            tensors = 1 if momentum else 0
            bpp = (
                (tensors * uniform_elem)
                if uniform_elem is not None
                else (0 if not momentum else None)
            )
            return cls(kind="SGD", bytes_per_param=bpp, state_tensors_per_param=tensors)
        if name in ("Adam", "AdamW"):
            amsgrad = any(bool(g.get("amsgrad", False)) for g in optimizer.param_groups)
            tensors = 3 if amsgrad else 2
            bpp = (tensors * uniform_elem) if uniform_elem is not None else None
            return cls(kind=name, bytes_per_param=bpp, state_tensors_per_param=tensors)
        if name in ("Adafactor", "Muon"):
            tensors = 1
            bpp = (tensors * uniform_elem) if uniform_elem is not None else None
            return cls(kind=name, bytes_per_param=bpp, state_tensors_per_param=tensors)
        bpp = (2 * uniform_elem) if uniform_elem is not None else None
        return cls(kind=name, bytes_per_param=bpp, state_tensors_per_param=2)


@dataclass(frozen=True, slots=True)
class _ArgSlot:
    """Placeholder pointing to index ``idx`` inside a step's flat positional input tuple."""

    idx: int


class _SideChannelMapping:
    """By-reference mapping container immune to dict cloning and Dynamo PyDict_Watch.

    Wrapping an exact internal ``dict`` in a plain slotted object preserves mutation
    semantics across atomic step boundaries while staying cleanly traceable under
    ``torch.compile`` / TorchDynamo ``DictGuardManager``.
    """

    __slots__ = ("_data",)

    def __init__(self, initial: MutableMapping[Any, Any] | None = None) -> None:
        self._data: dict[Any, Any] = dict(initial) if initial is not None else {}

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[key] = value

    def __delitem__(self, key: Any) -> None:
        del self._data[key]

    def __contains__(self, key: Any) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def get(self, key: Any, default: Any = None) -> Any:
        return self._data.get(key, default)

    def keys(self) -> Any:
        return self._data.keys()

    def values(self) -> Any:
        return self._data.values()

    def items(self) -> Any:
        return self._data.items()

    def pop(self, key: Any, *args: Any) -> Any:
        return self._data.pop(key, *args)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        return self._data.setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._data.update(*args, **kwargs)


@dataclass(slots=True)
class StepCallAdapter:
    """Reconstructs structured ``(*args, **kwargs)`` from flat positional ValueId tensors.

    Also functionalizes in-place mutated container kwargs (e.g. Gemma-4 ``shared_kv_states``)
    into explicit tuple outputs so inter-layer side-channel tensors participate cleanly in
    autograd, pipeline P2P, activation liveness, and unified pool packing.
    """

    args_template: tuple[Any, ...]
    kwargs_template: dict[str, Any]
    mutated_dict_outputs: tuple[tuple[str, Any], ...] = ()
    side_channel_kw_names: frozenset[str] = field(default_factory=frozenset)

    def build_call(self, flat_inputs: tuple[Any, ...]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Substitute ``_ArgSlot`` markers with tensors from ``flat_inputs``."""
        wrap_kw_names = self.side_channel_kw_names or {kw for kw, _ in self.mutated_dict_outputs}

        def _resolve(obj: Any) -> Any:
            if isinstance(obj, _ArgSlot):
                return flat_inputs[obj.idx]
            if isinstance(obj, MutableMapping):
                return {k: _resolve(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_resolve(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_resolve(v) for v in obj)
            return obj

        args = _resolve(self.args_template)
        kwargs = _resolve(self.kwargs_template)
        for kw_name in wrap_kw_names:
            val = kwargs.get(kw_name)
            if isinstance(val, (MutableMapping, _SideChannelMapping)):
                kwargs[kw_name] = _SideChannelMapping(val)
        return tuple(args), dict(kwargs)

    def invoke(self, fn: Callable[..., Any], flat_inputs: tuple[Any, ...]) -> Any:
        """Invoke ``fn`` with reconstructed ``(*args, **kwargs)``, appending side-channel outputs."""
        args, kwargs = self.build_call(flat_inputs)
        out = fn(*args, **kwargs)
        if not self.mutated_dict_outputs:
            return out
        flat_out = [t for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor)]
        for kw_name, dict_key in self.mutated_dict_outputs:
            container = kwargs.get(kw_name)
            if (
                isinstance(container, (MutableMapping, _SideChannelMapping))
                and dict_key in container
            ):
                for t in tree_flatten(container[dict_key])[0]:
                    if isinstance(t, torch.Tensor):
                        flat_out.append(t)
        return tuple(flat_out)


_SHAPE_ARG_OPS = frozenset(
    {
        "view",
        "_unsafe_view",
        "reshape",
        "expand",
        "new_empty",
        "empty",
        "zeros",
        "ones",
        "full",
    }
)


def _op_base_name(target: Any) -> str:
    name = getattr(target, "__name__", str(target))
    # Handle OpOverload names like "aten.view.default" -> "view".
    parts = str(name).replace("aten::", "").split(".")
    if len(parts) >= 2 and parts[0] == "aten":
        return parts[1]
    return parts[0]


def _rescale_shape_arg(
    dims: Any,
    *,
    b_traced: int,
    b_cur: int,
    s_traced: int,
    s_cur: int,
    s_ref_max: int,
) -> Any:
    if not isinstance(dims, (list, tuple)) or not dims or not all(isinstance(d, int) for d in dims):
        return dims
    out = list(dims)
    bs_traced = b_traced * s_traced
    bs_cur = b_cur * s_cur
    if len(out) == 2 and bs_traced > 0 and out[0] > 0 and (
        out[0] == bs_traced or (out[0] == b_traced * s_ref_max)
    ):
        # Flattened [B * S, D] projection input before aten.mm.
        if (out[0] * bs_cur) % bs_traced == 0:
            out[0] = (out[0] * bs_cur) // bs_traced
    elif len(out) == 1 and bs_traced > 0 and out[0] == bs_traced:
        out[0] = bs_cur
    elif len(out) >= 2 and b_traced > 0 and out[0] == b_traced:
        out[0] = b_cur
        d1 = out[1]
        if (
            s_traced > 0
            and d1 > 0
            and (d1 * s_cur) % s_traced == 0
            and (
                d1 == s_traced
                or d1 == s_ref_max
                or (s_ref_max > 0 and (s_ref_max % d1 == 0 or d1 % s_ref_max == 0))
            )
        ):
            out[1] = (d1 * s_cur) // s_traced
    return tuple(out) if isinstance(dims, tuple) else out


class GlueRegionModule(nn.Module):
    """Executable FX GraphModule wrapping one or more coalesced inter-block glue operators.

    Automatically rescales traced static batch/sequence literals inside shape-bearing ATen ops
    (``view``, ``_unsafe_view``, ``reshape``, ``expand``) when live inputs arrive with a
    CP-sharded sequence length (``S / cp``) or auto-tuned microbatch size (``B'``).
    """

    def __init__(
        self,
        graph_module: fx.GraphModule,
        region_name: str,
        *,
        traced_input_shapes: tuple[tuple[int, ...], ...] = (),
    ) -> None:
        super().__init__()
        self.graph_module = graph_module
        self.region_name = region_name
        self._traced_input_shapes = tuple(traced_input_shapes)
        self._rescaled_gms: dict[tuple[int, int], fx.GraphModule] = {}

    def _get_graph_for_inputs(self, args: tuple[Any, ...]) -> fx.GraphModule:
        if not self._traced_input_shapes:
            return self.graph_module
        # Find the first >=2D tensor input matching a traced input shape to derive (B, S) ratios.
        b_traced = 0
        s_traced = 0
        b_cur = 0
        s_cur = 0
        s_ref_max = max(
            (int(sh[1]) for sh in self._traced_input_shapes if len(sh) >= 2),
            default=0,
        )
        for arg, tr_sh in zip(args, self._traced_input_shapes):
            if isinstance(arg, torch.Tensor) and arg.ndim >= 2 and len(tr_sh) >= 2:
                b_traced, s_traced = int(tr_sh[0]), int(tr_sh[1])
                b_cur, s_cur = int(arg.shape[0]), int(arg.shape[1])
                break
        if b_traced <= 0 or s_traced <= 0 or (b_cur == b_traced and s_cur == s_traced):
            return self.graph_module

        cache_key = (b_cur, s_cur)
        cached = self._rescaled_gms.get(cache_key)
        if cached is not None:
            return cached

        new_graph = fx.Graph()
        env: dict[fx.Node, fx.Node] = {}
        for node in self.graph_module.graph.nodes:
            new_node = new_graph.node_copy(node, lambda orig: env[orig])
            if new_node.op == "call_function" and _op_base_name(new_node.target) in _SHAPE_ARG_OPS:
                new_args = list(new_node.args)
                for idx, a in enumerate(new_args):
                    if isinstance(a, (list, tuple)) and a and all(isinstance(x, int) for x in a):
                        new_args[idx] = _rescale_shape_arg(
                            a,
                            b_traced=b_traced,
                            b_cur=b_cur,
                            s_traced=s_traced,
                            s_cur=s_cur,
                            s_ref_max=s_ref_max,
                        )
                new_node.args = tuple(new_args)
            env[node] = new_node
        rescaled = fx.GraphModule(self.graph_module, new_graph)
        self._rescaled_gms[cache_key] = rescaled
        return rescaled

    def forward(self, *args: Any) -> Any:
        gm = self._get_graph_for_inputs(args)
        return gm(*args)
