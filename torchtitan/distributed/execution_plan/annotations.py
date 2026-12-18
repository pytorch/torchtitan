# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Declarative component annotation API and Open-Closed ComponentMatcherRegistry.

Purpose and Design Rationale
----------------------------
Replaces ad-hoc module-name string heuristics across capture, parallelism, and
rematerialization with a clean, typed, Open-Closed metadata layer:
1. Users can optionally mark custom or third-party modules with `@component(...)`,
   `mark_component(module, ...)`, or `annotate_model(model, rules)` to declare semantic
   roles (`MOE_EXPERTS`, `ATTENTION`, `LINEAR_ATTENTION`, `VISION_ENCODER`, etc.),
   supported parallelism axes, Domino-style micro-chunkability, and remat groups.
2. Unmodified models require zero annotations: `ComponentMatcherRegistry` resolves every
   submodule through prioritized `ComponentMatcher` plugins (`ExplicitAnnotationMatcher` ->
   `ModelConfigPlanMatcher` -> `StructuralComponentMatcher`), and custom matchers can be
   registered without modifying capture or materialization code.

Public API Overview
-------------------
- ``ComponentRole``: Canonical semantic roles for schedulable model components.
- ``ComponentSpec``: Immutable descriptor attached to or inferred for a module.
- ``component(...)``: Class decorator attaching a ``ComponentSpec`` to an ``nn.Module`` type.
- ``mark_component(...)``: Imperatively attach a ``ComponentSpec`` to an ``nn.Module`` instance.
- ``annotate_model(...)``: Declaratively annotate submodules matching glob patterns.
- ``get_component_spec(...)``: Read an explicit ``ComponentSpec`` if present.
- ``ComponentMatcher`` / ``ComponentMatcherRegistry`` / ``build_default_component_registry``.

Example
-------
>>> import torch.nn as nn
>>> from torchtitan.distributed.execution_plan.annotations import (
...     ComponentRole, ComponentSpec, component, get_component_spec,
... )
>>> @component(role=ComponentRole.MOE_EXPERTS, parallel_axes=("ep",), micro_chunkable=True)
... class DemoExperts(nn.Module):
...     pass
>>> get_component_spec(DemoExperts()).role
<ComponentRole.MOE_EXPERTS: 'moe_experts'>
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from fnmatch import fnmatchcase
from typing import Any, TypeVar

import torch.nn as nn

_SPEC_ATTR = "_ep_component_spec"
_ModT = TypeVar("_ModT", bound=nn.Module)
_ModClsT = TypeVar("_ModClsT", bound=type[nn.Module])


class ComponentRole(str, Enum):
    """Canonical semantic roles recognized by graph capture, parallelism, and optimization."""

    DENSE_BLOCK = "dense_block"
    ATTENTION = "attention"
    LINEAR_ATTENTION = "linear_attention"
    MOE_ROUTER = "moe_router"
    MOE_EXPERTS = "moe_experts"
    SHARED_EXPERT = "shared_expert"
    EMBEDDING = "embedding"
    SPARSE_TABLE = "sparse_table"
    LM_HEAD = "lm_head"
    VISION_ENCODER = "vision_encoder"
    NORM = "norm"
    CUSTOM = "custom"


def _coerce_role(role: ComponentRole | str) -> ComponentRole:
    if isinstance(role, ComponentRole):
        return role
    return ComponentRole(str(role).strip().lower())


@dataclass(frozen=True, slots=True)
class ComponentSpec:
    """Immutable semantic and scheduling specification for a model component."""

    role: ComponentRole
    parallel_axes: tuple[str, ...] = ()
    micro_chunkable: bool = False
    atomic_boundary: bool = False
    remat_group: str | None = None
    expert_dim: int | None = None
    tags: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", _coerce_role(self.role))
        valid_axes = {"dp_shard", "dp_replicate", "tp", "sp", "cp", "ep", "pp"}
        norm_axes = tuple(str(a).strip().lower() for a in self.parallel_axes)
        unknown = [a for a in norm_axes if a not in valid_axes]
        if unknown:
            raise ValueError(
                f"Unknown parallel_axes {unknown!r}; expected subset of {sorted(valid_axes)}."
            )
        object.__setattr__(self, "parallel_axes", norm_axes)

    @property
    def is_moe_experts(self) -> bool:
        return self.role == ComponentRole.MOE_EXPERTS


def component(
    *,
    role: ComponentRole | str,
    parallel_axes: tuple[str, ...] = (),
    micro_chunkable: bool = False,
    atomic_boundary: bool = False,
    remat_group: str | None = None,
    expert_dim: int | None = None,
    tags: dict[str, str] | None = None,
) -> Any:
    """Class decorator declaring a component's semantic role and parallelism capabilities."""
    spec = ComponentSpec(
        role=_coerce_role(role),
        parallel_axes=tuple(parallel_axes),
        micro_chunkable=bool(micro_chunkable),
        atomic_boundary=bool(atomic_boundary),
        remat_group=remat_group,
        expert_dim=expert_dim,
        tags=tuple(sorted((tags or {}).items())),
    )

    def _decorator(cls: _ModClsT) -> _ModClsT:
        setattr(cls, _SPEC_ATTR, spec)
        return cls

    return _decorator


def mark_component(
    module: _ModT,
    *,
    role: ComponentRole | str,
    parallel_axes: tuple[str, ...] = (),
    micro_chunkable: bool = False,
    atomic_boundary: bool = False,
    remat_group: str | None = None,
    expert_dim: int | None = None,
    tags: dict[str, str] | None = None,
) -> _ModT:
    """Imperatively attach a ``ComponentSpec`` to an ``nn.Module`` instance and return it."""
    spec = ComponentSpec(
        role=_coerce_role(role),
        parallel_axes=tuple(parallel_axes),
        micro_chunkable=bool(micro_chunkable),
        atomic_boundary=bool(atomic_boundary),
        remat_group=remat_group,
        expert_dim=expert_dim,
        tags=tuple(sorted((tags or {}).items())),
    )
    setattr(module, _SPEC_ATTR, spec)
    return module


def annotate_model(
    model: nn.Module,
    rules: dict[str, ComponentSpec],
) -> int:
    """Attach ``ComponentSpec`` descriptors to all submodules whose FQN matches glob patterns.

    Returns the number of submodules annotated.
    """
    annotated = 0
    for fqn, submod in model.named_modules():
        if not fqn:
            continue
        for pattern, spec in rules.items():
            if fnmatchcase(fqn, pattern):
                setattr(submod, _SPEC_ATTR, spec)
                annotated += 1
                break
    return annotated


def get_component_spec(module: nn.Module) -> ComponentSpec | None:
    """Return an explicitly attached ``ComponentSpec`` on ``module`` or its class, if any."""
    spec = getattr(module, _SPEC_ATTR, None)
    return spec if isinstance(spec, ComponentSpec) else None


class ComponentMatcher(ABC):
    """Open-Closed plugin interface classifying model submodules into ``ComponentSpec``s."""

    priority: int = 0

    @abstractmethod
    def match(
        self,
        fqn: str,
        module: nn.Module,
        root_model: nn.Module | None = None,
    ) -> ComponentSpec | None:
        """Return a ``ComponentSpec`` if this matcher recognizes ``module``, else ``None``."""


class ExplicitAnnotationMatcher(ComponentMatcher):
    """Highest-priority matcher honoring user `@component` / `mark_component` / `annotate_model`."""

    priority: int = 100

    def match(
        self,
        fqn: str,
        module: nn.Module,
        root_model: nn.Module | None = None,
    ) -> ComponentSpec | None:
        del fqn, root_model
        return get_component_spec(module)


class ModelConfigPlanMatcher(ComponentMatcher):
    """Matcher reading declarative `base_model_ep_plan` / `base_model_tp_plan` on model configs."""

    priority: int = 50

    def match(
        self,
        fqn: str,
        module: nn.Module,
        root_model: nn.Module | None = None,
    ) -> ComponentSpec | None:
        del module
        if root_model is None or not fqn:
            return None
        cfg = getattr(root_model, "config", None)
        ep_plan = getattr(cfg, "base_model_ep_plan", None) if cfg is not None else None
        if isinstance(ep_plan, dict):
            for pat, kind in ep_plan.items():
                if kind == "ep_dispatch_experts" and (
                    fnmatchcase(fqn, pat) or fnmatchcase(fqn, f"*.{pat}")
                ):
                    return ComponentSpec(
                        role=ComponentRole.MOE_EXPERTS,
                        parallel_axes=("ep", "dp_shard"),
                        micro_chunkable=True,
                        remat_group="ffn",
                        expert_dim=0,
                    )
        return None


class StructuralComponentMatcher(ComponentMatcher):
    """Fallback structural matcher recognizing standard PyTorch module/parameter geometries."""

    priority: int = 10

    def match(
        self,
        fqn: str,
        module: nn.Module,
        root_model: nn.Module | None = None,
    ) -> ComponentSpec | None:
        leaf = fqn.rsplit(".", 1)[-1] if fqn else ""
        cls_name = type(module).__name__

        if isinstance(module, nn.Embedding):
            if int(module.weight.numel()) >= 1_000_000_000:
                return ComponentSpec(
                    role=ComponentRole.SPARSE_TABLE,
                    parallel_axes=("ep",),
                    atomic_boundary=True,
                )
            return ComponentSpec(
                role=ComponentRole.EMBEDDING,
                parallel_axes=("dp_shard", "tp"),
                atomic_boundary=True,
            )
        if (
            not isinstance(module, nn.Linear)
            and hasattr(module, "weight")
            and isinstance(getattr(module, "weight"), nn.Parameter)
            and getattr(module, "weight").ndim == 2
            and int(getattr(module, "weight").numel()) >= 1_000_000_000
            and any(tok in cls_name.lower() for tok in ("ngram", "engram", "table", "embed"))
        ):
            return ComponentSpec(
                role=ComponentRole.SPARSE_TABLE,
                parallel_axes=("ep",),
                atomic_boundary=True,
            )
        if isinstance(module, (nn.LayerNorm, nn.GroupNorm)) or (
            hasattr(nn, "RMSNorm") and isinstance(module, nn.RMSNorm)
        ):
            return ComponentSpec(
                role=ComponentRole.NORM,
                parallel_axes=("dp_shard",),
            )
        if (
            "rmsnorm" in cls_name.lower()
            and (hasattr(module, "eps") or hasattr(module, "variance_epsilon"))
        ):
            return ComponentSpec(
                role=ComponentRole.NORM,
                parallel_axes=("dp_shard",),
            )
        # Recognize MoE routers / gates structurally (both `nn.Linear` and custom `*TopkRouter` modules).
        is_router_name = (
            leaf in ("gate", "router", "moe_router")
            or "router" in cls_name.lower()
            or cls_name.lower().endswith("moegate")
        )
        if is_router_name and (isinstance(module, nn.Linear) or hasattr(module, "weight")):
            parent_fqn = fqn.rsplit(".", 1)[0] if "." in fqn else ""
            if root_model is not None and parent_fqn:
                try:
                    parent = root_model.get_submodule(parent_fqn)
                except AttributeError:
                    parent = None
                if parent is not None and (
                    hasattr(parent, "experts")
                    or hasattr(parent, "routed_experts")
                    or "moe" in type(parent).__name__.lower()
                ):
                    return ComponentSpec(
                        role=ComponentRole.MOE_ROUTER,
                        parallel_axes=("dp_shard",),
                    )
            elif "moe" in fqn.lower() or "router" in cls_name.lower() or leaf in ("router", "moe_router"):
                return ComponentSpec(
                    role=ComponentRole.MOE_ROUTER,
                    parallel_axes=("dp_shard",),
                )
        # Recognize top-level language model head.
        if isinstance(module, nn.Linear) and leaf in ("lm_head", "embed_out"):
            return ComponentSpec(
                role=ComponentRole.LM_HEAD,
                parallel_axes=("dp_shard", "tp"),
                atomic_boundary=True,
            )
        # Recognize shared expert containers inside MoE blocks.
        if leaf in ("shared_experts", "shared_expert", "shared_mlp"):
            return ComponentSpec(
                role=ComponentRole.SHARED_EXPERT,
                parallel_axes=("dp_shard", "tp"),
                remat_group="ffn",
            )
        # Recognize 3D batched routed-expert containers (`[E, ...]` direct parameters).
        direct_3d = [
            p
            for _, p in module.named_parameters(recurse=False)
            if p.ndim == 3 and p.shape[0] >= 2
        ]
        if len(direct_3d) >= 2:
            num_e = int(direct_3d[0].shape[0])
            if all(int(p.shape[0]) == num_e for p in direct_3d):
                return ComponentSpec(
                    role=ComponentRole.MOE_EXPERTS,
                    parallel_axes=("ep", "dp_shard"),
                    micro_chunkable=True,
                    remat_group="ffn",
                    expert_dim=0,
                )
        # Recognize `nn.ModuleList` of homogeneous expert MLPs (e.g. Mixtral / Qwen / DeepSeek).
        if isinstance(module, nn.ModuleList) and len(module) >= 4:
            first_t = type(module[0])
            if all(type(child) is first_t for child in module) and fqn.endswith("experts"):
                return ComponentSpec(
                    role=ComponentRole.MOE_EXPERTS,
                    parallel_axes=("ep", "dp_shard"),
                    micro_chunkable=True,
                    remat_group="ffn",
                    expert_dim=0,
                )
        # Recognize linear-attention / state-space / DeltaNet / KDA / Mamba blocks.
        has_short_conv = (
            hasattr(module, "conv1d")
            or hasattr(module, "q_conv1d")
            or hasattr(module, "short_conv")
            or hasattr(module, "conv")
        )
        cls_low = cls_name.lower()
        if has_short_conv and any(
            tok in cls_low for tok in ("linear", "delta", "kda", "mamba", "ssm", "gla", "gdn")
        ):
            return ComponentSpec(
                role=ComponentRole.LINEAR_ATTENTION,
                parallel_axes=("dp_shard", "tp"),
                remat_group="attn",
            )
        # Recognize standard softmax attention & MLA blocks.
        if (
            (hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"))
            or (hasattr(module, "q_a_proj") and hasattr(module, "kv_a_proj_with_mqa"))
            or (hasattr(module, "qkv_proj") and hasattr(module, "o_proj"))
        ):
            return ComponentSpec(
                role=ComponentRole.ATTENTION,
                parallel_axes=("dp_shard", "tp", "cp"),
                remat_group="attn",
            )
        return None


class ComponentMatcherRegistry:
    """Open-Closed priority registry resolving any submodule to its ``ComponentSpec``."""

    def __init__(self) -> None:
        self._matchers: list[ComponentMatcher] = []

    def register(self, matcher: ComponentMatcher) -> None:
        self._matchers.append(matcher)
        self._matchers.sort(key=lambda m: m.priority, reverse=True)

    @property
    def matchers(self) -> tuple[ComponentMatcher, ...]:
        return tuple(self._matchers)

    def resolve(
        self,
        fqn: str,
        module: nn.Module,
        root_model: nn.Module | None = None,
    ) -> ComponentSpec | None:
        for matcher in self._matchers:
            spec = matcher.match(fqn, module, root_model=root_model)
            if spec is not None:
                return spec
        return None

    def expert_param_bytes(
        self,
        module: nn.Module,
        *,
        base_fqn: str = "",
        root_model: nn.Module | None = None,
    ) -> int:
        """Compute exact routed-expert parameter bytes within ``module`` using registered matchers."""
        seen: set[int] = set()
        total = 0
        for rel_fqn, submod in module.named_modules():
            full_fqn = f"{base_fqn}.{rel_fqn}".strip(".") if rel_fqn else base_fqn
            spec = self.resolve(full_fqn, submod, root_model=root_model)
            if spec is not None and (spec.is_moe_experts or spec.role == ComponentRole.SPARSE_TABLE):
                direct_3d = [
                    p
                    for _, p in submod.named_parameters(recurse=False)
                    if p.ndim == 3 and p.shape[0] >= 2
                ]
                target_params = direct_3d if direct_3d else list(submod.parameters())
                for p in target_params:
                    pid = id(p)
                    if pid not in seen:
                        seen.add(pid)
                        total += int(p.numel()) * int(p.element_size())
        return total


def build_default_component_registry() -> ComponentMatcherRegistry:
    """Build the default Open-Closed component registry with all built-in matchers."""
    reg = ComponentMatcherRegistry()
    reg.register(ExplicitAnnotationMatcher())
    reg.register(ModelConfigPlanMatcher())
    reg.register(StructuralComponentMatcher())
    return reg
