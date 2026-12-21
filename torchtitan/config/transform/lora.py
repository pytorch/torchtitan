# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from dataclasses import dataclass, field, fields
from typing import Any, cast, Literal

from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.models.base.module import Module

from torchtitan.models.common.dist_moe import DistMoeRoutedExperts
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.lora import (
    get_lora_dist_moe_routed_experts,
    get_lora_grouped_linear,
    get_lora_linear,
)
from torchtitan.models.common.moe import RoutedExperts

from .base import ModelConfigTransform


logger = logging.getLogger(__name__)


_frozen_config_class_cache: dict[type, type] = {}


def _in_subtree(fqn: str, root: str) -> bool:
    return fqn == root or fqn.startswith(f"{root}.")


def _validate_trainable_modules(
    configs: list[tuple[str, Module.Config, object | None, str | int | None]],
    *,
    trainable_modules: list[str],
    targets: set[str],
    target_all: bool,
) -> None:
    matched: set[str] = set()
    occurrences: dict[int, tuple[list[str], list[str]]] = {}
    for fqn, cfg, _parent, _attr in configs:
        roots = [root for root in trainable_modules if _in_subtree(fqn, root)]
        # A root matches when any config is at or under it. A list container
        # such as "layers" has no config of its own.
        matched.update(roots)
        if roots and fqn in targets:
            hint = (
                " target_modules=None targets every supported projection."
                if target_all
                else ""
            )
            raise ValueError(
                f"LoRA target {fqn!r} is inside trainable module {roots[0]!r}.{hint}"
            )
        trainable_fqns, frozen_fqns = occurrences.setdefault(id(cfg), ([], []))
        (trainable_fqns if roots else frozen_fqns).append(fqn)

    unmatched = set(trainable_modules) - matched
    if unmatched:
        raise ValueError(
            f"LoRA trainable_modules {sorted(unmatched)} match no module config."
        )
    for trainable_fqns, frozen_fqns in occurrences.values():
        if trainable_fqns and frozen_fqns:
            raise ValueError(
                f"A shared config is trainable at {sorted(trainable_fqns)} and "
                f"frozen at {sorted(frozen_fqns)}. Create separate config objects."
            )


def _resolve_targets(
    configs: list[tuple[str, Module.Config, object | None, str | int | None]],
    *,
    target_modules: list[str] | None,
) -> set[str]:
    """Resolve each projection once before rewriting any shared configs."""
    targets: set[str] = set()
    unmatched = set(target_modules or ())
    skipped: set[str] = set()
    projection_occurrences: dict[int, tuple[Module.Config, list[str], list[str]]] = {}
    for fqn, cfg, parent, attr in configs:
        if not isinstance(cfg, (Linear.Config, GroupedLinear.Config)):
            continue
        is_target = target_modules is None
        for target in target_modules or ():
            if fqn == target or fqn.endswith(f".{target}"):
                unmatched.discard(target)
                is_target = True

        # Dense LoRA runs in _linear. A composite calls its children instead,
        # and some parents consume a projection's weight without calling it.
        if is_target and isinstance(cfg, Linear.Config):
            components = getattr(cfg, "linear_components", ())
            weight_only = attr in getattr(parent, "weight_only_linears", ())
            if target_modules is not None and components:
                children = [f"{fqn}.{name}" if fqn else name for name in components]
                raise ValueError(
                    f"LoRA cannot target composite projection {fqn!r}. "
                    f"Target its children individually: {children}."
                )
            if target_modules is not None and weight_only:
                raise ValueError(
                    f"LoRA cannot target {fqn!r} because its parent reads "
                    "the weight directly. Use trainable_modules to train "
                    "the full weight instead."
                )
            if components or weight_only:
                skipped.add(fqn.rsplit(".", 1)[-1] or type(cfg).__qualname__)
                is_target = False

        if is_target:
            targets.add(fqn)
        _, lora_fqns, frozen_fqns = projection_occurrences.setdefault(
            id(cfg), (cfg, [], [])
        )
        (lora_fqns if is_target else frozen_fqns).append(fqn)

    for cfg, lora_fqns, frozen_fqns in projection_occurrences.values():
        if lora_fqns and frozen_fqns:
            raise ValueError(
                f"Shared {type(cfg).__qualname__} has inconsistent LoRA "
                f"decisions: LoRA at {sorted(lora_fqns)}, frozen at "
                f"{sorted(frozen_fqns)}. Create separate config objects to "
                "target these paths independently."
            )

    if skipped:
        logger.info(
            f"LoRA skipped projections that bypass Linear._linear: {sorted(skipped)}"
        )
    if unmatched:
        logger.warning(
            f"LoRA target_modules {sorted(unmatched)} did not match any "
            f"supported projection config in the model config tree."
        )
    return targets


def _validate_weight_tied_lm_head_target(
    configs: list[tuple[str, Module.Config, object | None, str | int | None]],
    *,
    targets: set[str],
    trainable_modules: list[str],
) -> None:
    for fqn, cfg, parent, attr in configs:
        if not isinstance(cfg, Linear.Config) or attr != "lm_head":
            continue
        if not getattr(parent, "enable_weight_tying", False):
            continue
        if fqn in targets:
            raise ValueError(
                f"LoRA cannot target {fqn!r} while weight tying is "
                "enabled because tok_embeddings and lm_head share their base "
                "weight, but only lm_head would receive the adapter. Disable "
                "weight tying or exclude lm_head from target_modules."
            )
        # Decoder ties the built parameters, so the frozen side would win.
        embeddings_fqn = fqn.removesuffix("lm_head") + "tok_embeddings"
        if any(_in_subtree(fqn, root) for root in trainable_modules) != any(
            _in_subtree(embeddings_fqn, root) for root in trainable_modules
        ):
            raise ValueError(
                f"{fqn!r} and {embeddings_fqn!r} share a weight under weight "
                "tying. List both or neither in trainable_modules."
            )


def _get_frozen_config_cls(
    config_cls: type[Module.Config],
) -> type[Module.Config]:
    """Get or create a config subclass that freezes direct build parameters."""
    if config_cls in _frozen_config_class_cache:
        return _frozen_config_class_cache[config_cls]

    class FrozenConfig(config_cls):  # type: ignore[valid-type, misc]
        def build(self, **kwargs):
            instance = config_cls.build(self, **kwargs)
            for param in instance.parameters(recurse=False):
                param.requires_grad_(False)
            return instance

    FrozenConfig.__name__ = f"Frozen{config_cls.__name__}"
    FrozenConfig.__qualname__ = f"Frozen{config_cls.__qualname__}"
    _frozen_config_class_cache[config_cls] = FrozenConfig
    return FrozenConfig


def _make_frozen_config(cfg: Module.Config) -> Module.Config:
    """Create a frozen config that still passes checks for the original type."""
    frozen_cls = _get_frozen_config_cls(type(cfg))
    return frozen_cls(**{f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init})


def _make_linear_lora_config(
    cfg: Linear.Config,
    *,
    rank: int,
    alpha: float,
) -> Module.Config:
    assert cfg._owner is not None
    lora_cls = get_lora_linear(cast(type[Module], cfg._owner))
    lora_config_cls = cast(Any, lora_cls.Config)
    return lora_config_cls(
        **{f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init},
        rank=rank,
        alpha=alpha,
    )


# The factor on the model-dimension side of each routed-expert projection:
# A reads the hidden stream in W13, B writes it in W2.
_SHARED_OUTER_FACTOR = {"w13": "lora_a", "w2": "lora_b"}


def _shared_factor(
    fqn: str,
    parent: Any,
    attr: str | int | None,
    expert_adapter_layout: Literal["per_expert", "shared_outer"],
) -> Literal["lora_a", "lora_b"] | None:
    if expert_adapter_layout == "per_expert":
        return None
    shared = _SHARED_OUTER_FACTOR.get(cast(str, attr))
    if shared is None or not isinstance(
        parent, (RoutedExperts.Config, DistMoeRoutedExperts.Config)
    ):
        raise ValueError(
            "expert_adapter_layout='shared_outer' applies to the w13 and w2 of "
            f"routed experts only, got grouped projection {fqn!r}."
        )
    return cast(Literal["lora_a", "lora_b"], shared)


def _make_grouped_linear_lora_config(
    cfg: GroupedLinear.Config,
    *,
    rank: int,
    alpha: float,
    shared_factor: Literal["lora_a", "lora_b"] | None,
) -> Module.Config:
    if rank % 8:
        raise ValueError(f"Grouped LoRA rank must be divisible by 8, got {rank}")
    assert cfg._owner is not None
    lora_cls = get_lora_grouped_linear(cast(type[Module], cfg._owner))
    lora_config_cls = cast(Any, lora_cls.Config)
    return lora_config_cls(
        **{f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init},
        rank=rank,
        alpha=alpha,
        shared_factor=shared_factor,
    )


def _make_dist_moe_lora_config(
    cfg: DistMoeRoutedExperts.Config,
) -> Module.Config:
    """Wrap Dist-MoE so it consumes LoRA-enabled grouped projections."""
    owner = cfg._owner
    if owner is not DistMoeRoutedExperts:
        owner_name = owner.__qualname__ if owner is not None else "None"
        raise ValueError(
            "Dist-MoE LoRA supports only DistMoeRoutedExperts configs, got "
            f"{owner_name}."
        )
    if cfg.inplace_wgrad_accum:
        raise ValueError(
            "Dist-MoE LoRA requires inplace_wgrad_accum=False because its "
            "effective weights are transient tensors."
        )
    lora_grouped_linear = get_lora_grouped_linear(GroupedLinear)
    supported_owners = (GroupedLinear, lora_grouped_linear)
    if cfg.w13._owner not in supported_owners or cfg.w2._owner not in supported_owners:
        w13_owner = cfg.w13._owner
        w2_owner = cfg.w2._owner
        w13_owner_name = w13_owner.__qualname__ if w13_owner is not None else "None"
        w2_owner_name = w2_owner.__qualname__ if w2_owner is not None else "None"
        raise ValueError(
            "Dist-MoE LoRA subtree conflict: W13 and W2 must be stock or LoRA "
            "GroupedLinear configs, got "
            f"w13={w13_owner_name} and w2={w2_owner_name}."
        )

    return get_lora_dist_moe_routed_experts().Config(
        **{f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init},
    )


@dataclass(kw_only=True, slots=True)
class LoRATransform(ModelConfigTransform):
    """Apply LoRA adapters to supported projection layers in a model.

    Built-in dispatch selects the correct LoRA implementation for each target.
    Non-target configs are frozen so only adapter parameters are trainable,
    except configs under ``trainable_modules`` paths, which are left unchanged.

    A shared projection config must receive the same LoRA decision at every FQN.
    For example, if ``layers.0.attention.wo`` and ``layers.1.attention.wo``
    reference the same ``Linear.Config``, targeting only the first is rejected.
    Target both occurrences or construct separate config objects instead.

    Targeting ``lm_head`` is rejected when weight tying is enabled because the
    tied token embedding would share only its base weight, not the adapter.

    Dist-MoE W13 and W2 projections are selected independently by their logical
    FQNs. Each selected child owns its grouped-linear adapters and scaling. The
    Dist-MoE parent is wrapped only to materialize effective weights because its
    fused execution bypasses the child forwards.

    ``expert_adapter_layout`` picks the adapter shape of routed experts. Per
    expert, every expert has its own A and B. Shared-outer shares the factor on
    the model-dimension side across the experts of a projection (A of W13, B of
    W2) and keeps the other per expert: a token's low-rank path then reads and
    writes the hidden stream through one matrix, the layout SGLang's MoE LoRA
    plans target and Megatron-Bridge trains, and the adapter volume no longer
    scales with the model dimension per expert.

    This transform conflicts with itself because every application freezes all
    non-target configs. Applying multiple LoRA transforms would make freezing
    and adapter configuration depend on their order.
    """

    rank: int = 8
    """Rank of the LoRA matrices."""

    alpha: float = 16.0
    """Scaling factor. Output is scaled by alpha/rank."""

    expert_adapter_layout: Literal["per_expert", "shared_outer"] = "per_expert"
    """Adapter layout of routed-expert projections (``w13`` and ``w2``)."""

    target_modules: list[str] | None = None
    """Module FQNs or dot-delimited FQN suffixes to adapt.

    Examples:

    - ``"layers.0.feed_forward.routed_experts.w2"``: one exact projection.
    - ``"routed_experts.w2"``: every matching FQN suffix.
    - ``"w2"``: every supported projection named w2.
    - ``"*.w2"``: no matches; glob patterns are not supported.

    ``None`` means all supported projection layers. It selects the children
    of composite projections and skips linears used only for their weights.
    Explicitly targeting either kind of bypassed linear raises an error.
    An empty list means no layers.
    """

    trainable_modules: list[str] = field(default_factory=list)
    """Config paths to keep fully trainable, e.g. ``"vision_encoder"``.

    A config path starts at the model root and can differ from the module FQN: the
    Muse Spark vision layers are ``vision_encoder.block``, not
    ``vision_encoder.layers.0``. Configs at or under each path are left unchanged.
    Suffixes are not matched. A LoRA target inside these paths is rejected.
    """

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        if self.target_modules is None:
            logger.info(
                f"LoRA training active with rank={self.rank}, alpha={self.alpha} "
                f"(all supported projection layers)"
            )
        else:
            logger.info(
                f"LoRA training active with rank={self.rank}, alpha={self.alpha}, "
                f"target_modules={sorted(self.target_modules)}"
            )

    # TODO: Let config transforms change the whole trainer config, not only the
    # model config, so this transform can set
    # checkpointer.model_param_checkpoint_type_map itself. Until then, recipes
    # that apply LoRA set it from this method.
    def param_checkpoint_type(self, key: str) -> ParamCheckpointType:
        """For ``checkpointer.model_param_checkpoint_type_map``: adapters are NEW,
        ``trainable_modules`` are CHECKPOINT, and the rest is BASE.

        A ``trainable_modules`` path that differs from the module FQN puts its
        parameters in BASE; the checkpointer then raises.
        """
        parts = key.split(".")
        if "lora_a" in parts or "lora_b" in parts:
            return ParamCheckpointType.NEW
        if any(_in_subtree(key, root) for root in self.trainable_modules):
            return ParamCheckpointType.CHECKPOINT
        return ParamCheckpointType.BASE

    def transform(self, model: Module.Config) -> Module.Config:
        """Apply LoRA while walking the config tree from leaves to root.

        This lets Dist-MoE parents observe whether their projection children
        were converted to LoRA. All other configs are frozen so only adapters
        are trainable.
        """
        transformed_root = model
        configs = list(model.traverse(Module.Config, recurse=True))
        targets = _resolve_targets(configs, target_modules=self.target_modules)
        _validate_weight_tied_lm_head_target(
            configs, targets=targets, trainable_modules=self.trainable_modules
        )
        _validate_trainable_modules(
            configs,
            trainable_modules=self.trainable_modules,
            targets=targets,
            target_all=self.target_modules is None,
        )

        # Walk the traversal backward so Dist-MoE parents observe converted
        # projection children when selecting their wrapper.
        for fqn, cfg, parent, attr in reversed(configs):
            if any(_in_subtree(fqn, root) for root in self.trainable_modules):
                continue
            is_target = fqn in targets
            if isinstance(cfg, DistMoeRoutedExperts.Config):
                # The fused path bypasses child forwards. Wrap the parent only
                # when it must materialize an adapted child's effective weight.
                lora_grouped_linear = get_lora_grouped_linear(GroupedLinear)
                if (
                    cfg.w13._owner is lora_grouped_linear
                    or cfg.w2._owner is lora_grouped_linear
                ):
                    new_cfg = _make_dist_moe_lora_config(cfg)
                else:
                    new_cfg = _make_frozen_config(cfg)
            elif isinstance(cfg, GroupedLinear.Config) and is_target:
                # Keep adapters on the projection even when Dist-MoE consumes
                # its weight directly instead of calling its forward.
                new_cfg = _make_grouped_linear_lora_config(
                    cfg,
                    rank=self.rank,
                    alpha=self.alpha,
                    shared_factor=_shared_factor(
                        fqn, parent, attr, self.expert_adapter_layout
                    ),
                )
            elif isinstance(cfg, Linear.Config) and is_target:
                new_cfg = _make_linear_lora_config(
                    cfg,
                    rank=self.rank,
                    alpha=self.alpha,
                )
            else:
                new_cfg = _make_frozen_config(cfg)

            if parent is None:
                transformed_root = new_cfg
            elif isinstance(parent, list):
                assert isinstance(attr, int)
                parent[attr] = new_cfg
            else:
                assert isinstance(attr, str)
                setattr(parent, attr, new_cfg)

        return transformed_root
