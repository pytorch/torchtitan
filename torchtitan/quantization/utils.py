# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
from dataclasses import dataclass
from importlib.util import find_spec
from typing import cast, TypeVar

from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    HybridEPTokenDispatcher,
    TorchAOTokenDispatcher,
)

_LinearT = TypeVar("_LinearT", bound=Linear)


@functools.cache
def get_quantized_linear(
    quantized_cls: type[_LinearT],
    parent_cls: type[Linear],
) -> type[_LinearT]:
    """Get a cached quantized version of a linear module class."""
    if parent_cls is Linear:
        return quantized_cls

    quantized_config_cls = quantized_cls.Config

    class QuantizedLinear(
        quantized_cls,  # pyrefly: ignore [invalid-inheritance]
        parent_cls,
    ):
        @dataclass(kw_only=True, slots=True)
        class Config(quantized_config_cls):  # type: ignore[misc]
            pass

    quantized_name = quantized_cls.__name__.removesuffix("Linear")
    linear_name = f"{quantized_name}{parent_cls.__name__}"
    QuantizedLinear.__name__ = linear_name
    QuantizedLinear.__qualname__ = linear_name
    QuantizedLinear.__module__ = quantized_cls.__module__
    QuantizedLinear.Config.__qualname__ = f"{linear_name}.Config"
    QuantizedLinear.Config.__module__ = quantized_cls.__module__
    return cast(type[_LinearT], QuantizedLinear)


def swap_token_dispatcher(routed_experts_config, pad_multiple: int) -> None:
    """Swap the routed-experts token dispatcher config to support padded grouped GEMMs.

    Takes the ``RoutedExperts.Config`` (which owns the ``token_dispatcher`` child) and
    swaps its dispatcher in place. Requires a dispatcher that handles padding
    (TorchAOTokenDispatcher or DeepEP hybridep). Raises ValueError if the
    dispatcher doesn't support it.
    """
    dispatcher = routed_experts_config.token_dispatcher
    if isinstance(dispatcher, AllToAllTokenDispatcher.Config) and not isinstance(
        dispatcher, TorchAOTokenDispatcher.Config
    ):
        routed_experts_config.token_dispatcher = TorchAOTokenDispatcher.Config(
            num_experts=dispatcher.num_experts,
            top_k=dispatcher.top_k,
            pad_multiple=pad_multiple,
        )
    elif isinstance(dispatcher, HybridEPTokenDispatcher.Config):
        routed_experts_config.token_dispatcher = HybridEPTokenDispatcher.Config(
            num_experts=dispatcher.num_experts,
            top_k=dispatcher.top_k,
            non_blocking_capacity_factor=dispatcher.non_blocking_capacity_factor,
            pad_multiple=pad_multiple,
            hidden_dim=dispatcher.hidden_dim,
            num_max_tokens_per_rank=dispatcher.num_max_tokens_per_rank,
        )
    else:
        raise ValueError(
            f"MoE quantization requires a token dispatcher that supports "
            f"padding (TorchAOTokenDispatcher or HybridEPTokenDispatcher), "
            f"got {type(dispatcher).__name__}."
        )


def has_mxfp8_linear(model_config) -> bool:
    """Return whether ``model_config`` contains any ``MXFP8Linear.Config``."""
    from .mxfp8 import MXFP8Linear

    return MXFP8Linear is not None and any(
        isinstance(config, MXFP8Linear.Config)
        for _fqn, config, _parent, _attr in model_config.traverse(Linear.Config)
    )


def has_mxfp8_grouped_linear(model_config) -> bool:
    """Return whether ``model_config`` contains any MXFP8 ``GroupedLinear``."""
    from .mxfp8.experts import _mxfp8_grouped_linear_cache

    grouped_types = tuple(
        cls.Config  # type: ignore[attr-defined]
        for cls in _mxfp8_grouped_linear_cache.values()
    )
    return bool(grouped_types) and any(
        isinstance(config, grouped_types)
        for _fqn, config, _parent, _attr in model_config.traverse(GroupedLinear.Config)
    )


def has_nvfp4_quantization(model_config) -> bool:
    """Return whether ``model_config`` contains any NVFP4 linear or grouped linear."""
    from .nvfp4 import _nvfp4_grouped_linear_cache, NVFP4Linear

    has_linear = NVFP4Linear is not None and any(
        isinstance(config, NVFP4Linear.Config)
        for _fqn, config, _parent, _attr in model_config.traverse(Linear.Config)
    )
    grouped_types = tuple(
        cls.Config  # type: ignore[attr-defined]
        for cls in _nvfp4_grouped_linear_cache.values()
    )
    has_grouped = bool(grouped_types) and any(
        isinstance(config, grouped_types)
        for _fqn, config, _parent, _attr in model_config.traverse(GroupedLinear.Config)
    )
    return has_linear or has_grouped


def has_quantization(model_config) -> bool:
    """Check if any module in the model config has quantization applied."""
    return (
        has_mxfp8_linear(model_config)
        or has_mxfp8_grouped_linear(model_config)
        or has_nvfp4_quantization(model_config)
    )


def missing_mxfp8_cutedsl_packages() -> tuple[str, ...]:
    """Report CuTeDSL packages missing for FlexShard's MXFP8 all-gather quantizer.

    ``FlexShardConfig`` routes dense ``MXFP8Linear`` weights through
    ``flex_shard.custom_placements.Mxfp8BucketedBlockShard``, which quantizes
    local shards via
    ``torchao.prototype.moe_training.kernels.mxfp8.quant.mxfp8_quantize_cuda_3d``.

    TODO: Delegate to torchao once it exports a public CuTeDSL runtime check
    (torchao's internal ``cute_utils.py`` currently duplicates this
    ``find_spec`` probe; see https://github.com/pytorch/ao/issues/5162 for the
    dynamo-tracing bug on that helper).
    """
    missing = []
    for module, package in (
        ("cuda.bindings.driver", "cuda-python"),
        ("cutlass.cute", "nvidia-cutlass-dsl"),
        ("tvm_ffi", "apache-tvm-ffi"),
    ):
        try:
            spec = find_spec(module)
        except (ModuleNotFoundError, ValueError):
            # A dotted lookup raises if its parent package is absent or broken.
            spec = None
        if spec is None:
            missing.append(package)
    return tuple(missing)
