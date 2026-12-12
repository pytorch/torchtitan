# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Function-scoped torch.compile registration and configuration."""

import functools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.distributed._functional_collectives import AsyncCollectiveTensor

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode


class _WaitAsyncCollective(torch.autograd.Function):
    """Wait on an ``AsyncCollectiveTensor`` and keep its autograd edge."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx, x: AsyncCollectiveTensor
    ) -> torch.Tensor:
        return x.trigger_wait()

    @staticmethod
    def backward(  # pyrefly: ignore [bad-override]
        ctx, grad: torch.Tensor
    ) -> torch.Tensor:
        return grad


def _wait_async_collective_inputs(
    compiled: Callable[..., Any],
) -> Callable[..., Any]:
    """Pass compiled regions plain tensors instead of un-awaited collectives.

    Async redistributions, such as the CP all-gather and all-to-alls in
    ``models/common/attention/cp_mla.py`` (``async_op=True``), return
    ``AsyncCollectiveTensor``s. AOTAutograd unwraps such an input with
    ``trigger_wait()``, which returns the inner tensor without
    ``requires_grad``, so the compiled region's output has no grad path back to
    the collective input. Only top-level arguments are awaited; no region
    currently receives an async collective inside a container.
    TODO(pytorch/pytorch#201700): Remove once AOTAutograd keeps the
    ``requires_grad`` of an unwrapped ``AsyncCollectiveTensor`` input.
    """

    def wait(value: Any) -> Any:
        if isinstance(value, AsyncCollectiveTensor):
            return _WaitAsyncCollective.apply(value)
        return value

    @functools.wraps(compiled)
    def run(*args: Any, **kwargs: Any) -> Any:
        args = tuple(wait(value) for value in args)
        kwargs = {name: wait(value) for name, value in kwargs.items()}
        return compiled(*args, **kwargs)

    return run


_LOCAL_COMPILE_CALLBACKS: dict[str, list[Callable[["LocalCompileConfig"], None]]] = {}
_ALWAYS_COMPILE_CALLBACKS: list[Callable[["LocalCompileConfig"], None]] = []


@dataclass(kw_only=True, slots=True)
class LocalCompileConfig:
    """Configuration for TorchTitan-owned local ``torch.compile`` boundaries."""

    regions: list[str] = field(default_factory=list)

    bitwise_only: bool = False
    """Compile only the functions declared ``is_bitwise=True``; the other functions
    of the enabled ``regions`` run eagerly. Use it when a run must match an
    all-eager run bit for bit, e.g. when comparing loss and grad_norm under
    ``debug.deterministic``. Not supported in batch-invariant mode."""

    @staticmethod
    def _compile(
        reference: Callable[..., Any],
        **compile_kwargs: Any,
    ) -> Callable[..., Any]:
        """Compile one boundary with Inductor.

        Out-of-tree subclasses can override this hook to select another backend.
        """
        return torch.compile(reference, **compile_kwargs)

    def apply(self) -> None:
        """Bind named regions and always-compiled helpers using this config."""
        unknown = [
            name for name in self.regions if name not in _LOCAL_COMPILE_CALLBACKS
        ]
        if unknown:
            raise ValueError(
                f"Unknown local_compile.regions entries {unknown}; "
                f"registered values are {sorted(_LOCAL_COMPILE_CALLBACKS)}"
            )
        if self.bitwise_only and is_in_batch_invariant_mode():
            # Batch-invariant mode replaces eager kernels (mm, sum, ...) that
            # is_bitwise declarations were verified against.
            raise ValueError(
                "local_compile.bitwise_only is not supported in batch-invariant mode."
            )

        for callbacks in _LOCAL_COMPILE_CALLBACKS.values():
            for bind_local_compile_fn in callbacks:
                bind_local_compile_fn(self)
        for bind_compile_fn in _ALWAYS_COMPILE_CALLBACKS:
            bind_compile_fn(self)


def local_compile(
    name: str,
    *,
    is_batch_invariant: bool,
    is_bitwise: bool = False,
    **compile_kwargs: Any,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a function that can be compiled independently.

    Args:
        name: Name used to enable the function in a model's
            ``local_compile.regions``.
        is_batch_invariant: Whether the compiled function preserves batch invariance.
        is_bitwise: Whether the compiled function's outputs and input gradients
            are bitwise identical to the eager function's on any GPU: copies,
            masking, integer math, exact casts. Compiled floating-point math can
            match eager on one GPU and not another (``rope`` matches on GB300,
            not on A10G), so it doesn't qualify. A function declared
            ``is_bitwise=True`` needs a fuzz case in
            ``tests/unit_tests/gpu/distributed/test_local_compile_bitwise.py``.
        **compile_kwargs: Additional ``torch.compile`` keyword arguments;
            ``fullgraph`` is fixed to ``True`` so each function forms one complete
            compile region.
    """
    if compile_kwargs.pop("fullgraph", True) is not True:
        raise ValueError("local_compile requires fullgraph=True.")

    def decorate(reference: Callable[..., Any]) -> Callable[..., Any]:
        fn = reference

        def bind_local_compile(config: LocalCompileConfig) -> None:
            nonlocal fn
            enabled = name in config.regions and (is_bitwise or not config.bitwise_only)
            batch_invariant_mode = is_in_batch_invariant_mode()
            if enabled and batch_invariant_mode and not is_batch_invariant:
                raise ValueError(
                    f"Local compile region {name!r} does not support "
                    "batch-invariant mode; remove it from local_compile.regions."
                )
            if enabled:
                fn = _wait_async_collective_inputs(
                    config._compile(reference, fullgraph=True, **compile_kwargs)
                )
            else:
                fn = reference

        @functools.wraps(reference)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

        _LOCAL_COMPILE_CALLBACKS.setdefault(name, []).append(bind_local_compile)
        return wrapped

    return decorate


def compile(
    reference: Callable[..., Any],
    **compile_kwargs: Any,
) -> Callable[..., Any]:
    """Create a helper that always runs compiled, such as FlexAttention.

    The helper is compiled with Inductor when the module loads, so it runs
    compiled even if ``LocalCompileConfig.apply()`` never runs. ``apply()``
    compiles it again with the config's ``_compile``, so an out-of-tree backend
    that overrides ``_compile`` also compiles these helpers.
    """
    fn = _wait_async_collective_inputs(
        LocalCompileConfig()._compile(reference, **compile_kwargs)
    )

    def bind_compile(config: LocalCompileConfig) -> None:
        nonlocal fn
        fn = _wait_async_collective_inputs(config._compile(reference, **compile_kwargs))

    @functools.wraps(reference)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    _ALWAYS_COMPILE_CALLBACKS.append(bind_compile)
    return wrapped


__all__ = [
    "compile",
    "local_compile",
    "LocalCompileConfig",
]
