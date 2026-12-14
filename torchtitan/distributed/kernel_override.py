# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in kernel replacements for declared functions.

torchtitan declares a function that an external kernel may replace with
``@kernel_override("name")``. A user opts in by mapping the name to a kernel,
in config with ``--override name:module.kernel`` (stored in
``OverrideConfig.kernels``), or in code with the ``override_kernels`` context
manager::

    @kernel_override("fused_binary_activation")
    @local_compile("fused_binary_activation", batch_invariant=True)
    def __call__(self, gate_up): ...

    with override_kernels(
        {"fused_binary_activation": "torchtitan_kernels.gpu.inductor.swiglu.swiglu"}
    ):
        loss = model(tokens)  # SwiGLU runs the kernel, forward and backward

Inside the block, each call to a declared function runs its kernel with the
same arguments. Outside it, the function runs unchanged. See the "Kernel
overrides" section of ``torchtitan/config/OVERRIDE.md``.
"""

import contextlib
import functools
import importlib
import logging
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])

_DECLARED: dict[str, Callable[..., Any]] = {}
# Process-global rather than thread-local: activation recompute replays the
# forward on autograd's backward thread, and must run the same kernels as the
# original forward.
_ACTIVE: dict[str, Callable[..., Any]] = {}


def _qualname(fn: Callable[..., Any]) -> str:
    return f"{fn.__module__}.{fn.__qualname__}"


def kernel_override(name: str) -> Callable[[_F], _F]:
    """Declare ``name`` as a point where an opt-in kernel replaces this function.

    The kernel receives the function's arguments unchanged (``self`` included
    for methods) and returns the same outputs. Place this decorator above
    ``@local_compile`` so an active kernel replaces the compiled region too.

    Args:
        name: Name users map to a kernel, unique across torchtitan.
    """

    def decorate(reference: _F) -> _F:
        if name in _DECLARED:
            raise ValueError(
                f"Kernel override {name!r} is already declared by "
                f"{_qualname(_DECLARED[name])}."
            )
        _DECLARED[name] = reference

        @functools.wraps(reference)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            kernel = _ACTIVE.get(name)
            if kernel is None:
                return reference(*args, **kwargs)
            return kernel(*args, **kwargs)

        return wrapped  # pyrefly: ignore [bad-return]

    return decorate


def _import_kernel(target: str) -> Callable[..., Any]:
    module_name, sep, attr = target.rpartition(".")
    if not sep or not module_name or not attr:
        raise ValueError(f"Kernel {target!r} must be a 'module.attribute' import path.")
    kernel = getattr(importlib.import_module(module_name), attr, None)
    if not callable(kernel):
        raise ValueError(f"Kernel {target!r} is not a callable in {module_name}.")
    return kernel


def resolve_kernels(
    kernels: Mapping[str, str | Callable[..., Any]],
) -> dict[str, Callable[..., Any]]:
    """Import kernels given as ``module.attribute`` paths and check their names.

    Raises:
        ValueError: A path that names no callable, or a name that no
            ``@kernel_override`` declares.
    """
    resolved = {
        name: _import_kernel(kernel) if isinstance(kernel, str) else kernel
        for name, kernel in kernels.items()
    }
    # Checked after importing kernels: a kernel module may import the
    # torchtitan module that declares its name.
    undeclared = sorted(set(resolved) - set(_DECLARED))
    if undeclared:
        raise ValueError(
            f"Kernel overrides {undeclared} are not declared by any "
            f"@kernel_override; declared names are {sorted(_DECLARED)}."
        )
    return resolved


@contextlib.contextmanager
def override_kernels(
    kernels: Mapping[str, str | Callable[..., Any]],
) -> Iterator[None]:
    """Run declared functions as the given kernels inside the block.

    Args:
        kernels: Declared name -> kernel, as a callable or as the
            ``module.attribute`` path ``OverrideConfig.kernels`` holds. Paths
            are imported on entry. An inner block overrides an outer one for
            the names it lists.

    Raises:
        ValueError: As ``resolve_kernels``.
    """
    resolved = resolve_kernels(kernels)
    previous = {name: _ACTIVE.get(name) for name in resolved}
    _ACTIVE.update(resolved)
    for name, kernel in resolved.items():
        logger.info("[Kernel override] %s -> %s", name, _qualname(kernel))
    try:
        yield
    finally:
        for name, kernel in previous.items():
            if kernel is None:
                del _ACTIVE[name]
            else:
                _ACTIVE[name] = kernel


__all__ = ["kernel_override", "override_kernels", "resolve_kernels"]
