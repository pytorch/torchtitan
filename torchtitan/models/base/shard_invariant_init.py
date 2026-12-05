# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shard-invariant parameter initialization.

With ``debug.shard_invariant_init``, every ``normal_`` / ``uniform_`` (or
``rand`` / ``randn``) draw made while initializing a parameter, a module via
``reset_parameters``, or a module's buffers is replaced by
``torch.func._random.shard_normal_`` / ``shard_uniform_``. Draw ``i`` uses a
stateless key derived from (seed, FQN, i), and each rank fills only its local
shard of the target tensor. Because initializers like ``nn.init.trunc_normal_``
draw into tensors with the parameter's global layout, a parameter's values then
depend only on (seed, FQN), not on its sharding or the parallelism layout. CPU
and accelerator shards agree only up to floating-point rounding.
"""

import contextlib
import contextvars
import hashlib
from collections.abc import Iterator

import torch
import torch.func._random as random
import torch.nn as nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_chunks
from torch.utils._python_dispatch import TorchDispatchMode

# TODO: torch.func._random and compute_local_shape_and_chunks are private
# PyTorch APIs; switch to public ones once available.

aten = torch.ops.aten

# Wrapper modules that insert a component into parameter FQNs.
_WRAPPER_PREFIXES = (
    "_checkpoint_wrapped_module.",
    "_orig_mod.",
    "_fsdp_wrapped_module.",
)

# Each draw op's shard equivalent, with keyword names for the op's positional
# distribution parameters.
_DRAWS = {
    aten.normal_.default: (random.shard_normal_, ("mean", "std")),
    aten.uniform_.default: (random.shard_uniform_, ("low", "high")),
}
# Random factories are allocated empty, then drawn into.
_FACTORIES = {
    aten.rand.default: aten.uniform_.default,
    aten.randn.default: aten.normal_.default,
}


class _ShardInvariantDraws(TorchDispatchMode):
    """Replaces random draws inside shard_invariant_rng with stateless shard draws."""

    def __init__(self, seed: int, fqns: dict[int, str]) -> None:
        super().__init__()
        self.seed = seed
        self.fqns = fqns
        self.base_keys: dict[torch.device, torch.Tensor] = {}
        # (FQN hash, number of draws so far) for the parameter or module being
        # initialized, or None outside shard_invariant_rng.
        self.scope: tuple[int, int] | None = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if torch.Tag.nondeterministic_seeded not in func.tags:
            return func(*args, **kwargs)
        if func not in _DRAWS and func not in _FACTORIES:
            raise ValueError(
                f"debug.shard_invariant_init supports only normal_, uniform_, rand, "
                f"and randn draws during init, got {func}"
            )
        if self.scope is None:
            raise ValueError(
                "debug.shard_invariant_init: random draw outside a parameter's init"
            )
        if kwargs.pop("generator", None) is not None:
            raise ValueError("debug.shard_invariant_init does not support a generator")
        if func in _FACTORIES:
            func, args = _FACTORIES[func], (torch.empty(*args, **kwargs),)
        tensor, *params = args
        fqn_hash, num_draws = self.scope
        self.scope = (fqn_hash, num_draws + 1)
        if tensor.device not in self.base_keys:
            self.base_keys[tensor.device] = random.key(self.seed, device=tensor.device)
        key = random.fold_in(
            random.fold_in(self.base_keys[tensor.device], fqn_hash), num_draws
        )
        draw, param_names = _DRAWS[func]
        shape, draw_kwargs = tuple(tensor.shape), dict(zip(param_names, params))
        for chunk, global_offset in _local_chunks(tensor):
            draw(key, chunk, shape, global_offset, **draw_kwargs)
        return tensor


_active: contextvars.ContextVar[_ShardInvariantDraws | None] = contextvars.ContextVar(
    "shard_invariant_init", default=None
)


@contextlib.contextmanager
def shard_invariant_init(model: nn.Module, seed: int) -> Iterator[None]:
    """Make random param inits under ``model`` shard-invariant within this context."""
    if not hasattr(torch.ops.aten, "_philox_normal_shard_"):
        raise RuntimeError(
            "debug.shard_invariant_init requires a PyTorch build with "
            "torch.func._random.shard_normal_ / shard_uniform_."
        )
    fqns = {}
    named = [*model.named_parameters(), *model.named_modules()]
    for fqn, obj in named:
        for prefix in _WRAPPER_PREFIXES:
            fqn = fqn.replace(prefix, "")
        fqns[id(obj)] = fqn
    mode = _ShardInvariantDraws(seed % 2**64, fqns)
    token = _active.set(mode)
    try:
        with mode:
            yield
    finally:
        _active.reset(token)


@contextlib.contextmanager
def shard_invariant_rng(
    obj: nn.Parameter | nn.Module, *, tag: str = ""
) -> Iterator[None]:
    """Key the random draws made within this context by ``obj``'s FQN.

    ``tag`` separates scopes that share an FQN, e.g. a module's parameters
    and its buffers. A no-op outside ``shard_invariant_init``.
    """
    mode = _active.get()
    if mode is None:
        yield
        return
    fqn = mode.fqns.get(id(obj))
    if fqn is None:
        raise ValueError(
            f"debug.shard_invariant_init: {type(obj).__name__} not found in the model"
        )
    # A stable (process-independent) hash, so every rank derives the same key.
    name = f"{fqn}:{tag}" if tag else fqn
    fqn_hash = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    prev, mode.scope = mode.scope, (fqn_hash, 0)
    try:
        yield
    finally:
        mode.scope = prev


def _local_chunks(
    tensor: torch.Tensor,
) -> Iterator[tuple[torch.Tensor, tuple[int, ...]]]:
    """Yield each local chunk of ``tensor`` with its offset in the global tensor."""
    if not isinstance(tensor, DTensor):
        yield tensor, (0,) * tensor.ndim
        return
    # A rank can hold several separate chunks (e.g. _StridedShard under FSDP + TP).
    local = tensor.to_local()
    _, global_offsets, local_offsets, sizes = compute_local_shape_and_chunks(
        tensor.shape, tensor.device_mesh, tensor.placements
    )
    for global_offset, local_offset, size in zip(global_offsets, local_offsets, sizes):
        region = tuple(slice(o, o + n) for o, n in zip(local_offset, size))
        yield local[region], tuple(global_offset)
