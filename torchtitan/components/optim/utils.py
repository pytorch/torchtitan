# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Optimizer state-dict helpers for distributed checkpointing.

These utilities operate directly on ``torch.optim.Optimizer`` state dicts; they
are model-agnostic and optimizer-agnostic.

``get_flat_optim_state_dict`` / ``load_flat_optim_state_dict`` convert between an
optimizer's native (integer-indexed) state dict and a flat, FQN-keyed dict that
DCP can save and reshard. ``init_optim_state`` materializes optimizer state and
is a precondition for both.
"""

import logging
from typing import Any

import torch

from torchtitan.distributed.utils import get_local_tensor

__all__ = [
    "init_optim_state",
    "get_flat_optim_state_dict",
    "load_flat_optim_state_dict",
]

logger = logging.getLogger(__name__)


def init_optim_state(optim: torch.optim.Optimizer) -> None:
    """Materialize optimizer state by running one zero-gradient, zero-lr step.

    Optimizers create their state (e.g. Adam's ``exp_avg``) lazily on the first
    ``step()``. DCP needs the state tensors to exist before save (to read them)
    and before load (to load into them). This runs a step with zero gradients
    and ``lr=0`` so parameters are untouched, then restores ``lr``. Adam's
    counters and moments are reset after their tensors are materialized.

    No-op if every trainable parameter already has state. Existing gradients
    and optimizer state are preserved.
    """
    params = [
        param for param_group in optim.param_groups for param in param_group["params"]
    ]
    params_to_initialize = [
        param for param in params if param.requires_grad and not optim.state.get(param)
    ]
    if not params_to_initialize:
        return

    saved_grads = [param.grad for param in params]
    for param in params:
        param.grad = None
    for param in params_to_initialize:
        param.grad = torch.zeros_like(param)

    # Some optimizers update parameters regardless of gradients due to lr, so set
    # lr to zero before stepping to keep parameters unchanged.
    saved_lrs = []
    for param_group in optim.param_groups:
        if "lr" in param_group:
            saved_lrs.append(param_group["lr"])
            param_group["lr"] = (
                torch.tensor(0.0)
                if isinstance(param_group["lr"], torch.Tensor)
                else 0.0
            )
    optim.step(closure=None)

    # A zero learning rate keeps parameters unchanged, but Adam still advances
    # its step counter (and coupled weight decay can update its moments). Reset
    # the materialized state so the first real update remains Adam step 1.
    if isinstance(optim, (torch.optim.Adam, torch.optim.AdamW)):
        for param in params_to_initialize:
            state = optim.state[param]
            state["step"].zero_()
            state["exp_avg"].zero_()
            state["exp_avg_sq"].zero_()
            if "max_exp_avg_sq" in state:
                state["max_exp_avg_sq"].zero_()

    for param_group in optim.param_groups:
        if "lr" in param_group:
            param_group["lr"] = saved_lrs.pop(0)
    for param, grad in zip(params, saved_grads):
        param.grad = grad


def get_flat_optim_state_dict(optim: torch.optim.Optimizer) -> dict[str, Any]:
    """Return a flat, FQN-keyed optimizer state dict ready for DCP.

    Output keys are ``state.{fqn}.{state_name}`` and ``param_groups.{fqn}.{key}``.
    The flat layout avoids the integer ``param_group`` index collisions that break
    pipeline-parallel checkpoints (multiple chunks reusing index 0).

    The optimizer state must already exist; call ``init_optim_state`` first.
    ``capturable`` is omitted because the runtime selects it.
    """
    fqn_sd = _optim_state_dict_to_fqn_keys(optim.state_dict())

    flat: dict[str, Any] = {}
    for fqn, state in fqn_sd["state"].items():
        _flatten_state_nested(state, f"state.{fqn}", flat)
    for param_group in fqn_sd["param_groups"]:
        for fqn in param_group["params"]:
            for key, value in param_group.items():
                if key != "params":
                    flat[f"param_groups.{fqn}.{key}"] = value
    return flat


def load_flat_optim_state_dict(
    optim: torch.optim.Optimizer, flat_sd: dict[str, Any]
) -> None:
    """Load a flat, FQN-keyed optimizer state dict into ``optim``.

    Inverse of ``get_flat_optim_state_dict``. The optimizer state must already
    exist (it tells us which state tensors to expect); call ``init_optim_state``
    first. Keys in ``flat_sd`` that this optimizer does not own are ignored, so a
    single flat dict covering several optimizers can be passed to each of them.
    Only per-param state is loaded; param-group hyperparameters keep their live
    (config) values, and ``LRSchedulersContainer.load_state_dict`` sets ``lr``.
    State tensors keep their dtype instead of being cast to the parameter dtype.
    DCP loads into the live state, so bfloat16 moments stay bfloat16 and stay in
    their existing buffers.
    """
    for param_group in optim.param_groups:
        for fqn in param_group["param_names"][:1]:
            prefix = f"param_groups.{fqn}."
            changes = [
                f"{key}: {flat_sd[prefix + key]} -> {value}"
                for key, value in param_group.items()
                if key not in ("params", "param_names", "lr")
                and flat_sd.get(prefix + key, value) != value
            ]
            if changes:
                logger.warning(
                    f"{type(optim).__name__}: config overrides checkpoint "
                    f"hyperparameters ({', '.join(changes)})"
                )
    with torch.optim.preserve_state_dtype_on_load():
        optim.load_state_dict(_unflatten_optim_state_dict(optim, flat_sd))


def _optim_state_dict_to_fqn_keys(optim_sd: dict[str, Any]) -> dict[str, Any]:
    """Re-key an optimizer state dict from integer param ids to FQNs.

    Relies on ``param_names`` in each param group, which PyTorch populates when
    the optimizer is built with ``(name, param)`` tuples. ``param_names`` is
    dropped from the result.
    """
    id_to_fqn: dict[int, str] = {}
    new_param_groups: list[dict[str, Any]] = []
    for param_group in optim_sd["param_groups"]:
        if "param_names" not in param_group:
            raise ValueError(
                "Optimizer must be built with (name, param) tuples so that "
                "param_names is available for FQN-keyed state dicts."
            )
        fqns = param_group["param_names"]
        for param_id, fqn in zip(param_group["params"], fqns):
            id_to_fqn[param_id] = fqn
        new_group = {
            key: value
            for key, value in param_group.items()
            if key not in ("param_names", "capturable")
        }
        new_group["params"] = list(fqns)
        new_param_groups.append(new_group)

    new_state: dict[str, Any] = {}
    for param_id, state in optim_sd["state"].items():
        if param_id not in id_to_fqn:
            raise KeyError(
                f"Optimizer state has param id {param_id} that is not in any "
                f"param group. Known ids: {sorted(id_to_fqn)}"
            )
        new_state[id_to_fqn[param_id]] = state

    return {"state": new_state, "param_groups": new_param_groups}


def _unflatten_optim_state_dict(
    optim: torch.optim.Optimizer, flat_sd: dict[str, Any]
) -> dict[str, Any]:
    """Rebuild an integer-keyed optimizer state dict from a flat, FQN-keyed one.

    Walks the live optimizer's param groups to recover the FQN order and the set
    of state tensors to expect, then pulls matching values out of ``flat_sd``.
    """
    state: dict[int, dict[str, Any]] = {}
    param_groups: list[dict[str, Any]] = []
    param_id = 0
    for param_group in optim.param_groups:
        fqns = param_group["param_names"]
        params = param_group["params"]
        ids: list[int] = []
        for fqn, param in zip(fqns, params):
            ids.append(param_id)
            if param in optim.state:
                param_state: dict[str, Any] = {}
                for state_name, live_value in optim.state[param].items():
                    flat_key = f"state.{fqn}.{state_name}"
                    if flat_key in flat_sd:
                        value = flat_sd[flat_key]
                    else:
                        # State value is itself a nested dict (e.g. Shampoo, EMA).
                        value = _reconstruct_nested(flat_sd, flat_key)
                        if not value:
                            continue
                    param_state[state_name] = _load_into_live_state(live_value, value)
                if param_state:
                    state[param_id] = param_state
            param_id += 1

        new_group = {
            key: value
            for key, value in param_group.items()
            if key not in ("params", "param_names")
        }
        new_group["params"] = ids
        param_groups.append(new_group)

    return {"state": state, "param_groups": param_groups}


def _flatten_state_nested(
    state: dict[str, Any], prefix: str, out: dict[str, Any]
) -> None:
    """Flatten a (possibly nested) per-param state dict into dotted keys."""
    for key, value in state.items():
        flat_key = f"{prefix}.{key}"
        if isinstance(value, dict):
            _flatten_state_nested(value, flat_key, out)
        else:
            out[flat_key] = value


def _load_into_live_state(live: Any, loaded: Any) -> Any:
    """Copy loaded optimizer state into this optimizer's own state tensors.

    A flat dict merged from several optimizers holds one tensor per FQN. When
    two optimizers on this rank own parameters with the same FQN (copies of one
    parameter on two pipeline stages), DCP loaded into one optimizer's tensors.
    Copying into each optimizer's own tensors, recursively for nested state,
    keeps the two from sharing, and double-updating, one state tensor.

    Args:
        live: This optimizer's current state value for one key.
        loaded: The value loaded for the same key.

    Returns:
        ``loaded`` with every tensor that has a live counterpart replaced by it.
    """
    if isinstance(live, dict) and isinstance(loaded, dict):
        return {
            key: _load_into_live_state(live.get(key), value)
            for key, value in loaded.items()
        }
    if (
        isinstance(live, torch.Tensor)
        and isinstance(loaded, torch.Tensor)
        # A loaded tensor that aliases the live one, e.g. the CPU view of a
        # CPU-offloaded moment, needs no copy; returning it keeps the offload
        # hook's no-copy path.
        and get_local_tensor(loaded).data_ptr() != get_local_tensor(live).data_ptr()
    ):
        live.copy_(loaded)
        return live
    return loaded


def _reconstruct_nested(flat_sd: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Rebuild the nested dict stored under ``prefix`` in a flat state dict."""
    result: dict[str, Any] = {}
    prefix_dot = prefix + "."
    for key, value in flat_sd.items():
        if not key.startswith(prefix_dot):
            continue
        current = result
        parts = key[len(prefix_dot) :].split(".")
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value
    return result
