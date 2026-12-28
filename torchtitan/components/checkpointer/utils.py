# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FQN and HF-load helpers shared by checkpointing and the components it serializes."""

from collections.abc import Callable, Collection
from typing import Any

__all__ = [
    "canonical_fqn",
    "omit_unstored_hf_aliases",
]

# Segment inserted by the activation checkpoint wrapper (checkpoint_wrapper) in
# named_parameters(). It can appear at any level of the FQN and is not part of the
# canonical model contract. torch.compile is applied in place and adds no segment.
_WRAPPER_PREFIXES: tuple[str, ...] = ("_checkpoint_wrapped_module",)


def canonical_fqn(name: str, prefixes: tuple[str, ...] = _WRAPPER_PREFIXES) -> str:
    """Strip wrapper segments from a dotted FQN.

    A segment may appear at any level, e.g.
    ``layers.0._checkpoint_wrapped_module.attention.wq.weight`` ->
    ``layers.0.attention.wq.weight``.
    """
    return ".".join(p for p in name.split(".") if p not in prefixes)


def omit_unstored_hf_aliases(
    hf_state_dict: dict[str, Any],
    aliases: dict[str, str],
    read_stored_keys: Callable[[], Collection[str]],
) -> None:
    """Drop requested HF aliases that the checkpoint does not store.

    ``from_hf`` restores aliased weights from their sources, so an absent alias
    loses nothing.

    Args:
        hf_state_dict: The ``to_hf`` load request, modified in place.
        aliases: ``{alias: source}`` from ``BaseStateDictAdapter.hf_aliases``.
        read_stored_keys: Returns the tensor names the checkpoint stores; called
            only when ``hf_state_dict`` requests an alias.
    """
    requested = [alias for alias in aliases if alias in hf_state_dict]
    if not requested:
        return
    stored_keys = read_stored_keys()
    for alias in requested:
        if alias not in stored_keys:
            del hf_state_dict[alias]
