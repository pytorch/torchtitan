# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic lazy meta-device materialization utilities for large-scale models.

Purpose and Design Rationale
----------------------------
Models whose full parameter footprint exceeds a single GPU or host RAM per rank (such as
70B dense Transformers or 280B+ MoE architectures) are instantiated on ``torch.device("meta")``
with zero memory allocation. This module provides deterministic per-block materialization
(``materialize_meta_module_``) and teardown (``dematerialize_to_meta_``) shared across:

1. Streaming O(1)-memory real activation capture (``activation_stream.py``),
2. Single-archetype empirical GPU microbenchmarking (``oracle/block_probes.py``), and
3. Distributed state materialization (``runtime/materialize.py``), where non-owner ranks
   keep remote pipeline stages on ``meta`` (zero bytes allocated) while owner ranks
   materialize directly onto GPU or pinned CPU offload slabs layer by layer.

Public API Overview
-------------------
- ``has_meta_tensors(module)``: Return ``True`` if any parameter or buffer is on ``meta``.
- ``materialize_meta_module_(module, device, seed=42)``: Allocate storage on ``device`` and
  deterministically initialize floating parameters, integer lookup buffers, and RoPE
  ``inv_freq`` buffers in place.
- ``dematerialize_to_meta_(module)``: Move a temporarily materialized module back to
  ``meta`` and release storage.

Example
-------
>>> import torch, torch.nn as nn
>>> from torchtitan.distributed.execution_plan.meta_init import (
...     has_meta_tensors, materialize_meta_module_, dematerialize_to_meta_,
... )
>>> with torch.device("meta"):
...     layer = nn.Linear(16, 16)
>>> has_meta_tensors(layer)
True
>>> materialize_meta_module_(layer, torch.device("cpu"), seed=7)
True
>>> has_meta_tensors(layer)
False
>>> dematerialize_to_meta_(layer)
>>> has_meta_tensors(layer)
True
"""

import itertools
import math

import torch
import torch.nn as nn


def has_meta_tensors(module: nn.Module) -> bool:
    """Return True if any parameter or buffer in `module` resides on `meta`."""
    return any(
        t.is_meta for t in itertools.chain(module.parameters(recurse=True), module.buffers(recurse=True))
    )


def _init_rope_buffers_(module: nn.Module, device: torch.device) -> None:
    """Recompute RoPE frequency buffers cleanly after `to_empty` on meta rotary modules."""
    rope_init_fn = getattr(module, "rope_init_fn", None)
    cfg = getattr(module, "config", None)
    if callable(rope_init_fn) and cfg is not None:
        # Handle single-branch rotary modules (Qwen3, Llama, Mixtral, Qwen3Moe).
        inv_freq_attr = getattr(module, "inv_freq", None)
        if isinstance(inv_freq_attr, torch.Tensor):
            inv_freq, attn_scale = rope_init_fn(cfg, device=device)
            with torch.no_grad():
                inv_freq_attr.copy_(inv_freq.to(device=device, dtype=inv_freq_attr.dtype))
            if hasattr(module, "attention_scaling"):
                module.attention_scaling = attn_scale
            return

    # General geometric RoPE fallback for multi-branch rotary modules (e.g. DeepSeek-V4 CSA/HCA).
    theta = float(getattr(cfg, "rope_theta", 10000.0)) if cfg is not None else 10000.0
    for name, buf in module.named_buffers(recurse=True):
        if "inv_freq" in name and buf.ndim == 1 and buf.numel() > 0:
            dim = buf.numel() * 2
            arange = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
            freqs = 1.0 / (theta ** (arange / float(dim)))
            with torch.no_grad():
                buf.copy_(freqs.to(dtype=buf.dtype))


def materialize_meta_module_(
    module: nn.Module,
    device: torch.device,
    *,
    seed: int = 42,
) -> bool:
    """Materialize a `meta` module onto `device` with deterministic parameter/buffer init.

    Returns ``True`` if materialization occurred, or ``False`` if the module already had
    concrete storage.
    """
    if not has_meta_tensors(module):
        return False

    meta_buf_names = {
        name for name, buf in module.named_buffers(recurse=True) if buf.is_meta
    }
    module.to_empty(device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    with torch.no_grad():
        for name, param in module.named_parameters(recurse=True):
            if not param.is_floating_point():
                param.zero_()
            elif param.ndim <= 1:
                if "bias" in name:
                    param.zero_()
                else:
                    param.fill_(1.0)
            else:
                std = min(0.02, 1.0 / math.sqrt(max(1, param.shape[-1])))
                param.normal_(0.0, std, generator=gen)

        for name, buf in module.named_buffers(recurse=True):
            if name not in meta_buf_names or "inv_freq" in name:
                continue
            if buf.is_floating_point():
                lname = name.lower()
                if any(tok in lname for tok in ("scale", "scalar", "gain")):
                    buf.fill_(1.0)
                else:
                    buf.zero_()
            elif buf.dtype == torch.bool:
                buf.fill_(False)
            else:
                # Zero-initialize integer lookup tables (e.g. Hash-MoE tid2eid) so all indices
                # remain strictly in bounds [0, num_experts - 1].
                buf.zero_()

    _init_rope_buffers_(module, device)
    return True


def dematerialize_to_meta_(module: nn.Module) -> None:
    """Release concrete parameter/buffer storage by moving `module` back to `meta`."""
    module.to(device=torch.device("meta"))
