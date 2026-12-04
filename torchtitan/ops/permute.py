# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Row permutation with a gather backward instead of scatter-add."""

import spmd_types as spmd
import torch


def permute_rows(
    x: torch.Tensor,
    perm_R: torch.Tensor,
    *,
    inverse_perm_R: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reorder rows, ``out[i] = x[perm_R[i]]``, where ``perm_R`` lists every row once.

    Same values as ``x.index_select(0, perm_R)``, with a gather in backward (see ``_PermuteRows``).

    Args:
        x: ``[R, ...]`` rows to reorder.
        perm_R: a permutation of ``range(R)``.
        inverse_perm_R: the inverse of ``perm_R``, when the caller already has it. Trusted, not
            checked: a wrong one gives wrong gradients. Without it, backward rebuilds it.

    Example:
        perm_R = [2, 0, 1], x = [a, b, c]   ->   out = [c, a, b]
    """
    # Without grad, skip the Function: its Python call adds 3-6 us to a 20 us gather (GB300).
    if not (torch.is_grad_enabled() and x.requires_grad):
        return x.index_select(0, perm_R)
    return _PermuteRows.apply(x, perm_R, inverse_perm_R)


def inverse_permutation(perm_R: torch.Tensor) -> torch.Tensor:
    """Return the permutation that undoes ``perm_R``: ``x[perm_R][inv_R] == x``.

    Example:
        perm_R = [2, 0, 1]     row 2 moved to position 0, so inv_R[2] = 0
        inv_R  = [1, 2, 0]
    """
    positions_R = torch.arange(
        perm_R.shape[0], device=perm_R.device, dtype=perm_R.dtype
    )
    return torch.empty_like(perm_R).scatter_(0, perm_R, positions_R)


@spmd.register_local_autograd_function
class _PermuteRows(torch.autograd.Function):
    """Reorder rows, ``out[i] = x[perm[i]]``, where ``perm`` lists every row once.

    Forward and backward are both gathers.

    Example, 3 rows:
        perm     = [2, 0, 1]                        out row 0 takes x row 2, and so on
        x        = [a, b, c]
        out      = x[perm]        = [c, a, b]       forward
        grad_out = [gc, ga, gb]                     gc is row c's grad
        grad_x   = grad_out[inv]  = [ga, gb, gc]    backward, inv = [1, 2, 0]

    Why not plain ``x[perm]`` or ``x.index_select(0, perm)``:
    1. Their backward can't assume ``perm`` is a permutation, so it adds the grads into
       a zero-filled tensor: a fill and an accumulate, plus a sort for ``x[perm]`` or in
       deterministic mode.
    2. A permutation moves each row once, so gathering by ``inv`` gives the same grads.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        x: torch.Tensor,
        perm_R: torch.Tensor,
        inverse_perm_R: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(
            None if inverse_perm_R is not None else perm_R, inverse_perm_R
        )
        return x.index_select(0, perm_R)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # pyrefly: ignore[bad-override]
        perm_R, inverse_perm_R = ctx.saved_tensors
        if inverse_perm_R is None:
            inverse_perm_R = inverse_permutation(perm_R)
        return grad_out.index_select(0, inverse_perm_R), None, None
