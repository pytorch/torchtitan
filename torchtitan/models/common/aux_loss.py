# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Auxiliary-loss gradient injection and distributed metric collection.

Normalization: every auxiliary loss is scaled by the explicit routed-token
count supplied by its owning model block, so the contributions stay
comparable across parallelism degrees.  The per-step
metric is the mean over loss instances (layers) of that scaled value, summed
over data-parallel ranks and pipeline stages.

The metric accumulates in the model forward.  ``inject()`` wraps the
accumulation in a retained ``torch_remat`` region (``recompute=False``), so
activation checkpointing skips it during recomputation instead of re-running
the side effect, and call sites need no special handling.  The metric is
rolled into ``group_acc`` registers per step by an optimizer pre-hook and
reduced by ``collect_aux_loss_metrics``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import ClassVar

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn
from torch.distributed._functional_collectives import all_reduce

from torchtitan.components.optim import OptimizersContainer
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.spmd_types import spmd_mesh_size
from torchtitan.models.base.module import Module
from torchtitan.tools.utils import device_type

__all__ = [
    "AuxLoss",
    "collect_aux_loss_metrics",
    "register_aux_loss_zero_hook",
]


class _AuxLossInjection(torch.autograd.Function):
    """Identity-forward autograd that injects an aux-loss gradient on backward.

    ``spmd_typecheck`` declares the in/out types (the body is opaque to the
    checker).
    """

    @staticmethod
    def forward(ctx, carrier, aux_loss):  # pyrefly: ignore[bad-override]
        ctx.save_for_backward(aux_loss)
        return carrier

    @staticmethod
    def spmd_typecheck(result, *, carrier, aux_loss):
        # The forward returns carrier unchanged; aux_loss is only saved for
        # backward.
        spmd.rules.ignore(aux_loss)
        spmd.rules.output(result, carrier)

    @staticmethod
    def backward(ctx, grad_carrier):  # pyrefly: ignore[bad-override]
        (aux_loss,) = ctx.saved_tensors
        return grad_carrier, torch.ones_like(aux_loss)


class AuxLoss(Module):
    """Base class: subclasses call ``inject()`` each microbatch.  Each
    instance accumulates its scaled value in the ``instance_acc`` buffer;
    the optimizer pre-hook (like the aux-loss-free load balancing hook)
    rolls these into the ``group_acc`` registers, which
    ``collect_aux_loss_metrics`` reduces for logging.

    The owning model block passes the applicable routed-token denominator to
    ``inject`` on every forward.
    Metric accumulation happens in the forward inside ``inject()``, which
    wraps it in a retained ``torch_remat`` region (``recompute=False``) so
    ``torch_remat``-based checkpointing never re-runs the accumulation.
    """

    # Metric groups are populated when optimizer hooks register on the
    # post-split ``model_parts`` (and summed across PP stages via
    # ``all_gather_object``), so every rank holds the same global count even
    # when a stage hosts no local instances.  That count is also the divisor in
    # ``collect_aux_loss_metrics``: the per-rank sums are summed over the
    # reduce mesh and the pipeline stages, then divided by it, giving the mean
    # over all layers of the model.
    _group_counts: ClassVar[dict[tuple[str, str], int]] = defaultdict(int)

    # Per metric group (``(reduce_mesh, metric_name)``): this rank's total
    # value of the current step, rolled up from the per-instance
    # ``instance_acc`` buffers by ``_zero_aux_losses`` at each optimizer step
    # pre-hook and reduced by ``collect_aux_loss_metrics`` at log time.
    # Cleared at the next pre-hook.
    group_acc: ClassVar[dict[tuple[str, str], torch.Tensor]] = {}

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        coeff: float
        """Aux loss coefficient.  Scales the gradient contribution."""
        reduce_mesh: str = "dp"
        """Mesh the per-step metric is summed over: ``"dp"`` for
        cp-identical losses like the microbatch-wise load-balance loss, ``"loss"``
        (dp+cp) for per-token-additive losses whose rank-local values add up
        across coordinates."""

    @property
    def metric_name(self) -> str:
        """Convert the class name from PascalCase to snake_case."""
        return re.sub(
            r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])",
            "_",
            type(self).__name__,
        ).lower()

    def __init__(self, config: Config):
        super().__init__()
        self.coeff = config.coeff
        self.reduce_mesh = config.reduce_mesh
        # Per-instance accumulator: sum of this loss instance's scaled
        # per-microbatch values over the current training step.  Filled in
        # the forward; its value is rolled into the ``group_acc``
        # registers and it is zeroed by ``_zero_aux_losses`` at each
        # optimizer step pre-hook.
        self.register_buffer(
            "instance_acc", torch.zeros((), dtype=torch.float32), persistent=False
        )

    def _reset_accumulators(self) -> None:
        self.instance_acc.zero_()

    @staticmethod
    def _reduce_token_partials(
        partial_E: torch.Tensor, *, include_dp_axis: bool = False
    ) -> torch.Tensor:
        """Reduce per-expert statistics over axes that shard their token input."""
        # Axes that shard the router output's token dim: CP in every layout, TP
        # only under EP, which distributes tokens over TP (the gate computes and
        # emits dense_sequence_parallel_placement whenever EP is on, and
        # tokens_per_expert_E is TP-Partial for the same reason).
        axes: tuple[str, ...] = ("cp", "tp")
        if include_dp_axis:
            axes = (*axes, "dp")
        for axis in axes:
            if spmd_mesh_size(axis) == 1:
                continue
            partial_E = spmd.redistribute(
                partial_E,
                axis,
                src=spmd.Partial,
                dst=spmd.Invariant,
                backward_options={"op_dtype": partial_E.dtype},
            )
        return partial_E

    @staticmethod
    def _norm_sum_scores_over_tokens(
        scores_TE: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return local per-expert sums of normalized router scores."""
        probs_TE = F.normalize(scores_TE, p=1, dim=-1)
        if padding_mask_T is not None:
            probs_TE = probs_TE * ~padding_mask_T.unsqueeze(-1)
        return probs_TE.sum(dim=0)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.instance_acc.device
        with torch.device(buffer_device):
            self.instance_acc = torch.zeros((), dtype=torch.float32)

    def inject(
        self,
        raw_sum: torch.Tensor,
        *,
        carrier: torch.Tensor,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Inject the aux-loss gradient on ``carrier``; accumulate the scaled metric.

        The accumulation is a forward side effect, so it runs inside a
        ``torch_remat`` region with ``recompute=False``: ``torch_remat``-based
        activation checkpointing retains the region instead of re-running it,
        and the metric is counted exactly once per microbatch.  The region
        output is marked with ``recompute_needs_tensor`` because callers
        consume it with bare ops.  Subclasses only need to call this method.

        Args:
            raw_sum: Unnormalized per-microbatch loss value (differentiable).
            carrier: The tensor whose backward path carries the gradient.
            denominator: Step-global routed-token count for the owning block.

        Returns:
            ``carrier`` unchanged (identity forward).
        """
        out = remat.region(
            self._accumulate_and_inject,
            self.remat_region_name("aux_loss"),
            recompute=False,
        )(raw_sum, carrier=carrier, denominator=denominator)
        remat.recompute_needs_tensor(out)
        return out

    def _accumulate_and_inject(
        self,
        raw_sum: torch.Tensor,
        *,
        carrier: torch.Tensor,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Accumulate this microbatch's metric value and inject the gradient."""
        # Scaling the loss is local arithmetic on a per-step scalar. The
        # denominator is reduced outside the model forward, so it carries
        # no mesh annotation for the ambient one. The loss's own type varies
        # with the layout (TP is Invariant with EP token sharding, Replicate
        # without), so no single restated type fits; the injection itself still
        # runs through the checker.
        with spmd.no_typecheck():
            scale = 1.0 / denominator.clamp_min(1)
            injected = raw_sum * (self.coeff * scale)
        # Accumulate the metric in the forward.  The mask is the canonical
        # no_grad side-effect pattern (as for the MoE usage counters) and
        # keeps the buffer out of the autograd graph; the spmd unwrap marks
        # writing an untyped per-rank buffer as a non-SPMD op.
        with spmd.no_typecheck(), torch.no_grad():
            self.instance_acc.add_(raw_sum * scale)
        return _AuxLossInjection.apply(carrier, injected)


def _zero_aux_losses(model_parts) -> None:
    """Roll per-instance ``instance_acc`` values into the ``group_acc``
    registers (once per metric group) and clear them.

    Optimizer step pre-hook; mirrors ``register_moe_load_balancing_hook``.
    """
    AuxLoss.group_acc.clear()
    for part in model_parts:
        for module in part.modules():
            if isinstance(module, AuxLoss):
                key = (module.reduce_mesh, module.metric_name)
                if key not in AuxLoss.group_acc:
                    AuxLoss.group_acc[key] = torch.zeros_like(module.instance_acc)
                AuxLoss.group_acc[key] += module.instance_acc
                module._reset_accumulators()


def collect_aux_loss_metrics(
    parallelism_context: ParallelismContext,
) -> dict[str, torch.Tensor]:
    """Reduce the current step's ``group_acc`` registers for logging.

    Returns ``{metric_name}/mean`` per group as device scalars, ``{}`` if none
    configured.  All ranks call this at log time.

    TODO(#4202): migrate aux-loss metric collection to the distributed tensor
    logging framework once it lands.
    """
    if not AuxLoss._group_counts:
        return {}

    pp_mesh = parallelism_context.get_optional_mesh("pp")

    def _group_acc_or_zero(key: tuple[str, str]) -> torch.Tensor:
        group_acc_value = AuxLoss.group_acc.get(key)
        if group_acc_value is not None:
            return group_acc_value
        # Ranks that own no instance of this group still join the collectives
        # below with a zero contribution.
        return torch.zeros((), dtype=torch.float32, device=device_type)

    group_accs = {key: _group_acc_or_zero(key) for key in AuxLoss._group_counts}
    metrics = {}
    for key, total in sorted(group_accs.items()):
        mesh_name, tag = key
        reduce_mesh = parallelism_context.get_optional_mesh(mesh_name)
        for mesh in (reduce_mesh, pp_mesh):
            if mesh is None:
                continue
            # Sum: each coordinate contributes its own data, and every layer
            # lives on exactly one pipeline stage, so summing over the reduce
            # mesh and the stages counts every layer once.  Dividing by the
            # instance count gathered in ``register_aux_loss_zero_hook`` below
            # (identical on every rank) then gives the mean over all layers.
            total = all_reduce(total, reduceOp="sum", group=mesh)
        metrics[f"{tag}/mean"] = total.double() / AuxLoss._group_counts[key]
    return metrics


def register_aux_loss_zero_hook(
    optimizers: OptimizersContainer,
    model_parts: list[nn.Module],
    parallelism_context: ParallelismContext,
) -> None:
    """Reset the aux-loss metric registry, rebuild it from ``model_parts``,
    and register the step pre-hook that rolls per-instance ``instance_acc``
    into ``group_acc`` and zeroes the instances.

    ``collect_aux_loss_metrics`` relies on the group counts populated here, so
    the registry is only valid for an engine after this runs.  When pipeline
    parallelism is enabled, all PP ranks must reach this call together because
    it gathers local counts via ``all_gather_object``.
    """
    AuxLoss._group_counts.clear()
    AuxLoss.group_acc.clear()
    local_counts: dict[tuple[str, str], int] = {}
    for part in model_parts:
        for module in part.modules():
            if isinstance(module, AuxLoss):
                key = (module.reduce_mesh, module.metric_name)
                local_counts[key] = local_counts.get(key, 0) + 1
    pp_mesh = parallelism_context.get_optional_mesh("pp")
    if pp_mesh is not None:
        pp_group = pp_mesh.get_group()
        gathered: list[dict[tuple[str, str], int]] = [{} for _ in range(pp_mesh.size())]
        torch.distributed.all_gather_object(gathered, local_counts, group=pp_group)
        for rank_counts in gathered:
            for key, count in rank_counts.items():
                AuxLoss._group_counts[key] += count
    else:
        AuxLoss._group_counts.update(local_counts)

    if AuxLoss._group_counts:
        optimizers.register_step_pre_hook(
            lambda *args, **kwargs: _zero_aux_losses(model_parts)
        )
