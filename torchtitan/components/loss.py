# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeAlias, TypeVar

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh

from torchtitan.config import Function
from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.spmd_types import current_spmd_mesh, spmd_mesh_size
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder_sharding import vocab_sharded_on_cp

# PyTorch's default ignore index for cross-entropy loss
IGNORE_INDEX = -100

LossResult: TypeAlias = tuple[torch.Tensor, dict[str, torch.Tensor]]
LossFunction: TypeAlias = Callable[..., LossResult]
LossInput: TypeAlias = torch.Tensor | tuple[torch.Tensor, ...]
LossInputT = TypeVar("LossInputT", contravariant=True)


class Loss(Function[LossResult], Generic[LossInputT], ABC):
    """Callable loss contract used by trainers and loss wrappers."""

    @dataclass(kw_only=True, slots=True)
    class Config(Function.Config):
        """Base configuration type for loss components."""

    @abstractmethod
    def __call__(
        self,
        pred: LossInputT,
        labels: LossInputT,
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> LossResult:
        """Return the scaled loss and any metrics computed by the loss."""
        ...


@local_compile("loss", batch_invariant=False)
def cross_entropy_loss(
    pred: torch.Tensor,
    labels: torch.Tensor,
    *,
    global_vocab_size: int | None = None,
    reduction: Literal["sum", "none"] = "sum",
    vocab_parallel_axis: Literal["tp", "cp"] = "tp",
) -> torch.Tensor:
    """Cross-entropy over ``pred[T, V]`` and ``labels[T]``.

    ``pred`` is upcast to fp32 inside the loss rather than in the model forward,
    so that compiling the loss region fuses the forward and backward casts into
    the loss kernels, which saves both time and memory. The vocab-parallel path
    takes ``pred`` as is and upcasts internally, so the compiled region can save
    the low-precision input for backward instead of an fp32 copy.
    """
    if reduction not in ("sum", "none"):
        raise ValueError(f"Unsupported cross-entropy reduction: {reduction}")
    if spmd_mesh_size(vocab_parallel_axis) > 1:
        if global_vocab_size is None:
            raise ValueError(
                "global_vocab_size is required for vocab-parallel cross-entropy"
            )
        return _LossParallelCrossEntropy.apply(
            pred,
            labels,
            # pyrefly: ignore[missing-attribute]
            current_spmd_mesh().get_group(vocab_parallel_axis),
            global_vocab_size,
            reduction,
        )

    return torch.nn.functional.cross_entropy(
        pred.float(),
        labels,
        reduction=reduction,
        ignore_index=IGNORE_INDEX,
    )


@local_compile("loss", batch_invariant=False)
def cross_entropy_and_logsumexp(
    pred: torch.Tensor,
    labels: torch.Tensor,
    *,
    global_vocab_size: int | None = None,
    vocab_parallel_axis: Literal["tp", "cp"] = "tp",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed cross-entropy and per-token logsumexp over ``pred[T, V]``.

    Returns ``(ce, lse)``: ``ce`` is the CE summed over valid tokens, and
    ``lse[T]`` is ``logsumexp`` over the full vocabulary, 0 for
    ``IGNORE_INDEX`` labels. Both share one logsumexp; under vocab parallelism
    the lse comes from the vocab-parallel CE's existing all-reduces.
    """
    if spmd_mesh_size(vocab_parallel_axis) > 1:
        if global_vocab_size is None:
            raise ValueError(
                "global_vocab_size is required for vocab-parallel cross-entropy"
            )
        return _LossParallelCrossEntropy.apply(
            pred,
            labels,
            # pyrefly: ignore[missing-attribute]
            current_spmd_mesh().get_group(vocab_parallel_axis),
            global_vocab_size,
            "sum",
            True,  # return_lse; apply() is positional-only under spmd typechecking
        )
    logits = pred.float()
    valid = labels != IGNORE_INDEX
    lse = torch.logsumexp(logits, dim=-1)
    target = logits.gather(-1, torch.where(valid, labels, 0).unsqueeze(-1)).squeeze(-1)
    return torch.where(valid, lse - target, 0).sum(), torch.where(valid, lse, 0)


# Target probability at and above which the target gradient is -p_non_target.
# Below it p_target - 1 does not cancel and rounds once, so it is more accurate
# than -p_non_target, which rounds the sum and the divide.
_HIGH_PROB_THRESHOLD = 1 / 4


def _target_mask(target_lane: torch.Tensor, local_vocab_size: int) -> torch.Tensor:
    """``[T, V_local]`` mask of each row's local target lane (none where -1)."""
    lanes = torch.arange(local_vocab_size, device=target_lane.device)
    return lanes == target_lane.unsqueeze(-1)


def _local_vocab_shard(
    logits: torch.Tensor, tp_group: dist.ProcessGroup, global_vocab_size: int
) -> tuple[int, int]:
    """`(vocab_start, local_vocab_size)` of this rank's vocab shard.

    Raises if `logits.shape[-1]` is not `local_vocab_size`, or if this rank's shard is empty.
    Example: global_vocab_size=10, TP=4 -> chunks of 3, and rank 3 holds ids [9, 10): (9, 1).
    """
    tp_world_size = dist.get_world_size(tp_group)
    tp_rank = dist.get_rank(tp_group)
    chunk_size = (global_vocab_size + tp_world_size - 1) // tp_world_size
    vocab_start = min(global_vocab_size, chunk_size * tp_rank)
    vocab_end = min(global_vocab_size, vocab_start + chunk_size)
    local_vocab_size = max(0, vocab_end - vocab_start)
    if logits.shape[-1] != local_vocab_size:
        raise ValueError(
            f"Expected local vocab size {local_vocab_size} for global vocab size "
            f"{global_vocab_size}, got {logits.shape[-1]}."
        )
    if local_vocab_size == 0:
        raise ValueError(
            f"Global vocab size {global_vocab_size} over TP {tp_world_size} leaves rank "
            f"{tp_rank} an empty vocab shard; vocab-parallel cross-entropy and logprobs need "
            "every rank to hold one."
        )
    return vocab_start, local_vocab_size


class _LossParallelCrossEntropy(torch.autograd.Function):
    """
    Vocab-parallel cross-entropy on local ``[T, V_local]`` logits.

    Replaces ``torch.distributed.tensor.parallel.loss_parallel()`` with an
    explicit autograd Function so that SPMD code can operate on local tensors
    and process groups directly, without the DTensor-based context manager.

    Supports uneven vocab sharding (last TP rank may hold fewer classes) and
    ``IGNORE_INDEX`` labels. Forward uses three TP all-reduces (max,
    non-target sumexp, target logit) to aggregate intermediate results in
    distributed softmax; backward needs zero collectives. Forward saves the
    input and per-row statistics, and backward recomputes the gradient.

    The NLL is ``softplus(logsumexp_{j != t}(z_j) - z_t)`` rather than
    ``logsumexp(z) - z_t``, so confident targets keep a nonzero loss and target
    gradient instead of both rounding to exactly 0 (fp32 rounds once the target
    margin exceeds ~16.6) while non-target gradients survive.

    With ``return_lse=True`` it also returns the full-vocab per-token
    logsumexp ``[T]`` (0 for ``IGNORE_INDEX``), built from the already
    all-reduced max and sumexp, so it costs no extra collective. Its backward
    term ``softmax * grad_lse`` is also local.

    All inputs and outputs are plain ``torch.Tensor`` (not DTensor).
    """

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        *,
        logits: torch.Tensor,
        labels: torch.Tensor,
        tp_group: dist.ProcessGroup,
    ) -> None:
        """
        SPMD type: logits S(-1)@TP, labels I@TP -> loss (and lse) I@TP.
        Non-TP axes are passed through from logits to the outputs.
        """
        spmd.assert_type(logits, {tp_group: spmd.S(logits.dim() - 1)})
        spmd.assert_type(labels, {tp_group: spmd.I})
        outputs = result if isinstance(result, tuple) else (result,)
        for output in outputs:
            spmd.assert_local_type_like(
                output,
                logits,
                {tp_group: spmd.I},  # pyrefly: ignore [bad-argument-type]
            )

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        logits: torch.Tensor,
        labels: torch.Tensor,
        tp_group: dist.ProcessGroup,
        global_vocab_size: int,
        reduction: str = "sum",
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute exact CE from local vocab shards via TP all-reduces.

        ``reduction="sum"`` returns the scalar summed loss (SFT/CE).
        ``reduction="none"`` returns the per-token NLL ``[T]``, which GRPO
        negates to get per-token logprobs without all-gathering the vocab.
        ``return_lse=True`` returns ``(loss, lse)`` with ``lse`` of shape ``[T]``.
        """
        logits_dtype = logits.dtype

        vocab_start, local_vocab_size = _local_vocab_shard(
            logits, tp_group, global_vocab_size
        )

        torch._assert_async(
            torch.all(
                (labels == IGNORE_INDEX)
                | ((labels >= 0) & (labels < global_vocab_size))
            ),
            f"labels must be {IGNORE_INDEX} or in [0, {global_vocab_size})",
        )

        # All-reduce max for numerically stable distributed log-softmax.
        local_max = torch.amax(logits, dim=-1, keepdim=True).float()
        local_max = funcol.all_reduce(
            local_max, reduceOp=dist.ReduceOp.MAX.name, group=tp_group
        )

        # Ignored labels are treated as targets that live on no shard: they get
        # no target term, so their loss and gradient stay finite and are zeroed
        # by the label mask. ``target_lane`` is -1 on rows whose target is not
        # on this rank.
        ignored = labels == IGNORE_INDEX
        safe_labels = torch.where(ignored, 0, labels)
        out_of_range = (
            ignored
            | (safe_labels < vocab_start)
            | (safe_labels >= vocab_start + local_vocab_size)
        )
        local_labels = torch.where(out_of_range, 0, safe_labels - vocab_start)
        target_lane = torch.where(out_of_range, -1, local_labels)
        # The TP all-reduce selects the owner rank's shifted target logit.
        local_target_shifted = (
            logits.gather(-1, local_labels.unsqueeze(-1)).squeeze(-1).float()
            - local_max[:, 0]
        )
        target_shifted = torch.where(out_of_range, 0, local_target_shifted)
        target_shifted = funcol.all_reduce(
            target_shifted.unsqueeze(-1),
            reduceOp=dist.ReduceOp.SUM.name,
            group=tp_group,
        )

        # Sum of exp over the non-target classes only. The owner rank drops the
        # target term before summing: once the target dominates, summing it in
        # and subtracting it afterwards loses the small terms to rounding
        # against its exp(0) = 1.
        is_target = _target_mask(target_lane, local_vocab_size)
        exp_shifted = torch.exp(logits.float() - local_max)
        non_target_sumexp = torch.where(is_target, 0, exp_shifted).sum(
            dim=-1, keepdim=True
        )
        non_target_sumexp = funcol.all_reduce(
            non_target_sumexp, reduceOp=dist.ReduceOp.SUM.name, group=tp_group
        )

        # NLL = softplus(logsumexp_{j != t}(z_j) - z_t), which stays accurate
        # when log_softmax at the target rounds to 0. With no non-target mass,
        # log(0) = -inf and the NLL is softplus(-inf) = 0.
        nll = F.softplus(torch.log(non_target_sumexp) - target_shifted)
        result = torch.where(ignored, 0, nll.squeeze(-1))

        # The CE gradient is softmax - onehot. The owner rank's target slot gets
        # p_t - 1, formed by the formula that rounds once: p_t - 1 cancels once
        # the target dominates, so use -p_non_target from _HIGH_PROB_THRESHOLD
        # on.
        target_exp = torch.exp(target_shifted)
        sum_exp = non_target_sumexp + torch.where(ignored.unsqueeze(-1), 0, target_exp)
        target_prob = target_exp / sum_exp
        target_grad = torch.where(
            target_prob < _HIGH_PROB_THRESHOLD,
            target_prob - 1,
            -non_target_sumexp / sum_exp,
        )

        ctx.save_for_backward(
            labels, logits, target_lane, local_max, sum_exp, target_grad
        )
        ctx.logits_dtype = logits_dtype
        ctx.reduction = reduction
        ctx.return_lse = return_lse
        loss = result if reduction == "none" else result.sum()
        if not return_lse:
            return loss
        # Full-vocab logsumexp, identical on every TP rank after the all-reduces.
        lse = (local_max + torch.log(sum_exp)).squeeze(-1)
        return loss, torch.where(ignored, 0, lse)

    @staticmethod
    def backward(  # pyrefly: ignore[bad-override]
        ctx,
        grad_output: torch.Tensor,
        grad_lse: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        (
            labels,
            logits,
            target_lane,
            local_max,
            sum_exp,
            target_grad,
        ) = ctx.saved_tensors
        probs = torch.exp(logits.float() - local_max) / sum_exp
        is_target = _target_mask(target_lane, logits.shape[-1])
        grad_logits = torch.where(is_target, target_grad, probs)

        # reduction="none" gives a per-token ``[T]`` upstream grad; unsqueeze to
        # ``[T, 1]`` to broadcast over the local vocab. "sum" gives the scalar
        # loss grad, which broadcasts as-is.
        if ctx.reduction == "none":
            grad_output = grad_output.unsqueeze(-1)
        grad_output = torch.where(
            (labels != IGNORE_INDEX).unsqueeze(-1), grad_output, 0
        )
        # Scale the gradient in place; it has no other consumer.
        grad_logits.mul_(grad_output)
        if ctx.return_lse:
            # d lse / d logits = softmax; ignored tokens get no lse gradient.
            assert grad_lse is not None
            grad_lse = torch.where(labels != IGNORE_INDEX, grad_lse, 0)
            grad_logits.add_(probs * grad_lse.unsqueeze(-1))
        return grad_logits.to(ctx.logits_dtype), None, None, None, None, None


class CrossEntropyLoss(Loss[torch.Tensor]):
    """Cross-entropy loss with sum reduction for token-based normalization."""

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        global_vocab_size: int | None = None
        """Full vocabulary size, needed for spmd_types loss-parallel CE."""
        z_loss_weight: float | None = None
        """Z-loss weight ``w``: adds ``w * sum(logsumexp(logits)**2)`` to the summed
        CE before token normalization. ``None`` disables it.

        The reported train and validation loss include the z term; compare
        ``ce_loss/mean`` against runs without z-loss."""

    def __init__(self, config: Config):
        self.global_vocab_size = config.global_vocab_size
        self.z_loss_weight = config.z_loss_weight

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        *,
        vocab_parallel_axis: Literal["tp", "cp"] = "tp",
        **kwargs: Any,
    ) -> LossResult:
        """``vocab_parallel_axis`` names the mesh axis that shards the vocab dim
        of ``pred`` when that axis has size > 1."""
        del kwargs
        metrics: dict[str, torch.Tensor] = {}
        if self.z_loss_weight is None:
            ce = cross_entropy_loss(
                pred,
                labels,
                global_vocab_size=self.global_vocab_size,
                vocab_parallel_axis=vocab_parallel_axis,
            )
            loss = ce
        else:
            ce, lse = cross_entropy_and_logsumexp(
                pred,
                labels,
                global_vocab_size=self.global_vocab_size,
                vocab_parallel_axis=vocab_parallel_axis,
            )
            z = lse.square().sum()
            loss = ce + self.z_loss_weight * z
            metrics = {"ce_loss/mean": ce.detach(), "z_loss/mean": z.detach()}

        # loss: V->P, annotate global_loss_token_counts
        if current_spmd_mesh() is not None and vocab_parallel_axis == "tp":
            spmd.assert_type(ce, {"dp": spmd.P, "cp": spmd.P})
            if global_loss_token_counts is not None:
                spmd.assert_type(
                    global_loss_token_counts,
                    {"dp": spmd.R, "cp": spmd.R, "tp": spmd.I},
                )
        elif current_spmd_mesh() is not None and vocab_parallel_axis == "cp":
            # With the vocab sharded over CP, every CP rank holds the loss of
            # all CP-gathered tokens, so the loss is CP-invariant. The
            # vocab-parallel CE drops the token sharding, so mark the sum over
            # this DP rank's tokens as DP-partial.
            if spmd.is_type_checking():
                loss = spmd.mutate_type(loss, "dp", src=spmd.V, dst=spmd.P)
                metrics = {
                    key: spmd.mutate_type(value, "dp", src=spmd.V, dst=spmd.P)
                    for key, value in metrics.items()
                }
            if global_loss_token_counts is not None:
                spmd.assert_type(
                    global_loss_token_counts,
                    {"dp": spmd.R, "cp": spmd.I, "tp": spmd.I},
                )

        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
            metrics = {k: v / global_loss_token_counts for k, v in metrics.items()}
        return loss, metrics


@local_compile("loss", batch_invariant=False)
def mse_loss(pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """MSE loss with sum reduction for Transformer models training."""
    return torch.nn.functional.mse_loss(
        pred.float(), labels.float().detach(), reduction="sum"
    )


class MSELoss(Loss[torch.Tensor]):
    """MSE loss with sum reduction for Transformer models training (e.g. Flux)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        pass

    def __init__(self, config: Config):
        del config
        self._loss_fn: Callable[..., torch.Tensor] = mse_loss

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> LossResult:
        del kwargs
        loss = self._loss_fn(pred, labels)
        # loss: V->P, annotate global_loss_token_counts
        if current_spmd_mesh() is not None:
            spmd.assert_type(loss, {"dp": spmd.P, "cp": spmd.P})
            if global_loss_token_counts is not None:
                spmd.assert_type(
                    global_loss_token_counts,
                    {"dp": spmd.R, "cp": spmd.R, "tp": spmd.I},
                )
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss, {}


class _VocabParallelEntropy(torch.autograd.Function):
    """Exact per-token entropy from vocab-sharded logits without a gather."""

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor,
        *,
        logits: torch.Tensor,
        tp_group: dist.ProcessGroup,
    ) -> None:
        """SPMD type: logits S(-1)@TP -> entropy I@TP."""
        spmd.assert_type(logits, {tp_group: spmd.S(logits.dim() - 1)})
        spmd.assert_local_type_like(
            result,
            logits,
            {tp_group: spmd.I},  # pyrefly: ignore [bad-argument-type]
        )

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        logits: torch.Tensor,
        tp_group: dist.ProcessGroup,
    ) -> torch.Tensor:
        del ctx
        logits = logits.float()

        local_max = torch.amax(logits, dim=-1, keepdim=True)
        global_max = funcol.all_reduce(
            local_max, reduceOp=dist.ReduceOp.MAX.name, group=tp_group
        )

        shifted = logits - global_max
        shifted_exp = torch.exp(shifted)
        local_sumexp = shifted_exp.sum(dim=-1)
        # Avoid 0 * -inf for finite distributions with masked logits while
        # preserving NaNs for invalid distributions such as all -inf logits.
        shifted_weighted = torch.where(
            torch.isneginf(shifted),
            torch.zeros_like(shifted),
            shifted_exp * shifted,
        )
        local_weighted_sum = shifted_weighted.sum(dim=-1)
        global_stats = funcol.all_reduce(
            torch.stack((local_sumexp, local_weighted_sum)),
            reduceOp=dist.ReduceOp.SUM.name,
            group=tp_group,
        )
        sumexp, weighted_sum = global_stats.unbind()
        return torch.log(sumexp) - weighted_sum / sumexp


@local_compile("loss", batch_invariant=False)
def compute_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    vocab_parallel_group: dist.ProcessGroup | None,
    return_entropy: bool = False,
    global_vocab_size: int | None = None,
    temperature: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Per-token logprobs from ``logits[T, V]`` and ``labels[T]``.

    With ``temperature[T]``, logprobs and entropy use ``softmax(logits / temperature)``.

    When ``return_entropy`` is set, also returns per-token Shannon entropy
    ``H(p) = logsumexp(logits) - sum(softmax(logits) * logits)``, with shape
    ``[T]``. ``vocab_parallel_group`` explicitly describes the logits layout:
    a process group means that logits contain a local vocabulary shard, while
    ``None`` means they contain the full vocabulary. Batch-invariant mode
    gathers shards so trainer and vLLM generator perform the same operation
    sequence. Otherwise, statistics are computed directly from the shards.
    Entropy is a metric only, so it is computed under ``no_grad``: it never
    contributes gradient and must not build an autograd graph over the logits
    softmax.

    Returns ``logprobs`` when ``return_entropy`` is False, else
    ``(logprobs, entropy)``.
    """
    if temperature is not None:
        # Divide, never multiply by the reciprocal: batch-invariant runs need logprobs bitwise
        # equal to vLLM's, which divides.
        # expand_as skips Inductor's div-softmax rewrite, whose isfinite guard writes two fp32
        # [T, V] buffers for a [T, 1] divisor: 1529 us with a [T, 1] divisor vs 806 us expanded,
        # per [1280, 151936] chunk, fwd+bwd, GB300.
        # TODO: drop expand_as once Inductor's div-softmax rewrite stops writing its isfinite
        # buffers for a broadcast tensor divisor (guard added in pytorch/pytorch#184046).
        logits = logits / temperature.unsqueeze(-1).expand_as(logits)
    if vocab_parallel_group is not None:
        if global_vocab_size is None:
            raise ValueError(
                "global_vocab_size is required for vocab-parallel policy statistics"
            )
        if not is_in_batch_invariant_mode():
            logprobs = -_LossParallelCrossEntropy.apply(
                logits,
                labels,
                vocab_parallel_group,
                global_vocab_size,
                "none",
            )
            if not return_entropy:
                return logprobs
            with torch.no_grad():
                entropy = _VocabParallelEntropy.apply(
                    logits,
                    vocab_parallel_group,
                )
            return logprobs, entropy

        # The model returns a plain local vocab shard. Labels are global token
        # ids, so batch-invariant cross_entropy needs full-vocab logits.
        # dst=I, not R: the vocab all-gather's grad is the replicated upstream
        # grad sliced back to this rank's vocab shard (I's backward), not an
        # all-reduce (R's backward), which would over-count by the TP degree.
        logits = spmd.redistribute(
            logits,
            vocab_parallel_group,
            src=spmd.S(-1),
            dst=spmd.I,
        )

    # Single bf16->fp32 upcast, reused by both logprobs and (optionally) entropy.
    logits = logits.float()
    logprobs = -F.cross_entropy(
        logits,
        labels,
        reduction="none",
        ignore_index=IGNORE_INDEX,
    )
    if not return_entropy:
        return logprobs
    with torch.no_grad():
        log_normalizer = torch.logsumexp(logits, dim=-1)
        # Match _VocabParallelEntropy's zero contribution for masked logits.
        weighted_logits = (torch.softmax(logits, dim=-1) * logits).nan_to_num_(
            nan=0.0, posinf=torch.inf, neginf=-torch.inf
        )
        entropy = log_normalizer - weighted_logits.sum(dim=-1)
        entropy.masked_fill_(~torch.isfinite(log_normalizer), torch.nan)
    return logprobs, entropy


def compute_topk_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    labels: torch.Tensor,
    label_logprobs: torch.Tensor,
    vocab_parallel_group: dist.ProcessGroup | None,
    global_vocab_size: int | None,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Logprobs of ``token_ids`` under ``softmax(logits / temperature)``, computed from the
    label's logprob instead of a second log-softmax.

    Shapes: ``logits`` [T, V] (or this rank's [T, V_local] vocab shard), ``token_ids`` [T, k],
    ``labels`` [T], ``label_logprobs`` [T] (what ``compute_logprobs`` returned for
    ``labels``), ``temperature`` [T]. Returns [T, k].

    Tokens at the same position share the softmax normalizer, so their logprobs differ by
    their scaled logit difference:

        log p_v = log p_y + (logits_v - logits_y) / T

    This gathers only k + 1 logits per position and keeps no [T, V] tensor for backward;
    the gradient through the normalizer flows through ``label_logprobs``.

    Example (V = 3, k = 2, T = 2):

        logits         = [[4.0, 2.0, 0.0]]       # / T = [2.0, 1.0, 0.0]
        labels         = [1]
        label_logprobs = [1.0 - 2.41] = [-1.41]  # 2.41 = logsumexp([2.0, 1.0, 0.0])
        token_ids      = [[0, 2]]
        result         = -1.41 + ([2.0, 0.0] - 1.0) = [[-0.41, -2.41]]

    With ``vocab_parallel_group``, one TP all-reduce of the gathered logits (the owner shard
    contributes each logit, the others 0) makes the result exact and identical on every rank.

    In batch-invariant mode the generators' logprob hooks call this function too, with
    their sampled tokens and logprobs. Those equal the trainer's bitwise, so the top-k
    logprobs match bitwise as well.
    """
    scaled = _gather_scaled_logits(
        logits,
        token_ids,
        labels=labels,
        vocab_parallel_group=vocab_parallel_group,
        global_vocab_size=global_vocab_size,
        temperature=temperature,
    )
    return label_logprobs.unsqueeze(-1) + (scaled[:, 1:] - scaled[:, :1])


def _gather_scaled_logits(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    labels: torch.Tensor,
    vocab_parallel_group: dist.ProcessGroup | None,
    global_vocab_size: int | None,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """``[T, 1 + k]`` fp32 ``logits / temperature`` of each label (column 0) and its
    ``token_ids[T, k]``, gathered from a vocab shard under TP (`_VocabParallelGather`)."""
    if vocab_parallel_group is not None and global_vocab_size is None:
        raise ValueError(
            "global_vocab_size is required to gather logits from a vocab shard"
        )

    # Ignored labels (loss-masked positions) gather a placeholder column; callers mask
    # those rows.
    token_ids = torch.cat([labels.clamp_min(0).unsqueeze(-1), token_ids], dim=-1).long()
    if vocab_parallel_group is not None:
        gathered = _VocabParallelGather.apply(
            logits, token_ids, vocab_parallel_group, global_vocab_size
        )
    else:
        gathered = logits.gather(-1, token_ids)
    # compute_logprobs' division, after the gather: elementwise, so the values are the same.
    return (gathered / temperature.unsqueeze(-1)).float()


def compute_kept_set_logprobs(
    logits: torch.Tensor,
    kept_token_ids: torch.Tensor,
    kept_mask: torch.Tensor,
    *,
    labels: torch.Tensor,
    vocab_parallel_group: dist.ProcessGroup | None,
    global_vocab_size: int | None,
    temperature: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Logprobs renormalized over each token's kept set S, the tokens top-k/top-p let the
    generator sample from: ``log p_S(v) = logits_v / T - logsumexp_{u in S}(logits_u / T)``.

    Gathers only the label's and the kept tokens' logits, as `compute_topk_logprobs` does (one
    TP all-reduce under TP), so no ``[T, V]`` softmax is computed or saved for backward.

    Args:
        logits: [T, V] logits (a vocab shard under TP).
        kept_token_ids: [T, k] each token's kept set, padded to ``k`` (padding ids must be valid
            ids, e.g. 0).
        kept_mask: [T, k] True on the kept tokens; a row with none (e.g. a token the loss drops
            for a non-finite generator logprob) gets a finite placeholder label logprob, which
            callers mask.
        labels: [T] sampled tokens; each must be in its kept set where the loss uses it.
        vocab_parallel_group: TP group when ``logits`` hold a vocab shard, else None.
        global_vocab_size: full vocabulary size; required under TP.
        temperature: [T] temperature each token was sampled at.

    Returns:
        ([T] label logprobs, [T, k] kept-token logprobs, -inf on padding).

    Example:

        logits = log([[0.5, 0.3, 0.2]]);  temperature = [1.0];  labels = [1]
        kept_token_ids = [[0, 1, 0]];  kept_mask = [[True, True, False]]
        ->  (log([0.375]), log([[0.625, 0.375, 0]]))
    """
    scaled = _gather_scaled_logits(
        logits,
        kept_token_ids,
        labels=labels,
        vocab_parallel_group=vocab_parallel_group,
        global_vocab_size=global_vocab_size,
        temperature=temperature,
    )
    # A row without kept tokens normalizes over its placeholders: logsumexp([-inf, ...]) = -inf
    # would make its label logprob +inf, and a loss that multiplies by its mask NaN.
    has_kept = kept_mask.any(-1, keepdim=True)
    kept_scaled = torch.where(kept_mask | ~has_kept, scaled[:, 1:], -torch.inf)
    log_normalizer = torch.logsumexp(kept_scaled, dim=-1, keepdim=True)
    kept_logprobs = torch.where(kept_mask, kept_scaled - log_normalizer, -torch.inf)
    return (scaled[:, :1] - log_normalizer).squeeze(-1), kept_logprobs


class _VocabParallelGather(torch.autograd.Function):
    """``logits.gather(-1, token_ids)`` of global ``token_ids`` from local ``[T, V_local]``
    logits shards, with one TP all-reduce.

    Each id lives on exactly one shard, which contributes its logit; the others contribute
    0, so ``x + 0`` is exact in any order and accumulation dtype (up to the sign of a zero
    logit). The output is identical on every rank, so backward needs no collective: each rank
    scatters the gradient into its own shard.
    """

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor,
        *,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        tp_group: dist.ProcessGroup,
    ) -> None:
        """SPMD type: logits S(-1)@TP, token_ids I@TP -> gathered logits I@TP."""
        spmd.assert_type(logits, {tp_group: spmd.S(logits.dim() - 1)})
        spmd.assert_type(token_ids, {tp_group: spmd.I})
        spmd.assert_local_type_like(
            result,
            logits,
            {tp_group: spmd.I},  # pyrefly: ignore [bad-argument-type]
        )

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        tp_group: dist.ProcessGroup,
        global_vocab_size: int,
    ) -> torch.Tensor:
        vocab_start, local_vocab_size = _local_vocab_shard(
            logits, tp_group, global_vocab_size
        )
        torch._assert_async(
            torch.all((token_ids >= 0) & (token_ids < global_vocab_size)),
            f"top-k token ids must be in [0, {global_vocab_size})",
        )
        local_token_ids = token_ids - vocab_start
        in_shard = (local_token_ids >= 0) & (local_token_ids < local_vocab_size)
        local_token_ids = local_token_ids.clamp(0, local_vocab_size - 1)
        gathered = funcol.all_reduce(
            torch.where(in_shard, logits.gather(-1, local_token_ids), 0.0),
            reduceOp=dist.ReduceOp.SUM.name,
            group=tp_group,
        )
        ctx.save_for_backward(local_token_ids, in_shard)
        ctx.logits_shape, ctx.logits_dtype = logits.shape, logits.dtype
        return gathered

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        local_token_ids, in_shard = ctx.saved_tensors
        grad_logits = torch.zeros(
            ctx.logits_shape, dtype=grad_output.dtype, device=grad_output.device
        )
        grad_logits.scatter_add_(
            -1, local_token_ids, torch.where(in_shard, grad_output, 0.0)
        )
        return grad_logits.to(ctx.logits_dtype), None, None, None


class _DecoderOutputGradientBackProp(torch.autograd.Function):
    """Bridges chunked lm_head backward with decoder backward via autograd.

    Forward takes hidden states (connected to the decoder graph), their
    accumulated gradients from chunked lm_head backward, and the loss value.
    Returns a detached loss with this Function as its grad_fn.

    Backward returns each accumulated gradient for its corresponding hidden
    state. Autograd then propagates them through the decoder layers
    automatically -- no explicit hidden_states.backward() needed.
    """

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, num_predictions: int, *args: torch.Tensor) -> torch.Tensor:
        # args = (*model_outputs, *accumulated_grads, total_loss), with N
        # model outputs followed by N corresponding accumulated gradients.
        if len(args) != 2 * num_predictions + 1:
            raise ValueError(
                "Chunked-loss autograd bridge expected "
                f"{2 * num_predictions + 1} tensor arguments for "
                f"{num_predictions} predictions, got {len(args)}."
            )
        ctx.num_predictions = num_predictions
        ctx.save_for_backward(*args[num_predictions : 2 * num_predictions])
        return args[-1].detach()

    @staticmethod
    def backward(  # pyrefly: ignore[bad-override]
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        # Return each accumulated gradient for its corresponding hidden state.
        # Autograd then propagates them through the hidden states' existing
        # decoder graph -- equivalent to
        # torch.autograd.backward(hidden_states, accumulated_grads), but expressed
        # as return values so autograd handles the traversal in a single pass
        # (no "backward through graph twice" error).
        # Note: this is not safe if downstream accidentally runs tensor ops after
        # the loss returns, which would produce a non-trivial grad_output that we
        # need to properly handle. The complicated part is that grad_output might
        # not be on the same device mesh as the accumulated gradients.
        del grad_output
        accumulated_grads = ctx.saved_tensors
        return (
            None,
            *accumulated_grads,
            *(None for _ in range(ctx.num_predictions)),
            None,
        )


class GradAccumulator:
    """Accumulates chunk gradients into a pre-allocated buffer.

    Instead of collecting chunk gradients in a list and concatenating at the end,
    this uses a pre-allocated buffer with in-place copies for better memory efficiency.

    Args:
        reference: Reference tensor for shape and device.
        num_chunks: Number of chunks that will be added.
        seq_dim: The sequence dimension along which chunks are accumulated.
        dtype: Dtype for the buffer.

    Usage:
        accumulator = GradAccumulator(hidden_states, num_chunks=4, dtype=torch.float32)
        for chunk_grad in chunk_grads:
            accumulator.add(chunk_grad)
        full_grad = accumulator.buffer
    """

    def __init__(
        self,
        reference: torch.Tensor,
        *,
        num_chunks: int,
        seq_dim: int = 0,
        dtype: torch.dtype,
    ):
        self.num_chunks = num_chunks
        self.seq_dim = seq_dim
        self._next_idx = 0
        self.buffer = torch.zeros_like(reference, dtype=dtype)

    def add(self, chunk_grad: torch.Tensor) -> None:
        """Add the next chunk gradient sequentially.

        Chunks must be added in order (0, 1, 2, ..., num_chunks - 1).
        """
        if self._next_idx >= self.num_chunks:
            raise ValueError(f"Already added {self.num_chunks} chunks, cannot add more")

        if chunk_grad.dtype != self.buffer.dtype:
            chunk_grad = chunk_grad.to(self.buffer.dtype)

        chunk_seq_len = chunk_grad.shape[self.seq_dim]
        start = self._next_idx * chunk_seq_len
        end = start + chunk_seq_len

        slices = [slice(None)] * self.buffer.ndim
        slices[self.seq_dim] = slice(start, end)
        self.buffer[tuple(slices)] = chunk_grad

        self._next_idx += 1


def loss_metric_reduce_op(key: str) -> Literal["sum", "max", "min"]:
    """How loss metric ``key`` is combined across chunks, microbatches and ranks.

    Keys ending in ``/mean``, ``/frac``, ``_mean`` or ``_frac`` are summed:
    they are normalized by the global valid-token count, so their sum is the
    global value. Keys ending in ``/max`` or ``/min`` take the max or min.
    """
    if key.endswith(("/mean", "/frac", "_mean", "_frac")):
        return "sum"
    if key.endswith("/max"):
        return "max"
    if key.endswith("/min"):
        return "min"
    raise ValueError(
        f"Do not know how to reduce metric '{key}'. "
        "Use a /mean, /frac, _mean, _frac, /max, or /min suffix."
    )


_LOCAL_REDUCE_FNS = {"sum": torch.add, "max": torch.maximum, "min": torch.minimum}
_DIST_REDUCE_OPS = {
    "sum": dist.ReduceOp.SUM.name,
    "max": dist.ReduceOp.MAX.name,
    "min": dist.ReduceOp.MIN.name,
}


def combine_loss_metrics(
    metrics_list: Iterable[dict[str, torch.Tensor]],
    *,
    mesh: DeviceMesh | None = None,
) -> dict[str, torch.Tensor]:
    """Combine per-chunk or per-microbatch loss metrics into one dict.

    Each key is reduced with ``loss_metric_reduce_op(key)``.

    Args:
        metrics_list: Metric dicts to combine on this rank.
        mesh: If given, the combined metrics are also reduced across it (e.g.
            the trainer's loss mesh). Leave ``None`` inside the training step,
            where no collectives may run.
    """
    reduced: dict[str, torch.Tensor] = {}
    for metrics in metrics_list:
        for key, value in metrics.items():
            reduce = _LOCAL_REDUCE_FNS[loss_metric_reduce_op(key)]
            reduced[key] = value if key not in reduced else reduce(reduced[key], value)
    if mesh is not None:
        # Sorted so every rank issues the collectives in the same order.
        for key in sorted(reduced):
            reduced[key] = funcol.wait_tensor(
                funcol.all_reduce(
                    reduced[key],
                    reduceOp=_DIST_REDUCE_OPS[loss_metric_reduce_op(key)],
                    group=mesh,
                )
            )
    return reduced


class ChunkedLossWrapper(Loss[LossInput]):
    """Chunked loss wrapper that splits the sequence dimension to reduce peak memory.

    Instead of materializing the full [T, V] logits tensor at once, this splits
    the hidden states into N chunks along the token dimension and computes
    lm_head + loss on each chunk sequentially. This reduces peak memory
    from O(T*V) to O(T/N*V).

    The inner ``loss_fn`` defaults to ``CrossEntropyLoss`` and is called once per
    chunk on logits from that chunk. ``pred`` and ``labels`` may be aligned
    tuples; their tensor or tuple structure is preserved when calling the inner
    loss. Additional per-token ``loss_inputs`` are chunked along the same
    sequence dimension and forwarded to the inner loss.

    The flow:
    1. Model forward with _skip_lm_head=True to get one or more hidden states [T, D]
    2. Split each hidden state and its labels into N chunks along seq dim
    3. Detach each hidden-state chunk at the lm_head boundary
    4. Disable FSDP reshard on lm_head across all outputs and chunks
    5. For each chunk: lm_head on each output -> loss_fn(logits, labels, gvt) -> backward()
    6. Assemble one full gradient [T, D] per output via GradAccumulator
    7. Backward through the decoder once with all accumulated gradients

    FSDP2 composability:
        The lm_head's FSDP reshard-after-forward and reshard-after-backward are
        temporarily disabled during the chunked loop so that the weight stays
        unsharded across all outputs and chunks (avoiding repeated all-gathers).
        Pipeline schedules own head reduction and parameter residency. Outside
        pipeline schedules, the final chunk uses the caller's synchronization
        policy. With pending microbatch gradients, the decoder's group hooks or
        root callback reduce the head instead, keeping each group's gradients
        together. Inner backwards preserve the decoder's prefetch and
        finalization state. Frozen decoders finish through the head backward
        or the caller's manual finalization.

    TP / SP composability:
        The root decoder norm emits hidden states that are replicated on the
        TP axis before chunking, so each chunk enters the lm_head as
        ``Replicate()`` input regardless of whether SP is enabled.

        When loss parallel is applied, each TP rank
        computes partial CE on its ``V/tp`` slice, with an internal
        all-reduce for the correct log-sum-exp.

    CP: Further chunks the local sequence dimension. Works out of the box.
    If the lm_head sharding config shards the vocab over CP, hidden states
    and labels are all-gathered over CP, each CP rank computes CE on its
    ``V/cp`` slice for all gathered tokens and reports 1/cp of the loss. The
    accumulated hidden-state gradient is reduce-scattered back.

    Compile: the inner ``loss_fn`` can be compiled independently; lm_head is not compiled.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        num_chunks: int = 8
        """Number of chunks to split the sequence into."""

        loss_fn: Loss.Config = field(default_factory=CrossEntropyLoss.Config)
        """Loss applied to each chunk's logits."""

    def __init__(self, config: Config):
        self.num_chunks = config.num_chunks
        self.loss_fn: Callable[..., LossResult] = config.loss_fn.build()
        self.lm_head: nn.Module | None = None
        self._vocab_on_cp = False

    def set_lm_head(self, lm_head: nn.Module) -> None:
        """Set the lm_head module. Must be called before the first __call__."""
        self.lm_head = lm_head
        self._vocab_on_cp = isinstance(lm_head, Module) and vocab_sharded_on_cp(
            lm_head._sharding_config
        )

    def __call__(
        self,
        pred: LossInput,
        labels: LossInput,
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute chunked loss.

        Every prediction represented by ``pred`` must come from model forward
        with ``_skip_lm_head=True``. Tensor inputs must be paired with tensor
        labels; tuple inputs must contain one labels tensor per prediction.

        Per-chunk backward runs when the decoder outputs or head require
        gradients, including training the lm_head on frozen decoder outputs.
        With frozen decoder outputs, ``no_grad`` runs chunked forward only.

        Returns a differentiable loss and metrics. When ``.backward()`` is called
        on the loss, it triggers backward through the decoder via a custom
        autograd Function. With frozen decoder outputs and a trainable head,
        head gradients are already accumulated. The returned loss is a leaf
        whose backward accumulates only its own gradient.
        """
        from torchtitan.distributed.fsdp_lifecycle import fsdp_partial_backwards

        num_chunks = self.num_chunks
        lm_head = self.lm_head
        assert lm_head is not None, "Set lm_head before calling ChunkedLossWrapper"
        if isinstance(pred, torch.Tensor) and isinstance(labels, torch.Tensor):
            is_multi_output = False
            pred = (pred,)
            labels = (labels,)
        elif (
            isinstance(pred, tuple)
            and isinstance(labels, tuple)
            and len(pred) > 0
            and len(pred) == len(labels)
        ):
            is_multi_output = True
        else:
            raise ValueError(
                "ChunkedLossWrapper requires either one prediction/labels "
                "tensor pair or non-empty aligned tuples."
            )
        decoder_requires_grad = pred[0].requires_grad
        if any(
            prediction.requires_grad != decoder_requires_grad for prediction in pred[1:]
        ):
            raise ValueError(
                "All chunked-loss predictions must agree on whether gradients "
                "are required."
            )
        run_backward = decoder_requires_grad or (
            torch.is_grad_enabled()
            and any(p.requires_grad for p in lm_head.parameters())
        )

        # Chunking operates on the local tensor. Equal chunk sizes match
        # GradAccumulator's sequential slice
        # writes, which use one chunk length for each write offset.
        def _chunk_local(t):
            seq_len = t.shape[0]
            torch._check(
                seq_len % num_chunks == 0,
                lambda: "ChunkedLossWrapper sequence length must be divisible by num_chunks",
            )
            chunk_len = seq_len // num_chunks
            return tuple(
                c.contiguous() for c in torch.split(t, [chunk_len] * num_chunks, dim=0)
            )

        with spmd.local():
            cp_group = None
            loss_pred = pred
            cp_loss_kwargs = {}
            if self._vocab_on_cp:
                # loss_inputs are not gathered over CP. validation.py allows only
                # CrossEntropyLoss here, and it ignores loss_inputs.
                cp_loss_kwargs = {"vocab_parallel_axis": "cp"}
                # pyrefly: ignore[missing-attribute]
                cp_group = current_spmd_mesh().get_group("cp")
                loss_pred = tuple(
                    spmd.redistribute(h.detach(), cp_group, src=spmd.S(0), dst=spmd.R)
                    for h in pred
                )
                # Labels have no gradient, so they gather to CP-invariant, as
                # the vocab-parallel CE expects.
                labels = tuple(
                    spmd.redistribute(label, cp_group, src=spmd.S(0), dst=spmd.I)
                    for label in labels
                )
            # ``detach`` + ``requires_grad_`` makes each chunk a leaf so it
            # accumulates ``.grad`` for ``GradAccumulator``.
            hidden_state_chunks_per_output = tuple(
                tuple(
                    chunk.detach().requires_grad_(decoder_requires_grad)
                    for chunk in _chunk_local(hidden_state)
                )
                for hidden_state in loss_pred
            )
            label_chunks_per_output = tuple(_chunk_local(label) for label in labels)
            input_chunks = {
                key: _chunk_local(value) if isinstance(value, torch.Tensor) else value
                for key, value in loss_inputs.items()
            }
            grad_accumulators = (
                tuple(
                    GradAccumulator(
                        hidden_state,
                        num_chunks=num_chunks,
                        dtype=hidden_state.dtype,
                    )
                    for hidden_state in loss_pred
                )
                if decoder_requires_grad
                else ()
            )

            total_loss = pred[0].new_zeros((), dtype=torch.float32)
            if spmd.is_type_checking():
                total_loss = spmd.mutate_type(
                    total_loss,
                    src=spmd.R,
                    dst={"dp": spmd.P, "cp": spmd.P, "tp": spmd.I},
                )
            chunk_metrics_list: list[dict[str, torch.Tensor]] = []

            with fsdp_partial_backwards(
                lm_head,
                run_backward=run_backward,
                outer_backward_follows=decoder_requires_grad,
            ) as fsdp:
                for chunk_index in range(num_chunks):
                    if chunk_index == num_chunks - 1:
                        fsdp.before_last_forward()

                    h_chunks = tuple(
                        chunks[chunk_index] for chunks in hidden_state_chunks_per_output
                    )
                    label_chunks: LossInput = tuple(
                        chunks[chunk_index] for chunks in label_chunks_per_output
                    )
                    loss_inputs = {
                        key: chunks[chunk_index]
                        if isinstance(chunks, tuple)
                        else chunks
                        for key, chunks in input_chunks.items()
                    }
                    # TODO: compile lm_head together with loss_fn (only loss_fn is
                    # compiled today): frees the fp32 dlogits right after the split, 1.2 GiB per
                    # Qwen3-8B chunk. Blocked: compiling HiMidLoLinear rounds grad_weight to bf16
                    # (https://github.com/pytorch/pytorch/pull/197381). With FSDP2, fullgraph also
                    # fails at lm_head's hooks, which can't be traced.
                    logits: LossInput = tuple(lm_head(h_chunk) for h_chunk in h_chunks)
                    logits = fsdp.after_forward(logits)
                    if not is_multi_output:
                        logits = logits[0]
                        label_chunks = label_chunks[0]
                    chunk_loss, chunk_metrics = self.loss_fn(
                        logits,
                        label_chunks,
                        global_loss_token_counts,
                        **loss_inputs,
                        **cp_loss_kwargs,
                    )
                    reported_loss = chunk_loss
                    if cp_group is not None:
                        # Every CP rank holds the same loss of all gathered
                        # tokens. The trainer sums the loss and metrics over CP,
                        # so report 1/cp of them.
                        cp_size = cp_group.size()
                        reported_loss = chunk_loss / cp_size
                        chunk_metrics = {
                            key: value / cp_size for key, value in chunk_metrics.items()
                        }
                        if spmd.is_type_checking():
                            reported_loss = spmd.mutate_type(
                                reported_loss, cp_group, src=spmd.I, dst=spmd.P
                            )
                            chunk_metrics = {
                                key: spmd.mutate_type(
                                    value, cp_group, src=spmd.I, dst=spmd.P
                                )
                                for key, value in chunk_metrics.items()
                            }
                    # Free logits before backward.
                    del logits
                    chunk_metrics_list.append(chunk_metrics)
                    total_loss = total_loss + reported_loss.detach()

                    if run_backward:
                        with spmd.no_typecheck():
                            chunk_loss.backward()
                            if decoder_requires_grad:
                                for h_chunk, grad_accumulator in zip(
                                    h_chunks, grad_accumulators, strict=True
                                ):
                                    assert h_chunk.grad is not None
                                    grad_accumulator.add(h_chunk.grad)
                                    h_chunk.grad = None

            metrics = combine_loss_metrics(chunk_metrics_list)
            if not decoder_requires_grad:
                # Scaling this leaf cannot rescale already accumulated head gradients.
                return total_loss.requires_grad_(run_backward), metrics

            accumulated_grads = tuple(
                grad_accumulator.buffer for grad_accumulator in grad_accumulators
            )
            if cp_group is not None:
                # Each CP rank holds the gradient contribution of its vocab
                # slice for all gathered tokens.
                if spmd.is_type_checking():
                    accumulated_grads = tuple(
                        spmd.mutate_type(grad, cp_group, src=spmd.R, dst=spmd.P)
                        for grad in accumulated_grads
                    )
                accumulated_grads = tuple(
                    spmd.redistribute(grad, cp_group, src=spmd.P, dst=spmd.S(0))
                    for grad in accumulated_grads
                )

        with spmd.no_typecheck():
            loss = self._gradient_backprop(
                pred,
                accumulated_grads,
                total_loss,
            )
        return loss, metrics

    def _gradient_backprop(
        self,
        hidden_states: tuple[torch.Tensor, ...],
        accumulated_grads: tuple[torch.Tensor, ...],
        total_loss: torch.Tensor,
    ) -> torch.Tensor:
        """Return a differentiable loss via _DecoderOutputGradientBackProp.
        When ``.backward()`` is called (by the trainer or PP schedule),
        autograd calls ``_DecoderOutputGradientBackProp.backward`` which
        returns each accumulated gradient for its corresponding hidden state,
        propagating through the decoder. Subclasses override to swap in a
        different autograd Function.
        """
        return _DecoderOutputGradientBackProp.apply(
            len(hidden_states),
            *hidden_states,
            *accumulated_grads,
            total_loss,
        )
