# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from typing import cast, Protocol

import spmd_types as spmd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat
from torch.optim import Optimizer

from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    maybe_set_sparse_mesh,
    spmd_dense_sp_enabled,
    spmd_local_context,
    spmd_mesh_group,
    spmd_mesh_size,
    spmd_sparse_mesh,
)
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import (
    BinaryActivationFn,
    Sigmoid,
    SwiGLU,
    UnaryActivationFn,
)
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.feed_forward import DenseFeedForward, FeedForward
from torchtitan.models.common.linear import GroupedLinear, scale_rows_by_scores
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear

from .token_dispatcher import (
    EPDispatchMetadata,
    HybridEPTokenDispatcher,
    LocalTokenDispatcher,
)

# Shape suffix legend
# (https://medium.com/@NoamShazeer/shape-suffixes-good-coding-style-f836e72e24fd):
#   T = num tokens, D = model dimension,
#   F = hidden (FFN intermediate) dimension, E = num experts,
#   B = histogram bins,
#   e = num local experts (E / EP, used in token dispatcher for
#       per-local-expert token counts after EP dispatch /_permute),
#   K = top-k, N = routed tokens (T*K),
#   R = routed tokens assigned to local experts,
#   O = expert output features, I = expert input features
#       (roles, not model dims: the _grouped_mm seam takes the expert
#        weight in its stored (E, O, I) orientation, which is (E, F, D)
#        for the up/gate projections and (E, D, F) for the down one)


@local_compile(
    "moe_masked_output_postprocess", is_batch_invariant=False, is_bitwise=False
)
def _masked_output_postprocess(
    postprocess: Module, routed_output_RD: torch.Tensor, offsets_E: torch.Tensor
) -> torch.Tensor:
    """Run ``postprocess`` on non-blocking HybridEP output with capacity rows.

    HybridEP sizes the routed rows to its capacity. Rows past the last offset
    are never written: not by w2 in forward, and not by the combine backward.
    Mask them around the postprocess so its forward stays finite and its
    parameters get no gradient from them. ``torch.where`` also drops NaN
    garbage. Compiling the region fuses both masks into the postprocess kernels.
    """
    row_ids_R = torch.arange(routed_output_RD.shape[0], device=offsets_E.device)
    valid_R1 = (row_ids_R < offsets_E[-1]).unsqueeze(-1)
    routed_output_RD = postprocess(torch.where(valid_R1, routed_output_RD, 0))
    return torch.where(valid_R1, routed_output_RD, 0)


@cache
def _shared_experts_stream(device: torch.device) -> torch.Stream:
    """Return the side stream that runs the shared experts on ``device``.

    The cross-stream tensors of the shared experts are tagged with
    ``record_stream``. During CUDA graph capture the caching allocator cannot
    query events, so by default it holds every such freed block until capture
    ends, which accumulates over the microbatches of a captured step. With
    ``graph_capture_record_stream_reuse`` it reuses a block once the captured
    graph orders the block's other-stream uses before the reuse. The option
    belongs to the CUDA (and ROCm) caching allocator; other accelerators'
    allocators reject it.
    """
    if device.type == "cuda":
        torch.accelerator.set_allocator_settings(
            {"graph_capture_record_stream_reuse": True}
        )
    return torch.Stream(device=device)


class _JoinSideStreamInBackward(torch.autograd.Function):
    """Identity whose backward makes the caller stream wait for the side stream.

    Applied on the caller stream to the MoE input, before both branches, so it
    is the MoE's first autograd node: its backward runs once the routed and
    shared branches have both enqueued their input gradients. Autograd orders a
    gradient that crosses streams with an event recorded right after its
    producing node, but a parameter's AccumulateGrad runs later on the side
    stream. When it adds into an existing ``.grad`` (accumulation without
    ``inplace_wgrad_accum``), that add is ordered before nothing on the caller
    stream until ``backward()`` returns, so a caller-stream reader inside the
    same backward, e.g. FSDP's post-backward reduce-scatter on the last
    microbatch, can read a partial gradient. Every shared-expert parameter
    gradient is produced on the way to this input's gradient, and the engine
    runs AccumulateGrad before any other ready node, so when this backward runs
    all their accumulations are enqueued on the side stream. Joining earlier,
    e.g. at the shared experts' input, would make the whole routed backward
    wait for the shared backward: the shared nodes, recorded last, run first.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx: torch.autograd.function.FunctionCtx,
        x_TD: torch.Tensor,
        side: torch.Stream,
    ) -> torch.Tensor:
        ctx.side = side  # pyrefly: ignore[missing-attribute]
        return x_TD.view_as(x_TD)

    @staticmethod
    def backward(  # pyrefly: ignore[bad-override]
        ctx: torch.autograd.function.FunctionCtx, grad_TD: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        torch.accelerator.current_stream(grad_TD.device).wait_stream(
            ctx.side  # pyrefly: ignore[missing-attribute]
        )
        return grad_TD, None


class RoutedExperts(Module):
    """Local SPMD region with first-class grouped expert projections."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        w13: GroupedLinear.Config
        w2: GroupedLinear.Config
        token_dispatcher: LocalTokenDispatcher.Config
        activation_fn: BinaryActivationFn.Config = field(default_factory=SwiGLU.Config)
        output_postprocess: Module.Config | None = None

        def __post_init__(self) -> None:
            if self.w13.group_size != self.w2.group_size:
                raise ValueError("w13 and w2 must contain the same number of experts")
            if self.token_dispatcher.num_experts != self.w13.group_size:
                raise ValueError(
                    "token dispatcher and grouped linears must contain the same "
                    "number of experts"
                )
            if self.w13.in_features != self.w2.out_features:
                raise ValueError("w13 input and w2 output dimensions must match")
            if self.w13.num_linears != 2:
                raise ValueError("w13 output must contain gate and up projections")
            if self.w13.out_features != self.w2.in_features:
                raise ValueError("w13 output and w2 input dimensions must match")
            if self.w2.num_linears != 1:
                raise ValueError("w2 must contain one down projection")

    def __init__(self, config: Config):
        super().__init__()
        self.w13 = config.w13.build()
        self.w2 = config.w2.build()
        self.activation_fn = config.activation_fn.build()
        self.output_postprocess = (
            config.output_postprocess.build()
            if config.output_postprocess is not None
            else None
        )
        self.token_dispatcher = config.token_dispatcher.build()

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        del buffer_device
        self.token_dispatcher.init_buffer()

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch tokens to experts, compute, and combine each token's routes.

        When parallelized, ``local_spmd`` (from ``sharding_config``) establishes
        the local SPMD types for the forward body.

        ``padding_mask_T`` is unused: padding rows are dispatched and computed
        like real tokens, and the router already leaves them out of the
        load-balancing statistics.
        """
        # TODO(acisseJZhong): skip padding rows' dispatch, expert compute and
        # combine in the stock token dispatchers too, as Dist-MoE does.
        del padding_mask_T
        (
            routed_input_RD,
            num_global_tokens_per_local_expert_e,
            metadata,
        ) = self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
        )
        offsets_E = torch.cumsum(
            num_global_tokens_per_local_expert_e,
            dim=0,
            dtype=torch.int32,
        )

        with maybe_set_sparse_mesh():
            # w13 and w2 declare their own remat regions (<fqn>.grouped_mm).
            # The bf16 cast reads the dispatched tokens with bare ops.
            remat.recompute_needs_tensor(routed_input_RD)
            gate_up_R2F = self.w13(routed_input_RD.bfloat16(), offsets_E)
            remat.recompute_needs_tensor(gate_up_R2F)
            hidden_RF = self.activation_fn(gate_up_R2F, offsets=offsets_E)
            if (
                isinstance(metadata, EPDispatchMetadata)
                and self.output_postprocess is None
            ):
                routed_output_RD = self.w2(
                    hidden_RF, offsets_E, scores_R=metadata.scores_R
                )
            else:
                routed_output_RD = self.w2(hidden_RF, offsets_E)
            # A real dtype cast and the output postprocess read the w2 output with
            # bare ops, so pin it only then. In the common bf16 case without a
            # postprocess, type_as is a no-op and the w2 output goes straight to
            # the combine region, so an unconditional pin would keep it alive
            # even when w2 and the combine are both saved.
            if (
                routed_output_RD.dtype != routed_input_RD.dtype
                or self.output_postprocess is not None
            ):
                remat.recompute_needs_tensor(routed_output_RD)
            routed_output_RD = routed_output_RD.type_as(routed_input_RD)
            if self.output_postprocess is not None:
                # Non-blocking HybridEP leaves rows past offsets_E[-1] unwritten.
                # DeepEP needs no mask: training uses its compact layout, which
                # has no such rows, and its expand layout runs only without grad.
                if (
                    isinstance(self.token_dispatcher, HybridEPTokenDispatcher)
                    and self.token_dispatcher.non_blocking_capacity_factor is not None
                ):
                    routed_output_RD = _masked_output_postprocess(
                        self.output_postprocess, routed_output_RD, offsets_E
                    )
                else:
                    routed_output_RD = self.output_postprocess(routed_output_RD)
                if isinstance(metadata, EPDispatchMetadata):
                    # A nonlinear postprocess must run before score multiplication.
                    remat.recompute_needs_tensor(routed_output_RD, metadata.scores_R)
                    routed_output_RD = scale_rows_by_scores(
                        routed_output_RD, metadata.scores_R
                    )
        out_TD = self.token_dispatcher.combine(
            routed_output_RD,
            metadata,
            x_TD,
        )
        return out_TD


@local_compile("router", is_batch_invariant=False, is_bitwise=False)
def _routing_decision(
    router: TokenChoiceTopKRouter,
    gate_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    padding_mask_T: torch.Tensor | None,
    router_kwargs: dict[str, object],
) -> torch.Tensor:
    """Select each token's experts from the gate output.

    The caller retains this region under activation checkpointing, so replay
    reuses the selection. Selection has no gradient, so it scores the gate
    output detached.

    Args:
        router: The router whose score function and selection to use.
        gate_TE: Gate projection output ``(T, E)``.
        expert_bias_E: Optional load-balancing bias ``(E,)``.
        padding_mask_T: Optional boolean ``(T,)`` mask, true for padding.
        router_kwargs: Extra selection arguments, such as DeepSeek V4's token IDs.

    Returns:
        Expert IDs ``(T, K)``.
    """
    scores_TE = router.score_func(gate_TE.detach())
    return router._select_experts(
        scores_TE, expert_bias_E, padding_mask_T=padding_mask_T, **router_kwargs
    )


@local_compile("router", is_batch_invariant=False, is_bitwise=False)
def _routing_weights(
    router: TokenChoiceTopKRouter,
    gate_TE: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    tokens_per_expert_E: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Weight the selected experts, build the routing maps, and count tokens.

    Checkpoint replay recomputes this region from the gate output and the
    retained expert IDs; the caller passes no count buffer then.

    Args:
        router: The router whose score function and normalization to use.
        gate_TE: Gate projection output ``(T, E)``.
        topk_expert_ids_TK: Expert IDs ``(T, K)`` from ``_routing_decision``.
        padding_mask_T: Optional boolean ``(T,)`` mask, true for padding.
        tokens_per_expert_E: Buffer that accumulates the non-padding token
            counts per expert, or None to skip counting.

    Returns:
        Routing weights ``(T, K)``, the one-hot routing map ``(T, E)``, the
        routing map without padding rows ``(T, E)`` for the load-balancing
        statistics (None in eval, where nothing reads it), and the scores ``(T, E)``.
    """
    scores_TE = router.score_func(gate_TE)
    # The expert bias is only used for routing. The gating value is
    # still derived from the original scores.
    topk_scores_TK = scores_TE.gather(dim=-1, index=topk_expert_ids_TK)
    if router.route_norm:
        denominator_T1 = (
            topk_scores_TK.sum(dim=-1, keepdim=True) + router.route_norm_epsilon
        )
        topk_scores_TK = topk_scores_TK / denominator_T1
    topk_scores_TK = topk_scores_TK * router.route_scale

    # Under TP/SP the router outputs are sharded on the token dimension;
    # scatter_ writes along the replicated expert dimension and therefore
    # needs no redistribution.
    routing_map_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
        -1, topk_expert_ids_TK, True
    )
    masked_routing_map_TE = None
    if router.training:
        masked_routing_map_TE = (
            routing_map_TE
            if padding_mask_T is None
            else routing_map_TE & ~padding_mask_T.unsqueeze(-1)
        )
    if tokens_per_expert_E is not None:
        assert masked_routing_map_TE is not None, "tokens are counted in training"
        with torch.no_grad():
            tokens_per_expert_E.add_(masked_routing_map_TE.sum(dim=0))
    return topk_scores_TK, routing_map_TE, masked_routing_map_TE, scores_TE


class TokenChoiceTopKRouter(Module):
    """This class implements token-choice routing. In token-choice top-K routing, each token is
    routed to top K experts based on the router scores.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int
        gate: HiMidLoLinear.Config
        score_func: UnaryActivationFn.Config
        top_k: int = 1
        route_norm: bool = False
        route_norm_epsilon: float = 1e-20
        route_scale: float = 1.0
        aux_loss: AuxLoss.Config | None = None
        freeze_gate: bool = False
        """Keep ``gate.weight`` (and ``gate.bias``, if any) at their loaded values: no gradient,
        no optimizer state. The gate's input still gets gradients."""

    def __init__(self, config: Config):
        super().__init__()
        self.gate = config.gate.build()
        if config.freeze_gate:
            self.gate.requires_grad_(False)
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.score_func = config.score_func.build()
        self.route_norm = config.route_norm
        self.route_norm_epsilon = config.route_norm_epsilon
        self.route_scale = config.route_scale
        self.aux_loss = config.aux_loss.build() if config.aux_loss is not None else None
        # tokens_per_expert_E will be used to track expert usage and to update the expert bias for load balancing
        self.register_buffer(
            "tokens_per_expert_E",
            torch.zeros(config.num_experts, dtype=torch.float32),
            persistent=False,
        )

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # After ``to_empty()``, the existing buffer records the target device.
            buffer_device = self.tokens_per_expert_E.device
        self.tokens_per_expert_E = torch.zeros(
            self.num_experts,
            dtype=torch.float32,
            device=buffer_device,
        )

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        scores_for_choice_TE = (
            scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
        )
        return torch.topk(
            scores_for_choice_TE, k=self.top_k, dim=-1, sorted=False
        ).indices

    def forward(
        self,
        x_TD: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x_TD: Input ``(T, D)``.
            expert_bias_E: Optional load-balancing bias ``(E,)``.
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.

        Returns:
            topk_scores_TK: Routing scores ``(T, K)``.
            topk_expert_ids_TK: Expert indices ``(T, K)``.
            routing_map_TE: One-hot boolean routing map ``(T, E)``.
        """
        # HiMidLoLinear returns FP32, so configured scoring runs in FP32.
        gate_TE = self.gate(x_TD)
        # Both routing regions read the router gate projection output.
        remat.recompute_needs_tensor(gate_TE)

        if padding_mask_T is not None:
            if padding_mask_T.dtype != torch.bool:
                raise ValueError(
                    "padding_mask_T must have dtype bool, "
                    f"got {padding_mask_T.dtype}."
                )
            if padding_mask_T.shape != gate_TE.shape[:-1]:
                raise ValueError(
                    "padding_mask_T must have shape matching the routing-map "
                    f"token axis, got {tuple(padding_mask_T.shape)} for gate "
                    f"output {tuple(gate_TE.shape)}."
                )

        topk_expert_ids_TK = remat.region(
            _routing_decision,
            "routing_decision",
            recompute=False,
        )(self, gate_TE, expert_bias_E, padding_mask_T, router_kwargs)
        remat.recompute_needs_tensor(topk_expert_ids_TK)
        (
            topk_scores_TK,
            routing_map_TE,
            masked_routing_map_TE,
            scores_TE,
        ) = _routing_weights(
            self,
            gate_TE,
            topk_expert_ids_TK,
            padding_mask_T,
            (
                self.tokens_per_expert_E
                if self.training and not remat.is_recomputing()
                else None
            ),
        )
        # The auxiliary-loss gradient is injected into topk_scores_TK on
        # backward; see ``AuxLoss.inject``.
        if self.training and self.aux_loss is not None:
            if aux_loss_denominator is None:
                raise ValueError("An auxiliary-loss denominator is required.")
            topk_scores_TK = self.aux_loss(
                scores_TE,
                masked_routing_map_TE,
                carrier=topk_scores_TK,
                padding_mask_T=padding_mask_T,
                denominator=aux_loss_denominator,
            )
        return (
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
        )


class RoundRobinTokenChoiceTopKRouter(TokenChoiceTopKRouter):
    """Route token-expert assignments round-robin with exact balance."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        pass

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        del expert_bias_E, router_kwargs
        num_tokens = scores_TE.shape[0]
        return (
            torch.arange(
                num_tokens * self.top_k,
                device=scores_TE.device,
                dtype=torch.int64,
            ).reshape(num_tokens, self.top_k)
            % self.num_experts
        )


class QuantileBalancedTopKRouter(TokenChoiceTopKRouter):
    """Top-k router that uses a biased Top-(k+1) cutoff during training."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        num_bins: int

    def __init__(self, config: Config):
        super().__init__(config)
        if not isinstance(self.score_func, Sigmoid):
            raise ValueError("Quantile balancing requires sigmoid router scores.")
        self.quantile_balancer = QuantileBalancer.Config(
            num_experts=self.num_experts,
            top_k=self.top_k,
            num_bins=config.num_bins,
        ).build()

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        padding_mask_T: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        if expert_bias_E is None:
            raise ValueError("Quantile balancing requires an expert bias.")
        biased_scores_TE = scores_TE + expert_bias_E
        topk_plus_one_scores, topk_plus_one_expert_ids = torch.topk(
            biased_scores_TE,
            k=self.top_k + 1,
            dim=-1,
            sorted=True,
        )
        if self.training and not remat.is_recomputing():
            self.quantile_balancer.observe(
                scores_TE,
                topk_plus_one_scores[:, self.top_k :],
                expert_bias_E,
                padding_mask_T,
            )
        return topk_plus_one_expert_ids[:, : self.top_k].contiguous()


class QuantileBalancer(Module):
    """Accumulate and recover histogram-based quantile bias updates.

    For scores bounded between zero and one, required expert biases lie between
    the current minimum bias minus one and maximum bias plus one. Each training
    micro-batch is accumulated into uniform bins over that interval.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int
        top_k: int
        num_bins: int

    def __init__(self, config: Config):
        super().__init__()
        if not 0 < config.top_k < config.num_experts:
            raise ValueError("top_k must be between zero and num_experts.")
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.num_bins = config.num_bins
        self.register_buffer(
            "required_bias_histogram_EB",
            torch.zeros(config.num_experts, config.num_bins, dtype=torch.int32),
            persistent=False,
        )

    def observe(
        self,
        scores_TE: torch.Tensor,
        cutoff_T1: torch.Tensor,
        expert_bias_E: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
    ) -> None:
        """Accumulate required-bias histograms for one local micro-batch."""
        if not self.training:
            return

        with spmd.no_typecheck(), torch.no_grad():
            lower_bound = expert_bias_E.min() - 1.0
            bin_width = (
                expert_bias_E.max() - expert_bias_E.min() + 2.0
            ) / self.num_bins
            required_bias_TE = cutoff_T1 - scores_TE
            bin_indices_TE = torch.floor(
                (required_bias_TE - lower_bound) / bin_width
            ).to(torch.int64)
            bin_indices_ET = bin_indices_TE.clamp_(0, self.num_bins - 1).transpose(0, 1)
            histogram_updates_ET = torch.ones_like(
                bin_indices_ET,
                dtype=self.required_bias_histogram_EB.dtype,
            )
            if padding_mask_T is not None:
                histogram_updates_ET = histogram_updates_ET * (
                    ~padding_mask_T
                ).unsqueeze(0)
            self.required_bias_histogram_EB.scatter_add_(
                1,
                bin_indices_ET,
                histogram_updates_ET,
            )

    def estimate_expert_bias(
        self,
        histogram_EB: torch.Tensor,
        expert_bias_E: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate the next mean-centered expert bias from the histogram."""
        counts_E = histogram_EB.sum(dim=-1, dtype=torch.int64)
        target_count_E = counts_E.float() * (self.top_k / self.num_experts)
        cumulative_counts_EB = histogram_EB.cumsum(dim=-1, dtype=torch.int64)
        target_rank_E = target_count_E.ceil().to(torch.int64)
        target_bin_E = (cumulative_counts_EB < target_rank_E.unsqueeze(-1)).sum(dim=-1)

        target_bin_E1 = target_bin_E.unsqueeze(-1)
        counts_in_bin_E = histogram_EB.gather(-1, target_bin_E1).squeeze(-1)
        counts_before_E = (
            cumulative_counts_EB.gather(-1, target_bin_E1).squeeze(-1) - counts_in_bin_E
        )
        fraction_E = (
            target_count_E - counts_before_E.float()
        ) / counts_in_bin_E.float()

        bin_width = (expert_bias_E.max() - expert_bias_E.min() + 2.0) / self.num_bins
        quantile_position_E = target_bin_E.float() + fraction_E
        return (quantile_position_E - quantile_position_E.mean()) * bin_width

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.required_bias_histogram_EB.device
        with torch.device(buffer_device):
            self.required_bias_histogram_EB = torch.zeros(
                self.num_experts,
                self.num_bins,
                dtype=torch.int32,
            )


@local_compile("moe_aux_loss", is_batch_invariant=False, is_bitwise=False)
def _microbatch_load_balance_local_stats(
    scores_TE: torch.Tensor,
    routing_map_TE: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    top_k: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local counts and score sums without a compiled ``[T, E]`` temporary.

    ``top_k`` None counts ``routing_map_TE`` and normalizes scores with
    ``F.normalize`` (clamped ``1e-12`` denominator). An int counts each token's
    ``top_k`` largest scores instead and normalizes by ``sum + 1e-20``, as the
    MLPerf reference does. The reference ranks the normalized scores; dividing
    a row by its positive sum keeps their order, so ranking the raw scores
    selects the same experts, except that it does not let normalization
    rounding (which differs between eager and compiled code) break a near-tie.
    """
    if top_k is None:
        probs_TE = F.normalize(scores_TE, p=1, dim=-1)
    else:
        probs_TE = scores_TE / (scores_TE.sum(dim=-1, keepdim=True) + 1e-20)
        topk_ids_TK = scores_TE.topk(top_k, dim=-1, sorted=False).indices
        routing_map_TE = torch.zeros_like(routing_map_TE).scatter_(
            -1, topk_ids_TK, True
        )
    if padding_mask_T is not None:
        valid_T1 = ~padding_mask_T.unsqueeze(-1)
        probs_TE = probs_TE * valid_T1
        if top_k is not None:
            # The router already masks its own dispatch map.
            routing_map_TE = routing_map_TE & valid_T1
    counts_E = routing_map_TE.to(scores_TE.dtype).sum(dim=0)
    return counts_E, probs_TE.sum(dim=0)


class MicrobatchWiseLoadBalanceLoss(AuxLoss):
    """Per-forward MoE load-balance gradient (DeepSeek-V3 Sec 2.1.2 Eqs 17-20).

    The balancing unit is one forward's folded token stream (a DP-local
    microbatch).  Global (corpus-level) balance is left to the
    auxiliary-loss-free bias path (``expert_bias_E``); this loss only
    discourages extreme load imbalance within individual forwards (samples),
    per the DeepSeek-V3 design (Sec 2.1.2, "Complementary Sequence-Wise
    Auxiliary Loss").

    With ``E`` experts, top-``K`` selection and ``T`` valid tokens per forward:

    Eq. 18: ``f_i = (E / (K T)) * sum_t 1[token t routes to expert i]``
    Eq. 19: ``p_i = (1 / T) * sum_t s'_t,i``,
            where ``s'_t,i = s_t,i / sum_j s_t,j`` is the per-token
            normalized score.
    Eq. 17: ``L_bal = sum_i f_i * p_i``

    The returned value is ``T * L_bal`` (token-mode): Eqs 17-20 define a
    per-token-normalized value, while ``AuxLoss`` scales every auxiliary
    loss by the reciprocal of the step's global routing-token count, so the
    sum-type form keeps the injected weight at ``coeff * L_bal``.

    The counts (Eq. 18) and normalized-score sums (Eq. 19) are sums over the
    folded token dim, hence Partial over the mesh axes that shard it (CP
    always, plus TP under EP).  They are all-reduced to Invariant before
    the formula, so every rank computes the same per-forward loss.  The
    one-hot counts are non-differentiable: the gradient reaches the router
    only through the normalized-score sums and the top-k score carrier.
    ``T`` is the forward's token count: the code evaluates Eq. 18 in the
    T-free form ``f_i = E * counts_i / sum_j counts_j``, which equals
    ``(E / (K T)) * counts_i`` because each token contributes K entries, so
    ``sum_j counts_j = K T``.  That needs no shape or mesh-degree assumption
    and follows any masking the router applies to the routing map.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        count_unbiased_top_k: bool = False
        """Count each valid token's top-K scores, K being the router's top-k,
        instead of the router's dispatch map. These are the unbiased
        affinities of Eq. 18: no expert bias and no group limit, so the
        objective does not depend on how tokens are dispatched (forced or
        balanced routing included). NVIDIA's MLPerf DeepSeek-V3 reference
        counts this way. It also normalizes the scores by ``sum + 1e-20``, as
        the reference does, instead of the default ``F.normalize`` (clamped
        ``1e-12`` denominator); the two differ only for rows summing below
        ``1e-12``."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.count_unbiased_top_k = config.count_unbiased_top_k

    def forward(
        self,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        carrier: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the per-forward balance loss and inject its gradient.

        Args:
            scores_TE: Router scores ``(T, E)`` for the forward's tokens.
            routing_map_TE: One-hot routing map ``(T, E)`` for the same tokens,
                as counted by the router.
            carrier: Tensor whose backward path carries the injected
                gradient (the router's top-k scores).
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.

        Returns:
            ``carrier`` unchanged (identity forward).
        """
        # Mark DP local for the counts arithmetic: each DP rank owns an
        # independent token stream, so DP must not be reduced; only the
        # global axes that shard the stream (CP, TP under EP) are.
        with spmd_local_context("dp"):
            E = scores_TE.size(-1)
            # Eq. 18: per-expert routing frequency counts_i over the forward's
            # tokens, then f_i = E * counts_i / sum_j counts_j (so
            # sum_i f_i = E).  The latter is the (E / (K T)) form with
            # T = sum_j counts_j / K, so it needs no token count, shape or mesh
            # degree and follows any masking the router applies to the map.
            # The map is cast to float before the reduction: casting a Partial
            # tensor is non-linear and rejected by spmd_types.
            local_counts_E, local_prob_sums_E = _microbatch_load_balance_local_stats(
                scores_TE,
                routing_map_TE,
                padding_mask_T,
                carrier.shape[-1] if self.count_unbiased_top_k else None,
            )
            counts_E = self._reduce_token_partials(local_counts_E)
            f_E = F.normalize(counts_E, p=1, dim=0) * E

            # Eq. 19: p_i = (1/T) sum_t s'_t,i, the per-token L1-normalized
            # scores.  F.normalize's eps clamp only guards an all-zero score
            # row: the scores are non-negative, so the norm is a plain sum.
            p_E = self._reduce_token_partials(local_prob_sums_E)

            # Eq. 17: L_bal = sum_i f_i * p_i
            loss = (f_E * p_E).sum()
            return self.inject(loss, carrier=carrier, denominator=denominator)


class BatchWiseLoadBalanceLoss(AuxLoss):
    """Rolling batch-wise MoE load-balance gradient.

    On forward ``m``, routing frequencies use cumulative expert counts from
    forwards ``[0, m]`` in the current optimizer step. Normalized-score sums
    remain local to forward ``m``. Expert counts are global across DP and every
    axis that shards tokens; normalized-score sums are reduced only across
    token shards within one DP coordinate because DP gradient reduction combines
    their additive contributions.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        num_experts: int
        """Number of routed experts; sizes the rolling expert-count buffer."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_experts = config.num_experts
        self.register_buffer(
            "_cumulative_expert_counts_E",
            torch.zeros(self.num_experts, dtype=torch.float32),
            persistent=False,
        )

    def _reset_accumulators(self) -> None:
        super()._reset_accumulators()
        self._cumulative_expert_counts_E.zero_()

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        super()._init_self_buffers(buffer_device=buffer_device)
        if buffer_device is None:
            buffer_device = self._cumulative_expert_counts_E.device
        self._cumulative_expert_counts_E = torch.zeros(
            self.num_experts, dtype=torch.float32, device=buffer_device
        )

    def _accumulate_expert_counts(self, counts_E: torch.Tensor) -> torch.Tensor:
        """Add this forward's global expert counts and return the rolling sum."""
        # Counts define the non-differentiable global routing frequency, so
        # every DP coordinate must use the same value.
        global_counts_E = self._reduce_token_partials(counts_E, include_dp_axis=True)
        # The buffer is allocated at build time without an SPMD type; update it
        # outside the checker and type the snapshot like the counts it sums.
        with torch.no_grad(), spmd.no_typecheck():
            self._cumulative_expert_counts_E.add_(global_counts_E)
            cumulative_counts_E = self._cumulative_expert_counts_E.clone().to(
                global_counts_E.dtype
            )
        spmd.assert_type_like(cumulative_counts_E, global_counts_E)
        return cumulative_counts_E

    def forward(
        self,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        carrier: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Compute batch-wise balance and inject its router gradient."""
        E = scores_TE.size(-1)
        # Cast before summing: casting a Partial tensor is non-linear and
        # rejected by spmd_types.
        counts_E = routing_map_TE.to(scores_TE.dtype).sum(dim=0)

        # The rolling-count update is a forward side effect, and the snapshot
        # must match the original forward even if later microbatches' forwards
        # run before this one's checkpoint replay (pipeline schedules). A
        # retained torch_remat region skips the update, the count all-reduce,
        # and the snapshot read during recompute and reuses the
        # original snapshot.
        cumulative_counts_E = remat.region(
            self._accumulate_expert_counts,
            self.remat_region_name("expert_counts"),
            recompute=False,
        )(counts_E)
        remat.recompute_needs_tensor(cumulative_counts_E)
        f_E = F.normalize(cumulative_counts_E, p=1, dim=0) * E
        if spmd_mesh_size("dp") > 1:
            # f_E is identical on every DP coordinate after the count
            # all-reduce, but it weights a DP-local score contribution below.
            # Reinterpret it as Replicate so the type system permits I * V.
            # Counts are non-differentiable, so the conversion's backward
            # reduction cannot affect router gradients.
            f_E = spmd.convert(f_E, "dp", src=spmd.I, dst=spmd.R)

        # CP and TP-under-EP partition one DP coordinate's token stream. DP
        # remains local here because parameter-gradient reduction combines
        # these additive score-sum contributions across DP coordinates.
        with spmd_local_context("dp"):
            prob_sums_E = self._norm_sum_scores_over_tokens(scores_TE, padding_mask_T)
            prob_sums_E = self._reduce_token_partials(prob_sums_E)
            loss = (f_E * prob_sums_E).sum()
            return self.inject(loss, carrier=carrier, denominator=denominator)


class MoE(FeedForward):
    """Mixture of Experts layer.

    The forward pass proceeds as:
    1. Router computes expert assignments.
    2. RoutedExperts.forward() enters a local SPMD region, then handles:
       a. dispatch (TokenDispatcher) — reorder tokens by expert assignment.
          With EP, also performs all-to-all communication to send tokens
          to expert-owning ranks.
       b. expert computation (W13, activation, and W2 on local tensors)
       c. combine (TokenDispatcher) — reverse the dispatch reordering.
          - LocalTokenDispatcher (no EP): score-weighted gather-sum only.
          - AllToAll: all-to-all communication, then the same gather-sum.
          - DeepEP: combine_tokens followed by backend synchronization.
          - HybridEP: synchronous combine_tokens.
    3. Shared experts compute their output.
    4. Routed and shared expert outputs are summed.

    In eager mode on an accelerator, step 3 runs on a side stream that waits
    only for step 1, so it overlaps step 2 on the caller stream, which waits
    for it before step 4. See ``_forward_shared_experts``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        num_experts: int = 8
        routed_experts: RoutedExperts.Config
        router: TokenChoiceTopKRouter.Config
        load_balance_coeff: float | None = 1e-3
        freeze_expert_bias: bool = False
        """Route with ``expert_bias_E`` but never update it: no balancing hook is registered.
        ``load_balance_coeff=None`` instead removes the bias from routing."""
        shared_experts: DenseFeedForward.Config | None = None

        def __post_init__(self) -> None:
            expert_counts = {
                "moe": self.num_experts,
                "router": self.router.num_experts,
                "routed_experts": self.routed_experts.w13.group_size,
            }
            if len(set(expert_counts.values())) != 1:
                raise ValueError(
                    "MoE expert counts must match: "
                    + ", ".join(
                        f"{owner}={count}" for owner, count in expert_counts.items()
                    )
                )

    def __init__(self, config: Config):
        super().__init__()

        self.num_experts = config.num_experts
        self.routed_experts = config.routed_experts.build()
        self.router = config.router.build()
        self.shared_experts = (
            config.shared_experts.build() if config.shared_experts is not None else None
        )

        # define fields for auxiliary-loss-free load balancing (https://arxiv.org/abs/2408.15664)
        # NOTE: router.tokens_per_expert_E is accumulated in the router forward pass.
        #       expert_bias_E is updated outside the model in an optimizer step pre hook
        #       to work with gradient accumulation.
        self.load_balance_coeff = config.load_balance_coeff
        self.freeze_expert_bias = config.freeze_expert_bias
        if self.load_balance_coeff is not None:
            assert self.load_balance_coeff > 0.0
            self.register_buffer(
                "expert_bias_E",
                torch.zeros(self.num_experts, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.expert_bias_E = None

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        """
        Args:
            x_TD: Input ``(T, D)``.
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.

        Returns:
            Output ``(T, D)``.

        The MoE wrapper owns the TP transitions shared across its router,
        routed-expert, and shared-expert branches. Routed expert computation
        runs in a local SPMD region. When EP internally sequence-shards tokens
        across TP, the caller must provide a TP-divisible token count.
        """
        x_TD = self._join_shared_experts_stream_in_backward(x_TD)
        (
            routed_x_TD,
            routed_padding_mask_T,
        ) = self._maybe_shard_routed_branch_inputs_across_tp(x_TD, padding_mask_T)

        # topk scores and expert IDs have shape (T, K); the routing map (T, E)
        # marks the experts each token is routed to (built inside the router).
        (topk_scores_TK, topk_expert_ids_TK, routing_map_TE,) = self.router(
            routed_x_TD,
            self.expert_bias_E,
            padding_mask_T=routed_padding_mask_T,
            aux_loss_denominator=aux_loss_denominator,
            **router_kwargs,
        )

        shared_experts_start = self._record_shared_experts_start(x_TD)
        out_TD = self.routed_experts(
            routed_x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
            padding_mask_T=routed_padding_mask_T,
        )
        return self._add_shared_experts_and_reduce_across_tp(
            out_TD, x_TD, shared_experts_start=shared_experts_start
        )

    def _uses_shared_experts_stream(self, x_TD: torch.Tensor) -> bool:
        """Whether the shared experts run on a side stream: not without shared
        experts, without an accelerator, or under tracing (torch.compile or
        GraphTrainer's make_fx), where stream assignment belongs to the compiler.
        """
        accelerator = torch.accelerator.current_accelerator()
        # TODO: torch.compiler._is_non_strict_tracing is private; switch to a
        # public check for make_fx tracing once PyTorch provides one.
        return not (
            self.shared_experts is None
            or accelerator is None
            or x_TD.device.type != accelerator.type
            or torch.compiler.is_compiling()
            or torch.compiler._is_non_strict_tracing()
        )

    def _join_shared_experts_stream_in_backward(
        self, x_TD: torch.Tensor
    ) -> torch.Tensor:
        """Apply ``_JoinSideStreamInBackward`` to the MoE input when the shared
        experts use the side stream. Call it before both branches."""
        if not self._uses_shared_experts_stream(x_TD):
            return x_TD
        return _JoinSideStreamInBackward.apply(
            x_TD, _shared_experts_stream(x_TD.device)
        )

    def _record_shared_experts_start(self, x_TD: torch.Tensor) -> torch.Event | None:
        """Mark on the caller stream where the shared experts may start.

        Call this after the router, immediately before the routed experts, so
        the shared experts run beside routing metadata, dispatch, and the
        expert computation instead of competing with the router.

        Returns:
            An event on the caller stream, or ``None`` when the shared experts
            run on the caller stream (see ``_uses_shared_experts_stream``).
        """
        if not self._uses_shared_experts_stream(x_TD):
            return None
        return torch.accelerator.current_stream(x_TD.device).record_event()

    def _forward_shared_experts(
        self, x_TD: torch.Tensor, start: torch.Event | None
    ) -> torch.Tensor:
        """Run the shared experts on a side stream from ``start``, or on the
        caller stream when ``start`` is ``None``.

        The call is enqueued after the routed branch, so autograd records the
        same graph in the same order as running both branches on one stream,
        and outputs and gradients match it bitwise. Backward runs each node on
        its forward stream: the shared nodes, recorded last, run first on the
        side stream, beside the routed backward, and
        ``_JoinSideStreamInBackward`` (applied to the MoE input) joins them
        back after both branches, once their parameter gradients accumulate. Activation remat
        needs no special handling: torch_remat starts replay at the block's
        output boundary, whose backward node runs on the caller stream, and the
        replay repeats this fork and join, so every recomputed tensor is ready
        before any shared or routed backward node reads it.

        Args:
            x_TD: The MoE input.
            start: Event from ``_record_shared_experts_start``.
        """
        assert self.shared_experts is not None
        if start is None:
            return self.shared_experts(x_TD)
        # A forward override that skips the join would let a caller-stream
        # reader see partial shared-expert gradients. Without grad mode no
        # backward runs, and the join's view has no grad_fn.
        # TODO: _backward_cls is private; replace it with a public way to
        # identify a custom Function's backward node.
        assert (
            not torch.is_grad_enabled()
            or not x_TD.requires_grad
            or isinstance(x_TD.grad_fn, _JoinSideStreamInBackward._backward_cls)
        ), "apply _join_shared_experts_stream_in_backward to the MoE input first"
        caller = torch.accelerator.current_stream(x_TD.device)
        side = _shared_experts_stream(x_TD.device)
        side.wait_event(start)
        with side:
            shared_TD = self.shared_experts(x_TD)
        caller.wait_stream(side)
        # Freed memory returns to its allocating stream's pool. Keep x_TD from
        # reuse until side-stream work (including backward) enqueued before its
        # free completes, and shared_TD until caller-stream work reading it does.
        # record_stream only tags allocator ownership, so it has no SPMD type.
        with spmd.no_typecheck():
            x_TD.record_stream(side)
            if not remat.is_recomputing():
                # On replay shared_TD only feeds the skipped (always saved) shared
                # add, and it is a placeholder when the shared w2 output is saved.
                shared_TD.record_stream(caller)
        return shared_TD

    def _add_shared_experts_and_reduce_across_tp(
        self,
        routed_out_TD: torch.Tensor,
        x_TD: torch.Tensor,
        *,
        shared_experts_start: torch.Event | None,
    ) -> torch.Tensor:
        """Add the shared experts' output of ``x_TD`` to the routed output and
        materialize the MoE output across TP.

        Args:
            routed_out_TD: The routed branch's output, of the routed tokens.
            x_TD: The MoE input.
            shared_experts_start: Event from ``_record_shared_experts_start``.
        """
        if self.shared_experts is not None and is_in_batch_invariant_mode():
            # Adding a token's routed output to its TP rank's shared-expert partial
            # sum (below) makes the reduced sum depend on which rank owns the token,
            # which moves with the token count. Reduce the routed output (exact: the
            # other ranks add zeros) and the shared partials separately, then add:
            # one more all-reduce with EP over TP.
            routed_out_TD = self._maybe_all_reduce_moe_output_across_tp(
                self._maybe_zero_fill_routed_output_to_tp_partial(routed_out_TD),
                region_name="tp_routed_reduction",
            )
            shared_TD = self._maybe_all_reduce_moe_output_across_tp(
                self._forward_shared_experts(x_TD, shared_experts_start)
            )
            return remat.region(
                torch.add, self.remat_region_name("shared_add"), recompute=False
            )(routed_out_TD, shared_TD)
        out_TD = self._maybe_zero_fill_routed_output_to_tp_partial(routed_out_TD)
        if self.shared_experts is not None:
            shared_TD = self._forward_shared_experts(x_TD, shared_experts_start)
            # Trailing add, always saved: it saves nothing for backward, so replay skips
            # it and its inputs need no persisting, matching checkpoint early stop.
            out_TD = remat.region(
                torch.add, self.remat_region_name("shared_add"), recompute=False
            )(out_TD, shared_TD)
        return self._maybe_all_reduce_moe_output_across_tp(out_TD)

    def _maybe_shard_routed_branch_inputs_across_tp(
        self,
        x_TD: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prepare the router and routed-expert inputs for TP token sharding.

        With EP, the routed branch consumes ``Shard(0)`` tokens across TP. Dense
        SP already provides that layout for ``x_TD``; otherwise this boundary
        explicitly shards it. The padding mask enters the MoE replicated in
        either case and is explicitly sharded here to follow the routed tokens.
        """
        if spmd_sparse_mesh() is None:
            assert (
                spmd_mesh_group(MeshAxisName.TP) is None
            ), "MoE requires expert parallelism when tensor parallelism is enabled on dense modules"
            return x_TD, padding_mask_T

        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return x_TD, padding_mask_T

        if not spmd_dense_sp_enabled():
            x_TD = spmd.redistribute(
                x_TD,
                tp_group,
                src=spmd.I,
                dst=spmd.S(0),
                backward_options={"op_dtype": x_TD.dtype},
            )
        # The padding mask is replicated even when SP has already sharded x_TD.
        if padding_mask_T is not None:
            padding_mask_T = spmd.redistribute(
                padding_mask_T,
                tp_group,
                src=spmd.R,
                dst=spmd.S(0),
                backward_options={"op_dtype": padding_mask_T.dtype},
            )
        return x_TD, padding_mask_T

    def _maybe_zero_fill_routed_output_to_tp_partial(
        self, routed_output_TD: torch.Tensor
    ) -> torch.Tensor:
        """Convert the routed token shard to a TP partial without communication.

        With EP enabled and dense SP disabled, each TP rank computes only its
        ``Shard(0)`` of routed tokens, while the shared expert produces a
        ``Partial`` contribution over all tokens. Zero-filling positions owned
        by other TP ranks converts the routed output to the same ``Partial``
        representation. The two branches can then be added locally and kept
        partial until one final all-reduce materializes the complete MoE output.
        """
        if spmd_sparse_mesh() is None or spmd_dense_sp_enabled():
            return routed_output_TD

        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return routed_output_TD
        # The zero-fill reads the routed output with bare ops.
        remat.recompute_needs_tensor(routed_output_TD)
        return spmd.redistribute(
            routed_output_TD,
            tp_group,
            src=spmd.S(0),
            dst=spmd.P,
            backward_options={"op_dtype": routed_output_TD.dtype},
        )

    def _maybe_all_reduce_moe_output_across_tp(
        self, out_TD: torch.Tensor, *, region_name: str = "tp_output_reduction"
    ) -> torch.Tensor:
        """Reduce a TP-partial MoE output when dense SP is disabled.

        Args:
            region_name: The reduction's remat region.
        """
        if spmd_dense_sp_enabled():
            return out_TD
        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return out_TD
        # This reduction needs a standalone region: routed token combine and
        # shared/routed branch addition separate it from either w2 computation.
        out_TD = remat.region(
            spmd.redistribute,
            self.remat_region_name(region_name),
            recompute=self.remat_should_recompute(region_name),
        )(
            out_TD,
            tp_group,
            src=spmd.P,
            dst=spmd.I,
            backward_options={"op_dtype": out_TD.dtype},
        )
        return out_TD

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # After ``to_empty()``, the existing buffer records the target device.
            # Reinitialize MoE buffers there when no explicit buffer device is passed.
            buffer_device = self.router.tokens_per_expert_E.device

        with torch.device(buffer_device):
            if self.load_balance_coeff is not None:
                self.expert_bias_E = torch.zeros(
                    self.router.num_experts,
                    dtype=torch.float32,
                )


class _MoERouterLike(Protocol):
    tokens_per_expert_E: torch.Tensor  # noqa: N815


class _MoELike(Protocol):
    load_balance_coeff: float | None
    freeze_expert_bias: bool
    expert_bias_E: torch.Tensor  # noqa: N815
    router: _MoERouterLike


def register_moe_load_balancing_hook(
    optimizers: Optimizer,
    model_parts: list[nn.Module],
    parallelism_context: ParallelismContext,
) -> None:
    """Register an optimizer step pre-hook for MoE auxiliary-loss-free load balancing.

    This function checks if MoE load balancing is enabled and, if so, registers
    a hook that updates expert biases before each optimizer step.

    Args:
        optimizers: The optimizers container to register the hook on.
        model_parts: List of model parts that may contain MoE layers.
        parallelism_context: Parallel dimensions for distributed communication.
    """

    def _iter_moe_layers(
        model_parts: list[nn.Module],
    ) -> Iterator[tuple[nn.Module, _MoELike]]:
        for model_part in model_parts:
            # MTP decoder blocks live in ``mtp_layers`` after FSDP wrapping;
            # they are only temporarily inserted into ``layers`` while FSDP
            # is applied. Keep both containers in the runtime hook so MTP
            # expert bias and usage counters receive the same update as the
            # main decoder layers.
            layer_containers = [model_part.get_submodule("layers")]
            mtp_layers = getattr(model_part, "mtp_layers", None)
            if mtp_layers is not None:
                layer_containers.append(mtp_layers)
            for layers in layer_containers:
                assert isinstance(layers, (nn.ModuleDict, nn.ModuleList))
                for transformer_block in layers.children():
                    for moe in transformer_block.children():
                        if isinstance(moe, MoE):
                            yield transformer_block, cast(_MoELike, moe)

    # for MoE auxiliary-loss-free load balancing
    def _update_expert_bias(
        model_parts: list[nn.Module],
        parallelism_context: ParallelismContext,
    ):
        loss_mesh = parallelism_context.get_optional_mesh("loss")
        # TODO: Currently this sync is blocking (thus exposed) and happens on the
        # default compute stream. Need to assess if this is OK performance-wise.
        tokens_per_expert_E_list = []
        for _, moe in _iter_moe_layers(model_parts):
            tokens_per_expert_E_list.append(moe.router.tokens_per_expert_E)

        if not tokens_per_expert_E_list:
            return

        tokens_per_expert_E_by_layer = torch.vstack(tokens_per_expert_E_list)

        if parallelism_context.ep_enabled and parallelism_context.tp > 1:
            torch.distributed.all_reduce(
                tokens_per_expert_E_by_layer,
                group=parallelism_context.get_dense_tp_mesh().get_group(),
            )
        if loss_mesh is not None:
            torch.distributed.all_reduce(
                tokens_per_expert_E_by_layer,
                group=loss_mesh.get_group(),
                op=torch.distributed.ReduceOp.SUM,
            )
        moe_layer_idx = 0
        with torch.no_grad():
            for _transformer_block, moe in _iter_moe_layers(model_parts):
                load_balance_coeff = moe.load_balance_coeff
                assert load_balance_coeff is not None

                tokens_per_expert_E = tokens_per_expert_E_by_layer[
                    moe_layer_idx
                ].float()
                moe_layer_idx += 1

                # update the expert bias
                # this is not exactly the same as https://arxiv.org/pdf/2408.15664 proposed
                expert_bias_delta_E = load_balance_coeff * torch.sign(
                    tokens_per_expert_E.mean() - tokens_per_expert_E
                )
                expert_bias_delta_E = expert_bias_delta_E - expert_bias_delta_E.mean()
                moe.expert_bias_E.add_(expert_bias_delta_E)
                moe.router.tokens_per_expert_E.zero_()

    moe_layers = [moe for _transformer_block, moe in _iter_moe_layers(model_parts)]
    balanced_layers = [moe for moe in moe_layers if moe.load_balance_coeff is not None]
    if 0 < len(balanced_layers) < len(moe_layers):
        raise ValueError(
            "MoE load_balance_coeff must be configured consistently "
            "across all MoE layers. Either set it for every MoE layer "
            "or leave it unset for all MoE layers."
        )
    if _should_register_moe_balancing_hook(balanced_layers):
        optimizers.register_step_pre_hook(
            lambda *args, **kwargs: _update_expert_bias(
                model_parts, parallelism_context=parallelism_context
            )
        )


def register_moe_quantile_balancing_hook(
    optimizers: Optimizer,
    model_parts: list[nn.Module],
    parallelism_context: ParallelismContext,
) -> None:
    """Update quantile-balanced expert biases before each optimizer step."""
    moe_layers: list[tuple[MoE, QuantileBalancedTopKRouter]] = []
    for model_part in model_parts:
        for module in model_part.modules():
            if isinstance(module, MoE) and isinstance(
                module.router, QuantileBalancedTopKRouter
            ):
                moe_layers.append((module, module.router))

    if not _should_register_moe_balancing_hook(
        [cast(_MoELike, moe) for moe, _router in moe_layers]
    ):
        return

    @torch.no_grad()
    def _update_expert_bias() -> None:
        reduction_groups = []
        # With EP, the router is token-sharded on the dense TP axis even when
        # model-wide sequence parallelism is disabled.
        if parallelism_context.ep_enabled and parallelism_context.tp > 1:
            reduction_groups.append(parallelism_context.get_dense_tp_mesh().get_group())
        loss_mesh = parallelism_context.get_optional_mesh("loss")
        if loss_mesh is not None:
            reduction_groups.append(loss_mesh.get_group())

        histograms = [
            router.quantile_balancer.required_bias_histogram_EB
            for _moe, router in moe_layers
        ]
        if reduction_groups:
            reduced_histograms_LEB = torch.stack(histograms)
            for group in reduction_groups:
                torch.distributed.all_reduce(
                    reduced_histograms_LEB,
                    group=group,
                    op=torch.distributed.ReduceOp.SUM,
                )
            histograms = list(reduced_histograms_LEB.unbind())

        for histogram_EB, (moe, router) in zip(
            histograms,
            moe_layers,
            strict=True,
        ):
            expert_bias_E = moe.expert_bias_E
            assert expert_bias_E is not None
            quantile_balancer = router.quantile_balancer
            next_expert_bias_E = quantile_balancer.estimate_expert_bias(
                histogram_EB,
                expert_bias_E,
            )
            expert_bias_E.copy_(next_expert_bias_E)
            quantile_balancer.required_bias_histogram_EB.zero_()
            router.tokens_per_expert_E.zero_()

    optimizers.register_step_pre_hook(lambda *args, **kwargs: _update_expert_bias())


def _should_register_moe_balancing_hook(moe_layers: list[_MoELike]) -> bool:
    """Whether a balancing hook should update these MoE layers' expert biases.

    Example, by ``freeze_expert_bias`` on the layers:
        no layers       -> False
        all False       -> True
        all True        -> False: no hook, so no counts all-reduce
        mixed           -> ValueError
    """
    if not moe_layers:
        return False

    frozen = moe_layers[0].freeze_expert_bias
    if any(moe.freeze_expert_bias != frozen for moe in moe_layers):
        raise ValueError(
            "MoE freeze_expert_bias must be configured consistently "
            "across all MoE layers."
        )
    # TODO: frozen layers never zero router.tokens_per_expert_E (or the quantile
    # histogram). Add a zero-only hook once something else reads them.
    return not frozen
