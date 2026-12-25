# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule

from torchtitan.components.loss import (
    CrossEntropyLoss,
    IGNORE_INDEX,
    Loss,
    LossFunction,
)
from torchtitan.components.optim import GradientClipper
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import annotate_input_spmd_types
from torchtitan.distributed.utils import get_local_tensor
from torchtitan.models.base.model import BaseModel, FlopsEstimator
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import (
    decoder_input_sharding,
    loss_kwarg_sharding,
)


def roll_mtp_sequence(
    sequence: torch.Tensor,
    *,
    shift: int,
    fill_value: int | bool,
    positions: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
    return_valid_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Left-roll an MTP sequence without crossing documents or padding."""
    seq_len = sequence.shape[0]
    if shift <= 0 or shift > seq_len:
        raise ValueError(f"MTP roll shift must be in [1, {seq_len}], got {shift}.")

    shifted = torch.full_like(sequence, fill_value)
    valid_mask = torch.zeros_like(sequence, dtype=torch.bool)
    source = sequence[shift:]
    valid_tokens = torch.ones_like(source, dtype=torch.bool)
    if positions is not None:
        valid_tokens &= positions[shift:seq_len] == positions[: seq_len - shift] + shift
    if padding_mask is not None:
        valid_tokens &= ~padding_mask[: seq_len - shift] & ~padding_mask[shift:seq_len]
    with spmd.no_typecheck():
        valid_mask[: seq_len - shift] = valid_tokens
    shifted[: seq_len - shift] = torch.where(
        valid_mask[: seq_len - shift], source, shifted[: seq_len - shift]
    )

    if return_valid_mask:
        return shifted, valid_mask
    return shifted


def get_mtp_token_counts(
    *,
    target_mask: torch.Tensor,
    positions: torch.Tensor,
    padding_mask: torch.Tensor,
    num_mtp_layers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return loss-token and routed-token counts for the main and MTP depths.

    Both are ``[1 + num_mtp_layers]``, except that the loss count is a scalar without MTP
    layers, as the loss expects.
    """
    loss_token_counts = [target_mask.sum()]
    routing_token_counts = [(~padding_mask).sum()]
    for depth in range(1, num_mtp_layers + 1):
        shifted_target_mask = roll_mtp_sequence(
            target_mask,
            shift=depth,
            positions=positions,
            padding_mask=padding_mask,
            fill_value=False,
        )
        assert isinstance(shifted_target_mask, torch.Tensor)
        _, routing_mask = roll_mtp_sequence(
            padding_mask,
            shift=depth,
            positions=positions,
            padding_mask=padding_mask,
            fill_value=True,
            return_valid_mask=True,
        )
        loss_token_counts.append(shifted_target_mask.sum())
        routing_token_counts.append(routing_mask.sum())
    if num_mtp_layers == 0:
        return loss_token_counts[0], torch.stack(routing_token_counts)
    return torch.stack(loss_token_counts), torch.stack(routing_token_counts)


class MTPDecoder(Decoder):
    """Decoder variant that owns MTP layers.

    MTP is kept as model behavior: the main decoder consumes the normal input
    sequence, and each MTP layer predicts one extra depth from preprocessed
    shifted token embeddings.

    Without MTP layers this is a plain ``Decoder``: every override below first
    returns the ``Decoder`` implementation, so the rest of each method only
    handles the MTP case. Subclasses own the MTP blocks and the MTP forward.

    With MTP layers, forward returns the logits of the main prediction and of
    every MTP depth from one lm_head call, stacked along rows as
    ``[(1 + num_mtp_layers) * T, V]`` for ``MTPLossWrapper``; with
    ``_skip_lm_head`` it returns the tuple of hidden states instead, which
    ``ChunkedLossWrapper`` projects chunk by chunk into the same stacked layout.

    Under pipeline parallelism, ``pipeline`` places every MTP layer and a
    replica of ``tok_embeddings`` on the final stage::

        stage 0                  stages 1..N-2      stage N-1
        tok_embeddings  --h-->   layers.*   --h-->  layers.*, norm, lm_head,
        layers.*                                    mtp_layers.*,
                                                    tok_embeddings (replica)

    Only hidden states cross stage boundaries. The final stage embeds the
    shifted MTP tokens, which every stage receives as the
    ``mtp_input_tokens`` model kwarg, with its replica. Both copies keep the
    canonical ``tok_embeddings.weight`` FQN, so model and optimizer checkpoint
    keys are unchanged, and both stay optimizer parameters with their own,
    identical optimizer states: ``_synchronize_shared_parameters`` makes the
    weights equal after initialization, checkpoint loads fill both copies
    from the canonical key, and
    ``MTPGradientClipper`` gives both copies the same summed and clipped
    gradient before every update, so they receive identical updates.
    """

    mtp_layers: ModuleList[TransformerBlock]

    # PP ranks of the stages holding the canonical tok_embeddings (stage 0) and
    # its replica (the final stage), set by pipeline() when the model has MTP
    # layers. None without pipeline parallelism.
    _tok_embeddings_pp_ranks: tuple[int, int] | None = None

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        mtp_layers: list[TransformerBlock.Config] = field(default_factory=list)

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            decoder_estimate = super(MTPDecoder.Config, self).build_flops_estimator(
                model, seq_len=seq_len, excluded_submodules=excluded_submodules
            )
            if not self.mtp_layers:
                return decoder_estimate
            model = cast(MTPDecoder, model)
            repeated_head_flops_per_token = (
                6
                * len(self.mtp_layers)
                * sum(param.numel() for param in model.lm_head.parameters())
            )
            return lambda input_dict: (
                decoder_estimate(input_dict)
                + repeated_head_flops_per_token
                * int((~input_dict["padding_mask"]).sum())
            )

    def __init__(self, config: Config):
        super().__init__(config)
        self.mtp_layers = ModuleList(
            layer_config.build() for layer_config in config.mtp_layers
        )
        # The model's MTP depth. Under PP, only the final stage keeps
        # mtp_layers, but every stage's preprocess_inputs prepares the
        # whole model's inputs.
        self.num_mtp_layers = len(config.mtp_layers)

    def _remat_block_container_fqns(self) -> list[str]:
        if not self.mtp_layers:
            return super()._remat_block_container_fqns()
        return [*super()._remat_block_container_fqns(), "mtp_layers"]

    def _embeds_input_tokens(self) -> bool:
        """Whether this model part embeds its ``tokens`` input.

        The part holding decoder layer 0 receives token IDs. The final PP
        stage, which holds the MTP layers and an embedding replica for them,
        receives the previous stage's hidden state.
        """
        return "0" in self.layers

    def pipeline(self, **kwargs: Any) -> tuple[Any, list[BaseModel], bool, bool]:
        """Partition the model with the MTP layers and a ``tok_embeddings``
        replica on the final stage, then build the eager pipeline schedule.

        The auto-generated split pins the replica and the MTP layers to the
        final stage. It does not count them in the stage balance; rebalance with
        ``parallelism.pipeline_parallel_last_stage_less_layers``. An explicit
        ``pipeline_parallel_module_fqns_per_model_part`` must already list them
        there.

        Raises:
            NotImplementedError: If the PP process group is fake. Static stage
                metadata describes one output tensor, while the final MTP
                stage returns one per objective.
            ValueError: If an explicit split does not hold ``tok_embeddings``
                on exactly the first and last stages, ``layers.0`` on the
                first, or every MTP layer and output module only on the last.
        """
        if not self.mtp_layers:
            return super().pipeline(**kwargs)
        from torchtitan.distributed.pipeline_parallel import (
            _get_pp_rank_to_stage_indices_mapping,
            get_module_fqns_per_model_part,
            pipeline_llm,
        )

        parallelism_context: ParallelismContext = kwargs["parallelism_context"]
        parallelism: ParallelismConfig = kwargs["parallelism"]
        pp_mesh = parallelism_context.get_mesh("pp")
        if dist.get_backend(pp_mesh.get_group()) == "fake":
            raise NotImplementedError(
                "MTP with pipeline parallelism requires a real PP process group."
            )

        mtp_fqns = [f"mtp_layers.{depth}" for depth in range(len(self.mtp_layers))]
        module_fqns = parallelism.pipeline_parallel_module_fqns_per_model_part
        if module_fqns is None:
            module_fqns = get_module_fqns_per_model_part(
                self,
                first_stage_module_fqns=self.pipeline_first_stage_module_fqns,
                last_stage_module_fqns=(
                    *self.pipeline_last_stage_module_fqns,
                    "tok_embeddings",
                ),
                parallelism_context=parallelism_context,
                parallelism=parallelism,
                model_config=kwargs["model_config"],
            )
            # get_module_fqns_per_model_part pins only direct children.
            module_fqns[-1].extend(mtp_fqns)
            # The caller's config is not touched.
            parallelism = copy.copy(parallelism)
            parallelism.pipeline_parallel_module_fqns_per_model_part = module_fqns
        num_stages = len(module_fqns)
        embedding_stages = [
            stage for stage, fqns in enumerate(module_fqns) if "tok_embeddings" in fqns
        ]
        # The first stage embeds token IDs (_embeds_input_tokens checks for
        # layers.0), and the MTP pass reads the output modules on the last.
        last_only_fqns = [
            *mtp_fqns,
            "norm",
            "lm_head",
            *self.pipeline_last_stage_module_fqns,
        ]
        if (
            embedding_stages != [0, num_stages - 1]
            or "layers.0" not in module_fqns[0]
            or any(
                fqn not in module_fqns[-1]
                or any(fqn in fqns for fqns in module_fqns[:-1])
                for fqn in last_only_fqns
            )
        ):
            raise ValueError(
                "With MTP, pipeline_parallel_module_fqns_per_model_part must "
                "place tok_embeddings on exactly the first and last stages, "
                f"layers.0 on the first, and {last_only_fqns} only on the last; "
                f"got {module_fqns}."
            )

        def owner_pp_rank(stage: int) -> int:
            return next(
                pp_rank
                for pp_rank in range(pp_mesh.size())
                if stage
                in _get_pp_rank_to_stage_indices_mapping(
                    pp_rank,
                    pp_mesh.size(),
                    parallelism.pipeline_parallel_schedule,
                    num_stages,
                )
            )

        # Set before the split, which deep-copies this model into every part.
        self._tok_embeddings_pp_ranks = (
            owner_pp_rank(0),
            owner_pp_rank(num_stages - 1),
        )
        kwargs["parallelism"] = parallelism
        return pipeline_llm(self, **kwargs)

    @classmethod
    def _synchronize_shared_parameters(
        cls,
        model_parts: list[BaseModel],
        parallelism_context: ParallelismContext,
    ) -> None:
        """Copy the canonical ``tok_embeddings`` weight into its final-stage
        replica after initialization.

        Every PP rank calls this; only the two owners communicate, over the PP
        process group. Both copies are sharded identically (FSDP, TP), so each
        owner exchanges its local shard with the owner of the matching shard.
        """
        canonical, replica, pp_ranks = _tok_embeddings_copies(model_parts)
        if pp_ranks is None:
            return
        canonical_pp_rank, replica_pp_rank = pp_ranks
        pp_group = parallelism_context.get_mesh("pp").get_group()
        if canonical is not None and replica is not None:
            get_local_tensor(replica).copy_(get_local_tensor(canonical))
        elif canonical is not None:
            dist.send(
                get_local_tensor(canonical), group=pp_group, group_dst=replica_pp_rank
            )
        elif replica is not None:
            dist.recv(
                get_local_tensor(replica), group=pp_group, group_src=canonical_pp_rank
            )

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        if not self.mtp_layers:
            return super()._apply_fsdp(
                parallelism_context=parallelism_context,
                precision=precision,
                parallelism=parallelism,
            )
        # Wrap the MTP layers like decoder layers by appending them to
        # self.layers for the duration of the Decoder FSDP pass.
        mtp_layer_keys = []
        try:
            # A later PP stage holds decoder layers numbered from k > 0, so
            # len(self.layers) would collide with one of them.
            first_mtp_layer_id = 1 + max(map(int, self.layers), default=-1)
            for i, layer in enumerate(self.mtp_layers):
                key = str(first_mtp_layer_id + i)
                self.layers[key] = layer
                mtp_layer_keys.append(key)
            super()._apply_fsdp(
                parallelism_context=parallelism_context,
                precision=precision,
                parallelism=parallelism,
            )
        finally:
            for key in mtp_layer_keys:
                del self.layers[key]

        # TODO: The rest is FSDP2's. Move it behind parallelism.storage_sharding
        # when FlexShard supports MTP; until then FlexShardConfig rejects models
        # that override Decoder._apply_fsdp.
        from torchtitan.distributed.fsdp import get_fsdp_reshard_after_forward_policy
        from torchtitan.distributed.fsdp_lifecycle import complete_fsdp_grouped_forward

        # The config Decoder._apply_fsdp sharded with, whose prefetch chain this
        # extends.
        storage_sharding = parallelism_context.storage_sharding
        decoder_layers = cast(list[FSDPModule], list(self.layers.values()))
        # Same condition as FullyShardConfig.apply_to_decoder's explicit
        # prefetching.
        explicit_prefetch = (
            parallelism_context.ep > 1 or storage_sharding.unshard_in_current_stream
        )
        # A final PP stage may hold no decoder layers: the MTP pass then
        # starts its forward, and nothing precedes it to prefetch from.
        if explicit_prefetch and decoder_layers:
            # The chain above has the last decoder layer prefetch the first MTP
            # block, but the MTP pass first runs tok_embeddings.
            decoder_layers[-1].set_modules_to_forward_prefetch(
                [
                    cast(FSDPModule, self.tok_embeddings),
                    cast(FSDPModule, self.mtp_layers[0]),
                ]
            )

        # With _skip_lm_head (chunked loss), lm_head runs after the model
        # forward, so the root forward would force-complete the norm/lm_head
        # unit and hook it onto every model output. The MTP outputs never use
        # that unit, yet a gradient reaching them after norm's backward resharded
        # it would all-gather it again. Complete the unit on norm's output.
        def complete_head_forward(module: Module, _, output: Any) -> Any:
            if self._skip_lm_head:
                return complete_fsdp_grouped_forward(cast(FSDPModule, module), output)
            return output

        cast(Module, self.norm).register_forward_hook(complete_head_forward)

        # Tied, tok_embeddings shares the norm/lm_head unit, which does not
        # reshard after forward unless the policy is "always".
        reshard_after_forward = get_fsdp_reshard_after_forward_policy(
            storage_sharding.reshard_after_forward, parallelism_context.pp_enabled
        )
        if self.enable_weight_tying or not reshard_after_forward:
            return

        # The MTP pass calls tok_embeddings once per depth. From the end of the
        # trunk to the end of the last MTP block, keep it unsharded and
        # prefetching nothing: one all-gather for the MTP pass instead of one
        # per depth, and no repeated prefetch of the first decoder layer.
        # Activation remat replays only the wrapped block forward, not module
        # hooks, so these run once per forward.
        embedding = cast(FSDPModule, self.tok_embeddings)
        # FullyShardConfig.apply_to_decoder's explicit forward prefetch of the
        # first decoder layer.
        forward_prefetch = decoder_layers[:1] if explicit_prefetch else []

        def keep_unsharded(*_) -> None:
            embedding.set_reshard_after_forward(False)
            embedding.set_modules_to_forward_prefetch([])

        def reshard(*_) -> None:
            embedding.reshard()
            embedding.set_reshard_after_forward(True)
            embedding.set_modules_to_forward_prefetch(forward_prefetch)

        if decoder_layers:
            cast(Module, decoder_layers[-1]).register_forward_hook(keep_unsharded)
        else:
            self.register_forward_pre_hook(keep_unsharded)
        self.mtp_layers[-1].register_forward_hook(reshard)

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        global_routing_token_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[
        torch.Tensor | tuple[torch.Tensor, ...],
        torch.Tensor | tuple[torch.Tensor, ...],
        dict[str, Any],
        dict[str, Any],
    ]:
        """Prepare aligned pairs before applying CP sharding and annotations."""
        if not self.num_mtp_layers:
            return super().preprocess_inputs(
                input_dict,
                parallelism_context=parallelism_context,
                parallelism=parallelism,
                max_num_documents=max_num_documents,
                global_routing_token_counts=global_routing_token_counts,
                **kwargs,
            )
        del kwargs
        loss_kwargs = input_dict.pop("loss_kwargs", {})
        tokens = input_dict["input"]
        labels = input_dict["labels"]
        positions = input_dict.get("positions")
        padding_mask = input_dict.get("padding_mask")
        if positions is None:
            raise ValueError("MTP input preprocessing requires positions.")

        depths = range(1, self.num_mtp_layers + 1)
        input_shardings = decoder_input_sharding()
        for depth in depths:
            mtp_input_tokens, mtp_input_valid_mask = roll_mtp_sequence(
                tokens,
                shift=depth,
                positions=positions,
                padding_mask=padding_mask,
                fill_value=0,
                return_valid_mask=True,
            )
            mtp_labels = roll_mtp_sequence(
                labels,
                shift=depth,
                positions=positions,
                padding_mask=padding_mask,
                fill_value=IGNORE_INDEX,
                return_valid_mask=False,
            )
            input_dict[f"mtp_input_tokens_{depth}"] = mtp_input_tokens
            input_dict[f"mtp_labels_{depth}"] = mtp_labels
            input_dict[f"mtp_input_valid_mask_{depth}"] = mtp_input_valid_mask
            input_shardings[f"mtp_input_tokens_{depth}"] = input_shardings["input"]
            input_shardings[f"mtp_labels_{depth}"] = input_shardings["labels"]
            input_shardings[f"mtp_input_valid_mask_{depth}"] = input_shardings["input"]
        input_shardings.update(
            loss_kwarg_sharding(loss_kwargs, input_shardings["labels"])
        )
        input_dict.update(loss_kwargs)

        if positions is not None:
            attention_metadata = self._get_attention_metadata(
                positions=positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
            )
            input_dict["attention_metadata"] = attention_metadata

        if parallelism_context.cp_enabled:
            input_dict = self._cp_shard(
                input_dict,
                input_shardings=input_shardings,
                parallelism_context=parallelism_context,
                parallelism=parallelism,
            )
        input_dict = annotate_input_spmd_types(
            parallelism_context, input_dict, input_shardings
        )

        loss_kwargs = {name: input_dict.pop(name) for name in loss_kwargs}
        main_tokens = input_dict.pop("input")
        main_labels = input_dict.pop("labels")
        input_dict["aux_loss_denominators"] = global_routing_token_counts
        mtp_input_tokens = tuple(
            input_dict.pop(f"mtp_input_tokens_{depth}") for depth in depths
        )
        loss_labels = (
            main_labels,
            *(input_dict.pop(f"mtp_labels_{depth}") for depth in depths),
        )
        input_dict["mtp_input_valid_masks"] = tuple(
            input_dict.pop(f"mtp_input_valid_mask_{depth}") for depth in depths
        )
        # The shifted tokens travel as a model kwarg: under PP only the first
        # stage receives the inputs, but every stage receives the kwargs, and
        # the final stage owns the MTP layers.
        input_dict["mtp_input_tokens"] = mtp_input_tokens
        return main_tokens, loss_labels, input_dict, loss_kwargs


class MTPLossWrapper(Loss[torch.Tensor | tuple[torch.Tensor, ...]]):
    """Weighted ``loss_fn`` over the main prediction and each MTP depth.

    ``pred[N * T, V]`` stacks the ``N = 1 + num_mtp_layers`` predictions along
    rows (block 0 is the main prediction, block ``k`` MTP depth ``k``), as
    ``MTPDecoder`` returns them; ``labels`` holds one ``[T]`` tensor per block.
    ``loss_fn`` scores all blocks in one call and returns one loss per block
    (see ``CrossEntropyLoss``), so one cross-entropy backward writes the
    gradient of every prediction. Each block is normalized by its own entry of
    ``global_loss_token_counts[N]``.

    The main term has weight 1; the MTP terms share ``mtp_scale`` equally.
    Each prediction's unweighted loss and its ``loss_fn`` metrics are returned
    as metrics under ``mtp/main/`` and ``mtp/depth-<k>/``, e.g. ``mtp/depth-1/loss/mean``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        mtp_scale: float = 0.3
        loss_fn: Loss.Config = field(default_factory=CrossEntropyLoss.Config)
        """Loss applied to the stacked main and MTP predictions; it must accept
        a labels tuple and return one value per prediction block."""

    def __init__(self, config: Config):
        self.loss_fn: LossFunction = config.loss_fn.build()
        self.mtp_scale = config.mtp_scale

    def __call__(
        self,
        pred: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the weighted objective from stacked predictions and labels."""
        del loss_inputs
        if not isinstance(pred, torch.Tensor) or not isinstance(labels, tuple):
            raise ValueError(
                "MTPLossWrapper expects stacked predictions and a labels tuple."
            )
        num_mtp_layers = len(labels) - 1
        if num_mtp_layers <= 0:
            raise ValueError(
                "MTPLossWrapper expects a main prediction and at least one auxiliary "
                "prediction."
            )
        mtp_weight = self.mtp_scale / num_mtp_layers
        if global_loss_token_counts is not None and global_loss_token_counts.ndim != 1:
            raise ValueError(
                "MTPLossWrapper requires a per-objective "
                "global_loss_token_counts vector."
            )
        if (
            global_loss_token_counts is not None
            and global_loss_token_counts.numel() != len(labels)
        ):
            raise ValueError(
                "MTPLossWrapper requires one denominator per prediction, "
                f"got {global_loss_token_counts.numel()} for {len(labels)} predictions."
            )
        if global_loss_token_counts is not None:
            with spmd.no_typecheck():
                global_loss_token_counts = global_loss_token_counts.clamp_min(1)
        losses, block_metrics = self.loss_fn(pred, labels, global_loss_token_counts)
        # select/narrow, not indexing: block losses may be partial sums (e.g.
        # over CP), and SPMD typing propagates Partial only through linear ops.
        mtp_loss = losses.narrow(0, 1, num_mtp_layers).sum()
        loss = losses.select(0, 0) + mtp_loss * mtp_weight
        metrics: dict[str, torch.Tensor] = {}
        for block, name in enumerate(
            ["main", *(f"depth-{depth}" for depth in range(1, num_mtp_layers + 1))]
        ):
            metrics[f"mtp/{name}/loss/mean"] = losses.select(0, block).detach()
            metrics.update(
                {
                    f"mtp/{name}/{key}": value.select(0, block)
                    for key, value in block_metrics.items()
                }
            )
        return loss, metrics


def _tok_embeddings_copies(
    model_parts: Sequence[nn.Module],
) -> tuple[nn.Parameter | None, nn.Parameter | None, tuple[int, int] | None]:
    """Return this rank's canonical and replica ``tok_embeddings.weight``.

    Returns:
        The canonical weight (first stage) and the replica weight (final stage)
        held by ``model_parts``, each ``None`` if another PP rank holds it, and
        the PP ranks holding them, ``None`` without MTP pipeline parallelism.

    Raises:
        ValueError: If a model part is not an ``MTPDecoder``.
    """
    canonical = replica = None
    pp_ranks = None
    for part in model_parts:
        if not isinstance(part, MTPDecoder):
            raise ValueError(
                f"MTP embedding replicas require MTPDecoder parts, got {type(part)}."
            )
        pp_ranks = part._tok_embeddings_pp_ranks
        if pp_ranks is None or part.tok_embeddings is None:
            continue
        # Only the final stage holds the MTP layers.
        if part.mtp_layers:
            replica = part.tok_embeddings.weight
        else:
            canonical = part.tok_embeddings.weight
    return canonical, replica, pp_ranks


class MTPGradientClipper(GradientClipper):
    """Clip gradients counting the replicated MTP embedding once.

    Under pipeline parallelism, ``MTPDecoder.pipeline`` keeps two physical
    copies of ``tok_embeddings``: the canonical one on the first stage and a
    replica on the final stage for the MTP layers. Each copy gets the gradient
    of its own uses. Before the update, this clipper:

    1. Sums the two gradients into both copies. Across ranks, each owner adds
       the other owner's gradient shard to its own; IEEE addition is
       commutative, so both sums are bitwise equal.
    2. Computes the total norm with the configured storage sharding over every
       parameter except the replica, so the logical embedding counts once.
    3. Clips the replica by that same total norm, which every rank holds
       after the PP reduction, so both copies get the same coefficient.

    Both copies stay optimizer parameters with their own optimizer states.
    With equal weights (``MTPDecoder._synchronize_shared_parameters``) and
    equal gradients, those states and the updates stay identical.

    This runs after the pipeline schedule and FSDP have finished every
    backward and gradient reduction, and inside the optimizer's accelerator
    graph when it is enabled. Without MTP pipeline parallelism it is the
    default clipper.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GradientClipper.Config):
        pass

    def __init__(self, config: Config, *, model_parts: list[nn.Module]) -> None:
        super().__init__(config, model_parts=model_parts)
        self._canonical, self._replica, self._pp_ranks = _tok_embeddings_copies(
            model_parts
        )

    def clip_grad_norm_(
        self,
        parameters: list[nn.Parameter],
        max_norm: float | int,
        *,
        parallelism_context: ParallelismContext,
    ) -> torch.Tensor:
        """Sum the embedding copies' gradients, then clip every parameter by
        the norm that counts the embedding once."""
        canonical, replica = self._canonical, self._replica
        # Frozen copies (e.g. under LoRA) have no gradients to sum; freezing
        # applies to both copies' shared FQN, so every owner skips the exchange.
        local_copies = [
            param
            for param in (canonical, replica)
            if param is not None and param.requires_grad
        ]
        if any(param.grad is None for param in local_copies):
            raise RuntimeError("Every MTP embedding copy must have a gradient.")
        # Every pipeline backward and gradient reduction has finished, so these
        # are the final sharded gradients of each copy.
        grads = [get_local_tensor(cast(torch.Tensor, p.grad)) for p in local_copies]
        if len(grads) == 2:
            grads[0].add_(grads[1])
            grads[1].copy_(grads[0])
        elif len(grads) == 1:
            assert self._pp_ranks is not None
            canonical_pp_rank, replica_pp_rank = self._pp_ranks
            peer = replica_pp_rank if canonical is not None else canonical_pp_rank
            pp_group = parallelism_context.get_mesh("pp").get_group()
            (grad,) = grads
            peer_grad = torch.empty_like(grad)
            for work in dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, grad, group=pp_group, group_peer=peer),
                    dist.P2POp(dist.irecv, peer_grad, group=pp_group, group_peer=peer),
                ]
            ):
                work.wait()
            grad.add_(peer_grad)
        total_norm = super().clip_grad_norm_(
            [param for param in parameters if param is not replica],
            max_norm,
            parallelism_context=parallelism_context,
        )
        if replica is not None:
            torch.nn.utils.clip_grads_with_norm_(
                [replica], max_norm, total_norm, foreach=True
            )
        return total_norm
