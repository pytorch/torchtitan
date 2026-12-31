# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-agnostic multimodal model support.

``get_vision_positions`` and ``scatter_vision_embeds`` support span-based
fusion over a full token sequence. ``build_vision_bank_indices`` and
``gather_vision_embeds`` support gather-based fusion by carrying an absolute
packed-bank row for every placeholder token.
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
import spmd_types as spmd
import torch
import torch.nn.functional as F

from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import MeshAxisName, ParallelismContext
from torchtitan.distributed.spmd_types import spmd_dense_sp_enabled, spmd_mesh_group

from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module

from .decoder import Decoder


class MultimodalModel(Decoder):
    """Language model with modality-specific encoders.

    A config always sets at least one of ``multimodal_encoder_fqns``; a model
    family's text-only variant is its ``Decoder`` subclass. Pipeline stages
    other than the first drop the encoders, so modules may still be None.
    """

    multimodal_encoder_fqns: tuple[str, ...] = ()
    # Whether the model's image tokens take 3D (temporal, height, width) M-RoPE positions:
    # its ``preprocess_inputs`` reads ``mrope_positions``, which the data side builds.
    uses_mrope_positions: bool = False

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        def __post_init__(self) -> None:
            super(MultimodalModel.Config, self).__post_init__()
            owner = cast(type[MultimodalModel], type(self)._owner)
            if all(
                getattr(self, encoder_fqn) is None
                for encoder_fqn in owner.multimodal_encoder_fqns
            ):
                raise ValueError(
                    f"{owner.__qualname__} needs at least one of "
                    f"{owner.multimodal_encoder_fqns}; use the model family's "
                    "text-only Decoder for a model without encoders."
                )

        @property
        def uses_mrope_positions(self) -> bool:
            """The model's `MultimodalModel.uses_mrope_positions`: whether the data side
            builds 3D M-RoPE positions (``mrope_positions``) for image tokens."""
            return cast(type[MultimodalModel], type(self)._owner).uses_mrope_positions

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            model = cast(MultimodalModel, model)
            encoder_modules = []
            encoder_estimates = []
            for encoder_fqn in model.multimodal_encoder_fqns:
                encoder = getattr(model, encoder_fqn)
                encoder_modules.append(encoder)
                if encoder is None:
                    continue
                encoder_config = getattr(self, encoder_fqn)
                estimate = encoder_config.build_flops_estimator(encoder)
                encoder_estimates.append(estimate)
            decoder_estimate = super(
                MultimodalModel.Config, self
            ).build_flops_estimator(
                model,
                seq_len=seq_len,
                excluded_submodules=(
                    *encoder_modules,
                    *excluded_submodules,
                ),
            )
            return lambda input_dict: decoder_estimate(input_dict) + sum(
                estimate(input_dict) for estimate in encoder_estimates
            )

    def _remat_block_container_fqns(self) -> list[str]:
        encoder_containers = [
            f"{encoder_fqn}.layers"
            for encoder_fqn in self.multimodal_encoder_fqns
            if getattr(self, encoder_fqn) is not None
        ]
        return [*encoder_containers, *super()._remat_block_container_fqns()]

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        from torchtitan.distributed.fsdp import (
            apply_fsdp_to_multimodal_encoder,
            resolve_fsdp_mesh,
        )

        # Encoders are CP-invariant, so FSDP shards them over dp_shard only.
        # That differs from the decoder, so they always get their own FSDP
        # wrapper, including under PP.
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(
            parallelism_context, shard_on_cp_axis=False
        )
        # TODO: Shard the encoders with parallelism.storage_sharding, as
        # Decoder._apply_fsdp shards the decoder. Until then they always use
        # FSDP2 with its options from that config, and FlexShardConfig rejects
        # multimodal models.
        for encoder_fqn in self.multimodal_encoder_fqns:
            encoder = getattr(self, encoder_fqn)
            if encoder is not None:
                apply_fsdp_to_multimodal_encoder(
                    encoder,
                    dp_mesh,
                    param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
                    reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
                    reshard_after_forward_policy=parallelism.storage_sharding.reshard_after_forward,
                    pp_enabled=parallelism_context.pp_enabled,
                    cpu_offload=parallelism.storage_sharding.enable_cpu_offloading,
                    dp_mesh_dims=dp_mesh_dims,
                    unshard_in_current_stream=parallelism.storage_sharding.unshard_in_current_stream,
                )
        super()._apply_fsdp(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
        )


def build_dummy_vision_inputs(
    *,
    patch_dim: int,
    grid_thw: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build zero patches for one valid packed vision item."""
    t, h, w = grid_thw
    pixel_values_TP = torch.zeros(t * h * w, patch_dim, device=device)
    grid_thw_N3 = torch.tensor([grid_thw], device=device)
    if spmd.is_type_checking():
        for tensor in (pixel_values_TP, grid_thw_N3):
            spmd.mutate_type(tensor, "dp", src=spmd.R, dst=spmd.V)
            spmd.mutate_type(tensor, "tp", src=spmd.R, dst=spmd.I)
            spmd.mutate_type(tensor, "cp", src=spmd.R, dst=spmd.I)
    return pixel_values_TP, grid_thw_N3


def add_zero_vision_dependency(
    inputs_TD: torch.Tensor,
    vision_output_VD: torch.Tensor,
) -> torch.Tensor:
    """Connect a dummy vision forward to text activations without changing them."""
    dependency = (vision_output_VD * 0.0).sum()
    if spmd.is_type_checking():
        dependency = spmd.mutate_type(dependency, "dp", src=spmd.V, dst=spmd.R)
    with spmd.local():
        output_TD = inputs_TD + dependency
    if spmd.is_type_checking():
        spmd.assert_type_like(output_TD, inputs_TD)
    return output_TD


def get_vision_positions(
    tokens: torch.Tensor,
    num_vision_tokens_per_item: torch.Tensor,
    placeholder_id: int,
) -> list[tuple[int, int, int]]:
    """Locate each visual item's placeholder run in the token sequence.

    Args:
        tokens: ``(T,)`` token IDs.
        num_vision_tokens_per_item: (num_items,) valid token count per visual item, in
            the order the items appear in ``tokens``.
        placeholder_id: token id whose contiguous runs mark vision spans.

    Returns:
        ``(item_idx, vision_start, n_tokens)`` per item.

    Raises:
        ValueError: if the number of placeholder runs does not equal the number
            of visual items, or a run's length does not match the item's token
            count. Either mismatch means the text and vision streams are
            misaligned; scattering anyway would silently corrupt the embeddings,
            so fail loudly with the offending counts.
    """
    vision_mask = tokens == placeholder_id
    prev_mask = torch.zeros_like(vision_mask)
    prev_mask[1:] = vision_mask[:-1]
    next_mask = torch.zeros_like(vision_mask)
    next_mask[:-1] = vision_mask[1:]
    region_starts = torch.where(vision_mask & ~prev_mask)[0]
    region_ends = torch.where(vision_mask & ~next_mask)[0]

    num_items = int(num_vision_tokens_per_item.shape[0])
    num_runs = int(region_starts.shape[0])
    if num_runs != num_items:
        raise ValueError(
            f"Multimodal misalignment: found {num_runs} contiguous run(s) of "
            f"placeholder id {placeholder_id} in the token sequence but received "
            f"{num_items} visual item(s). Each visual item must correspond to "
            f"exactly one placeholder run."
        )

    # Convert each metadata tensor once. Per-item ``.item()`` calls would
    # synchronize CUDA once per scalar.
    region_starts_list = region_starts.tolist()
    run_lengths = (region_ends - region_starts + 1).tolist()
    num_vision_tokens_per_item_list = num_vision_tokens_per_item.tolist()
    positions: list[tuple[int, int, int]] = []
    for i in range(num_items):
        start = int(region_starts_list[i])
        n_tokens = int(num_vision_tokens_per_item_list[i])
        if run_lengths[i] != n_tokens:
            raise ValueError(
                f"Multimodal misalignment: placeholder run {i} spans "
                f"{run_lengths[i]} token(s) but visual item {i} produced "
                f"{n_tokens} embedding(s). The placeholder count in the prompt "
                f"must match the vision token count for that item."
            )
        positions.append((i, start, n_tokens))
    return positions


def build_vision_bank_indices(
    tokens_T: torch.Tensor,
    *,
    placeholder_id: int,
) -> torch.Tensor:
    """Map vision placeholder tokens to absolute packed-bank rows."""
    vision_mask_T = tokens_T == placeholder_id
    vision_bank_indices_T = torch.cumsum(vision_mask_T.to(torch.long), dim=0) - 1
    return vision_bank_indices_T.masked_fill(~vision_mask_T, -1)


def gather_vision_embeds(
    inputs_TD: torch.Tensor,
    *,
    vision_bank_VD: torch.Tensor,
    vision_bank_indices_T: torch.Tensor,
) -> torch.Tensor:
    """Gather packed vision features into their placeholder token positions."""
    if vision_bank_VD.shape[0] == 0:
        return inputs_TD
    vision_bank_VD = vision_bank_VD.to(inputs_TD.dtype)
    is_vision_T = vision_bank_indices_T >= 0

    # The vision bank is DP-local, so global propagation through F.embedding and
    # where omits DP from the token PartitionSpec. Validate locally, then
    # restore the exact token layout at the fusion boundary.
    with spmd.local():
        # Same output as vision_bank_VD[vision_bank_indices_T.clamp(min=0)] after the
        # where below, but backward is faster and sums repeats in fp32. Text tokens
        # (index -1) read row t % V: backward is slow when one row holds all of them.
        text_rows_T = (
            torch.arange(
                vision_bank_indices_T.shape[0], device=vision_bank_indices_T.device
            )
            % vision_bank_VD.shape[0]
        )
        gather_indices_T = torch.where(is_vision_T, vision_bank_indices_T, text_rows_T)
        gathered_TD = F.embedding(gather_indices_T, vision_bank_VD)
        fused_TD = torch.where(is_vision_T.unsqueeze(-1), gathered_TD, inputs_TD)

    if spmd.is_type_checking():
        spmd.assert_type_like(fused_TD, inputs_TD)
    return fused_TD


def scatter_vision_embeds(
    inputs_embeds: torch.Tensor,
    *,
    vision_embeds: torch.Tensor,
    vision_positions: list[tuple[int, int, int]],
) -> torch.Tensor:
    """Copy packed vision features into the text sequence at placeholder runs.

    Returns a copy of ``inputs_embeds`` with the vision rows written in.
    ``inputs_embeds`` is left unchanged: it can alias its producer's input,
    e.g. the output of a no-op TP ``Invariant -> Replicate`` gather, which
    autograd does not allow writing in place.

    Args:
        inputs_embeds: ``(T, D)`` text embeddings.
        vision_embeds: Packed vision features ``(total_tokens, dim)``.
        vision_positions: sorted, disjoint runs, as returned by
            ``get_vision_positions``.
    """
    num_vision = vision_embeds.shape[0]
    total_tokens = sum(num_tokens for _, _, num_tokens in vision_positions)
    if total_tokens != num_vision:
        raise ValueError(
            f"Vision placeholder runs consume {total_tokens} embeddings but "
            f"the packed vision output contains {num_vision}."
        )

    # Each slice copy also costs a [T, D] gradient copy in backward; one scatter has a fixed
    # cost, so scatter is faster from 3 spans with grad and 8 without (GB300; without grad,
    # deterministic mode breaks even around 16).
    needs_grad = torch.is_grad_enabled() and (
        inputs_embeds.requires_grad or vision_embeds.requires_grad
    )
    min_spans = 3 if needs_grad else 8
    if len(vision_positions) >= min_spans:
        # numpy builds the row index ~2.4x faster than a Python list (CPU, 128 spans).
        row_indices_V = torch.tensor(
            np.concatenate(
                [
                    np.arange(vision_start, vision_start + num_tokens, dtype=np.int64)
                    for _, vision_start, num_tokens in vision_positions
                ]
            ),
            device=inputs_embeds.device,
        )
        index_VD = row_indices_V.unsqueeze(1).expand(-1, inputs_embeds.shape[1])

        # The vision rows are DP-local: check the scatter per rank, then restore
        # the exact token layout below.
        with spmd.local():
            result_TD = inputs_embeds.scatter(
                0, index_VD, vision_embeds.to(inputs_embeds.dtype)
            )
    else:
        result_TD = inputs_embeds.clone()
        vision_offset = 0
        for _, vision_start, num_tokens in vision_positions:
            result_TD[vision_start : vision_start + num_tokens] = vision_embeds[
                vision_offset : vision_offset + num_tokens
            ].to(inputs_embeds.dtype)
            vision_offset += num_tokens

    if spmd.is_type_checking():
        spmd.assert_type_like(result_TD, inputs_embeds)
    return result_TD


def replicate_to_residual(x_TD: torch.Tensor) -> torch.Tensor:
    """Convert the TP-``Replicate`` multimodal stream to the decoder residual layout.

    The residual layout is ``residual_activation_placement``: TP-``Shard(0)``
    under sequence parallelism, TP-``Invariant`` otherwise. Multimodal models
    gather the token embeddings to TP-``Replicate`` with
    ``maybe_gather_tp_input`` so the vision scatter can write any position;
    this undoes it afterwards. ``Replicate -> Shard(0)`` under sequence
    parallelism is a local slice, and ``Replicate -> Invariant`` otherwise is a
    type change; neither communicates in forward or backward. Returns ``x_TD``
    unchanged without TP.
    """
    tp_group = spmd_mesh_group(MeshAxisName.TP)
    if tp_group is None:
        return x_TD
    return spmd.redistribute(
        x_TD,
        tp_group,
        src=spmd.R,
        dst=spmd.S(0) if spmd_dense_sp_enabled() else spmd.I,
        backward_options={"op_dtype": x_TD.dtype},
    )
