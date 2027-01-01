# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Homogeneous-width experts with shared, packed self-attention."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, create_mask

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.context_parallel import cp_all_gather_tensors
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    spmd_local_context,
)
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.attention import Attention
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
    CPInnerAttention,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import (
    loss_kwarg_sharding,
    replicated_activation_placement,
)
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.common.linear import GroupedLinear, Linear, maybe_gather_tp_input
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import RoPE

from ..infra.parallelize import apply_fsdp, input_shardings, reduce_tp_output
from .attention_mask import build_attention_mask, count_attention_pairs

# T = packed tokens, R = the same tokens grouped by modality, E = modalities,
# D = model width, H = heads, K = head width, F = FFN width, O = output features.


@dataclass(frozen=True, slots=True)
class Dispatch:
    sort_idx: torch.Tensor
    unsort_idx: torch.Tensor
    sorted_ids: torch.Tensor
    offsets: torch.Tensor


def build_dispatch(modality_ids: torch.Tensor, *, num_modalities: int) -> Dispatch:
    """Group once. Empty experts have repeated end offsets, including at the edges."""
    if modality_ids.ndim != 1 or modality_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a 1D tensor of integer modality IDs")
    ids_T = modality_ids.long()
    sorted_ids_R, sort_idx = ids_T.sort(stable=True)
    unsort_idx = torch.empty_like(sort_idx).scatter_(
        0, sort_idx, torch.arange(ids_T.numel(), device=ids_T.device)
    )
    # bincount's output size depends on the maximum ID, even with minlength.
    counts_E = ids_T.new_zeros(num_modalities, dtype=torch.int32)
    counts_E.scatter_add_(0, ids_T, torch.ones_like(ids_T, dtype=torch.int32))
    return Dispatch(
        sort_idx, unsort_idx, sorted_ids_R, counts_E.cumsum(0, dtype=torch.int32)
    )


def _reorder(rows: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    # Permuting only local tokens preserves both the token and feature shards.
    with spmd.local():
        result = rows.index_select(0, index)
        if spmd.is_type_checking():
            spmd.assert_type_like(result, rows)
    return result


class ModalityLinear(GroupedLinear):
    @dataclass(kw_only=True, slots=True)
    class Config(GroupedLinear.Config):
        pass

    def forward(self, input: torch.Tensor, *, dispatch: Dispatch) -> torch.Tensor:
        if input.device.type != "cpu" and input.dtype == torch.bfloat16:
            return super().forward(input, dispatch.offsets)
        # A fixed-size fallback for CPU and fp32. Select activations rather
        # than materializing a [tokens, out, in] copy of the weights.
        out_REO = F.linear(input, self.weight.flatten(0, 1)).unflatten(
            1, (self.group_size, -1)
        )
        index_R = dispatch.sorted_ids
        return out_REO.gather(
            1, index_R[:, None, None].expand(-1, 1, out_REO.size(-1))
        ).squeeze(1)


class ModalityNorm(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_modalities: int

    def __init__(self, config: Config):
        super().__init__()
        self.rms = RMSNorm.Config(
            normalized_shape=config.dim, elementwise_affine=False
        ).build()
        self.weight = nn.Parameter(torch.empty(config.num_modalities, config.dim))

    def forward(self, input: torch.Tensor, *, dispatch: Dispatch) -> torch.Tensor:
        # Repeated index_select indices accumulate with low-precision atomic
        # adds on CUDA. Sum each modality's gradients in fp32 on TP replicas.
        scale = F.embedding(dispatch.sorted_ids, self.weight.float())
        return self.rms(input) * scale.to(self.weight.dtype)


class MoTAttention(Attention):
    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        head_dim: int
        qkv: ModalityLinear.Config
        wo: ModalityLinear.Config
        rope: RoPE.Config

    def __init__(self, config: Config):
        super().__init__()
        self.head_dim = config.head_dim
        self.qkv = config.qkv.build()
        self.wo = config.wo.build()
        self.rope = config.rope.build()
        self.inner_attention = config.inner_attention.build()

    def forward(
        self,
        x_RD: torch.Tensor,
        *,
        dispatch: Dispatch,
        positions: torch.Tensor,
        mask: torch.Tensor | BlockMask,
    ) -> torch.Tensor:
        qkv_RO = self.qkv(maybe_gather_tp_input(self, x_RD), dispatch=dispatch)
        # Contiguous TP slices contain whole (Q, K, V) triples for local heads.
        qkv_TO = _reorder(qkv_RO, dispatch.unsort_idx)
        with spmd.local():
            qkv_TH3K = qkv_TO.view(qkv_TO.size(0), -1, 3, self.head_dim)
            if spmd.is_type_checking():
                spmd.assert_type(
                    qkv_TH3K, spmd.V, spmd.PartitionSpec(("dp", "cp"), "tp", None, None)
                )
        q_THK, k_THK, v_THK = qkv_TH3K.unbind(2)
        q_THK, k_THK = self.rope(q_THK, k_THK, positions)
        if isinstance(mask, BlockMask):
            # Triton's dot product needs at least 16 features. Pad after RoPE
            # and scale the scores using the original head width.
            if self.head_dim < 16:
                pad = (0, 16 - self.head_dim)
                out_THK = self.inner_attention(
                    F.pad(q_THK, pad),
                    F.pad(k_THK, pad),
                    F.pad(v_THK, pad),
                    attention_metadata=mask,
                    scale=self.head_dim**-0.5,
                )[..., : self.head_dim]
            else:
                out_THK = self.inner_attention(
                    q_THK, k_THK, v_THK, attention_metadata=mask
                )
        else:
            if isinstance(self.inner_attention, AllGatherKVFlexInnerAttention):
                k_THK, v_THK = cp_all_gather_tensors(
                    (k_THK, v_THK), reduce_dtype=self.inner_attention.reduce_dtype
                )
            with spmd.local():
                out_THK = F.scaled_dot_product_attention(
                    q_THK.transpose(0, 1),
                    k_THK.transpose(0, 1),
                    v_THK.transpose(0, 1),
                    attn_mask=mask,
                ).transpose(0, 1)
                if spmd.is_type_checking():
                    spmd.assert_type_like(out_THK, q_THK)
        out_RD = _reorder(out_THK.flatten(1), dispatch.sort_idx)
        return reduce_tp_output(self.wo(out_RD, dispatch=dispatch))


class MoTFeedForward(FeedForward):
    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        w1: ModalityLinear.Config
        w2: ModalityLinear.Config
        w3: ModalityLinear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.w1 = config.w1.build()
        self.w2 = config.w2.build()
        self.w3 = config.w3.build()
        self.activation = SwiGLU.Config().build()

    def forward(self, x_RD: torch.Tensor, *, dispatch: Dispatch) -> torch.Tensor:
        x_RD = maybe_gather_tp_input(self, x_RD)
        gate_RF = self.w1(x_RD, dispatch=dispatch)
        up_RF = self.w3(x_RD, dispatch=dispatch)
        hidden_RF = self.activation(torch.stack((gate_RF, up_RF), dim=1))
        return reduce_tp_output(self.w2(hidden_RF, dispatch=dispatch))


class MoTBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        self.attention_norm = config.attention_norm.build()
        self.attention = config.attention.build()
        self.ffn_norm = config.ffn_norm.build()
        self.feed_forward = config.feed_forward.build()

    def forward(
        self,
        x_RD: torch.Tensor,
        *,
        dispatch: Dispatch,
        positions: torch.Tensor,
        mask: torch.Tensor | BlockMask,
    ) -> torch.Tensor:
        h_RD = x_RD + self.attention(
            self.attention_norm(x_RD, dispatch=dispatch),
            dispatch=dispatch,
            positions=positions,
            mask=mask,
        )
        return h_RD + self.feed_forward(
            self.ffn_norm(h_RD, dispatch=dispatch), dispatch=dispatch
        )


class MoTDecoder(Decoder):
    """Return packed text logits and continuous predictions at every token."""

    _apply_fsdp = apply_fsdp

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        latent_in: Linear.Config
        latent_out: Linear.Config
        norm: ModalityNorm.Config

        @property
        def num_modalities(self) -> int:
            return self.norm.num_modalities

        def __post_init__(self) -> None:
            Decoder.Config.__post_init__(self)
            if self.num_modalities < 2 or not self.layers:
                raise ValueError(
                    "This decoder needs at least two modalities and one layer"
                )

        def get_parameter_counts(self, model: Module) -> tuple[int, int]:
            total = sum(p.numel() for p in model.parameters())
            expert = sum(
                p.numel() for m in (model.layers, model.norm) for p in m.parameters()
            )
            return total, total - expert + expert // self.num_modalities

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            # Positions alone cannot describe bidirectional or private spans.
            all_experts = active_parameter_flops_per_token(
                model, excluded_submodules=excluded_submodules
            )
            shared = active_parameter_flops_per_token(
                model,
                excluded_submodules=(*excluded_submodules, model.layers, model.norm),
            )
            per_token = shared + (all_experts - shared) // self.num_modalities

            def estimate(batch: Mapping[str, Any]) -> int:
                tokens, pairs = count_attention_pairs(
                    batch["doc_ids"],
                    batch["split_ids"],
                    batch["split_modes"],
                    padding_mask=batch.get("padding_mask"),
                )
                return per_token * tokens + 12 * self.dim * len(self.layers) * pairs

            return estimate

    def __init__(self, config: Config):
        super().__init__(config)
        self.latent_in = config.latent_in.build()
        self.latent_out = config.latent_out.build()
        self._has_frozen_experts = False

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        # Sharding replaces parameters and would silently drop registered hooks.
        if self._has_frozen_experts:
            raise ValueError("Expert gradient masking requires unsharded training")
        super()._parallelize(parallelism_context)

    def freeze_modality(self, modality_id: int) -> None:
        """Mask one expert's gradients for unsharded training without weight decay."""
        if self._parallelized or not 0 <= modality_id < self.config.num_modalities:
            raise ValueError("Expected a valid modality on an unsharded decoder")

        def mask_gradient(grad):
            masked = grad.clone()
            masked[modality_id].zero_()
            return masked

        for module in (self.layers, self.norm):
            for param in module.parameters():
                param.register_hook(mask_gradient)
        self._has_frozen_experts = True

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        **kwargs: Any,
    ):
        """Create the global mask before CP permutes or partitions the pack."""
        loss_kwargs = input_dict.pop("loss_kwargs", {})
        # A loss may need its own modality_ids or padding_mask. Keep its
        # selectors separate while all tensors follow the same CP permutation.
        # The loss uses TP-invariant tensors. Views give them independent
        # SPMD annotations even when they reuse TP-replicated model inputs.
        loss_inputs = {
            f"loss_kwargs.{key}": value.view_as(value)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in loss_kwargs.items()
        }
        labels = input_dict["labels"]
        if isinstance(labels, torch.Tensor):
            input_dict["labels"] = labels.view_as(labels)
        layouts = input_shardings()
        layouts.update(loss_kwarg_sharding(loss_inputs, layouts["labels"]))
        input_dict.update(loss_inputs)
        if parallelism_context.cp_enabled:
            backend = type(self.layers["0"].attention.inner_attention)
            block_size = self.config.layers[0].attention.inner_attention.block_size
            if not issubclass(backend, CPInnerAttention):
                raise ValueError("CP requires a context-parallel FlexAttention backend")
            input_dict["attention_metadata"] = {
                backend: build_attention_mask(
                    input_dict["doc_ids"],
                    input_dict["split_ids"],
                    input_dict["split_modes"],
                    padding_mask=input_dict.get("padding_mask"),
                    block_size=block_size,
                )
            }
            input_dict = self._cp_shard(
                input_dict, layouts, parallelism_context, parallelism
            )
        input_dict = annotate_input_spmd_types(parallelism_context, input_dict, layouts)
        loss_kwargs = {key: input_dict.pop(f"loss_kwargs.{key}") for key in loss_kwargs}
        return (
            input_dict.pop("input"),
            input_dict.pop("labels"),
            input_dict,
            loss_kwargs,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        latents: torch.Tensor,
        positions: torch.Tensor,
        modality_ids: torch.Tensor,
        doc_ids: torch.Tensor,
        split_ids: torch.Tensor,
        split_modes: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        attention_metadata: dict[type, BlockMask] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            tokens.ndim != 1
            or any(
                value.shape != tokens.shape
                for value in (positions, modality_ids, doc_ids, split_ids, split_modes)
            )
            or latents.shape != (tokens.size(0), self.latent_in.in_features)
        ):
            raise ValueError("Expected aligned packed tokens, metadata and latent rows")
        if attention_metadata is None:
            if isinstance(self.layers["0"].attention.inner_attention, CPInnerAttention):
                raise ValueError("CP needs the global mask from preprocess_inputs")
            # Each DP rank owns an independent pack.
            with spmd_local_context("dp"):
                mask = build_attention_mask(
                    doc_ids,
                    split_ids,
                    split_modes,
                    padding_mask=padding_mask,
                    block_size=None
                    if tokens.device.type == "cpu"
                    else self.config.layers[0].attention.inner_attention.block_size,
                )
        else:
            mask = attention_metadata[type(self.layers["0"].attention.inner_attention)]
            if tokens.device.type == "cpu":
                # CPU FlexAttention has no backward. Retain the CP hook's
                # local-query/global-key indexing and materialize it once.
                with spmd.no_typecheck():
                    mask = create_mask(
                        mask.mask_mod, 1, 1, *mask.seq_lengths, device=tokens.device
                    )[0, 0]
        if spmd.is_type_checking() and isinstance(mask, torch.Tensor):
            spmd.assert_type(mask, replicated_activation_placement())
        # Sort the tokens owned by this rank, never the global sequence.
        with spmd_local_context("dp", "cp"):
            dispatch = build_dispatch(
                modality_ids, num_modalities=self.config.num_modalities
            )
        text_T = modality_ids == 0
        text_TD = self.tok_embeddings(tokens.masked_fill(~text_T, 0))
        latent_TD = self.latent_in(latents.to(text_TD.dtype))
        h_TD = torch.where(text_T[:, None], text_TD, latent_TD)
        h_RD = _reorder(h_TD, dispatch.sort_idx)
        for layer in self.layers.values():
            h_RD = layer(h_RD, dispatch=dispatch, positions=positions, mask=mask)
        h_TD = _reorder(self.norm(h_RD, dispatch=dispatch), dispatch.unsort_idx)
        return self.lm_head(maybe_gather_tp_input(self.norm, h_TD)), self.latent_out(
            h_TD
        )
