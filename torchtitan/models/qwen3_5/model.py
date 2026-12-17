# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import spmd_types as spmd
import torch
import torch_remat as remat
from spmd_types import SpmdType
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import local_compile, LocalCompileConfig
from torchtitan.distributed.parallelism_context import MeshAxisName, ParallelismContext
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    invariant_to_replicate,
    spmd_local_context,
)
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.attention import (
    Attention,
    AttentionMetadata,
    AttentionMetadataMap,
    FlexAttentionMetadata,
    local_head_split,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.decoder_sharding import (
    decoder_input_sharding,
    loss_kwarg_sharding,
    token_id_placement,
)
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.mtp import MTPDecoder
from torchtitan.models.common.multimodal import (
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    build_vision_bank_indices,
    gather_vision_embeds,
    get_vision_positions,
    MultimodalModel,
    replicate_to_residual,
    scatter_vision_embeds,
)
from torchtitan.models.common.norm import residual_sum_and_norm
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding

from .rope import MRoPE
from .state_dict_adapter import Qwen35StateDictAdapter
from .vision_encoder import Qwen35VisionEncoder

# Shape suffixes:
# T = packed tokens, D = model dimension, C = projection channels,
# H = attention heads,
# K = query/key head dimension, V = value head dimension,
# R = rotary dimension, P = non-rotary dimension.


class OffsetRMSNorm(Module):
    """RMSNorm with offset: ``(1 + weight) * norm(x)``.

    Weight is zero-initialized so the norm starts as identity-scaled.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        eps: float = 1e-6

    def __init__(self, config: Config):
        super().__init__()
        self.eps = config.eps
        self.weight = nn.Parameter(torch.empty(config.dim))

    @local_compile(
        "offset_rmsnorm", is_batch_invariant=False, is_bitwise=False, recompile_limit=16
    )
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Upcast to float32 for numerical stability in pow/rsqrt
        input_dtype = input.dtype
        input = input.float()
        variance = input.pow(2).mean(-1, keepdim=True)
        input = input * torch.rsqrt(variance + self.eps)
        return ((1.0 + self.weight.float()) * input).to(input_dtype)


class Qwen35Attention(Attention):
    """Full attention with output gating and partial RoPE for Qwen3.5.

    Differences from GQAttention:
    - wq is 2x wider: produces both query and sigmoid gate
    - Partial RoPE: only first ``rotary_dim`` elements get RoPE
    - Output gating: ``attn_output * sigmoid(gate)`` before ``wo``
    - QK norm uses OffsetRMSNorm

    Uses separate ``wq``/``wk``/``wv`` instead of the common fused ``qkv_linear``
    (so this subclasses ``Attention``, not ``GQAttention``): the 2x-wide,
    gated ``wq`` doesn't fit a fused QKV projection that TP-shards by head.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        n_kv_heads: int
        head_dim: int
        rotary_dim: int
        rope: MRoPE.Config
        wq: Linear.Config
        wk: Linear.Config
        wv: Linear.Config
        wo: Linear.Config
        q_norm: OffsetRMSNorm.Config
        k_norm: OffsetRMSNorm.Config

        def flops(self, positions: torch.Tensor) -> int:
            from torchtitan.models.common.flops import quadratic_attention_flops

            # A causal query at document position p attends to p + 1 keys.
            return quadratic_attention_flops(
                num_heads=self.n_heads,
                qk_head_dim=self.head_dim,
                v_head_dim=self.head_dim,
                num_keys=positions + 1,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.enable_gqa = self.n_heads > self.n_kv_heads

        self.wq = config.wq.build()
        self.wk = config.wk.build()
        self.wv = config.wv.build()
        self.wo = config.wo.build()

        self.rope = config.rope.build()

        self.q_norm = config.q_norm.build()
        self.k_norm = config.k_norm.build()

        self.scaling = self.head_dim**-0.5

        self.inner_attention = config.inner_attention.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The query, key, and value projections all consume x. Gather once
        # at their common attention boundary.
        x_TD = maybe_gather_tp_input(self, x_TD)

        # wq is 2x wider: produces query + gate
        xq_gate_THC = local_head_split(self.wq(x_TD), self.head_dim * 2, cp_shard_dim=0)
        xq_THK, gate_THV = xq_gate_THC.chunk(2, dim=-1)
        xk_THK = local_head_split(self.wk(x_TD), self.head_dim, cp_shard_dim=0)
        xv_THV = local_head_split(self.wv(x_TD), self.head_dim, cp_shard_dim=0)

        # QK norm (before RoPE). The norms read the wq and wk projection outputs
        # with bare ops.
        remat.recompute_needs_tensor(xq_THK, xk_THK)
        xq_THK = self.q_norm(xq_THK)
        xk_THK = self.k_norm(xk_THK)

        xq_THK, xk_THK = self._partial_rope(xq_THK, xk_THK, positions)

        out_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            xq_THK,
            xk_THK,
            xv_THV,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=self.enable_gqa,
        )
        # The output gating reads the inner_attention and wq gate outputs with bare
        # ops.
        remat.recompute_needs_tensor(out_THV, gate_THV)
        out_TD = self._apply_output_gate(out_THV, gate_THV)
        return self.wo(out_TD)

    @staticmethod
    @local_compile("attn_output_gate", is_batch_invariant=True, is_bitwise=False)
    def _apply_output_gate(
        out_THV: torch.Tensor, gate_THV: torch.Tensor
    ) -> torch.Tensor:
        """Gate the attention output and flatten heads into the feature dim.

        ``reshape`` replaces the explicit ``contiguous()`` that ``view`` needed:
        the inner attention output is not always contiguous.
        """
        return (out_THV * torch.sigmoid(gate_THV)).reshape(out_THV.shape[0], -1)

    # TODO: consider moving this to rope directly.
    # TODO: enable combo_kernels once Inductor checks its 51.2M-element limit at
    # runtime instead of the compile-time size hint (dynamic T regresses prefill).
    @local_compile("partial_rope", is_batch_invariant=True, is_bitwise=False)
    def _partial_rope(
        self,
        xq_THK: torch.Tensor,
        xk_THK: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to the first ``rotary_dim`` channels of each head; keep the rest."""
        assert self.rotary_dim <= self.head_dim
        xq_THR, xq_THP = (
            xq_THK[..., : self.rotary_dim],
            xq_THK[..., self.rotary_dim :],
        )
        xk_THR, xk_THP = (
            xk_THK[..., : self.rotary_dim],
            xk_THK[..., self.rotary_dim :],
        )
        xq_THR, xk_THR = self.rope(xq_THR, xk_THR, positions)
        xq_THK = torch.cat([xq_THR, xq_THP], dim=-1)
        xk_THK = torch.cat([xk_THR, xk_THP], dim=-1)
        return xq_THK, xk_THK


class Qwen35TransformerBlock(TransformerBlock):
    """Hybrid transformer block for Qwen3.5.

    Each layer uses either full attention (Qwen35Attention) or linear
    attention (GDN), determined by the attention config type.
    Both types share the same FFN/MoE structure.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        self.full_attn = isinstance(config.attention, Qwen35Attention.Config)
        self.attention = config.attention.build()

        self.feed_forward = config.feed_forward.build()

        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: AttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_TD = self.attention_norm(x_TD)
        if self.full_attn:
            h_TD = self.attention(h_TD, attention_metadata, positions)
        else:
            h_TD = self.attention(h_TD, attention_metadata)
        # The residual add reads the attention output with bare ops.
        remat.recompute_needs_tensor(h_TD)
        x_TD, h_TD = residual_sum_and_norm(x_TD, h_TD, self.ffn_norm)
        if isinstance(self.feed_forward, MoE):
            h_TD = self.feed_forward(
                h_TD,
                padding_mask_T=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            h_TD = self.feed_forward(h_TD)
        # Trailing add, always saved: it saves nothing for backward, so replay skips
        # it and its inputs need no persisting, matching checkpoint early stop.
        return remat.region(
            torch.add, self.remat_region_name("ffn_residual"), recompute=False
        )(x_TD, h_TD)


class Qwen35MTPBlock(Qwen35TransformerBlock):
    """Qwen3.5's multi-token prediction (MTP) block: a full-attention block over the
    next token's embedding fused with the decoder's hidden state.

        h   = fc(cat(pre_fc_norm_embedding(embed(token[t + 1])), pre_fc_norm_hidden(hidden[t])))
        out = norm(block(h))    # lm_head(out) predicts token[t + 2]; out is the next depth's hidden

    ``hidden`` is the decoder's output after its final norm, as in vLLM's ``Qwen3_5MTP``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35TransformerBlock.Config):
        pre_fc_norm_embedding: OffsetRMSNorm.Config
        pre_fc_norm_hidden: OffsetRMSNorm.Config
        fc: Linear.Config
        norm: OffsetRMSNorm.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.pre_fc_norm_embedding = config.pre_fc_norm_embedding.build()
        self.pre_fc_norm_hidden = config.pre_fc_norm_hidden.build()
        self.fc = config.fc.build()
        self.norm = config.norm.build()

    def forward(  # pyrefly: ignore [bad-param-name-override]
        self,
        embed_TD: torch.Tensor,
        hidden_TD: torch.Tensor,
        attention_metadata: AttentionMetadata | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_TD = self.fc(
            torch.cat(
                [
                    self.pre_fc_norm_embedding(embed_TD),
                    self.pre_fc_norm_hidden(hidden_TD),
                ],
                dim=-1,
            )
        )
        return self.norm(super().forward(h_TD, attention_metadata, positions))


class Qwen35Model(MTPDecoder):
    """Qwen3.5 language model with hybrid attention.

    Key architectural features:
    - Hybrid attention: 75% GatedDeltaNet (linear) + 25% full attention
    - Output gating on full attention: ``attn_out * sigmoid(gate)``
    - Partial RoPE: only first ``rotary_dim`` elements get positional encoding
    - OffsetRMSNorm: ``(1 + weight) * norm(x)`` with zero-init weight
    - MoE variant: routed experts + shared expert with sigmoid gate

    ``Qwen35MultimodalModel`` adds the vision encoder.

    ``mtp_layers`` (``build_model_config(..., num_mtp_layers=1)``) hold the checkpoint's
    MTP block, for speculative decoding to draft with. The forward does not run them,
    and they are frozen at the checkpoint's weights.
    """

    state_dict_adapter_cls = Qwen35StateDictAdapter
    mtp_layers: ModuleList[Qwen35MTPBlock]  # pyrefly: ignore [bad-override]

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        from torchtitan.models.common.aux_loss import register_aux_loss_zero_hook
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)
        register_aux_loss_zero_hook(optimizers, model_parts, parallelism_context)

    @dataclass(kw_only=True, slots=True)
    class Config(MTPDecoder.Config):
        # pyrefly: ignore [bad-override]
        layers: list[Qwen35TransformerBlock.Config]
        # pyrefly: ignore [bad-override]
        mtp_layers: list[Qwen35MTPBlock.Config] = field(default_factory=list)
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=[
                    "loss",
                    "fused_binary_activation",
                    "gated_rmsnorm",
                    "gdn_split_in_proj",
                    "offset_rmsnorm",
                    "partial_rope",
                    "shared_expert_gate",
                    "fp32_to_bf16_split",
                    "attn_output_gate",
                    "gdn_gate",
                    "score_scale",
                    "residual_sum_and_norm",
                ]
            )
        )

    def __init__(self, config: Config):
        from torchtitan.distributed.spmd_types import spmd_mesh_size

        tp = spmd_mesh_size("tp")
        if tp > 1:
            delta_net = next(
                (
                    layer.attention
                    for layer in config.layers
                    if isinstance(layer.attention, GDN.Config)
                ),
                None,
            )
            if delta_net is not None:
                num_key_heads = delta_net.n_key_heads
                num_value_heads = delta_net.n_heads
                if num_key_heads % tp != 0 or num_value_heads % tp != 0:
                    raise ValueError(
                        f"tensor parallel degree ({tp}) must divide "
                        f"num_key_heads ({num_key_heads}) and "
                        f"num_value_heads ({num_value_heads})."
                    )
        super().__init__(config)
        # TODO: train the MTP layers once Qwen3.5 has an MTP forward and loss (see
        # torchtitan/models/common/mtp.py); until then weight syncs leave them out.
        self.mtp_layers.requires_grad_(False)

    def _reject_mtp_training(self) -> None:
        """Training runs ``preprocess_inputs``; the RL generator doesn't."""
        if self.mtp_layers:
            raise ValueError(
                "Qwen3.5 MTP layers are for drafting only: the training forward "
                "doesn't run them and there is no MTP loss yet"
            )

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
        self._reject_mtp_training()
        return super().preprocess_inputs(
            input_dict,
            parallelism_context=parallelism_context,
            parallelism=parallelism,
            max_num_documents=max_num_documents,
            global_routing_token_counts=global_routing_token_counts,
            **kwargs,
        )


class Qwen35MultimodalModel(Qwen35Model, MultimodalModel):
    """Qwen3.5 with its vision encoder.

    MRoPE: 3D (temporal/height/width) position IDs for multimodal batches;
    text batches use the plain 1D positions.

    MRoPE positions (shape ``(num_tokens, 3)``) are built by the dataloader as
    ``mrope_positions``. After building the attention masks from the 2D
    ``positions``, ``preprocess_inputs`` picks which one the RoPE layers see:
    ``mrope_positions`` when present (multimodal), else the 2D ``positions`` --
    the chosen tensor overwrites the single ``positions`` input. This keeps RoPE
    consistent across every pipeline stage even though the raw vision inputs
    (``pixel_values``/``grid_thw``) only reach the first stage. The per-layer
    MRoPE dispatches on the position rank.

    Forward pass flow::

        forward(tokens, pixel_values, grid_thw, positions, ...)
          |
          +- _prepare_multimodal_embeds
          |    +- tok_embeddings(tokens)            -> text embeddings
          |    +- get_vision_embeds(pixel_values)   -> vision embeddings
          |    |    +- vision_encoder(pixel_values) -> merge patches
          |    +- get_vision_positions              -> locate vision regions
          |    +- scatter_vision_embeds             -> scatter into text sequence
          |
          +- transformer layers (hybrid), each given ``positions`` (3D or 2D)
               +- for each layer:
                    +- full attention (every Nth):  QK-norm -> partial RoPE -> SDPA -> gate
                    |    (the layer's MRoPE builds the cos/sin cache from positions)
                    +- GatedDeltaNet (others):      Conv1d -> gated delta rule -> gated norm
    """

    multimodal_encoder_fqns = ("vision_encoder",)
    pipeline_first_stage_module_fqns = ("vision_encoder",)
    uses_mrope_positions = True

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35Model.Config, MultimodalModel.Config):
        vision_encoder: Qwen35VisionEncoder.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        global_routing_token_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]:
        """Build masks, CP-shard, SPMD-wrap (+ deltanet annotation), and return."""
        del kwargs
        self._reject_mtp_training()
        loss_kwargs = input_dict.pop("loss_kwargs", {})
        padding_mask = input_dict.get("padding_mask", None)

        # Attention masks are built from the 1D ``positions``.
        positions = input_dict.get("positions")
        if positions is not None:
            input_dict["attention_metadata"] = self._get_attention_metadata(
                positions=positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
            )

        if parallelism_context.cp_enabled and self.tok_embeddings is not None:
            special_tokens = input_dict.get("special_tokens")
            pixel_values = input_dict.get("pixel_values")
            # Under CP, give each token its row in the image embeddings by counting the
            # placeholder tokens (a block of rows per placeholder run, in order), unless the
            # batch provides the rows: the RL training batch builder encodes each distinct
            # image once and points every run that shows it at the same rows, which counting
            # would not.
            if (
                pixel_values is not None
                and "image_vision_bank_indices_T" not in input_dict
            ):
                if special_tokens is None or "image_id" not in special_tokens:
                    raise ValueError(
                        "pixel_values require special_tokens with an 'image_id' entry."
                    )
                input_dict["image_vision_bank_indices_T"] = build_vision_bank_indices(
                    input_dict["input"],
                    placeholder_id=special_tokens["image_id"],
                )
            pixel_values_videos = input_dict.get("pixel_values_videos")
            if pixel_values_videos is not None:
                if special_tokens is None or "video_id" not in special_tokens:
                    raise ValueError(
                        "pixel_values_videos require special_tokens with a "
                        "'video_id' entry."
                    )
                input_dict["video_vision_bank_indices_T"] = build_vision_bank_indices(
                    input_dict["input"],
                    placeholder_id=special_tokens["video_id"],
                )

        input_shardings = {
            **decoder_input_sharding(),
            **multimodal_input_sharding(),
        }
        for name in (
            "image_vision_bank_indices_T",
            "video_vision_bank_indices_T",
        ):
            if name in input_dict:
                input_shardings[name] = token_id_placement()

        # RoPE uses the 3D MRoPE positions when present (multimodal), else the
        # same 2D positions. Collapse both into the single ``positions`` input.
        mrope_positions = input_dict.pop("mrope_positions", None)
        if mrope_positions is None:
            rope_positions = positions
        else:
            rope_positions = mrope_positions
            # MRoPE positions fold to ``(tokens, 3)`` (2D); replicate the
            # trailing component axis instead of the 1D token layout.
            input_shardings["positions"] = SpmdType(
                {
                    MeshAxisName.DP: spmd.V,
                    MeshAxisName.CP: spmd.V,
                    MeshAxisName.TP: spmd.R,
                },
                partition_spec=spmd.PartitionSpec(
                    (MeshAxisName.DP, MeshAxisName.CP), None
                ),
            )
        assert rope_positions is not None, (
            "Qwen3.5 needs RoPE positions: the batch must provide "
            "'positions' or 'mrope_positions'."
        )
        input_dict["positions"] = rope_positions
        input_shardings.update(
            loss_kwarg_sharding(loss_kwargs, input_shardings["labels"])
        )
        input_dict.update(loss_kwargs)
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
        inputs = input_dict.pop("input")
        labels = input_dict.pop("labels")
        if any(
            isinstance(layer.feed_forward, MoE.Config) for layer in self.config.layers
        ):
            input_dict["aux_loss_denominators"] = global_routing_token_counts
        return inputs, labels, input_dict, loss_kwargs

    def get_vision_embeds(
        self,
        pixel_values: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the vision encoder and return packed embeddings with token counts.

        Args:
            pixel_values: Packed patches ``(total_num_patches, patch_dim)``.
            grid_thw: Grid dimensions (num_items, 3) for [t, h, w]

        Returns:
            vision_embeds: Packed vision embeddings ``(total_tokens, dim)``.
            num_tokens_per_item: (num_items,) actual token count per item
        """
        pixel_values = pixel_values.to(self.vision_encoder.patch_embed.weight.dtype)
        vision_embeds = self.vision_encoder(pixel_values, grid_thw=grid_thw)

        merge_unit = self.vision_encoder.spatial_merge_unit
        num_tokens_per_item = grid_thw.prod(-1) // merge_unit

        return vision_embeds, num_tokens_per_item

    def _prepare_multimodal_embeds(
        self,
        tokens: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None,
        pixel_values_videos: torch.Tensor | None,
        grid_thw: torch.Tensor | None,
        grid_thw_videos: torch.Tensor | None,
        special_tokens: dict[str, int] | None,
        image_vision_bank_indices_T: torch.Tensor | None,
        video_vision_bank_indices_T: torch.Tensor | None,
    ) -> torch.Tensor:
        """Embed tokens, run vision encoder, scatter vision into text.

        Args:
            tokens: Input token IDs ``(num_tokens,)``.
            pixel_values: Image patches or None
            pixel_values_videos: Video patches or None
            grid_thw: Grid dimensions for images or None
            grid_thw_videos: Grid dimensions for videos or None
            special_tokens: Special token definitions
            image_vision_bank_indices_T: Each local token's row in the image embeddings,
                -1 for text; built from placeholders under CP, or provided by the batch
                (several placeholder runs may share rows). None: placed by special_tokens.
            video_vision_bank_indices_T: Same for videos.

        Returns:
            ``(num_tokens, dim)`` embeddings with vision tokens scattered in.
        """
        inputs_embeds = self.tok_embeddings(tokens)
        # The vision scatter writes arbitrary positions, so every TP rank needs
        # the full sequence.
        inputs_embeds = maybe_gather_tp_input(self.tok_embeddings, inputs_embeds)

        # TODO: Configure the job-wide modality set from the dataset so
        # single-modality jobs can avoid the second encoder call.
        image_is_dummy = pixel_values is None or grid_thw is None
        if image_is_dummy:
            grid_size = self.vision_encoder.spatial_merge_size
            pixel_values, grid_thw = build_dummy_vision_inputs(
                patch_dim=self.vision_encoder.patch_embed.in_features,
                grid_thw=(1, grid_size, grid_size),
                device=inputs_embeds.device,
            )
        vision_embeds, num_tokens = self.get_vision_embeds(
            pixel_values, grid_thw=grid_thw
        )
        # The encoder output is TP- and CP-invariant; the decoder consumes it in
        # TP-sharded computation on CP-sharded tokens, so its gradient is summed
        # across both. Converting TP first reduces CP first in backward.
        vision_embeds = invariant_to_replicate(vision_embeds, MeshAxisName.TP)
        vision_embeds = invariant_to_replicate(vision_embeds, MeshAxisName.CP)
        if image_is_dummy:
            inputs_embeds = add_zero_vision_dependency(inputs_embeds, vision_embeds)
        else:
            if image_vision_bank_indices_T is not None:
                inputs_embeds = gather_vision_embeds(
                    inputs_embeds,
                    vision_bank_VD=vision_embeds,
                    vision_bank_indices_T=image_vision_bank_indices_T,
                )
            else:
                if special_tokens is None:
                    raise ValueError("special_tokens is required for image inputs")
                image_positions = get_vision_positions(
                    tokens, num_tokens, special_tokens["image_id"]
                )
                if image_positions:
                    inputs_embeds = scatter_vision_embeds(
                        inputs_embeds,
                        vision_embeds=vision_embeds,
                        vision_positions=image_positions,
                    )

        video_is_dummy = pixel_values_videos is None or grid_thw_videos is None
        if video_is_dummy:
            grid_size = self.vision_encoder.spatial_merge_size
            pixel_values_videos, grid_thw_videos = build_dummy_vision_inputs(
                patch_dim=self.vision_encoder.patch_embed.in_features,
                grid_thw=(1, grid_size, grid_size),
                device=inputs_embeds.device,
            )
        vision_embeds, num_tokens = self.get_vision_embeds(
            pixel_values_videos, grid_thw=grid_thw_videos
        )
        vision_embeds = invariant_to_replicate(vision_embeds, MeshAxisName.TP)
        vision_embeds = invariant_to_replicate(vision_embeds, MeshAxisName.CP)
        if video_is_dummy:
            inputs_embeds = add_zero_vision_dependency(inputs_embeds, vision_embeds)
        else:
            if video_vision_bank_indices_T is not None:
                inputs_embeds = gather_vision_embeds(
                    inputs_embeds,
                    vision_bank_VD=vision_embeds,
                    vision_bank_indices_T=video_vision_bank_indices_T,
                )
            else:
                if special_tokens is None:
                    raise ValueError("special_tokens is required for video inputs")
                video_positions = get_vision_positions(
                    tokens, num_tokens, special_tokens["video_id"]
                )
                if video_positions:
                    inputs_embeds = scatter_vision_embeds(
                        inputs_embeds,
                        vision_embeds=vision_embeds,
                        vision_positions=video_positions,
                    )

        return inputs_embeds

    def forward(  # pyrefly: ignore [bad-override]
        self,
        tokens: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        grid_thw_videos: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        positions: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        special_tokens: dict[str, int] | None = None,
        image_vision_bank_indices_T: torch.Tensor | None = None,
        video_vision_bank_indices_T: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        with spmd_local_context("dp"):
            if self.tok_embeddings is not None:
                x = self._prepare_multimodal_embeds(
                    tokens,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    grid_thw=grid_thw,
                    grid_thw_videos=grid_thw_videos,
                    special_tokens=special_tokens,
                    image_vision_bank_indices_T=image_vision_bank_indices_T,
                    video_vision_bank_indices_T=video_vision_bank_indices_T,
                )
            else:
                x = tokens

        if spmd.is_type_checking():
            spmd.assert_type(
                x,
                {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R},
                spmd.PartitionSpec(("dp", "cp"), None),
            )
        if self.tok_embeddings is not None:
            x = replicate_to_residual(x)

        # ``positions`` is 3D MRoPE (batch, seq, 3) for multimodal batches and
        # 2D (batch, seq) for text; ``preprocess_inputs`` resolved which one to
        # forward. The per-layer MRoPE dispatches on rank.
        return self.forward_embeddings(
            x,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )
