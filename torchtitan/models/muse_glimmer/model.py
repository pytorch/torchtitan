# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import local_compile, LocalCompileConfig
from torchtitan.distributed.parallelism_context import MeshAxisName, ParallelismContext
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    invariant_to_replicate,
    spmd_dense_sp_enabled,
    spmd_local_context,
)
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    AttentionMetadataMap,
    FlexAttentionMetadata,
    GQAttention,
    split_qkv,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import (
    decoder_input_sharding,
    loss_kwarg_sharding,
)
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.multimodal import (
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    build_vision_bank_indices,
    gather_vision_embeds,
    MultimodalModel,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding

from torchtitan.models.muse_spark.vision_encoder import (
    MuseSparkNaViTAdapter,
    NaViTEncoder,
)
from .state_dict_adapter import MuseGlimmerStateDictAdapter


class RMSGainCenterNorm(RMSNorm):
    """RMSNorm whose effective scale is ``weight + gain_center``.

    Pre/post norms initialize ``weight`` to 0 with ``gain_center=1.0``.
    The final output norm initializes ``weight`` to 1 with ``gain_center=0.0``,
    so all of these norms start with unit effective scale.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        gain_center: float

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.gain_center = config.gain_center

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w: torch.Tensor = self.weight + self.gain_center
        return F.rms_norm(input, self.normalized_shape, w, self.eps)


class Attention(GQAttention):
    """Muse Glimmer GQA attention.

    Adds, on top of :class:`GQAttention`:
    - a tuned query scaling applied after q-norm (``scale_query_by``),
    - a sigmoid output gate (``o_gate``).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        scale_query_by: float
        o_gate: Linear.Config | None = None
        # None = global attention (no sliding window) for this layer.
        window_size: int | None = None

        @property
        def sliding_window_size(self) -> int | None:
            # Alias: the vLLM generator wrapper reads ``sliding_window_size`` to
            # configure per-layer paged-attention windows; the flex path uses
            # ``window_size``. Keep both in sync via this alias (mirrors gpt_oss's
            # field name without renaming the flex-path usages).
            return self.window_size

    def __init__(self, config: Config):
        super().__init__(config)
        self.scale_query_by: float = config.scale_query_by
        self.window_size: int | None = config.window_size
        self.o_gate: Linear | None = None
        if config.o_gate is not None:
            self.o_gate = config.o_gate.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # qkv and the output gate both consume x, so gather once at their
        # common attention boundary.
        x_TD = maybe_gather_tp_input(self, x_TD)

        qkv = self.qkv_linear(x_TD)
        xq, xk, xv = self._prepare_query_key_value(qkv, positions)

        output = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            xq,
            xk,
            xv,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=self.enable_gqa,
        )
        # The copy below reads the inner_attention output with bare ops.
        remat.recompute_needs_tensor(output)
        gate = None
        if self.o_gate is not None:
            gate = self.o_gate(x_TD)
            # The gating reads the o_gate projection output with bare ops.
            remat.recompute_needs_tensor(gate)
        return self.wo(self._flatten_attention_output(output, gate))

    # Compiled, the head flatten, sigmoid and gate multiply run as one kernel (eager: 2).
    # emulate_precision_casts rounds the sigmoid to bf16 before the multiply, as eager does.
    # No pointwise autotuning: kernel configs picked by timing can round differently from run to run.
    @local_compile(
        "muse_glimmer_attention_output",
        batch_invariant=True,
        options={
            "emulate_precision_casts": True,
            "triton.autotune_pointwise": False,
        },
    )
    def _flatten_attention_output(
        self, output: torch.Tensor, gate: torch.Tensor | None
    ) -> torch.Tensor:
        """Flatten the attention heads to `[T, n_heads * head_dim]`, times `sigmoid(gate)` if configured."""
        output = output.contiguous().view(output.shape[0], -1)
        if gate is not None:
            output = output * torch.sigmoid(gate)
        return output


    # Same options as GQAttention._prepare_query_key_value, which this overrides.
    @local_compile(
        "qkv_norm_rope",
        batch_invariant=False,
        options={
            "emulate_precision_casts": True,
            "triton.autotune_pointwise": False,
        },
    )
    def _prepare_query_key_value(
        self, qkv: torch.Tensor, positions: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split the packed ``QKVLinear`` output and return q, k, v for attention.

        Norms and RoPE run only if configured.

        query: split -> q_norm -> * scale_query_by -> RoPE (RoPE layers only)
        key:   split -> k_norm -> RoPE (RoPE layers only)
        value: split
        """
        xq, xk, xv = split_qkv(
            qkv,
            heads_per_kv=self.qkv_linear.heads_per_kv,
            head_dim=self.qkv_linear.head_dim,
        )

        if self.q_norm is not None or self.k_norm is not None:
            assert self.q_norm is not None and self.k_norm is not None
            xq = self.q_norm(xq)
            if torch.compiler.is_compiling():
                # emulate_precision_casts rounds scale_query_by to bf16 before the multiply;
                # eager keeps it in fp32. Multiply in fp32 here so both give the same q.
                xq = (xq.float() * self.scale_query_by).to(xq.dtype)
            else:
                # Eager keeps the plain multiply: 1 kernel; the fp32 form launches 3.
                xq = xq * self.scale_query_by

            xk = self.k_norm(xk)

        # iRoPE: RoPE is skipped on NoPE layers (config-driven per layer).
        if self.rope is not None:
            xq, xk = self.rope(xq, xk, positions)

        return xq, xk, xv


# Compiled, each residual site of the block runs as one kernel: the gain-center weight adds,
# the norms and the residual add. Eager runs 5 and 3 kernels. emulate_precision_casts
# rounds the post-norm output to bf16 before the add, as eager does. Outside deterministic
# mode Inductor may time a few reduction configs at the first call; another pick moves under
# 1e-4 of the outputs by one bf16 ulp. Like the other norm regions, this does not pin one.
_compile_residual_norm = local_compile(
    "muse_glimmer_residual_norm",
    batch_invariant=False,
    options={"emulate_precision_casts": True},
)

class MuseGlimmerTransformerBlock(TransformerBlock):
    """Muse Glimmer transformer block with post-norm residuals.

    ``h = x + post_attention_norm(attn(attention_norm(x)))``
    ``out = h + post_ffn_norm(ffn(ffn_norm(h)))``
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        post_attention_norm: RMSNorm.Config
        post_ffn_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        assert isinstance(config.feed_forward, DenseFeedForward.Config)
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.post_attention_norm = config.post_attention_norm.build()
        self.post_ffn_norm = config.post_ffn_norm.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
    ):
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        # post_attention_norm reads the attention output with bare ops.
        remat.recompute_needs_tensor(attn_out)
        h, ffn_input = self._attention_residual(x, attn_out)
        ffn_out = self.feed_forward(ffn_input)
        # Trailing norm and add, always saved: backward keeps only the norm's input (ffn_out)
        # and its [T] rstd, so replay skips both, matching checkpoint early stop.
        return remat.region(
            self._ffn_residual, self.remat_region_name("ffn_residual"), recompute=False
        )(h, ffn_out)

    @_compile_residual_norm
    def _attention_residual(
        self, x: torch.Tensor, attn_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `h = x + post_attention_norm(attn_out)` and `ffn_norm(h)`."""
        h = x + self.post_attention_norm(attn_out)
        return h, self.ffn_norm(h)

    @_compile_residual_norm
    def _ffn_residual(self, h: torch.Tensor, ffn_out: torch.Tensor) -> torch.Tensor:
        """Return `h + post_ffn_norm(ffn_out)`."""
        return h + self.post_ffn_norm(ffn_out)


class SoftCappedLinear(Linear):
    """Output head that applies Muse Glimmer's output multiplier and optional tanh
    soft-cap on top of a plain linear projection.

    Keeping the transform in the ``lm_head`` (rather than in the model's
    ``forward``) means it runs wherever ``lm_head`` runs: the full forward for
    ``CrossEntropyLoss``, or per-chunk inside ``ChunkedLossWrapper`` (which applies
    ``lm_head`` itself after the model returns hidden states). The transform is
    elementwise per logit, so it composes with sequence chunking and vocab
    (loss-parallel) sharding.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        output_multiplier: float = 1.0
        output_soft_cap_temp: float | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.output_multiplier = config.output_multiplier
        self.output_soft_cap_temp = config.output_soft_cap_temp

    # TODO(ruisizhang123): the compiled bwd still computes
    # dz * temp * (1 - tanh^2) * (1/temp) * mult (4 fp32 roundings). A custom
    # autograd.Function bwd (recompute tanh from the saved bf16 logits) can cancel
    # temp * (1/temp) into dz * mult * (1 - tanh^2) (2 roundings).
    @local_compile("muse_glimmer_logit_postprocess", batch_invariant=True)
    def postprocess_logits(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if self.output_soft_cap_temp is not None:
            logits = self.output_soft_cap_temp * torch.tanh(
                logits * self.output_multiplier / self.output_soft_cap_temp
            )
        else:
            logits = logits * self.output_multiplier
        return logits

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.postprocess_logits(super().forward(input))


class EmbeddingWithNorm(Module):
    """Token embedding bundled with a scaleless RMSNorm on the looked-up
    embeddings.

    Bundling keeps the embedding and its norm together as one
    pipeline-relocatable unit, so the norm travels with ``tok_embeddings`` under
    the default PP module split instead of being pruned to ``None``.

    The norm is a sibling child that runs *after* the embedding child so that,
    under TP, it sees the embedding's already-reduced output.
    (``VocabParallelEmbedding`` reduces its ``Partial`` lookup before
    returning, so the norm never normalizes a partial sum.)

    Contrast with :class:`SoftCappedLinear` at the other end of the model. That
    transform is *elementwise per logit*, so it commutes with both vocab
    (loss-parallel) sharding and sequence chunking and can stay fused inside the
    ``lm_head`` wherever it runs. The norm here is the opposite: it *reduces
    across the feature dim*, so it is not valid on a sharded/partial activation
    and must instead be ordered after the embedding's reduction completes. The
    two classes solve composability differently for that reason -- one relies on
    elementwise independence, the other on explicit ordering relative to the
    collective.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        embedding: VocabParallelEmbedding.Config
        norm: RMSNorm.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.embedding = config.embedding.build()
        self.norm = config.norm.build()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.embedding(tokens))


class MuseGlimmerModel(Decoder):
    """Muse Glimmer decoder-only language model.

    ``MuseGlimmerMultimodalModel`` adds the vision stack.

    Args:
        config (MuseGlimmerModel.Config): Model configuration.
    """

    state_dict_adapter_cls = MuseGlimmerStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 6656
        vocab_size: int = 202048
        # pyrefly: ignore [bad-override]
        layers: list[MuseGlimmerTransformerBlock.Config]
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=[
                    "loss",
                    "fused_binary_activation",
                    "rope",
                    "muse_glimmer_logit_postprocess",
                    "muse_glimmer_attention_output",
                    "muse_glimmer_residual_norm",
                ]
            )
        )
        # Narrows the base Decoder.Config.tok_embeddings
        # (VocabParallelEmbedding.Config) to the bundled embedding+norm unit
        # whose .embedding/.norm children carry the sharding.
        # Dataclass fields are invariant, so pyrefly flags the (intentional) override.
        # pyrefly: ignore [bad-override]
        tok_embeddings: EmbeddingWithNorm.Config

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        """`Decoder.forward_embeddings` for Muse Glimmer's blocks, which take neither
        a padding mask nor an aux-loss denominator."""
        del aux_loss_denominators, padding_mask
        h_TD = h
        for layer in self.layers.values():
            layer_attention_metadata = (
                None
                if attention_metadata is None
                else attention_metadata.get(type(layer.attention.inner_attention))
            )
            h_TD = layer(
                h_TD,
                layer_attention_metadata,
                positions,
            )

        h_TD = self._pre_lm_head_norm_and_gather(h_TD)

        # _skip_lm_head is an attribute (not a kwarg) because PP backward calls
        # .requires_grad on all stage inputs, which fails on bool kwargs.
        if self._skip_lm_head:
            return h_TD
        return self.lm_head(h_TD) if self.lm_head is not None else h_TD


class MuseGlimmerMultimodalModel(MuseGlimmerModel, MultimodalModel):
    """Muse Glimmer with its vision stack.

    The model owns the encoder + adapter and runs them inside ``forward`` (from
    padded ``pixel_values`` + ``grid_thw``), mirroring qwen3_5's
    ``Qwen35MultimodalModel.vision_encoder``. Preprocessing builds absolute
    packed-bank indices before CP; forward projects the adapter output to the
    model dim, normalizes it, and gathers the corresponding vision rows into the
    token embeddings.
    """

    multimodal_encoder_fqns = ("vision_encoder",)

    pipeline_first_stage_module_fqns = (
        "vision_encoder",
        "vision_adapter",
        "vision_projection",
        "perception_emb_norm",
    )

    @dataclass(kw_only=True, slots=True)
    class Config(MuseGlimmerModel.Config, MultimodalModel.Config):
        vision_encoder: NaViTEncoder.Config
        vision_adapter: MuseSparkNaViTAdapter.Config
        # The adapter output dim must match ``vision_projection`` in_features.
        vision_projection: Linear.Config
        perception_emb_norm: RMSNorm.Config

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            from torchtitan.models.common.flops import active_parameter_flops_per_token

            model = cast(MuseGlimmerMultimodalModel, model)
            vision_outputs = (
                model.vision_adapter,
                model.vision_projection,
                model.perception_emb_norm,
            )
            base_estimate = super(
                MuseGlimmerMultimodalModel.Config, self
            ).build_flops_estimator(
                model,
                seq_len=seq_len,
                excluded_submodules=(*vision_outputs, *excluded_submodules),
            )
            vision_config = self.vision_encoder
            # Pipeline stages other than the first drop the vision modules.
            vision_output_flops = sum(
                active_parameter_flops_per_token(module)
                for module in vision_outputs
                if module is not None
            )
            return lambda input_dict: (
                base_estimate(input_dict)
                + vision_config.get_num_output_tokens(input_dict) * vision_output_flops
            )

    def __init__(self, config: "MuseGlimmerMultimodalModel.Config") -> None:
        super().__init__(config)
        self.vision_projection = config.vision_projection.build()
        self.perception_emb_norm = config.perception_emb_norm.build()
        self.vision_encoder = config.vision_encoder.build()
        self.vision_adapter = config.vision_adapter.build()

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> MuseGlimmerMultimodalModel:
        vision_encoder_config = cast(
            MuseGlimmerMultimodalModel.Config, self.config
        ).vision_encoder
        if parallelism_context.tp_enabled:
            assert vision_encoder_config.num_heads % parallelism_context.tp == 0, (
                f"vision num_heads ({vision_encoder_config.num_heads}) must be "
                f"divisible by TP degree ({parallelism_context.tp})"
            )

        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]:
        """Build first-stage vision-bank indices and masks, then shard the batch."""
        del kwargs
        from .sharding import vision_bank_indices_placement

        loss_kwargs = input_dict.pop("loss_kwargs", {})
        pixel_values = input_dict.get("pixel_values")
        grid_thw = input_dict.get("grid_thw")
        pixel_values_videos = input_dict.get("pixel_values_videos")
        grid_thw_videos = input_dict.get("grid_thw_videos")
        special_tokens = input_dict.get("special_tokens")
        has_images = pixel_values is not None
        if pixel_values_videos is not None or grid_thw_videos is not None:
            raise NotImplementedError(
                "Muse Glimmer vision encoder does not support video inputs."
            )
        if has_images:
            if grid_thw is None:
                raise ValueError(
                    "pixel_values were provided but grid_thw was not provided."
                )
            if special_tokens is None or "image_id" not in special_tokens:
                raise ValueError(
                    "pixel_values were provided but special_tokens with an "
                    "'image_id' entry was not provided."
                )
            if self.tok_embeddings is not None:
                input_dict["vision_bank_indices_T"] = build_vision_bank_indices(
                    input_dict["input"],
                    placeholder_id=special_tokens["image_id"],
                )
        input_dict.pop("special_tokens", None)

        positions = input_dict.get("positions", None)
        padding_mask = input_dict.pop("padding_mask", None)
        if positions is not None:
            input_dict["attention_metadata"] = self._get_attention_metadata(
                positions=positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
            )

        input_shardings = {
            **decoder_input_sharding(),
            **multimodal_input_sharding(),
        }
        input_shardings["vision_bank_indices_T"] = vision_bank_indices_placement(
            enable_sp=parallelism.enable_sequence_parallel
        )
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
        if (
            parallelism.enable_sequence_parallel
            and parallelism_context.tp_enabled
            and "vision_bank_indices_T" in input_dict
        ):
            input_dict["vision_bank_indices_T"] = spmd.shard(
                input_dict["vision_bank_indices_T"],
                parallelism_context.get_dense_tp_mesh().get_group(),
                src=spmd.I,
                dst=spmd.S(0),
            )
        input_dict = annotate_input_spmd_types(
            parallelism_context, input_dict, input_shardings
        )

        loss_kwargs = {name: input_dict.pop(name) for name in loss_kwargs}
        inputs = input_dict.pop("input")
        labels = input_dict.pop("labels")
        return inputs, labels, input_dict, loss_kwargs

    def _get_vision_features(
        self,
        pixel_values: torch.Tensor | None,
        grid_thw: torch.Tensor | None,
    ) -> torch.Tensor:
        """Encode packed pixels into the normalized LLM-dimension vision bank.

        ``pixel_values`` contains all visual patches packed into one sequence,
        and ``grid_thw`` describes each visual item's contiguous segment.
        """
        assert pixel_values is not None and grid_thw is not None
        image_grids = grid_thw.tolist()
        if any(temporal != 1 for temporal, _, _ in image_grids):
            raise ValueError("Muse Glimmer image inputs require grid_thw[:, 0] == 1")
        num_patches = sum(grid_h * grid_w for _, grid_h, grid_w in image_grids)
        if num_patches != pixel_values.shape[0]:
            raise ValueError(
                f"grid_thw describes {num_patches} patches, but pixel_values contains "
                f"{pixel_values.shape[0]}"
            )
        # The encoder output is CP-invariant; each CP rank consumes it for its own
        # token shard, so its gradient is summed across CP.
        vision_features_VD = self.vision_adapter(
            invariant_to_replicate(
                self.vision_encoder(pixel_values, grid_thw=grid_thw), MeshAxisName.CP
            )
        )
        vision_embeds_VD = self.perception_emb_norm(
            self.vision_projection(vision_features_VD)
        )
        if spmd_dense_sp_enabled():
            # Each rank selects vision rows for its own token shard.
            vision_embeds_VD = invariant_to_replicate(vision_embeds_VD, MeshAxisName.TP)
        return vision_embeds_VD

    def _prepare_multimodal_embeds(
        self,
        h_TD: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None,
        grid_thw: torch.Tensor | None,
        vision_bank_indices_T: torch.Tensor | None,
    ) -> torch.Tensor:
        """Build and inject image embeddings on the embedding pipeline stage."""
        image_is_dummy = pixel_values is None
        if image_is_dummy:
            grid_size = self.vision_encoder.downsample_factor
            pixel_values, grid_thw = build_dummy_vision_inputs(
                patch_dim=self.vision_encoder.conv1_linear.in_features,
                grid_thw=(1, grid_size, grid_size),
                device=h_TD.device,
            )
        vision_bank_VD = self._get_vision_features(pixel_values, grid_thw)
        if image_is_dummy:
            return add_zero_vision_dependency(h_TD, vision_bank_VD)

        assert grid_thw is not None
        if vision_bank_indices_T is None:
            raise ValueError("vision_bank_indices_T is required for image inputs")
        return gather_vision_embeds(
            h_TD,
            vision_bank_VD=vision_bank_VD,
            vision_bank_indices_T=vision_bank_indices_T,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        grid_thw_videos: torch.Tensor | None = None,
        vision_bank_indices_T: torch.Tensor | None = None,
    ):
        # Video inputs are rejected by preprocess_inputs.
        del pixel_values_videos, grid_thw_videos

        # Embedding stage: embed tokens (the scaleless norm is bundled inside
        # tok_embeddings) and inject vision features before the decoder layers.
        # On non-embedding pipeline stages tok_embeddings is None and the input
        # is already hidden states, so injection is skipped there.
        if self.tok_embeddings is not None:
            h_TD = self.tok_embeddings(tokens)
            with spmd_local_context("dp"):
                h_TD = self._prepare_multimodal_embeds(
                    h_TD,
                    pixel_values=pixel_values,
                    grid_thw=grid_thw,
                    vision_bank_indices_T=vision_bank_indices_T,
                )
        else:
            h_TD = tokens
        return self.forward_embeddings(
            h_TD,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )
