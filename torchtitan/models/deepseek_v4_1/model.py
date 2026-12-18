# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V4.1 Flash training model with explicit cross-layer state.

T: tokens, C: HC branches, D: model width, S: global KV tokens,
K: selected keys, P: candidate keys, L: Engram layers, Q: hash columns,
V: aligned visual tokens, M: image marker rows, F: concatenated DSpark
features, N: DSpark draft tokens.
"""

import copy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import cast, TYPE_CHECKING

import spmd_types as spmd
import torch
import torch_remat as remat

from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    invariant_to_replicate,
    spmd_local_context,
)
from torchtitan.models.base.module import ModuleDict
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import token_id_placement
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.common.mtp import MTPDecoder
from torchtitan.models.common.multimodal import (
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    build_vision_bank_indices,
    gather_vision_embeds,
    MultimodalModel,
    replicate_to_residual,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.row_sharded_embedding import (
    exclude_row_sharded_embeddings_from_fsdp,
    max_ids_per_owner,
    prepare_row_sharded_embedding,
    row_owner_mesh,
)
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding
from torchtitan.models.deepseek_v4.mhc import HcPost

from .attention import (
    CSA2InnerAttention,
    DeepSeekV41Attention,
    rms_norm,
    selection_widths,
)
from .engram import Engram, EngramHash
from .mhc import HcCoefficients, initial_pre_mix, mix_branches
from .moe import ModalityMoE, update_image_expert_bias
from .state_dict_adapter import DeepSeekV41StateDictAdapter
from .vision import VisionEncoder

if TYPE_CHECKING:
    from .dspark import DSparkBlock


def _engram_token_mask(padding_mask_T, image_mask_T):
    """Positions that join Engram n-grams: text tokens that are not padding."""
    token_mask_T = None if image_mask_T is None else ~image_mask_T
    if padding_mask_T is not None:
        token_mask_T = (
            ~padding_mask_T if token_mask_T is None else token_mask_T & ~padding_mask_T
        )
    return token_mask_T


class DeepSeekV41TransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: DeepSeekV41Attention.Config  # pyrefly: ignore [bad-override]
        feed_forward: ModalityMoE.Config  # pyrefly: ignore [bad-override]
        attention_norm: RMSNorm.Config  # pyrefly: ignore [bad-override]
        ffn_norm: RMSNorm.Config  # pyrefly: ignore [bad-override]
        hc_attn: HcCoefficients.Config
        hc_ffn: HcCoefficients.Config
        hc_post: HcPost.Config
        engram: Engram.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        # pyrefly: ignore [bad-override]
        self.attention: DeepSeekV41Attention = config.attention.build()
        self.attention_norm: RMSNorm = config.attention_norm.build()
        self.ffn_norm: RMSNorm = config.ffn_norm.build()
        # pyrefly: ignore [bad-override]
        self.feed_forward: ModalityMoE = config.feed_forward.build()
        self.hc_attn: HcCoefficients = config.hc_attn.build()
        self.hc_ffn: HcCoefficients = config.hc_ffn.build()
        self.hc_post: HcPost = config.hc_post.build()
        self.engram = config.engram.build() if config.engram is not None else None

    def forward(
        self,
        x_TCD,
        pre_TC,
        global_k_SD,
        index_k_SD,
        indices_TK,
        scores_TK,
        candidates_TP,
        *,
        positions,
        attention_metadata=None,
        padding_mask=None,
        image_mask_T=None,
        engram_hashes_TQ=None,
        engram_token_mask_T=None,
        engram_routing=None,
        aux_loss_denominator=None,
        **attention_kwargs,
    ):
        if self.engram is not None:
            assert engram_hashes_TQ is not None
            x_TCD = self.engram(
                x_TCD,
                engram_hashes_TQ,
                token_mask_T=engram_token_mask_T,
                routing=engram_routing,
            )
        residual_TCD = x_TCD
        attn_pre_TC, post_TC, comb_TCC = self.hc_attn(x_TCD)
        attn_input_TD = rms_norm(self.attention_norm, mix_branches(x_TCD, pre_TC))
        (
            out_TD,
            global_k_SD,
            index_k_SD,
            indices_TK,
            scores_TK,
            candidates_TP,
        ) = self.attention(
            attn_input_TD,
            global_k_SD,
            index_k_SD,
            indices_TK,
            scores_TK,
            candidates_TP,
            positions=positions,
            attention_metadata=attention_metadata,
            aux_loss_denominator=aux_loss_denominator,
            padding_mask=padding_mask,
            **attention_kwargs,
        )
        remat.recompute_needs_tensor(out_TD)
        x_TCD = self.hc_post(out_TD, residual_TCD, post_TC, comb_TCC)
        residual_TCD = x_TCD
        pre_TC, post_TC, comb_TCC = self.hc_ffn(x_TCD)
        out_TD = self.feed_forward(
            rms_norm(self.ffn_norm, mix_branches(x_TCD, attn_pre_TC)),
            padding_mask_T=padding_mask,
            image_mask_T=image_mask_T,
            aux_loss_denominator=aux_loss_denominator,
        )
        remat.recompute_needs_tensor(out_TD)
        x_TCD = self.hc_post(out_TD, residual_TCD, post_TC, comb_TCC)
        return (
            x_TCD,
            pre_TC,
            global_k_SD,
            index_k_SD,
            indices_TK,
            scores_TK,
            candidates_TP,
        )


class DeepSeekV41Model(MTPDecoder):
    """Teacher-forced training evaluates the complete causal encoder and decoder.

    Full layers replace the shared global pool. Reindex replaces selections;
    Reuse consumes both. Carried tensors keep autograd history, and are scoped to one forward/microbatch.

    With ``mtp_layers``, the model trains the DSpark drafter on a frozen
    backbone (see ``dspark.py``).
    """

    state_dict_adapter_cls = DeepSeekV41StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(MTPDecoder.Config):
        # pyrefly: ignore [bad-override]
        layers: list[DeepSeekV41TransformerBlock.Config]
        hc_mult: int
        num_encoder_layers: int
        compress_ratios: tuple[int, ...]
        kv_source_layers: tuple[int, ...]
        index_source_layers: tuple[int, ...]
        engram_layer_ids: tuple[int, ...]
        engram_hash: EngramHash.Config
        # DSpark: its blocks, the backbone layers whose inputs it reads, the
        # token id that fills draft positions 2..S, the draft positions per
        # block, and the main tokens each draft query attends.
        # pyrefly: ignore [bad-override]
        mtp_layers: list["DSparkBlock.Config"] = field(default_factory=list)
        dspark_target_layer_ids: tuple[int, ...] = ()
        dspark_noise_token_id: int | None = None
        dspark_block_size: int | None = None
        dspark_window: int | None = None
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "fused_binary_activation", "rope"]
            )
        )

        def __post_init__(self):
            super(DeepSeekV41Model.Config, self).__post_init__()
            if len(self.layers) != len(self.compress_ratios):
                raise ValueError("Each backbone layer requires a compression ratio.")
            if not set(self.kv_source_layers).issubset(self.index_source_layers):
                raise ValueError(
                    "Every Full layer must also produce index keys and selections."
                )
            if not 0 < self.num_encoder_layers < len(self.layers):
                raise ValueError("V4.1 requires both encoder and decoder layers.")
            latest_ratio = 0
            for layer_id, ratio in enumerate(self.compress_ratios):
                if layer_id in self.kv_source_layers:
                    latest_ratio = ratio
                if ratio and ratio != latest_ratio:
                    raise ValueError(
                        "Shared KV consumers must use their producer's compression ratio."
                    )
            dspark_fields = (
                self.dspark_noise_token_id,
                self.dspark_block_size,
                self.dspark_window,
            )
            if any(
                bool(self.mtp_layers) != (value is not None) for value in dspark_fields
            ) or bool(self.mtp_layers) != bool(self.dspark_target_layer_ids):
                raise ValueError(
                    "DSpark needs mtp_layers and all dspark_* fields together."
                )
            if any(
                size is not None and size < 1
                for size in (self.dspark_block_size, self.dspark_window)
            ):
                raise ValueError("DSpark block size and window must be positive.")
            if self.mtp_layers:
                first, last = self.mtp_layers[0], self.mtp_layers[-1]
                if first.main_proj is None or last.markov_head is None:
                    raise ValueError(
                        "DSpark's first block needs main_proj and its last "
                        "block the heads."
                    )
                if first.main_proj.in_features != self.dim * len(
                    self.dspark_target_layer_ids
                ):
                    raise ValueError(
                        "DSpark main_proj must read one model width per target layer."
                    )
                if set(self.dspark_target_layer_ids) & set(self.engram_layer_ids):
                    # The released drafter reads each target layer's input after
                    # its Engram update, which runs inside the block here.
                    raise ValueError("DSpark target layers must not have Engram.")

        def build_flops_estimator(self, model, *, seq_len, excluded_submodules=()):
            if not self.mtp_layers:
                return super(DeepSeekV41Model.Config, self).build_flops_estimator(
                    model, seq_len=seq_len, excluded_submodules=excluded_submodules
                )
            from torchtitan.models.common.flops import (
                active_parameter_flops_per_token,
                quadratic_attention_flops,
            )

            # Training FLOPs of the backbone alone, from this config without
            # the drafter; the frozen backbone runs forward only (a third).
            backbone_estimate = Decoder.Config.build_flops_estimator(
                replace(
                    self,
                    mtp_layers=[],
                    dspark_target_layer_ids=(),
                    dspark_noise_token_id=None,
                    dspark_block_size=None,
                    dspark_window=None,
                ),
                model,
                seq_len=seq_len,
                excluded_submodules=(*excluded_submodules, model.mtp_layers),
            )
            # Every token anchors block_size draft tokens; main_proj runs once
            # per main token. The frozen head runs the draft tokens' forward
            # and input gradient (2 + 2 FLOPs per weight).
            block_size, window = self.dspark_block_size, self.dspark_window
            assert block_size is not None and window is not None
            main_proj_flops = active_parameter_flops_per_token(
                model.mtp_layers[0].main_proj
            )
            draft_flops_per_token = main_proj_flops + block_size * (
                active_parameter_flops_per_token(model.mtp_layers)
                - main_proj_flops
                + 4 * model.lm_head.weight.numel()
            )

            def estimate(input_dict) -> int:
                positions = input_dict["positions"][~input_dict["padding_mask"]]
                # Each draft query attends at most window context keys and
                # its block.
                num_keys = block_size * ((positions + 1).clamp(max=window) + block_size)
                return (
                    backbone_estimate(input_dict) // 3
                    + draft_flops_per_token * positions.numel()
                    + sum(
                        quadratic_attention_flops(
                            num_heads=layer.attention.n_heads,
                            qk_head_dim=layer.attention.head_dim,
                            v_head_dim=layer.attention.head_dim,
                            num_keys=num_keys,
                        )
                        for layer in self.mtp_layers
                    )
                )

            return estimate

    def __init__(self, config: Config):
        super().__init__(config)
        self.config: DeepSeekV41Model.Config = config  # pyrefly: ignore [bad-override]
        # pyrefly: ignore [bad-override]
        self.layers: ModuleDict[DeepSeekV41TransformerBlock]
        self.engram_hash = config.engram_hash.build()

    @property
    def num_mtp_depths(self) -> int:
        """Each DSpark block sees all draft positions, so depths are positions."""
        return self.config.dspark_block_size or 0

    def _apply_fsdp(self, *, parallelism_context, precision, parallelism):
        exclude_row_sharded_embeddings_from_fsdp(self)
        super()._apply_fsdp(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
        )

    def pipeline(self, **kwargs):
        """Split the blocks into stages that exchange the carried state."""
        from torchtitan.distributed.pipeline_parallel import (
            build_decoder_stage_io,
            get_module_fqns_per_model_part,
            pipeline_llm,
        )

        parallelism_context = kwargs["parallelism_context"]
        pp_mesh = parallelism_context.get_mesh("pp")
        if torch.distributed.get_backend(pp_mesh.get_group("pp")) == "fake":
            # Fake receives hand later stages uninitialized carried state,
            # whose int32 selection indices would gather out of bounds.
            raise ValueError(
                "DeepSeek V4.1 does not support pipeline parallelism on a fake "
                "process group."
            )
        # As in pipeline_with_first_last_stage_modules: replace() would rerun
        # validation, which rejects an explicit split next to layers_per_stage.
        parallelism = copy.copy(kwargs.pop("parallelism"))
        module_fqns = parallelism.pipeline_parallel_module_fqns_per_model_part
        if module_fqns is None:
            module_fqns = get_module_fqns_per_model_part(
                self,
                first_stage_module_fqns=(),
                last_stage_module_fqns=(),
                parallelism_context=parallelism_context,
                parallelism=parallelism,
                model_config=kwargs["model_config"],
            )
        # Every stage preprocesses the raw batch, which needs the stateless
        # Engram hash.
        module_fqns = [
            list(fqns) if "engram_hash" in fqns else [*fqns, "engram_hash"]
            for fqns in module_fqns
        ]
        if not all(
            any(fqn.startswith("layers.") for fqn in fqns) for fqns in module_fqns
        ):
            # The static boundary shapes start from a block's carried state.
            raise ValueError(
                "DeepSeek V4.1 pipeline stages must each contain a transformer "
                "block; adjust pipeline_parallel_first_stage_less_layers or "
                "pipeline_parallel_layers_per_stage."
            )
        # The decoder's token input, hidden shape and dtype, and head output;
        # FSDP wraps the model even at dp_shard=1, so activations always take
        # the mixed-precision param dtype.
        stage_io = build_decoder_stage_io(
            parallelism_context=parallelism_context,
            parallelism=parallelism,
            training=kwargs["training"],
            precision=kwargs["precision"],
            model_config=self.config,
            lm_head_in_loss=isinstance(kwargs["loss_fn"], ChunkedLossWrapper),
        )
        parallelism.pipeline_parallel_module_fqns_per_model_part = module_fqns
        return pipeline_llm(
            self,
            parallelism=parallelism,
            stage_metadata_factory=partial(
                self._pipeline_stage_metadata,
                module_fqns=module_fqns,
                stage_io=stage_io,
            ),
            **kwargs,
        )

    def _pipeline_stage_metadata(self, stage_idx, num_stages, *, module_fqns, stage_io):
        """Static boundary shapes for the carried state.

        PyTorch's dynamic metadata probe runs a stage on uninitialized inputs,
        which would gather with garbage selection indices. The shapes follow the
        indexer's sizing; ``max_num_documents`` makes the attention metadata's
        ``max_k`` equal ``max_context_length``.
        """
        config = self.config
        max_k = config.max_context_length
        num_tokens = stage_io.decoder_input.shape[0]
        hidden_tokens = stage_io.hidden.shape[0]
        dtype = stage_io.hidden.dtype
        first_indexer = config.layers[config.kv_source_layers[0]].attention.indexer
        assert first_indexer is not None
        index_head_dim = first_indexer.head_dim

        def example(*shape, dtype=dtype, requires_grad=True):
            return torch.empty(
                shape, dtype=dtype, device="meta", requires_grad=requires_grad
            )

        def boundary(stage):
            last_layer = max(
                int(name.split(".")[1])
                for names in module_fqns[: stage + 1]
                for name in names
                if name.startswith("layers.")
            )
            pool_tokens = selected_keys = candidate_keys = 0
            for layer in config.layers[: last_layer + 1]:
                attention = layer.attention
                if attention.compressor is not None:
                    pool_tokens = num_tokens // attention.ratio
                if (indexer := attention.indexer) is not None:
                    selected_keys, new_candidate_keys = selection_widths(
                        indexer,
                        num_pool_keys=pool_tokens,
                        max_seqlen=max_k,
                        num_carried_candidates=candidate_keys,
                    )
                    if indexer.candidate_source:
                        candidate_keys = new_candidate_keys
            has_pool = last_layer >= config.kv_source_layers[0]
            return (
                example(hidden_tokens, config.hc_mult, config.dim),
                example(hidden_tokens, config.hc_mult, dtype=torch.float32),
                example(
                    pool_tokens,
                    config.layers[0].attention.head_dim,
                    requires_grad=has_pool,
                ),
                example(pool_tokens, index_head_dim, requires_grad=has_pool),
                example(
                    num_tokens, selected_keys, dtype=torch.int32, requires_grad=False
                ),
                example(
                    num_tokens,
                    selected_keys,
                    dtype=torch.float32,
                    requires_grad=has_pool,
                ),
                example(
                    num_tokens, candidate_keys, dtype=torch.int32, requires_grad=False
                ),
            )

        is_first, is_last = stage_idx == 0, stage_idx == num_stages - 1
        inputs = (stage_io.decoder_input,) if is_first else boundary(stage_idx - 1)
        outputs = (stage_io.decoder_output,) if is_last else boundary(stage_idx)
        return {
            "input_args": inputs,
            "output_args": outputs,
            "input_grads": tuple(
                value.detach() if value.requires_grad else None for value in inputs
            ),
            "output_grads": (None,)
            if is_last
            else tuple(
                value.detach() if value.requires_grad else None for value in outputs
            ),
        }

    @classmethod
    def _register_optimizer_hooks(cls, optimizers, model_parts, parallelism_context):
        from torchtitan.models.common.aux_loss import register_aux_loss_zero_hook
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        balanced_parts = model_parts
        if any(part.mtp_layers for part in model_parts):
            trainable = [
                name
                for part in model_parts
                for name, parameter in part.named_parameters()
                if parameter.requires_grad and not name.startswith("mtp_layers.")
            ]
            if trainable:
                raise ValueError(
                    "DSpark trains on a frozen backbone; freeze everything but "
                    "mtp_layers (e.g. LoRATransform(target_modules=[], "
                    f"trainable_modules=['mtp_layers'])). Trainable: {trainable[:3]}"
                )
            # Only the drafter's expert biases move: the balancing hook reads
            # the blocks of a part's ``layers``. The frozen backbone's routers
            # keep counting tokens, which nothing reads or resets.
            balanced_parts = [
                torch.nn.ModuleDict({"layers": part.mtp_layers}) for part in model_parts
            ]
        register_moe_load_balancing_hook(
            optimizers, balanced_parts, parallelism_context
        )
        register_aux_loss_zero_hook(optimizers, model_parts, parallelism_context)

    def preprocess_inputs(
        self,
        input_dict,
        *,
        parallelism_context,
        parallelism,
        image_mask_T=None,
        **kwargs,
    ):
        from .sharding import engram_hash_placement

        if parallelism_context.pp_enabled and kwargs.get("max_num_documents") is None:
            # The carried selections are sized from the attention metadata's
            # max_k, which is static only with a document capacity. The
            # dataloader config reaches the model only here.
            raise ValueError(
                "DeepSeek V4.1 pipeline parallelism requires "
                "dataloader.max_num_documents."
            )
        with spmd.no_typecheck():
            extras = {
                "engram_hashes": self.engram_hash(
                    input_dict["input"],
                    input_dict["positions"],
                    token_mask_T=_engram_token_mask(
                        input_dict.get("padding_mask"), image_mask_T
                    ),
                )
            }
        inputs, labels, model_kwargs, loss_kwargs = super().preprocess_inputs(
            input_dict,
            parallelism_context=parallelism_context,
            parallelism=parallelism,
            **kwargs,
        )
        routings = self._engram_routings(extras["engram_hashes"], parallelism_context)
        if routings is not None:
            model_kwargs["engram_routings"] = routings
        extras = annotate_input_spmd_types(
            parallelism_context, extras, {"engram_hashes": engram_hash_placement()}
        )
        model_kwargs.update(extras)
        return inputs, labels, model_kwargs, loss_kwargs

    def _engram_routings(self, engram_hashes_TLQ, parallelism_context):
        """Route every Engram layer's hashes to the DP ranks owning its rows.

        Routing depends only on the config and the row-owner mesh, so it covers
        Engram layers in every pipeline chunk of this rank, not only the chunk
        that runs preprocess_inputs.
        """
        row_mesh = row_owner_mesh(parallelism_context)
        if row_mesh is None:
            return None
        routings = []
        for index, layer_id in enumerate(self.config.engram_layer_ids):
            engram = self.config.layers[layer_id].engram
            assert engram is not None
            num_embeddings = engram.embed.num_embeddings
            with spmd.no_typecheck():
                hashes_TQ = engram_hashes_TLQ[:, index]
                routings.append(
                    prepare_row_sharded_embedding(
                        hashes_TQ,
                        num_embeddings=num_embeddings,
                        row_mesh=row_mesh,
                        # Packing pads every microbatch to the configured token
                        # count, so the bound agrees on all row owners.
                        max_ids_per_owner=max_ids_per_owner(
                            [
                                rows
                                for order in self.config.engram_hash.primes[index]
                                for rows in order
                            ],
                            num_embeddings=num_embeddings,
                            num_tokens=hashes_TQ.shape[0],
                            num_owners=row_mesh.size(),
                        ),
                    )
                )
        return tuple(routings)

    # On stage 0 ``tokens`` holds token ids; later pipeline stages receive the
    # carried state positionally, starting with the residual branches.
    def forward(  # pyrefly: ignore [bad-param-name-override]
        self,
        tokens,
        pre_mix=None,
        global_k=None,
        index_k=None,
        selected_indices=None,
        selected_scores=None,
        candidates=None,
        *,
        positions=None,
        attention_metadata=None,
        padding_mask=None,
        aux_loss_denominators=None,
        engram_hashes=None,
        engram_routings=None,
        mtp_input_valid_masks=None,
    ):
        if self.mtp_layers:
            return self._forward_dspark(
                tokens,
                positions=positions,
                attention_metadata=attention_metadata,
                padding_mask=padding_mask,
                aux_loss_denominators=aux_loss_denominators,
                engram_hashes=engram_hashes,
                engram_routings=engram_routings,
                mtp_input_valid_masks=mtp_input_valid_masks,
            )
        if self.tok_embeddings is None:
            state = (
                tokens,
                pre_mix,
                global_k,
                index_k,
                selected_indices,
                selected_scores,
                candidates,
            )
            tokens = None
        else:
            state = self._initial_state(self.tok_embeddings(tokens), tokens)
        return self._forward_backbone(
            state,
            tokens,
            positions=positions,
            attention_metadata=attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
            engram_hashes=engram_hashes,
            engram_routings=engram_routings,
            image_mask_T=None,
        )

    def _initial_state(self, hidden_TD, tokens):
        """Residual branches, mHC mix, and the empty shared KV/index state."""
        h_TCD = hidden_TD[:, None, :].expand(-1, self.config.hc_mult, -1)
        pre_mix = initial_pre_mix(h_TCD)
        # Empty shared state is replicated across TP, unlike the residual.
        with spmd.no_typecheck():
            global_k = hidden_TD.new_empty(0, self.config.layers[0].attention.head_dim)
            first_indexer = self.config.layers[
                self.config.kv_source_layers[0]
            ].attention.indexer
            assert first_indexer is not None
            index_k = hidden_TD.new_empty(0, first_indexer.head_dim)
            selected_indices = torch.empty(
                tokens.size(0), 0, dtype=torch.int32, device=tokens.device
            )
            selected_scores = hidden_TD.new_empty(
                tokens.size(0), 0, dtype=torch.float32
            )
        candidates = selected_indices
        if spmd.is_type_checking():
            from torchtitan.models.common.decoder_sharding import (
                replicated_activation_placement,
            )

            spmd.assert_type(
                (global_k, index_k, selected_indices, selected_scores, candidates),
                replicated_activation_placement(),
            )
        return (
            h_TCD,
            pre_mix,
            global_k,
            index_k,
            selected_indices,
            selected_scores,
            candidates,
        )

    def _forward_backbone(
        self,
        state,
        tokens,
        *,
        positions,
        attention_metadata,
        padding_mask,
        aux_loss_denominators,
        engram_hashes,
        engram_routings,
        image_mask_T,
        feature_layer_ids=(),
    ):
        """Run this stage's blocks; image positions skip Engram.

        Returns the carried state on a stage without the final norm, else the
        logits (or the normalized hidden state when the loss owns the head).
        With ``feature_layer_ids``, returns the normalized hidden state and the
        branch-mean inputs of those layers, concatenated.
        """
        (
            h_TCD,
            pre_mix,
            global_k,
            index_k,
            selected_indices,
            selected_scores,
            candidates,
        ) = state
        if positions is None:
            assert tokens is not None
            positions = torch.arange(tokens.size(0), device=tokens.device)
        token_mask_T = _engram_token_mask(padding_mask, image_mask_T)
        if engram_hashes is None:
            assert tokens is not None
            engram_hashes = self.engram_hash(
                tokens, positions, token_mask_T=token_mask_T
            )
        with spmd.no_typecheck():
            denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )
        metadata = (
            None
            if attention_metadata is None
            else attention_metadata.get(CSA2InnerAttention)
        )
        features = []
        for layer_id, layer in self.layers.items():
            if int(layer_id) in feature_layer_ids:
                features.append(h_TCD.mean(-2))
            layer_routing = None
            if layer.engram is not None:
                assert engram_hashes is not None
                engram_index = self.config.engram_layer_ids.index(int(layer_id))
                layer_hashes_TQ = engram_hashes[:, engram_index]
                if engram_routings is not None:
                    layer_routing = engram_routings[engram_index]
            else:
                layer_hashes_TQ = None
            (
                h_TCD,
                pre_mix,
                global_k,
                index_k,
                selected_indices,
                selected_scores,
                candidates,
            ) = layer(
                h_TCD,
                pre_mix,
                global_k,
                index_k,
                selected_indices,
                selected_scores,
                candidates,
                positions=positions,
                attention_metadata=metadata,
                padding_mask=padding_mask,
                image_mask_T=image_mask_T,
                engram_hashes_TQ=layer_hashes_TQ,
                engram_token_mask_T=token_mask_T,
                engram_routing=layer_routing,
                aux_loss_denominator=denominator,
            )
        if self.norm is None:
            return (
                h_TCD,
                pre_mix,
                global_k,
                index_k,
                selected_indices,
                selected_scores,
                candidates,
            )
        hidden_TD = maybe_gather_tp_input(
            self.norm, rms_norm(self.norm, mix_branches(h_TCD, pre_mix))
        )
        if feature_layer_ids:
            return hidden_TD, torch.cat(features, -1)
        output = hidden_TD if self._skip_lm_head else self.lm_head(hidden_TD)
        return output

    def _forward_dspark(
        self,
        tokens,
        *,
        positions,
        attention_metadata,
        padding_mask,
        aux_loss_denominators,
        engram_hashes,
        engram_routings,
        mtp_input_valid_masks,
    ):
        """Run the frozen backbone, then the draft block of every token.

        ``tokens`` holds the main tokens and, per depth k, the tokens rolled by
        k (``MTPDecoder.preprocess_inputs``): row p of depth k is token p + k.
        Returns the main logits ``[T, V]``, the draft logits ``[T, S, V]`` and
        the confidence logits ``[T, S]``.
        """
        from .dspark import draft_attention_indices

        if self._skip_lm_head:
            raise ValueError(
                "DSpark adds its Markov bias to the logits in forward; use "
                "DSparkLoss without ChunkedLossWrapper."
            )
        main_tokens_T, *depth_tokens = tokens
        block_size = self.num_mtp_depths
        if len(depth_tokens) != block_size or mtp_input_valid_masks is None:
            raise ValueError(
                f"DSpark needs {block_size} rolled token tensors and their "
                "validity masks."
            )
        num_tokens = main_tokens_T.size(0)
        hidden_TD, features_TF = cast(
            tuple[torch.Tensor, torch.Tensor],
            self._forward_backbone(
                self._initial_state(self.tok_embeddings(main_tokens_T), main_tokens_T),
                main_tokens_T,
                positions=positions,
                attention_metadata=attention_metadata,
                padding_mask=padding_mask,
                aux_loss_denominators=aux_loss_denominators,
                engram_hashes=engram_hashes,
                engram_routings=engram_routings,
                image_mask_T=None,
                feature_layer_ids=self.config.dspark_target_layer_ids,
            ),
        )
        # Block p reads token p + 1, then noise tokens, at positions p + 1..p + S.
        noise_token_id = self.config.dspark_noise_token_id
        window = self.config.dspark_window
        assert noise_token_id is not None and window is not None
        noise_TS = torch.full_like(
            main_tokens_T[:, None].expand(-1, block_size - 1), noise_token_id
        )
        draft_x_ND = self.tok_embeddings(
            torch.cat((depth_tokens[0][:, None], noise_TS), -1).flatten()
        )
        draft_h_NCD = draft_x_ND[:, None, :].expand(-1, self.config.hc_mult, -1)
        offsets_S = torch.arange(1, block_size + 1, device=positions.device)
        with spmd.no_typecheck():
            draft_denominator = (
                None
                if aux_loss_denominators is None
                else aux_loss_denominators[1:].sum()
            )
        draft_kwargs = dict(
            main_features_TF=features_TF,
            positions=(positions[:, None] + offsets_S).flatten(),
            main_positions_T=positions,
            draft_indices_NK=draft_attention_indices(
                positions,
                block_size=block_size,
                window=window,
            ),
            # Position i's previous token is p + 1 + i.
            previous_tokens_N=torch.stack(depth_tokens, -1).flatten(),
            padding_mask=~torch.stack(mtp_input_valid_masks, -1).flatten(),
            aux_loss_denominator=draft_denominator,
        )
        outputs = (draft_h_NCD, initial_pre_mix(draft_h_NCD), None)
        for layer in self.mtp_layers:
            outputs = layer(*outputs, **draft_kwargs)
        draft_hidden_ND, bias_NV, confidence_N = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor], outputs
        )
        # One head call: FSDP gathers the frozen head once for all logits. Its
        # backward also builds the main rows' discarded input gradient.
        main_logits_TV, draft_logits_NV = self.lm_head(
            torch.cat((hidden_TD, draft_hidden_ND))
        ).split((num_tokens, num_tokens * block_size))
        return (
            main_logits_TV,
            (draft_logits_NV + bias_NV).view(num_tokens, block_size, -1),
            confidence_N.view(num_tokens, block_size),
        )


class DeepSeekV41MultimodalModel(DeepSeekV41Model, MultimodalModel):
    """V4.1 backbone with DeepSeek ViT, its aligner, and image marker rows.

    ``token_types`` labels each packed position: -1 text, 0 image start,
    1 aligned visual token, 2 row newline, 3 image end. Image positions get no
    Engram update and use the image expert biases for routing.

    TODO: no data pipeline produces ``token_types``, DeepSeek patches and
    ``grid_thw`` yet, so only tests and the HF parity script feed images.
    """

    multimodal_encoder_fqns = ("vision",)

    # MultimodalModel.Config comes first so its flops estimator excludes the
    # encoder before the V4.1 estimator counts the backbone.
    @dataclass(kw_only=True, slots=True)
    class Config(MultimodalModel.Config, DeepSeekV41Model.Config):
        vision: VisionEncoder.Config
        image_embeddings: VocabParallelEmbedding.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.vision = config.vision.build()
        self.image_embeddings = config.image_embeddings.build()

    @classmethod
    def _register_optimizer_hooks(cls, optimizers, model_parts, parallelism_context):
        super()._register_optimizer_hooks(optimizers, model_parts, parallelism_context)
        optimizers.register_step_pre_hook(
            lambda *args, **kwargs: update_image_expert_bias(
                model_parts, parallelism_context
            )
        )

    def preprocess_inputs(
        self, input_dict, *, parallelism_context, parallelism, **kwargs
    ):
        image_inputs = {
            name: input_dict.pop(name)
            for name in ("token_types", "pixel_values", "grid_thw")
            if name in input_dict
        }
        if "pixel_values" in image_inputs and not {
            "grid_thw",
            "token_types",
        }.issubset(image_inputs):
            raise ValueError("Images require grid_thw and token_types.")
        if "grid_thw" in image_inputs and "pixel_values" not in image_inputs:
            raise ValueError("grid_thw requires pixel_values.")
        image_mask_T = None
        if "token_types" in image_inputs:
            with spmd.no_typecheck():
                image_mask_T = image_inputs["token_types"] >= 0
        inputs, labels, model_kwargs, loss_kwargs = super().preprocess_inputs(
            input_dict,
            parallelism_context=parallelism_context,
            parallelism=parallelism,
            image_mask_T=image_mask_T,
            **kwargs,
        )
        layouts = {
            "token_types": token_id_placement(),
            **multimodal_input_sharding(),
        }
        model_kwargs.update(
            annotate_input_spmd_types(parallelism_context, image_inputs, layouts)
        )
        return inputs, labels, model_kwargs, loss_kwargs

    def _merge_images(self, hidden_TD, *, pixel_values, grid_thw, token_types):
        if pixel_values is None:
            if token_types is not None and not torch.compiler.is_compiling():
                torch._assert_async(
                    (token_types < 0).all(), "Image positions require pixel_values."
                )
            # Run the encoder on a dummy image so FSDP reduces its gradients on
            # ranks without images.
            pixel_values, _ = build_dummy_vision_inputs(
                patch_dim=self.vision.patch_embed.in_features,
                grid_thw=(1, 3, 3),
                device=hidden_TD.device,
            )
            features_VD = invariant_to_replicate(
                self.vision(pixel_values, grid_hw=((3, 3),)), MeshAxisName.TP
            )
            hidden_TD = add_zero_vision_dependency(hidden_TD, features_VD)
            # The marker table also needs a (zero) gradient for FSDP.
            with spmd.local():
                return hidden_TD + 0.0 * self.image_embeddings.weight.sum().to(
                    hidden_TD.dtype
                )
        if grid_thw is None or token_types is None:
            raise ValueError("Images require grid_thw and token_types.")
        # TODO: keep grid_thw on the host from the data side to avoid this sync.
        grids = grid_thw.tolist()
        if any(time != 1 or height <= 0 or width <= 0 for time, height, width in grids):
            raise ValueError("V4.1 vision expects positive image grids with time=1.")
        max_coordinate = self.vision.layers[0].attn.rope.cache.shape[0]
        if any(max(height, width) > max_coordinate for _, height, width in grids):
            raise ValueError(
                f"V4.1 vision supports image grids up to {max_coordinate} patches "
                "per side."
            )
        # The encoder output is TP-invariant, but the merged stream's gradient
        # is TP-partial.
        features_VD = invariant_to_replicate(
            self.vision(
                pixel_values,
                grid_hw=tuple((height, width) for _, height, width in grids),
            ),
            MeshAxisName.TP,
        )
        if not torch.compiler.is_compiling():
            torch._assert_async(
                (token_types == 1).sum() == features_VD.size(0),
                "Image patch placeholders must match the aligned visual token count.",
            )
        hidden_TD = gather_vision_embeds(
            hidden_TD,
            vision_bank_VD=features_VD,
            vision_bank_indices_T=build_vision_bank_indices(
                token_types, placeholder_id=1
            ),
        )
        # The marker table is TP-Replicate like the merged stream; FSDP sums
        # its TP-partial gradient.
        markers_MD = self.image_embeddings.weight.to(hidden_TD.dtype)
        for token_type, row in ((0, 0), (2, 1), (3, 2)):
            with spmd.local():
                merged_TD = torch.where(
                    (token_types == token_type)[:, None], markers_MD[row], hidden_TD
                )
            if spmd.is_type_checking():
                spmd.assert_type_like(merged_TD, hidden_TD)
            hidden_TD = merged_TD
        return hidden_TD

    # Multimodal PP is rejected, so no stage receives the carried state.
    def forward(  # pyrefly: ignore [bad-param-name-override, bad-override]
        self,
        tokens,
        positions=None,
        attention_metadata=None,
        *,
        padding_mask=None,
        aux_loss_denominators=None,
        engram_hashes=None,
        engram_routings=None,
        token_types=None,
        pixel_values=None,
        grid_thw=None,
    ):
        with spmd_local_context("dp"):
            # The image merge writes arbitrary positions, so every TP rank
            # needs the full sequence.
            hidden_TD = maybe_gather_tp_input(
                self.tok_embeddings, self.tok_embeddings(tokens)
            )
            hidden_TD = self._merge_images(
                hidden_TD,
                pixel_values=pixel_values,
                grid_thw=grid_thw,
                token_types=token_types,
            )
        return self._forward_backbone(
            self._initial_state(replicate_to_residual(hidden_TD), tokens),
            tokens,
            positions=positions,
            attention_metadata=attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
            engram_hashes=engram_hashes,
            engram_routings=engram_routings,
            image_mask_T=None if token_types is None else token_types >= 0,
        )
