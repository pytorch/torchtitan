# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native Inkling 2 training weights <-> canonical, unquantized HF text weights."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.tensor import DTensor

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import Inkling2


_ROOT_KEYS = {
    "tok_embeddings.weight": "model.embed_tokens.weight",
    "embed_norm.weight": "model.embed_tokens.embed_norm.weight",
    "norm.weight": "model.norm.weight",
    "lm_head.weight": "lm_head.weight",
    "final_query": "model.final_input.query",
    "message_query": "model.message_input.query",
}

_LAYER_KEYS = {
    "attention.wq.weight": "self_attn.q_proj.linear.weight",
    "attention.wk.weight": "self_attn.k_proj.linear.weight",
    "attention.wv.weight": "self_attn.v_proj.linear.weight",
    "attention.wo.weight": "self_attn.o_proj.linear.weight",
    "attention.wgate.weight": "self_attn.o_proj.gate_proj.weight",
    "attention.wsink.weight": "self_attn.sink_proj.weight",
    "attention.wr.weight": "self_attn.relative_position_bias.linear.weight",
    "attention.q_scale": "self_attn.q_proj.norm.scale",
    "attention.rel_scale": "self_attn.relative_position_bias.norm.scale",
    "attention.rel_proj": "self_attn.relative_position_bias.proj",
    "attn_query": "attention_input.query",
    "mlp_query": "mlp_input.query",
    "attention_conv": "post_attention_convolution.conv1d.weight",
    "ffn_conv": "post_mlp_convolution.conv1d.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "feed_forward.routed_experts.w13.weight": "mlp.experts.gate_up_proj",
    "feed_forward.routed_experts.w2.weight": "mlp.experts.down_proj",
    "feed_forward.router.gate.weight": "mlp.gate.weight",
    "feed_forward.expert_bias_E": "mlp.gate.e_score_correction_bias",
    **{
        f"message_gates.{stream}.{proj}.weight": f"{stream}_message_gate.{proj}.weight"
        for stream in ("q", "k", "v", "mlp")
        for proj in ("down_proj", "forget_gate_proj", "message_gate_proj")
    },
}

# TODO: Use DCP's quantized HF reader when it recognizes Inkling 2's NVFP4
# per-expert outer scales and block MXFP8. Its compressed-tensors MXFP4
# weight/scale pairing does not handle these layouts (pytorch/pytorch#201291).
_PACKED_CHECKPOINT_ERROR = (
    "Convert published packed Inkling 2 weights with "
    "scripts/checkpoint_conversion/convert_inkling2_checkpoint.py first."
)


class Inkling2StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: Inkling2.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self._to_hf = dict(_ROOT_KEYS)
        for i, layer in enumerate(model_config.layers):
            full = layer.attention.inner_attention.is_full_attention
            keys = dict(_LAYER_KEYS)
            keys["attention_norm.weight"] = (
                "q_input_layernorm.weight" if full else "input_layernorm.weight"
            )
            for proj in ("k", "v"):
                conv = f"self_attn.{proj}_proj.sconv."
                keys[f"attention.{proj}_conv_weight"] = conv + (
                    "static_weight" if full else "conv1d.weight"
                )
                if full:
                    keys[f"attention.w{proj}_taps.weight"] = conv + "weight_proj.weight"
                    keys[f"{proj}_norm.weight"] = f"{proj}_input_layernorm.weight"
            self._to_hf.update(
                (f"layers.{i}.{native}", f"model.layers.{i}.{hf}")
                for native, hf in keys.items()
            )
        self._from_hf = {hf: native for native, hf in self._to_hf.items()}

    def to_hf(
        self, state_dict: dict[str, torch.Tensor], *, to_quantized_layout: bool = False
    ) -> dict[str, torch.Tensor]:
        if to_quantized_layout:
            raise ValueError(_PACKED_CHECKPOINT_ERROR)
        result = {}
        for key, weight in state_dict.items():
            if key.endswith(".routed_experts.w13.weight"):
                # A feature shard owns disjoint row ranges in [gate rows, up rows].
                # The HF storage reader only accepts contiguous slices per rank.
                if isinstance(weight, DTensor) and any(
                    p.is_shard(2) for p in weight.placements
                ):
                    raise ValueError(
                        "HF I/O does not support feature-sharded W13; "
                        "use expert-axis sharding or native DCP."
                    )
                weight = weight.flatten(1, 2)
            result[self._to_hf[key]] = weight
        return result

    def from_hf(
        self,
        hf_state_dict: dict[str, torch.Tensor],
        *,
        is_quantized_layout: bool = False,
    ) -> dict[str, torch.Tensor]:
        if is_quantized_layout:
            raise ValueError(_PACKED_CHECKPOINT_ERROR)
        return {
            self._from_hf[key]: (
                weight.unflatten(1, (2, -1))
                if key.endswith(".experts.gate_up_proj")
                else weight
            )
            for key, weight in hf_state_dict.items()
        }

    def get_hf_storage_reader(
        self,
        path: str,
        from_quantized: bool = False,
        *,
        thread_count: int | None = None,
    ) -> HuggingFaceStorageReader:
        if from_quantized or (Path(path) / "hf_quant_config.json").exists():
            raise ValueError(_PACKED_CHECKPOINT_ERROR)
        return super().get_hf_storage_reader(path, thread_count=thread_count)
