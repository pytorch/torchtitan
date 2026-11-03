# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint conversion for the released inference namespaces and formats.

The released checkpoint stores block-scaled FP8 and packed E2M1 weights.
``BlockScaledHuggingFaceStorageReader`` loads them slice by slice.

TODO: Replace the reader once PyTorch DCP's quantized HF reader accepts
per-tensor formats from the caller
(https://github.com/pytorch/pytorch/issues/211975). DCP would keep metadata,
slice-to-block mapping and IO; the adapter would keep the format logic here
(``.scale`` keys, 1x32 and 32x32 blocks, packed E2M1) as its
``BlockScaledLayout`` table plus a dequantize function.
"""

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from safetensors import safe_open

from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.tensor import DTensor

from torchtitan.models.common.moe.state_dict_adapter import MoEStateDictAdapter
from torchtitan.models.common.row_sharded_embedding import (
    checkpoint_fragment,
    local_block,
)


@dataclass(frozen=True)
class BlockScaledLayout:
    scale_key: str
    block_rows: int
    block_cols: int
    packed_fp4: bool = False

    def __post_init__(self):
        if self.block_rows <= 0 or self.block_cols <= 0:
            raise ValueError("Quantization block sizes must be positive.")
        if self.packed_fp4 and self.block_cols % 2:
            raise ValueError("Packed FP4 blocks require an even column count.")


class BlockScaledHuggingFaceStorageReader(HuggingFaceStorageReader):
    """Dequantize only the requested rows and the intersecting column blocks.

    Layouts are supplied by the model adapter. Packed FP4 metadata exposes
    logical columns to DCP, while storage reads use packed byte offsets.
    """

    def __init__(self, path, *, layouts: dict[str, BlockScaledLayout], thread_count=1):
        super().__init__(path, thread_count=thread_count)
        self.layouts = layouts
        self._logical_shapes = {}
        with open(Path(path) / "model.safetensors.index.json") as file:
            self._weight_files = json.load(file)["weight_map"]

    def read_metadata(self):
        # TODO: safetensors' Python dtype table lacks F8_E8M0, the released
        # checkpoint's UE8M0 scale dtype, although its reader returns
        # torch.float8_e8m0fnu. DCP's HF metadata reader resolves dtypes through
        # that table. Remove once torchtitan requires a safetensors release
        # with https://github.com/huggingface/safetensors/pull/1101.
        from safetensors import torch as safetensors_torch

        safetensors_torch._TYPES.setdefault("F8_E8M0", torch.float8_e8m0fnu)
        metadata = super().read_metadata()
        for key, layout in self.layouts.items():
            entry = metadata.state_dict_metadata[key]
            assert isinstance(entry, TensorStorageMetadata)
            if layout.packed_fp4:
                if len(entry.size) != 2 or len(entry.chunks) != 1:
                    raise ValueError(
                        "Packed FP4 HF tensors must be complete two-dimensional matrices."
                    )
                entry.size = torch.Size((entry.size[0], entry.size[1] * 2))
                entry.chunks[0].sizes = entry.size
            entry.properties.dtype = torch.float32
            self._logical_shapes[key] = entry.size
        return metadata

    @staticmethod
    def _fp4_values(packed):
        packed = packed.view(torch.uint8)
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
        table = torch.tensor(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ]
        )
        return table[codes.long()]

    def read_data(self, plan, planner):
        quantized_by_file = {}
        unquantized = []
        for request in plan.items:
            key = request.storage_index.fqn
            if key in self.layouts:
                filename = self._weight_files[key]
                quantized_by_file.setdefault(filename, []).append(request)
            else:
                unquantized.append(request)
        for filename, requests in quantized_by_file.items():
            with safe_open(str(Path(self.path) / filename), framework="pt") as file:
                for request in requests:
                    self._read_quantized_request(file, request, planner)
        return super().read_data(replace(plan, items=unquantized), planner)

    def _read_quantized_request(self, f, req, planner):
        key = req.storage_index.fqn
        layout = self.layouts[key]
        row, col = req.storage_offsets
        num_rows, num_cols = req.lengths
        first_col = col // layout.block_cols * layout.block_cols
        last_col = min(
            (col + num_cols + layout.block_cols - 1)
            // layout.block_cols
            * layout.block_cols,
            self._logical_shapes[key][1],
        )
        divisor = 2 if layout.packed_fp4 else 1
        weight = f.get_slice(key)[
            row : row + num_rows, first_col // divisor : last_col // divisor
        ]
        scale_rows = slice(
            row // layout.block_rows,
            (row + num_rows + layout.block_rows - 1) // layout.block_rows,
        )
        scale_cols = slice(
            first_col // layout.block_cols,
            (last_col + layout.block_cols - 1) // layout.block_cols,
        )
        if self._weight_files[key] == self._weight_files[layout.scale_key]:
            scales = f.get_slice(layout.scale_key)[scale_rows, scale_cols].float()
        else:
            with safe_open(
                str(Path(self.path) / self._weight_files[layout.scale_key]),
                framework="pt",
                device="cpu",
            ) as scale_file:
                scales = scale_file.get_slice(layout.scale_key)[
                    scale_rows, scale_cols
                ].float()
        values = self._fp4_values(weight) if layout.packed_fp4 else weight.float()
        row_blocks = (
            torch.arange(row, row + num_rows) // layout.block_rows - scale_rows.start
        )
        col_blocks = (
            torch.arange(first_col, last_col) // layout.block_cols - scale_cols.start
        )
        values = values * scales[row_blocks[:, None], col_blocks[None, :]]
        values = values[:, col - first_col : col - first_col + num_cols]
        target = planner.resolve_tensor(req).detach()
        target.copy_(values)
        planner.commit_tensor(req, target)


class DeepSeekV41StateDictAdapter(MoEStateDictAdapter):
    def __init__(self, model_config, hf_assets_path=None):
        super().__init__(model_config, hf_assets_path)
        self.from_hf_map = {
            "embed.weight": "tok_embeddings.weight",
            "norm.weight": "norm.weight",
            "head.weight": "lm_head.weight",
        }
        # Native Engram tables pad their rows for DP owners; HF keeps the
        # hashed rows only. key -> (num_hash_rows, padded table rows).
        self._engram_rows: dict[str, tuple[int, int]] = {}
        # Meta templates of row-owned tables exported by to_hf on this rank.
        self._engram_layouts: dict[str, DTensor] = {}
        self._num_experts = [
            layer.feed_forward.num_experts for layer in model_config.layers
        ]
        for layer_id, layer in enumerate(model_config.layers):
            self._add_layer(f"layers.{layer_id}", layer)
            if layer.engram is not None:
                self._engram_rows[f"layers.{layer_id}.engram.embed.weight"] = (
                    layer.engram.num_hash_rows,
                    layer.engram.embed.num_embeddings,
                )
        # HF export writes only mapped keys: no FP8 scales, MTP or vision keys.
        if self.fqn_to_index_mapping is not None:
            self.fqn_to_index_mapping = {
                key: index
                for key, index in self.fqn_to_index_mapping.items()
                if key in self.from_hf_map
            }

    def _add_layer(self, prefix, config):
        mapping = self.from_hf_map
        for name in ("wq_a", "q_norm", "wq_b", "wkv", "kv_norm", "wo_a", "wo_b"):
            mapping[
                f"{prefix}.attn.{name}.weight"
            ] = f"{prefix}.attention.{name}.weight"
        mapping[f"{prefix}.attn.attn_sink"] = f"{prefix}.attention.attn_sink.weight"
        if config.attention.compressor is not None:
            for name in ("wkv", "norm", "wgate"):
                if getattr(config.attention.compressor, name) is not None:
                    mapping[
                        f"{prefix}.attn.compressor.{name}.weight"
                    ] = f"{prefix}.attention.compressor.{name}.weight"
        if config.attention.indexer is not None:
            for name in ("wq_b", "weights_proj", "wk", "k_norm"):
                if getattr(config.attention.indexer, name) is not None:
                    mapping[
                        f"{prefix}.attn.indexer.{name}.weight"
                    ] = f"{prefix}.attention.indexer.{name}.weight"
        for sublayer in ("attn", "ffn"):
            for name in ("fn", "base", "scale"):
                mapping[
                    f"{prefix}.hc_{sublayer}_{name}"
                ] = f"{prefix}.hc_{sublayer}.hc_{name}"
        mapping[f"{prefix}.attn_norm.weight"] = f"{prefix}.attention_norm.weight"
        mapping[f"{prefix}.ffn_norm.weight"] = f"{prefix}.ffn_norm.weight"
        mapping[
            f"{prefix}.ffn.gate.weight"
        ] = f"{prefix}.feed_forward.router.gate.weight"
        mapping[f"{prefix}.ffn.gate.bias"] = f"{prefix}.feed_forward.expert_bias_E"
        mapping[
            f"{prefix}.ffn.gate.bias_vl"
        ] = f"{prefix}.feed_forward.expert_bias_vl_E"
        for name in ("w1", "w2", "w3"):
            mapping[
                f"{prefix}.ffn.shared_experts.{name}.weight"
            ] = f"{prefix}.feed_forward.shared_experts.{name}.weight"
        for expert in range(config.feed_forward.num_experts):
            for hf_name, native_name in (
                ("w1.weight", "w1_EFD"),
                ("w2.weight", "w2.weight"),
                ("w3.weight", "w3_EFD"),
            ):
                mapping[
                    f"{prefix}.ffn.experts.{expert}.{hf_name}"
                ] = f"{prefix}.feed_forward.routed_experts.{native_name}"
        if config.engram is not None:
            for name in ("embed.weight", "wkv.weight"):
                mapping[f"{prefix}.engram.{name}"] = f"{prefix}.engram.{name}"
            for name in ("q_weight", "k_weight"):
                mapping[f"{prefix}.engram.{name}"] = f"{prefix}.engram.gate.{name}"

    def to_hf(self, state_dict, *, to_quantized_layout=False):
        state_dict = self._native_fused_linears_to_hf(
            state_dict, split_routed_experts=True
        )
        to_hf_map = {
            native: hf
            for hf, native in self.from_hf_map.items()
            if ".ffn.experts." not in hf
        }
        output = {}
        for key, value in state_dict.items():
            if self._is_expert_weight_key(key):
                match = re.match(r"layers\.(\d+)\.(.*)", key)
                assert match is not None
                layer_id, tail = match.groups()
                projection = {
                    "feed_forward.routed_experts.w1_EFD": "w1",
                    "feed_forward.routed_experts.w2.weight": "w2",
                    "feed_forward.routed_experts.w3_EFD": "w3",
                }[tail]
                hf_abstract = f"layers.{{}}.ffn.experts.{{}}.{projection}.weight"
                native_abstract = f"layers.{{}}.{tail}"
                if isinstance(value, DTensor):
                    self.grouped_expert_weight_placements[
                        native_abstract
                    ] = value.placements
                    self.grouped_expert_weight_shape[native_abstract] = value.shape
                    self.grouped_expert_weight_mesh[native_abstract] = value.device_mesh
                    output.update(
                        self._get_local_experts_weights(
                            hf_abstract, native_abstract, layer_id, value
                        )
                    )
                else:
                    output.update(
                        {
                            hf_abstract.format(layer_id, expert): weight
                            for expert, weight in enumerate(value.unbind(0))
                        }
                    )
            else:
                if key not in to_hf_map:
                    raise ValueError(f"Unmapped V4.1 native checkpoint key: {key}")
                if key in self._engram_rows:
                    value = self._engram_table_to_hf(key, value)
                    if value is None:
                        continue
                output[to_hf_map[key]] = (
                    value.squeeze(-1) if key.endswith("attn_sink.weight") else value
                )
        return output

    def _engram_table_to_hf(self, key, weight_RE):
        """Drop padding rows; a row-owned table exports its rows as a fragment.

        Each owner writes only its hashed rows, so no rank gathers the table.
        Returns None when this rank owns padding rows only.
        """
        num_hash_rows, _ = self._engram_rows[key]
        if not isinstance(weight_RE, DTensor):
            self._engram_layouts.pop(key, None)
            return weight_RE[:num_hash_rows]
        # Keep only a meta template; retaining the export buffer would pin it.
        self._engram_layouts[key] = cast(DTensor, weight_RE.to(device="meta"))
        _, (row_start, feature_start) = local_block(weight_RE)
        local_RE = weight_RE.to_local(grad_placements=weight_RE.placements).detach()
        num_rows = min(local_RE.shape[0], num_hash_rows - row_start)
        if num_rows <= 0:
            return None
        return checkpoint_fragment(
            local_RE.narrow(0, 0, num_rows),
            global_shape=(num_hash_rows, weight_RE.shape[1]),
            global_offsets=(row_start, feature_start),
        )

    def _engram_table_from_hf(self, key, weight_RE):
        """Restore padding rows and, for a row-owned table, its DTensor layout."""
        num_hash_rows, num_table_rows = self._engram_rows[key]
        layout = self._engram_layouts.get(key)
        if layout is None:
            if weight_RE is None or weight_RE.shape[0] != num_hash_rows:
                raise ValueError(f"{key} requires all {num_hash_rows} hashed rows.")
            return F.pad(weight_RE, (0, 0, 0, num_table_rows - num_hash_rows))
        local_shape, (row_start, _) = local_block(layout)
        num_rows = max(0, min(local_shape[0], num_hash_rows - row_start))
        if (0 if weight_RE is None else weight_RE.shape[0]) != num_rows:
            raise ValueError(
                f"{key} requires this rank's {num_rows}-row fragment from to_hf."
            )
        if weight_RE is None:
            weight_RE = torch.zeros(
                0,
                local_shape[1],
                dtype=layout.dtype,
                device=layout.device_mesh.device_type,
            )
        if num_rows < local_shape[0]:
            weight_RE = F.pad(weight_RE, (0, 0, 0, local_shape[0] - num_rows))
        return DTensor.from_local(
            weight_RE,
            layout.device_mesh,
            layout.placements,
            shape=layout.shape,
            stride=layout.stride(),
            run_check=False,
        )

    def from_hf(self, hf_state_dict, *, is_quantized_layout=False):
        output, grouped = {}, {}
        for key, value in hf_state_dict.items():
            if key not in self.from_hf_map:
                raise ValueError(f"Unmapped V4.1 HF checkpoint key: {key}")
            native = self.from_hf_map[key]
            if ".ffn.experts." in key:
                match = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.", key)
                assert match is not None
                layer_id, expert_id = match.groups()
                abstract = native.replace(f"layers.{layer_id}.", "layers.{}.", 1)
                grouped.setdefault(layer_id, {}).setdefault(abstract, {})[
                    int(expert_id)
                ] = value
                if abstract in self.local_experts_indices:
                    weight = self._concatenate_expert_weights_dtensor(
                        grouped, abstract, layer_id
                    )
                else:
                    weight = self._concatenate_expert_weights(
                        grouped,
                        abstract,
                        layer_id,
                        self._num_experts[int(layer_id)],
                    )
                if weight is not None:
                    output[native] = weight
            elif native in self._engram_rows:
                output[native] = self._engram_table_from_hf(native, value)
            else:
                output[native] = (
                    value.unsqueeze(-1) if key.endswith(".attn.attn_sink") else value
                )
        for native in self._engram_layouts.keys() - output.keys():
            # This rank owns padding rows only, so to_hf exported no fragment.
            output[native] = self._engram_table_from_hf(native, None)
        if grouped:
            raise ValueError(
                "HF checkpoint contains an incomplete group of V4.1 expert weights."
            )
        return self._native_fused_linears_from_hf(output, fuse_routed_experts=True)

    def get_hf_storage_reader(self, path, from_quantized=False, *, thread_count=None):
        reader_kwargs = {} if thread_count is None else {"thread_count": thread_count}
        if not from_quantized:
            return HuggingFaceStorageReader(path, **reader_kwargs)
        with open(Path(path) / "model.safetensors.index.json") as file:
            weight_map = json.load(file)["weight_map"]
        layouts = {}
        for key in weight_map:
            if not key.endswith(".weight"):
                continue
            scale_key = key.removesuffix(".weight") + ".scale"
            if scale_key in weight_map:
                packed = ".ffn.experts." in key
                row_scaled = packed or ".engram.embed." in key
                layouts[key] = BlockScaledLayout(
                    scale_key, 1 if row_scaled else 32, 32, packed_fp4=packed
                )
        return BlockScaledHuggingFaceStorageReader(
            path, layouts=layouts, **reader_kwargs
        )
