# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import shutil
import tempfile
from typing import cast

import pytest
import safetensors.torch
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import (
    HuggingFaceStorageReader,
    HuggingFaceStorageWriter,
)
from torch.distributed.checkpoint._consolidate_hf_safetensors import (
    consolidate_safetensors_files_on_every_rank,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

pytest.importorskip("attn_gym")

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.qwen3_5 import build_model_config, Qwen35Model
from torchtitan.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter


def test_adapter_packs_deltanet_projections_into_one_in_proj() -> None:
    config = cast(
        Qwen35Model.Config,
        build_model_config("debugmodel_mm", parallelism=ParallelismConfig()),
    )
    adapter = Qwen35StateDictAdapter(config, hf_assets_path=None)
    delta_net = config.layers[0].attention
    assert isinstance(delta_net, GDN.Config)
    key_dim = delta_net.n_key_heads * delta_net.key_head_dim
    value_dim = delta_net.n_heads * delta_net.value_head_dim
    prefix = f"{adapter.hf_language_model_prefix}.layers.0.linear_attn"
    hf_state_dict = {
        f"{prefix}.in_proj_qkv.weight": torch.randn(
            2 * key_dim + value_dim, config.dim
        ),
        f"{prefix}.in_proj_z.weight": torch.randn(value_dim, config.dim),
        f"{prefix}.in_proj_a.weight": torch.randn(delta_net.n_heads, config.dim),
        f"{prefix}.in_proj_b.weight": torch.randn(delta_net.n_heads, config.dim),
        "lm_head.weight": torch.randn(2, 3),
    }

    native = adapter.from_hf(dict(hf_state_dict))
    in_proj = native.pop("layers.0.attention.in_proj.weight")
    assert native.keys() == {"lm_head.weight"}
    q, k, v = hf_state_dict[f"{prefix}.in_proj_qkv.weight"].split(
        [key_dim, key_dim, value_dim]
    )
    z, a, b = (hf_state_dict[f"{prefix}.in_proj_{name}.weight"] for name in "zab")
    # Key head g's rows: [q_g | k_g | v_g | z_g | a_g | b_g] (GDN.Config).
    expected = torch.cat(
        [
            torch.cat([t.chunk(delta_net.n_key_heads)[g] for t in (q, k, v, z, a, b)])
            for g in range(delta_net.n_key_heads)
        ]
    )
    assert torch.equal(in_proj, expected)

    restored = adapter.to_hf({**native, "layers.0.attention.in_proj.weight": in_proj})
    assert restored.keys() == hf_state_dict.keys()
    for key, value in hf_state_dict.items():
        assert torch.equal(restored[key], value), key


def test_text_only_flavor_loads_multimodal_checkpoint(tmp_path) -> None:
    """A text-only flavor reads the decoder from a multimodal HF checkpoint
    (``model.language_model.*``) and ignores its vision weights."""
    weight_map = {
        "model.language_model.embed_tokens.weight": "model-00001.safetensors",
        "model.language_model.norm.weight": "model-00001.safetensors",
        "model.visual.merger.norm.weight": "model-00001.safetensors",
        "model.visual.blocks.0.attn.qkv.weight": "model-00001.safetensors",
        "model.visual.blocks.0.attn.qkv.bias": "model-00001.safetensors",
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    config = cast(
        Qwen35Model.Config,
        build_model_config("debugmodel", parallelism=ParallelismConfig()),
    )
    adapter = Qwen35StateDictAdapter(config, hf_assets_path=str(tmp_path))
    assert adapter.hf_language_model_prefix == "model.language_model"

    native = {"tok_embeddings.weight": torch.randn(2, 3), "norm.weight": torch.randn(3)}
    hf_state_dict = adapter.to_hf(native)
    assert hf_state_dict.keys() == {
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    }
    qkv_weight = torch.randn(48, 16)
    qkv_bias = torch.randn(48)
    hf_state_dict["model.visual.merger.norm.weight"] = torch.randn(3)
    hf_state_dict["model.visual.blocks.0.attn.qkv.weight"] = qkv_weight
    hf_state_dict["model.visual.blocks.0.attn.qkv.bias"] = qkv_bias
    restored = adapter.from_hf(dict(hf_state_dict))
    assert restored.keys() == native.keys()

    # Multimodal flavor still splits vision fused QKV into wq/wk/wv.
    mm_cfg = cast(
        Qwen35Model.Config,
        build_model_config("debugmodel_mm", parallelism=ParallelismConfig()),
    )
    mm_restored = Qwen35StateDictAdapter(mm_cfg, hf_assets_path=str(tmp_path)).from_hf(
        {
            "model.visual.blocks.0.attn.qkv.weight": qkv_weight,
            "model.visual.blocks.0.attn.qkv.bias": qkv_bias,
        }
    )
    for idx, proj in enumerate(("wq", "wk", "wv")):
        assert torch.equal(
            mm_restored[f"vision_encoder.layers.0.attn.{proj}.weight"],
            qkv_weight.chunk(3, dim=0)[idx],
        )
        assert torch.equal(
            mm_restored[f"vision_encoder.layers.0.attn.{proj}.bias"],
            qkv_bias.chunk(3, dim=0)[idx],
        )

    # Without an index, a text-only flavor assumes a text-only checkpoint.
    adapter = Qwen35StateDictAdapter(config, hf_assets_path=None)
    assert adapter.hf_language_model_prefix == "model"


def test_from_hf_pipeline_middle_stage_without_embed_or_lm_head() -> None:
    """Intermediate PP stages hold only transformer layers, with neither
    ``embed_tokens`` nor ``lm_head`` in their local state dict."""
    config = cast(
        Qwen35Model.Config,
        build_model_config("debugmodel", parallelism=ParallelismConfig()),
    )
    config.enable_weight_tying = False
    adapter = Qwen35StateDictAdapter(config, hf_assets_path=None)

    native = {"layers.0.attention_norm.weight": torch.randn(config.dim)}
    hf_state_dict = adapter.to_hf(native)
    restored = adapter.from_hf(dict(hf_state_dict))
    assert restored.keys() == native.keys()
    assert torch.equal(
        restored["layers.0.attention_norm.weight"],
        native["layers.0.attention_norm.weight"],
    )

    # Weight-tied models still copy embed_tokens into lm_head when present,
    # and fail when both are absent.
    config.enable_weight_tying = True
    tied_adapter = Qwen35StateDictAdapter(config, hf_assets_path=None)
    embed = torch.randn(2, 3)
    tied_restored = tied_adapter.from_hf({"model.embed_tokens.weight": embed})
    assert tied_restored.keys() == {"tok_embeddings.weight", "lm_head.weight"}
    assert torch.equal(tied_restored["lm_head.weight"], embed)
    with pytest.raises(ValueError, match="missing both 'lm_head.weight'"):
        tied_adapter.from_hf(dict(hf_state_dict))


class Qwen35FeatureShardedW13Test(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 4

    @with_comms
    def test_feature_sharded_routed_w13_hf_save_and_load(self) -> None:
        config = build_model_config("debugmodel", parallelism=ParallelismConfig())
        tt_key = "layers.0.feed_forward.routed_experts.w13.weight"
        hf_key = "model.layers.0.mlp.experts.gate_up_proj"

        # Cover both 2D (EP + feature-sharded FSDP, divisible hidden dim -> column
        # reshard to Shard(3)) and 1D uneven hidden dim (fallback to Replicate).
        cases = (
            (
                init_device_mesh(
                    self.device_type, (2, 2), mesh_dim_names=("ep", "edp_shard")
                ),
                (Shard(0), Shard(2)),
                (4, 2, 4, 8),
                (Shard(0), Shard(2)),
            ),
            (
                init_device_mesh(
                    self.device_type, (self.world_size,), mesh_dim_names=("edp_shard",)
                ),
                (Shard(2),),
                (2, 2, 8, 3),
                None,
            ),
        )

        for mesh, placements, shape, expected_hf_placements in cases:
            full = torch.arange(
                shape[0] * shape[1] * shape[2] * shape[3],
                dtype=torch.float32,
                device=self.device_type,
            ).reshape(shape)
            sharded_w13 = distribute_tensor(full, mesh, placements)
            save_adapter = Qwen35StateDictAdapter(config, hf_assets_path=None)
            exported = save_adapter.to_hf({tt_key: sharded_w13})
            hf_tensor = exported[hf_key]
            self.assertIsInstance(hf_tensor, DTensor)
            if expected_hf_placements is not None:
                self.assertEqual(hf_tensor.placements, expected_hf_placements)

            root_dir = [
                tempfile.mkdtemp() if dist.get_rank() == 0 else None,
            ]
            dist.broadcast_object_list(root_dir, src=0)
            assert root_dir[0] is not None
            sharded_dir = f"{root_dir[0]}/sharded"
            consolidated_dir = f"{root_dir[0]}/hf"

            if dist.get_rank() == 0:
                os.makedirs(sharded_dir, exist_ok=True)
                os.makedirs(consolidated_dir, exist_ok=True)
            dist.barrier()

            try:
                dcp.save(
                    exported,
                    storage_writer=HuggingFaceStorageWriter(
                        path=sharded_dir,
                        save_distributed=True,
                        enable_consolidation=False,
                        fqn_to_index_mapping={hf_key: 1},
                    ),
                )
                consolidate_safetensors_files_on_every_rank(
                    input_dir=sharded_dir,
                    output_dir=consolidated_dir,
                    fqn_to_index_mapping={hf_key: 1},
                )
                dist.barrier()

                saved = safetensors.torch.load_file(
                    f"{consolidated_dir}/model-00001-of-00001.safetensors"
                )
                torch.testing.assert_close(
                    saved[hf_key], full.flatten(1, 2), rtol=0, atol=0
                )

                load_adapter = Qwen35StateDictAdapter(config, hf_assets_path=None)
                dst_w13 = distribute_tensor(torch.zeros_like(full), mesh, placements)
                hf_target = load_adapter.to_hf({tt_key: dst_w13})
                dcp.load(
                    hf_target,
                    storage_reader=HuggingFaceStorageReader(consolidated_dir),
                )
                restored = load_adapter.from_hf(hf_target)[tt_key]
                self.assertIsInstance(restored, DTensor)
                self.assertEqual(restored.placements, placements)
                torch.testing.assert_close(restored.full_tensor(), full, rtol=0, atol=0)
            finally:
                dist.barrier()
                if dist.get_rank() == 0:
                    shutil.rmtree(root_dir[0], ignore_errors=True)
                dist.barrier()
