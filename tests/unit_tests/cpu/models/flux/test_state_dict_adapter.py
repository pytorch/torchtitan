# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.flux import build_model_config
from torchtitan.models.flux.state_dict_adapter import FluxStateDictAdapter

_WEIGHT_MAP = {
    "x_embedder.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
    "proj_out.weight": "diffusion_pytorch_model-00002-of-00002.safetensors",
}


def test_resolves_diffusers_transformer_subdir_and_int_shard_indices(tmp_path):
    """A diffusers Flux repo root with model_index.json resolves to transformer/."""
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "FluxPipeline",
                "transformer": ["diffusers", "FluxTransformer2DModel"],
            }
        )
    )
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    (transformer_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": _WEIGHT_MAP})
    )

    config = build_model_config("flux-debug", parallelism=ParallelismConfig())
    adapter = FluxStateDictAdapter(config, hf_assets_path=str(tmp_path))

    assert adapter.hf_assets_path == str(transformer_dir)
    assert os.path.isdir(adapter.hf_assets_path)
    assert adapter.fqn_to_index_mapping == {
        "x_embedder.weight": 1,
        "proj_out.weight": 2,
    }
    assert all(type(idx) is int for idx in adapter.fqn_to_index_mapping.values())


def test_direct_transformer_dir_keeps_path_and_parses_int_indices(tmp_path):
    """Passing the transformer/ directory directly preserves it and parses int shard indices."""
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    (transformer_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": _WEIGHT_MAP})
    )

    config = build_model_config("flux-debug", parallelism=ParallelismConfig())
    adapter = FluxStateDictAdapter(config, hf_assets_path=str(transformer_dir))

    assert adapter.hf_assets_path == str(transformer_dir)
    assert adapter.fqn_to_index_mapping == {
        "x_embedder.weight": 1,
        "proj_out.weight": 2,
    }
    assert all(type(idx) is int for idx in adapter.fqn_to_index_mapping.values())
