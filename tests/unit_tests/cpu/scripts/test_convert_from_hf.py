# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
from scripts.checkpoint_conversion.convert_from_hf import convert_from_hf
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.deepseek_v3 import build_model_config
from torchtitan.models.deepseek_v3.state_dict_adapter import DeepSeekV3StateDictAdapter


def test_convert_from_hf_applies_fp8_block_scales(tmp_path):
    config = build_model_config("debugmodel", parallelism=ParallelismConfig())
    # Keep the dense layer to avoid building the MoE experts.
    config = replace(config, layers=config.layers[:1])
    adapter = DeepSeekV3StateDictAdapter(config, None)
    state = config.build().state_dict()
    hf = adapter.to_hf({key: torch.ones_like(t) for key, t in state.items()})

    key = "model.layers.0.self_attn.o_proj.weight"
    rows, cols = hf[key].shape
    hf[key] = torch.full_like(hf[key], 2, dtype=torch.float8_e4m3fn)
    scales = torch.full((rows // 128, cols // 128), 0.25)
    scales[0, 1] = 1.5
    hf[f"{key}_scale_inv"] = scales

    src, dst = tmp_path / "hf", tmp_path / "dcp"
    dcp.save(hf, storage_writer=dcp.HuggingFaceStorageWriter(str(src)))

    with patch("torchtitan.models.deepseek_v3.build_model_config", return_value=config):
        convert_from_hf(src, dst, "deepseek_v3", "debugmodel")

        invalid_dst = tmp_path / "invalid"
        (src / "model.safetensors.index.json").unlink()
        with pytest.raises(ValueError, match="model.safetensors.index.json"):
            convert_from_hf(src, invalid_dst, "deepseek_v3", "debugmodel")
        assert not invalid_dst.exists()

        q_proj = "model.layers.0.self_attn.q_proj.weight"
        hf[q_proj] = hf[q_proj].to(torch.float8_e4m3fn)
        missing_scale = tmp_path / "missing_scale"
        dcp.save(hf, storage_writer=dcp.HuggingFaceStorageWriter(str(missing_scale)))
        with pytest.raises(ValueError, match=r"q_proj\.weight_scale_inv"):
            convert_from_hf(missing_scale, invalid_dst, "deepseek_v3", "debugmodel")
        assert not invalid_dst.exists()

    dcp.load(state, checkpoint_id=dst)
    weight = state["layers.0.attention.wo.weight"]
    expected = torch.full_like(weight, 0.5)
    expected[:128, 128:256] = 3.0
    assert torch.equal(weight, expected)
    assert torch.all(state["norm.weight"] == 1)
