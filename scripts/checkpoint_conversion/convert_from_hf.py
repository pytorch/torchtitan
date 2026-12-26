# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from torchtitan.components.checkpointer import ModelWrapper

if __package__:
    from scripts.checkpoint_conversion.utils import build_model_config_for_conversion
else:
    from utils import (  # pyrefly: ignore [missing-import]
        build_model_config_for_conversion,
    )


@torch.inference_mode()
def convert_from_hf(input_dir, output_dir, model_name, model_flavor):
    # DCP copies an unpaired FP8 weight as-is. Its scale may be in another shard.
    scale_keys: set[str] = set()
    required_scale_keys: set[str] = set()
    for shard in Path(input_dir).glob("*.safetensors"):
        with safe_open(shard, framework="pt") as tensors:
            for key in tensors.keys():
                if key.endswith(".weight_scale_inv"):
                    scale_keys.add(key)
                elif key.endswith(".weight"):
                    dtype = tensors.get_slice(key).get_dtype()
                    if dtype.startswith("F8_"):
                        required_scale_keys.add(f"{key}_scale_inv")
    if missing := required_scale_keys - scale_keys:
        raise ValueError(f"Missing FP8 block scale {min(missing)}")

    from_quantized = bool(scale_keys)
    if from_quantized:
        index_path = Path(input_dir) / "model.safetensors.index.json"
        if not index_path.is_file():
            raise ValueError(f"FP8 conversion requires {index_path}")
        with index_path.open() as f:
            weight_map = json.load(f)["weight_map"]
        for scale_key in scale_keys:
            weight_key = scale_key.removesuffix("_scale_inv")
            if weight_key not in weight_map or scale_key not in weight_map:
                raise ValueError(
                    f"{index_path} must map both {weight_key} and {scale_key}"
                )

    # initialize model to allocate memory for state dict
    model_config = build_model_config_for_conversion(model_name, model_flavor)

    with torch.device("cpu"):
        model = model_config.build()
    adapter_cls = type(model).state_dict_adapter_cls
    model = ModelWrapper(model)

    assert adapter_cls is not None, (
        "trying to convert checkpoint from HF to DCP safetensors format, "
        "but the model has no state dict adapter."
    )
    sd_adapter = adapter_cls(model_config, None)
    # get state dict in tt format with allocated memory
    state_dict = model.snapshot_state_dict()
    # convert empty state dict to hf format so that hf weights can be loaded into it
    hf_state_dict = sd_adapter.to_hf(state_dict, to_quantized_layout=from_quantized)
    dcp.load(
        hf_state_dict,
        storage_reader=sd_adapter.get_hf_storage_reader(str(input_dir), from_quantized),
    )
    # convert state dict format back hf->tt and save
    state_dict = sd_adapter.from_hf(hf_state_dict, is_quantized_layout=from_quantized)
    dcp.save(
        state_dict,
        checkpoint_id=output_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert HF checkpoint to DCP format.")
    parser.add_argument(
        "input_dir", type=Path, help="Input directory with HF checkpoint"
    )
    parser.add_argument("output_dir", type=Path, help="Output directory for DCP.")
    parser.add_argument("--model_name", type=str, nargs="?", default="llama3")
    parser.add_argument("--model_flavor", type=str, nargs="?", default="8B")
    args = parser.parse_args()

    convert_from_hf(
        args.input_dir,
        args.output_dir,
        args.model_name,
        args.model_flavor,
    )
