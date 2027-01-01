# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import HuggingFaceStorageWriter
from torchtitan.components.checkpointer import export_state_dict, ModelWrapper
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.config.transform.lora import is_lora_parameter

if __package__:
    from scripts.checkpoint_conversion.utils import build_model_config_for_conversion
else:
    from utils import (  # pyrefly: ignore [missing-import]
        build_model_config_for_conversion,
    )


class _HFExportLoadPlanner(dcp.DefaultLoadPlanner):
    def create_local_plan(self) -> dcp.LoadPlan:
        # DCP loads only the keys requested by the base model, skipping any adapters.
        assert self.metadata is not None
        for key in self.metadata.state_dict_metadata:
            if key.endswith(".weight") and is_lora_parameter(key):
                raise ValueError(
                    "Cannot export this checkpoint to Hugging Face because "
                    f"conversion would drop LoRA weights such as {key}."
                )
        return super().create_local_plan()


@torch.inference_mode()
def convert_to_hf(
    input_dir,
    output_dir,
    model_name,
    model_flavor,
    hf_assets_path,
    export_dtype,
):
    # load model and model args so that we can get the state dict shape
    model_config = build_model_config_for_conversion(model_name, model_flavor)

    with torch.device("cpu"):
        model = model_config.build()
    adapter_cls = type(model).state_dict_adapter_cls
    model = ModelWrapper(model)

    assert adapter_cls is not None, (
        "trying to convert checkpoint from DCP to HF safetensors format, "
        "but the model has no state dict adapter."
    )
    sd_adapter = adapter_cls(model_config, hf_assets_path)

    # allocate state dict memory with empty weights to load checkpoint
    state_dict = model.snapshot_state_dict()
    dcp.load(
        state_dict,
        checkpoint_id=input_dir,
        planner=_HFExportLoadPlanner(),
    )

    # apply export dtype, then convert state dict tt->hf
    state_dict = export_state_dict(
        state_dict, dtype=TORCH_DTYPE_MAP[export_dtype], model_parts=model.model
    )
    hf_state_dict = sd_adapter.to_hf(state_dict)

    storage_writer = HuggingFaceStorageWriter(
        path=output_dir,
        save_distributed=True,
        fqn_to_index_mapping=sd_adapter.fqn_to_index_mapping,
        enable_consolidation=True,
        thread_count_consolidation=5,
    )

    dcp.save(
        hf_state_dict,
        storage_writer=storage_writer,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert DCP weights to HF format.")
    parser.add_argument(
        "input_dir", type=Path, help="Input directory with DCP weights."
    )
    parser.add_argument(
        "output_dir", type=Path, help="Output directory for HF checkpoint."
    )
    parser.add_argument(
        "--hf_assets_path",
        type=Path,
        help="Path to HF assets directory. This is used to get the model.safetensors.index.json mapping",
        default="./assets/hf/Llama-3.1-8B",
    )
    parser.add_argument("--model_name", type=str, nargs="?", default="llama3")
    parser.add_argument("--model_flavor", type=str, nargs="?", default="8B")
    parser.add_argument(
        "--export_dtype",
        type=str,
        nargs="?",
        choices=["float16", "bfloat16", "float32"],
        default="float32",
        help="Export dtype for HF checkpoint (default: float32)",
    )
    args = parser.parse_args()

    convert_to_hf(
        args.input_dir,
        args.output_dir,
        args.model_name,
        args.model_flavor,
        args.hf_assets_path,
        args.export_dtype,
    )
