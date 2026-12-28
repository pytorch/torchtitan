# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Convert published Inkling 2 weights into unquantized HF text training weights.

The Transformers state dict is planned on meta; only one output shard (or a
single larger projection) and its conversion temporaries are materialized.
The result loads with AutoModelForCausalLM and with TorchTitan's HF reader.
Vision and MTP are not part of the text CausalLM.
"""

import argparse
import json
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import (
    rename_source_key,
    WeightConverter,
    WeightRenaming,
)


def open_inkling2_text_checkpoint(
    source: Path,
) -> tuple[PreTrainedModel, Callable[[str], torch.Tensor]]:
    """Validate the snapshot; return a meta CausalLM and a reader for each HF parameter."""
    config = AutoConfig.from_pretrained(source).get_text_config()
    if config.model_type not in {"inkling2_text", "inkling2_loop_text"}:
        raise ValueError(f"Unsupported text architecture: {config.model_type}")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    target = model.state_dict()
    # Small uses the same mixed FP4/FP8 storage as the loop model. The loop
    # mapping includes Small's dense transforms and dequantizes both formats.
    # TODO: Recheck the temporary HF dequantization mapping on Transformers upgrades:
    # https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/conversion_mapping.py#L2746
    transforms = get_checkpoint_conversion_mapping("inkling2_loop_text")
    if transforms is None:
        raise ValueError(
            "Inkling 2 checkpoint conversion requires Transformers 5.25.0."
        )
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    by_pattern = {p: t for t in converters for p in t.source_patterns}

    files = json.loads((source / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    groups = json.loads((source / "hf_quant_config.json").read_bytes())["model"][
        "parameter_groups"
    ]
    expected_dtypes = {}
    expected_shapes: dict[str, tuple[int, ...]] = {
        "model.llm.unembed.weight": (config.vocab_size, config.hidden_size)
    }
    for group in groups:
        for key in group["tensors"]:
            if not key.startswith("model.llm."):
                continue
            transform = group["weight_transform"]
            if key in expected_dtypes:
                raise ValueError(f"Duplicate HF weight declaration: {key}")
            if ".mlp.experts." not in key:
                if transform != "cast":
                    raise ValueError(
                        f"Unsupported dense weight format for {key}: {transform}"
                    )
                expected_dtypes[key] = {"float32": "F32", "bfloat16": "BF16"}[
                    group["output_dtype"]
                ]
                continue
            name, _ = rename_source_key(key, renamings, converters)
            experts, rows, columns = target[name].shape
            if (
                transform == "nvfp4_nearest"
                and group.get("weight_scale_format") == "amax_denominator"
                and group["weight_block_shape"] == [1, 16]
            ):
                spec = {
                    "": ("U8", (experts, rows, columns // 2)),
                    "_scale": ("F8_E4M3", (experts, rows, columns // 16)),
                    "_amax": ("F32", (experts,)),
                    "_outer_scale_denominator": ("F32", (1,)),
                }
            elif transform == "mxfp8_nearest" and group["weight_block_shape"] == [
                32,
                32,
            ]:
                spec = {
                    "": ("F8_E4M3", (experts, rows, columns)),
                    "_scale": ("U8", (experts, rows, columns // 32)),
                }
            else:
                raise ValueError(
                    f"Unsupported expert weight format for {key}: {transform}"
                )
            for suffix, (dtype, shape) in spec.items():
                expected_dtypes[key + suffix] = dtype
                expected_shapes[key + suffix] = shape
    if different := expected_dtypes.keys() ^ {
        k for k in files if k.startswith("model.llm.")
    }:
        raise ValueError(f"Missing or unexpected indexed text tensor: {min(different)}")

    inputs: dict[str, dict[str | None, str]] = defaultdict(dict)
    for path in source.glob("*.safetensors"):
        with safe_open(path, framework="pt") as tensors:
            for key in tensors.keys():
                if not key.startswith("model.llm."):
                    continue
                entry = tensors.get_slice(key)
                if files.get(
                    key
                ) != path.name or entry.get_dtype() != expected_dtypes.pop(key):
                    raise ValueError(
                        f"Incorrect shard or storage dtype for {key} in {path.name}"
                    )
                if (
                    key in expected_shapes
                    and tuple(entry.get_shape()) != expected_shapes[key]
                ):
                    raise ValueError(
                        f"Wrong storage shape for {key}: expected {expected_shapes[key]}, got {entry.get_shape()}"
                    )
                name, pattern = rename_source_key(key, renamings, converters)
                if pattern in inputs[name]:
                    raise ValueError(f"Multiple text tensors map to {name} ({pattern})")
                inputs[name][pattern] = key
    if expected_dtypes:
        raise ValueError(f"Missing safetensors data for {min(expected_dtypes)}")
    if different := inputs.keys() ^ target.keys():
        raise ValueError(f"Source does not match target CausalLM: {min(different)}")

    def load(name: str) -> torch.Tensor:
        parts = {}
        for pattern, key in inputs[name].items():
            with safe_open(source / files[key], framework="pt") as f:
                parts[pattern] = f.get_tensor(key)
        if None in parts:
            (value,) = parts.values()
        else:
            transform = by_pattern[next(iter(parts))]
            # Run HF's conversions on the original storage dtypes. In particular,
            # don't round the FP32 amax to BF16 before dequantizing the experts.
            for op in transform.operations:
                parts = op.convert(
                    parts,
                    transform.source_patterns,
                    transform.target_patterns,
                    model=model,
                    config=config,
                    full_layer_name=name,
                )
            (value,) = parts.values()
        assert isinstance(value, torch.Tensor)
        if value.shape != target[name].shape:
            raise ValueError(
                f"Wrong shape for {name}: {value.shape} != {target[name].shape}"
            )
        return value.to(target[name].dtype).contiguous()

    return model, load


def convert_checkpoint(source: Path, output: Path) -> None:
    """Write a fresh HF text checkpoint without materializing the entire CausalLM."""
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Output must be a new directory outside the source checkpoint")
    model, load = open_inkling2_text_checkpoint(source)
    shards = split_torch_state_dict_into_shards(
        model.state_dict(), max_shard_size="2GB"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    size = shards.metadata["total_size"]
    if shutil.disk_usage(output.parent).free < size:
        raise ValueError(f"Text checkpoint needs at least {size:,} free bytes")
    print(
        f"Converting {size:,} bytes of CausalLM state; vision and MTP weights are excluded.",
        flush=True,
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "text"
        staging.mkdir()
        for filename, names in shards.filename_to_tensors.items():
            save_file(
                {name: load(name) for name in names},
                staging / filename,
                metadata={"format": "pt"},
            )
        if shards.is_sharded:
            (staging / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": shards.metadata,
                        "weight_map": shards.tensor_to_filename,
                    },
                    indent=2,
                )
            )
        model.config.architectures = [type(model).__name__]
        model.config.save_pretrained(staging)
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ):
            if (source / name).is_file():
                shutil.copyfile(source / name, staging / name)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert_checkpoint(args.source, args.output)
