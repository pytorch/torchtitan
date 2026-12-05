# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Write a trained Qwen3.8 adapter in the Looped Qwen3.8-27B release's layout, for its vLLM plugin.

The plugin (https://github.com/jasontitus/loopedqwen, `vllm_looped_qwen38`) reads
`<name>.safetensors` and the `<name>.json` next to it. `--module` and `--config` name the
training recipe, as for training:

    python -m torchtitan.experiments.looped_depth.export \
        --module torchtitan_recipes.looped_depth.qwen3_8 --config looped_qwen3_8_27b_sft \
        --checkpoint outputs/looped_depth/step-1000 --out adapter/ckpt_1000.safetensors
"""

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

import torch
from safetensors.torch import save_file

from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.config import ConfigLoader
from torchtitan.experiments.looped_depth.model import get_looped_decoder
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.qwen3_5.model import Qwen35Attention, Qwen35Model
from torchtitan.trainer import Trainer

# TorchTitan projection -> (release module group, release projection), for the recipe's LoRA targets.
_PROJECTION_NAMES = {
    "attention.wq": ("self_attn", "q_proj"),
    "attention.wk": ("self_attn", "k_proj"),
    "attention.wv": ("self_attn", "v_proj"),
    "attention.wo": ("self_attn", "o_proj"),
    "attention.out_proj": ("linear_attn", "out_proj"),
    "feed_forward.w2": ("mlp", "down_proj"),
}
_LORA_KEY = re.compile(r"layers\.(\d+)\.(.+)\.(lora_[ab])\.weight")
# The release stores these as bare tensors, without the `.weight` of TorchTitan's Linear.
_BARE_TENSOR = re.compile(r"(.*\.(entry_a|entry_b|mix_a|mix_b))\.weight")


def release_lora_targets(model: Decoder.Config, *, lora_end: int) -> list[str]:
    """The projections the release adapts whole, on layers `[core_start, lora_end)`.

    Example, per layer:

        full attention     -> attention.wq, attention.wk, attention.wv, attention.wo, feed_forward.w2
        GatedDeltaNet      -> attention.out_proj, feed_forward.w2
    """
    # TODO: LoRA on the row slices the release also adapts: GDN in_proj (q, k, v, a, b rows) and
    # the up half of w13, 18.7M parameters. Needs a row-sliced LoRA projection; a whole-projection
    # LoRA would also adapt the z and gate rows, which the release's plugin cannot serve.
    targets = []
    for layer_id in range(model.core_start, lora_end):  # type: ignore[attr-defined]
        attention = model.layers[layer_id].attention
        if isinstance(attention, Qwen35Attention.Config):
            targets += [
                f"layers.{layer_id}.attention.{name}"
                for name in ("wq", "wk", "wv", "wo")
            ]
        else:
            targets.append(f"layers.{layer_id}.attention.out_proj")
        targets.append(f"layers.{layer_id}.feed_forward.w2")
    return targets


def release_key(fqn: str, config: Decoder.Config) -> str:
    """The release's checkpoint key for one adapter parameter.

    Example (core 24-39, coda from 40):

        workspace_entry.entry_a.weight          -> workspace_entry.entry_a
        workspace_entry.norm_s.weight           -> workspace_entry.norm_s.weight
        cross_pass_mixers.3.gamma_pass          -> core_steps.3.mixer.gamma_pass
        layers.30.attention.wq.lora_a.weight    -> core_steps.6.layer.self_attn.q_proj.lora_a
        layers.41.feed_forward.w2.lora_b.weight -> coda.1.mlp.down_proj.lora_b
    """
    lora = _LORA_KEY.fullmatch(fqn)
    if lora is not None:
        layer, projection, factor = int(lora[1]), lora[2], lora[3]
        if layer < config.core_start or projection not in _PROJECTION_NAMES:
            raise ValueError(
                f"{fqn!r} has no release key: the release has LoRA from layer "
                f"{config.core_start} on, on {sorted(_PROJECTION_NAMES)}"
            )

        group, name = _PROJECTION_NAMES[projection]
        if layer < config.core_end:
            return (
                f"core_steps.{layer - config.core_start}.layer.{group}.{name}.{factor}"
            )
        return f"coda.{layer - config.core_end}.{group}.{name}.{factor}"

    if fqn.startswith("cross_pass_mixers."):
        _, index, name = fqn.split(".", 2)
        fqn = f"core_steps.{index}.mixer.{name}"
    elif not fqn.startswith("workspace_entry."):
        raise ValueError(f"{fqn!r} is not a looped-depth adapter parameter")
    bare = _BARE_TENSOR.fullmatch(fqn)
    return fqn if bare is None else bare[1]


def release_metadata(config: Decoder.Config, step: int) -> dict:
    """The release's `<name>.json`: the plugin reads the loop layout and LoRA scale from it.

    `T_max` is the most passes seen in training; the plugin clamps the gate rows of longer
    runs to it. The recipe uses one LoRA rank and alpha for every target.
    """
    lora = config.layers[config.core_start].feed_forward.w2
    # LoRA projection configs are the ones with a `rank`.
    coda_lora_layers = [
        layer
        for layer in config.layers[config.core_end :]
        if hasattr(layer.feed_forward.w2, "rank")
    ]
    return {
        "version": 2,
        "loop_config": {
            "core_start": config.core_start,
            "core_end": config.core_end,
            "num_passes": max(config.train_num_passes),
            "mode": "gated_workspace",
            "mixer_rank": config.cross_pass_mixers[0].mix_a.out_features,
            "entry_rank": config.workspace_entry.entry_a.out_features,
            "lora_rank": lora.rank,
            "lora_alpha": lora.alpha,
            "lora_targets": "routing_and_out",
            "coda_lora_rank": lora.rank,
            "coda_lora_layers": len(coda_lora_layers),
            "per_pass_conditioning": True,
            "fp32_lora_eval": False,
            "max_passes": config.workspace_entry.max_extra_passes + 1,
        },
        "step": step,
        "T_max": max(config.train_num_passes),
    }


def load_adapter(
    checkpoint: Path,
    *,
    model_config: Decoder.Config,
    param_checkpoint_type: Callable[[str], ParamCheckpointType],
) -> dict[str, torch.Tensor]:
    """The adapter's tensors from a one-GPU TorchTitan checkpoint folder, keyed by FQN, in fp32.

    The checkpoint's model file holds exactly the NEW parameters of `param_checkpoint_type`.
    """
    model_files = sorted(checkpoint.glob("model_*.pt"))
    if len(model_files) != 1:
        raise ValueError(
            f"Expected one model file (a one-GPU run) in {checkpoint}, got {model_files}"
        )
    # DTensors pickle their device mesh, so this is not a weights-only load.
    adapter = {
        fqn: tensor.to_local().float()
        for fqn, tensor in torch.load(
            model_files[0], map_location="cpu", weights_only=False
        ).items()
    }

    with torch.device("meta"):
        expected = {
            fqn
            for fqn, _ in model_config.build().named_parameters()
            if param_checkpoint_type(fqn) == ParamCheckpointType.NEW
        }
    if adapter.keys() != expected:
        raise ValueError(
            f"{model_files[0]} holds other tensors than the adapter: missing "
            f"{sorted(expected - adapter.keys())[:3]}, extra {sorted(adapter.keys() - expected)[:3]}"
        )
    return adapter


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Also pass --module and --config: they select the recipe, as for torchtitan.train.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="a step folder, e.g. .../step-1000",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="<name>.safetensors; <name>.json goes next to it",
    )
    # The rest (--module, --config) selects the recipe.
    args, recipe_args = parser.parse_known_args()
    trainer_config = cast(Trainer.Config, ConfigLoader().load(recipe_args))
    checkpointer = trainer_config.checkpointer
    if checkpointer is None or checkpointer.model_param_checkpoint_type_map is None:
        raise ValueError(
            f"Recipe {recipe_args} has no checkpoint map, so its checkpoints are not adapter-only"
        )

    config = trainer_config.model
    # The release's layout names Qwen3.5 projections (`_PROJECTION_NAMES`).
    if not issubclass(config._owner, get_looped_decoder(Qwen35Model)):
        raise ValueError(
            "The release's format is for a looped Qwen3.5-architecture model, got "
            f"{config._owner.__name__}"
        )

    adapter = load_adapter(
        args.checkpoint,
        model_config=config,
        param_checkpoint_type=checkpointer.model_param_checkpoint_type_map.build(),
    )
    step = int(args.checkpoint.name.rsplit("-", 1)[1])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {release_key(fqn, config): tensor for fqn, tensor in adapter.items()},
        str(args.out),
    )
    args.out.with_suffix(".json").write_text(
        json.dumps(release_metadata(config, step), indent=2)
    )


if __name__ == "__main__":
    main()
