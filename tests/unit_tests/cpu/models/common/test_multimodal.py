# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.base.module import ModuleDict
from torchtitan.models.kimi_k3 import build_model_config
from torchtitan.models.muse_spark import build_model_config as build_muse_spark_config


def test_multimodal_config_requires_an_encoder() -> None:
    """Kimi K3's vision_encoder is its only encoder, so MultimodalModel.Config
    is the only check that rejects setting it to None."""
    config = build_model_config("debugmodel_mm", parallelism=ParallelismConfig())
    with pytest.raises(ValueError, match="needs at least one of"):
        dataclasses.replace(config, vision_encoder=None)


def test_prefetch_order_without_layers_keeps_embedding_and_encoders() -> None:
    """A pipeline stage can hold the embedding and encoders without a decoder
    layer; the explicit prefetch chain still runs from the embedding into the
    first encoder."""
    config = build_model_config(
        "debugmodel_mm", parallelism=ParallelismConfig(), seq_len=32
    )
    with torch.device("meta"):
        model = config.build()
        model.layers = ModuleDict()
        model.norm = None
        model.lm_head = None
        order = model.storage_sharding_prefetch_order()

    assert order == [model.tok_embeddings, model.vision_encoder]


@pytest.mark.parametrize(
    "dataset_modalities",
    [("vision",), ("vision", "audio")],
)
def test_explicit_prefetch_chain_covers_active_multimodal_encoders(
    dataset_modalities: tuple[str, ...],
) -> None:
    """The explicit FSDP prefetch chain runs through the encoders that execute,
    in forward order. An encoder outside ``dataset_modalities`` is never called,
    so the chain must not prefetch it."""
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        storage_sharding = FullyShardConfig(unshard_in_current_stream=True)
        parallelism = ParallelismConfig(storage_sharding=storage_sharding)
        config = dataclasses.replace(
            build_muse_spark_config(
                "debugmodel_mm", parallelism=parallelism, seq_len=32
            ),
            dataset_modalities=dataset_modalities,
        )
        model = config.build()

        forward_prefetch: dict[torch.nn.Module, list[torch.nn.Module]] = {}
        backward_prefetch: dict[torch.nn.Module, list[torch.nn.Module]] = {}
        original_forward = FSDPModule.set_modules_to_forward_prefetch
        original_backward = FSDPModule.set_modules_to_backward_prefetch

        def record_forward(module, modules):
            forward_prefetch[module] = list(modules)
            return original_forward(module, modules)

        def record_backward(module, modules):
            backward_prefetch[module] = list(modules)
            return original_backward(module, modules)

        with (
            mock.patch.object(
                FSDPModule, "set_modules_to_forward_prefetch", record_forward
            ),
            mock.patch.object(
                FSDPModule, "set_modules_to_backward_prefetch", record_backward
            ),
            mock.patch("torchtitan.distributed.parallelism_context.device_type", "cpu"),
        ):
            model._apply_fsdp(
                parallelism_context=ParallelismContext(
                    dp_replicate=1,
                    dp_shard=1,
                    cp=1,
                    tp=1,
                    pp=1,
                    ep=1,
                    world_size=1,
                    enable_sequence_parallel=False,
                    storage_sharding=storage_sharding,
                ),
                precision=PrecisionConfig(),
                parallelism=parallelism,
            )
    finally:
        dist.destroy_process_group()

    first_layer = model.layers["0"]
    assert forward_prefetch[model.tok_embeddings] == [model.vision_encoder]
    assert backward_prefetch[model.vision_encoder] == [model.tok_embeddings]
    if "audio" in dataset_modalities:
        assert forward_prefetch[model.vision_encoder] == [model.audio_encoder]
        assert forward_prefetch[model.audio_encoder] == [first_layer]
        assert backward_prefetch[model.audio_encoder] == [model.vision_encoder]
        assert backward_prefetch[first_layer] == [model.audio_encoder]
    else:
        assert forward_prefetch[model.vision_encoder] == [first_layer]
        assert backward_prefetch[first_layer] == [model.vision_encoder]
        assert model.audio_encoder not in forward_prefetch
        assert model.audio_encoder not in backward_prefetch
