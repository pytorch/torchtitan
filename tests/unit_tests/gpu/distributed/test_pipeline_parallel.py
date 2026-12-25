# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import pipeline_parallel
from torchtitan.distributed.pipeline_parallel import (
    _static_stage_metadata,
    build_decoder_stage_io,
)
from torchtitan.models.muse_spark import (
    build_model_config as build_muse_spark_model_config,
)
from torchtitan_recipes.tests.models.llama3 import build_model_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention needs CUDA")
@pytest.mark.parametrize("model", ["llama3", "muse_spark"])
def test_static_decoder_stage_metadata_matches_stage_output(model):
    """A middle stage's declared hidden-state metadata matches what a real
    decoder block returns with BF16 parameters (FSDP mixed precision): BF16,
    or Muse Spark's FP32 residual stream."""
    if model == "llama3":
        model_config = build_model_config(
            "debugmodel", parallelism=ParallelismConfig(), attn_backend="flex"
        )
    else:
        model_config = build_muse_spark_model_config(
            "debugmodel", parallelism=ParallelismConfig()
        )
    num_tokens = 128
    stage_io = build_decoder_stage_io(
        parallelism_context=SimpleNamespace(cp=1, tp=1, tp_enabled=False),
        parallelism=ParallelismConfig(),
        training=pipeline_parallel.TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=num_tokens
        ),
        precision=pipeline_parallel.PrecisionConfig(param_dtype="bfloat16"),
        model_config=model_config,
        lm_head_in_loss=True,
    )
    declared = _static_stage_metadata(stage_io, 1, 3)

    # The middle stage of [[tok_embeddings], [layers.0], [norm, lm_head]].
    stage = model_config.build().cuda()
    for name in list(stage.layers.keys())[1:]:
        del stage.layers[name]
    stage.tok_embeddings = stage.norm = stage.lm_head = None
    for param in stage.parameters():
        param.data = param.data.to(torch.bfloat16)
    received = torch.empty_like(declared["input_args"][0], device="cuda").normal_()
    attention_metadata = stage._get_attention_metadata(
        positions=torch.arange(num_tokens, device="cuda")
    )
    output = stage(received, attention_metadata=attention_metadata)

    expected = declared["output_args"][0]
    assert (output.shape, output.dtype) == (expected.shape, expected.dtype), (
        f"{model} stage returns {output.dtype}{tuple(output.shape)}, but the "
        f"metadata declares {expected.dtype}{tuple(expected.shape)}"
    )
