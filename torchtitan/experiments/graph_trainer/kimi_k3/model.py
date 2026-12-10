# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import Any

from torch._dynamo.decorators import mark_unbacked

from torchtitan.models.kimi_k3 import KimiK3Model, KimiK3MultimodalModel

from ..model import GraphTrainerModel


class GraphTrainerKimiK3Model(GraphTrainerModel, KimiK3Model):
    @dataclass(kw_only=True, slots=True)
    class Config(KimiK3Model.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)

    def parallelize(self, *, parallelism_context, **kwargs):
        # TODO: Kimi K3 CP needs its ContextParallelTransform attention
        # backends traced and validated under GraphTrainer.
        if parallelism_context.cp_enabled:
            raise ValueError(
                "Context parallelism is not supported for GraphTrainer Kimi K3."
            )
        return super().parallelize(parallelism_context=parallelism_context, **kwargs)

    def pipeline(self, **kwargs):
        # TODO: GraphPP does not route Kimi K3's attention-residual blocks
        # between stages (see pipeline_kimi_k3).
        raise ValueError(
            "Pipeline parallelism is not supported for GraphTrainer Kimi K3."
        )


class GraphTrainerKimiK3MultimodalModel(GraphTrainerKimiK3Model, KimiK3MultimodalModel):
    """Kimi K3 with its vision encoder, traced once for every image layout.

    The leading dims of ``pixel_values`` (packed patches) and ``grid_thw``
    (images) stay symbolic in the trace; the encoder derives every other shape
    from them, so one graph replays any microbatch's image layout.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GraphTrainerKimiK3Model.Config, KimiK3MultimodalModel.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)

    def parallelize(self, *, parallelism_context, training, **kwargs):
        # TODO: SimpleFSDP shards over dp_shard x cp, which would sum the
        # CP-invariant vision encoder's gradients over CP; eager FSDP2 shards
        # encoders over dp_shard only.
        if parallelism_context.cp_enabled:
            raise ValueError(
                "Context parallelism is not supported for GraphTrainer "
                "multimodal Kimi K3."
            )
        # TODO: GraphTrainer accumulates gradients through GraphPP, whose
        # forward/backward split loses the metadata of the unbacked vision sizes.
        dp_degree = (
            parallelism_context.get_mesh("dp").size()
            if parallelism_context.dp_enabled
            else 1
        )
        if training.num_tokens_per_train_step not in (
            -1,
            training.num_tokens_per_microbatch_per_dp_rank * dp_degree,
        ):
            raise ValueError(
                "Gradient accumulation is not supported for GraphTrainer "
                "multimodal Kimi K3."
            )
        return super().parallelize(
            parallelism_context=parallelism_context, training=training, **kwargs
        )

    def pipeline(self, **kwargs):
        # TODO: GraphPP for the vision encoder's first-stage inputs.
        raise ValueError(
            "Pipeline parallelism is not supported for GraphTrainer multimodal "
            "Kimi K3."
        )

    def preprocess_inputs(
        self, input_dict: dict[str, Any], **kwargs: Any
    ) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
        inputs, labels, extra_kwargs, loss_kwargs = super().preprocess_inputs(
            input_dict, **kwargs
        )
        # Unbacked rather than mark_dynamic: tracing a one-image microbatch
        # would otherwise specialize the image count to 1. Every item (the
        # dummy too) has at least one kh x kw merged token.
        kernel_h, kernel_w = self.vision_encoder.merge_kernel_size
        mark_unbacked(extra_kwargs["pixel_values"], 0, min=kernel_h * kernel_w)
        mark_unbacked(extra_kwargs["grid_thw"], 0, min=1)
        return inputs, labels, extra_kwargs, loss_kwargs
