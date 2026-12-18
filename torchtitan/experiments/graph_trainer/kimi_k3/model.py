# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from dataclasses import dataclass

from torchtitan.distributed.pipeline_parallel import get_module_fqns_per_model_part
from torchtitan.models.kimi_k3 import KimiK3Model
from torchtitan.models.kimi_k3.pipeline_parallel import (
    build_attn_res_routing,
    require_loop_style,
)
from torchtitan.models.kimi_k3.pipeline_parallel.cache import PPRankLocalCache

from ..model import GraphTrainerModel
from .stage import GraphAttnResPipelineStage


class GraphTrainerKimiK3Model(GraphTrainerModel, KimiK3Model):
    # TODO: Support KimiK3MultimodalModel. Its vision encoder reads image grids
    # on the host and builds per-batch shapes, which one static-shape trace
    # cannot capture.
    @dataclass(kw_only=True, slots=True)
    class Config(KimiK3Model.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)

    def pipeline(self, **kwargs):
        """GraphPP with eager ``pipeline_kimi_k3``'s split and block transport.

        The output residual is pinned to the last stage, and each hop carries
        the hidden state plus the attention-residual blocks the receiving rank
        does not already hold, like eager's default ``attn_res_cache=True``.
        """
        parallelism = kwargs["parallelism"]
        split = parallelism.pipeline_parallel_module_fqns_per_model_part
        if split is None:
            split = get_module_fqns_per_model_part(
                self,
                first_stage_module_fqns=self.pipeline_first_stage_module_fqns,
                last_stage_module_fqns=self.pipeline_last_stage_module_fqns,
                parallelism_context=kwargs["parallelism_context"],
                parallelism=parallelism,
                model_config=kwargs["model_config"],
            )
            parallelism = copy.copy(parallelism)
            parallelism.pipeline_parallel_module_fqns_per_model_part = split
            kwargs["parallelism"] = parallelism

        # Stages are built before the schedule, so assume the loop-style
        # assignment the rank store needs and check it against the schedule.
        pp = kwargs["parallelism_context"].pp
        layout, stage_metadata = build_attn_res_routing(
            kwargs["model_config"],
            split=split,
            stage_to_rank={stage: stage % pp for stage in range(len(split))},
            attn_res_cache=True,
            parallelism_context=kwargs["parallelism_context"],
            parallelism=parallelism,
            training=kwargs["training"],
            precision=kwargs["precision"],
            loss_fn=kwargs["loss_fn"],
        )
        store = PPRankLocalCache()
        stages: list[GraphAttnResPipelineStage] = []

        def build_stage(submodule, *, stage_index, **stage_kwargs):
            stage = GraphAttnResPipelineStage(
                submodule,
                stage_index=stage_index,
                **stage_kwargs,
                **stage_metadata[stage_index],
            )
            stage.set_routing(layout, store)
            stages.append(stage)
            return stage

        runtime, model_parts, has_first_stage, has_last_stage = super().pipeline(
            **kwargs, build_stage=build_stage
        )
        require_loop_style(
            runtime.schedule, dict(stages[0].stage_index_to_group_rank), pp
        )
        return runtime, model_parts, has_first_stage, has_last_stage
