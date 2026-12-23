# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from dataclasses import dataclass

from torchtitan.distributed.pipeline_parallel import get_module_fqns_per_model_part
from torchtitan.models.kimi_k3 import KimiK3Model
from torchtitan.models.kimi_k3.pipeline_parallel.layout import (
    layer_to_stage_from_split,
    validate_layer_to_stage,
)

from ..model import GraphTrainerModel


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
        """GraphPP with the output residual pinned to the last stage.

        Each hop carries the hidden state and the whole block-residual stack,
        like ``pipeline_kimi_k3`` with ``attn_res_cache=False``.
        """
        parallelism = kwargs["parallelism"]
        if parallelism.pipeline_parallel_module_fqns_per_model_part is None:
            parallelism = copy.copy(parallelism)
            parallelism.pipeline_parallel_module_fqns_per_model_part = (
                get_module_fqns_per_model_part(
                    self,
                    first_stage_module_fqns=self.pipeline_first_stage_module_fqns,
                    last_stage_module_fqns=self.pipeline_last_stage_module_fqns,
                    parallelism_context=kwargs["parallelism_context"],
                    parallelism=kwargs["parallelism"],
                    model_config=kwargs["model_config"],
                )
            )
            kwargs["parallelism"] = parallelism
        split = parallelism.pipeline_parallel_module_fqns_per_model_part
        assert split is not None
        validate_layer_to_stage(
            layer_to_stage_from_split(split),
            len(kwargs["model_config"].layers),
            len(split),
        )
        return super().pipeline(**kwargs)
