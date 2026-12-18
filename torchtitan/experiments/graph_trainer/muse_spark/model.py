# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

from torchtitan.models.muse_spark import MuseSparkModel

from ..model import GraphTrainerModel


class GraphTrainerMuseSparkModel(GraphTrainerModel, MuseSparkModel):
    # TODO: Support MuseSparkMultimodalModel. Its encoders take per-batch media
    # shapes, which one static-shape trace cannot capture.
    @dataclass(kw_only=True, slots=True)
    class Config(MuseSparkModel.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
