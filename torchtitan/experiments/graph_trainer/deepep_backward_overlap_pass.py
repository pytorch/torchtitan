# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Backward-only entry points for the joint DeepEP overlap scheduler."""

from torchtitan.experiments.graph_trainer.deepep_overlap_pass import (
    deepep_backward_overlap_pass,
    DeepEPBackwardOverlapRecord,
)

__all__ = ["DeepEPBackwardOverlapRecord", "deepep_backward_overlap_pass"]
