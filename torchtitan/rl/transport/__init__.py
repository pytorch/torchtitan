# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RL data movement between actors: the trainer's model state dict to the
generators, and `RDMAObject` (`rdma_object.py`), which moves prompt image files and large rollout
groups (`rdma_rollout_group.py`) by RDMA over torch transport."""
