# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RL data movement between actors: the trainer's model state dict to the
generators, and large rollout groups and prompt image files that stay in the rollout workers'
registered memory, read over torch transport (`rdma_rollout_group.py`, `torch_transport_rdma.py`)."""
