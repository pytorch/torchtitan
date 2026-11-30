# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RL data movement between actors: the trainer's model state dict to the
generators, prompt image files over Monarch RDMA (`rdma_object.py`), and rollout groups
by RDMA handle over torch transport (`torch_transport_rdma.py`)."""
