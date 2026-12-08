# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RL data movement between actors: the trainer's model state dict to the
generators, large values over RDMA (`RDMAObject`), such as training
samples (`RDMAObject.register`), and a value with its tensors from one
rank to the others of a process group (`broadcast_object_and_tensors`), such
as a DP replica's packed microbatches."""

from torchtitan.rl.transport.process_group_broadcast import broadcast_object_and_tensors

__all__ = ["broadcast_object_and_tensors"]
