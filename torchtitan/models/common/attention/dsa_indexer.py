# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch_remat as remat


def project_indexer_qk(q_input, x, wq_b, wk, k_norm, num_heads, head_dim):
    """Produce per-head queries and one normalized key before optional RoPE."""
    q = wq_b(q_input)
    remat.recompute_needs_tensor(q)
    q = q.view(q_input.shape[0], num_heads, head_dim)
    k = wk(x)
    remat.recompute_needs_tensor(k)
    return q, k_norm(k)
