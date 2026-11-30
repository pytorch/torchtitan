# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch


def split_kv_projection(weight, nope_dim, value_dim):
    """Split the local MLA projection into per-head key and value weights."""
    return weight.unflatten(0, (-1, nope_dim + value_dim)).split(
        (nope_dim, value_dim), dim=1
    )


def absorb_query(q_nope, key_weight):
    return torch.einsum("thn,hnl->thl", q_nope, key_weight)


def project_value(latent, value_weight):
    return torch.einsum("thl,hvl->thv", latent, value_weight)
