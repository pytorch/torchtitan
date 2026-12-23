# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""An ORDERED-effect op for tests: registering it twice would fail, so tests import this."""

import torch


@torch.library.custom_op(
    "torchtitan_graph_trainer_test::ordered_identity", mutates_args=()
)
def _ordered_identity(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@_ordered_identity.register_fake
def _ordered_identity_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


_ordered_identity.register_effect(torch.library.EffectType.ORDERED)
