# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from torchtitan.models.inkling2 import attention


@pytest.fixture(autouse=True)
def uncompiled_flex(monkeypatch):
    # CPU Inductor doesn't return LSE. Exercise public Flex without the outer compile
    # in no-grad forwards; leave the SPMD boundary and dense gradient oracle alone.
    monkeypatch.setattr(
        attention,
        "_compiled_projected_flex_attention",
        attention._projected_flex_attention,
    )
