# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch

from torchtitan.rl.transport.model_state_dict_delta_compression import (
    ZstdDeltaCompression,
)


def test_zstd_delta_compression_round_trip():
    codec = ZstdDeltaCompression.Config().build()
    record = torch.arange(256, dtype=torch.uint8).repeat(4)
    payload = codec.compress(record)
    torch.testing.assert_close(codec.decompress(payload), record, rtol=0, atol=0)
