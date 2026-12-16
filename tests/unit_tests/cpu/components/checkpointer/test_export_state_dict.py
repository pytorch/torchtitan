# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.components.checkpointer.base import export_state_dict


class ExportStateDictTest(unittest.TestCase):
    def test_preserves_checkpointable_tensor_attributes_across_dtype_cast(self):
        shard = torch.randn(4, 8, dtype=torch.float32)
        expected = {
            "global_shape": (8, 8),
            "global_offsets": ((4, 0),),
            "local_offsets": ((0, 0),),
            "local_sizes": ((4, 8),),
        }
        for name, value in expected.items():
            setattr(shard, name, value)

        exported = export_state_dict(
            {"table.weight": shard}, dtype=torch.bfloat16, model_parts=[]
        )
        converted = exported["table.weight"]

        self.assertEqual(converted.dtype, torch.bfloat16)
        for name, value in expected.items():
            self.assertEqual(getattr(converted, name), value)


if __name__ == "__main__":
    unittest.main()
