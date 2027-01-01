# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch.distributed.checkpoint as dcp
from scripts.checkpoint_conversion.convert_to_hf import convert_to_hf
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel_lora


def test_convert_to_hf_rejects_lora(tmp_path):
    model = llama3_debugmodel_lora().model.build()
    model.init_states()
    src, dst = tmp_path / "dcp", tmp_path / "hf"
    # A model-only checkpoint contains both the frozen base and the adapters.
    dcp.save(model.state_dict(), checkpoint_id=src)

    with pytest.raises(dcp.CheckpointException, match="LoRA"):
        convert_to_hf(src, dst, "llama3", "debugmodel", None, "float32")
    assert not dst.exists()
