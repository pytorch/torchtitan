# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 TP SPMD typechecking contract."""

from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import set_spmd_meshes
from torchtitan.models.common.mtp import get_mtp_token_counts
from torchtitan.models.deepseek_v4 import build_model_config
from torchtitan.models.deepseek_v4.compressor import _hadamard


@pytest.fixture(params=[False, True], ids=["sp_off", "sp_on"])
def tp2_context(request):
    enable_sp = request.param
    # _hadamard caches a tensor whose SPMD type reflects its first user's mesh.
    _hadamard.cache_clear()
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    try:
        # The MoE boundary requires expert parallelism when TP is enabled.
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=2,
            pp=1,
            ep=2,
            world_size=2,
            enable_sequence_parallel=enable_sp,
        )
        with mock.patch(
            "torchtitan.distributed.parallelism_context.device_type", "cpu"
        ):
            context.build_mesh()
        yield context, enable_sp
    finally:
        _hadamard.cache_clear()
        set_spmd_meshes(dense_mesh=None, sparse_mesh=None, dense_sp_enabled=False)
        dist.destroy_process_group()


def test_full_model_forward_typechecks_with_tp(tp2_context):
    """Run training and eval forwards under TP typechecking for SP on and off.

    This catches TP-replicated (R) weights where an invariant (I) gradient is
    expected, and malformed 2-D partition specs for the 3-D sparse-attention
    tensors. The SP-off HC weights were the doubled-gradient regression.
    """
    context, enable_sp = tp2_context
    seq_len = 32
    parallelism = ParallelismConfig(
        tensor_parallel_degree=2,
        expert_parallel_degree=2,
        enable_sequence_parallel=enable_sp,
    )
    config = build_model_config("debugmodel", seq_len=seq_len, parallelism=parallelism)
    with torch.device("meta"):
        model = config.build()
    model.to_empty(device="cpu")
    model.init_states(buffer_device=torch.device("cpu"))
    model._parallelize(context)

    positions = torch.arange(seq_len)
    batch = {
        "input": torch.zeros(seq_len, dtype=torch.long),
        "labels": torch.zeros(seq_len, dtype=torch.long),
        "positions": positions,
        "padding_mask": torch.zeros(seq_len, dtype=torch.bool),
    }
    _, routing_counts = get_mtp_token_counts(
        target_mask=torch.ones(seq_len, dtype=torch.bool),
        positions=positions,
        padding_mask=batch["padding_mask"],
        num_mtp_layers=0,
    )
    # Input annotations are assigned during preprocessing, before typechecking.
    with context.activate_spmd():
        inputs, _, model_kwargs, _ = model.preprocess_inputs(
            batch,
            parallelism_context=context,
            parallelism=parallelism,
            global_routing_token_counts=routing_counts,
        )
    with context.activate_spmd(typechecking=True):
        model(inputs, **model_kwargs)
    model.eval()
    with context.activate_spmd(typechecking=True), torch.no_grad():
        model(inputs, **model_kwargs)
