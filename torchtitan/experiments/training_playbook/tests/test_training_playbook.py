# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the invariants the playbook copies from elsewhere: PyTorch's
PP schedule and the models' ShardingConfig placements. Both would drift
silently if PyTorch or a model changed."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.pipelining import schedules

from torchtitan.components.optim.optimizer import AdamW
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.training_playbook.memory.fit import pp_inflight
from torchtitan.experiments.training_playbook.memory.params import (
    build_param_inventory,
    without_flash_attention_kernels,
)


def _peak_inflight_interleaved(pp: int, v: int, num_microbatches: int) -> int:
    """Most chunk-microbatches PP rank 0 holds in PyTorch's Interleaved 1F1B.

    TODO: _calculate_single_rank_operations is private; it is the only way to
    get the schedule's op order without building pipeline stages.
    """
    sched = SimpleNamespace(
        n_local_stages=v,
        microbatches_per_round=pp,
        pp_group_size=pp,
        _n_microbatches=num_microbatches,
    )
    ops = schedules.ScheduleInterleaved1F1B._calculate_single_rank_operations(sched, 0)
    live, peak = 0, 0
    for op in ops:
        if op is None:
            continue
        if op.computation_type == schedules._ComputationType.FORWARD:
            live += 1
            peak = max(peak, live)
        else:
            live -= 1
    return peak


@pytest.mark.parametrize(
    "pp, v, num_microbatches",
    [(2, 2, 8), (4, 2, 8), (4, 4, 16), (8, 2, 8), (8, 4, 64)],
)
def test_pp_inflight_matches_pytorch_interleaved_1f1b(pp, v, num_microbatches):
    assert pp_inflight(pp, v, num_microbatches) == _peak_inflight_interleaved(
        pp, v, num_microbatches
    )


def test_param_inventory_covers_every_parameter():
    from torchtitan.models.deepseek_v3 import build_model_config

    model_config = build_model_config(
        "debugmodel",
        parallelism=ParallelismConfig(
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
            data_parallel_shard_degree=2,
        ),
        seq_len=256,
    )
    inventory = build_param_inventory(
        model_config,
        optimizer_configs=[AdamW.Config(pattern=r".*", lr=1e-4)],
        master_dtype="float32",
        param_dtype="bfloat16",
        expert_precision="bf16",
    )
    with torch.device("meta"), without_flash_attention_kernels():
        model = model_config.build()
    expected = {fqn: tuple(p.shape) for fqn, p in model.named_parameters()}
    assert {r.fqn: tuple(r.shape) for r in inventory} == expected

    # Routed experts are exactly the EP-sharded parameters, and every layer's
    # parameters land in its own FSDP unit.
    for r in inventory:
        assert r.is_expert == (".routed_experts." in r.fqn), r.fqn
    num_layers = len(model_config.layers)
    units = Counter(r.unit for r in inventory)
    assert set(units) == {-1, *range(num_layers), num_layers}
