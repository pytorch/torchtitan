# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
from collections import Counter
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel
from torchtitan_recipes.tests.models.qwen3 import qwen3_debugmodel

from tests.unit_tests.cpu.components import test_chunked_loss_fsdp


@pytest.mark.multi_gpu
class TestChunkedLossFSDP(test_chunked_loss_fsdp.TestChunkedLossFSDP):
    device_type = "cuda"


# One step of two microbatches. llama3 groups [norm, lm_head]; qwen3 ties
# weights and groups [tok_embeddings, norm, lm_head]. The head group reshards
# after forward only under "always". "forward" counts every gather outside
# autograd, including the chunked loss's unshard before its head passes.
# With deferred reduction, only the last microbatch reshards after backward.
# TODO(stale prefetch): The deferred llama3 cases count one wasted backward
# re-gather: on the last microbatch, the first group's backward prefetch
# targets the previous microbatch's head from a stale post-forward order.
# Remove it once https://github.com/pytorch/pytorch/pull/200476 lands.
# TODO(partial_backward): With FSDPModule.partial_backward
# (https://github.com/pytorch/pytorch/pull/203961), adopted by
# https://github.com/pytorch/torchtitan/pull/5946, a head group shared with
# norm stays gathered for the outer backward under "always" too, so the
# "always" cases lose norm's backward re-gather.
@pytest.mark.parametrize(
    "recipe, reshard_after_forward, deferred, expected",
    [
        # Per microbatch: one gather for norm's forward. The loss and norm's
        # backward reuse it, then norm's backward reshards.
        (llama3_debugmodel, "default", False, {"forward": 2}),
        # The head stays gathered from microbatch 0 through microbatch 1, so
        # one forward gather. The backward gather is the stale prefetch
        # (TODO(stale prefetch): backward 0).
        (llama3_debugmodel, "default", True, {"forward": 1, "backward": 1}),
        # Per microbatch: norm's forward gathers and reshards, the loss gathers
        # again, and norm's backward gathers again after the loss reshards
        # (TODO(partial_backward): backward 0).
        (llama3_debugmodel, "always", False, {"forward": 4, "backward": 2}),
        # Microbatch 0: norm's forward and the loss gather, and the head stays
        # gathered after backward. Microbatch 1: norm's forward reuses it and
        # reshards, the loss gathers, and backward gathers for norm plus the
        # stale prefetch (TODO(partial_backward): drops norm's gather;
        # TODO(stale prefetch): drops the prefetch).
        (llama3_debugmodel, "always", True, {"forward": 3, "backward": 2}),
        # Per microbatch: one gather for tok_embeddings' forward, reused by
        # norm, the loss and backward.
        (qwen3_debugmodel, "default", False, {"forward": 2}),
        # Gathered once in microbatch 0 and kept through microbatch 1. The tied
        # group runs first in forward, so no other group's stale prefetch
        # targets it.
        (qwen3_debugmodel, "default", True, {"forward": 1}),
        # Per microbatch: tok_embeddings' forward gathers and reshards, the
        # loss gathers, and norm's backward gathers after the loss reshards
        # (TODO(partial_backward): backward 0).
        (qwen3_debugmodel, "always", False, {"forward": 4, "backward": 2}),
        # Microbatch 0: tok_embeddings' forward and the loss gather, and the
        # group stays gathered after backward. Microbatch 1: forward reuses it
        # and reshards, the loss gathers, and norm's backward gathers
        # (TODO(partial_backward): backward 0).
        (qwen3_debugmodel, "always", True, {"forward": 3, "backward": 1}),
    ],
)
def test_head_all_gathers(recipe, reshard_after_forward, deferred, expected, tmp_path):
    """A head kept unsharded after forward is not re-gathered in backward."""
    # Each Trainer runs in a fresh process, as in real training, so no process
    # group or mesh state carries over between cases.
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_count_head_all_gathers,
        args=(recipe, reshard_after_forward, deferred, str(tmp_path), queue),
    )
    process.start()
    process.join()
    assert process.exitcode == 0
    assert queue.get(timeout=10) == expected


def _count_head_all_gathers(
    recipe, reshard_after_forward, deferred, dump_folder, queue
):
    os.environ.update(NGPU="2", LOCAL_RANK="0")
    config = recipe(seq_len=16)
    config.comm.backend = "fake"
    config.dump_folder = dump_folder
    config.training.steps = 1
    config.training.disable_accelerator_graphs = True
    # Two microbatches on each of the two fake data-parallel ranks.
    config.training.num_tokens_per_train_step = (
        2 * 2 * config.training.num_tokens_per_microbatch_per_dp_rank
    )
    config.parallelism.fsdp_reshard_after_forward = reshard_after_forward
    config.parallelism.fsdp_defer_gradient_reduction = deferred

    # TODO: Counting relies on FSDP2 internals (_fsdp_param_group.foreach_all_gather,
    # FSDPParam._param_fqn) and torch._C._current_graph_task_id. Move to a public
    # counting point when https://github.com/pytorch/pytorch/pull/203764 removes
    # FSDPParamGroup.
    head_all_gathers = Counter()
    all_gather = _fsdp_param_group.foreach_all_gather

    def counting_all_gather(fsdp_params, *args, **kwargs):
        # The tied weight's FQN is tok_embeddings.weight, so match the final
        # norm, which is in the head group of both models.
        if any(p._param_fqn.split(".")[0] in ("norm", "lm_head") for p in fsdp_params):
            in_backward = torch._C._current_graph_task_id() != -1
            head_all_gathers["backward" if in_backward else "forward"] += 1
        return all_gather(fsdp_params, *args, **kwargs)

    with patch.object(_fsdp_param_group, "foreach_all_gather", counting_all_gather):
        trainer = config.build()
        try:
            trainer.train()
        finally:
            trainer.close()
            dist.destroy_process_group()
    queue.put(dict(head_all_gathers))
