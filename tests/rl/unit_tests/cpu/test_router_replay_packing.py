# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native packing transports routes of input tokens, not shifted sampled labels."""

import pickle
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.qwen3 import build_model_config
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.batcher import Batcher
from torchtitan.rl.trainer.training_sample_builder import TrainingSample


def _batcher(*, replay=True):
    return Batcher.Config(per_sample_pad_multiple=4).build(
        num_tokens_per_microbatch_per_dp_rank=12,
        max_context_length=12,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=0.5,
        replay_routed_experts=replay,
    )


def _sample(first, length, dtype=np.uint8):
    token_ids = np.arange(first, first + length + 1)
    return TrainingSample(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=first, turn_id=0),
        min_policy_version=0,
        max_policy_version=0,
        token_ids=token_ids,
        loss_mask=np.ones(length + 1, dtype=bool),
        logprobs=np.arange(length + 1, dtype=np.float32),
        advantage=np.ones(length + 1, dtype=np.float32),
        routed_expert_ids=np.stack([token_ids[:-1], token_ids[:-1] + 1], axis=-1)
        .astype(dtype)
        .reshape(length, 1, 2),
    )


@pytest.mark.parametrize(
    "dtype,transport", [(np.uint8, torch.uint8), (np.uint16, torch.int32)]
)
def test_routes_pack_between_sample_and_rank_padding_and_pickle(dtype, transport):
    microbatch = _batcher()._pack_training_samples(
        [_sample(10, 2, dtype), _sample(20, 3, dtype)]
    )
    ids = microbatch.model_kwargs["routed_expert_ids"]
    assert ids.dtype == transport
    assert ids[:, 0, 0].tolist() == [10, 11, 0, 0, 20, 21, 22, 0, 0, 0, 0, 0]
    assert microbatch.input.tolist() == ids[:, 0, 0].tolist()
    assert microbatch.labels.tolist() == [11, 12, 0, 0, 21, 22, 23, 0, 0, 0, 0, 0]
    assert microbatch.generator_logprobs.tolist() == [
        1.0,
        2.0,
        0.0,
        0.0,
        1.0,
        2.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    restored = pickle.loads(pickle.dumps(microbatch))
    assert torch.equal(restored.model_kwargs["routed_expert_ids"], ids)
    moved = restored.to_input_dict("meta")
    assert moved["routed_expert_ids"].device.type == "meta"
    assert moved["loss_kwargs"]["generator_logprobs"].device.type == "meta"


def test_uint16_routes_do_not_overflow_signed_transport():
    sample = _sample(10, 2, np.uint16)
    sample.routed_expert_ids[:] = [32768, 65535]
    ids = _batcher()._pack_training_samples([sample]).model_kwargs["routed_expert_ids"]
    assert ids[:2, 0].tolist() == [[32768, 65535], [32768, 65535]]


@pytest.mark.parametrize(
    "case", ["missing", "mixed", "rows", "shape", "float", "duplicate"]
)
def test_packing_rejects_incomplete_or_invalid_routes(case):
    samples = [_sample(10, 2), _sample(20, 2)]
    if case == "missing":
        for sample in samples:
            sample.routed_expert_ids = None
    elif case == "mixed":
        samples[1].routed_expert_ids = None
    elif case == "rows":
        samples[0].routed_expert_ids = samples[0].routed_expert_ids[:1]
    elif case == "shape":
        samples[1].routed_expert_ids = np.tile(samples[1].routed_expert_ids, (1, 2, 1))
    elif case == "float":
        samples[0].routed_expert_ids = samples[0].routed_expert_ids.astype(np.float32)
    elif case == "duplicate":
        samples[0].routed_expert_ids[:] = 0
    with pytest.raises(ValueError, match="[Ee]xpert|[Rr]outer replay"):
        _batcher()._pack_training_samples(samples)


class _ZeroAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner_attention = nn.Identity()

    def forward(self, x, *args, **kwargs):
        return torch.zeros_like(x)


class _CPUExperts(nn.Module):
    """CPU expert oracle; the real Decoder, Qwen block, MoE and router still run."""

    def __init__(self, num_experts, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, dim))
        self.seen_ids = None

    def forward(self, x, scores, ids, routing_map, **kwargs):
        self.seen_ids = ids.detach().clone()
        return (x[:, None] * self.weight[ids] * scores[:, :, None]).sum(1)


def test_decoder_dispatches_different_replay_ids_to_each_layer_and_backpropagates():
    config = build_model_config("debugmodel_moe", parallelism=ParallelismConfig())
    config = replace(config, layers=config.layers[:2])
    model = config.build()
    model.init_states()
    num_experts = model.layers["0"].feed_forward.router.num_experts
    top_k = model.layers["0"].feed_forward.router.top_k
    for layer in model.layers.values():
        layer.attention = _ZeroAttention()
        layer.feed_forward.routed_experts = _CPUExperts(num_experts, config.dim)
    ids = torch.stack(
        [
            torch.arange(top_k).expand(4, -1),
            (torch.arange(top_k) + top_k).expand(4, -1),
        ],
        dim=1,
    ).to(torch.uint8)
    output = model(
        torch.arange(4),
        routed_expert_ids=ids,
        aux_loss_denominators=torch.tensor([4]),
    )
    output.square().mean().backward()
    for index, layer in enumerate(model.layers.values()):
        assert torch.equal(
            layer.feed_forward.routed_experts.seen_ids, ids[:, index].long()
        )
        assert layer.feed_forward.router.gate.weight.grad.abs().sum() > 0
        assert layer.feed_forward.routed_experts.weight.grad.abs().sum() > 0
