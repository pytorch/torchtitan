# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Router replay through each MoE family's decoder, with and without activation remat."""

import copy
import importlib

import pytest
import torch
import torch.distributed as dist
from torch.distributed.elastic.utils.distributed import get_free_port

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.common.moe import TokenChoiceTopKRouter

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# Family -> its smallest MoE flavor.
_MOE_FAMILIES = {
    "qwen3": "debugmodel_moe",
    "qwen3_5": "debugmodel_moe",
    "qwen3_8_flash_next": "debugmodel",
    "deepseek_v3": "debugmodel",
    "kimi_k2_7": "debugmodel",
    "deepseek_v4": "debugmodel",
    "gpt_oss": "debugmodel",
    "kimi_k3": "debugmodel",
    "muse_spark": "debugmodel",
}

# Full remat moves muse_spark's grads without replay too (up to 0.9% relative L2), so those
# get a bound: a replay lost on recompute moves them by more than 100%.
_NOT_BITWISE_WITHOUT_REPLAY = {("muse_spark", "full")}

_REMAT_POLICIES = {
    "full": FullActivationRematConfig(),
    "selective": DefaultActivationRematConfig(),
    "routed_experts_recomputed": ActivationRematConfig(
        save_regions=["*"], recompute_regions=["*routed_experts*"]
    ),
}


@pytest.fixture(scope="module", autouse=True)
def deterministic_algorithms():
    # Without it, gpt_oss's grads differ between two identical runs.
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.fixture(scope="module")
def parallelism_context():
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://localhost:{get_free_port()}",
        rank=0,
        world_size=1,
    )
    yield ParallelismContext(
        dp_replicate=1,
        dp_shard=1,
        cp=1,
        tp=1,
        pp=1,
        ep=1,
        world_size=1,
        enable_sequence_parallel=False,
    )
    dist.destroy_process_group()


def _forward_backward(model, batch, parallelism_context, routed_expert_ids_TLK=None):
    """Return each router's expert ids ``{layer_id: [T, K]}`` and the grads."""
    expert_ids_by_layer = {}

    def record(layer_id):
        def hook(router, args, output):
            # A recompute runs the router again: keep the first forward's ids.
            expert_ids_by_layer.setdefault(layer_id, output[1].detach().clone())

        return hook

    handles = [
        router.register_forward_hook(record(int(layer_name)))
        for layer_name, layer in model.layers.items()
        for router in layer.modules()
        if isinstance(router, TokenChoiceTopKRouter)
    ]
    input_dict = {name: tensor.clone() for name, tensor in batch.items()}
    if routed_expert_ids_TLK is not None:
        input_dict["routed_expert_ids"] = routed_expert_ids_TLK
    model.zero_grad(set_to_none=True)
    # As the trainer does: preprocess without SPMD typechecking, the forward with it.
    with parallelism_context.activate_spmd():
        inputs, _, model_kwargs, _ = model.preprocess_inputs(
            input_dict,
            parallelism_context=parallelism_context,
            parallelism=ParallelismConfig(),
            max_num_documents=4,
        )
    with parallelism_context.activate_spmd(typechecking=True):
        output = model(inputs, **model_kwargs)
    output.float().logsumexp(-1).mean().backward()
    for handle in handles:
        handle.remove()
    grads = {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    return expert_ids_by_layer, grads


def _build_model_and_batch(family, flavor):
    torch.manual_seed(0)
    device = torch.device("cuda")
    module = importlib.import_module(f"torchtitan.models.{family}")
    config = module.build_model_config(flavor, parallelism=ParallelismConfig())
    with torch.device("meta"):
        model = config.build()
    model = model.to(torch.bfloat16)
    model.to_empty(device=device)
    model.init_states()
    model.eval()  # no load-balancing statistics

    num_tokens = 128
    batch = {
        "input": torch.randint(0, 1000, (num_tokens,), device=device),
        "labels": torch.randint(0, 1000, (num_tokens,), device=device),
        # Two documents.
        "positions": torch.cat([torch.arange(80), torch.arange(48)]).to(device),
    }
    return model, batch


@pytest.mark.parametrize("family, flavor", _MOE_FAMILIES.items())
def test_every_router_routes_to_the_replayed_experts_under_remat(
    family, flavor, parallelism_context
):
    model, batch = _build_model_and_batch(family, flavor)
    own_expert_ids_by_layer, _ = _forward_backward(model, batch, parallelism_context)
    assert own_expert_ids_by_layer

    # Each MoE layer replays a set its router didn't pick; dense layers get zeros.
    num_tokens = batch["input"].shape[0]
    top_k = next(iter(own_expert_ids_by_layer.values())).shape[1]
    routed_expert_ids_TLK = torch.zeros(
        num_tokens, len(model.layers), top_k, dtype=torch.int16, device="cuda"
    )
    for layer_id, own_expert_ids_TK in own_expert_ids_by_layer.items():
        num_experts = model.layers[str(layer_id)].feed_forward.router.num_experts
        routed_expert_ids_TLK[:, layer_id] = (own_expert_ids_TK + 1) % num_experts

    expert_ids_by_layer, expected_grads = _forward_backward(
        model, batch, parallelism_context, routed_expert_ids_TLK
    )
    assert expert_ids_by_layer.keys() == own_expert_ids_by_layer.keys()
    for layer_id, expert_ids_TK in expert_ids_by_layer.items():
        torch.testing.assert_close(
            expert_ids_TK.sort(dim=-1).values,
            routed_expert_ids_TLK[:, layer_id].long().sort(dim=-1).values,
            rtol=0,
            atol=0,
            msg=f"layer {layer_id}",
        )

    for name, policy in _REMAT_POLICIES.items():
        remat_model = copy.deepcopy(model)
        policy.apply(
            remat_model,
            block_container_fqns=remat_model._remat_block_container_fqns(),
        )
        _, grads = _forward_backward(
            remat_model, batch, parallelism_context, routed_expert_ids_TLK
        )
        assert grads.keys() == expected_grads.keys()
        for param_name, grad in grads.items():
            expected_grad = expected_grads[param_name]
            if (family, name) in _NOT_BITWISE_WITHOUT_REPLAY:
                relative_l2 = (
                    grad - expected_grad
                ).float().norm() / expected_grad.float().norm()
                assert relative_l2 < 0.05, f"{name}: {param_name}: {relative_l2}"
            else:
                torch.testing.assert_close(
                    grad, expected_grad, rtol=0, atol=0, msg=f"{name}: {param_name}"
                )
