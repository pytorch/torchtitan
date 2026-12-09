# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.spmd_types import current_spmd_mesh
from torchtitan.models import (
    deepseek_v3,
    deepseek_v4,
    gpt_oss,
    kimi_k2_7,
    kimi_k3,
    muse_spark,
    qwen3,
    qwen3_5,
    qwen3_8_flash_next,
)


# One MoE debug flavor per model on the shared router.
@pytest.mark.parametrize(
    "model, flavor",
    [
        (qwen3, "debugmodel_moe"),
        (qwen3_5, "debugmodel_moe"),
        (qwen3_8_flash_next, "debugmodel"),
        (deepseek_v3, "debugmodel"),
        (deepseek_v4, "debugmodel"),
        (gpt_oss, "debugmodel"),
        (kimi_k2_7, "debugmodel"),
        (kimi_k3, "debugmodel"),
        (muse_spark, "debugmodel"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_moe_models_list_only_registered_regions(model, flavor: str) -> None:
    """Every default local_compile region on each MoE model is registered."""
    config = model.build_model_config(flavor, parallelism=ParallelismConfig())
    try:
        # Raises if any entry is unregistered.
        LocalCompileConfig(regions=config.local_compile.regions).apply()
    finally:
        # Bindings are process-wide; restore eager for later tests.
        LocalCompileConfig(regions=[]).apply()


@pytest.mark.parametrize(
    "calls, expected_graphs",
    [
        # Trainer + validator: train with grad, then eval without grad (one T).
        ([(256, True, False)] * 2 + [(256, False, False)], 4),
        # Inference across varying T: first T, dynamic T, and T = 1.
        ([(T, False, True) for T in (512, 256, 64, 8, 2, 1, 37)], 6),
    ],
    ids=["trainer_with_validator", "generator"],
)
def test_deepseek_v4_router_region_graphs_per_process(calls, expected_graphs) -> None:
    """Each process mode compiles a fixed number of router graphs below recompile_limit.

    DeepSeek-V4 has 2 router kinds (hash and top-k), so it compiles 2 graphs per call kind.
    """
    graphs = []

    class CountingConfig(LocalCompileConfig):
        @staticmethod
        def _compile(reference, **compile_kwargs):
            def backend(gm, example_inputs):
                graphs.append(gm)
                return gm.forward

            return torch.compile(reference, backend=backend, **compile_kwargs)

    config = deepseek_v4.build_model_config(
        "debugmodel", parallelism=ParallelismConfig()
    )
    routers = [config.layers[i].feed_forward.router.build() for i in (0, -1)]
    assert [router.hash for router in routers] == [True, False]

    # Real runs initialize the SPMD mesh stack before the first forward;
    # initializing it later would add a graph.
    current_spmd_mesh()
    torch._dynamo.reset()
    CountingConfig(regions=["moe_router_topk"]).apply()

    try:
        for num_tokens, training, inference in calls:
            for router in routers:
                router.train(training)
                mode = torch.inference_mode() if inference else contextlib.nullcontext()
                with mode, torch.set_grad_enabled(training):
                    router._score_and_select_experts(
                        gate_TE=torch.randn(
                            num_tokens, router.num_experts, requires_grad=training
                        ),
                        expert_bias_E=None,
                        # Eval ignores padding_mask_T; pass it every call for one mask guard.
                        padding_mask_T=torch.arange(num_tokens) % 11 == 0,
                        input_ids_T=torch.randint(0, 100, (num_tokens,)),
                    )

        # Exact match catches any new guard that pushes this region toward recompile_limit.
        assert len(graphs) == expected_graphs
    finally:
        LocalCompileConfig(regions=[]).apply()
        torch._dynamo.reset()
