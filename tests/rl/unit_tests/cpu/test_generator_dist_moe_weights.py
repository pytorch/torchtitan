# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The RL generator's weight loads with Dist-MoE experts that keep only an inference copy."""

from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.common.config_utils import make_routed_experts_config
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.rl.generator import model as generator_model

dist_moe = pytest.importorskip(
    "dist_moe",
    reason="Dist-MoE integration tests require the optional dist_moe package",
)


def _experts_config(*, hidden_dim: int) -> RoutedExperts.Config:
    return make_routed_experts_config(
        dim=hidden_dim,
        hidden_dim=64,
        num_experts=4,
        top_k=2,
        param_init={
            "w1_EFD": torch.nn.init.zeros_,
            "w2_EDF": torch.nn.init.zeros_,
            "w3_EFD": torch.nn.init.zeros_,
        },
        enable_ep=False,
    )


@pytest.mark.parametrize("fuse_swiglu", [False, True])
def test_generator_weight_loads_refill_block_major_experts_in_place(
    tmp_path, monkeypatch, fuse_swiglu: bool
) -> None:
    """Each generator weight load rewrites the experts' block-major copy in the same tensors.

    A stale copy after a load fails, and so does a new tensor: CUDA graphs keep
    reading the old address. So does losing W13's interleave through FSDP.
    """
    # Set dist_moe's interleave policy at this small shape (D 128, F 64).
    rule_calls = []

    def should_fuse_bf16_swiglu(**kwargs):
        rule_calls.append(kwargs)
        return fuse_swiglu

    monkeypatch.setattr(dist_moe, "should_fuse_bf16_swiglu", should_fuse_bf16_swiglu)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        experts = (
            DistMoeTransform(bf16_block_major_inference=True)
            .transform(_experts_config(hidden_dim=128))
            .build()
        )
        # D 128, F 64: passing F as hidden_dim fails.
        assert rule_calls == [{"hidden_dim": 128, "activation": "swiglu"}]
        initial_weights = {
            name: torch.randn(param.shape) for name, param in experts.named_parameters()
        }
        with torch.no_grad():
            for name, param in experts.named_parameters():
                param.copy_(initial_weights[name])
        fully_shard(
            experts,
            mesh=init_device_mesh("cpu", (1,)),
            reshard_after_forward=False,
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
        )
        experts.set_keep_unsharded_storage(True)
        # Pinned host memory needs a GPU; keep the receive buffers' state dict as is.
        monkeypatch.setattr(
            generator_model,
            "_create_cpu_state_dict",
            lambda state_dict, pin_memory: dict(state_dict),
        )
        # Unshards the experts, as the generator does before its first forward.
        loader = generator_model.ModelStateDictLoader(
            experts,
            checkpointer_config=None,
            model_state_dict_load_mode="cpu_prefetch",
            frozen_param_keys=frozenset(),
            hf_assets_path="/hf",
        )

        def block_major_data(weights: dict[str, torch.Tensor]) -> list[torch.Tensor]:
            """Return the experts' block-major W13 and W2, checked against ``weights``."""
            w13, w2 = experts._weight_operands()
            for prepared, name, interleaved in (
                (w13, "w13.weight", fuse_swiglu),
                (w2, "w2.weight", False),
            ):
                # W13 [E, 2, F, D] -> [E, 2F, D]; W2 [E, D, F] is unchanged.
                expected = dist_moe.prepare_bf16_block_major_weight(
                    weights[name].flatten(1, -2).bfloat16(), fuse_swiglu=interleaved
                )
                assert prepared._interleaved_fc13 == interleaved, name
                assert prepared.block_major_data.equal(expected.block_major_data), name
            return [w13.block_major_data, w2.block_major_data]

        initial_data = block_major_data(initial_weights)
        initial_addresses = [tensor.data_ptr() for tensor in initial_data]

        loaded_weights = {
            name: torch.randn(weight.shape) for name, weight in initial_weights.items()
        }

        def fetch(state_dict: dict[str, torch.Tensor]) -> list[str]:
            with torch.no_grad():
                for key, tensor in state_dict.items():
                    tensor.to_local().copy_(loaded_weights[key])
            return list(state_dict)

        loader.load(fetch)

        loaded_data = block_major_data(loaded_weights)
        assert all(
            loaded is initial
            for loaded, initial in zip(loaded_data, initial_data, strict=True)
        )
        assert [tensor.data_ptr() for tensor in loaded_data] == initial_addresses
    finally:
        dist.destroy_process_group()


def test_generator_rejects_frozen_inference_weight_experts(
    tmp_path, monkeypatch
) -> None:
    """The generator raises at start when frozen experts share an FSDP group with trainable weights.

    layer FSDP group: experts (frozen, e.g. by LoRA on attention) + adapter (trainable)
    each load: refill the experts' shard from their unsharded weight -> impossible:
               these experts keep only their inference copy unsharded
    """
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        layer = torch.nn.Module()
        layer.experts = (
            DistMoeTransform(bf16_block_major_inference=True)
            .transform(_experts_config(hidden_dim=64))
            .build()
        )
        layer.adapter = torch.nn.Linear(64, 64)
        fully_shard(layer, mesh=init_device_mesh("cpu", (1,)))
        # The initial checkpoint load, which normally fills the frozen weights, is not
        # what this test checks.
        monkeypatch.setattr(
            generator_model, "_load_initial_weights", lambda *args, **kwargs: None
        )
        with pytest.raises(ValueError, match="Frozen parameter experts.w13.weight"):
            generator_model.ModelStateDictLoader(
                layer,
                checkpointer_config=Mock(),
                model_state_dict_load_mode="cpu_prefetch",
                frozen_param_keys=frozenset(
                    {"experts.w13.weight", "experts.w2.weight"}
                ),
                hf_assets_path="/hf",
            )
    finally:
        dist.destroy_process_group()
