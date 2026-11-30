# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import apply_fsdp_to_multimodal_encoder
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.storage import FullyShardConfig
from torchtitan.distributed.utils import dtensor_rng_tracker_off
from torchtitan.models.base.module import Module
from torchtitan.models.muse_spark.flavors import muse_spark_navit_encoder_config
from torchtitan.models.muse_spark.vision_encoder import NaViTEncoder


pytestmark = pytest.mark.multi_gpu


class _VisionEncoder(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _Block(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.feed_forward = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.feed_forward(x)


class _TinyVLM(Module):
    """The module shape ``FullyShardConfig.apply_to_decoder`` reads, plus a vision encoder.

    Mirrors how the VLMs (qwen3_5, kimi_k2_7, kimi_k3, muse_glimmer) compose the
    two helpers: the encoder is sharded first as one unit, then the decoder walks
    the embedding / blocks / head and finally shards the root.
    """

    def __init__(self, dim: int = 32, vocab: int = 64, n_layers: int = 2):
        super().__init__()
        self.enable_weight_tying = False
        self.tok_embeddings = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleDict(
            {str(i): _Block(dim) for i in range(n_layers)},
        )
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.vision_encoder = _VisionEncoder(dim)

    def forward(self, tokens: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
        h = self.tok_embeddings(tokens) + self.vision_encoder(pixels)
        for block in self.layers.values():
            h = block(h)
        return self.lm_head(self.norm(h))

    def init_weights(self) -> None:
        for p in self.parameters():
            nn.init.normal_(p, std=0.02)


def _offload_policy(module: nn.Module) -> object | None:
    """The offload policy of the FSDP group that owns ``module``'s parameters.

    The root group is skipped: every parameter belongs to a nested group here, so
    the root carries no param group of its own.
    """
    state = _get_module_fsdp_state(module)
    assert state is not None, f"{type(module).__name__} was not sharded"
    group = state._fsdp_param_group
    assert group is not None, f"{type(module).__name__} owns no parameters"
    return group.offload_policy


def _vision_inputs(
    encoder: NaViTEncoder,
    *,
    has_image: bool,
    device_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    grid_size = encoder.downsample_factor
    pixel_values = (
        torch.randn(
            grid_size**2,
            encoder.conv1_linear.in_features,
            device=device_type,
            dtype=torch.bfloat16,
        )
        if has_image
        else torch.zeros(
            grid_size**2,
            encoder.conv1_linear.in_features,
            device=device_type,
        )
    )
    grid_thw = torch.tensor(
        [[1, grid_size, grid_size]],
        device=device_type,
        dtype=torch.int64,
    )
    return pixel_values, grid_thw


class TestVisionEncoderCPUOffload(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    def _build(self, cpu_offload: bool) -> _TinyVLM:
        mesh = self.build_device_mesh()
        with torch.device("meta"):
            model = _TinyVLM()

        apply_fsdp_to_multimodal_encoder(
            model.vision_encoder,
            mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cpu_offload=cpu_offload,
        )
        with (
            patch(
                "torchtitan.distributed.fsdp.resolve_fsdp_mesh",
                return_value=(mesh, None),
            ),
            patch(
                "torchtitan.distributed.fsdp.resolve_sparse_fsdp_mesh",
                return_value=(None, None),
            ),
        ):
            FullyShardConfig().apply_to_decoder(
                model,  # pyrefly: ignore [bad-argument-type]
                parallelism_context=cast(
                    ParallelismContext, SimpleNamespace(pp_enabled=False, ep=1)
                ),
                precision=PrecisionConfig(),
                parallelism=ParallelismConfig(fsdp_enable_cpu_offloading=cpu_offload),
            )
        # trainer.py materializes the whole model on CPU under cpu offload.
        model.to_empty(device="cpu" if cpu_offload else self.device_type)
        with torch.no_grad():
            model.init_weights()
        return model

    @with_comms
    def test_vision_encoder_gets_the_same_offload_policy_as_the_decoder(self) -> None:
        model = self._build(cpu_offload=True)
        assert isinstance(_offload_policy(model.vision_encoder), CPUOffloadPolicy)
        # ... the same policy the decoder's own units get.
        assert isinstance(_offload_policy(model.tok_embeddings), CPUOffloadPolicy)

    @with_comms
    def test_backward_runs_with_cpu_offload_on_a_model_with_a_vision_encoder(
        self,
    ) -> None:
        # Without the encoder's offload policy its sharded parameters stay on
        # CPU while FSDP produces CUDA gradients for them, and backward raises
        # "attempting to assign a gradient with device type 'cuda' to a tensor
        # with device type 'cpu'".
        model = self._build(cpu_offload=True)
        tokens = torch.randint(0, 64, (2, 4), device=self.device_type)
        pixels = torch.randn(2, 4, 32, device=self.device_type, dtype=torch.bfloat16)
        model(tokens, pixels).sum().backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, name
            assert (
                param.grad.device == param.device
            ), f"{name}: grad on {param.grad.device}, param on {param.device}"

    @with_comms
    def test_no_offload_policy_when_cpu_offload_is_off(self) -> None:
        model = self._build(cpu_offload=False)
        assert not isinstance(_offload_policy(model.vision_encoder), CPUOffloadPolicy)
        assert not isinstance(_offload_policy(model.tok_embeddings), CPUOffloadPolicy)


class TestCPUOffloadRandomInit(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    # trunc_normal_'s rejection loop reduces over the CPU shards.
    @with_comms(backend="cpu:gloo,cuda:nccl")
    def test_random_init_of_cpu_shards_advances_the_generator(self) -> None:
        with torch.device("meta"):
            linear = nn.Linear(32, 64, bias=False)
        mesh = self.build_device_mesh()
        fully_shard(linear, mesh=mesh, offload_policy=CPUOffloadPolicy())
        # TrainingEngine materializes the whole model on CPU under cpu offload.
        linear.to_empty(device="cpu")
        weight = linear.weight
        tracker = torch.distributed.tensor._random._rng_tracker
        std = 32**-0.5
        with torch.no_grad(), dtensor_rng_tracker_off(mesh):
            first = weight.normal_().to_local().clone()
            second = weight.normal_().to_local().clone()
            # DTensor's RNG tracker would rewind the CPU generator: the second
            # draw would repeat the first and trunc_normal_ would never return.
            assert not torch.equal(first, second)
            nn.init.trunc_normal_(weight, std=std, a=-3 * std, b=3 * std)
        assert weight.to_local().abs().max() <= 3 * std
        assert torch.distributed.tensor._random._rng_tracker is tracker
        if tracker is not None:
            assert tracker.distribute_region_enabled


class TestConditionalVisionFSDP(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    def _run_mixed_rank_image_presence(self, *, cpu_offload: bool) -> None:
        mesh = self.build_device_mesh()
        with torch.device("meta"):
            config = muse_spark_navit_encoder_config(
                latent_dim=8,
                num_layers=0,
                num_heads=2,
                mlp_hidden_dim=16,
                patch_size=2,
                patch_temporal=1,
                downsample_factor=2,
                sparse_attention_factor=1,
                pos_emb_grid_h=2,
                pos_emb_grid_w=2,
            )
            config.pos_emb_grid_order = "raster"
            encoder = config.build()
        apply_fsdp_to_multimodal_encoder(
            encoder,
            mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            reshard_after_forward_policy="always",
            cpu_offload=cpu_offload,
        )
        encoder.to_empty(device="cpu" if cpu_offload else self.device_type)
        with torch.no_grad():
            for parameter in encoder.parameters():
                nn.init.normal_(parameter, std=0.02)

        has_image = self.rank == 0
        pixel_values, grid_thw = _vision_inputs(
            encoder,
            has_image=has_image,
            device_type=self.device_type,
        )

        output_TO = encoder(pixel_values, grid_thw=grid_thw)
        self.assertEqual(output_TO.device.type, self.device_type)
        (output_TO.sum() * int(has_image)).backward()

        for name, parameter in encoder.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertEqual(parameter.grad.device, parameter.device)

    @with_comms
    def test_mixed_rank_image_presence_completes_backward(self) -> None:
        self._run_mixed_rank_image_presence(cpu_offload=False)

    @with_comms
    def test_mixed_rank_image_presence_completes_backward_with_cpu_offload(
        self,
    ) -> None:
        self._run_mixed_rank_image_presence(cpu_offload=True)


class TestVisionHSDP(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 4

    @with_comms
    def test_image_then_empty_accumulation(self) -> None:
        mesh = init_device_mesh(
            self.device_type,
            (2, 2),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
        with torch.device("meta"):
            config = muse_spark_navit_encoder_config(
                latent_dim=8,
                num_layers=0,
                num_heads=2,
                mlp_hidden_dim=16,
                patch_size=2,
                patch_temporal=1,
                downsample_factor=2,
                sparse_attention_factor=1,
                pos_emb_grid_h=2,
                pos_emb_grid_w=2,
            )
            config.pos_emb_grid_order = "raster"
            encoder = config.build()
        apply_fsdp_to_multimodal_encoder(
            encoder,
            mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            reshard_after_forward_policy="always",
        )
        encoder.to_empty(device=self.device_type)
        with torch.no_grad():
            for parameter in encoder.parameters():
                nn.init.normal_(parameter, std=0.02)

        for microbatch_index, image_active in enumerate((True, False)):
            encoder.set_requires_all_reduce(microbatch_index == 1)
            has_image = image_active and self.rank == 0
            pixel_values, grid_thw = _vision_inputs(
                encoder,
                has_image=has_image,
                device_type=self.device_type,
            )
            output_TO = encoder(pixel_values, grid_thw=grid_thw)
            (output_TO.float().sum() * int(has_image)).backward()

        self.assertTrue(
            all(parameter.grad is not None for parameter in encoder.parameters())
        )
