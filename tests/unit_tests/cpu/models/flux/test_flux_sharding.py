# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import spmd_types as spmd
import torch
import torch.distributed as dist

from torchtitan.config.configs import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.parallelism_context import MeshAxisName, ParallelismContext
from torchtitan.distributed.spmd_types import _per_axis_types
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.flux.layers import (
    _prepare_flux_attention_inputs,
    _unpack_flux_attention_output,
    local_split_text_image,
)
from torchtitan.models.flux.model import (
    _get_attention_metadata,
    FluxModel,
    local_concat_text_image,
)
from torchtitan.models.flux.sharding import flux_inner_attention_sharding_config
from torchtitan.models.flux.trainer import FluxTrainer


class TestFluxSharding(unittest.TestCase):
    def test_context_parallel_attention_uses_gathered_keys_and_values(self):
        sharding = flux_inner_attention_sharding_config()
        assert sharding.input_shardings is not None
        self.assertEqual(set(sharding.input_shardings), {"q_THK", "k_THK", "v_THV"})
        self.assertEqual(
            _per_axis_types(sharding.input_shardings["q_THK"])[MeshAxisName.CP],
            spmd.S(0),
        )
        for name in ("k_THK", "v_THV"):
            self.assertEqual(
                sharding.input_shardings[name].local_type[MeshAxisName.CP], spmd.R
            )

    def test_packed_layout_preserves_sample_boundaries(self):
        text = torch.arange(12).reshape(2, 3, 2)
        image = torch.arange(20).reshape(2, 5, 2) + 100
        combined = local_concat_text_image(text, image)
        torch.testing.assert_close(combined, torch.cat((text, image), dim=1))
        unpacked_text, unpacked_image = local_split_text_image(combined, 3)
        torch.testing.assert_close(unpacked_text, text)
        torch.testing.assert_close(unpacked_image, image)
        qkv = combined.unsqueeze(2)
        packed = _prepare_flux_attention_inputs(qkv, qkv, qkv)
        for tensor in packed:
            torch.testing.assert_close(tensor, qkv.flatten(0, 1))
        torch.testing.assert_close(_unpack_flux_attention_output(packed[0], 2), qkv)
        with patch("torchtitan.models.flux.model.spmd_mesh_size", return_value=2):
            metadata = _get_attention_metadata(
                VarlenInnerAttention.Config(),
                2,
                8,
                device=torch.device("cpu"),
            )
        torch.testing.assert_close(
            metadata.cu_seq_q, torch.tensor([0, 8, 16], dtype=torch.int32)
        )
        torch.testing.assert_close(
            metadata.cu_seq_k, torch.tensor([0, 16, 32], dtype=torch.int32)
        )
        self.assertEqual((metadata.max_q, metadata.max_k), (8, 16))
        self.assertEqual(metadata.window_size, (-1, -1))

    def test_flux_trainer_cp_peers_share_timesteps_and_noise(self):
        class _StopAfterDeterminism(Exception):
            pass

        captured_axes: list[str] = []

        def fake_super_init(trainer, _config):
            trainer.engine = SimpleNamespace(
                parallelism_context=MagicMock(),
                device=torch.device("cpu"),
            )

        def fake_set_determinism(*_args, **kwargs):
            captured_axes.extend(kwargs["distinct_seed_mesh_axes"])
            raise _StopAfterDeterminism()

        with (
            patch(
                "torchtitan.models.flux.trainer.Trainer.__init__",
                fake_super_init,
            ),
            patch(
                "torchtitan.models.flux.trainer.dist_utils.set_determinism",
                fake_set_determinism,
            ),
        ):
            with self.assertRaises(_StopAfterDeterminism):
                FluxTrainer(SimpleNamespace(debug=DebugConfig(seed=0)))

        self.assertEqual(captured_axes, ["dp_shard", "dp_replicate"])
        self.assertNotIn("cp", captured_axes)

        def run_rank(rank: int, dp_shard: int, cp: int):
            world_size = dp_shard * cp
            dist.init_process_group(
                "fake",
                rank=rank,
                world_size=world_size,
                store=dist.HashStore(),
            )
            try:
                ctx = ParallelismContext(
                    dp_replicate=1,
                    dp_shard=dp_shard,
                    cp=cp,
                    tp=1,
                    pp=1,
                    ep=1,
                    world_size=world_size,
                    enable_sequence_parallel=False,
                )
                with patch(
                    "torchtitan.distributed.parallelism_context.device_type",
                    "cpu",
                ):
                    ctx.build_mesh()
                dist_utils.set_determinism(
                    ctx,
                    torch.device("cpu"),
                    DebugConfig(seed=0),
                    distinct_seed_mesh_axes=captured_axes,
                )
                gen = torch.Generator().manual_seed(123)
                latent = torch.randn(2, 16, 8, 8, generator=gen)
                batch = {
                    "labels": latent,
                    "img_encodings": latent,
                    "clip": torch.zeros(2, 1, 8),
                    "t5": torch.zeros(2, 1, 16),
                }

                def fake_text_encoder(tokens):
                    return torch.zeros(*tokens.shape, 32)

                with ctx.activate_spmd():
                    _, target, kwargs, _ = FluxModel.preprocess_inputs(
                        None,
                        batch,
                        parallelism_context=ctx,
                        parallelism=ParallelismConfig(
                            context_parallel_degree=cp,
                            context_parallel_load_balancer=None,
                        ),
                        autoencoder=None,
                        clip_encoder=fake_text_encoder,
                        t5_encoder=fake_text_encoder,
                        dtype=torch.float32,
                    )
                return kwargs["timesteps"], target
            finally:
                dist.destroy_process_group()

        t_ref, target_ref = run_rank(rank=0, dp_shard=1, cp=1)
        (t_cp0, target_cp0), (t_cp1, target_cp1) = [
            run_rank(rank=r, dp_shard=1, cp=2) for r in range(2)
        ]
        self.assertTrue(torch.equal(t_cp0, t_cp1))
        self.assertTrue(torch.equal(t_cp0, t_ref))
        self.assertTrue(
            torch.equal(torch.cat([target_cp0, target_cp1], dim=1), target_ref)
        )

        # Data-parallel ranks must still receive distinct RNG streams.
        (t_dp0, _), (t_dp1, _) = [run_rank(rank=r, dp_shard=2, cp=1) for r in range(2)]
        self.assertFalse(torch.equal(t_dp0, t_dp1))


if __name__ == "__main__":
    unittest.main()
