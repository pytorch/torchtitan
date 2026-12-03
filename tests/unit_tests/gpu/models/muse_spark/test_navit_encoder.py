# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.models.muse_spark.flavors import muse_spark_navit_encoder_config


class TestNaViTEncoderPacked(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_packed_multi_image_and_video_matches_per_frame_forward_and_backward(
        self,
    ) -> None:
        """Packed batch matches running each frame independently, fwd and bwd."""
        for grid_order in ("raster", "legacy_spark"):
            with self.subTest(grid_order=grid_order):
                config = muse_spark_navit_encoder_config(
                    latent_dim=64,
                    num_heads=2,
                    num_layers=2,
                    patch_size=2,
                    downsample_factor=2,
                    sparse_attention_factor=2,
                    pos_emb_grid_h=4,
                    pos_emb_grid_w=4,
                )
                config.pos_emb_grid_order = grid_order
                with torch.device("meta"):
                    encoder_packed = config.build()
                    encoder_single = config.build()
                for enc in (encoder_packed, encoder_single):
                    enc.to(torch.bfloat16)
                    enc.to_empty(device="cuda")
                torch.manual_seed(0)
                encoder_packed.init_states(buffer_device=torch.device("cuda"))
                encoder_single.init_states(buffer_device=torch.device("cuda"))
                encoder_single.load_state_dict(encoder_packed.state_dict())

                # Mixes multi-frame video, single-window, and multi-window grids.
                grids = [[2, 4, 4], [1, 6, 8], [3, 4, 6]]
                grid_thw = torch.tensor(grids, device="cuda", dtype=torch.long)
                total_tokens = sum(t * h * w for t, h, w in grids)
                in_dim = encoder_packed.conv1_linear.weight.shape[1]
                pixels = torch.randn(
                    total_tokens, in_dim, device="cuda", dtype=torch.bfloat16
                )

                out_packed = encoder_packed(pixels, grid_thw=grid_thw)
                grad_out = torch.randn_like(out_packed)
                out_packed.backward(grad_out)

                # Reference: run each frame individually and accumulate gradients.
                ref_outputs = []
                in_offset = 0
                out_offset = 0
                ds = config.downsample_factor
                for temporal, grid_h, grid_w in grids:
                    frame_in = grid_h * grid_w
                    frame_out = (grid_h // ds) * (grid_w // ds)
                    frame_grid = torch.tensor(
                        [[1, grid_h, grid_w]], device="cuda", dtype=torch.long
                    )
                    for _ in range(temporal):
                        frame_px = pixels[in_offset : in_offset + frame_in]
                        frame_out_t = encoder_single(frame_px, grid_thw=frame_grid)
                        frame_out_t.backward(
                            grad_out[out_offset : out_offset + frame_out]
                        )
                        ref_outputs.append(frame_out_t.detach())
                        in_offset += frame_in
                        out_offset += frame_out
                out_ref = torch.cat(ref_outputs, dim=0)

                torch.testing.assert_close(out_packed, out_ref, rtol=1e-2, atol=2e-2)
                for (name, p_packed), (_, p_single) in zip(
                    encoder_packed.named_parameters(),
                    encoder_single.named_parameters(),
                ):
                    assert p_packed.grad is not None and p_single.grad is not None
                    rel = (
                        (p_packed.grad - p_single.grad).float().norm()
                        / (p_single.grad.float().norm() + 1e-8)
                    ).item()
                    self.assertLess(rel, 2e-2, f"grad mismatch on {name}: rel={rel}")


if __name__ == "__main__":
    unittest.main()
