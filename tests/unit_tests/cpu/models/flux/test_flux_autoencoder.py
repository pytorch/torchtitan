# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import MagicMock

import torch

from torchtitan.models.flux.autoencoder import AutoEncoder, load_ae
from torchtitan.models.flux.utils import preprocess_data


class TestFluxAutoEncoderFreeze(unittest.TestCase):
    def test_load_ae_freezes_parameters_and_sets_eval(self):
        cfg = AutoEncoder.Config(
            resolution=32,
            in_channels=3,
            ch=32,
            out_ch=3,
            ch_mult=(1,),
            num_res_blocks=1,
            z_channels=4,
            scale_factor=0.3611,
            shift_factor=0.1159,
        )
        ae = load_ae("unused.safetensors", cfg, device="cpu", dtype=torch.float32, random_init=True)
        self.assertFalse(ae.training)
        self.assertTrue(all(not p.requires_grad for p in ae.parameters()))

    def test_preprocess_data_encodes_without_grad(self):
        ae = MagicMock(spec=AutoEncoder)

        def fake_encode(x):
            self.assertFalse(torch.is_grad_enabled())
            return torch.zeros_like(x)

        ae.encode.side_effect = fake_encode
        clip_encoder = MagicMock(return_value=torch.zeros(1, 2))
        t5_encoder = MagicMock(return_value=torch.zeros(1, 2))

        batch = {
            "clip": torch.zeros(1, 1, 2, dtype=torch.long),
            "t5": torch.zeros(1, 1, 2, dtype=torch.long),
            "image": torch.zeros(1, 3, 8, 8, requires_grad=True),
        }
        out = preprocess_data(
            torch.device("cpu"),
            torch.float32,
            autoencoder=ae,
            clip_encoder=clip_encoder,
            t5_encoder=t5_encoder,
            batch=batch,
        )
        self.assertIn("img_encodings", out)
        ae.encode.assert_called_once()


if __name__ == "__main__":
    unittest.main()
