# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from safetensors.torch import save_file
from torchtitan.models.flux.autoencoder import AutoEncoder, load_ae

_SMALL_AUTOENCODER = AutoEncoder.Config(
    resolution=16,
    in_channels=3,
    ch=32,
    out_ch=3,
    ch_mult=(1, 2),
    num_res_blocks=1,
    z_channels=4,
    scale_factor=0.3611,
    shift_factor=0.1159,
)


@pytest.mark.parametrize("random_init", [True, False])
def test_load_ae_returns_frozen_autoencoder(tmp_path, random_init):
    """The VAE only preprocesses images; encoding a training batch with it must
    not build an autograd graph (https://github.com/pytorch/torchtitan/issues/6730).
    """
    ckpt_path = str(tmp_path / "ae.safetensors")
    if not random_init:
        state_dict = _SMALL_AUTOENCODER.build().state_dict()
        save_file({k: v.contiguous() for k, v in state_dict.items()}, ckpt_path)

    ae = load_ae(
        ckpt_path,
        _SMALL_AUTOENCODER,
        device="cpu",
        dtype=torch.float32,
        random_init=random_init,
    )

    assert not any(p.requires_grad for p in ae.parameters())
    assert torch.is_grad_enabled()
    assert ae.encode(torch.randn(2, 3, 16, 16)).grad_fn is None
