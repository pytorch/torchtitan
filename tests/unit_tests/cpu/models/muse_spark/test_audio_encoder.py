# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import spmd_types as spmd
import torch
from spmd_types.checker import typecheck

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.muse_spark.flavors import build_model_config


def _build_debug_audio_encoder():
    config = build_model_config(
        "debugmodel_mm",
        parallelism=ParallelismConfig(),
        seq_len=32,
    )
    assert config.audio_encoder is not None
    encoder = config.audio_encoder.build()
    encoder.init_states()
    return config.audio_encoder, encoder


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_packed_multi_waveform_matches_independent_encode_fwd_and_bwd(device: str):
    torch.manual_seed(0)
    audio_cfg, encoder = _build_debug_audio_encoder()
    encoder = encoder.to(device)
    patch_size = audio_cfg.patch_size
    lengths = [patch_size * 2, patch_size * 5, patch_size * 3]
    lengths_N = torch.tensor(lengths, device=device, dtype=torch.long)

    wav_ref = torch.randn(
        sum(lengths), audio_cfg.input_channels, device=device, requires_grad=True
    )
    wav_packed = wav_ref.detach().clone().requires_grad_()

    out_ref = torch.cat([encoder._encode(seg) for seg in wav_ref.split(lengths)])
    grads_ref = torch.autograd.grad(
        out_ref.square().mean(), (wav_ref, *encoder.parameters())
    )

    out_packed = encoder(wav_packed, waveform_padded_lengths_N=lengths_N)
    grads_packed = torch.autograd.grad(
        out_packed.square().mean(), (wav_packed, *encoder.parameters())
    )

    torch.testing.assert_close(out_packed, out_ref)
    for got, expected in zip(grads_packed, grads_ref, strict=True):
        torch.testing.assert_close(got, expected)

    # Single-waveform fast path matches _encode identically.
    single = torch.randn(patch_size * 3, audio_cfg.input_channels, device=device)
    torch.testing.assert_close(
        encoder(
            single,
            waveform_padded_lengths_N=torch.tensor([patch_size * 3], device=device),
        ),
        encoder._encode(single),
        rtol=0,
        atol=0,
    )

    # Empty batch raises ValueError cleanly.
    with pytest.raises(ValueError, match="at least one waveform"):
        encoder(
            torch.empty(0, audio_cfg.input_channels, device=device),
            waveform_padded_lengths_N=torch.empty(0, device=device, dtype=torch.long),
        )


def test_packed_audio_encoder_spmd_typecheck():
    mesh = {
        "dp": spmd.MeshAxis.of(2, 4),
        "cp": spmd.MeshAxis.of(2, 2),
        "tp": spmd.MeshAxis.of(2, 1),
    }
    audio_cfg, encoder = _build_debug_audio_encoder()
    patch_size = audio_cfg.patch_size
    lengths = [patch_size * 2, patch_size * 3]
    wav = torch.randn(sum(lengths), audio_cfg.input_channels)
    lengths_N = torch.tensor(lengths, dtype=torch.long)

    with spmd.set_current_mesh(mesh, local_axes=("dp",)), typecheck(local=False):
        for p in encoder.parameters():
            spmd.assert_type(p, {"dp": spmd.R, "cp": spmd.I, "tp": spmd.I})
        spmd.assert_type(wav, {"dp": spmd.V, "cp": spmd.I, "tp": spmd.I})
        spmd.assert_type(lengths_N, {"dp": spmd.V, "cp": spmd.I, "tp": spmd.I})
        out = encoder(wav, waveform_padded_lengths_N=lengths_N)
        spmd.assert_type(out, {"dp": spmd.V, "cp": spmd.I, "tp": spmd.I})
