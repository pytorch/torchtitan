# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.looped_decoder import LoopedDecoder
from torchtitan.models.llama3 import build_model_config


def _make_looped_config(
    *,
    num_loops: int = 1,
    prelude_layers: int = 0,
    coda_layers: int = 0,
    bptt_loops: int | None = None,
    input_injection: str = "none",
) -> LoopedDecoder.Config:
    base = build_model_config(
        "debugmodel",
        seq_len=64,
        attn_backend="varlen",
        parallelism=ParallelismConfig(),
    )
    return LoopedDecoder.Config(
        dim=base.dim,
        vocab_size=base.vocab_size,
        max_context_length=base.max_context_length,
        tok_embeddings=base.tok_embeddings,
        layers=base.layers,
        norm=base.norm,
        lm_head=base.lm_head,
        enable_weight_tying=base.enable_weight_tying,
        prelude_layers=prelude_layers,
        coda_layers=coda_layers,
        num_loops=num_loops,
        bptt_loops=bptt_loops,
        input_injection=input_injection,
    )


class TestLoopedDecoder(unittest.TestCase):
    def test_config_validation(self):
        with self.assertRaises(ValueError):
            _make_looped_config(num_loops=0)
        with self.assertRaises(ValueError):
            _make_looped_config(prelude_layers=1, coda_layers=10)
        with self.assertRaises(ValueError):
            _make_looped_config(num_loops=3, bptt_loops=4)
        with self.assertRaises(ValueError):
            _make_looped_config(num_loops=3, bptt_loops=0)
        with self.assertRaises(ValueError):
            _make_looped_config(input_injection="invalid")

    def test_num_loops_one_matches_decoder_flops(self):
        base_cfg = build_model_config(
            "debugmodel",
            seq_len=64,
            attn_backend="varlen",
            parallelism=ParallelismConfig(),
        )
        looped_cfg = _make_looped_config(num_loops=1)

        base_model = base_cfg.build()
        looped_model = looped_cfg.build()

        positions = torch.arange(32).unsqueeze(0)
        padding_mask = torch.zeros(1, 32, dtype=torch.bool)
        inp = {"positions": positions, "padding_mask": padding_mask}

        base_flops = base_cfg.build_flops_estimator(base_model, seq_len=64)(inp)
        looped_flops = looped_cfg.build_flops_estimator(looped_model, seq_len=64)(inp)
        self.assertEqual(base_flops, looped_flops)

    def test_flops_increase_with_num_loops_and_bptt(self):
        cfg_1 = _make_looped_config(num_loops=1)
        cfg_3_full = _make_looped_config(num_loops=3, bptt_loops=None)
        cfg_3_trunc = _make_looped_config(num_loops=3, bptt_loops=1)

        m1 = cfg_1.build()
        m3 = cfg_3_full.build()
        m3t = cfg_3_trunc.build()

        inp = {
            "positions": torch.arange(32).unsqueeze(0),
            "padding_mask": torch.zeros(1, 32, dtype=torch.bool),
        }
        f1 = cfg_1.build_flops_estimator(m1, seq_len=64)(inp)
        f3 = cfg_3_full.build_flops_estimator(m3, seq_len=64)(inp)
        f3t = cfg_3_trunc.build_flops_estimator(m3t, seq_len=64)(inp)

        self.assertGreater(f3, f3t)
        self.assertGreater(f3t, f1)

    def test_pipeline_parallel_rejected(self):
        cfg = _make_looped_config(num_loops=2)
        model = cfg.build()
        with self.assertRaises(NotImplementedError):
            model.pipeline()

    def test_pruned_layers_rejected_in_forward(self):
        cfg = _make_looped_config(num_loops=2)
        model = cfg.build()
        del model.layers["0"]
        h = torch.zeros(1, 4, cfg.dim)
        with self.assertRaises(RuntimeError):
            model.forward_embeddings(h)


if __name__ == "__main__":
    unittest.main()
