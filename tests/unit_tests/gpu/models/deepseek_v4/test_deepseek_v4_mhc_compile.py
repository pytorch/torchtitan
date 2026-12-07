# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.deepseek_v4.mhc import HcHead, HcPost, HcPre

TOKENS, HC_MULT, DIM = 64, 4, 256


def _inputs(*shapes, dtype=torch.bfloat16):
    return [
        torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
        for shape in shapes
    ]


def _random_parameters(module):
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.randn_like(param) * 0.1)
    return module


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestMhcLocalCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def _run(self, module, inputs):
        out = module(*inputs)
        outputs = out if isinstance(out, tuple) else (out,)

        generator = torch.Generator(device="cuda").manual_seed(1)
        grad_out = [
            torch.randn(
                tensor.shape, dtype=tensor.dtype, device="cuda", generator=generator
            )
            for tensor in outputs
        ]
        torch.autograd.backward(outputs, grad_out)

        grads = [tensor.grad for tensor in inputs] + [
            param.grad for param in module.parameters()
        ]
        values = [tensor.detach().clone() for tensor in outputs] + [
            grad.clone() for grad in grads
        ]

        for tensor in inputs:
            tensor.grad = None
        module.zero_grad(set_to_none=True)
        return values

    def _assert_compiled_matches_eager(self, module, inputs):
        LocalCompileConfig().apply()
        eager = self._run(module, inputs)

        LocalCompileConfig(regions=["mhc"]).apply()
        compiled = self._run(module, inputs)

        for actual, expected in zip(compiled, eager, strict=True):
            if actual.dtype == torch.float32:
                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            else:
                torch.testing.assert_close(actual, expected)

    def test_hc_pre_matches_eager(self):
        torch.manual_seed(0)
        module = _random_parameters(
            HcPre.Config(hc_mult=HC_MULT, dim=DIM).build().cuda()
        )
        self._assert_compiled_matches_eager(module, _inputs((TOKENS, HC_MULT, DIM)))

    def test_hc_post_matches_eager(self):
        torch.manual_seed(0)
        module = HcPost.Config().build().cuda()
        x, residual = _inputs((TOKENS, DIM), (TOKENS, HC_MULT, DIM))
        post, comb = _inputs(
            (TOKENS, HC_MULT), (TOKENS, HC_MULT, HC_MULT), dtype=torch.float32
        )
        self._assert_compiled_matches_eager(module, [x, residual, post, comb])

    def test_hc_head_matches_eager(self):
        torch.manual_seed(0)
        module = _random_parameters(
            HcHead.Config(hc_mult=HC_MULT, dim=DIM).build().cuda()
        )
        self._assert_compiled_matches_eager(module, _inputs((TOKENS, HC_MULT, DIM)))


if __name__ == "__main__":
    unittest.main()
