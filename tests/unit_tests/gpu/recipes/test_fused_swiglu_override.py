# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch

import torch

from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher
from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear
from torchtitan.tools.utils import device_type
from torchtitan_recipes.overrides.fused_swiglu import (
    FusedSwiGLU,
    silu_and_mul_backward_kernel_,
    silu_and_mul_forward_kernel,
    silu_and_mul_op,
)


_DIM = 16
_HIDDEN = 32
_DEVICE = torch.accelerator.current_accelerator()
# The ops register for torchtitan's detected device type, which can differ from
# torch.accelerator (e.g. MPS), so skip unless the two agree.
_HAS_OP_DEVICE = _DEVICE is not None and _DEVICE.type == device_type


@unittest.skipUnless(_HAS_OP_DEVICE, f"requires a {device_type} accelerator")
class TestFusedSwiGLUNumerics(unittest.TestCase):
    def test_matches_reference_forward_and_backward(self):
        torch.manual_seed(0)
        reference = SwiGLU.Config().build()
        fused = FusedSwiGLU.Config().build()
        gate = torch.randn(8, 32, device=_DEVICE)
        up = torch.randn(8, 32, device=_DEVICE)
        gate_up = torch.stack((gate, up), dim=1)
        offsets = torch.tensor([3, 5, 6, 8], device=_DEVICE, dtype=torch.int32)
        gate_up_reference = gate_up.detach().clone().requires_grad_()
        gate_up_fused = gate_up.detach().clone().requires_grad_()

        out_reference = reference(gate_up_reference, offsets=offsets)
        # Backward overwrites its input, so pass a non-leaf.
        out_fused = fused(gate_up_fused.clone(), offsets=offsets)
        torch.testing.assert_close(out_fused, out_reference)

        out_reference.sum().backward()
        out_fused.sum().backward()
        torch.testing.assert_close(gate_up_fused.grad, gate_up_reference.grad)

    def test_only_the_activation_saves_gate_up(self):
        """FusedSwiGLU's backward overwrites gate_up, so no other op may save it.

        Saved-tensor hooks (remat, activation offload) skip autograd's version
        check, so a second saver would silently read the gradient.
        """

        def routed_experts(w13_cls):
            return RoutedExperts.Config(
                w13=w13_cls.Config(
                    group_size=1, in_features=_DIM, out_features=_HIDDEN, num_linears=2
                ),
                w2=w13_cls.Config(group_size=1, in_features=_HIDDEN, out_features=_DIM),
                token_dispatcher=LocalTokenDispatcher.Config(num_experts=1, top_k=1),
                activation_fn=FusedSwiGLU.Config(),
            )

        original_call = FusedSwiGLU.__call__
        dense = DenseFeedForward.Config(
            w13=Linear.Config(in_features=_DIM, out_features=_HIDDEN, num_linears=2),
            w2=Linear.Config(in_features=_HIDDEN, out_features=_DIM),
            activation_fn=FusedSwiGLU.Config(),
        )
        num_tokens = 8
        routing_args = (
            torch.ones(num_tokens, 1, device=_DEVICE),
            torch.zeros(num_tokens, 1, device=_DEVICE, dtype=torch.long),
        )
        routing_kwargs = {
            "routing_map_TE": torch.ones(
                num_tokens, 1, device=_DEVICE, dtype=torch.bool
            ),
        }
        for config, extra_args, extra_kwargs in (
            (dense, (), {}),
            (routed_experts(GroupedLinear), routing_args, routing_kwargs),
            (routed_experts(GptOssGroupedLinear), routing_args, routing_kwargs),
        ):
            module = config.build().to(device=_DEVICE, dtype=torch.bfloat16)
            for parameter in module.parameters():
                torch.nn.init.normal_(parameter)
            gate_up_storages = []
            saved_storages = []

            def capture(activation, gate_up, **kwargs):
                gate_up_storages.append(gate_up.untyped_storage().data_ptr())
                return original_call(activation, gate_up, **kwargs)

            def pack(t):
                saved_storages.append(t.untyped_storage().data_ptr())
                return t

            x = torch.randn(
                num_tokens,
                _DIM,
                device=_DEVICE,
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            with (
                patch.object(FusedSwiGLU, "__call__", capture),
                torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t),
            ):
                module(x, *extra_args, **extra_kwargs).sum().backward()
            with self.subTest(
                module=type(module).__name__, w13=type(module.w13).__name__
            ):
                (gate_up_storage,) = gate_up_storages
                self.assertEqual(saved_storages.count(gate_up_storage), 1)

    def test_rejects_leaf_gate_up(self):
        leaf = torch.randn(4, 2, 8, device=_DEVICE, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "not a leaf tensor"):
            silu_and_mul_op(leaf)


@unittest.skipUnless(_HAS_OP_DEVICE, f"requires a {device_type} accelerator")
class TestFusedSwiGLUOverrideKernels(unittest.TestCase):
    def test_silu_and_mul_custom_op_matches_reference_with_offsets(self):
        gate = torch.randn(3, 2, device=_DEVICE)
        up = torch.randn(3, 2, device=_DEVICE)
        gate_up = torch.stack((gate, up), dim=1).requires_grad_()
        offsets = torch.tensor([1, 2], device=_DEVICE, dtype=torch.int32)

        # Backward overwrites its input, so pass a non-leaf.
        out = silu_and_mul_op(gate_up.clone(), offsets)
        out[:2].sum().backward()

        ref_gate_up = gate_up.detach().clone().requires_grad_()
        expected = torch.nn.functional.silu(ref_gate_up[:, 0]) * ref_gate_up[:, 1]
        expected[:2].sum().backward()

        assert gate_up.grad is not None
        assert ref_gate_up.grad is not None
        torch.testing.assert_close(out[:2], expected[:2])
        torch.testing.assert_close(gate_up.grad[:2], ref_gate_up.grad[:2])

    def test_silu_and_mul_custom_op_matches_reference_without_offsets(self):
        gate = torch.randn(3, 2, device=_DEVICE)
        up = torch.randn(3, 2, device=_DEVICE)
        gate_up = torch.stack((gate, up), dim=1).requires_grad_()

        # Backward overwrites its input, so pass a non-leaf.
        out = silu_and_mul_op(gate_up.clone())
        out.sum().backward()

        ref_gate_up = gate_up.detach().clone().requires_grad_()
        expected = torch.nn.functional.silu(ref_gate_up[:, 0]) * ref_gate_up[:, 1]
        expected.sum().backward()

        assert gate_up.grad is not None
        assert ref_gate_up.grad is not None
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(gate_up.grad, ref_gate_up.grad)

    def test_silu_and_mul_kernels_match_reference_with_offsets(self):
        gate = torch.tensor(
            [
                [0.0, 1.0],
                [2.0, -3.0],
                [4.0, 5.0],
            ],
            device=_DEVICE,
            requires_grad=True,
        )
        up = torch.tensor(
            [
                [2.0, 3.0],
                [5.0, 7.0],
                [11.0, 13.0],
            ],
            device=_DEVICE,
            requires_grad=True,
        )
        offsets = torch.tensor([1, 2], device=_DEVICE, dtype=torch.int32)
        gate_up = torch.stack((gate, up), dim=1).detach()

        out = silu_and_mul_forward_kernel(gate_up, offsets)
        expected = torch.nn.functional.silu(gate) * up
        torch.testing.assert_close(out[:2], expected[:2])

        grad_out = torch.tensor(
            [
                [17.0, 19.0],
                [23.0, 29.0],
                [31.0, 37.0],
            ],
            device=_DEVICE,
        )
        silu_and_mul_backward_kernel_(grad_out, gate_up, offsets)
        grad_gate_up = gate_up
        expected[:2].backward(grad_out[:2])
        assert gate.grad is not None
        assert up.grad is not None
        torch.testing.assert_close(grad_gate_up[:2, 0], gate.grad[:2])
        torch.testing.assert_close(grad_gate_up[:2, 1], up.grad[:2])

    def test_silu_and_mul_uses_int64_row_stride_arithmetic(self):
        row = 262_144
        row_stride = 8192
        storage_numel = row * row_stride + 2
        required_bytes = storage_numel * 2 + 512 * 1024**2
        free_bytes, _ = torch.accelerator.get_memory_info()
        if free_bytes < required_bytes:
            self.skipTest(
                f"need at least {required_bytes} free device bytes, got {free_bytes}"
            )

        storage = torch.empty(storage_numel, device=_DEVICE, dtype=torch.bfloat16)
        # gate at storage[r * row_stride], up at storage[r * row_stride + 1].
        gate_up = torch.as_strided(storage, (row + 1, 2, 1), (row_stride, 1, 2))
        gate_up[row, 0] = 1.0
        gate_up[row, 1] = 2.0
        offsets = torch.tensor([row + 1], device=_DEVICE, dtype=torch.int32)

        out = silu_and_mul_forward_kernel(gate_up, offsets)
        grad_out = torch.zeros_like(out)
        grad_out[row] = 3.0
        silu_and_mul_backward_kernel_(grad_out, gate_up, offsets)
        grad_gate_up = gate_up
        torch.accelerator.synchronize()

        ref_gate = torch.tensor(
            [1.0], device=_DEVICE, dtype=torch.bfloat16, requires_grad=True
        )
        ref_up = torch.tensor(
            [2.0], device=_DEVICE, dtype=torch.bfloat16, requires_grad=True
        )
        expected = torch.nn.functional.silu(ref_gate) * ref_up
        expected.backward(torch.tensor([3.0], device=_DEVICE, dtype=torch.bfloat16))
        assert ref_gate.grad is not None
        assert ref_up.grad is not None
        torch.testing.assert_close(out[row], expected.detach())
        torch.testing.assert_close(grad_gate_up[row, 0], ref_gate.grad)
        torch.testing.assert_close(grad_gate_up[row, 1], ref_up.grad)
