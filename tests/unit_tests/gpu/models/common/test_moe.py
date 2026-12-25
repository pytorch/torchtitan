# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared experts on the side stream against the caller stream, on real MoE layers."""

import contextlib
import copy
import unittest
from unittest import mock

import torch
import torch_remat as remat

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.moe.moe import _shared_experts_stream
from torchtitan.models.deepseek_v3 import build_model_config as build_deepseek_v3
from torchtitan.models.kimi_k3 import build_model_config as build_kimi_k3


def _build_moe(build_model_config, *, inplace_wgrad_accum: bool = True) -> MoE:
    """Build the first shared-expert MoE of a debug model in BF16 on CUDA."""
    model = build_model_config("debugmodel", parallelism=ParallelismConfig())
    config = next(
        copy.deepcopy(moe)
        for _, moe, _, _ in model.traverse(MoE.Config)
        if moe.shared_experts is not None
    )
    config.shared_experts.w13.inplace_wgrad_accum = inplace_wgrad_accum
    config.shared_experts.w2.inplace_wgrad_accum = inplace_wgrad_accum
    with torch.device("meta"):
        module = config.build()
    device = torch.device("cuda", torch.cuda.current_device())
    module = module.to(dtype=torch.bfloat16).to_empty(device=device)
    torch.manual_seed(0)
    module.init_states(buffer_device=device)
    return module


class _OneBlockModel(Module):
    """Model part whose only transformer block is the MoE, so remat applies to it."""

    def __init__(self, moe: MoE):
        super().__init__()
        self.layers = ModuleDict({"0": moe})

    def forward(self, x_TD: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        return self.layers["0"](x_TD, aux_loss_denominator=denominator)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSharedExpertsSideStream(unittest.TestCase):
    def test_matches_caller_stream_bitwise(self):
        """The side stream keeps the autograd graph and its order, so outputs
        and gradients equal running the shared experts on the caller stream,
        with and without activation remat, whose replay repeats the fork."""
        caller = torch.cuda.current_stream().cuda_stream
        for build_model_config in (build_deepseek_v3, build_kimi_k3):
            for policy in (
                None,
                FullActivationRematConfig(),
                DefaultActivationRematConfig(),
            ):
                with self.subTest(
                    model=build_model_config.__module__,
                    remat=type(policy).__name__,
                ):
                    results = []
                    for side_stream in (False, True):
                        moe = _build_moe(build_model_config)
                        model = _OneBlockModel(moe)
                        if policy is not None:
                            policy.apply(model)
                        streams: dict[tuple[str, bool], int] = {}

                        def record(name):
                            def hook(*args):
                                key = (name, remat.is_recomputing())
                                streams[key] = torch.cuda.current_stream().cuda_stream

                            return hook

                        moe.router.register_forward_hook(record("router"))
                        moe.shared_experts.register_forward_hook(record("shared"))
                        moe.shared_experts.register_full_backward_hook(
                            record("shared_backward")
                        )
                        dim = moe.shared_experts.w13.in_features
                        torch.manual_seed(1)
                        data_TD = torch.randn(
                            256, dim, device="cuda", dtype=torch.bfloat16
                        )
                        denominator = torch.tensor(256.0, device="cuda")
                        x_TD = data_TD.clone().requires_grad_()
                        caller_only = mock.patch.object(
                            MoE, "_uses_shared_experts_stream", return_value=False
                        )
                        with contextlib.nullcontext() if side_stream else caller_only:
                            # In a model the MoE input is an activation, not a leaf.
                            out_TD = model(x_TD.clone(), denominator)
                            out_TD.float().square().sum().backward()
                            with torch.no_grad():
                                eval_TD = model(data_TD, denominator)
                        torch.cuda.synchronize()
                        grads = [x_TD.grad] + [p.grad for p in moe.parameters()]
                        results.append((out_TD, eval_TD, grads))

                    (ref_out, ref_eval, ref_grads), (out, eval_out, grads) = results
                    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
                    torch.testing.assert_close(eval_out, ref_eval, rtol=0, atol=0)
                    for actual, expected in zip(grads, ref_grads, strict=True):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    side = streams[("shared", False)]
                    self.assertNotEqual(side, caller, "shared experts not on side")
                    self.assertEqual(streams[("router", False)], caller)
                    self.assertEqual(
                        streams[("shared_backward", False)],
                        side,
                        "shared backward must run on its forward stream",
                    )
                    if policy is not None:
                        # Replay starts at the block output on the caller stream.
                        self.assertEqual(streams[("router", True)], caller)
                        self.assertEqual(streams[("shared", True)], side)

    def test_routed_backward_runs_before_join(self):
        """The join's backward makes the caller stream wait for the side
        stream, so it must run after the routed backward is enqueued; joining
        at the shared experts' input would serialize the routed backward behind
        the shared backward (the shared nodes, recorded last, run first)."""
        join = MoE._join_shared_experts_stream_in_backward
        for build_model_config in (build_deepseek_v3, build_kimi_k3):
            with self.subTest(model=build_model_config.__module__):
                moe = _build_moe(build_model_config)
                order: list[str] = []

                def join_and_record(self, x_TD):
                    joined_TD = join(self, x_TD)
                    joined_TD.grad_fn.register_prehook(
                        lambda grads: order.append("join")
                    )
                    return joined_TD

                moe.routed_experts.register_full_backward_pre_hook(
                    lambda module, grads: order.append("routed")
                )
                moe.shared_experts.register_full_backward_pre_hook(
                    lambda module, grads: order.append("shared")
                )
                dim = moe.shared_experts.w13.in_features
                x_TD = torch.randn(256, dim, device="cuda", dtype=torch.bfloat16)
                x_TD = x_TD.requires_grad_().clone()
                denominator = torch.tensor(256.0, device="cuda")
                with mock.patch.object(
                    MoE, "_join_shared_experts_stream_in_backward", join_and_record
                ):
                    out_TD = moe(x_TD, aux_loss_denominator=denominator)
                out_TD.float().square().sum().backward()
                torch.cuda.synchronize()
                self.assertEqual(order[-1], "join", f"backward order {order}")
                self.assertIn("routed", order)

    def test_forward_under_no_grad_with_grad_requiring_input(self):
        """Without grad mode the join's view has no grad_fn; the join check
        must not reject an input that still requires grad (e.g. eval of an
        activation from a grad-enabled region)."""
        moe = _build_moe(build_deepseek_v3)
        dim = moe.shared_experts.w13.in_features
        x_TD = torch.randn(256, dim, device="cuda", dtype=torch.bfloat16)
        x_TD.requires_grad_()
        with torch.no_grad():
            out_TD = moe(x_TD, aux_loss_denominator=torch.tensor(256.0, device="cuda"))
        self.assertEqual(out_TD.shape, x_TD.shape)

    def test_accumulated_grads_ready_for_input_grad_readers(self):
        """A caller-stream reader of the shared-expert gradients triggered by
        the MoE input gradient, like FSDP's post-backward reduce-scatter on the
        last microbatch, sees their AccumulateGrad adds even when the side
        stream lags. Without in-place WGRAD accumulation, AccumulateGrad adds
        on the side stream after the input gradient's cross-stream event."""
        moe = _build_moe(build_deepseek_v3, inplace_wgrad_accum=False)
        weights = (moe.shared_experts.w13.weight, moe.shared_experts.w2.weight)
        for weight in weights:
            # Delay each add on the stream that runs it.
            weight.register_hook(lambda grad: (torch.cuda._sleep(50_000_000), grad)[1])
        dim = moe.shared_experts.w13.in_features
        denominator = torch.tensor(256.0, device="cuda")
        for _ in range(2):
            x_TD = torch.randn(256, dim, device="cuda", dtype=torch.bfloat16)
            x_TD = x_TD.requires_grad_().clone()
            seen = []
            x_TD.register_hook(
                lambda grad: seen.extend(w.grad.clone() for w in weights)
            )
            moe(
                x_TD, aux_loss_denominator=denominator
            ).float().square().sum().backward()
        torch.cuda.synchronize()
        for weight, grad in zip(weights, seen, strict=True):
            torch.testing.assert_close(grad, weight.grad, rtol=0, atol=0)

    def test_graph_capture_replays_eager_results(self):
        """Capturing the forked forward and backward joins the side stream, and
        replays reproduce the eager output and gradients bitwise."""
        module = _build_moe(build_deepseek_v3)
        dim = module.shared_experts.w13.in_features
        leaf_TD = torch.randn(
            256, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        denominator = torch.tensor(256.0, device="cuda")

        def forward_backward():
            # In a model the MoE input is an activation, not a leaf.
            x_TD = leaf_TD.clone()
            out_TD = module(x_TD, aux_loss_denominator=denominator)
            grads = torch.autograd.grad(
                out_TD.float().square().sum(), (x_TD, *module.parameters())
            )
            return out_TD, *grads

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                expected = [t.detach().clone() for t in forward_backward()]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                actual = forward_backward()
        torch.cuda.current_stream().wait_stream(capture_stream)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            for a, e in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, e, rtol=0, atol=0)

    def test_graph_capture_reuses_cross_stream_blocks(self):
        """With the allocator setting the shared-experts stream enables, a
        block tagged with record_stream for the side stream is reused inside
        the same capture once the captured graph orders the side-stream work
        before the reuse, instead of being held until capture ends (which
        grows the pool with every captured microbatch)."""
        side = _shared_experts_stream(torch.device("cuda"))
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture_stream):
            with torch.cuda.graph(graph, stream=capture_stream):
                x = torch.ones(1 << 20, device="cuda")
                side.wait_stream(capture_stream)
                with torch.cuda.stream(side):
                    y = x * 2
                x.record_stream(side)
                capture_stream.wait_stream(side)
                freed_ptr = x.data_ptr()
                del x
                reused = torch.empty(1 << 20, device="cuda")
                reused_ptr = reused.data_ptr()
        torch.cuda.current_stream().wait_stream(capture_stream)
        del graph, y, reused
        self.assertEqual(
            reused_ptr,
            freed_ptr,
            "a record_stream-tagged block freed during capture was not reused "
            "after the side stream joined",
        )


if __name__ == "__main__":
    unittest.main()
