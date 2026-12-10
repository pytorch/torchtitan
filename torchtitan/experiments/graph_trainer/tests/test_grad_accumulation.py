# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest

import torch
import torch.fx as fx
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan.experiments.graph_trainer.grad_accumulation import (
    insert_graph_gradient_accumulation_before_reduction,
    insert_graph_gradient_accumulation_from_outputs,
)
from torchtitan.experiments.graph_trainer.remove_noop_passes import (
    normalize_view_ops_as_reshape,
)


class TestGraphGradientAccumulation(unittest.TestCase):
    @staticmethod
    def _grad_graph(
        *, reduce: bool = False, writer: bool = False
    ) -> tuple[fx.GraphModule, str]:
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty(2, dtype=torch.float64)
        grad = graph.call_function(torch.ops.aten.mul.Tensor, args=(x, 2))
        if writer:
            buffer = graph.call_function(torch.ops.aten.zeros_like.default, args=(x,))
            # The gradient view exists before its None-returning buffer writer.
            computed, grad = grad, graph.call_function(
                torch.ops.aten.view.default, args=(buffer, [2])
            )
            graph.call_function(
                torch.ops.aten._foreach_copy_.default, args=([grad], [computed])
            )
        grad.meta["val"] = torch.empty(2, dtype=torch.float64)
        result = grad
        if reduce:
            result = graph.call_function(torch.ops.aten.mul.Tensor, args=(grad, 3))
            result.meta["val"] = torch.empty(2, dtype=torch.float64)
        graph.output((result,))
        return fx.GraphModule(torch.nn.Module(), graph), grad.name

    def _check_accumulation(self, *, writer: bool, repeated: bool) -> None:
        first, _ = self._grad_graph(writer=writer)
        middle, _ = self._grad_graph(writer=writer)
        last, raw_grad_name = self._grad_graph(reduce=True, writer=writer)
        num_entries = 2 if repeated else 1
        self.assertEqual(
            insert_graph_gradient_accumulation_from_outputs(
                middle, num_param_grads=1, device=torch.device("cpu")
            ),
            (0,),
        )
        self.assertEqual(
            insert_graph_gradient_accumulation_before_reduction(
                last,
                param_grad_output_names=(raw_grad_name,) * num_entries,
                reduce_grad_input_names=(raw_grad_name,) * num_entries,
                accumulators=(0,) * num_entries,
                device=torch.device("cpu"),
            ),
            (0,),
        )
        self.assertEqual(
            sum(n.target is torch.ops.aten.add_.Tensor for n in last.graph.nodes), 1
        )
        if writer:
            nodes = list(last.graph.nodes)
            writer_node = next(
                n for n in nodes if n.target is torch.ops.aten._foreach_copy_.default
            )
            sink = next(n for n in nodes if n.target is torch.ops.aten.add_.Tensor)
            # The writer still fills the raw gradient buffer, before accumulation.
            self.assertEqual(writer_node.args[0][0].name, raw_grad_name)
            self.assertLess(nodes.index(writer_node), nodes.index(sink))

        x0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
        x1 = torch.tensor([3.0, 4.0], dtype=torch.float64)
        x2 = torch.tensor([5.0, 6.0], dtype=torch.float64)
        (accumulator,) = first(x0)
        (updated,) = middle(x1, accumulator)
        self.assertIs(updated, accumulator)
        (reduced,) = last(x2, accumulator)
        torch.testing.assert_close(accumulator, 2 * (x0 + x1 + x2), rtol=0, atol=0)
        torch.testing.assert_close(reduced, 3 * accumulator, rtol=0, atol=0)

    def test_last_graph_accumulates_before_reduction_without_wgrad_fusion(self) -> None:
        for writer in (False, True):
            for repeated in (False, True):
                with self.subTest(writer=writer, repeated=repeated):
                    self._check_accumulation(writer=writer, repeated=repeated)

    def test_bucket_inputs_accumulate_after_all_writers(self) -> None:
        x = torch.arange(1, 5, dtype=torch.float64)
        for view in (
            "slice",
            "view",
            "reshape",
            "strided_reshape",
            "transpose",
            "permute",
            "unsqueeze",
            "select",
            "writer_compute",
            "early_read",
        ):
            for tensor_accumulator in (False, True):
                with self.subTest(view=view, tensor_accumulator=tensor_accumulator):

                    def backward(x):
                        grad = torch.zeros_like(x)
                        early_read = None
                        for start in (0, 2):
                            target = grad[start : start + 2]
                            source = 2 * x[start : start + 2]
                            if view == "writer_compute" and start == 2:
                                # Read the first writer's current microbatch values.
                                source = grad[:2].clone() * 2
                            if view == "strided_reshape":
                                # Interleaved slots have non-contiguous strides.
                                target = grad[start // 2 :: 2]
                                source = 2 * x[start // 2 :: 2]
                            if view != "slice":
                                target = torch.ops.aten.alias.default(
                                    target.view(1, 2)
                                ).detach()
                                source = source.view(1, 2)
                            if view == "transpose":
                                target, source = target.transpose(
                                    0, 1
                                ), source.transpose(0, 1)
                            elif view == "permute":
                                target, source = target.permute(1, 0), source.permute(
                                    1, 0
                                )
                            elif view == "unsqueeze":
                                target, source = target.unsqueeze(0), source.unsqueeze(
                                    0
                                )
                            elif view == "select":
                                target, source = target.select(0, 0), source.select(
                                    0, 0
                                )
                            if view == "early_read" and start == 0:
                                early_read = target.clone()
                            torch._foreach_copy_([target], [source])
                        return (grad * 3, early_read)

                    gm = make_fx(backward)(x)
                    if view in ("reshape", "strided_reshape"):
                        normalize_view_ops_as_reshape(gm)
                    grad = next(
                        n
                        for n in gm.graph.nodes
                        if n.target is torch.ops.aten.zeros_like.default
                    )
                    writers = [
                        n
                        for n in gm.graph.nodes
                        if n.target is torch.ops.aten._foreach_copy_.default
                    ]
                    targets = [tuple(n.args[0]) for n in writers]
                    accumulator = torch.full_like(x, 10)
                    accumulator_value = accumulator if tensor_accumulator else 0
                    inputs = insert_graph_gradient_accumulation_before_reduction(
                        gm,
                        param_grad_output_names=(grad.name, grad.name),
                        reduce_grad_input_names=(grad.name, grad.name),
                        accumulators=(accumulator_value, accumulator_value),
                        device=torch.device("cpu"),
                    )
                    self.assertEqual(len(inputs), 1)
                    self.assertIs(inputs[0], accumulator_value)
                    nodes = list(gm.graph.nodes)
                    sinks = [n for n in nodes if n.target is torch.ops.aten.add_.Tensor]
                    self.assertEqual(len(sinks), 1)
                    self.assertTrue(
                        all(nodes.index(w) < nodes.index(sinks[0]) for w in writers)
                    )
                    self.assertEqual([tuple(n.args[0]) for n in writers], targets)
                    expected = accumulator.clone()
                    for microbatch in range(3):
                        value = x + microbatch
                        raw_grad = 2 * value
                        if view == "writer_compute":
                            raw_grad = torch.cat((2 * value[:2], 4 * value[:2]))
                        expected.add_(raw_grad)
                        reduced, early_read = gm(x + microbatch, accumulator)
                        torch.testing.assert_close(
                            accumulator, expected, rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            reduced, 3 * expected, rtol=0, atol=0
                        )
                        if view == "early_read":
                            torch.testing.assert_close(
                                early_read,
                                torch.zeros(1, 2, dtype=x.dtype),
                                rtol=0,
                                atol=0,
                            )

    def test_copying_reshape_preserves_raw_outputs(self) -> None:
        x = torch.arange(6, dtype=torch.float64).reshape(2, 3).t()
        for return_copy in (False, True):
            with self.subTest(return_copy=return_copy):

                def backward(x):
                    grad = torch.zeros_like(x)
                    computed = 2 * x
                    copied = grad.reshape(-1)
                    torch._foreach_copy_(
                        [grad, copied], [computed, computed.reshape(-1)]
                    )
                    return (grad * 3, copied if return_copy else None)

                # Keep reshape intact so the test covers its conditional aliasing.
                gm = make_fx(backward, pre_dispatch=True)(x)
                grad = next(
                    n
                    for n in gm.graph.nodes
                    if n.target is torch.ops.aten.zeros_like.default
                )
                insert_graph_gradient_accumulation_before_reduction(
                    gm,
                    param_grad_output_names=(grad.name,),
                    reduce_grad_input_names=(grad.name,),
                    accumulators=(0,),
                    device=torch.device("cpu"),
                )
                accumulator = torch.full(x.shape, 10, dtype=x.dtype)
                expected = accumulator.clone()
                for microbatch in range(3):
                    expected.add_(2 * (x + microbatch))
                    reduced, copied = gm(x + microbatch, accumulator)
                    torch.testing.assert_close(accumulator, expected, rtol=0, atol=0)
                    torch.testing.assert_close(reduced, 3 * expected, rtol=0, atol=0)
                    if return_copy:
                        torch.testing.assert_close(
                            copied, (2 * (x + microbatch)).reshape(-1), rtol=0, atol=0
                        )

    def test_preserves_early_gradient_reads_and_side_effects(self) -> None:
        for side_effect in (False, True):
            with self.subTest(side_effect=side_effect):
                graph = fx.Graph()
                x = graph.placeholder("x")
                external = graph.placeholder("external") if side_effect else None
                computed = graph.call_function(torch.ops.aten.mul.Tensor, args=(x, 2))
                buffer = graph.call_function(
                    torch.ops.aten.zeros_like.default, args=(x,)
                )
                grad = graph.call_function(
                    torch.ops.aten.view.default, args=(buffer, [2])
                )
                early_read = graph.call_function(
                    torch.ops.aten.copy_.default
                    if side_effect
                    else torch.ops.aten.mul.Tensor,
                    args=(external, grad) if side_effect else (grad, 3),
                )
                graph.call_function(
                    torch.ops.aten._foreach_copy_.default, args=([grad], [computed])
                )
                graph.output((grad, external if side_effect else early_read))
                for node in (x, computed, grad, early_read):
                    node.meta["val"] = torch.empty(2, dtype=torch.float64)
                gm = fx.GraphModule(torch.nn.Module(), graph)
                original = copy.deepcopy(gm)
                insert_graph_gradient_accumulation_before_reduction(
                    gm,
                    param_grad_output_names=(grad.name,),
                    reduce_grad_input_names=(grad.name,),
                    accumulators=(0,),
                    device=torch.device("cpu"),
                )
                accumulator = torch.full((2,), 10, dtype=torch.float64)
                expected = accumulator.clone()
                for microbatch in range(3):
                    value = torch.tensor([1.0, 2.0], dtype=torch.float64) + microbatch
                    inputs = (
                        (value, torch.full_like(value, -1)) if side_effect else (value,)
                    )
                    reference_inputs = tuple(tensor.clone() for tensor in inputs)
                    raw_grad, reference_read = original(*reference_inputs)
                    expected.add_(raw_grad)
                    accumulated, observed_read = gm(*inputs, accumulator)
                    torch.testing.assert_close(accumulated, expected, rtol=0, atol=0)
                    torch.testing.assert_close(
                        observed_read, reference_read, rtol=0, atol=0
                    )
                    if side_effect:
                        torch.testing.assert_close(
                            inputs[1], reference_inputs[1], rtol=0, atol=0
                        )


if __name__ == "__main__":
    unittest.main()
