# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.fx as fx

from torchtitan.experiments.graph_trainer.grad_accumulation import (
    insert_graph_gradient_accumulation_before_reduction,
    insert_graph_gradient_accumulation_from_outputs,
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

    def _check_accumulation(self, *, writer: bool) -> None:
        first, _ = self._grad_graph(writer=writer)
        middle, _ = self._grad_graph(writer=writer)
        last, raw_grad_name = self._grad_graph(reduce=True, writer=writer)
        self.assertEqual(
            insert_graph_gradient_accumulation_from_outputs(
                middle, num_param_grads=1, device=torch.device("cpu")
            ),
            (0,),
        )
        self.assertEqual(
            insert_graph_gradient_accumulation_before_reduction(
                last,
                param_grad_output_names=(raw_grad_name,),
                reduce_grad_input_names=(raw_grad_name,),
                accumulators=(0,),
                device=torch.device("cpu"),
            ),
            (0,),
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
        torch.testing.assert_close(accumulator, 2 * (x0 + x1 + x2))
        torch.testing.assert_close(reduced, 3 * accumulator)

    def test_last_graph_accumulates_before_reduction_without_wgrad_fusion(self) -> None:
        for writer in (False, True):
            with self.subTest(writer=writer):
                self._check_accumulation(writer=writer)

    def test_rejects_gradient_read_before_its_buffer_writer(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        computed = graph.call_function(torch.ops.aten.mul.Tensor, args=(x, 2))
        buffer = graph.call_function(torch.ops.aten.zeros_like.default, args=(x,))
        grad = graph.call_function(torch.ops.aten.view.default, args=(buffer, [2]))
        early_read = graph.call_function(torch.ops.aten.mul.Tensor, args=(grad, 3))
        graph.call_function(
            torch.ops.aten._foreach_copy_.default, args=([grad], [computed])
        )
        graph.output((early_read,))
        for node in (x, computed, grad, early_read):
            node.meta["val"] = torch.empty(2, dtype=torch.float64)
        gm = fx.GraphModule(torch.nn.Module(), graph)
        with self.assertRaisesRegex(ValueError, "before its buffer writers"):
            insert_graph_gradient_accumulation_before_reduction(
                gm,
                param_grad_output_names=(grad.name,),
                reduce_grad_input_names=(grad.name,),
                accumulators=(0,),
                device=torch.device("cpu"),
            )


if __name__ == "__main__":
    unittest.main()
