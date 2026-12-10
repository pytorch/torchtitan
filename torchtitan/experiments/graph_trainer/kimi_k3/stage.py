# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GraphPP stage carrying Kimi K3's block attention residual across hops.

Suffixes: T tokens, N blocks, D model dim.
"""

from typing import Any

from torchtitan.models.kimi_k3.pipeline_parallel.stage import AttnResPipelineStage

from ..graph_pp.stage import GraphPipelineStage


class GraphAttnResPipelineStage(GraphPipelineStage, AttnResPipelineStage):
    """GraphPP stage whose hops carry only the blocks the next rank lacks.

    The stage graphs take and return the whole block stack, like the eager
    stage's module; this stage applies eager ``AttnResPipelineStage``'s
    routing and rank store around the graph calls::

        recv (h, delta) -> stack = delta + rank store -> forward graph
          -> (h, stack') -> store own blocks -> send (h, delta')
        recv (dh, ddelta') + own blocks' deposits -> dstack' -> backward graph
          -> (dh, dstack) -> deposit stored blocks -> send (dh, ddelta)

    The routing requires stage s on rank s % pp, so a stage never hands its
    output to a neighbor on the same rank.
    """

    def _num_blocks_through(self, stage_index: int) -> int:
        """Width of ``stage_index``'s output stack: the blocks committed so far."""
        layout = self.layout()
        return sum(len(layout.commits_at(s)) for s in range(stage_index + 1))

    def graph_example_args(self) -> tuple[Any, ...]:
        hidden_TD, delta_TND = super().graph_example_args()
        num_tokens, _, dim = delta_TND.shape
        stack_TND = delta_TND.new_empty(
            num_tokens, self._num_blocks_through(self.stage_index - 1), dim
        )
        return hidden_TD, stack_TND.requires_grad_(delta_TND.requires_grad)

    def graph_example_output_grads(self) -> tuple[Any, ...]:
        grad_hidden_TD, grad_delta_TND = super().graph_example_output_grads()
        num_tokens, _, dim = grad_delta_TND.shape
        return grad_hidden_TD, grad_delta_TND.new_zeros(
            num_tokens, self._num_blocks_through(self.stage_index), dim
        )

    def _retrieve_recv_activations(self, fwd_chunk_id: int):
        hidden_TD, delta_TND = super()._retrieve_recv_activations(fwd_chunk_id)
        return hidden_TD, self._assemble(fwd_chunk_id, hidden_TD, delta_TND)

    def _record_graph_forward(
        self,
        microbatch_index: int,
        output_tuple: tuple[Any, ...],
        saved_values_for_backward: tuple[Any, ...],
    ) -> None:
        if not self.is_last:
            hidden_out_TD, stack_out_TND = output_tuple
            order_in = [] if self.is_first else self._order[microbatch_index]
            delta_out_TND = self._commit_and_route(
                microbatch_index, stack_out_TND, order_in
            )
            output_tuple = (hidden_out_TD, delta_out_TND)
            # The receiver allocated its buffers from the static metadata;
            # a mismatched send would fail or corrupt the transfer.
            for out, meta in zip(output_tuple, self._stage_meta.outputs, strict=True):
                if out.shape != meta.shape or out.dtype != meta.dtype:
                    raise RuntimeError(
                        f"stage {self.stage_index}: sends {out.dtype} "
                        f"{tuple(out.shape)} but the static metadata declares "
                        f"{meta.dtype} {tuple(meta.shape)}"
                    )
        super()._record_graph_forward(
            microbatch_index, output_tuple, saved_values_for_backward
        )
        if self._is_last_on_rank():
            self.store().release(microbatch_index)

    def _retrieve_recv_grads(self, bwd_chunk_id: int):
        # Eager's override adds the deposits for this stage's own blocks.
        grads = super()._retrieve_recv_grads(bwd_chunk_id)
        if self.is_last:
            return grads
        grad_hidden_TD, grad_delta_TND = grads
        assert grad_delta_TND is not None
        layout = self.layout()
        order_in = [] if self.is_first else self._order[bwd_chunk_id]
        order_out = order_in + layout.commits_at(self.stage_index)
        # Blocks not sent have no gradient here: the next rank already held
        # them, and its stages deposit their gradients there.
        num_tokens, _, dim = grad_delta_TND.shape
        grad_stack_TND = grad_delta_TND.new_zeros(num_tokens, len(order_out), dim)
        for j, b in enumerate(layout.delta_to_send(self.stage_index)):
            grad_stack_TND[:, order_out.index(b)] = grad_delta_TND[:, j]
        return grad_hidden_TD, grad_stack_TND

    def _record_graph_backward(
        self,
        microbatch_index: int,
        input_grads: list[Any],
    ) -> None:
        if not self.is_first:
            grad_hidden_TD, grad_stack_TND = input_grads
            input_grads = list(
                self._route_input_grads(
                    microbatch_index, grad_hidden_TD, grad_stack_TND
                )
            )
        super()._record_graph_backward(microbatch_index, input_grads)

    def clear_runtime_states(self) -> None:
        super().clear_runtime_states()
        # Forward-only steps never pop the per-microbatch routing.
        self._order.clear()
        self._delta_in.clear()
