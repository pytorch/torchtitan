# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import functools
import importlib.util
import operator
import unittest
import warnings
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import patch

import torch
import torch.fx as fx
import torch.utils._pytree as pytree
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import find_symbol_binding_fx_nodes, ShapeEnv
from torch.nn.attention.flex_attention import flex_attention
from torch.testing._internal.common_fsdp import FSDPTest
from torch.utils.checkpoint import CheckpointPolicy

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.experiments.graph_trainer.common_utils import (
    _MODULE_FQN,
    get_simple_fsdp_mesh,
    maybe_register_attention_metadata_pytree_nodes,
    PARAMETER_GRADIENT_FQNS_META,
)
from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.graph_trainer.deepseek_v3 import (
    build_model_config as build_deepseek_v3_model_config,
)
from torchtitan.experiments.graph_trainer.fsdp_passes import (
    deduplicate_fsdp_unshard_chains_pass,
    joint_transformer_block_bucketing_reordering_pass,
    merge_all_all_gathers,
    merge_all_all_reduces,
    merge_all_reduce_scatters,
)
from torchtitan.experiments.graph_trainer.fsdp_patterns import (
    find_fsdp_reduce_grad_input,
    find_fsdp_unshard_output,
    find_fsdp_unshard_outputs_by_param,
    find_fsdp_unshard_save_node,
    find_fsdp_unshard_save_nodes,
)
from torchtitan.experiments.graph_trainer.fsdp_strategy import SIMPLE_FSDP_STRATEGY
from torchtitan.experiments.graph_trainer.grad_accumulation import (
    insert_graph_gradient_accumulation,
)
from torchtitan.experiments.graph_trainer.graph_builder_utils import (
    _configure_fsdp_bucketing_pass,
    _find_fsdp_bucketing_pass,
)
from torchtitan.experiments.graph_trainer.graph_pp import (
    extract_fsdp_reduce_grad_graph,
    extract_fsdp_unshard_graph,
    partition_joint_graph,
    split_di_dw_graph,
)
from torchtitan.experiments.graph_trainer.graph_pp.partition import GraphMeta
from torchtitan.experiments.graph_trainer.graph_pp.region_utils import (
    eliminate_dead_code_with_region_effects,
)
from torchtitan.experiments.graph_trainer.graph_pp.split_fsdp_collectives import (
    FSDPGraphRegions,
)
from torchtitan.experiments.graph_trainer.graph_pp.utils import (
    example_inputs_from_placeholders,
    flatten_graph_values,
)
from torchtitan.experiments.graph_trainer.inductor_passes import (
    full_inductor_compilation_pass,
)
from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    extract_module_state,
    minimal_fx_tracer,
    TracedResult,
)
from torchtitan.experiments.graph_trainer.mutation_utils import (
    base_tensor_for_mutation_target,
    mutation_deps,
    mutation_target_nodes,
    node_closure_with_mutations,
)
from torchtitan.experiments.graph_trainer.passes import apply_graph_passes
from torchtitan.experiments.graph_trainer.selective_activation_remat import (
    selective_activation_remat_pass,
)
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel,
    FSDP_MESH_AXIS_NAMES_META,
    FSDP_PARAM_FQNS_META,
)
from torchtitan.models.common.attention import FlexInnerAttention

from torchtitan.models.common.moe import MoE
from torchtitan.trainer import Trainer


@dataclass(frozen=True, slots=True)
class _Dsv3MoeBlockTrace:
    traced: TracedResult
    flat_inputs: list[Any]
    output_grad: torch.Tensor
    num_param_grad_values: int
    num_sharded_param_values: int


@contextlib.contextmanager
def _stable_flex_attention_compile_config():
    original_configs = FlexInnerAttention.inductor_configs
    original_compiled_flex_attn = FlexInnerAttention._compiled_flex_attn
    FlexInnerAttention.inductor_configs = {
        **original_configs,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
    }
    FlexInnerAttention._compiled_flex_attn = torch.compile(
        flex_attention,
        options=FlexInnerAttention.inductor_configs,
    )
    try:
        yield
    finally:
        FlexInnerAttention.inductor_configs = original_configs
        FlexInnerAttention._compiled_flex_attn = original_compiled_flex_attn


def _trace_dsv3_moe_block_stage(
    *,
    batch_size: int = 2,
    seq_len: int = 128,
    include_input_grad: bool = True,
    fsdp_mesh: Any | None = None,
) -> _Dsv3MoeBlockTrace:
    """Trace a real DeepSeek V3 MoE decoder block as a GraphPP stage.

    This is intentionally CUDA-only: FlexInnerAttention backward is not supported on
    CPU, and these pass tests need to exercise the real BlockMask tracing path
    rather than a maskless SDPA shortcut. The unit test enables EP sharding
    metadata and traces the first MoE layer. When ``fsdp_mesh`` is supplied the
    same block is wrapped with the graph trainer's simple-FSDP path so the
    partition pass is tested against the collective shapes that later passes
    consume. True EP numerics are covered by the distributed GraphPP DSV3
    loss-compare tests.
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("DeepSeek V3 MoE block tracing requires CUDA")

    maybe_register_attention_metadata_pytree_nodes()
    torch.manual_seed(0)

    with _stable_flex_attention_compile_config():
        parallelism = ParallelismConfig(expert_parallel_degree=2)
        model_config = build_deepseek_v3_model_config(
            "debugmodel", attn_backend="flex", seq_len=seq_len, parallelism=parallelism
        )
        trainer_config = Trainer.Config(
            model=model_config,
            training=TrainingConfig(
                num_tokens_per_microbatch_per_dp_rank=batch_size * seq_len,
                steps=1,
                disable_accelerator_graphs=True,
            ),
            parallelism=parallelism,
            checkpointer=CheckpointManager.Config(initial_load_model_only=False),
            debug=DebugConfig(seed=0, deterministic=True),
        )
        moe_layer_config = model_config.layers[1]
        if not isinstance(moe_layer_config.feed_forward, MoE.Config):
            raise AssertionError("DeepSeek V3 MoE layer must contain an MoE block")

        with (
            patch(
                "torchtitan.distributed.spmd_types.spmd_mesh_size",
                side_effect=lambda axis: 2 if axis == "ep" else 1,
            ),
            torch.device("meta"),
        ):
            model = model_config.build()
        model._apply(
            lambda tensor: tensor.to(dtype=torch.bfloat16)
            if tensor.is_floating_point()
            else tensor
        )
        model.to_empty(device="cuda")
        with torch.no_grad():
            model.init_states(buffer_device=None)
        model.train()

        block = model.layers["1"]
        if not isinstance(block.feed_forward, MoE):
            raise AssertionError("DeepSeek V3 debug layer 1 must be a MoE layer")
        inner_attention_type = type(block.attention.inner_attention)
        if fsdp_mesh is not None:
            block = data_parallel(
                block,
                device_mesh=fsdp_mesh,
                mode="fully_shard",
            )

        num_tokens = batch_size * seq_len
        aux_loss_denominator = torch.tensor(num_tokens, device="cuda")
        x = torch.randn(
            num_tokens,
            model_config.dim,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=include_input_grad,
        )
        positions = torch.arange(seq_len, device="cuda").repeat(batch_size)
        attention_metadata = model._get_attention_metadata(positions)
        output_grad = torch.randn_like(x)

        def stage_step(
            x: torch.Tensor,
            positions: torch.Tensor,
            attention_metadata: Any,
            output_grad: torch.Tensor,
        ):
            out = block(
                x,
                attention_metadata.get(inner_attention_type),
                positions,
                aux_loss_denominator=aux_loss_denominator,
            )
            params = [
                p
                for _, p in block.named_parameters(remove_duplicate=False)
                if p.requires_grad
            ]
            grad_targets = [*params, x] if include_input_grad else params
            grads = torch.autograd.grad(
                out,
                grad_targets,
                grad_outputs=output_grad,
            )
            return [out, *grads]

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="flex_attention called without torch.compile",
                category=UserWarning,
            )
            traced = minimal_fx_tracer(stage_step, module=block)(
                x,
                positions,
                attention_metadata,
                output_grad,
            )

        user_flat_inputs, _ = pytree.tree_flatten(
            ((x, positions, attention_metadata, output_grad), {})
        )
        state_flat_inputs, _ = pytree.tree_flatten(extract_module_state(block))
        flat_inputs = flatten_graph_values([*state_flat_inputs, *user_flat_inputs])
        if len(flat_inputs) != len(traced.example_inputs):
            raise AssertionError(
                "Real flat inputs must match traced flat input count: "
                f"{len(flat_inputs)} != {len(traced.example_inputs)}"
            )

        state_params = [p for _, p in block.named_parameters(remove_duplicate=False)]
        grad_params = [p for p in state_params if p.requires_grad]
        return _Dsv3MoeBlockTrace(
            traced=traced,
            flat_inputs=flat_inputs,
            output_grad=output_grad,
            num_param_grad_values=len(flatten_graph_values(grad_params)),
            num_sharded_param_values=len(flatten_graph_values(state_params)),
        )


def _boxed_run(gm: fx.GraphModule, args: list[Any]):
    return fx.Interpreter(gm).boxed_run(args)


def _backward_args_from_partition(
    meta: GraphMeta,
    fw_outputs: tuple[Any, ...],
    backward_grad_inputs: tuple[Any, ...],
) -> list[Any]:
    saved_by_name = dict(
        zip(
            meta.saved_for_backward_names,
            fw_outputs[
                meta.num_fwd_user_outputs : meta.num_fwd_user_outputs
                + meta.num_saved_for_backward
            ],
            strict=True,
        )
    )
    backward_grad_by_name = dict(
        zip(
            meta.backward_grad_input_names,
            (backward_grad_inputs[index] for index in meta.backward_grad_input_indices),
            strict=True,
        )
    )
    return [
        saved_by_name[name] if name in saved_by_name else backward_grad_by_name[name]
        for name in meta.bwd_input_names
    ]


def _assert_tensor_sequence_equal(
    test_case: unittest.TestCase,
    actual_values: tuple[Any, ...],
    expected_values: tuple[Any, ...],
) -> None:
    test_case.assertEqual(len(actual_values), len(expected_values))
    for actual, expected in zip(actual_values, expected_values, strict=True):
        if actual is None or expected is None:
            test_case.assertIs(actual, expected)
        elif not isinstance(actual, torch.Tensor) or not isinstance(
            expected, torch.Tensor
        ):
            test_case.assertEqual(actual, expected)
        else:
            test_case.assertTrue(torch.equal(actual, expected))


class GraphPPPartitionTest(unittest.TestCase):
    def test_mutation_targets_follow_operator_schema(self) -> None:
        def mutation_step(
            x: torch.Tensor,
            y: torch.Tensor,
            out: torch.Tensor,
            found_inf: torch.Tensor,
            inv_scale: torch.Tensor,
        ) -> torch.Tensor:
            torch.ops.aten.add_.Tensor(x, y)
            torch.ops.aten.add.out(x, y, out=out)
            torch.ops.aten._amp_foreach_non_finite_check_and_unscale_.default(
                [x, y],
                found_inf,
                inv_scale,
            )
            return x

        gm = fx.symbolic_trace(mutation_step)
        placeholders = {
            node.name: node for node in gm.graph.find_nodes(op="placeholder")
        }
        (add_in_place,) = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.add_.Tensor,
        )
        (add_out,) = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.add.out,
        )
        (amp_update,) = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten._amp_foreach_non_finite_check_and_unscale_.default,
        )

        self.assertEqual(mutation_target_nodes(add_in_place), [placeholders["x"]])
        self.assertEqual(mutation_target_nodes(add_out), [placeholders["out"]])
        self.assertEqual(
            mutation_target_nodes(amp_update),
            [placeholders["x"], placeholders["y"], placeholders["found_inf"]],
        )
        self.assertEqual(
            mutation_deps(gm.graph),
            {
                placeholders["x"]: [add_in_place, amp_update],
                placeholders["out"]: [add_out],
                placeholders["y"]: [amp_update],
                placeholders["found_inf"]: [amp_update],
            },
        )

        def view_out_step(
            a: torch.Tensor,
            b: torch.Tensor,
            output: torch.Tensor,
        ) -> torch.Tensor:
            flat_a = torch.ops.aten.view.default(a, [-1])
            flat_b = torch.ops.aten.view.default(b, [-1])
            output_view = torch.ops.aten.view.default(output, [-1])
            torch.ops.aten.add.out(flat_a, flat_b, out=output_view)
            return output

        view_gm = fx.symbolic_trace(view_out_step)
        view_placeholders = {
            node.name: node for node in view_gm.graph.find_nodes(op="placeholder")
        }
        (view_add_out,) = view_gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.add.out,
        )
        (view_target,) = mutation_target_nodes(view_add_out)
        self.assertIs(
            base_tensor_for_mutation_target(view_target),
            view_placeholders["output"],
        )

    def test_partition_saves_out_variant_buffer_used_by_backward(self) -> None:
        def stage_step(
            x: torch.Tensor,
            y: torch.Tensor,
            out: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            torch.ops.aten.add.out(x, y, out=out)
            return torch.cos(x), torch.sin(out)

        x = torch.randn(2, 4)
        y = torch.randn(2, 4)
        out = torch.empty_like(x)
        base_traced = minimal_fx_tracer(lambda a, b, c: [a, b])(x, y, out)
        joint = fx.symbolic_trace(stage_step)
        traced = replace(base_traced, gm=joint)

        fw_module, bw_module, meta = partition_joint_graph(
            traced,
            num_fwd_outputs=1,
        )

        joint_inputs = [x.clone(), y.clone(), out.clone()]
        joint_outputs = _boxed_run(joint, joint_inputs)
        split_inputs = [x.clone(), y.clone(), out.clone()]
        fw_args = [split_inputs[index] for index in meta.fwd_flat_input_indices]
        fw_outputs = _boxed_run(fw_module, fw_args)
        bw_args = _backward_args_from_partition(meta, fw_outputs, ())
        bw_outputs = _boxed_run(bw_module, bw_args)

        _assert_tensor_sequence_equal(self, fw_outputs[:1], joint_outputs[:1])
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])
        self.assertIn("out", meta.saved_for_backward_names)
        self.assertIn("add_out", meta.fwd_side_effect_output_names)

    def test_out_variant_mutation_of_backward_only_input_raises(self) -> None:
        def stage_step(
            x: torch.Tensor,
            y: torch.Tensor,
            out: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            torch.ops.aten.add.out(x, y, out=out)
            return torch.cos(x), torch.sin(out)

        x = torch.randn(2, 4)
        y = torch.randn(2, 4)
        out = torch.empty_like(x)
        base_traced = minimal_fx_tracer(lambda a, b, c: [a, b])(x, y, out)
        traced = replace(base_traced, gm=fx.symbolic_trace(stage_step))

        with self.assertRaisesRegex(
            ValueError,
            "Forward mutation cannot target a backward-only input:.*target=out",
        ):
            partition_joint_graph(
                traced,
                num_fwd_outputs=1,
                backward_only_input_indices=(2,),
            )

    def test_multi_target_mutation_checks_every_written_input(self) -> None:
        def stage_step(
            x: torch.Tensor,
            y: torch.Tensor,
            found_inf: torch.Tensor,
            inv_scale: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            torch.ops.aten._amp_foreach_non_finite_check_and_unscale_.default(
                [x, y],
                found_inf,
                inv_scale,
            )
            return torch.cos(x), torch.sin(found_inf)

        x = torch.randn(2, 4)
        y = torch.randn(2, 4)
        found_inf = torch.zeros(1)
        inv_scale = torch.ones(1)
        base_traced = minimal_fx_tracer(lambda a, b, c, d: [a, c])(
            x,
            y,
            found_inf,
            inv_scale,
        )
        traced = replace(base_traced, gm=fx.symbolic_trace(stage_step))

        with self.assertRaisesRegex(
            ValueError,
            "Forward mutation cannot target a backward-only input:.*target=found_inf",
        ):
            partition_joint_graph(
                traced,
                num_fwd_outputs=1,
                backward_only_input_indices=(2,),
            )

    def test_partition_preserves_tensor_list_mutation(self) -> None:
        def stage_step(
            x: torch.Tensor,
            y: torch.Tensor,
            found_inf: torch.Tensor,
            inv_scale: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            torch.ops.aten._amp_foreach_non_finite_check_and_unscale_.default(
                [x, y],
                found_inf,
                inv_scale,
            )
            return torch.cos(x), torch.sin(y)

        x = torch.randn(2, 4)
        y = torch.randn(2, 4)
        found_inf = torch.zeros(1)
        inv_scale = torch.full((1,), 0.5)
        inputs = [x, y, found_inf, inv_scale]
        base_traced = minimal_fx_tracer(lambda a, b, c, d: [a, b])(*inputs)
        joint = fx.symbolic_trace(stage_step)
        traced = replace(base_traced, gm=joint)

        fw_module, bw_module, meta = partition_joint_graph(
            traced,
            num_fwd_outputs=1,
        )

        joint_outputs = _boxed_run(joint, [value.clone() for value in inputs])
        split_inputs = [value.clone() for value in inputs]
        fw_args = [split_inputs[index] for index in meta.fwd_flat_input_indices]
        fw_outputs = _boxed_run(fw_module, fw_args)
        bw_args = _backward_args_from_partition(meta, fw_outputs, ())
        bw_outputs = _boxed_run(bw_module, bw_args)

        _assert_tensor_sequence_equal(self, fw_outputs[:1], joint_outputs[:1])
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])
        (mutation,) = joint.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten._amp_foreach_non_finite_check_and_unscale_.default,
        )
        self.assertIn(mutation.name, meta.fwd_side_effect_output_names)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() >= (10, 0),
        "MXFP8 requires SM100 or later",
    )
    def test_partition_saves_mxfp8_wgrad_inputs_across_mutation(self) -> None:
        try:
            from torchtitan.quantization.mxfp8.tensor import _quantize_mxfp8_weight
        except ImportError as error:
            raise unittest.SkipTest("TorchAO MXFP8 is unavailable") from error

        torch.manual_seed(0)
        activation = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        grad_output = torch.randn_like(activation)
        with torch.no_grad():
            weight_operands = _quantize_mxfp8_weight(weight)
        weight_qdata = weight_operands.weight_qdata_fprop_KN
        weight_scale = weight_operands.weight_scale_fprop_swizzled
        base_traced = minimal_fx_tracer(lambda a, b, c, d: [a, b, c, d])(
            activation,
            weight_qdata,
            weight_scale,
            grad_output,
        )

        graph = fx.Graph()
        graph_activation = graph.placeholder("activation")
        graph_weight_qdata = graph.placeholder("weight_qdata")
        graph_weight_scale = graph.placeholder("weight_scale")
        graph_grad_output = graph.placeholder("grad_output")

        quantized_activation = graph.call_function(
            torch.ops.torchao.mxfp8_quantize.default,
            args=(graph_activation, True, True, 32, 32, "e4m3", "rceil"),
        )
        quantized_activation.meta["val"] = (None, None, None, None)
        activation_qdata_row = graph.call_function(
            operator.getitem, args=(quantized_activation, 0)
        )
        activation_qdata_col = graph.call_function(
            operator.getitem, args=(quantized_activation, 1)
        )
        activation_scale_row = graph.call_function(
            operator.getitem, args=(quantized_activation, 2)
        )
        activation_scale_col = graph.call_function(
            operator.getitem, args=(quantized_activation, 3)
        )
        activation_scale_row_swizzled = graph.call_function(
            torch.ops.torchao.triton_mx_block_rearrange.default,
            args=(activation_scale_row,),
        )
        activation_scale_col_swizzled = graph.call_function(
            torch.ops.torchao.triton_mx_block_rearrange.default,
            args=(activation_scale_col,),
        )
        output_buffer = graph.call_function(
            torch.ops.aten.empty_like.default,
            args=(graph_activation,),
        )
        graph.call_function(
            torch.ops.aten._scaled_mm_v2.out,
            args=(
                activation_qdata_row,
                graph_weight_qdata,
                [activation_scale_row_swizzled],
                [3],
                [1],
                [graph_weight_scale],
                [3],
                [1],
                None,
                torch.bfloat16,
                [],
                False,
            ),
            kwargs={"out": output_buffer},
        )
        graph.call_function(
            torch.ops.aten.add_.Tensor,
            args=(graph_activation, 256.0),
        )
        fwd_output = graph.call_function(
            torch.ops.aten.cos.default,
            args=(output_buffer,),
        )

        quantized_grad_output = graph.call_function(
            torch.ops.torchao.mxfp8_quantize.default,
            args=(graph_grad_output, False, True, 32, 32, "e4m3", "rceil"),
        )
        grad_output_qdata_col = graph.call_function(
            operator.getitem, args=(quantized_grad_output, 1)
        )
        grad_output_scale_col = graph.call_function(
            operator.getitem, args=(quantized_grad_output, 3)
        )
        grad_output_scale_col_swizzled = graph.call_function(
            torch.ops.torchao.triton_mx_block_rearrange.default,
            args=(grad_output_scale_col,),
        )
        grad_output_qdata_col_t = graph.call_function(
            torch.ops.aten.t.default,
            args=(grad_output_qdata_col,),
        )
        wgrad = graph.call_function(
            torch.ops.aten._scaled_mm_v2.default,
            args=(
                grad_output_qdata_col_t,
                activation_qdata_col,
                [grad_output_scale_col_swizzled],
                [3],
                [1],
                [activation_scale_col_swizzled],
                [3],
                [1],
                None,
                torch.bfloat16,
            ),
        )
        for node in (
            quantized_grad_output,
            grad_output_qdata_col,
            grad_output_scale_col,
            grad_output_scale_col_swizzled,
            grad_output_qdata_col_t,
            wgrad,
        ):
            node.meta["autograd_backward"] = True
        graph.output((fwd_output, wgrad))
        joint = _make_graph_module(graph)
        traced = replace(base_traced, gm=joint)

        fw_module, bw_module, meta = partition_joint_graph(
            traced,
            num_fwd_outputs=1,
            backward_only_input_indices=(3,),
        )

        inputs = [activation, weight_qdata, weight_scale, grad_output]
        joint_inputs = [value.clone() for value in inputs]
        joint_outputs = _boxed_run(joint, joint_inputs)
        split_inputs = [value.clone() for value in inputs]
        fw_args = [split_inputs[index] for index in meta.fwd_flat_input_indices]
        fw_outputs = _boxed_run(fw_module, fw_args)
        bw_args = _backward_args_from_partition(
            meta,
            fw_outputs,
            (split_inputs[3],),
        )
        bw_outputs = _boxed_run(bw_module, bw_args)

        _assert_tensor_sequence_equal(self, fw_outputs[:1], joint_outputs[:1])
        torch.testing.assert_close(
            bw_outputs[0],
            joint_outputs[1],
            rtol=0,
            atol=0,
        )
        self.assertIn(activation_qdata_col.name, meta.saved_for_backward_names)
        self.assertIn(activation_scale_col.name, meta.saved_for_backward_names)
        (backward_quantizer,) = bw_module.graph.find_nodes(
            op="call_function",
            target=torch.ops.torchao.mxfp8_quantize.default,
        )
        self.assertEqual(backward_quantizer.args[0].name, graph_grad_output.name)

    def test_partition_saves_dependency_before_input_mutation(self) -> None:
        x = torch.randn(2, 4)
        weight = torch.randn(2, 4)
        base_traced = minimal_fx_tracer(lambda a, b: [a, b])(x, weight)

        graph = fx.Graph()
        graph_x = graph.placeholder("x")
        graph_weight = graph.placeholder("weight")
        prepared_weight = graph.call_function(
            torch.ops.aten.sin.default,
            args=(graph_weight,),
        )
        output_buffer = graph.call_function(
            torch.ops.aten.empty_like.default,
            args=(graph_x,),
        )
        graph.call_function(
            torch.ops.aten.add.out,
            args=(graph_x, prepared_weight),
            kwargs={"out": output_buffer},
        )
        graph.call_function(
            torch.ops.aten.add_.Tensor,
            args=(graph_weight, 256.0),
        )
        fwd_output = graph.call_function(
            torch.ops.aten.cos.default,
            args=(output_buffer,),
        )
        bwd_output = graph.call_function(
            torch.ops.aten.mul.Tensor,
            args=(prepared_weight, graph_x),
        )
        bwd_output.meta["autograd_backward"] = True
        graph.output((fwd_output, bwd_output))
        joint = _make_graph_module(graph)
        traced = replace(base_traced, gm=joint)

        fw_module, bw_module, meta = partition_joint_graph(
            traced,
            num_fwd_outputs=1,
        )

        joint_inputs = [x.clone(), weight.clone()]
        joint_outputs = _boxed_run(joint, joint_inputs)
        split_inputs = [x.clone(), weight.clone()]
        fw_args = [split_inputs[index] for index in meta.fwd_flat_input_indices]
        fw_outputs = _boxed_run(fw_module, fw_args)
        bw_args = _backward_args_from_partition(meta, fw_outputs, ())
        bw_outputs = _boxed_run(bw_module, bw_args)

        _assert_tensor_sequence_equal(self, fw_outputs[:1], joint_outputs[:1])
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])
        self.assertIn(prepared_weight.name, meta.saved_for_backward_names)
        self.assertEqual(
            len(
                bw_module.graph.find_nodes(
                    op="call_function",
                    target=torch.ops.aten.sin.default,
                )
            ),
            0,
        )

    def test_partition_keeps_only_same_phase_effects(self) -> None:
        x = torch.randn(2, 4)
        fwd_state = torch.zeros_like(x)
        bwd_state = torch.zeros_like(x)
        base_traced = minimal_fx_tracer(lambda a, b, c: [a, b])(
            x,
            fwd_state,
            bwd_state,
        )

        graph = fx.Graph()
        graph_x = graph.placeholder("x")
        graph_fwd_state = graph.placeholder("fwd_state")
        graph_bwd_state = graph.placeholder("bwd_state")
        fwd_value = graph.call_function(
            torch.ops.aten.add.Tensor,
            args=(graph_x, 1.0),
        )
        fwd_copy = graph.call_function(
            torch.ops.aten.copy_.default,
            args=(graph_fwd_state, fwd_value),
        )
        graph.call_function(
            torch.ops.aten.rand.default,
            args=([2, 4],),
            kwargs={"device": "cpu"},
        )
        fwd_output = graph.call_function(torch.ops.aten.sin.default, args=(fwd_copy,))
        bwd_value = graph.call_function(
            torch.ops.aten.sub.Tensor,
            args=(graph_x, 1.0),
        )
        bwd_copy = graph.call_function(
            torch.ops.aten.copy_.default,
            args=(graph_bwd_state, bwd_value),
        )
        bwd_random = graph.call_function(
            torch.ops.aten.rand.default,
            args=([2, 4],),
            kwargs={"device": "cpu"},
        )
        bwd_output = graph.call_function(torch.ops.aten.cos.default, args=(bwd_copy,))
        for node in (bwd_value, bwd_copy, bwd_random, bwd_output):
            node.meta["autograd_backward"] = True
        graph.output((fwd_output, bwd_output))
        joint = _make_graph_module(graph)
        traced = replace(base_traced, gm=joint)

        fw_module, bw_module, meta = partition_joint_graph(
            traced,
            num_fwd_outputs=1,
        )

        for module, expected_backward in (
            (fw_module, False),
            (bw_module, True),
        ):
            effect_nodes = [
                node
                for node in module.graph.nodes
                if node.op == "call_function"
                and node.target
                in (torch.ops.aten.copy_.default, torch.ops.aten.rand.default)
            ]
            self.assertEqual(len(effect_nodes), 2)
            self.assertTrue(
                all(
                    bool(node.meta.get("autograd_backward", False)) == expected_backward
                    for node in effect_nodes
                )
            )

        joint_inputs = [x.clone(), fwd_state.clone(), bwd_state.clone()]
        torch.manual_seed(42)
        joint_outputs = _boxed_run(joint, list(joint_inputs))
        joint_rng_state = torch.get_rng_state()

        split_inputs = [x.clone(), fwd_state.clone(), bwd_state.clone()]
        torch.manual_seed(42)
        fw_args = [split_inputs[index] for index in meta.fwd_flat_input_indices]
        fw_outputs = _boxed_run(fw_module, list(fw_args))
        bw_args = _backward_args_from_partition(meta, fw_outputs, ())
        bw_outputs = _boxed_run(bw_module, bw_args)
        split_rng_state = torch.get_rng_state()

        _assert_tensor_sequence_equal(self, fw_outputs[:1], joint_outputs[:1])
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])
        self.assertTrue(torch.equal(split_inputs[1], joint_inputs[1]))
        self.assertTrue(torch.equal(split_inputs[2], joint_inputs[2]))
        self.assertTrue(torch.equal(split_rng_state, joint_rng_state))

    def test_partition_saves_inputs_to_backward_tensor_list_writes(self) -> None:
        x = torch.randn(2, 4)
        output_grad = torch.randn_like(x)
        base_traced = minimal_fx_tracer(lambda a, b: [a, b])(x, output_grad)

        graph = fx.Graph()
        graph_x = graph.placeholder("x")
        graph_output_grad = graph.placeholder("output_grad")
        scratch = graph.call_function(torch.ops.aten.empty_like.default, (graph_x,))
        graph.call_function(torch.ops.aten.copy_.default, (scratch, graph_x))
        full = graph.call_function(torch.ops.aten.empty_like.default, (graph_x,))
        fwd_value = graph.call_function(torch.ops.aten.view.default, (full, [2, 4]))
        graph.call_function(torch.ops.aten._foreach_copy_.default, ([full], [scratch]))
        buffer = graph.call_function(torch.ops.aten.empty.memory_format, args=([2, 4],))
        rows = [
            graph.call_function(torch.ops.aten.select.int, args=(buffer, 0, index))
            for index in range(2)
        ]
        full_grad = graph.call_function(
            torch.ops.aten.mul.Tensor, args=(fwd_value, graph_output_grad)
        )
        grad_rows = [
            graph.call_function(torch.ops.aten.select.int, args=(full_grad, 0, index))
            for index in range(2)
        ]
        writers = [
            graph.call_function(
                torch.ops.aten._foreach_copy_.default, args=([row], [grad_row])
            )
            for row, grad_row in zip(rows, grad_rows)
        ]
        fwd_output = graph.call_function(torch.ops.aten.sin.default, args=(fwd_value,))
        bwd_output = graph.call_function(torch.ops.aten.cos.default, args=(buffer,))
        for node in (buffer, *rows, full_grad, *grad_rows, *writers, bwd_output):
            node.meta["autograd_backward"] = True
        graph.output((fwd_output, bwd_output, fwd_value))
        joint = _make_graph_module(graph)
        traced = replace(base_traced, gm=joint)

        fw_module, bw_module, meta = partition_joint_graph(
            traced, num_fwd_outputs=1, backward_only_input_indices=(1,)
        )

        self.assertIn(fwd_value.name, meta.saved_for_backward_names)
        self.assertNotIn(scratch.name, meta.saved_for_backward_names)
        self.assertEqual(meta.backward_grad_input_indices, (0,))
        self.assertEqual(
            len(
                fw_module.graph.find_nodes(
                    op="call_function", target=torch.ops.aten._foreach_copy_.default
                )
            ),
            1,
        )
        self.assertEqual(
            len(
                bw_module.graph.find_nodes(
                    op="call_function", target=torch.ops.aten._foreach_copy_.default
                )
            ),
            2,
        )
        joint_outputs = _boxed_run(joint, [x.clone(), output_grad.clone()])
        fw_outputs = _boxed_run(fw_module, [x.clone()])
        bw_args = _backward_args_from_partition(
            meta, fw_outputs, (output_grad.clone(),)
        )
        bw_outputs = _boxed_run(bw_module, bw_args)
        _assert_tensor_sequence_equal(self, fw_outputs[:1], joint_outputs[:1])
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])

    def test_forward_writer_inputs_do_not_cross_into_backward(self) -> None:
        x = torch.randn(2, 4)
        y = torch.randn(2, 4)
        output_grad = torch.randn_like(x)
        base_traced = minimal_fx_tracer(lambda a, b, c: [a, b, c])(x, y, output_grad)

        graph = fx.Graph()
        graph_x, graph_y, graph_output_grad = (
            graph.placeholder(name) for name in ("x", "y", "output_grad")
        )
        buffer = graph.call_function(torch.ops.aten.empty_like.default, (graph_y,))
        graph.call_function(torch.ops.aten.copy_.default, (buffer, graph_x))
        fwd_output = graph.call_function(torch.ops.aten.sin.default, args=(graph_y,))
        bwd_output = graph.call_function(
            torch.ops.aten.mul.Tensor, args=(buffer, graph_output_grad)
        )
        bwd_output.meta["autograd_backward"] = True
        graph.output((fwd_output, bwd_output))
        joint = _make_graph_module(graph)

        fw_module, bw_module, meta = partition_joint_graph(
            replace(base_traced, gm=joint),
            num_fwd_outputs=1,
            backward_only_input_indices=(2,),
        )

        self.assertIn(buffer.name, meta.saved_for_backward_names)
        self.assertNotIn(graph_x.name, meta.saved_for_backward_names)
        joint_outputs = _boxed_run(joint, [x.clone(), y.clone(), output_grad.clone()])
        fw_outputs = _boxed_run(fw_module, [x.clone(), y.clone()])
        bw_args = _backward_args_from_partition(
            meta, fw_outputs, (output_grad.clone(),)
        )
        bw_outputs = _boxed_run(bw_module, bw_args)
        _assert_tensor_sequence_equal(self, fw_outputs[:1], joint_outputs[:1])
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])

    def test_forward_value_returned_by_backward_is_saved(self) -> None:
        x = torch.randn(2, 4)
        output_grad = torch.randn_like(x)
        base_traced = minimal_fx_tracer(lambda a, b: [a, b])(x, output_grad)

        graph = fx.Graph()
        graph_x, graph_output_grad = (
            graph.placeholder(name) for name in ("x", "output_grad")
        )
        returned = graph.call_function(torch.ops.aten.sin.default, args=(graph_x,))
        fwd_output = graph.call_function(torch.ops.aten.cos.default, args=(returned,))
        graph.output((fwd_output, returned))
        joint = _make_graph_module(graph)

        fw_module, bw_module, meta = partition_joint_graph(
            replace(base_traced, gm=joint),
            num_fwd_outputs=1,
            backward_only_input_indices=(1,),
        )

        self.assertIn(returned.name, meta.saved_for_backward_names)
        joint_outputs = _boxed_run(joint, [x.clone(), output_grad.clone()])
        fw_outputs = _boxed_run(fw_module, [x.clone()])
        bw_args = _backward_args_from_partition(
            meta, fw_outputs, (output_grad.clone(),)
        )
        _assert_tensor_sequence_equal(
            self, _boxed_run(bw_module, bw_args), joint_outputs[1:]
        )

    def test_real_dsv3_moe_block_partition_matches_joint_graph(self) -> None:
        traced_block = _trace_dsv3_moe_block_stage()

        fw_module, bw_module, meta = partition_joint_graph(
            traced_block.traced,
            num_fwd_outputs=1,
            backward_only_input_indices=(len(traced_block.traced.example_inputs) - 1,),
        )

        joint_outputs = traced_block.traced.gm(*traced_block.flat_inputs)
        fw_args = [
            traced_block.flat_inputs[index] for index in meta.fwd_flat_input_indices
        ]
        fw_outputs = _boxed_run(fw_module, list(fw_args))

        self.assertTrue(torch.equal(fw_outputs[0], joint_outputs[0]))
        self.assertEqual(meta.num_backward_grad_inputs, 1)
        self.assertEqual(
            meta.num_bwd_outputs,
            traced_block.num_param_grad_values + 1,
        )
        self.assertGreater(meta.num_saved_for_backward, 0)
        self.assertEqual(
            len(fw_outputs),
            meta.num_fwd_user_outputs
            + meta.num_saved_for_backward
            + meta.num_fwd_side_effect_outputs,
        )

        bw_args = _backward_args_from_partition(
            meta,
            fw_outputs,
            (traced_block.output_grad,),
        )
        bw_outputs = _boxed_run(bw_module, list(bw_args))
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])

    def test_partition_saves_backward_passthrough_placeholders(self) -> None:
        def stage_step(
            x: torch.Tensor,
            dtensor_layout_metadata: torch.Tensor,
            output_grad: torch.Tensor,
        ):
            out = x.sin()
            (grad_x,) = torch.autograd.grad(
                out,
                x,
                grad_outputs=output_grad,
            )
            return [out, grad_x, dtensor_layout_metadata]

        x = torch.randn(2, 4, requires_grad=True)
        dtensor_layout_metadata = torch.arange(2)
        output_grad = torch.randn(2, 4)
        traced = minimal_fx_tracer(stage_step)(x, dtensor_layout_metadata, output_grad)

        fw_module, bw_module, meta = partition_joint_graph(
            traced,
            num_fwd_outputs=1,
            backward_only_input_indices=(len(traced.example_inputs) - 1,),
        )

        flat_inputs = [x, dtensor_layout_metadata, output_grad]
        fw_args = [flat_inputs[index] for index in meta.fwd_flat_input_indices]
        fw_outputs = _boxed_run(fw_module, fw_args)

        self.assertIn("arg1_1", meta.saved_for_backward_names)
        self.assertNotIn("arg2_1", meta.fwd_input_names)
        self.assertEqual(
            meta.bwd_input_names,
            (*meta.saved_for_backward_names, *meta.backward_grad_input_names),
        )

        bw_args = _backward_args_from_partition(meta, fw_outputs, (output_grad,))
        bw_outputs = _boxed_run(bw_module, bw_args)
        joint_outputs = traced.gm(*flat_inputs)
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])

    def test_partition_saves_forward_input_used_only_by_backward(self) -> None:
        def stage_step(
            x: torch.Tensor,
            backward_mask: torch.Tensor,
            output_grad: torch.Tensor,
        ):
            out = x.sin()
            grad_x = output_grad * backward_mask
            return [out, grad_x]

        x = torch.randn(2, 4)
        backward_mask = torch.randn(2, 4)
        output_grad = torch.randn(2, 4)
        traced = minimal_fx_tracer(stage_step)(x, backward_mask, output_grad)

        fw_module, bw_module, meta = partition_joint_graph(
            traced,
            num_fwd_outputs=1,
            backward_only_input_indices=(len(traced.example_inputs) - 1,),
        )

        flat_inputs = [x, backward_mask, output_grad]
        fw_args = [flat_inputs[index] for index in meta.fwd_flat_input_indices]
        fw_outputs = _boxed_run(fw_module, fw_args)

        self.assertIn("arg1_1", meta.saved_for_backward_names)
        self.assertNotIn("arg2_1", meta.fwd_input_names)
        bw_args = _backward_args_from_partition(meta, fw_outputs, (output_grad,))
        bw_outputs = _boxed_run(bw_module, bw_args)
        joint_outputs = traced.gm(*flat_inputs)
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])

    def test_invalid_backward_only_input_indices_raise(self) -> None:
        def stage_step(x: torch.Tensor, output_grad: torch.Tensor):
            out = x.sin()
            (grad_x,) = torch.autograd.grad(out, x, grad_outputs=output_grad)
            return [out, grad_x]

        x = torch.randn(2, 4, requires_grad=True)
        output_grad = torch.randn(2, 4)
        traced = minimal_fx_tracer(stage_step)(x, output_grad)

        with self.assertRaisesRegex(ValueError, "must be unique"):
            partition_joint_graph(
                traced,
                num_fwd_outputs=1,
                backward_only_input_indices=(1, 1),
            )

        with self.assertRaisesRegex(ValueError, "must reference traced graph"):
            partition_joint_graph(
                traced,
                num_fwd_outputs=1,
                backward_only_input_indices=(len(traced.example_inputs),),
            )

    def test_backward_only_input_required_by_forward_raises(self) -> None:
        def stage_step(x: torch.Tensor, output_grads_from_next: torch.Tensor):
            out = x + output_grads_from_next
            (grad_x,) = torch.autograd.grad(out.sum(), x)
            return [out, grad_x]

        x = torch.randn(2, 4, requires_grad=True)
        output_grads_from_next = torch.randn(2, 4)
        traced = minimal_fx_tracer(stage_step)(x, output_grads_from_next)

        with self.assertRaisesRegex(
            ValueError,
            "Forward graph outputs require backward-only inputs",
        ):
            partition_joint_graph(
                traced,
                num_fwd_outputs=1,
                backward_only_input_indices=(1,),
            )

    def test_forward_mutation_of_backward_only_input_raises(self) -> None:
        def stage_step(x: torch.Tensor, output_grads_from_next: torch.Tensor):
            output_grads_from_next.add_(1.0)
            out = x.sin()
            (grad_x,) = torch.autograd.grad(
                out,
                x,
                grad_outputs=torch.ones_like(out),
            )
            return [out, grad_x]

        x = torch.randn(2, 4, requires_grad=True)
        output_grads_from_next = torch.randn(2, 4)
        traced = minimal_fx_tracer(stage_step)(x, output_grads_from_next)

        with self.assertRaisesRegex(
            ValueError,
            "Forward mutation cannot target a backward-only input",
        ):
            partition_joint_graph(
                traced,
                num_fwd_outputs=1,
                backward_only_input_indices=(1,),
            )


class _GraphPPDsv3FSDPTest(FSDPTest):
    @property
    def world_size(self) -> int:
        return max(1, min(torch.cuda.device_count(), 2))

    def _setup(self) -> None:
        self.parallelism_context = ParallelismContext(
            dp_shard=-1,
            dp_replicate=1,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )


class GraphPPPartitionFSDPTest(_GraphPPDsv3FSDPTest):
    def test_real_dsv3_moe_block_fsdp_partition_matches_joint_graph(self) -> None:
        if torch.cuda.device_count() < 2:
            raise unittest.SkipTest("real FSDP collective trace requires 2 GPUs")

        self._setup()
        traced_block = _trace_dsv3_moe_block_stage(
            fsdp_mesh=get_simple_fsdp_mesh(self.parallelism_context)
        )
        all_gathers = traced_block.traced.gm.graph.find_nodes(
            op="call_function",
            target=torch.ops._c10d_functional.all_gather_into_tensor.default,
        )
        self.assertGreater(len(all_gathers), 0)
        for all_gather in all_gathers:
            param_fqns = all_gather.meta.get("custom", {}).get(FSDP_PARAM_FQNS_META)
            self.assertIsNotNone(param_fqns)
            self.assertEqual(len(param_fqns), 1)
            (wait,) = all_gather.users
            self.assertEqual(
                wait.meta.get("custom", {}).get(FSDP_PARAM_FQNS_META),
                param_fqns,
            )

        fw_module, bw_module, meta = partition_joint_graph(
            traced_block.traced,
            num_fwd_outputs=1,
            backward_only_input_indices=(len(traced_block.traced.example_inputs) - 1,),
        )

        joint_outputs = traced_block.traced.gm(*traced_block.flat_inputs)
        fw_args = [
            traced_block.flat_inputs[index] for index in meta.fwd_flat_input_indices
        ]
        fw_outputs = _boxed_run(fw_module, list(fw_args))
        bw_args = _backward_args_from_partition(
            meta,
            fw_outputs,
            (traced_block.output_grad,),
        )
        bw_outputs = _boxed_run(bw_module, list(bw_args))

        self.assertTrue(torch.equal(fw_outputs[0], joint_outputs[0]))
        _assert_tensor_sequence_equal(self, bw_outputs, joint_outputs[1:])


def _backward_with_routed_token_live_ins() -> fx.GraphModule:
    """Build a backward graph whose dW live-ins are shaped ``(u0 + u1, D)``.

    This mirrors routed MoE tokens received from an EP all-to-all: ``u0`` and
    ``u1`` are SymInt inputs that bind those shapes, but no dW op reads them.
    """
    aten = torch.ops.aten
    shape_env = ShapeEnv()
    graph = fx.Graph()
    with FakeTensorMode(shape_env=shape_env):
        with shape_env.ignore_fresh_unbacked_symbols():
            u0 = shape_env.create_unbacked_symint()
            u1 = shape_env.create_unbacked_symint()
        placeholder_vals = {
            "u0": u0,
            "u1": u1,
            "x": torch.empty(u0 + u1, 4),
            "w": torch.empty(3, 4),
            "tangents_1": torch.empty(u0 + u1, 3),
        }
        nodes = {}
        for name, val in placeholder_vals.items():
            nodes[name] = graph.placeholder(name)
            nodes[name].meta["val"] = val

        def call(target, *args: fx.Node) -> fx.Node:
            node = graph.call_function(target, args)
            node.meta["val"] = target(*(arg.meta["val"] for arg in args))
            return node

        grad_x = call(aten.mm.default, nodes["tangents_1"], nodes["w"])
        grad_out_t = call(aten.t.default, nodes["tangents_1"])
        grad_w = call(aten.mm.default, grad_out_t, nodes["x"])
        graph.output((grad_w, grad_x))
    return _make_graph_module(graph)


class GraphPPSplitDiDwTest(unittest.TestCase):
    def test_split_executes_shared_mutations_and_collectives_once(self) -> None:
        reduce_scatter = torch.ops._c10d_functional.reduce_scatter_tensor.default
        graph = fx.Graph()
        x = graph.placeholder("x")
        output_grad = graph.placeholder("output_grad")
        accumulator = graph.placeholder("accumulator")
        reduced = graph.call_function(reduce_scatter, (x, "sum", 1, _FAKE_PG))
        waited = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, (reduced,)
        )
        private = graph.call_function(torch.ops.aten.empty_like.default, (x,))
        copied = graph.call_function(
            torch.ops.aten._foreach_copy_.default, ([private], [waited])
        )
        input_grad = graph.call_function(
            torch.ops.aten.mul.Tensor, (private, output_grad)
        )
        graph.call_function(torch.ops.aten.add_.Tensor, (accumulator, private))
        param_grad = graph.call_function(torch.ops.aten.mul.Tensor, (x, accumulator))
        graph.output((param_grad, input_grad))
        with FakeTensorMode():
            for node in graph.nodes:
                if node.op != "output":
                    node.meta["val"] = None if node is copied else torch.empty(4)
        gm = _make_graph_module(graph)
        split = split_di_dw_graph(gm, num_param_grads=1)
        self.assertIsNotNone(split)
        assert split is not None
        for target in (reduce_scatter, torch.ops.aten._foreach_copy_.default):
            self.assertIn(target, _call_targets(split.bw_di_module))
            self.assertNotIn(target, _call_targets(split.bw_dw_module))
        inputs = (torch.ones(4), torch.full((4,), 2.0), torch.ones(4))
        original_inputs = [value.clone() for value in inputs]
        expected = _FakeCollectiveInterpreter(gm).run(*original_inputs)
        actual_inputs = [value.clone() for value in inputs]
        di_outputs = _FakeCollectiveInterpreter(split.bw_di_module).run(*actual_inputs)
        dw_outputs = _FakeCollectiveInterpreter(split.bw_dw_module).run(*di_outputs[1:])
        _assert_tensor_sequence_equal(self, dw_outputs, expected[:1])
        _assert_tensor_sequence_equal(self, di_outputs[:1], expected[1:])
        torch.testing.assert_close(actual_inputs[2], original_inputs[2])

    def test_split_forwards_symbol_bindings_for_dw_live_ins(self) -> None:
        bw_module = _backward_with_routed_token_live_ins()

        split = split_di_dw_graph(bw_module, num_param_grads=1)

        if split is None:
            self.fail("Expected dI/dW split for graph with input grad")
        dw_bindings = find_symbol_binding_fx_nodes(split.bw_dw_module.graph)
        self.assertEqual(
            sorted(node.name for node in dw_bindings.values()), ["u0", "u1"]
        )
        for binding in dw_bindings.values():
            self.assertEqual(
                [user.target for user in binding.users],
                [torch.ops.aten.sym_constrain_range_for_size.default],
            )

        bw_args = [2, 3, torch.randn(5, 4), torch.randn(3, 4), torch.randn(5, 3)]
        full_bw_outputs = _boxed_run(bw_module, list(bw_args))
        di_outputs = _boxed_run(split.bw_di_module, list(bw_args))
        dw_outputs = _boxed_run(
            split.bw_dw_module, list(di_outputs[split.num_input_grads :])
        )
        _assert_tensor_sequence_equal(
            self, di_outputs[: split.num_input_grads], full_bw_outputs[1:]
        )
        _assert_tensor_sequence_equal(self, dw_outputs, full_bw_outputs[:1])

    def test_dw_graph_with_routed_token_live_ins_compiles_with_inductor(
        self,
    ) -> None:
        bw_module = _backward_with_routed_token_live_ins()
        split = split_di_dw_graph(bw_module, num_param_grads=1)
        if split is None:
            self.fail("Expected dI/dW split for graph with input grad")

        compiled_dw = full_inductor_compilation_pass(
            split.bw_dw_module,
            example_inputs_from_placeholders(split.bw_dw_module),
            boxed_codegen=True,
        )

        bw_args = [2, 3, torch.randn(5, 4), torch.randn(3, 4), torch.randn(5, 3)]
        full_bw_outputs = _boxed_run(bw_module, list(bw_args))
        di_outputs = _boxed_run(split.bw_di_module, list(bw_args))
        dw_outputs = compiled_dw(list(di_outputs[split.num_input_grads :]))
        torch.testing.assert_close(dw_outputs[0], full_bw_outputs[0])

    def test_real_dsv3_moe_block_split_reconstructs_backward(self) -> None:
        traced_block = _trace_dsv3_moe_block_stage()
        fw_module, bw_module, meta = partition_joint_graph(
            traced_block.traced,
            num_fwd_outputs=1,
            backward_only_input_indices=(len(traced_block.traced.example_inputs) - 1,),
        )
        split = split_di_dw_graph(
            bw_module,
            num_param_grads=traced_block.num_param_grad_values,
        )

        self.assertIsNotNone(split)
        if split is None:
            self.fail("Expected dI/dW split for decoder block with input grad")
        self.assertEqual(split.num_input_grads, 1)
        self.assertGreater(len(split.bw_dw_input_names), 0)

        fw_args = [
            traced_block.flat_inputs[index] for index in meta.fwd_flat_input_indices
        ]
        fw_outputs = _boxed_run(fw_module, list(fw_args))
        bw_args = _backward_args_from_partition(
            meta,
            fw_outputs,
            (traced_block.output_grad,),
        )
        full_bw_outputs = _boxed_run(bw_module, list(bw_args))

        di_outputs = _boxed_run(split.bw_di_module, list(bw_args))
        input_grads_to_prev = di_outputs[: split.num_input_grads]
        dw_live_ins = di_outputs[split.num_input_grads :]
        dw_outputs = _boxed_run(split.bw_dw_module, list(dw_live_ins))

        _assert_tensor_sequence_equal(
            self,
            input_grads_to_prev,
            full_bw_outputs[traced_block.num_param_grad_values :],
        )
        _assert_tensor_sequence_equal(
            self,
            dw_outputs,
            full_bw_outputs[: traced_block.num_param_grad_values],
        )

    def test_real_dsv3_moe_block_without_input_grad_skips_split(self) -> None:
        traced_block = _trace_dsv3_moe_block_stage(include_input_grad=False)
        _, bw_module, _ = partition_joint_graph(
            traced_block.traced,
            num_fwd_outputs=1,
            backward_only_input_indices=(len(traced_block.traced.example_inputs) - 1,),
        )

        split = split_di_dw_graph(
            bw_module,
            num_param_grads=traced_block.num_param_grad_values,
        )

        self.assertIsNone(split)


_FAKE_PG = "graph_pp_test_pg"
_FAKE_PG_2 = "graph_pp_test_pg_2"


def _call_targets(gm: fx.GraphModule) -> set[object]:
    return {node.target for node in gm.graph.nodes if node.op == "call_function"}


def _placeholder_names(gm: fx.GraphModule) -> tuple[str, ...]:
    return tuple(node.name for node in gm.graph.find_nodes(op="placeholder"))


def _make_graph_module(graph: fx.Graph) -> fx.GraphModule:
    gm = fx.GraphModule({}, graph)
    gm.graph.lint()
    gm.recompile()
    return gm


class _FakeCollectiveInterpreter(fx.Interpreter):
    def call_function(self, target, args, kwargs):
        if target == torch.ops._c10d_functional.all_gather_into_tensor.default:
            if args[1] != 1:
                raise ValueError("Test interpreter supports group size one only")
            return args[0]
        if target == torch.ops._c10d_functional.all_gather_into_tensor_out.default:
            if args[1] != 1:
                raise ValueError("Test interpreter supports group size one only")
            kwargs["out"].copy_(args[0])
            return kwargs["out"]
        if target == torch.ops._c10d_functional.reduce_scatter_tensor.default:
            return args[0].chunk(args[2], dim=0)[0]
        if target == torch.ops._c10d_functional.all_reduce.default:
            return args[0]
        if target == torch.ops._c10d_functional.wait_tensor.default:
            return args[0]
        return super().call_function(target, args, kwargs)


def _make_unbucketed_action_graph(
    collective: str,
    *,
    separate_process_groups: bool = False,
) -> fx.GraphModule:
    graph = fx.Graph()
    first = graph.placeholder("first")
    second = graph.placeholder("second")
    with FakeTensorMode() as fake_mode:
        first_value = fake_mode.from_tensor(torch.empty(2, dtype=torch.float32))
        second_value = fake_mode.from_tensor(torch.empty(3, dtype=torch.float32))
    first.meta["val"] = first_value
    second.meta["val"] = second_value

    outputs = []
    for index, (value, fake_value) in enumerate(
        ((first, first_value), (second, second_value))
    ):
        group_name = _FAKE_PG_2 if separate_process_groups and index == 1 else _FAKE_PG
        if collective == "all_gather":
            start = graph.call_function(
                torch.ops._c10d_functional.all_gather_into_tensor.default,
                args=(value, 1, group_name),
            )
        elif collective == "reduce_scatter":
            start = graph.call_function(
                torch.ops._c10d_functional.reduce_scatter_tensor.default,
                args=(value, "sum", 1, group_name),
            )
        elif collective == "all_reduce":
            start = graph.call_function(
                torch.ops._c10d_functional.all_reduce.default,
                args=(value, "sum", group_name),
            )
        else:
            raise ValueError(f"Unsupported test collective: {collective}")
        wait = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default,
            args=(start,),
        )
        for node in (start, wait):
            node.meta["val"] = fake_value
            node.meta["custom"] = {_MODULE_FQN: f"layers.0.part{index}"}
        outputs.append(wait)
    graph.output(tuple(outputs))
    return _make_graph_module(graph)


def _make_multilayer_unbucketed_action_graph(collective: str) -> fx.GraphModule:
    graph = fx.Graph()
    outputs = []
    with FakeTensorMode() as fake_mode:
        values = []
        for layer_id in range(2):
            for part_id in range(2):
                name = f"layer_{layer_id}_part_{part_id}"
                value = graph.placeholder(name)
                fake_value = fake_mode.from_tensor(torch.empty(2 + part_id))
                value.meta["val"] = fake_value
                values.append((layer_id, part_id, value, fake_value))
        for layer_id, part_id, value, fake_value in values:
            if collective == "all_gather":
                start = graph.call_function(
                    torch.ops._c10d_functional.all_gather_into_tensor.default,
                    args=(value, 1, _FAKE_PG),
                )
            elif collective == "reduce_scatter":
                start = graph.call_function(
                    torch.ops._c10d_functional.reduce_scatter_tensor.default,
                    args=(value, "sum", 1, _FAKE_PG),
                )
            elif collective == "all_reduce":
                start = graph.call_function(
                    torch.ops._c10d_functional.all_reduce.default,
                    args=(value, "sum", _FAKE_PG),
                )
            else:
                raise ValueError(f"Unsupported test collective: {collective}")
            wait = graph.call_function(
                torch.ops._c10d_functional.wait_tensor.default,
                args=(start,),
            )
            module_fqn = f"layers.{layer_id}.part{part_id}"
            for node in (start, wait):
                node.meta["val"] = fake_value
                node.meta["custom"] = {
                    _MODULE_FQN: module_fqn,
                    FSDP_PARAM_FQNS_META: (f"{module_fqn}.weight",),
                }
            outputs.append(wait)
    graph.output(tuple(outputs))
    return _make_graph_module(graph)


def _make_interleaved_reduce_grad_action_graph() -> fx.GraphModule:
    graph = fx.Graph()
    outputs = []
    with FakeTensorMode() as fake_mode:
        fake_values = tuple(
            fake_mode.from_tensor(torch.empty(size, dtype=torch.float32))
            for size in (2, 3)
        )
    for index, fake_value in enumerate(fake_values):
        gradient = graph.placeholder(f"gradient_{index}")
        gradient.meta["val"] = fake_value
        reduce_scatter = graph.call_function(
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            args=(gradient, "sum", 1, _FAKE_PG),
        )
        reduce_scatter.meta["val"] = fake_value
        reduce_scatter_wait = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default,
            args=(reduce_scatter,),
        )
        reduce_scatter_wait.meta["val"] = fake_value
        cast = graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(reduce_scatter_wait,),
            kwargs={"dtype": torch.float32},
        )
        cast.meta["val"] = fake_value
        all_reduce = graph.call_function(
            torch.ops._c10d_functional.all_reduce.default,
            args=(cast, "sum", _FAKE_PG),
        )
        all_reduce.meta["val"] = fake_value
        all_reduce_wait = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default,
            args=(all_reduce,),
        )
        all_reduce_wait.meta["val"] = fake_value
        outputs.append(all_reduce_wait)
    graph.output(tuple(outputs))
    return _make_graph_module(graph)


def _quantize_weight_for_graph_test(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return weight, weight, weight


def _make_forward_graph_with_unshard_and_replicated_param() -> fx.GraphModule:
    graph = fx.Graph()
    sharded_param = graph.placeholder("sharded_param")
    replicated_param = graph.placeholder("replicated_param")
    x = graph.placeholder("x")
    all_gather = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(sharded_param, 1, _FAKE_PG),
    )
    wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(all_gather,),
    )
    split = graph.call_function(torch.ops.aten.split.Tensor, args=(wait, 2, 0))
    left = graph.call_function(operator.getitem, args=(split, 0))
    right = graph.call_function(operator.getitem, args=(split, 1))
    unsharded_param = graph.call_function(
        torch.ops.aten.cat.default,
        args=([left, right], 0),
    )
    duplicate_all_gather = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(sharded_param, 1, _FAKE_PG),
    )
    duplicate_wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(duplicate_all_gather,),
    )
    duplicate_split = graph.call_function(
        torch.ops.aten.split.Tensor,
        args=(duplicate_wait, 2, 0),
    )
    duplicate_left = graph.call_function(operator.getitem, args=(duplicate_split, 0))
    duplicate_right = graph.call_function(operator.getitem, args=(duplicate_split, 1))
    duplicate_unsharded_param = graph.call_function(
        torch.ops.aten.cat.default,
        args=([duplicate_left, duplicate_right], 0),
    )
    fsdp_meta = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
    for node in (
        all_gather,
        wait,
        split,
        left,
        right,
        unsharded_param,
        duplicate_all_gather,
        duplicate_wait,
        duplicate_split,
        duplicate_left,
        duplicate_right,
        duplicate_unsharded_param,
    ):
        node.meta["custom"] = fsdp_meta
    sharded_param_uses = graph.call_function(
        torch.ops.aten.add.Tensor,
        args=(unsharded_param, duplicate_unsharded_param),
    )
    params = graph.call_function(
        torch.ops.aten.add.Tensor,
        args=(sharded_param_uses, replicated_param),
    )
    out = graph.call_function(torch.ops.aten.add.Tensor, args=(params, x))
    graph.output((out,))
    return _make_graph_module(graph)


def _make_forward_graph_with_quantized_unshard() -> fx.GraphModule:
    graph = fx.Graph()
    sharded_param = graph.placeholder("sharded_param")
    x = graph.placeholder("x")
    all_gather = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(sharded_param, 1, _FAKE_PG),
    )
    wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(all_gather,),
    )
    unsharded_param = graph.call_function(
        torch.ops.aten.view.default,
        args=(wait, [4]),
    )
    quantized_operands = graph.call_function(
        _quantize_weight_for_graph_test,
        args=(unsharded_param,),
    )
    fsdp_meta = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
    for node in (all_gather, wait, unsharded_param, quantized_operands):
        node.meta["custom"] = fsdp_meta
    qdata = graph.call_function(operator.getitem, args=(quantized_operands, 0))
    fwd_scale = graph.call_function(operator.getitem, args=(quantized_operands, 1))
    dgrad_scale = graph.call_function(operator.getitem, args=(quantized_operands, 2))
    operands = graph.call_function(
        torch.ops.aten.add.Tensor,
        args=(qdata, fwd_scale),
    )
    operands = graph.call_function(
        torch.ops.aten.add.Tensor,
        args=(operands, dgrad_scale),
    )
    out = graph.call_function(torch.ops.aten.add.Tensor, args=(operands, x))
    graph.output((out,))
    return _make_graph_module(graph)


def _make_forward_graph_with_annotated_unshard() -> fx.GraphModule:
    graph = fx.Graph()
    sharded_param = graph.placeholder("sharded_param")
    x = graph.placeholder("x")
    all_gather = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(sharded_param, 1, _FAKE_PG),
    )
    wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(all_gather,),
    )
    view = graph.call_function(torch.ops.aten.view.default, args=(wait, [4]))
    unsharded_param = graph.call_function(torch.ops.aten.clone.default, args=(view,))
    compute = graph.call_function(torch.ops.aten.relu.default, args=(unsharded_param,))
    backward = graph.call_function(torch.ops.aten.neg.default, args=(unsharded_param,))
    out = graph.call_function(torch.ops.aten.add.Tensor, args=(compute, x))
    graph.output((out, backward))

    fsdp_meta = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
    for node in (all_gather, wait, view, unsharded_param):
        node.meta["custom"] = fsdp_meta
    backward.meta["custom"] = fsdp_meta
    backward.meta["autograd_backward"] = True
    return _make_graph_module(graph)


def _make_forward_graph_with_direct_unshard() -> fx.GraphModule:
    graph = fx.Graph()
    sharded_param = graph.placeholder("sharded_param")
    x = graph.placeholder("x")
    all_gather = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(sharded_param, 1, _FAKE_PG),
    )
    wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(all_gather,),
    )
    fsdp_meta = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
    for node in (all_gather, wait):
        node.meta["custom"] = fsdp_meta
    out = graph.call_function(torch.ops.aten.add.Tensor, args=(wait, x))
    graph.output((out,))
    return _make_graph_module(graph)


def _make_forward_graph_with_dense_and_expert_unshards() -> fx.GraphModule:
    graph = fx.Graph()
    outputs = []
    with FakeTensorMode() as fake_mode:
        specs = (
            ("dense_param_0", 2, 4, _FAKE_PG, "dp_shard"),
            ("dense_param_1", 3, 4, _FAKE_PG, "dp_shard"),
            ("expert_param", 4, 2, _FAKE_PG_2, "edp_shard"),
        )
        for name, size, group_size, group_name, mesh_axis_name in specs:
            param = graph.placeholder(name)
            param.meta["val"] = fake_mode.from_tensor(torch.empty(size))
            all_gather = graph.call_function(
                torch.ops._c10d_functional.all_gather_into_tensor.default,
                args=(param, group_size, group_name),
            )
            wait = graph.call_function(
                torch.ops._c10d_functional.wait_tensor.default,
                args=(all_gather,),
            )
            gathered = fake_mode.from_tensor(torch.empty(size * group_size))
            fsdp_meta = {
                FSDP_PARAM_FQNS_META: (name,),
                FSDP_MESH_AXIS_NAMES_META: (mesh_axis_name,),
            }
            for node in (all_gather, wait):
                node.meta["val"] = gathered
                node.meta["custom"] = fsdp_meta
            outputs.append(wait)
    graph.output(tuple(outputs))
    return _make_graph_module(graph)


def _make_joint_graph_with_fsdp_boundaries() -> fx.GraphModule:
    graph = fx.Graph()
    sharded_param = graph.placeholder("sharded_param")
    x = graph.placeholder("x")
    all_gather = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(sharded_param, 1, _FAKE_PG),
    )
    wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(all_gather,),
    )
    fsdp_meta = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
    for node in (all_gather, wait):
        node.meta["custom"] = fsdp_meta
    forward = graph.call_function(torch.ops.aten.mul.Tensor, args=(wait, x))
    loss = graph.call_function(torch.ops.aten.sum.default, args=(forward,))
    raw_grad = graph.call_function(
        torch.ops.aten.add.Tensor,
        args=(sharded_param, x),
    )
    raw_grad.meta["autograd_backward"] = True
    cast = graph.call_function(
        torch.ops.aten._to_copy.default,
        args=(raw_grad,),
        kwargs={"dtype": torch.float32},
    )
    reduce_scatter = graph.call_function(
        torch.ops._c10d_functional.reduce_scatter_tensor.default,
        args=(cast, "sum", 1, _FAKE_PG),
    )
    reduce_scatter_wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(reduce_scatter,),
    )
    graph.output((loss, reduce_scatter_wait))
    return _make_graph_module(graph)


def _make_forward_graph_without_fsdp() -> fx.GraphModule:
    graph = fx.Graph()
    param = graph.placeholder("param")
    x = graph.placeholder("x")
    out = graph.call_function(torch.ops.aten.add.Tensor, args=(param, x))
    graph.output((out,))
    return _make_graph_module(graph)


def _make_forward_graph_without_wait() -> fx.GraphModule:
    graph = fx.Graph()
    param = graph.placeholder("param")
    x = graph.placeholder("x")
    all_gather = graph.call_function(
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        args=(param, 1, _FAKE_PG),
    )
    all_gather.meta["custom"] = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
    out = graph.call_function(torch.ops.aten.add.Tensor, args=(all_gather, x))
    graph.output((out,))
    return _make_graph_module(graph)


def _make_backward_graph_with_reduce_grad_epilogues() -> fx.GraphModule:
    graph = fx.Graph()
    fsdp_grad = graph.placeholder("fsdp_grad")
    ddp_grad = graph.placeholder("ddp_grad")
    input_grad = graph.placeholder("input_grad")
    cast = graph.call_function(
        torch.ops.aten._to_copy.default,
        args=(fsdp_grad,),
        kwargs={"dtype": torch.float32},
    )
    reduce_scatter = graph.call_function(
        torch.ops._c10d_functional.reduce_scatter_tensor.default,
        args=(cast, "sum", 1, _FAKE_PG),
    )
    reduce_scatter_wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(reduce_scatter,),
    )
    all_reduce = graph.call_function(
        torch.ops._c10d_functional.all_reduce.default,
        args=(ddp_grad, "sum", _FAKE_PG),
    )
    all_reduce_wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(all_reduce,),
    )
    graph.output((reduce_scatter_wait, all_reduce_wait, None, input_grad))
    return _make_graph_module(graph)


def _make_backward_graph_with_reduce_grad_layout(
    *,
    reduce_dtype_cast: bool = False,
) -> fx.GraphModule:
    graph = fx.Graph()
    local_grad = graph.placeholder("local_grad")
    local_grad.meta["val"] = torch.empty(3, 2, dtype=torch.bfloat16)

    layout_input = local_grad
    if reduce_dtype_cast:
        layout_input = graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(local_grad,),
            kwargs={"dtype": torch.float32},
        )
        layout_input.meta["val"] = torch.empty(3, 2, dtype=torch.float32)
    layout_dtype = layout_input.meta["val"].dtype

    split = graph.call_function(
        torch.ops.aten.split_with_sizes.default,
        args=(layout_input, [2, 1], 0),
    )
    split.meta["val"] = (
        torch.empty(2, 2, dtype=layout_dtype),
        torch.empty(1, 2, dtype=layout_dtype),
    )
    first = graph.call_function(operator.getitem, args=(split, 0))
    first.meta["val"] = split.meta["val"][0]
    second = graph.call_function(operator.getitem, args=(split, 1))
    second.meta["val"] = split.meta["val"][1]
    padded = graph.call_function(
        torch.ops.aten.constant_pad_nd.default,
        args=(second, (0, 0, 0, 1), 0.0),
    )
    padded.meta["val"] = torch.empty(2, 2, dtype=layout_dtype)
    packed = graph.call_function(
        torch.ops.aten.cat.default,
        args=([first, padded], 0),
    )
    packed.meta["val"] = torch.empty(4, 2, dtype=layout_dtype)
    reduce_scatter = graph.call_function(
        torch.ops._c10d_functional.reduce_scatter_tensor.default,
        args=(packed, "sum", 4, _FAKE_PG),
    )
    reduce_scatter.meta["val"] = torch.empty(1, 2, dtype=layout_dtype)
    reduce_scatter_wait = graph.call_function(
        torch.ops._c10d_functional.wait_tensor.default,
        args=(reduce_scatter,),
    )
    reduce_scatter_wait.meta["val"] = reduce_scatter.meta["val"]

    fsdp_meta = {FSDP_PARAM_FQNS_META: ("weight",)}
    layout_nodes = (
        *((layout_input,) if reduce_dtype_cast else ()),
        split,
        first,
        second,
        padded,
        packed,
        reduce_scatter,
        reduce_scatter_wait,
    )
    for node in layout_nodes:
        node.meta.setdefault("custom", {}).update(fsdp_meta)
    reduce_scatter_wait.meta["custom"][PARAMETER_GRADIENT_FQNS_META] = ("weight",)
    graph.output((reduce_scatter_wait,))
    return _make_graph_module(graph)


def _make_non_fsdp_split_backward_graph() -> fx.GraphModule:
    graph = fx.Graph()
    grad = graph.placeholder("grad")
    split = graph.call_function(
        torch.ops.aten.split_with_sizes.default,
        args=(grad, [2, 3], 0),
    )
    first = graph.call_function(operator.getitem, args=(split, 0))
    graph.output((first,))
    return _make_graph_module(graph)


def _make_backward_graph_without_fsdp() -> fx.GraphModule:
    graph = fx.Graph()
    grad = graph.placeholder("grad")
    out = graph.call_function(torch.ops.aten.neg.default, args=(grad,))
    graph.output((out,))
    return _make_graph_module(graph)


class GraphPPActionBucketingTest(unittest.TestCase):
    def _assert_action_merge(
        self,
        collective: str,
        pass_fn,
        expected_collective_target,
        expected_pre_bucket_target,
    ) -> None:
        gm = _make_unbucketed_action_graph(collective)
        real_inputs = (torch.tensor([1.0, -2.0]), torch.tensor([3.0, 4.0, 5.0]))
        expected = _FakeCollectiveInterpreter(gm).run(*real_inputs)
        input_names = _placeholder_names(gm)
        num_outputs = len(gm.graph.find_nodes(op="output")[0].args[0])

        with (
            patch(
                "torch.distributed.distributed_c10d._resolve_process_group",
                return_value=object(),
            ),
            patch("torch.distributed.get_rank", return_value=0),
        ):
            pass_fn(gm)

        actual = _FakeCollectiveInterpreter(gm).run(*real_inputs)
        _assert_tensor_sequence_equal(self, actual, expected)
        self.assertEqual(_placeholder_names(gm), input_names)
        self.assertEqual(len(gm.graph.find_nodes(op="output")[0].args[0]), num_outputs)
        self.assertEqual(
            sum(node.target == expected_collective_target for node in gm.graph.nodes),
            1,
        )
        self.assertEqual(
            sum(node.target == expected_pre_bucket_target for node in gm.graph.nodes),
            1,
        )

    def test_unshard_action_merges_all_gathers(self) -> None:
        self._assert_action_merge(
            "all_gather",
            merge_all_all_gathers,
            torch.ops._c10d_functional.all_gather_into_tensor_out.default,
            torch.ops.bucketing._pre_bucket_all_gather.default,
        )

    def test_reduce_grad_action_merges_reduce_scatters(self) -> None:
        self._assert_action_merge(
            "reduce_scatter",
            merge_all_reduce_scatters,
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            torch.ops.bucketing._pre_bucket_reduce_scatter.default,
        )

    def test_reduce_grad_action_merges_all_reduces(self) -> None:
        self._assert_action_merge(
            "all_reduce",
            merge_all_all_reduces,
            torch.ops._c10d_functional.all_reduce.default,
            torch.ops.aten.cat.default,
        )

    def test_action_bucketing_keeps_process_groups_separate(self) -> None:
        cases = (
            (
                "all_gather",
                merge_all_all_gathers,
                torch.ops._c10d_functional.all_gather_into_tensor.default,
            ),
            (
                "reduce_scatter",
                merge_all_reduce_scatters,
                torch.ops._c10d_functional.reduce_scatter_tensor.default,
            ),
            (
                "all_reduce",
                merge_all_all_reduces,
                torch.ops._c10d_functional.all_reduce.default,
            ),
        )
        for collective, pass_fn, collective_target in cases:
            with self.subTest(collective=collective):
                gm = _make_unbucketed_action_graph(
                    collective,
                    separate_process_groups=True,
                )
                pass_fn(gm)
                self.assertEqual(
                    sum(node.target == collective_target for node in gm.graph.nodes),
                    2,
                )

    def test_extracted_actions_preserve_per_layer_bucket_scopes(self) -> None:
        scoped_pass = functools.partial(
            joint_transformer_block_bucketing_reordering_pass,
            module_bucket_plans=[
                ["layers.0.part0", "layers.0.part1"],
                ["layers.1.part0", "layers.1.part1"],
            ],
            bucket_mode="custom_ops",
        )
        compile_config = GraphTrainerCompileConfig()

        cases = (
            (
                "all_gather",
                (True, False, False),
                torch.ops.bucketing._pre_bucket_all_gather.default,
            ),
            (
                "reduce_scatter",
                (False, True, False),
                torch.ops.bucketing._pre_bucket_reduce_scatter.default,
            ),
            (
                "all_reduce",
                (False, False, True),
                torch.ops.aten.cat.default,
            ),
        )
        for collective, enabled_types, bucket_target in cases:
            with (
                self.subTest(collective=collective),
                patch(
                    "torch.distributed.distributed_c10d._resolve_process_group",
                    return_value=object(),
                ),
                patch("torch.distributed.get_rank", return_value=0),
            ):
                configured_pass = _configure_fsdp_bucketing_pass(
                    scoped_pass,
                    fsdp_strategy=SIMPLE_FSDP_STRATEGY,
                    bucket_all_gathers=enabled_types[0],
                    bucket_reduce_scatters=enabled_types[1],
                    bucket_all_reduces=enabled_types[2],
                )
                if configured_pass is None:
                    self.fail("Expected a configured FSDP bucketing pass")
                scoped = apply_graph_passes(
                    _make_multilayer_unbucketed_action_graph(collective),
                    (),
                    [configured_pass],
                    compile_config=compile_config,
                )

            self.assertEqual(
                sum(node.target == bucket_target for node in scoped.graph.nodes),
                2,
            )

    def test_reduce_grad_action_sorts_interleaved_reduction_inputs(self) -> None:
        gm = _make_interleaved_reduce_grad_action_graph()
        real_inputs = (torch.tensor([1.0, -2.0]), torch.tensor([3.0, 4.0, 5.0]))
        expected = _FakeCollectiveInterpreter(gm).run(*real_inputs)

        with (
            patch(
                "torch.distributed.distributed_c10d._resolve_process_group",
                return_value=object(),
            ),
            patch("torch.distributed.get_rank", return_value=0),
        ):
            merge_all_reduce_scatters(gm)
            merge_all_all_reduces(gm)

        gm.graph.lint()
        actual = _FakeCollectiveInterpreter(gm).run(*real_inputs)
        _assert_tensor_sequence_equal(self, actual, expected)
        self.assertEqual(
            sum(
                node.target == torch.ops._c10d_functional.reduce_scatter_tensor.default
                for node in gm.graph.nodes
            ),
            1,
        )
        self.assertEqual(
            sum(
                node.target == torch.ops._c10d_functional.all_reduce.default
                for node in gm.graph.nodes
            ),
            1,
        )

    def _assert_joint_bucketing_filter(
        self,
        collective: str,
        *,
        bucket_all_gathers: bool,
        bucket_reduce_scatters: bool,
        bucket_all_reduces: bool,
    ) -> None:
        gm = _make_unbucketed_action_graph(collective)
        real_inputs = (torch.tensor([1.0, -2.0]), torch.tensor([3.0, 4.0, 5.0]))
        expected = _FakeCollectiveInterpreter(gm).run(*real_inputs)
        with (
            patch(
                "torch.distributed.distributed_c10d._resolve_process_group",
                return_value=object(),
            ),
            patch("torch.distributed.get_rank", return_value=0),
        ):
            joint_transformer_block_bucketing_reordering_pass(
                gm,
                module_bucket_plans=[["layers.0.part0", "layers.0.part1"]],
                bucket_mode="custom_ops",
                bucket_all_gathers=bucket_all_gathers,
                bucket_reduce_scatters=bucket_reduce_scatters,
                bucket_all_reduces=bucket_all_reduces,
            )

        actual = _FakeCollectiveInterpreter(gm).run(*real_inputs)
        _assert_tensor_sequence_equal(self, actual, expected)
        enabled = {
            "all_gather": bucket_all_gathers,
            "reduce_scatter": bucket_reduce_scatters,
            "all_reduce": bucket_all_reduces,
        }[collective]
        if collective == "all_gather":
            original_target = torch.ops._c10d_functional.all_gather_into_tensor.default
            merged_target = (
                torch.ops._c10d_functional.all_gather_into_tensor_out.default
            )
            pre_bucket_target = torch.ops.bucketing._pre_bucket_all_gather.default
            self.assertEqual(
                sum(node.target == original_target for node in gm.graph.nodes),
                0 if enabled else 2,
            )
            self.assertEqual(
                sum(node.target == merged_target for node in gm.graph.nodes),
                1 if enabled else 0,
            )
        else:
            merged_target = (
                torch.ops._c10d_functional.reduce_scatter_tensor.default
                if collective == "reduce_scatter"
                else torch.ops._c10d_functional.all_reduce.default
            )
            pre_bucket_target = (
                torch.ops.bucketing._pre_bucket_reduce_scatter.default
                if collective == "reduce_scatter"
                else torch.ops.aten.cat.default
            )
            self.assertEqual(
                sum(node.target == merged_target for node in gm.graph.nodes),
                1 if enabled else 2,
            )
        self.assertEqual(
            sum(node.target == pre_bucket_target for node in gm.graph.nodes),
            1 if enabled else 0,
        )

    def test_joint_bucketing_collective_type_filters(self) -> None:
        for collective in ("all_gather", "reduce_scatter", "all_reduce"):
            for (bucket_all_gathers, bucket_reduce_scatters, bucket_all_reduces,) in (
                (True, False, False),
                (False, True, False),
                (False, False, True),
            ):
                with self.subTest(
                    collective=collective,
                    bucket_all_gathers=bucket_all_gathers,
                    bucket_reduce_scatters=bucket_reduce_scatters,
                    bucket_all_reduces=bucket_all_reduces,
                ):
                    self._assert_joint_bucketing_filter(
                        collective,
                        bucket_all_gathers=bucket_all_gathers,
                        bucket_reduce_scatters=bucket_reduce_scatters,
                        bucket_all_reduces=bucket_all_reduces,
                    )

    def test_deferred_actions_configure_joint_bucketing(self) -> None:
        for extract_unshard, extract_reduce_grad in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(
                extract_unshard=extract_unshard,
                extract_reduce_grad=extract_reduce_grad,
            ):
                passes = [
                    functools.partial(
                        joint_transformer_block_bucketing_reordering_pass,
                        module_bucket_plans=[["layers.0.part0", "layers.0.part1"]],
                        bucket_mode="custom_ops",
                    )
                ]
                original_pass = passes[0]
                if extract_unshard or extract_reduce_grad:
                    bucketing_pass = _find_fsdp_bucketing_pass(
                        passes, joint_transformer_block_bucketing_reordering_pass
                    )
                    self.assertIs(bucketing_pass, original_pass)
                    configured_pass = _configure_fsdp_bucketing_pass(
                        bucketing_pass,
                        fsdp_strategy=SIMPLE_FSDP_STRATEGY,
                        bucket_all_gathers=not extract_unshard,
                        bucket_reduce_scatters=not extract_reduce_grad,
                        bucket_all_reduces=not extract_reduce_grad,
                    )
                    if extract_unshard and extract_reduce_grad:
                        self.assertIsNone(configured_pass)
                    else:
                        assert isinstance(configured_pass, functools.partial)
                        self.assertEqual(
                            configured_pass.keywords["bucket_all_gathers"],
                            not extract_unshard,
                        )
                        self.assertEqual(
                            configured_pass.keywords["bucket_reduce_scatters"],
                            not extract_reduce_grad,
                        )
                        self.assertEqual(
                            configured_pass.keywords["bucket_all_reduces"],
                            not extract_reduce_grad,
                        )
                else:
                    self.assertEqual(passes, [original_pass])


class GraphPPFSDPCollectiveSplitTest(unittest.TestCase):
    def test_communication_free_transport_preserves_resident_dtype_and_snapshot(self):
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp

        from torchtitan.experiments.graph_trainer.passes import canonicalize_graph_pass

        backends = ("simple",)
        if importlib.util.find_spec("flex_shard"):
            from torchtitan.experiments.graph_trainer.flex_shard_passes import (
                get_flex_shard_graph_regions,
            )

            backends = (*backends, "flex")
        for backend in backends:
            for resident_dtype, master_dtype in (
                (torch.bfloat16, torch.float32),
                (torch.float32, torch.bfloat16),
            ):
                for writer in ("none", "copy", "foreach", "mm_out"):
                    with self.subTest(
                        backend=backend, resident_dtype=resident_dtype, writer=writer
                    ):
                        graph = fx.Graph()
                        source, buffer, other = (
                            graph.placeholder(name)
                            for name in ("source", "buffer", "other")
                        )
                        if writer == "mm_out":
                            identity = graph.call_function(
                                torch.ops.aten.eye.default,
                                (2,),
                                {"dtype": resident_dtype},
                            )
                            frontier = graph.call_function(
                                torch.ops.aten.mm.out,
                                (identity, source),
                                {"out": buffer},
                            )
                        else:
                            frontier = graph.call_function(
                                torch.ops.aten.clone.default, (source,)
                            )
                        transported = graph.call_function(
                            torch.ops.aten._to_copy.default,
                            (frontier,),
                            {"dtype": master_dtype},
                        )
                        transported.meta["autograd_backward"] = True
                        if backend == "simple":
                            transported.meta["custom"] = {
                                FSDP_PARAM_FQNS_META: ("weight",)
                            }
                        else:
                            custom = {
                                "fsdp_call_id": 0,
                                "fsdp_param_fqns": ("weight",),
                                "fsdp_mesh_axis_names": ("dp_shard",),
                            }
                            transported.meta["custom"] = custom
                        written = frontier
                        if writer == "foreach":
                            graph.call_function(
                                torch.ops.aten._foreach_copy_.default,
                                ([frontier], [other]),
                            )
                        elif writer != "none":
                            written = graph.call_function(
                                torch.ops.aten.copy_.default,
                                (buffer if writer == "mm_out" else frontier, other),
                            )
                        graph.output((transported, written))
                        if writer == "mm_out":
                            self.assertEqual(len(frontier.users), 1)
                        gm = fx.GraphModule({}, graph)
                        inputs = (
                            torch.tensor([[1.001], [2.003]], dtype=resident_dtype),
                            torch.zeros((2, 1), dtype=resident_dtype),
                            torch.tensor([[-5.01], [-7.02]], dtype=resident_dtype),
                        )
                        FakeTensorProp(gm).propagate(*inputs)
                        canonicalize_graph_pass(gm)
                        expected = gm(*(value.clone() for value in inputs))
                        regions = (
                            get_flex_shard_graph_regions(gm)
                            if backend == "flex"
                            else SIMPLE_FSDP_STRATEGY.graph_regions(
                                gm, num_param_grads=1
                            )
                        )
                        split = extract_fsdp_reduce_grad_graph(
                            gm, num_param_grads=1, regions=regions
                        )
                        self.assertIsNotNone(split.reduce_grad_module)
                        computed = split.compute_module(
                            *(value.clone() for value in inputs)
                        )
                        self.assertEqual(computed[0].dtype, resident_dtype)
                        actual = (*split.reduce_grad_module(computed[0]), computed[1])
                        for value, reference in zip(actual, expected, strict=True):
                            torch.testing.assert_close(value, reference, atol=0, rtol=0)
                        snapshots = [
                            node
                            for node in split.compute_module.graph.nodes
                            if node.target is torch.ops.aten.clone.default
                        ]
                        self.assertEqual(
                            len(snapshots), 1 if writer in ("none", "mm_out") else 2
                        )

    def test_communication_free_transport_rejects_external_output_write(self):
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp

        backends = ("simple",)
        if importlib.util.find_spec("flex_shard"):
            from torchtitan.experiments.graph_trainer.flex_shard_passes import (
                get_flex_shard_graph_regions,
            )

            backends = (*backends, "flex")
        for backend in backends:
            for resident_dtype, master_dtype in (
                (torch.bfloat16, torch.float32),
                (torch.float32, torch.bfloat16),
            ):
                with self.subTest(backend=backend, resident_dtype=resident_dtype):
                    graph = fx.Graph()
                    frontier, other = (
                        graph.placeholder(name) for name in ("frontier", "other")
                    )
                    transported = graph.call_function(
                        torch.ops.aten._to_copy.default,
                        (frontier,),
                        {"dtype": master_dtype},
                    )
                    transported.meta["autograd_backward"] = True
                    if backend == "simple":
                        transported.meta["custom"] = {FSDP_PARAM_FQNS_META: ("weight",)}
                    else:
                        transported.meta["custom"] = {
                            "fsdp_call_id": 0,
                            "fsdp_param_fqns": ("weight",),
                            "fsdp_mesh_axis_names": ("dp_shard",),
                        }
                    written = graph.call_function(
                        torch.ops.aten.copy_.default, (transported, other)
                    )
                    graph.output((transported, written))
                    gm = fx.GraphModule({}, graph)
                    FakeTensorProp(gm).propagate(
                        torch.ones(2, dtype=resident_dtype),
                        torch.full((2,), -5, dtype=master_dtype),
                    )
                    regions = (
                        get_flex_shard_graph_regions(gm)
                        if backend == "flex"
                        else SIMPLE_FSDP_STRATEGY.graph_regions(gm, num_param_grads=1)
                    )
                    with self.assertRaisesRegex(
                        ValueError, "output storage is written outside its region"
                    ):
                        extract_fsdp_reduce_grad_graph(
                            gm, num_param_grads=1, regions=regions
                        )

    @unittest.skipUnless(
        importlib.util.find_spec("flex_shard"), "FlexShard is not installed"
    )
    def test_bucket_collective_does_not_hide_peer_transport_write(self):
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp

        from torchtitan.experiments.graph_trainer.flex_shard_passes import (
            get_flex_shard_graph_regions,
        )

        class CollectiveFakeTensorProp(FakeTensorProp):
            def call_function(self, target, args, kwargs):
                if target is torch.ops._c10d_functional.all_reduce.default:
                    return args[0].clone()
                if target is torch.ops._c10d_functional.wait_tensor.default:
                    return args[0]
                return super().call_function(target, args, kwargs)

        for peer in (False, True):
            for resident_dtype, master_dtype in (
                (torch.bfloat16, torch.float32),
                (torch.float32, torch.bfloat16),
            ):
                with self.subTest(peer=peer, resident_dtype=resident_dtype):
                    graph = fx.Graph()
                    frontier, other = (
                        graph.placeholder(name) for name in ("frontier", "other")
                    )

                    def marked(node, owner, phase):
                        node.meta.update(
                            autograd_backward=True,
                            custom={
                                "fsdp_call_id": 0 if owner == "first.weight" else 1,
                                "fsdp_param_fqns": (owner,),
                                "fsdp_mesh_axis_names": ("dp_shard",),
                            },
                        )
                        return node

                    reduced = marked(
                        graph.call_function(
                            torch.ops._c10d_functional.all_reduce.default,
                            (frontier, "sum", _FAKE_PG),
                        ),
                        "first.weight",
                        "execute",
                    )
                    waited = marked(
                        graph.call_function(
                            torch.ops._c10d_functional.wait_tensor.default, (reduced,)
                        ),
                        "first.weight",
                        "execute",
                    )
                    received = (
                        frontier
                        if peer
                        else marked(
                            graph.call_function(
                                torch.ops.aten.empty_like.default, (frontier,)
                            ),
                            "first.weight",
                            "finish",
                        )
                    )
                    marked(
                        graph.call_function(
                            torch.ops.aten._foreach_copy_.default,
                            ([received], [waited]),
                        ),
                        "first.weight",
                        "finish",
                    )
                    output = marked(
                        graph.call_function(
                            torch.ops.aten._to_copy.default,
                            (received,),
                            {"dtype": master_dtype},
                        ),
                        "first.weight",
                        "finish",
                    )
                    outputs = (output,)
                    if peer:
                        peer_output = marked(
                            graph.call_function(
                                torch.ops.aten._to_copy.default,
                                (frontier,),
                                {"dtype": master_dtype},
                            ),
                            "second.weight",
                            "finish",
                        )
                        written = graph.call_function(
                            torch.ops.aten.copy_.default, (peer_output, other)
                        )
                        outputs = (*outputs, peer_output, written)
                    graph.output(outputs)
                    gm = fx.GraphModule({}, graph)
                    inputs = (
                        torch.tensor([1.001, 2.003], dtype=resident_dtype),
                        torch.tensor([-5.01, -7.02], dtype=master_dtype),
                    )
                    CollectiveFakeTensorProp(gm).propagate(*inputs)
                    regions = get_flex_shard_graph_regions(gm)
                    if peer:
                        input_names = dict(regions.reduce_grad_inputs)
                        self.assertEqual(
                            input_names[output.name], input_names[peer_output.name]
                        )
                        owned = dict(regions.reduce_grad_output_regions)
                        self.assertNotEqual(owned[output.name], owned[peer_output.name])
                        with self.assertRaisesRegex(
                            ValueError, "another gradient region"
                        ):
                            extract_fsdp_reduce_grad_graph(
                                gm, num_param_grads=2, regions=regions
                            )
                    else:
                        split = extract_fsdp_reduce_grad_graph(
                            gm, num_param_grads=1, regions=regions
                        )
                        self.assertIsNotNone(split.reduce_grad_module)
                        computed = _FakeCollectiveInterpreter(split.compute_module).run(
                            *inputs
                        )
                        actual = _FakeCollectiveInterpreter(
                            split.reduce_grad_module
                        ).run(computed[0])
                        expected = _FakeCollectiveInterpreter(gm).run(*inputs)
                        for value, reference in zip(actual, expected, strict=True):
                            torch.testing.assert_close(value, reference, atol=0, rtol=0)

    @unittest.skipUnless(
        importlib.util.find_spec("flex_shard"), "FlexShard is not installed"
    )
    def test_communication_free_bucket_outputs_share_one_snapshot(self):
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp

        from torchtitan.experiments.graph_trainer.flex_shard_passes import (
            get_flex_shard_graph_regions,
        )

        graph = fx.Graph()
        frontier, other = (graph.placeholder(name) for name in ("frontier", "other"))
        outputs = tuple(
            graph.call_function(
                torch.ops.aten._to_copy.default, (frontier,), {"dtype": torch.bfloat16}
            )
            for _ in range(2)
        )
        for output in outputs:
            output.meta.update(
                autograd_backward=True,
                custom={
                    "fsdp_call_id": 0,
                    "fsdp_param_fqns": ("first.weight", "second.weight"),
                    "fsdp_mesh_axis_names": ("dp_shard",),
                },
            )
        written = graph.call_function(torch.ops.aten.copy_.default, (frontier, other))
        graph.output((*outputs, written))
        gm = fx.GraphModule({}, graph)
        inputs = (torch.tensor([1.001, 2.003]), torch.tensor([-5.01, -7.02]))
        FakeTensorProp(gm).propagate(*inputs)
        expected = gm(*(value.clone() for value in inputs))
        split = extract_fsdp_reduce_grad_graph(
            gm, num_param_grads=2, regions=get_flex_shard_graph_regions(gm)
        )
        self.assertIsNotNone(split.reduce_grad_module)
        computed = split.compute_module(*(value.clone() for value in inputs))
        self.assertIs(computed[0], computed[1])
        actual = (*split.reduce_grad_module(computed[0]), computed[2])
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, reference, atol=0, rtol=0)
        self.assertEqual(
            sum(
                node.target is torch.ops.aten.clone.default
                for node in split.compute_module.graph.nodes
            ),
            1,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("flex_shard"), "FlexShard is not installed"
    )
    def test_communication_free_bucket_rejects_external_read_of_finish_write(self):
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp

        from torchtitan.experiments.graph_trainer.flex_shard_passes import (
            get_flex_shard_graph_regions,
        )

        graph = fx.Graph()
        frontier = graph.placeholder("frontier")
        received = graph.call_function(torch.ops.aten.empty_like.default, (frontier,))
        copied = graph.call_function(
            torch.ops.aten._foreach_copy_.default, ([received], [frontier])
        )
        # The copy-in packs; the in-place divide is the deferred transport's write.
        divided = graph.call_function(torch.ops.aten.div_.Scalar, (received, 2))
        transported = graph.call_function(
            torch.ops.aten._to_copy.default, (received,), {"dtype": torch.bfloat16}
        )
        for node in (received, copied, divided, transported):
            node.meta.update(
                autograd_backward=True,
                custom={
                    "fsdp_call_id": 0,
                    "fsdp_param_fqns": ("weight",),
                    "fsdp_mesh_axis_names": ("dp_shard",),
                },
            )
        observed = graph.call_function(torch.ops.aten.sin.default, (received,))
        graph.output((transported, observed))
        gm = fx.GraphModule({}, graph)
        FakeTensorProp(gm).propagate(torch.tensor([1.001, 2.003]))
        with self.assertRaisesRegex(
            ValueError, "writes are observed outside its region"
        ):
            extract_fsdp_reduce_grad_graph(
                gm, num_param_grads=1, regions=get_flex_shard_graph_regions(gm)
            )

    @unittest.skipUnless(
        importlib.util.find_spec("flex_shard"), "FlexShard is not installed"
    )
    def test_bucket_split_preserves_packing_and_reduction_buffer_writes(self) -> None:
        from torchtitan.experiments.graph_trainer.flex_shard_passes import (
            get_flex_shard_graph_regions,
        )

        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty(4)
        packed = graph.call_function(torch.ops.aten.empty_like.default, args=(x,))
        packed.meta["val"] = x.meta["val"]
        packing_view = graph.call_function(
            torch.ops.aten.view.default, args=(packed, [4])
        )
        graph.call_function(torch.ops.aten.copy_.default, args=(packing_view, x))
        execution_start = len(list(graph.nodes))
        received = graph.call_function(
            torch.ops.aten.empty_like.default, args=(packed,)
        )
        reduced = graph.call_function(
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            args=(packed, "sum", 1, _FAKE_PG),
        )
        waited = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, args=(reduced,)
        )
        graph.call_function(torch.ops.aten.copy_.default, args=(received, waited))
        outputs = tuple(
            graph.call_function(
                torch.ops.aten.slice.Tensor, args=(received, 0, start, start + 2)
            )
            for start in (0, 2)
        )
        for output in outputs:
            output.meta["val"] = torch.empty(2)
        for node in list(graph.nodes)[execution_start:]:
            node.meta["autograd_backward"] = True
            node.meta["custom"] = {
                "fsdp_call_id": 0,
                "fsdp_param_fqns": ("first.weight", "second.weight"),
                "fsdp_mesh_axis_names": ("fsdp",),
            }
        outputs = tuple(
            graph.call_function(
                torch.ops.aten._to_copy.default, (output,), {"dtype": torch.float64}
            )
            for output in outputs
        )
        for output in outputs:
            output.meta["val"] = torch.empty(2, dtype=torch.float64)
        graph.output(outputs)
        gm = fx.GraphModule(torch.nn.Module(), graph)
        split = extract_fsdp_reduce_grad_graph(
            gm,
            num_param_grads=2,
            regions=get_flex_shard_graph_regions(gm),
        )
        self.assertIsNotNone(split.reduce_grad_module)
        assert split.reduce_grad_module is not None
        self.assertEqual(split.reduce_grad_input_names, (packed.name,))
        current = torch.tensor([1.0, 2.0, 3.0, 4.0])
        packed_outputs = _FakeCollectiveInterpreter(split.compute_module).run(current)
        self.assertIs(packed_outputs[0], packed_outputs[1])
        actual = _FakeCollectiveInterpreter(split.reduce_grad_module).run(
            packed_outputs[0]
        )
        expected = _FakeCollectiveInterpreter(gm).run(current)
        _assert_tensor_sequence_equal(self, actual, expected)
        for module in (split.compute_module, split.reduce_grad_module):
            self.assertEqual(
                sum(
                    node.target == torch.ops.aten.copy_.default
                    for node in module.graph.nodes
                ),
                1,
            )

    def test_forward_pattern_batch_lookup(self) -> None:
        gm = _make_forward_graph_with_unshard_and_replicated_param()
        deduplicate_fsdp_unshard_chains_pass(gm)
        sharded_param, replicated_param, _ = gm.graph.find_nodes(op="placeholder")

        outputs_by_param = find_fsdp_unshard_outputs_by_param(
            (sharded_param, replicated_param)
        )

        self.assertEqual(len(outputs_by_param[sharded_param]), 1)
        self.assertEqual(outputs_by_param[replicated_param], ())

    def test_forward_pattern_matches_reshard_force_save_pattern(self) -> None:
        gm = _make_forward_graph_with_unshard_and_replicated_param()
        deduplicate_fsdp_unshard_chains_pass(gm)
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]
        save_nodes = find_fsdp_unshard_save_nodes(sharded_param)

        self.assertEqual(len(save_nodes), 1)
        self.assertIs(find_fsdp_unshard_output(sharded_param), save_nodes[0])
        self.assertIs(find_fsdp_unshard_save_node(sharded_param), save_nodes[0])

    def test_forward_split_extracts_unshard_and_replicated_params(self) -> None:
        gm = _make_forward_graph_with_unshard_and_replicated_param()
        deduplicate_fsdp_unshard_chains_pass(gm)

        split = extract_fsdp_unshard_graph(
            gm,
            num_params=2,
            input_names=("sharded_param", "replicated_param", "x"),
            flat_input_indices=(0, 1, 2),
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm,
                param_input_names=tuple(
                    name
                    for name, index in zip(_placeholder_names(gm), (0, 1, 2))
                    if index < 2
                ),
            ),
        )

        self.assertIsNotNone(split.unshard_module)
        if split.unshard_module is None:
            self.fail("Expected forward FSDP split to extract an unshard graph")
        self.assertEqual(
            _placeholder_names(split.unshard_module),
            ("sharded_param", "replicated_param"),
        )
        self.assertEqual(split.unshard_flat_param_indices, (0, 1))
        self.assertEqual(split.num_compute_param_inputs, 2)
        self.assertEqual(split.compute_flat_input_indices, (2,))
        self.assertIn(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            _call_targets(split.unshard_module),
        )
        self.assertIn(torch.ops.aten.cat.default, _call_targets(split.unshard_module))
        self.assertNotIn(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            _call_targets(split.compute_module),
        )

    def test_forward_split_extracts_dense_and_expert_fsdp_unshards(self) -> None:
        gm = _make_forward_graph_with_dense_and_expert_unshards()
        split = extract_fsdp_unshard_graph(
            gm,
            num_params=3,
            input_names=("dense_param_0", "dense_param_1", "expert_param"),
            flat_input_indices=(0, 1, 2),
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm,
                param_input_names=tuple(
                    name
                    for name, index in zip(_placeholder_names(gm), (0, 1, 2))
                    if index < 3
                ),
            ),
        )

        self.assertIsNotNone(split.unshard_module)
        if split.unshard_module is None:
            self.fail("Expected FSDP all-gathers to be extracted")
        unshard_all_gathers = split.unshard_module.graph.find_nodes(
            op="call_function",
            target=torch.ops._c10d_functional.all_gather_into_tensor.default,
        )
        compute_all_gathers = split.compute_module.graph.find_nodes(
            op="call_function",
            target=torch.ops._c10d_functional.all_gather_into_tensor.default,
        )
        self.assertEqual(
            {node.args[2] for node in unshard_all_gathers},
            {_FAKE_PG, _FAKE_PG_2},
        )
        self.assertEqual(compute_all_gathers, [])

        with (
            patch(
                "torch.distributed.distributed_c10d._resolve_process_group",
                return_value=object(),
            ),
            patch("torch.distributed.get_rank", return_value=0),
        ):
            merge_all_all_gathers(split.unshard_module)

        self.assertEqual(
            sum(
                node.target
                == torch.ops._c10d_functional.all_gather_into_tensor_out.default
                for node in split.unshard_module.graph.nodes
            ),
            1,
        )
        self.assertEqual(
            sum(
                node.target == torch.ops._c10d_functional.all_gather_into_tensor.default
                for node in split.unshard_module.graph.nodes
            ),
            1,
        )

    def test_forward_split_passes_through_shard_saved_for_backward(self) -> None:
        gm = _make_forward_graph_with_direct_unshard()
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]
        output = gm.graph.find_nodes(op="output")[0]
        (forward_output,) = output.args[0]
        output.args = ((forward_output, sharded_param),)
        gm.graph.lint()
        gm.recompile()
        deduplicate_fsdp_unshard_chains_pass(gm)

        split = extract_fsdp_unshard_graph(
            gm,
            num_params=1,
            input_names=("sharded_param", "x"),
            flat_input_indices=(0, 1),
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm,
                param_input_names=tuple(
                    name
                    for name, index in zip(_placeholder_names(gm), (0, 1))
                    if index < 1
                ),
            ),
        )

        self.assertIsNotNone(split.unshard_module)
        if split.unshard_module is None:
            self.fail("Expected forward FSDP split to extract an unshard graph")
        self.assertEqual(split.num_compute_param_inputs, 2)
        self.assertEqual(len(_placeholder_names(split.compute_module)), 3)
        unshard_output = split.unshard_module.graph.find_nodes(op="output")[0]
        self.assertEqual(len(unshard_output.all_input_nodes), 2)

    def test_unshard_extraction_preserves_joint_backward_parameter_dependency(
        self,
    ) -> None:
        gm = _make_joint_graph_with_fsdp_boundaries()
        deduplicate_fsdp_unshard_chains_pass(gm)

        extraction = extract_fsdp_unshard_graph(
            gm,
            num_params=1,
            input_names=("sharded_param", "x"),
            flat_input_indices=(0, 1),
            mode="split",
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm,
                param_input_names=tuple(
                    name
                    for name, index in zip(_placeholder_names(gm), (0, 1))
                    if index < 1
                ),
            ),
        )

        self.assertIsNotNone(extraction.unshard_module)
        if extraction.unshard_module is None:
            self.fail("Expected joint FSDP graph to extract an unshard graph")
        self.assertEqual(extraction.num_compute_param_inputs, 2)
        self.assertEqual(extraction.compute_flat_input_indices, (1,))

        sharded_param = torch.randn(4)
        x = torch.randn(4)
        expected = _FakeCollectiveInterpreter(gm).run(sharded_param, x)
        parameter_values = _FakeCollectiveInterpreter(extraction.unshard_module).run(
            sharded_param
        )
        actual = _FakeCollectiveInterpreter(extraction.compute_module).run(
            *parameter_values, x
        )
        _assert_tensor_sequence_equal(self, actual, expected)

    def test_joint_unshard_and_reduce_grad_extractions_compose(self) -> None:
        gm = _make_joint_graph_with_fsdp_boundaries()
        deduplicate_fsdp_unshard_chains_pass(gm)

        reduce_grad = extract_fsdp_reduce_grad_graph(
            gm,
            num_param_grads=1,
            param_grad_output_start=1,
            mode="split",
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm, num_param_grads=1, param_grad_output_start=1
            ),
        )
        unshard = extract_fsdp_unshard_graph(
            reduce_grad.compute_module,
            num_params=1,
            input_names=("sharded_param", "x"),
            flat_input_indices=(0, 1),
            mode="split",
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                reduce_grad.compute_module,
                param_input_names=tuple(
                    name
                    for name, index in zip(
                        _placeholder_names(reduce_grad.compute_module), (0, 1)
                    )
                    if index < 1
                ),
            ),
        )

        self.assertIsNotNone(unshard.unshard_module)
        self.assertIsNotNone(reduce_grad.reduce_grad_module)
        if unshard.unshard_module is None or reduce_grad.reduce_grad_module is None:
            self.fail("Expected both FSDP boundaries to be extracted")

        sharded_param = torch.randn(4)
        x = torch.randn(4)
        expected = _FakeCollectiveInterpreter(gm).run(sharded_param, x)
        parameter_values = _FakeCollectiveInterpreter(unshard.unshard_module).run(
            sharded_param
        )
        compute_outputs = _FakeCollectiveInterpreter(unshard.compute_module).run(
            *parameter_values, x
        )
        compute_grads_by_name = dict(
            zip(
                unshard.compute_output_names[1:],
                compute_outputs[1:],
                strict=True,
            )
        )
        reduce_grad_inputs = [
            compute_grads_by_name[name] for name in reduce_grad.reduce_grad_input_names
        ]
        reduced_grads = _FakeCollectiveInterpreter(reduce_grad.reduce_grad_module).run(
            *reduce_grad_inputs
        )
        actual = (compute_outputs[0], *reduced_grads)
        _assert_tensor_sequence_equal(self, actual, expected)

    def test_forward_split_extracts_local_parameter_preparation(self) -> None:
        gm = _make_forward_graph_with_quantized_unshard()
        graph = gm.graph
        param = graph.find_nodes(op="placeholder")[0]
        (all_gather,) = graph.find_nodes(
            op="call_function",
            target=torch.ops._c10d_functional.all_gather_into_tensor.default,
        )
        (wait,) = graph.find_nodes(
            op="call_function", target=torch.ops._c10d_functional.wait_tensor.default
        )
        with graph.inserting_before(all_gather):
            cast = graph.call_function(
                torch.ops.aten._to_copy.default,
                args=(param,),
                kwargs={"dtype": torch.bfloat16},
            )
        cast.meta.update(all_gather.meta)
        wait.replace_all_uses_with(cast)
        graph.erase_node(wait)
        graph.erase_node(all_gather)
        graph.lint()
        gm.recompile()
        deduplicate_fsdp_unshard_chains_pass(gm)

        split = extract_fsdp_unshard_graph(
            gm,
            num_params=1,
            input_names=("sharded_param", "x"),
            flat_input_indices=(0, 1),
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm,
                param_input_names=tuple(
                    name
                    for name, index in zip(_placeholder_names(gm), (0, 1))
                    if index < 1
                ),
            ),
        )
        self.assertIsNotNone(split.unshard_module)
        for target in (
            torch.ops.aten._to_copy.default,
            _quantize_weight_for_graph_test,
        ):
            self.assertIn(target, _call_targets(split.unshard_module))
            self.assertNotIn(target, _call_targets(split.compute_module))

        weight = torch.arange(4, dtype=torch.float32) / 7
        prepared = split.unshard_module(weight)
        for microbatch in range(240):
            x = torch.full((4,), microbatch, dtype=torch.bfloat16)
            expected = gm(weight, x)
            actual = split.compute_module(*prepared, x)
            _assert_tensor_sequence_equal(self, actual, expected)

    def test_forward_split_keeps_quantization_in_unshard_chain(self) -> None:
        gm = _make_forward_graph_with_quantized_unshard()
        deduplicate_fsdp_unshard_chains_pass(gm)
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]
        unshard_outputs = find_fsdp_unshard_save_nodes(sharded_param)

        self.assertEqual(len(unshard_outputs), 1)
        self.assertIs(unshard_outputs[0].target, _quantize_weight_for_graph_test)

        split = extract_fsdp_unshard_graph(
            gm,
            num_params=2,
            input_names=("sharded_param", "x"),
            flat_input_indices=(0, 2),
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm,
                param_input_names=tuple(
                    name
                    for name, index in zip(_placeholder_names(gm), (0, 2))
                    if index < 2
                ),
            ),
        )

        self.assertIsNotNone(split.unshard_module)
        if split.unshard_module is None:
            self.fail("Expected quantized FSDP unshard graph")
        self.assertIn(
            _quantize_weight_for_graph_test,
            _call_targets(split.unshard_module),
        )
        self.assertNotIn(
            _quantize_weight_for_graph_test,
            _call_targets(split.compute_module),
        )
        self.assertIn(operator.getitem, _call_targets(split.compute_module))
        self.assertEqual(split.compute_flat_input_indices, (2,))

    def test_forward_trace_annotation_stops_before_compute(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]

        (unshard_output,) = find_fsdp_unshard_save_nodes(sharded_param)

        self.assertIs(unshard_output.target, torch.ops.aten.clone.default)

    def test_forward_trace_annotation_includes_multi_input_reconstruction(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        graph = gm.graph
        sharded_param, reconstruction_input = graph.find_nodes(op="placeholder")
        (unsharded_param,) = graph.find_nodes(
            op="call_function", target=torch.ops.aten.clone.default
        )
        forward_consumer = next(
            user
            for user in unsharded_param.users
            if not user.meta.get("autograd_backward", False)
        )
        with graph.inserting_before(forward_consumer):
            reconstruction = graph.call_function(
                torch.ops.aten.mul.Tensor,
                args=(unsharded_param, reconstruction_input),
            )
        reconstruction.meta["custom"] = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
        forward_consumer.replace_input_with(unsharded_param, reconstruction)
        graph.lint()
        gm.recompile()

        (unshard_output,) = find_fsdp_unshard_save_nodes(sharded_param)

        self.assertIs(unshard_output, reconstruction)

    def test_forward_trace_annotation_ignores_rematerialized_output(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        deduplicate_fsdp_unshard_chains_pass(gm)
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]
        (unshard_output,) = find_fsdp_unshard_save_nodes(sharded_param)
        unshard_output.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE

        selective_activation_remat_pass(gm)

        self.assertEqual(find_fsdp_unshard_save_nodes(sharded_param), (unshard_output,))

    def test_forward_trace_annotation_ignores_unrelated_placeholder(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        deduplicate_fsdp_unshard_chains_pass(gm)
        sharded_param, unrelated = gm.graph.find_nodes(op="placeholder")
        (unshard_output,) = find_fsdp_unshard_save_nodes(sharded_param)
        unrelated.meta.update(unshard_output.meta)

        self.assertEqual(find_fsdp_unshard_save_nodes(sharded_param), (unshard_output,))

    def test_forward_trace_annotation_accepts_mutated_output_buffer(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        deduplicate_fsdp_unshard_chains_pass(gm)
        graph = gm.graph
        sharded_param = graph.find_nodes(op="placeholder")[0]
        (unshard_output,) = find_fsdp_unshard_save_nodes(sharded_param)
        source = unshard_output.args[0]
        with graph.inserting_before(unshard_output):
            buffer = graph.call_function(
                torch.ops.aten.empty.memory_format,
                args=([4],),
            )
            graph.call_function(torch.ops.aten.copy_.default, args=(buffer, source))
        unshard_output.replace_input_with(source, buffer)
        graph.lint()

        self.assertEqual(find_fsdp_unshard_save_nodes(sharded_param), (unshard_output,))

        traced = minimal_fx_tracer(lambda p, x: [p + x, -p])(
            torch.randn(4), torch.randn(4)
        )
        traced.gm = gm
        _, bw_module, meta = partition_joint_graph(traced, num_fwd_outputs=1)
        self.assertIn(sharded_param.name, meta.saved_for_backward_names)
        self.assertIn(unshard_output.name, meta.saved_for_backward_names)
        self.assertNotIn(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            _call_targets(bw_module),
        )

    def test_forward_trace_annotation_rejects_mismatched_parameter(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]
        (wait,) = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops._c10d_functional.wait_tensor.default,
        )
        wait.meta["custom"] = {FSDP_PARAM_FQNS_META: ("other.weight",)}

        with self.assertRaisesRegex(ValueError, "trace metadata does not match"):
            find_fsdp_unshard_save_nodes(sharded_param)

    def test_forward_trace_ignores_unannotated_all_gather(self) -> None:
        gm = _make_forward_graph_with_direct_unshard()
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]
        for node in gm.graph.nodes:
            node.meta.pop("custom", None)

        self.assertEqual(find_fsdp_unshard_save_nodes(sharded_param), ())

    def test_forward_trace_ignores_unannotated_downstream_all_gather(self) -> None:
        graph = fx.Graph()
        param = graph.placeholder("param")
        annotated_view = graph.call_function(
            torch.ops.aten.view.default,
            args=(param, [4]),
        )
        annotated_view.meta["custom"] = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
        compute = graph.call_function(
            torch.ops.aten.relu.default, args=(annotated_view,)
        )
        all_gather = graph.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            args=(compute, 1, _FAKE_PG),
        )
        wait = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default,
            args=(all_gather,),
        )
        graph.output((wait,))
        gm = _make_graph_module(graph)

        self.assertEqual(find_fsdp_unshard_save_nodes(param), ())

    def test_forward_trace_annotation_rejects_lost_consumer_input(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        deduplicate_fsdp_unshard_chains_pass(gm)
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]
        (unshard_output,) = find_fsdp_unshard_save_nodes(sharded_param)
        forward_consumer = next(
            user
            for user in unshard_output.users
            if not user.meta.get("autograd_backward", False)
        )
        unshard_output.meta.clear()
        forward_consumer.args = ()

        with self.assertRaisesRegex(ValueError, "lost input path"):
            find_fsdp_unshard_save_nodes(sharded_param)

    def test_forward_trace_annotation_rejects_lost_boundary(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        deduplicate_fsdp_unshard_chains_pass(gm)
        sharded_param = gm.graph.find_nodes(op="placeholder")[0]
        (unshard_output,) = find_fsdp_unshard_save_nodes(sharded_param)
        unshard_output.meta.clear()
        for consumer in unshard_output.users:
            consumer.meta.clear()

        with self.assertRaisesRegex(ValueError, "lost its annotated unshard output"):
            find_fsdp_unshard_save_nodes(sharded_param)

    def test_forward_trace_annotation_rejects_unrelated_replacement(self) -> None:
        gm = _make_forward_graph_with_annotated_unshard()
        deduplicate_fsdp_unshard_chains_pass(gm)
        sharded_param, unrelated = gm.graph.find_nodes(op="placeholder")
        (unshard_output,) = find_fsdp_unshard_save_nodes(sharded_param)
        unshard_output.meta.clear()
        unshard_output.replace_all_uses_with(unrelated)

        with self.assertRaisesRegex(ValueError, "no longer depends on parameter"):
            find_fsdp_unshard_save_nodes(sharded_param)

    def test_forward_split_finds_bucketed_unshard_from_annotation(self) -> None:
        gm = _make_forward_graph_with_direct_unshard()
        deduplicate_fsdp_unshard_chains_pass(gm)
        graph = gm.graph
        sharded_param = graph.find_nodes(op="placeholder")[0]
        old_all_gather = graph.find_nodes(
            op="call_function",
            target=torch.ops._c10d_functional.all_gather_into_tensor.default,
        )[0]
        old_wait = graph.find_nodes(
            op="call_function",
            target=torch.ops._c10d_functional.wait_tensor.default,
        )[0]

        with graph.inserting_before(old_all_gather):
            bucket = graph.call_function(
                torch.ops.bucketing._pre_bucket_all_gather.default,
                args=([sharded_param], 1, torch.float32, [0], 0),
            )
            shard = graph.call_function(
                torch.ops.aten.slice.Tensor,
                args=(bucket, 0, 0, 4),
            )
            bucket_all_gather = graph.call_function(
                torch.ops._c10d_functional.all_gather_into_tensor_out.default,
                args=(shard, 1, _FAKE_PG),
                kwargs={"out": bucket},
            )
            bucket_wait = graph.call_function(
                torch.ops._c10d_functional.wait_tensor.default,
                args=(bucket_all_gather,),
            )
            replacement = graph.call_function(
                torch.ops.aten.view.default,
                args=(bucket_wait, [4]),
            )
        old_wait.replace_all_uses_with(replacement)
        graph.erase_node(old_wait)
        graph.erase_node(old_all_gather)
        output = graph.find_nodes(op="output")[0]
        output.args = ((*output.args[0], sharded_param, bucket_all_gather),)
        graph.lint()
        gm.recompile()

        self.assertEqual(find_fsdp_unshard_save_nodes(sharded_param), (replacement,))
        split = extract_fsdp_unshard_graph(
            gm,
            num_params=1,
            input_names=("sharded_param", "x"),
            flat_input_indices=(0, 1),
            side_effect_output_names=(bucket_all_gather.name,),
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm,
                param_input_names=tuple(
                    name
                    for name, index in zip(_placeholder_names(gm), (0, 1))
                    if index < 1
                ),
            ),
        )

        self.assertIsNotNone(split.unshard_module)
        if split.unshard_module is None:
            self.fail("Expected bucketed FSDP unshard graph")
        self.assertIn(
            torch.ops._c10d_functional.all_gather_into_tensor_out.default,
            _call_targets(split.unshard_module),
        )
        self.assertNotIn(
            torch.ops._c10d_functional.all_gather_into_tensor_out.default,
            _call_targets(split.compute_module),
        )
        self.assertNotIn(
            bucket_all_gather.name,
            split.compute_output_names,
        )

    def test_forward_split_drops_scratch_effect_without_dropping_real_output(
        self,
    ) -> None:
        for keep_real_copy_output in (False, True):
            with self.subTest(keep_real_copy_output=keep_real_copy_output):
                graph = fx.Graph()
                param = graph.placeholder("param")
                x = graph.placeholder("x")
                scratch = graph.call_function(
                    torch.ops.aten.empty_like.default, args=(param,)
                )
                copied = graph.call_function(
                    torch.ops.aten.copy_.default, args=(scratch, param)
                )
                full = graph.call_function(
                    torch.ops.aten.empty_like.default, args=(param,)
                )
                graph.call_function(
                    torch.ops.aten._foreach_copy_.default, args=([full], [scratch])
                )
                owned_names = frozenset(
                    node.name for node in graph.nodes if node.op == "call_function"
                )
                computed = graph.call_function(
                    torch.ops.aten.add.Tensor, args=(full, x)
                )
                real_outputs = (
                    (computed, copied) if keep_real_copy_output else (computed,)
                )
                output = graph.output((*real_outputs, copied))
                output.meta["desc"] = [
                    *range(len(real_outputs)),
                    "scratch_effect",
                ]
                gm = _make_graph_module(graph)
                split = extract_fsdp_unshard_graph(
                    gm,
                    num_params=1,
                    input_names=(param.name, x.name),
                    flat_input_indices=(0, 1),
                    side_effect_output_names=(copied.name,),
                    regions=FSDPGraphRegions(
                        unshard_node_names=owned_names,
                        unshard_output_names=(copied.name, full.name),
                        reduce_grad_node_names=frozenset(),
                        reduce_grad_inputs=(),
                    ),
                )
                self.assertEqual(
                    copied.name in split.unshard_output_names,
                    keep_real_copy_output,
                )
                self.assertNotIn(param.name, split.compute_input_names)
                self.assertEqual(
                    split.compute_output_names,
                    tuple(node.name for node in real_outputs),
                )
                self.assertEqual(
                    split.compute_module.graph.find_nodes(op="output")[0].meta["desc"],
                    list(range(len(real_outputs))),
                )
                self.assertIsNotNone(split.unshard_module)
                assert split.unshard_module is not None
                values = (torch.randn(4), torch.randn(4))
                unsharded = split.unshard_module(values[0])
                actual = split.compute_module(*unsharded, values[1])
                expected = gm(*values)[: len(real_outputs)]
                _assert_tensor_sequence_equal(self, actual, expected)
                self.assertIn(
                    torch.ops.aten._foreach_copy_.default,
                    _call_targets(split.unshard_module),
                )

    def test_forward_split_no_fsdp_is_noop(self) -> None:
        gm = _make_forward_graph_without_fsdp()
        split = extract_fsdp_unshard_graph(
            gm,
            num_params=1,
            input_names=("param", "x"),
            flat_input_indices=(0, 1),
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm,
                param_input_names=tuple(
                    name
                    for name, index in zip(_placeholder_names(gm), (0, 1))
                    if index < 1
                ),
            ),
        )

        self.assertIsNone(split.unshard_module)
        self.assertIs(split.compute_module, gm)
        self.assertEqual(split.compute_input_names, ("param", "x"))
        self.assertEqual(split.compute_flat_input_indices, (0, 1))

    def test_forward_split_requires_wait_after_all_gather(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected wait_tensor"):
            extract_fsdp_unshard_graph(
                _make_forward_graph_without_wait(),
                num_params=1,
                input_names=("param", "x"),
                flat_input_indices=(0, 1),
                regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                    _make_forward_graph_without_wait(),
                    param_input_names=tuple(
                        name
                        for name, index in zip(
                            _placeholder_names(_make_forward_graph_without_wait()),
                            (0, 1),
                        )
                        if index < 1
                    ),
                ),
            )

    def test_backward_split_extracts_reduce_grad_epilogues(self) -> None:
        split = extract_fsdp_reduce_grad_graph(
            _make_backward_graph_with_reduce_grad_epilogues(),
            num_param_grads=3,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                _make_backward_graph_with_reduce_grad_epilogues(), num_param_grads=3
            ),
        )

        self.assertIsNotNone(split.reduce_grad_module)
        if split.reduce_grad_module is None:
            self.fail("Expected backward FSDP split to extract reduce-grad graph")
        compute_targets = _call_targets(split.compute_module)
        reduce_grad_targets = _call_targets(split.reduce_grad_module)
        self.assertIn(torch.ops.aten._to_copy.default, compute_targets)
        self.assertNotIn(
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            compute_targets,
        )
        self.assertNotIn(
            torch.ops._c10d_functional.all_reduce.default,
            compute_targets,
        )
        self.assertNotIn(torch.ops.aten._to_copy.default, reduce_grad_targets)
        self.assertIn(
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            reduce_grad_targets,
        )
        self.assertIn(
            torch.ops._c10d_functional.all_reduce.default,
            reduce_grad_targets,
        )
        self.assertEqual(
            split.reduce_grad_input_names,
            split.compute_output_names[:2],
        )
        self.assertEqual(len(split.compute_output_names), 4)
        self.assertEqual(split.compute_output_names[-1], "input_grad")

    def test_backward_split_extracts_annotated_reduce_grad_layout(self) -> None:
        split = extract_fsdp_reduce_grad_graph(
            _make_backward_graph_with_reduce_grad_layout(),
            num_param_grads=1,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                _make_backward_graph_with_reduce_grad_layout(), num_param_grads=1
            ),
        )

        self.assertIsNotNone(split.reduce_grad_module)
        if split.reduce_grad_module is None:
            self.fail("Expected annotated FSDP reduce-grad layout extraction")
        compute_targets = _call_targets(split.compute_module)
        reduce_grad_targets = _call_targets(split.reduce_grad_module)
        self.assertNotIn(torch.ops.aten.split_with_sizes.default, compute_targets)
        self.assertNotIn(torch.ops.aten.constant_pad_nd.default, compute_targets)
        self.assertNotIn(torch.ops.aten.cat.default, compute_targets)
        self.assertIn(
            torch.ops.aten.split_with_sizes.default,
            reduce_grad_targets,
        )
        self.assertIn(torch.ops.aten.constant_pad_nd.default, reduce_grad_targets)
        self.assertIn(torch.ops.aten.cat.default, reduce_grad_targets)
        self.assertEqual(split.reduce_grad_input_names, split.compute_output_names)
        compute_output = split.compute_module.graph.find_nodes(op="output")[0].args[0][
            0
        ]
        self.assertEqual(
            compute_output.meta["custom"][PARAMETER_GRADIENT_FQNS_META],
            ("weight",),
        )

    def test_annotated_reduce_grad_layout_keeps_reduce_dtype_cast(self) -> None:
        split = extract_fsdp_reduce_grad_graph(
            _make_backward_graph_with_reduce_grad_layout(reduce_dtype_cast=True),
            num_param_grads=1,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                _make_backward_graph_with_reduce_grad_layout(reduce_dtype_cast=True),
                num_param_grads=1,
            ),
        )

        self.assertIsNotNone(split.reduce_grad_module)
        if split.reduce_grad_module is None:
            self.fail("Expected annotated FSDP reduce-grad layout extraction")
        self.assertIn(
            torch.ops.aten._to_copy.default,
            _call_targets(split.compute_module),
        )
        self.assertNotIn(
            torch.ops.aten._to_copy.default,
            _call_targets(split.reduce_grad_module),
        )

    def test_backward_split_extracts_expert_fsdp_reduction(self) -> None:
        gm = _make_backward_graph_with_reduce_grad_epilogues()
        reduce_scatter = next(
            node
            for node in gm.graph.nodes
            if node.target is torch.ops._c10d_functional.reduce_scatter_tensor.default
        )
        cast = reduce_scatter.all_input_nodes[0]
        (wait,) = reduce_scatter.users
        for node in (cast, reduce_scatter, wait):
            node.meta["custom"] = {FSDP_MESH_AXIS_NAMES_META: ("edp_shard",)}

        split = extract_fsdp_reduce_grad_graph(
            gm,
            num_param_grads=3,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(gm, num_param_grads=3),
        )

        self.assertIsNotNone(split.reduce_grad_module)
        if split.reduce_grad_module is None:
            self.fail("Expected FSDP reductions to be extracted")
        self.assertNotIn(
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            _call_targets(split.compute_module),
        )
        self.assertIn(
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            _call_targets(split.reduce_grad_module),
        )
        self.assertIn(
            torch.ops._c10d_functional.all_reduce.default,
            _call_targets(split.reduce_grad_module),
        )

    def test_reduce_grad_split_preserves_leading_joint_loss(self) -> None:
        gm = _make_backward_graph_with_reduce_grad_epilogues()
        first_compute = next(
            node for node in gm.graph.nodes if node.op != "placeholder"
        )
        with gm.graph.inserting_before(first_compute):
            loss = gm.graph.placeholder("loss")
            loss_reduction = gm.graph.call_function(
                torch.ops._c10d_functional.all_reduce.default,
                (loss, "sum", _FAKE_PG),
            )
            reduced_loss = gm.graph.call_function(
                torch.ops._c10d_functional.wait_tensor.default,
                (loss_reduction,),
            )
        output = gm.graph.find_nodes(op="output")[0]
        output.args = ((reduced_loss, *output.args[0]),)
        gm.graph.lint()
        gm.recompile()

        split = extract_fsdp_reduce_grad_graph(
            gm,
            num_param_grads=3,
            param_grad_output_start=1,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                gm, num_param_grads=3, param_grad_output_start=1
            ),
        )

        self.assertIsNotNone(split.reduce_grad_module)
        self.assertEqual(split.compute_output_names[0], reduced_loss.name)
        self.assertNotIn(loss_reduction.name, split.reduction_node_names)
        self.assertNotIn(reduced_loss.name, split.reduction_node_names)
        self.assertIn(
            torch.ops._c10d_functional.all_reduce.default,
            _call_targets(split.compute_module),
        )
        self.assertEqual(
            split.reduce_grad_input_names,
            split.compute_output_names[1:3],
        )
        self.assertEqual(split.compute_output_names[-1], "input_grad")

    def test_unbucketed_split_accumulates_before_one_final_bucket(self) -> None:
        gm = _make_unbucketed_action_graph("reduce_scatter")
        split = extract_fsdp_reduce_grad_graph(
            gm,
            num_param_grads=2,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(gm, num_param_grads=2),
        )
        self.assertIsNotNone(split.reduce_grad_module)
        if split.reduce_grad_module is None:
            self.fail("Expected an extracted reduce-grad graph")

        accumulators = insert_graph_gradient_accumulation(
            split.compute_module,
            num_param_grads=2,
            device=torch.device("cpu"),
        )
        torch._foreach_zero_(list(accumulators))
        microbatches = (
            (torch.tensor([1.0, 3.0]), torch.tensor([-1.0, 2.0, 4.0])),
            (torch.tensor([-2.0, 1.0]), torch.tensor([3.0, 0.5, -1.0])),
            (torch.tensor([4.0, -3.0]), torch.tensor([2.0, -2.0, 0.25])),
        )
        for microbatch in microbatches:
            _FakeCollectiveInterpreter(split.compute_module).run(
                *microbatch,
                *accumulators,
            )

        input_names = _placeholder_names(split.reduce_grad_module)
        num_outputs = len(
            split.reduce_grad_module.graph.find_nodes(op="output")[0].args[0]
        )
        merge_all_reduce_scatters(
            split.reduce_grad_module,
        )
        actual = _FakeCollectiveInterpreter(split.reduce_grad_module).run(*accumulators)
        expected = tuple(sum(values) for values in zip(*microbatches, strict=True))
        _assert_tensor_sequence_equal(self, actual, expected)
        self.assertEqual(_placeholder_names(split.reduce_grad_module), input_names)
        self.assertEqual(
            len(split.reduce_grad_module.graph.find_nodes(op="output")[0].args[0]),
            num_outputs,
        )
        self.assertEqual(
            sum(
                node.target == torch.ops.bucketing._pre_bucket_reduce_scatter.default
                for node in split.reduce_grad_module.graph.nodes
            ),
            1,
        )

    def test_unbucketed_hsdp_chain_is_extracted(self) -> None:
        for order in ("reduce_scatter_first", "all_reduce_first"):
            with self.subTest(order=order):
                graph = fx.Graph()
                grad = graph.placeholder("grad")
                value = grad
                targets = (
                    (
                        torch.ops._c10d_functional.reduce_scatter_tensor.default,
                        torch.ops._c10d_functional.all_reduce.default,
                    )
                    if order == "reduce_scatter_first"
                    else (
                        torch.ops._c10d_functional.all_reduce.default,
                        torch.ops._c10d_functional.reduce_scatter_tensor.default,
                    )
                )
                for target in targets:
                    args = (
                        (value, "sum", 1, _FAKE_PG)
                        if target
                        is torch.ops._c10d_functional.reduce_scatter_tensor.default
                        else (value, "sum", _FAKE_PG)
                    )
                    value = graph.call_function(target, args=args)
                    value = graph.call_function(
                        torch.ops._c10d_functional.wait_tensor.default,
                        args=(value,),
                    )
                graph.output((value,))
                split = extract_fsdp_reduce_grad_graph(
                    _make_graph_module(graph),
                    num_param_grads=1,
                    regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                        _make_graph_module(graph), num_param_grads=1
                    ),
                )

                self.assertIsNotNone(split.reduce_grad_module)
                if split.reduce_grad_module is None:
                    self.fail("Expected HSDP reduce-grad graph")
                self.assertEqual(split.reduce_grad_input_names, ("grad",))
                self.assertIn(
                    torch.ops._c10d_functional.reduce_scatter_tensor.default,
                    _call_targets(split.reduce_grad_module),
                )
                self.assertIn(
                    torch.ops._c10d_functional.all_reduce.default,
                    _call_targets(split.reduce_grad_module),
                )

    def test_non_fsdp_split_is_not_a_reduce_grad_candidate(self) -> None:
        gm = _make_non_fsdp_split_backward_graph()
        output = gm.graph.find_nodes(op="output")[0].args[0][0]
        self.assertIsNone(find_fsdp_reduce_grad_input(output))
        split = extract_fsdp_reduce_grad_graph(
            gm,
            num_param_grads=1,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(gm, num_param_grads=1),
        )
        self.assertIs(split.compute_module, gm)
        self.assertIsNone(split.reduce_grad_module)

        # Provenance alone does not make split/view math a gradient transport.
        for node in gm.graph.nodes:
            if node.op == "call_function":
                node.meta["custom"] = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
                node.meta["autograd_backward"] = True
        self.assertIsNone(find_fsdp_reduce_grad_input(output))

    def test_shared_bucket_outputs_are_not_communication_free_transports(self) -> None:
        for finishing_cast in (False, True):
            with self.subTest(finishing_cast=finishing_cast):
                gm = _make_unbucketed_action_graph("reduce_scatter")
                merge_all_reduce_scatters(gm)
                output = gm.graph.find_nodes(op="output")[0]
                if finishing_cast:
                    with gm.graph.inserting_before(output):
                        output.args = (
                            tuple(
                                gm.graph.call_function(
                                    torch.ops.aten._to_copy.default,
                                    (value,),
                                    {"dtype": torch.bfloat16},
                                )
                                for value in output.args[0]
                            ),
                        )
                # Bucketing copies provenance from one gradient onto the bucket.
                for node in gm.graph.nodes:
                    if node.op == "call_function":
                        node.meta["custom"] = {FSDP_PARAM_FQNS_META: ("linear.weight",)}
                        node.meta["autograd_backward"] = True
                gm.graph.lint()
                for value in output.args[0]:
                    self.assertIsNone(find_fsdp_reduce_grad_input(value))
                    if finishing_cast:
                        value.meta["custom"][FSDP_PARAM_FQNS_META] = ("other.weight",)
                        self.assertIs(
                            find_fsdp_reduce_grad_input(value), value.all_input_nodes[0]
                        )

    def test_backward_split_no_fsdp_is_noop_and_validates_grad_count(self) -> None:
        gm = _make_backward_graph_without_fsdp()
        split = extract_fsdp_reduce_grad_graph(
            gm,
            num_param_grads=1,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(gm, num_param_grads=1),
        )

        self.assertIsNone(split.reduce_grad_module)
        self.assertIs(split.compute_module, gm)

        with self.assertRaisesRegex(ValueError, "num_param_grads cannot exceed"):
            extract_fsdp_reduce_grad_graph(
                gm,
                num_param_grads=2,
                regions=SIMPLE_FSDP_STRATEGY.graph_regions(gm, num_param_grads=2),
            )


class GraphPPFSDPCollectiveSplitDsv3Test(_GraphPPDsv3FSDPTest):
    def test_real_dsv3_moe_block_fsdp_split_reconstructs_graphs(self) -> None:
        if torch.cuda.device_count() < 2:
            raise unittest.SkipTest("real FSDP collective trace requires 2 GPUs")

        self._setup()
        fsdp_mesh = get_simple_fsdp_mesh(self.parallelism_context)
        traced_block = _trace_dsv3_moe_block_stage(fsdp_mesh=fsdp_mesh)
        deduplicate_fsdp_unshard_chains_pass(
            traced_block.traced.gm,
            traced_block.traced.example_inputs,
        )

        fw_module, bw_module, meta = partition_joint_graph(
            traced_block.traced,
            num_fwd_outputs=1,
            backward_only_input_indices=(len(traced_block.traced.example_inputs) - 1,),
        )
        unshard_extraction = extract_fsdp_unshard_graph(
            fw_module,
            num_params=traced_block.num_sharded_param_values,
            input_names=meta.fwd_input_names,
            flat_input_indices=meta.fwd_flat_input_indices,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                fw_module,
                param_input_names=tuple(
                    name
                    for name, index in zip(
                        _placeholder_names(fw_module), meta.fwd_flat_input_indices
                    )
                    if index < traced_block.num_sharded_param_values
                ),
            ),
        )
        reduce_grad_extraction = extract_fsdp_reduce_grad_graph(
            bw_module,
            num_param_grads=traced_block.num_param_grad_values,
            regions=SIMPLE_FSDP_STRATEGY.graph_regions(
                bw_module, num_param_grads=traced_block.num_param_grad_values
            ),
        )

        self.assertIsNotNone(unshard_extraction.unshard_module)
        self.assertIsNotNone(reduce_grad_extraction.reduce_grad_module)
        if (
            unshard_extraction.unshard_module is None
            or reduce_grad_extraction.reduce_grad_module is None
        ):
            self.fail("Expected real DSV3 FSDP trace to contain split collectives")
        self.assertNotIn(
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            _call_targets(unshard_extraction.compute_module),
        )
        self.assertNotIn(
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
            _call_targets(reduce_grad_extraction.compute_module),
        )

        fw_args = [
            traced_block.flat_inputs[index] for index in meta.fwd_flat_input_indices
        ]
        fw_outputs = _boxed_run(fw_module, list(fw_args))
        unshard_args = [
            traced_block.flat_inputs[index]
            for index in unshard_extraction.unshard_flat_param_indices
        ]
        unsharded_params = _boxed_run(unshard_extraction.unshard_module, unshard_args)
        compute_args = [
            *unsharded_params,
            *(
                traced_block.flat_inputs[index]
                for index in unshard_extraction.compute_flat_input_indices
            ),
        ]
        split_fw_outputs = _boxed_run(
            unshard_extraction.compute_module,
            list(compute_args),
        )
        _assert_tensor_sequence_equal(self, split_fw_outputs, fw_outputs)

        bw_args = _backward_args_from_partition(
            meta,
            fw_outputs,
            (traced_block.output_grad,),
        )
        bw_outputs = _boxed_run(bw_module, list(bw_args))
        compute_outputs = _boxed_run(
            reduce_grad_extraction.compute_module, list(bw_args)
        )
        grad_values_by_name = dict(
            zip(
                reduce_grad_extraction.compute_output_names[
                    : traced_block.num_param_grad_values
                ],
                compute_outputs[: traced_block.num_param_grad_values],
                strict=True,
            )
        )
        reduce_grad_args = [
            grad_values_by_name[name]
            for name in reduce_grad_extraction.reduce_grad_input_names
        ]
        reduced_grads = _boxed_run(
            reduce_grad_extraction.reduce_grad_module, reduce_grad_args
        )
        split_bw_outputs = (
            *reduced_grads,
            *compute_outputs[traced_block.num_param_grad_values :],
        )
        _assert_tensor_sequence_equal(self, split_bw_outputs, bw_outputs)


def _diamond_graph() -> tuple[fx.Graph, fx.Node]:
    """x feeds sin and cos, which feed the result; one more node is dead."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    left = graph.call_function(torch.ops.aten.sin.default, (x,))
    right = graph.call_function(torch.ops.aten.cos.default, (x,))
    result = graph.call_function(torch.ops.aten.add.Tensor, (left, right))
    graph.call_function(torch.ops.aten.mul.Tensor, (left, 2))
    graph.output((result,))
    return graph, result


class MutationAwareHelpersTest(unittest.TestCase):
    """Without in-place writes, the mutation-aware helpers are the plain ones."""

    def test_closure_is_the_set_of_ancestors(self) -> None:
        graph, result = _diamond_graph()
        ancestors = set(list(graph.nodes)[:4])
        for backward in (False, True):
            self.assertEqual(
                node_closure_with_mutations([None, result], backward=backward),
                ancestors,
            )

    def test_closure_adds_the_writes_of_its_region_before_a_read(self) -> None:
        graph = fx.Graph()
        source = graph.placeholder("source")
        buffer = graph.call_function(torch.ops.aten.empty.memory_format, ([2],))
        alias = graph.call_function(torch.ops.aten.alias.default, (buffer,))
        write = graph.call_function(
            torch.ops.aten._foreach_copy_.default, ([alias], [source])
        )
        result = graph.call_function(torch.ops.aten.sin.default, (alias,))
        later_write = graph.call_function(torch.ops.aten.zero_.default, (buffer,))
        unrelated = graph.call_function(torch.ops.aten.cos.default, (source,))
        graph.output((result, later_write, unrelated))
        with_write = {source, buffer, alias, write, result}
        without_write = {buffer, alias, result}
        self.assertEqual(
            node_closure_with_mutations([result], backward=False), with_write
        )
        self.assertEqual(
            node_closure_with_mutations([result], backward=True), without_write
        )
        write.meta["autograd_backward"] = True
        self.assertEqual(
            node_closure_with_mutations([result], backward=False), without_write
        )
        self.assertEqual(
            node_closure_with_mutations([result], backward=True), with_write
        )

    def test_dead_code_elimination_is_fxs_without_in_place_ops(self) -> None:
        expected, _ = _diamond_graph()
        actual, _ = _diamond_graph()
        expected.eliminate_dead_code()
        eliminate_dead_code_with_region_effects(actual, region_node_names=())
        self.assertEqual(
            [node.name for node in actual.nodes],
            [node.name for node in expected.nodes],
        )

    def test_dead_code_elimination_keeps_only_the_regions_in_place_ops(self) -> None:
        graph = fx.Graph()
        buffer, source = graph.placeholder("buffer"), graph.placeholder("source")
        kept = graph.call_function(torch.ops.aten.copy_.default, (buffer, source))
        dropped = graph.call_function(torch.ops.aten.copy_.default, (buffer, source))
        graph.output((source,))
        eliminate_dead_code_with_region_effects(graph, region_node_names={kept.name})
        self.assertEqual(
            [node.name for node in graph.nodes],
            ["buffer", "source", kept.name, "output"],
        )
        self.assertNotIn(dropped, graph.nodes)


if __name__ == "__main__":
    unittest.main()
