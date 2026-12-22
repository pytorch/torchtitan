# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, cast, Literal
from unittest.mock import Mock, patch

import pytest
import spmd_types as spmd
import torch

dist_moe = pytest.importorskip(
    "dist_moe",
    reason="Dist-MoE integration tests require the optional dist_moe package",
)

import torchtitan.config.transform as transform_api
import torchtitan.config.transform.quantization as quantization_transform
import torchtitan_recipes.models.deepseek_v3 as eager_production_recipes
import torchtitan_recipes.perf_benchmark.pretrain as perf_benchmark_recipes
import torchtitan_recipes.tests.models.deepseek_v3 as eager_test_recipes
from torch.distributed.pipelining import PipelineStageInfo
from torch.distributed.pipelining.schedules import (
    _Action,
    FORWARD,
    FULL_BACKWARD,
    PipelineScheduleMulti,
    ScheduleInterleaved1F1B,
)
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import AdamW
from torchtitan.config.configs import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    apply_transforms,
    LoRATransform,
    TokenDispatcherTransform,
)
from torchtitan.config.transform.dist_moe import DistMoeTransform
from torchtitan.models.base.module import Module
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.activation import ClampedSwiGLU, SiTUGLU
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.config_utils import make_routed_experts_config
from torchtitan.models.common.decoder_sharding import dense_param_placement
from torchtitan.models.common.dist_moe import (
    DistMoeRoutedExperts,
    DistMoeRuntime,
    MXFP8DistMoeRoutedExperts,
)
from torchtitan.models.common.dist_moe.runtime import (
    _DistMoeForwardContext,
    _DistMoePipelineActivationPlan,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.sharding import replicated_param_placement_sparse
from torchtitan.models.common.moe.token_dispatcher import HybridEPTokenDispatcher
from torchtitan.models.common.mtp import MTPLossWrapper
from torchtitan.quantization._fsdp_tensor import _ShardedFSDPTensor
from torchtitan.training_engine import TrainingEngine
from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel


def _parameter_initializers() -> dict[str, Any]:
    return {
        "w1_EFD": torch.nn.init.zeros_,
        "w2_EDF": torch.nn.init.zeros_,
        "w3_EFD": torch.nn.init.zeros_,
    }


def _stock_config(*, dim: int = 32) -> RoutedExperts.Config:
    return make_routed_experts_config(
        dim=dim,
        hidden_dim=64,
        num_experts=4,
        top_k=2,
        param_init=_parameter_initializers(),
        enable_ep=False,
    )


def _lora_dist_moe_config(
    expert_adapter_layout: Literal["per_expert", "shared_outer"] = "per_expert",
) -> DistMoeRoutedExperts.Config:
    stock = _stock_config()
    base_config = cast(
        DistMoeRoutedExperts.Config,
        DistMoeTransform(inplace_wgrad_accum=False).transform(stock),
    )
    return cast(
        DistMoeRoutedExperts.Config,
        LoRATransform(
            rank=8, alpha=16.0, expert_adapter_layout=expert_adapter_layout
        ).transform(base_config),
    )


def _build_lora_dist_moe(
    expert_adapter_layout: Literal["per_expert", "shared_outer"] = "per_expert",
) -> DistMoeRoutedExperts:
    module = _lora_dist_moe_config(expert_adapter_layout).build()
    module.init_states()
    return cast(DistMoeRoutedExperts, module)


def _fill_lora_dist_moe_operands(module: DistMoeRoutedExperts) -> None:
    with torch.no_grad():
        for index, parameter in enumerate(module.parameters(), start=1):
            values = torch.arange(
                1,
                parameter.numel() + 1,
                dtype=parameter.dtype,
                device=parameter.device,
            ).reshape(parameter.shape)
            parameter.copy_(values / (10 * index))


def _lora_dist_moe_weight_references(
    module: DistMoeRoutedExperts,
) -> tuple[torch.Tensor, torch.Tensor]:
    w13_E2FD = module.w13.weight
    w13_lora_a_ELD = module.w13.lora_a.weight
    w13_lora_b_E2FL = module.w13.lora_b.weight
    w2_EDF = module.w2.weight
    w2_lora_a_ELF = module.w2.lora_a.weight
    w2_lora_b_EDL = module.w2.lora_b.weight
    w13_reference_EFD = w13_E2FD.flatten(1, 2) + 2.0 * torch.bmm(
        w13_lora_b_E2FL.flatten(1, 2),
        w13_lora_a_ELD,
    )
    w2_reference_EDF = w2_EDF + 2.0 * torch.bmm(
        w2_lora_b_EDL,
        w2_lora_a_ELF,
    )
    return w13_reference_EFD, w2_reference_EDF


def _runtime() -> DistMoeRuntime:
    runtime = object.__new__(DistMoeRuntime)
    runtime.config = DistMoeRuntime.Config()
    runtime.context = Mock()
    runtime._num_local_input_tokens_per_call = None
    runtime._modules = ()
    runtime._closed = False
    runtime._forward_context_handles = []
    runtime._metadata_inference_cleanup_handle = None
    runtime._set_forward_context = None
    runtime.forward_context = _DistMoeForwardContext(
        runtime.context,
        active_stage_indices=frozenset({0}),
        activation_slot_id_by_stage_and_microbatch={},
        activation_slot_ids_S=torch.arange(1),
        num_moe_layers_in_slot_by_stage={0: 1},
    )
    return runtime


class _CallbackPostprocess(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(config.dim))

    def forward(self, value_TD: torch.Tensor) -> torch.Tensor:
        return value_TD * self.weight


def test_runtime_close_releases_context_and_module_bindings() -> None:
    """Runtime teardown releases the annex context and module references."""
    runtime = _runtime()
    module = Mock()
    module._runtime = runtime
    runtime._modules = (module,)
    handle = Mock()
    runtime._forward_context_handles = [handle]
    cleanup_handle = Mock()
    runtime._metadata_inference_cleanup_handle = cleanup_handle
    runtime._set_forward_context = Mock()
    runtime.close()
    runtime.close()
    runtime.context.close.assert_called_once_with()
    handle.remove.assert_called_once_with()
    cleanup_handle.remove.assert_called_once_with()
    runtime._set_forward_context.assert_called_once_with(None)
    assert module._runtime is None


def test_runtime_selects_pp_activation_slot_from_forward_context() -> None:
    """Pipeline metadata selects the precomputed annex activation slot."""
    runtime = _runtime()
    runtime.forward_context = _DistMoeForwardContext(
        runtime.context,
        active_stage_indices=frozenset({3}),
        activation_slot_id_by_stage_and_microbatch={(3, 7): 2},
        activation_slot_ids_S=torch.arange(3),
        num_moe_layers_in_slot_by_stage={3: 5},
    )

    with runtime.forward_context(PipelineStageInfo(stage_index=3, microbatch_index=7)):
        runtime.context.select_activation_slot.assert_called_once_with(2, 5)
    assert (
        runtime.forward_context.resolve_activation_slot(
            PipelineStageInfo(stage_index=3, microbatch_index=7)
        ).item()
        == 2
    )


def _activation_plan(
    order: list[_Action | None],
    stage_depths: dict[int, int],
    num_microbatches: int,
    *,
    graph_runtime: bool = False,
    **config_kwargs: Any,
) -> _DistMoePipelineActivationPlan:
    """Plan one rank's schedule actions with real expert modules and planner."""
    runtime = _runtime()
    if graph_runtime:
        runtime._set_forward_context = Mock()
    runtime.config = DistMoeRuntime.Config(**config_kwargs)
    parts = [
        torch.nn.Sequential(
            *[
                DistMoeTransform().transform(_stock_config(dim=64)).build()
                for _ in range(depth)
            ]
        )
        for depth in stage_depths.values()
    ]
    runtime._modules = tuple(
        module
        for part in parts
        for module in part.modules()
        if isinstance(module, DistMoeRoutedExperts)
    )
    # Only the fields the liveness analysis reads; no stages or process groups.
    schedule = object.__new__(PipelineScheduleMulti)
    schedule._stages = [SimpleNamespace(stage_index=stage) for stage in stage_depths]
    schedule._n_microbatches = num_microbatches
    schedule.pipeline_order = {0: order}
    return runtime._plan_pp_activation_slots(
        schedule,
        pp_rank=0,
        model_parts=parts,
        max_num_local_input_tokens=128,
        ep_size=1,
        wgrad_dtype=None,
    )


# Stage 0 forward, stage 2 forward and backward, then stage 0 backward.
_NESTED_TWO_STAGE_ORDER = [
    _Action(0, FORWARD, 0),
    _Action(2, FORWARD, 0),
    _Action(2, FULL_BACKWARD, 0),
    _Action(0, FULL_BACKWARD, 0),
]


@pytest.mark.parametrize("capacity_factor", [None, 0.0, 1.0, 1.5])
def test_depth_classes_can_use_more_slots_and_fewer_bytes(capacity_factor):
    """Depth classes win with every capacity policy when they save bytes."""
    # Stage 2's backward releases its state before stage 0's next forward, so
    # the shallow stage peaks at two slots and the deep stage at one.
    order = [
        _Action(0, FORWARD, 0),
        _Action(2, FORWARD, 0),
        _Action(2, FULL_BACKWARD, 0),
        _Action(0, FORWARD, 1),
        _Action(0, FULL_BACKWARD, 0),
        _Action(2, FORWARD, 1),
        _Action(2, FULL_BACKWARD, 1),
        _Action(0, FULL_BACKWARD, 1),
    ]
    plan = _activation_plan(
        order,
        {0: 1, 1: 0, 2: 4},
        2,
        activation_slot_capacity_factor=capacity_factor,
    )
    # Uniform would need 2 slots x 4 layers; the classes need 1 + 1 + 4.
    assert plan.max_live_activation_slots == 3
    assert plan.max_moe_layers_per_activation_slot == (1, 1, 4)
    assert plan.num_moe_layers_in_slot_by_stage == {0: 1, 2: 4}
    assert plan.activation_slot_id_by_stage_and_microbatch == {
        (0, 0): 0,
        (0, 1): 1,
        (2, 0): 2,
        (2, 1): 2,
    }


@pytest.mark.parametrize("same_depth", [False, True])
def test_uniform_layout_wins_exact_byte_ties(same_depth):
    """An exact per-slot byte request makes the extra classes cost the same."""
    plan = _activation_plan(
        _NESTED_TWO_STAGE_ORDER,
        {0: 4 if same_depth else 1, 2: 4},
        1,
        activation_slot_bytes=2**20,
    )
    assert plan.max_live_activation_slots == 2
    assert plan.max_moe_layers_per_activation_slot == 4


def test_forward_context_uses_owner_depth_not_shared_slot_limit():
    """Stages sharing one physical slot select their own owner depth."""
    context = Mock()
    forward = _DistMoeForwardContext(
        context,
        active_stage_indices=frozenset({0, 2}),
        activation_slot_id_by_stage_and_microbatch={(0, 0): 0, (2, 0): 0},
        activation_slot_ids_S=torch.arange(1),
        num_moe_layers_in_slot_by_stage={0: 1, 2: 4},
    )
    for stage in (0, 2):
        with forward(PipelineStageInfo(stage_index=stage, microbatch_index=0)):
            pass
    assert [call.args for call in context.select_activation_slot.call_args_list] == [
        (0, 1),
        (0, 4),
    ]


def test_microbatch_slots_keep_aggregate_owner_depth():
    """A whole-microbatch owner spans every local Dist-MoE stage."""
    plan = _activation_plan(
        _NESTED_TWO_STAGE_ORDER,
        {0: 1, 2: 4},
        1,
        pp_activation_slot_policy="microbatch",
    )
    assert plan.max_live_activation_slots == 1
    assert plan.max_moe_layers_per_activation_slot == 5
    assert plan.num_moe_layers_in_slot_by_stage == {0: 5, 2: 5}


def test_graph_runtime_keeps_uniform_layout():
    """GraphPP traces one slot depth per stage graph, so it stays uniform."""
    plan = _activation_plan(
        _NESTED_TWO_STAGE_ORDER, {0: 1, 2: 4}, 1, graph_runtime=True
    )
    assert plan.max_live_activation_slots == 2
    assert plan.max_moe_layers_per_activation_slot == 4


@pytest.mark.parametrize(
    "pp_degree, pp_rank, expected_slot_limits",
    [
        # PP4/VPP4: stage 0 has one MoE layer, stages 4/8/12 four each.
        (4, 0, (1,) * 8 + (4,) * 12),
        (4, 1, 4),
        (4, 2, 4),
        # Stage 15 (layer 60 + MTP) keeps uniform: 13 x 4 = 52 beats 1 x 2 + 13 x 4 = 54.
        (4, 3, 4),
        (2, 0, (1,) * 4 + (4,) * 14),
        (2, 1, 4),
    ],
)
def test_dsv3_671b_mlperf_pipeline_ranks_choose_activation_layouts(
    pp_degree, pp_rank, expected_slot_limits
):
    """The 16-stage MLPerf DeepSeek-V3 split under its Interleaved1F1B order.

    Stages hold four decoder layers; layers 0-2 are dense and the last stage
    adds the MTP layer. Two microbatches per rank reach the steady-state slot
    counts of the recipes' 240 (PP4) and 120 (PP2) microbatches.
    """
    num_local_stages = 16 // pp_degree
    num_microbatches = 2 * pp_degree
    schedule = object.__new__(ScheduleInterleaved1F1B)
    schedule.pp_group_size = pp_degree
    schedule.n_local_stages = num_local_stages
    schedule._n_microbatches = num_microbatches
    schedule.number_of_rounds = num_microbatches // pp_degree
    schedule.microbatches_per_round = pp_degree
    depth_by_stage = {0: 1, 15: 2} | {stage: 4 for stage in range(1, 15)}
    stage_depths = {
        stage: depth_by_stage[stage] for stage in range(pp_rank, 16, pp_degree)
    }
    plan = _activation_plan(
        schedule._calculate_single_rank_operations(pp_rank),
        stage_depths,
        num_microbatches,
        activation_slot_capacity_factor=1.5,
    )
    assert plan.max_moe_layers_per_activation_slot == expected_slot_limits, (
        f"PP{pp_degree} rank {pp_rank} chose "
        f"{plan.max_moe_layers_per_activation_slot}"
    )
    assert plan.num_moe_layers_in_slot_by_stage == stage_depths


def test_engine_builds_dist_moe_runtime_with_eager_pp_schedule() -> None:
    """Standard forward/backward setup supplies eager PP state to the runtime."""
    runtime = Mock()
    runtime_config = Mock()
    runtime_config.build.return_value = runtime

    engine = object.__new__(TrainingEngine)
    engine.config = SimpleNamespace(
        dist_moe_runtime=runtime_config,
        sdc_replayer=None,
        training=SimpleNamespace(
            accelerator_graph_per_microbatch_group=False,
            disable_accelerator_graphs=True,
            num_tokens_per_microbatch_per_dp_rank=8,
            preprocess_microbatch_groups_lazily=False,
        ),
        parallelism=SimpleNamespace(
            storage_sharding=SimpleNamespace(defer_gradient_reduction=False),
        ),
    )
    engine.model_parts = [Mock()]
    engine.parallelism_context = SimpleNamespace(pp_enabled=True)
    runtime_schedule = SimpleNamespace()
    engine.pp_schedule = runtime_schedule
    engine.device = torch.device("cuda")
    engine._dist_moe_runtime = None
    engine._forward_backward_body = Mock()

    engine._initialize_forward_backward()

    runtime_config.build.assert_called_once()
    assert engine._dist_moe_runtime is runtime
    assert runtime_config.build.call_args.kwargs["pp_schedule"] is runtime_schedule
    assert (
        runtime_config.build.call_args.kwargs["parallelism_context"]
        is engine.parallelism_context
    )
    assert "wgrad_dtype" not in runtime_config.build.call_args.kwargs
    assert (
        "register_post_metadata_inference_cleanup"
        not in runtime_config.build.call_args.kwargs
    )
    assert "set_forward_context" not in runtime_config.build.call_args.kwargs


def test_transform_rejects_specialized_routed_experts() -> None:
    """Dist-MoE refuses an already-specialized routed-expert implementation."""

    @dataclass(kw_only=True, slots=True)
    class SpecializedConfig(RoutedExperts.Config):
        extra_policy: bool = True

    stock = _stock_config()
    specialized = SpecializedConfig(
        w13=stock.w13,
        w2=stock.w2,
        activation_fn=stock.activation_fn,
        token_dispatcher=stock.token_dispatcher,
    )

    with pytest.raises(TypeError, match="unmodified RoutedExperts.Config"):
        DistMoeTransform().transform(specialized)


def test_bf16_transform_preserves_parameter_layout() -> None:
    """BF16 replacement preserves standard W13/W2 checkpoint keys and values."""
    stock = _stock_config().build()
    with torch.no_grad():
        for value, parameter in enumerate(stock.parameters(), start=1):
            parameter.fill_(value)

    transformed = DistMoeTransform().transform(_stock_config())
    assert isinstance(transformed, DistMoeRoutedExperts.Config)
    module = transformed.build()
    module.load_state_dict(stock.state_dict())

    assert list(dict(module.named_parameters())) == ["w13.weight", "w2.weight"]
    assert not hasattr(module, "token_dispatcher")
    assert not hasattr(module, "activation_fn")
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, stock.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize("expert_precision", ["bf16", "mxfp8"])
def test_transform_propagates_clamped_swiglu_to_annex_config(
    expert_precision: Literal["bf16", "mxfp8"],
) -> None:
    """The source expert activation reaches the shared annex context."""
    source = replace(
        _stock_config(dim=64),
        activation_fn=ClampedSwiGLU.Config(
            alpha=1.75,
            limit=8.0,
        ),
    )
    transformed = DistMoeTransform(expert_precision=expert_precision).transform(source)
    module = cast(DistMoeRoutedExperts, transformed.build())
    runtime = _runtime()

    context_config = runtime._resolve_context_config(
        module,
        max_num_local_input_tokens=128,
        max_live_activation_slots=1,
        max_moe_layers_per_activation_slot=1,
    )

    assert context_config.activation == "swiglu_clamped"
    assert context_config.swiglu_alpha == 1.75
    assert context_config.swiglu_limit == 8.0
    assert isinstance(source.activation_fn, ClampedSwiGLU.Config)


def test_transform_propagates_plain_swiglu_to_annex_config() -> None:
    """The stock source activation retains plain SwiGLU semantics."""
    transformed = DistMoeTransform().transform(_stock_config(dim=64))
    module = cast(DistMoeRoutedExperts, transformed.build())
    context_config = _runtime()._resolve_context_config(
        module,
        max_num_local_input_tokens=128,
        max_live_activation_slots=1,
        max_moe_layers_per_activation_slot=1,
    )

    assert context_config.activation == "swiglu"


@pytest.mark.parametrize("expert_precision", ["bf16", "mxfp8"])
def test_transform_preserves_situglu_configuration(
    expert_precision: Literal["bf16", "mxfp8"],
) -> None:
    """Both expert paths translate model bounds to the public SiTU-GLU API."""
    # Not the annex defaults (4.0, 25.0), so a dropped bound fails.
    gate_beta, up_beta = 3.5, 20.0
    stock = _stock_config(dim=64)
    stock.activation_fn = SiTUGLU.Config(beta=gate_beta, linear_beta=up_beta)

    transformed = DistMoeTransform(expert_precision=expert_precision).transform(stock)
    assert isinstance(transformed, DistMoeRoutedExperts.Config)
    assert transformed.activation == "situ_glu"
    assert transformed.situ_glu_gate_beta == gate_beta
    assert transformed.situ_glu_up_beta == up_beta

    module = cast(DistMoeRoutedExperts, transformed.build())
    context_config = _runtime()._resolve_context_config(
        module,
        max_num_local_input_tokens=128,
        max_live_activation_slots=1,
        max_moe_layers_per_activation_slot=2,
    )
    assert context_config.activation == "situ_glu"
    assert context_config.situ_glu_gate_beta == gate_beta
    assert context_config.situ_glu_up_beta == up_beta
    assert (context_config.block_scaled is not None) == (expert_precision == "mxfp8")


def test_transform_rejects_unbounded_situglu_up_projection() -> None:
    """The annex SiTU-GLU contract requires both clipping bounds."""
    stock = _stock_config()
    stock.activation_fn = SiTUGLU.Config(beta=4.0, linear_beta=None)

    with pytest.raises(ValueError, match="requires linear_beta"):
        DistMoeTransform().transform(stock)


@pytest.mark.parametrize("targets", [("w13",), ("w2",), ("w13", "w2")])
def test_lora_dist_moe_loads_grouped_lora_state_with_identical_initialization(
    targets,
) -> None:
    """Backend transforms preserve selective checkpoint keys and initialization."""
    grouped_config = LoRATransform(
        rank=8,
        alpha=16.0,
        target_modules=list(targets),
    ).transform(_stock_config())
    grouped_module = grouped_config.build()
    dist_moe_config = transform_api.transform_model_config_(
        _stock_config(),
        [
            LoRATransform(
                rank=8,
                alpha=16.0,
                target_modules=list(targets),
            ),
            DistMoeTransform(inplace_wgrad_accum=False),
        ],
    )
    dist_moe_module = dist_moe_config.build()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        grouped_module.init_states()
        torch.manual_seed(1234)
        dist_moe_module.init_states()

    grouped_state = grouped_module.state_dict()
    dist_moe_state = dist_moe_module.state_dict()
    assert list(dist_moe_state) == list(grouped_state)
    for name in grouped_state:
        torch.testing.assert_close(
            dist_moe_state[name],
            grouped_state[name],
            rtol=0,
            atol=0,
        )

    dist_moe_module.load_state_dict(grouped_state, strict=True)
    assert {
        name
        for name, parameter in dist_moe_module.named_parameters()
        if parameter.requires_grad
    } == {
        f"{projection}.{adapter}.weight"
        for projection in targets
        for adapter in ("lora_a", "lora_b")
    }
    w13_EFD, w2_EDF = dist_moe_module._weight_operands()
    torch.testing.assert_close(
        w13_EFD,
        dist_moe_module.w13.weight.flatten(1, 2),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        w2_EDF,
        dist_moe_module.w2.weight,
        rtol=0,
        atol=0,
    )


def test_lora_dist_moe_weight_operands_match_independent_references() -> None:
    """W13 and W2 operands include their expert-specific low-rank updates."""
    module = _build_lora_dist_moe()
    _fill_lora_dist_moe_operands(module)

    actual_w13_EFD, actual_w2_EDF = module._weight_operands()
    expected_w13_EFD, expected_w2_EDF = _lora_dist_moe_weight_references(module)

    assert actual_w13_EFD.shape == (4, 128, 32)
    assert actual_w2_EDF.shape == (4, 32, 64)
    torch.testing.assert_close(actual_w13_EFD, expected_w13_EFD)
    torch.testing.assert_close(actual_w2_EDF, expected_w2_EDF)


def test_shared_outer_lora_dist_moe_weight_operands_broadcast_the_shared_factor() -> None:
    """W13 shares A and W2 shares B; the materialized operands expand them over the experts."""
    module = _build_lora_dist_moe("shared_outer")
    _fill_lora_dist_moe_operands(module)
    assert module.w13.lora_a.weight.shape == (8, 32)
    assert module.w13.lora_b.weight.shape == (4, 2, 64, 8)
    assert module.w2.lora_a.weight.shape == (4, 8, 64)
    assert module.w2.lora_b.weight.shape == (32, 8)

    actual_w13_EFD, actual_w2_EDF = module._weight_operands()
    expected_w13_EFD = module.w13.weight.flatten(1, 2) + 2.0 * torch.einsum(
        "efl,li->efi", module.w13.lora_b.weight.flatten(1, 2), module.w13.lora_a.weight
    )
    expected_w2_EDF = module.w2.weight + 2.0 * torch.einsum(
        "dl,elf->edf", module.w2.lora_b.weight, module.w2.lora_a.weight
    )
    torch.testing.assert_close(actual_w13_EFD, expected_w13_EFD)
    torch.testing.assert_close(actual_w2_EDF, expected_w2_EDF)


def test_lora_dist_moe_weight_operands_backpropagate_only_to_adapters() -> None:
    """Every adapter gets a finite nonzero gradient equal to torch.baddbmm's."""
    module = _build_lora_dist_moe()
    with torch.no_grad():
        module.w13.lora_a.weight.fill_(0.25)
        module.w13.lora_b.weight.fill_(0.5)
        module.w2.lora_a.weight.fill_(0.75)
        module.w2.lora_b.weight.fill_(1.0)

    w13_EFD, w2_EDF = module._weight_operands()
    w13_gradient_EFD = torch.linspace(
        0.1,
        1.0,
        w13_EFD.numel(),
        dtype=w13_EFD.dtype,
    ).reshape_as(w13_EFD)
    w2_gradient_EDF = torch.linspace(
        1.1,
        2.0,
        w2_EDF.numel(),
        dtype=w2_EDF.dtype,
    ).reshape_as(w2_EDF)
    adapter_names = (
        "w13.lora_a.weight",
        "w13.lora_b.weight",
        "w2.lora_a.weight",
        "w2.lora_b.weight",
    )
    adapters = [module.get_parameter(name) for name in adapter_names]
    w13, w2 = module.w13, module.w2
    expected_w13_EFD = torch.baddbmm(
        w13.weight.flatten(1, 2),
        w13.lora_b.weight.flatten(1, -2),
        w13.lora_a.weight,
        alpha=w13._lora_scaling,
    )
    expected_w2_EDF = torch.baddbmm(
        w2.weight, w2.lora_b.weight, w2.lora_a.weight, alpha=w2._lora_scaling
    )
    expected_gradients = torch.autograd.grad(
        (expected_w13_EFD, expected_w2_EDF),
        adapters,
        (w13_gradient_EFD, w2_gradient_EDF),
    )
    torch.autograd.backward(
        (w13_EFD, w2_EDF),
        (w13_gradient_EFD, w2_gradient_EDF),
    )

    assert module.w13.weight.grad is None
    assert module.w2.weight.grad is None
    for name, adapter, expected in zip(
        adapter_names, adapters, expected_gradients, strict=True
    ):
        gradient = adapter.grad
        assert gradient is not None, name
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) == gradient.numel()
        torch.testing.assert_close(gradient, expected)


def test_dist_moe_lora_rejects_inplace_wgrad() -> None:
    """Transient effective weights require functional Dist-MoE WGRAD."""
    with pytest.raises(ValueError, match="inplace_wgrad_accum"):
        transform_api.transform_model_config_(
            _stock_config(),
            [
                LoRATransform(target_modules=["w13"]),
                DistMoeTransform(inplace_wgrad_accum=True),
            ],
        )


def test_dist_moe_lora_rejects_mxfp8_before_build() -> None:
    """Prepared MXFP8 operands are rejected at config transformation time."""
    with pytest.raises(ValueError, match="MXFP8DistMoeRoutedExperts"):
        transform_api.transform_model_config_(
            _stock_config(),
            [
                DistMoeTransform(expert_precision="mxfp8"),
                LoRATransform(target_modules=["w13"]),
            ],
        )


@pytest.mark.parametrize(
    ("expert_transform", "expected_owner"),
    [
        (DistMoeTransform(), DistMoeRoutedExperts),
        (
            DistMoeTransform(expert_precision="mxfp8"),
            MXFP8DistMoeRoutedExperts,
        ),
    ],
)
def test_dist_moe_lora_dense_target_remains_legal_with_non_target_experts(
    expert_transform,
    expected_owner,
) -> None:
    """Dense-only LoRA leaves either Dist-MoE backend unadapted and frozen."""
    transformed = transform_api.transform_model_config_(
        deepseek_v3_debugmodel().model,
        [
            expert_transform,
            LoRATransform(
                rank=8,
                alpha=16.0,
                target_modules=["wo"],
            ),
        ],
    )

    routed_configs = list(transformed.traverse(DistMoeRoutedExperts.Config))
    assert len(routed_configs) == 5
    assert all(config._owner is expected_owner for _, config, _, _ in routed_configs)
    dense_targets = [
        config
        for fqn, config, _parent, _attr in transformed.traverse(Linear.Config)
        if fqn.endswith(".wo")
    ]
    assert len(dense_targets) == 6
    assert all(hasattr(config, "rank") for config in dense_targets)


def test_runtime_passes_per_slot_capacity_to_annex() -> None:
    """Runtime preserves the annex's per-slot activation-capacity contract."""
    transformed = DistMoeTransform(
        bf16_grouped_gemm_preset="1cta1mma_bm64_bn128",
    ).transform(_stock_config(dim=64))
    module = cast(DistMoeRoutedExperts, transformed.build())
    runtime = _runtime()
    runtime.config = DistMoeRuntime.Config(
        scratch_capacity_factor=2.0,
        activation_slot_bytes=2048,
        activation_slot_capacity_factor=None,
        vmm_capacity_factor=4.0,
    )

    context_config = runtime._resolve_context_config(
        module,
        max_num_local_input_tokens=128,
        max_live_activation_slots=2,
        max_moe_layers_per_activation_slot=3,
    )

    assert context_config.max_num_local_input_tokens == 128
    assert context_config.max_moe_layers_per_activation_slot == 3
    assert context_config.device_scratch_capacity_factor == 2.0
    assert context_config.activation_slot_bytes == 2048
    assert context_config.activation_slot_capacity_factor is None
    assert context_config.num_activation_slots == 2
    assert context_config.vmm is not None
    assert context_config.vmm.total_scratch_capacity_factor == 4.0
    assert context_config.vmm.prefetch
    assert context_config.bf16_grouped_gemm_preset == "1cta1mma_bm64_bn128"
    assert context_config.wgrad_dtype is None

    runtime.config = DistMoeRuntime.Config(
        scratch_capacity_factor=2.0,
        activation_slot_capacity_factor=1.5,
        vmm_capacity_factor=4.0,
    )
    factor_config = runtime._resolve_context_config(
        module,
        max_num_local_input_tokens=128,
        max_live_activation_slots=2,
        max_moe_layers_per_activation_slot=3,
    )
    assert factor_config.activation_slot_bytes is None
    assert factor_config.activation_slot_capacity_factor == 1.5
    assert factor_config.num_activation_slots == 2
    assert factor_config.wgrad_dtype is None
    assert not factor_config.inference


def test_runtime_passes_inference_to_annex() -> None:
    """An inference runtime plans a scratch-only annex context."""
    module = cast(
        DistMoeRoutedExperts,
        DistMoeTransform().transform(_stock_config(dim=64)).build(),
    )
    runtime = _runtime()
    runtime.config = DistMoeRuntime.Config(scratch_capacity_factor=4.0, inference=True)

    context_config = runtime._resolve_context_config(
        module,
        max_num_local_input_tokens=128,
        max_live_activation_slots=1,
        max_moe_layers_per_activation_slot=3,
    )

    assert context_config.inference
    assert context_config.device_scratch_capacity_factor == 4.0


def test_mxfp8_transform_is_independent_and_uses_prepared_weights() -> None:
    """MXFP8 transforms stock experts directly and installs prepared weights."""
    transformed = DistMoeTransform(expert_precision="mxfp8").transform(_stock_config())
    assert isinstance(transformed, MXFP8DistMoeRoutedExperts.Config)

    module = transformed.build()
    assert isinstance(module, MXFP8DistMoeRoutedExperts)
    assert isinstance(module.w13.weight, _ShardedFSDPTensor)
    assert isinstance(module.w2.weight, _ShardedFSDPTensor)
    assert list(module.state_dict()) == ["w13.weight", "w2.weight"]


def test_mxfp8_mega_fused_inference_builds_inference_weights() -> None:
    """The transform flag builds both MXFP8 weight wrappers for inference."""
    module = (
        DistMoeTransform(
            expert_precision="mxfp8",
            block_scaled_config=dist_moe.BlockScaledConfig(pipeline="mega"),
            mxfp8_mega_fused_inference=True,
        )
        .transform(_stock_config())
        .build()
    )

    assert module.mega_fused_inference
    assert module.w13.weight.mega_fused_inference
    assert module.w2.weight.mega_fused_inference


def test_mxfp8_mega_fused_inference_requires_mxfp8_mega() -> None:
    """Mega fused inference needs MXFP8 experts on the Mega pipeline."""
    with pytest.raises(ValueError, match="expert_precision='mxfp8'"):
        DistMoeTransform(mxfp8_mega_fused_inference=True)
    with pytest.raises(
        ValueError,
        match="mxfp8_mega_fused_inference requires block_scaled_config",
    ):
        DistMoeTransform(expert_precision="mxfp8", mxfp8_mega_fused_inference=True)


@pytest.mark.parametrize(
    "other_transform",
    [
        TokenDispatcherTransform(
            dispatcher=HybridEPTokenDispatcher, num_max_tokens_per_rank=128
        ),
    ],
)
def test_dist_moe_transform_rejects_incompatible_transforms(
    other_transform,
) -> None:
    """Dist-MoE rejects a token-dispatch transform whose execution it replaces."""
    config = deepseek_v3_debugmodel()
    with pytest.raises(ValueError, match="cannot be combined"):
        apply_transforms(
            config,
            [DistMoeTransform(), other_transform],
        )


def test_forward_passes_postprocess_module_and_wgrad_policy() -> None:
    """Forward passes the postprocess module itself and annex-owned WGRAD policy."""
    stock = _stock_config()
    stock.output_postprocess = _CallbackPostprocess.Config(dim=32)
    transformed = DistMoeTransform().transform(stock)
    module = cast(DistMoeRoutedExperts, transformed.build())
    module._runtime = _runtime()
    module._runtime.context = cast(Any, object())

    with (
        patch(
            "torchtitan.models.common.dist_moe.routed_experts.dist_moe.routed_experts",
            return_value=torch.empty(2, 32),
        ) as execute,
        patch(
            "torchtitan.models.common.dist_moe.routed_experts.remat.region",
            side_effect=lambda fn, *_args, **_kwargs: fn,
        ) as remat_region,
        patch(
            "torchtitan.models.common.dist_moe.routed_experts.remat.recompute_needs_tensor"
        ) as recompute_needs_tensor,
    ):
        out_TD = module(
            torch.empty(2, 32),
            torch.empty(2, 2),
            torch.empty(2, 2, dtype=torch.int64),
            torch.empty(4, dtype=torch.int64),
        )

    options = execute.call_args.kwargs["options"]
    assert options.experts_output_postprocess is module.output_postprocess
    assert options.inplace_wgrad_accum
    assert options.wgrad_parameter_owners is None
    assert "output_postprocess.weight" in module.state_dict()
    assert remat_region.call_args.kwargs == {"recompute": False}
    recompute_needs_tensor.assert_called_once_with(out_TD)


def test_transform_places_postprocess_on_dense_mesh() -> None:
    """The token-owner postprocess moves from the expert mesh to the dense mesh."""
    stock = _stock_config()
    stock.output_postprocess = _CallbackPostprocess.Config(
        dim=32,
        sharding_config=ShardingConfig(
            state_shardings={"weight": replicated_param_placement_sparse()}
        ),
    )
    transformed = cast(DistMoeRoutedExperts.Config, DistMoeTransform().transform(stock))

    assert transformed.output_postprocess is not None
    sharding_config = transformed.output_postprocess.sharding_config
    assert sharding_config is not None
    assert sharding_config.state_shardings == {
        "weight": dense_param_placement(tp=spmd.R)
    }


def _run_forward_with_padding(
    module: DistMoeRoutedExperts,
    *,
    num_tokens: int,
    padding_mask_T: torch.Tensor | None,
) -> tuple[torch.Tensor, Mock]:
    """Run ``forward`` with the annex mocked and return its output and call."""
    num_call_tokens = module._runtime.num_local_input_tokens_for_call(num_tokens)
    with (
        patch(
            "torchtitan.models.common.dist_moe.routed_experts.dist_moe.routed_experts",
            return_value=torch.zeros(num_call_tokens, 32),
        ) as execute,
        patch(
            "torchtitan.models.common.dist_moe.routed_experts.remat.region",
            side_effect=lambda fn, *_args, **_kwargs: fn,
        ),
        patch(
            "torchtitan.models.common.dist_moe.routed_experts.remat.recompute_needs_tensor"
        ),
    ):
        out_TD = module(
            torch.ones(num_tokens, 32),
            torch.full((num_tokens, 2), 0.5),
            torch.arange(num_tokens * 2, dtype=torch.int64).view(num_tokens, 2),
            torch.empty(4, dtype=torch.int64),
            padding_mask_T=padding_mask_T,
        )
    return out_TD, execute


def test_inference_routes_padding_to_minus_one_at_the_call_size() -> None:
    """Masked rows and the per-call pad get expert -1 and score 0."""
    module = cast(
        DistMoeRoutedExperts, DistMoeTransform().transform(_stock_config()).build()
    )
    module._runtime = _runtime()
    module._runtime.config = DistMoeRuntime.Config(inference=True)
    module._runtime.context = cast(Any, SimpleNamespace(max_num_local_input_tokens=512))
    module._runtime.set_num_local_input_tokens_per_call(200)

    out_TD, execute = _run_forward_with_padding(
        module,
        num_tokens=3,
        padding_mask_T=torch.tensor([False, True, False]),
    )

    x_TD, topk_expert_ids_TK, topk_scores_TK = execute.call_args.args[:3]
    assert x_TD.shape == (200, 32)
    assert torch.equal(x_TD[3:], torch.zeros(197, 32))
    assert torch.equal(topk_expert_ids_TK[:3], torch.tensor([[0, 1], [-1, -1], [4, 5]]))
    assert torch.equal(topk_expert_ids_TK[3:], torch.full((197, 2), -1))
    assert torch.equal(
        topk_scores_TK[:3], torch.tensor([[0.5, 0.5], [0.0, 0.0], [0.5, 0.5]])
    )
    assert torch.equal(topk_scores_TK[3:], torch.zeros(197, 2))
    assert out_TD.shape == (3, 32)
    assert not execute.call_args.kwargs["options"].zero_out_padded_callback_inputs


def test_training_drops_masked_routes_without_padding_the_call() -> None:
    """Training masks padded rows to -1 and keeps its microbatch row count."""
    module = cast(
        DistMoeRoutedExperts, DistMoeTransform().transform(_stock_config()).build()
    )
    module._runtime = _runtime()

    out_TD, execute = _run_forward_with_padding(
        module, num_tokens=2, padding_mask_T=torch.tensor([True, False])
    )

    x_TD, topk_expert_ids_TK, topk_scores_TK = execute.call_args.args[:3]
    assert x_TD.shape == (2, 32)
    assert torch.equal(topk_expert_ids_TK, torch.tensor([[-1, -1], [2, 3]]))
    assert torch.equal(topk_scores_TK, torch.tensor([[0.0, 0.0], [0.5, 0.5]]))
    assert out_TD.shape == (2, 32)


def test_callback_postprocess_zeroes_inputs_only_with_minus_one_routes() -> None:
    """A Python callback reads zeroed -1 rows; unpadded calls skip the zeroing."""
    stock = _stock_config()
    stock.output_postprocess = _CallbackPostprocess.Config(dim=32)
    module = cast(DistMoeRoutedExperts, DistMoeTransform().transform(stock).build())
    module._runtime = _runtime()

    _, execute = _run_forward_with_padding(
        module, num_tokens=2, padding_mask_T=torch.tensor([False, True])
    )
    assert execute.call_args.kwargs["options"].zero_out_padded_callback_inputs

    _, execute = _run_forward_with_padding(module, num_tokens=2, padding_mask_T=None)
    assert not execute.call_args.kwargs["options"].zero_out_padded_callback_inputs


def test_per_call_token_count_is_inference_only_and_bounded() -> None:
    """The per-call count starts at the context maximum and stays in range."""
    runtime = _runtime()
    runtime.context = cast(Any, SimpleNamespace(max_num_local_input_tokens=512))
    assert runtime.num_local_input_tokens_for_call(7) == 7
    with pytest.raises(RuntimeError, match="inference"):
        runtime.set_num_local_input_tokens_per_call(2)

    runtime.config = DistMoeRuntime.Config(inference=True)
    assert runtime.num_local_input_tokens_for_call(7) == 512
    runtime.set_num_local_input_tokens_per_call(300)
    assert runtime.num_local_input_tokens_for_call(7) == 300
    for invalid in (0, 513):
        with pytest.raises(ValueError, match="must be in"):
            runtime.set_num_local_input_tokens_per_call(invalid)


def test_batch_invariant_inference_pins_the_bf16_grouped_gemm_schedule() -> None:
    """Batch-invariant inference fixes the expert-GEMM schedule unless one is set."""
    module = cast(
        DistMoeRoutedExperts,
        DistMoeTransform().transform(_stock_config(dim=64)).build(),
    )
    runtime = _runtime()

    def preset(*, inference: bool, batch_invariant: bool) -> str | None:
        runtime.config = DistMoeRuntime.Config(inference=inference)
        with patch(
            "torchtitan.models.common.dist_moe.runtime.is_in_batch_invariant_mode",
            return_value=batch_invariant,
        ):
            return runtime._resolve_context_config(
                module,
                max_num_local_input_tokens=128,
                max_live_activation_slots=1,
                max_moe_layers_per_activation_slot=3,
            ).bf16_grouped_gemm_preset

    assert preset(inference=True, batch_invariant=True) == "2cta2mma_bm512_bn256"
    assert preset(inference=True, batch_invariant=False) is None
    assert preset(inference=False, batch_invariant=True) is None
    module.bf16_grouped_gemm_preset = "1cta1mma_bm128_bn128"
    assert preset(inference=True, batch_invariant=True) == "1cta1mma_bm128_bn128"


def test_small_calls_stay_above_the_tiled_reduction_only_when_batch_invariant() -> None:
    """Batch-invariant mode keeps small calls on the full-size reduction order."""
    runtime = _runtime()
    runtime.config = DistMoeRuntime.Config(inference=True)
    runtime.context = cast(Any, SimpleNamespace(max_num_local_input_tokens=512))
    with patch(
        "torchtitan.models.common.dist_moe.runtime.is_in_batch_invariant_mode",
        return_value=False,
    ):
        runtime.set_num_local_input_tokens_per_call(1)
        assert runtime.num_local_input_tokens_for_call(1) == 1
    with patch(
        "torchtitan.models.common.dist_moe.runtime.is_in_batch_invariant_mode",
        return_value=True,
    ):
        runtime.set_num_local_input_tokens_per_call(1)
        assert runtime.num_local_input_tokens_for_call(1) == 129
        runtime.set_num_local_input_tokens_per_call(300)
        assert runtime.num_local_input_tokens_for_call(1) == 300
        runtime.context = cast(Any, SimpleNamespace(max_num_local_input_tokens=64))
        runtime.set_num_local_input_tokens_per_call(1)
        assert runtime.num_local_input_tokens_for_call(1) == 64


@pytest.mark.parametrize(
    "kwargs,error_type,message",
    [
        ({"scratch_capacity_factor": 0}, ValueError, "must be finite and positive"),
        (
            {
                "activation_slot_bytes": -1,
                "activation_slot_capacity_factor": None,
            },
            ValueError,
            "cannot be negative",
        ),
        (
            {
                "activation_slot_bytes": True,
                "activation_slot_capacity_factor": None,
            },
            TypeError,
            "must be an integer",
        ),
        ({"activation_slot_capacity_factor": -1}, ValueError, "nonnegative"),
        ({"activation_slot_capacity_factor": float("nan")}, ValueError, "finite"),
        (
            {
                "activation_slot_bytes": 1,
                "activation_slot_capacity_factor": 1.0,
            },
            ValueError,
            "mutually exclusive",
        ),
        (
            {"pp_activation_slot_policy": "invalid"},
            ValueError,
            "activation-slot policy",
        ),
        ({"vmm_capacity_factor": 0}, ValueError, "must be finite and positive"),
    ],
)
def test_runtime_config_rejects_invalid_values(kwargs, error_type, message) -> None:
    """Rank-wide runtime configuration rejects invalid memory policies."""
    with pytest.raises(error_type, match=message):
        DistMoeRuntime.Config(**kwargs)


def test_runtime_config_requires_bfloat16_unsharded_parameters() -> None:
    """Dist-MoE rejects FSDP mixed-precision parameter dtypes it cannot consume."""
    config = deepseek_v3_debugmodel()
    config.dist_moe_runtime = DistMoeRuntime.Config()
    config.precision = PrecisionConfig(param_dtype="float32")
    with pytest.raises(ValueError, match="param_dtype='bfloat16'"):
        config.__post_init__()


@pytest.mark.parametrize(
    "factory,num_experts_modules,scratch_capacity_factor,max_documents",
    [
        (eager_test_recipes.deepseek_v3_debugmodel_dist_moe_bf16, 5, 1.0, 512),
        (eager_test_recipes.deepseek_v3_16b_dist_moe_bf16, 26, 4.0, 512),
        (eager_production_recipes.deepseek_v3_671b_dist_moe_bf16, 58, 4.0, 32),
    ],
)
def test_dist_moe_bf16_recipes_use_varlen_and_replace_all_experts(
    factory,
    num_experts_modules,
    scratch_capacity_factor,
    max_documents,
):
    config = factory()
    model_config = config.model
    experts = list(model_config.traverse(DistMoeRoutedExperts.Config))
    runtime = config.dist_moe_runtime

    assert len(experts) == num_experts_modules
    assert all(type(entry[1]) is DistMoeRoutedExperts.Config for entry in experts)
    assert isinstance(runtime, DistMoeRuntime.Config)
    assert runtime.vmm_capacity_factor is None
    assert runtime.scratch_capacity_factor == scratch_capacity_factor
    assert config.precision.reduce_dtype == "bfloat16"
    assert all(expert.inplace_wgrad_accum for _, expert, _, _ in experts)
    assert all(
        isinstance(
            layer.attention.inner_attention.inner_attention, VarlenInnerAttention.Config
        )
        for layer in model_config.layers
    )
    assert config.dataloader.max_num_documents == max_documents


def test_eager_dist_moe_recipe_supports_accelerator_graphs_with_pipeline_parallelism():
    """The eager recipe accepts EP and PP while retaining CUDA graphs."""
    config = eager_test_recipes.deepseek_v3_debugmodel_dist_moe_bf16(
        seq_len=128,
        parallelism=ParallelismConfig(
            expert_parallel_degree=2,
            pipeline_parallel_degree=2,
            pipeline_parallel_schedule="Interleaved1F1B",
        ),
    )
    assert not config.training.disable_accelerator_graphs


@pytest.mark.parametrize(
    "factory,num_experts_modules,scratch_capacity_factor,max_documents,pipeline",
    [
        (
            eager_test_recipes.deepseek_v3_debugmodel_dist_moe_mxfp8,
            5,
            1.0,
            512,
            "staged",
        ),
        (eager_test_recipes.deepseek_v3_16b_dist_moe_mxfp8, 26, 4.0, 512, "staged"),
        # 58 routed decoder layers and the MTP layer.
        (
            eager_production_recipes.deepseek_v3_671b_dist_moe_mxfp8,
            59,
            8.0,
            32,
            "mega",
        ),
    ],
)
def test_dist_moe_mxfp8_recipes_quantize_dense_linears_and_lm_head(
    factory,
    num_experts_modules,
    scratch_capacity_factor,
    max_documents,
    pipeline,
    monkeypatch,
):
    pytest.importorskip("torchao")
    from torchtitan.quantization import MXFP8Linear

    if MXFP8Linear is None:
        pytest.skip("torchao MXFP8Linear is unavailable")
    monkeypatch.setattr(quantization_transform, "has_cuda_capability", lambda *_: True)
    monkeypatch.setattr(
        quantization_transform, "_missing_cutedsl_runtime_packages", list
    )
    config = factory()
    model_config = config.model
    experts = list(model_config.traverse(DistMoeRoutedExperts.Config))
    runtime = config.dist_moe_runtime
    linears = {
        fqn
        for fqn, _linear, _parent, _attr in model_config.traverse(MXFP8Linear.Config)
    }

    assert len(experts) == num_experts_modules
    assert all(
        isinstance(entry[1], MXFP8DistMoeRoutedExperts.Config) for entry in experts
    )
    policies = {
        (expert.block_scaled_config.pipeline, expert.block_scaled_config.fast_math)
        for _, expert, _, _ in experts
    }
    assert policies == {(pipeline, True)}
    assert isinstance(runtime, DistMoeRuntime.Config)
    assert runtime.vmm_capacity_factor is None
    assert runtime.scratch_capacity_factor == scratch_capacity_factor
    assert config.precision.reduce_dtype == "bfloat16"
    assert all(expert.inplace_wgrad_accum for _, expert, _, _ in experts)
    assert "lm_head" in linears
    assert config.dataloader.max_num_documents == max_documents


@pytest.mark.parametrize(
    "factory,dp_degree,num_microbatches,loss_type",
    [
        (
            eager_production_recipes.deepseek_v3_671b_dist_moe_bf16,
            128,
            120,
            CrossEntropyLoss,
        ),
        (
            eager_production_recipes.deepseek_v3_671b_dist_moe_mxfp8,
            64,
            240,
            MTPLossWrapper,
        ),
    ],
)
def test_dist_moe_671b_recipe_topology(
    factory, dp_degree, num_microbatches, loss_type, monkeypatch
) -> None:
    """The verified recipes encode their exact PP/VPP/DP/EP batch contract."""
    monkeypatch.setattr(quantization_transform, "has_cuda_capability", lambda *_: True)
    monkeypatch.setattr(
        quantization_transform, "_missing_cutedsl_runtime_packages", list
    )
    config = factory()

    assert config.parallelism.pipeline_parallel_degree == 4
    assert config.parallelism.pipeline_parallel_layers_per_stage == 4
    assert config.parallelism.data_parallel_shard_degree == dp_degree
    assert config.parallelism.expert_parallel_degree == 64
    assert config.parallelism.num_pp_microbatches == num_microbatches
    assert config.model.max_context_length == 4096
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 4096
    assert config.training.num_tokens_per_train_step % 4096 == 0
    assert config.training.num_tokens_per_train_step // 4096 == 15360
    assert config.precision.dtype == "float32"
    assert config.precision.param_dtype == "bfloat16"
    assert config.precision.reduce_dtype == "bfloat16"
    assert config.activation_remat is None
    assert type(config.loss) is loss_type.Config
    assert config.override.imports == [
        "torchtitan_recipes.overrides.fused_mla.fused_mla",
        "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu",
    ]
    (optimizer_config,) = config.optim.optimizer.optimizers
    assert isinstance(optimizer_config, AdamW.Config)
    assert optimizer_config.moment_dtype == "bfloat16"


def test_dsv3_671b_mlperf_recipes_differ_only_in_parallel_degrees(monkeypatch) -> None:
    """The 256-GPU FSDP, PP4 and PP2 and the 512-GPU PP4 MLPerf recipes share
    every setting except the pipeline degree, the data-parallel degree,
    microbatch count and loader prefetch it sets, and the expert-parallel
    degree (32 at PP4, else 64)."""
    from torchtitan.quantization import MXFP8Linear

    if MXFP8Linear is None:
        pytest.skip("torchao MXFP8Linear is unavailable")
    monkeypatch.setattr(quantization_transform, "has_cuda_capability", lambda *_: True)
    monkeypatch.setattr(
        quantization_transform, "_missing_cutedsl_runtime_packages", list
    )
    configs = {
        (256, 1): perf_benchmark_recipes.deepseek_v3_671b_mlperf_256gpu(),
        (256, 2): perf_benchmark_recipes.deepseek_v3_671b_mlperf_pp2_256gpu(),
        (256, 4): perf_benchmark_recipes.deepseek_v3_671b_mlperf_pp4_256gpu(),
        (512, 4): perf_benchmark_recipes.deepseek_v3_671b_mlperf_pp4_512gpu(),
    }

    def without_addresses(config: object) -> str:
        # Separate builds hold distinct partials and closures with equal values.
        return re.sub(r" at 0x[0-9a-f]+", "", repr(config))

    reference = configs[(256, 4)]
    for (num_gpus, pp_degree), config in configs.items():
        dp_degree = num_gpus // pp_degree
        parallelism = config.parallelism
        assert parallelism.pipeline_parallel_degree == pp_degree, num_gpus
        assert parallelism.data_parallel_shard_degree == dp_degree, num_gpus
        assert parallelism.expert_parallel_degree == (32 if pp_degree == 4 else 64)
        assert parallelism.num_pp_microbatches == 15360 // dp_degree, num_gpus
        assert config.dataloader.num_prefetch_microbatches == 15360 // dp_degree
        # Normalize only the expected differences; every other field must
        # match too.
        config.parallelism = replace(
            parallelism,
            pipeline_parallel_degree=4,
            data_parallel_shard_degree=64,
            expert_parallel_degree=32,
            num_pp_microbatches=240,
        )
        config.dataloader.num_prefetch_microbatches = 240
        assert without_addresses(config) == without_addresses(reference), (
            num_gpus,
            pp_degree,
        )

    with pytest.raises(ValueError, match="num_gpus=500"):
        eager_production_recipes.deepseek_v3_671b_dist_moe_mxfp8_config(
            4096,
            num_gpus=500,
            pp_degree=4,
            expert_parallel_degree=32,
            num_mtp_layers=1,
        )


def test_dsv3_671b_mlperf_pp4_recipe_structure(monkeypatch) -> None:
    """The PP4 MLPerf recipe keeps one decoder layer on the last of 16 stages,
    replaces every routed MoE (the MTP layer's included) with Dist-MoE, saves
    the MTP eh_proj input in MXFP8, and swaps every attention, the MTP layer's
    included, to the dense causal SDPA."""
    from torchtitan.config import apply_overrides
    from torchtitan.distributed.pipeline_parallel import (
        _generate_llm_fqn_per_model_part,
        _get_pipeline_metadata,
    )
    from torchtitan.quantization import MXFP8Linear
    from torchtitan_recipes.overrides.dense_causal_sdpa import DenseCausalBf16SDPA

    if MXFP8Linear is None:
        pytest.skip("torchao MXFP8Linear is unavailable")
    monkeypatch.setattr(quantization_transform, "has_cuda_capability", lambda *_: True)
    monkeypatch.setattr(
        quantization_transform, "_missing_cutedsl_runtime_packages", list
    )
    config = perf_benchmark_recipes.deepseek_v3_671b_mlperf_pp4_256gpu()

    # MTPDecoder.pipeline appends the MTP layer and the embedding replica to
    # the last stage.
    stages = _generate_llm_fqn_per_model_part(
        *_get_pipeline_metadata(SimpleNamespace(pp=4), config.parallelism, config.model)
    )
    assert len(stages) == 16
    assert stages[0] == ["tok_embeddings", *[f"layers.{i}" for i in range(4)]]
    assert stages[-1] == ["layers.60", "norm", "lm_head"]
    # 58 routed decoder layers and the MTP layer.
    experts = list(config.model.traverse(MXFP8DistMoeRoutedExperts.Config))
    assert len(experts) == 59
    eh_proj = config.model.mtp_layers[0].eh_proj
    assert isinstance(eh_proj, MXFP8Linear.Config)
    assert eh_proj.input_activation_format_for_backward == "mxfp8"

    apply_overrides(config.override, config)
    inner_attentions = [
        layer.attention.inner_attention.inner_attention
        for layer in (*config.model.layers, *config.model.mtp_layers)
    ]
    assert all(isinstance(a, DenseCausalBf16SDPA.Config) for a in inner_attentions)
