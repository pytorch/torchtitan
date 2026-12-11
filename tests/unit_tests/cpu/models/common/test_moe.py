# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import call, Mock, patch

import spmd_types as spmd
import torch
import torch.nn as nn
import torch.nn.functional as F
from spmd_types import SpmdType

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import _per_axis_types
from torchtitan.models.common.activation import Sigmoid, SiTUGLU, Softmax, SqrtSoftplus
from torchtitan.models.common.config_utils import (
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
    make_shared_expert_ffn_config,
)
from torchtitan.models.common.decoder_sharding import (
    dense_param_placement,
    token_id_placement,
)
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import (
    ExpertBalanceMetrics,
    MoE,
    register_moe_load_balancing_hook,
    RoundRobinTokenChoiceTopKRouter,
    sharding as moe_sharding,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.kimi_k3.moe import KimiLatentMoE
from torchtitan.models.muse_spark.moe import MuseSparkMoE


class _PassthroughRoutedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.routing_map_TE = None

    def forward(
        self,
        x_TD,
        topk_scores_TK,
        topk_expert_ids_TK,
        routing_map_TE,
        *,
        padding_mask_T=None,
    ):
        self.routing_map_TE = routing_map_TE
        return x_TD


class _RecordingRoutedExperts:
    def __init__(self) -> None:
        self.routing_map_TE: torch.Tensor | None = None
        self.kwargs: dict | None = None

    def __call__(self, x_TD, scores_TK, expert_ids_TK, routing_map_TE, **kwargs):
        self.routing_map_TE = routing_map_TE
        self.kwargs = kwargs
        return x_TD


def _forward_with_routed_mask(
    moe_cls: type[MoE], experts: _RecordingRoutedExperts, padding_mask_T: torch.Tensor
) -> torch.Tensor:
    """Run ``moe_cls.forward`` on stubs; return the mask the routed branch sees."""
    routed_mask_T = padding_mask_T.clone()  # stands for the TP-sharded mask
    moe = SimpleNamespace(
        _maybe_shard_routed_branch_inputs_across_tp=lambda x, mask: (x, routed_mask_T),
        router=lambda x, bias, padding_mask_T=None, **kwargs: (
            torch.zeros(x.shape[0], 2),
            torch.zeros(x.shape[0], 2, dtype=torch.int64),
            torch.zeros(x.shape[0], 4, dtype=torch.bool),
        ),
        expert_bias_E=None,
        routed_experts=experts,
        # KimiLatentMoE projects into and out of the routed experts' latent space.
        routed_down=lambda x: x,
        routed_norm=lambda x: x,
        routed_up=lambda x: x,
        # MuseSparkMoE pools tokens around the routed experts, in remat regions.
        pooler=lambda x: x,
        pre_expert_norm=lambda x: x,
        unpooler=lambda x: x,
        remat_region_name=lambda name: name,
        remat_should_recompute=lambda name: False,
        _maybe_zero_fill_routed_output_to_tp_partial=lambda out: out,
        shared_experts=None,
        _maybe_all_reduce_moe_output_across_tp=lambda out: out,
        _add_shared_experts_and_reduce_across_tp=lambda out, x: out,
    )
    moe_cls.forward(cast(Any, moe), torch.zeros(4, 3), padding_mask_T=padding_mask_T)
    return routed_mask_T


class _CapturingAuxLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.routing_map_TE = None

    def forward(
        self,
        scores_TE,
        routing_map_TE,
        *,
        carrier,
        padding_mask_T=None,
        denominator,
    ):
        del scores_TE, padding_mask_T, denominator
        self.routing_map_TE = routing_map_TE
        return carrier


class _IdentityDispatcher(nn.Module):
    def dispatch(
        self,
        x_TD,
        topk_scores_TK,
        topk_expert_ids_TK,
        routing_map_TE,
    ):
        del topk_scores_TK, topk_expert_ids_TK
        return x_TD, routing_map_TE.sum(dim=0), None

    def combine(self, routed_output_RD, metadata, x_TD):
        del metadata, x_TD
        return routed_output_RD


class _AddOneW13(nn.Module):
    def forward(self, x_RD, offsets_E):
        del offsets_E
        return torch.stack((x_RD + 1, x_RD), dim=-2)


class _SelectGate(nn.Module):
    def forward(self, gate_up_R2D, *, offsets):
        del offsets
        return gate_up_R2D[:, 0]


class _IdentityW2(nn.Module):
    def forward(self, hidden_RD, offsets_E):
        del offsets_E
        return hidden_RD


class TestMoE(unittest.TestCase):
    def test_make_router_config_requires_score_func(self):
        with self.assertRaisesRegex(TypeError, "score_func"):
            make_router_config(
                dim=4,
                num_experts=4,
                gate_param_init={"weight": nn.init.zeros_},
            )

    def test_token_choice_router_requires_score_func(self):
        with self.assertRaisesRegex(TypeError, "score_func"):
            TokenChoiceTopKRouter.Config(
                num_experts=4,
                gate=HiMidLoLinear.Config(in_features=4, out_features=4),
            )

    def test_round_robin_router_balances_assignments(self):
        router = RoundRobinTokenChoiceTopKRouter.Config(
            num_experts=4,
            gate=HiMidLoLinear.Config(in_features=4, out_features=4),
            score_func=Sigmoid.Config(),
            top_k=2,
        ).build()

        _, topk_expert_ids_TK, _ = router(torch.randn(4, 4))

        torch.testing.assert_close(
            topk_expert_ids_TK,
            torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3]]),
        )

    def test_routed_experts_use_configured_activation(self):
        """Routed experts build and execute their configured binary activation."""
        activation_fn = SiTUGLU.Config(beta=4.0, linear_beta=25.0)
        config = make_routed_experts_config(
            dim=4,
            hidden_dim=8,
            num_experts=2,
            top_k=1,
            param_init={},
            enable_ep=False,
        )
        config.activation_fn = activation_fn
        experts = config.build()
        gate_up_R2F = torch.randn(3, 2, 8)

        expected_RF = activation_fn.build()(gate_up_R2F)
        actual_RF = experts.activation_fn(gate_up_R2F)
        torch.testing.assert_close(actual_RF, expected_RF)

    def test_routed_experts_own_postprocess_before_combine(self):
        config = replace(
            make_routed_experts_config(
                dim=4,
                hidden_dim=4,
                num_experts=2,
                top_k=1,
                param_init={},
                enable_ep=False,
            ),
            output_postprocess=RMSNorm.Config(normalized_shape=4),
        )
        routed_experts = config.build()
        routed_experts.w13 = _AddOneW13()
        routed_experts.activation_fn = _SelectGate()
        routed_experts.w2 = _IdentityW2()
        routed_experts.token_dispatcher = _IdentityDispatcher()
        assert isinstance(routed_experts.output_postprocess, RMSNorm)
        with torch.no_grad():
            routed_experts.output_postprocess.weight.fill_(3.0)
        x_TD = torch.arange(8, dtype=torch.float32).reshape(2, 4).requires_grad_()

        output_TD = routed_experts(
            x_TD,
            torch.ones(2, 1),
            torch.zeros(2, 1, dtype=torch.int64),
            torch.tensor([[True, False], [True, False]]),
        )
        expected_TD = F.rms_norm(
            x_TD + 1,
            (4,),
            routed_experts.output_postprocess.weight,
            routed_experts.output_postprocess.eps,
        )
        torch.testing.assert_close(output_TD, expected_TD)
        self.assertIn("output_postprocess.weight", routed_experts.state_dict())

        output_TD.sum().backward()
        self.assertIsNotNone(x_TD.grad)
        self.assertIsNotNone(routed_experts.output_postprocess.weight.grad)

    def test_token_choice_router_uses_normalization_epsilon(self):
        x_TD = torch.zeros(1, 4)
        expert_bias_E = torch.tensor([4.0, 3.0, 2.0, 1.0])
        route_norm_epsilon = 1.0
        route_scale = 4.0

        for route_norm in (False, True):
            with self.subTest(route_norm=route_norm):
                config = make_router_config(
                    dim=4,
                    num_experts=4,
                    score_func=Sigmoid.Config(),
                    gate_param_init={"weight": nn.init.zeros_},
                    top_k=2,
                    route_norm=route_norm,
                    route_norm_epsilon=route_norm_epsilon,
                    route_scale=route_scale,
                )
                router = config.build()
                with torch.no_grad():
                    router.gate.weight.zero_()

                (
                    actual_topk_scores_TK,
                    actual_topk_expert_ids_TK,
                    _,
                ) = router(x_TD, expert_bias_E=expert_bias_E)
                actual_scores_TE = torch.zeros_like(x_TD).scatter(
                    dim=-1,
                    index=actual_topk_expert_ids_TK,
                    src=actual_topk_scores_TK,
                )
                expected_scores_TE = torch.tensor(
                    [[1.0, 1.0, 0.0, 0.0]] if route_norm else [[2.0, 2.0, 0.0, 0.0]]
                )

                torch.testing.assert_close(
                    actual_scores_TE,
                    expected_scores_TE,
                    rtol=0,
                    atol=0,
                )

    def test_token_choice_router_uses_configured_score_functions(self):
        x_TD = torch.tensor([[-2.0, 0.0, 1.0, 3.0]], dtype=torch.bfloat16)
        x_fp32_TD = x_TD.float()
        cases = (
            ("sigmoid", Sigmoid.Config(), torch.sigmoid(x_fp32_TD)),
            ("softmax", Softmax.Config(), F.softmax(x_fp32_TD, dim=-1)),
            (
                "sqrtsoftplus",
                SqrtSoftplus.Config(),
                F.softplus(x_fp32_TD).sqrt(),
            ),
        )

        for name, score_func, expected_scores_TE in cases:
            with self.subTest(score_func=name):
                config = make_router_config(
                    dim=4,
                    num_experts=4,
                    gate_param_init={"weight": nn.init.zeros_},
                    score_func=score_func,
                    top_k=4,
                )
                router = config.build()
                with torch.no_grad():
                    router.gate.weight.copy_(torch.eye(4))

                (
                    actual_topk_scores_TK,
                    actual_topk_expert_ids_TK,
                    _,
                ) = router(x_TD)
                actual_scores_TE = torch.zeros_like(expected_scores_TE).scatter(
                    dim=-1,
                    index=actual_topk_expert_ids_TK,
                    src=actual_topk_scores_TK,
                )

                self.assertIs(actual_topk_scores_TK.dtype, torch.float32)
                torch.testing.assert_close(
                    actual_scores_TE,
                    expected_scores_TE,
                    rtol=0,
                    atol=0,
                )

    def _build_moe(self, num_experts: int = 2):
        dim = 4
        top_k = 1
        moe = make_moe_config(
            num_experts=num_experts,
            router=make_router_config(
                dim=dim,
                num_experts=num_experts,
                gate_param_init={"weight": nn.init.zeros_},
                score_func=Sigmoid.Config(),
                top_k=top_k,
            ),
            routed_experts=make_routed_experts_config(
                dim=dim,
                hidden_dim=8,
                num_experts=num_experts,
                top_k=top_k,
                param_init={},
                enable_ep=False,
            ),
            load_balance_coeff=1e-3,
            enable_sp=True,
        ).build()
        with torch.no_grad():
            moe.router.gate.weight.zero_()
        moe.routed_experts = _PassthroughRoutedExperts()
        return moe

    def test_eval_forward_does_not_accumulate_tokens_per_expert(self):
        dim = 4
        top_k = 1
        moe = self._build_moe()

        x_TD = torch.randn(6, dim)
        moe.train()
        moe(x_TD)
        self.assertEqual(moe.router.tokens_per_expert_E.sum().item(), 2 * 3 * top_k)
        training_counts = moe.router.tokens_per_expert_E.clone()

        moe.eval()
        with torch.no_grad():
            moe(x_TD)

        torch.testing.assert_close(
            moe.router.tokens_per_expert_E,
            training_counts,
        )

    def test_expert_balance_metrics_sum_counts_of_one_optimizer_step_over_ranks(self):
        model = nn.Module()
        model.layers = nn.ModuleDict({"3": nn.Module(), "4": nn.Module()})
        for block in model.layers.values():
            block.feed_forward = self._build_moe()
        moe = model.layers["3"].feed_forward
        tp_group, loss_group = Mock(), Mock()
        parallelism_context = SimpleNamespace(
            ep_enabled=True,
            ep=2,
            tp=2,
            get_dense_tp_mesh=lambda: SimpleNamespace(get_group=lambda: tp_group),
            get_optional_mesh=lambda name: SimpleNamespace(
                get_group=lambda: loss_group
            ),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0, foreach=True)
        # Built before the balancing hook is registered: the order is free.
        expert_balance_metrics = ExpertBalanceMetrics.Config().build(
            model_parts=[model],
            optimizers=optimizer,
            parallelism_context=parallelism_context,
        )
        register_moe_load_balancing_hook(optimizer, [model], parallelism_context)

        # Counts of the other ranks, added by the all-reduce over each mesh: by the
        # balancing hook per layer and by the metrics with the layers concatenated.
        other_ranks_tokens_LE = {
            tp_group: torch.tensor([[1.0, 0.0], [4.0, 4.0]]),
            loss_group: torch.tensor([[0.0, 1.0], [0.0, 8.0]]),
        }
        moe.router.tokens_per_expert_E.copy_(torch.tensor([0.0, 30.0]))
        with patch(
            "torch.distributed.all_reduce",
            side_effect=lambda tokens, group, **kwargs: tokens.add_(
                other_ranks_tokens_LE[group].view_as(tokens)
            ),
        ):
            metrics = expert_balance_metrics.collect()
            # Layer 3 is [1, 31] globally and layer 4 is [4, 12].
            self.assertEqual(
                {name: value.item() for name, value in metrics.items()},
                {
                    "expert_balance/layers.3.feed_forward/load_cv": 0.9375,
                    "expert_balance/layers.3.feed_forward/peak_load_factor": 1.9375,
                    "expert_balance/layers.3.feed_forward/cold_expert_fraction": 0.5,
                    # One expert per EP rank: the rank peak is the expert peak.
                    "expert_balance/layers.3.feed_forward/ep_rank_peak_load_factor": 1.9375,
                    "expert_balance/layers.4.feed_forward/load_cv": 0.5,
                    "expert_balance/layers.4.feed_forward/peak_load_factor": 1.5,
                    "expert_balance/layers.4.feed_forward/cold_expert_fraction": 0.0,
                    "expert_balance/layers.4.feed_forward/ep_rank_peak_load_factor": 1.5,
                },
            )

            # The balancing hook still sees the local counts: without them the
            # experts of layer 3 would be level and the bias would not move.
            optimizer.step()
            self.assertEqual(moe.expert_bias_E.sign().tolist(), [1.0, -1.0])

            # The counts were zeroed, so the next step is counted alone.
            moe.router.tokens_per_expert_E.copy_(torch.tensor([0.0, 8.0]))
            metrics = expert_balance_metrics.collect()
            # Layer 3 is [1, 9] globally.
            self.assertEqual(
                metrics["expert_balance/layers.3.feed_forward/peak_load_factor"],
                1.8,
            )

            # A layer without tokens has no balance, not a perfect one.
            optimizer.step()
            for other_rank_tokens_LE in other_ranks_tokens_LE.values():
                other_rank_tokens_LE.zero_()
            metrics = expert_balance_metrics.collect()
        self.assertTrue(torch.stack(list(metrics.values())).isnan().all())

    def test_expert_balance_metrics_report_one_step_without_balancing_hook(self):
        model = nn.Module()
        model.layers = nn.ModuleDict({"0": nn.Module()})
        moe = model.layers["0"].feed_forward = self._build_moe()
        moe.freeze_expert_bias = True
        parallelism_context = SimpleNamespace(
            ep_enabled=False, ep=1, get_optional_mesh=lambda name: None
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0, foreach=True)
        # Registers no hook for a frozen expert bias.
        register_moe_load_balancing_hook(optimizer, [model], parallelism_context)
        expert_balance_metrics = ExpertBalanceMetrics.Config().build(
            model_parts=[model],
            optimizers=optimizer,
            parallelism_context=parallelism_context,
        )

        moe.router.tokens_per_expert_E.copy_(torch.tensor([3.0, 1.0]))
        optimizer.step()
        moe.router.tokens_per_expert_E.add_(torch.tensor([1.0, 1.0]))

        metrics = expert_balance_metrics.collect()
        self.assertEqual(
            metrics["expert_balance/layers.0.feed_forward/peak_load_factor"], 1.0
        )

    def test_expert_balance_metrics_cover_layers_with_different_expert_counts(self):
        model = nn.Module()
        model.layers = nn.ModuleDict({"0": nn.Module(), "1": nn.Module()})
        narrow = model.layers["0"].feed_forward = self._build_moe()
        wide = model.layers["1"].feed_forward = self._build_moe(num_experts=4)
        parallelism_context = SimpleNamespace(
            ep_enabled=False,
            ep=1,
            get_optional_mesh=lambda name: SimpleNamespace(get_group=Mock()),
        )
        expert_balance_metrics = ExpertBalanceMetrics.Config().build(
            model_parts=[model],
            optimizers=torch.optim.SGD(model.parameters(), lr=0.0, foreach=True),
            parallelism_context=parallelism_context,
        )

        narrow.router.tokens_per_expert_E.copy_(torch.tensor([0.0, 2.0]))
        wide.router.tokens_per_expert_E.copy_(torch.tensor([0.0, 2.0, 2.0, 0.0]))
        # The other ranks add [1, 1] to the first layer and [0, 0, 0, 4] to the second.
        with patch(
            "torch.distributed.all_reduce",
            side_effect=lambda tokens, **kwargs: tokens.add_(
                torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 4.0])
            ),
        ):
            metrics = expert_balance_metrics.collect()

        # Globally [1, 3] and [0, 2, 2, 4].
        self.assertEqual(
            {
                name.removeprefix("expert_balance/layers."): value.item()
                for name, value in metrics.items()
                if not name.endswith("load_cv")
            },
            {
                "0.feed_forward/peak_load_factor": 1.5,
                "0.feed_forward/cold_expert_fraction": 0.0,
                "1.feed_forward/peak_load_factor": 2.0,
                "1.feed_forward/cold_expert_fraction": 0.25,
            },
        )

    def test_expert_balance_metrics_report_ep_rank_load(self):
        model = nn.Module()
        model.layers = nn.ModuleDict({"0": nn.Module(), "1": nn.Module()})
        loads = {
            # EP rank 0 owns experts 0 and 1, rank 1 owns experts 2 and 3: [10, 30].
            # Interleaved ownership, {0, 2} and {1, 3}, would give [20, 20].
            "0": [0.0, 10.0, 20.0, 10.0],
            "1": [0.0, 0.0, 0.0, 40.0],
        }
        for name, block in model.layers.items():
            block.feed_forward = self._build_moe(num_experts=4)
            block.feed_forward.router.tokens_per_expert_E.copy_(
                torch.tensor(loads[name])
            )
        parallelism_context = SimpleNamespace(
            ep_enabled=True, ep=2, tp=1, get_optional_mesh=lambda name: None
        )
        expert_balance_metrics = ExpertBalanceMetrics.Config().build(
            model_parts=[model],
            optimizers=torch.optim.SGD(model.parameters(), lr=0.0, foreach=True),
            parallelism_context=parallelism_context,
        )

        metrics = expert_balance_metrics.collect()

        self.assertEqual(
            {
                name.removeprefix("expert_balance/layers."): value.item()
                for name, value in metrics.items()
                if "ep_rank" in name
            },
            {
                "0.feed_forward/ep_rank_peak_load_factor": 1.5,
                "1.feed_forward/ep_rank_peak_load_factor": 2.0,
            },
        )

    def test_padding_is_excluded_from_counts_but_still_dispatched(self):
        moe = self._build_moe()
        x_TD = torch.randn(6, 4)
        padding_mask_T = torch.tensor([False, False, False, True, True, True])

        moe.train()
        moe(x_TD, padding_mask_T=padding_mask_T)

        self.assertEqual(moe.router.tokens_per_expert_E.sum().item(), 3)
        self.assertEqual(moe.routed_experts.routing_map_TE.sum().item(), 6)

    def test_moe_hands_the_routed_padding_mask_to_the_experts(self):
        for moe_cls in (MoE, KimiLatentMoE):
            with self.subTest(moe_cls=moe_cls.__name__):
                experts = _RecordingRoutedExperts()
                routed_mask_T = _forward_with_routed_mask(
                    moe_cls, experts, torch.tensor([False, False, True, True])
                )
                self.assertEqual(experts.kwargs, {"padding_mask_T": routed_mask_T})
                self.assertIs(experts.kwargs["padding_mask_T"], routed_mask_T)

    def test_moe_hands_the_routing_map_to_the_experts(self):
        """The experts get the router's ``(T, E)`` map; the MoE sums nothing."""
        for moe_cls in (MoE, KimiLatentMoE, MuseSparkMoE):
            with self.subTest(moe_cls=moe_cls.__name__):
                experts = _RecordingRoutedExperts()
                _forward_with_routed_mask(
                    moe_cls, experts, torch.zeros(4, dtype=torch.bool)
                )
                self.assertEqual(experts.routing_map_TE.dtype, torch.bool)
                self.assertEqual(experts.routing_map_TE.shape, (4, 4))

    def test_router_masks_padding_only_for_aux_loss(self):
        router = make_router_config(
            dim=4,
            num_experts=2,
            score_func=Sigmoid.Config(),
            gate_param_init={"weight": nn.init.zeros_},
            top_k=1,
        ).build()
        router.init_states()
        aux_loss = _CapturingAuxLoss()
        router.aux_loss = aux_loss
        router.train()

        padding_mask_T = torch.tensor([False, False, True, True])
        _, _, routing_map_TE = router(
            torch.randn(4, 4),
            padding_mask_T=padding_mask_T,
            aux_loss_denominator=torch.tensor(2),
        )

        self.assertTrue(routing_map_TE[padding_mask_T].any())
        self.assertIsNotNone(aux_loss.routing_map_TE)
        self.assertFalse(aux_loss.routing_map_TE[padding_mask_T].any())
        torch.testing.assert_close(
            aux_loss.routing_map_TE[~padding_mask_T],
            routing_map_TE[~padding_mask_T],
        )
        torch.testing.assert_close(
            router.tokens_per_expert_E,
            aux_loss.routing_map_TE.sum(dim=0).to(torch.float32),
        )

    def test_router_validates_padding_mask(self):
        router = make_router_config(
            dim=4,
            num_experts=2,
            score_func=Sigmoid.Config(),
            gate_param_init={"weight": nn.init.zeros_},
            top_k=1,
        ).build()
        x_TD = torch.randn(4, 4)

        with self.assertRaisesRegex(ValueError, "dtype bool"):
            router(x_TD, padding_mask_T=torch.zeros(4))
        with self.assertRaisesRegex(ValueError, "routing-map token axis"):
            router(x_TD, padding_mask_T=torch.zeros(3, dtype=torch.bool))

    def test_padding_mask_enters_moe_replicated_and_router_sharded(self):
        for enable_sp in (False, True):
            with self.subTest(enable_sp=enable_sp):
                moe_config = moe_sharding.moe_sharding_config(enable_sp=enable_sp)
                assert moe_config.input_shardings is not None
                self.assertEqual(
                    _per_axis_types(moe_config.input_shardings["padding_mask_T"]),
                    _per_axis_types(token_id_placement()),
                )

                router_config = moe_sharding.router_sharding_config()
                router_inputs = router_config.input_shardings
                assert router_inputs is not None
                self.assertEqual(
                    _per_axis_types(router_inputs["x_TD"])[MeshAxisName.TP],
                    spmd.S(0),
                )
                self.assertEqual(
                    _per_axis_types(router_inputs["padding_mask_T"]),
                    _per_axis_types(token_id_placement(enable_sp=True)),
                )

    def test_shared_expert_uses_runtime_sp_aware_output_projection(self):
        config = make_shared_expert_ffn_config(
            dim=4,
            hidden_dim=8,
            w13_param_init={},
            w2_param_init={},
            enable_sp=True,
        )

        self.assertIs(type(config.w13), ColumnParallelLinear.Config)
        self.assertIs(type(config.w2), RowParallelLinear.Config)
        self.assertEqual(config.w13.num_linears, 2)

    def test_common_shared_expert_input_gather_is_owned_by_w13(self):
        moe_config = moe_sharding.moe_sharding_config(enable_sp=True)
        shared = make_shared_expert_ffn_config(
            dim=4, hidden_dim=8, w13_param_init={}, w2_param_init={}, enable_sp=True
        )
        shared_config, w13_config = shared.sharding_config, shared.w13.sharding_config

        assert moe_config.input_shardings is not None
        assert shared_config.input_shardings is not None
        assert w13_config.input_shardings is not None
        self.assertEqual(
            _per_axis_types(moe_config.input_shardings["x_TD"])[MeshAxisName.TP],
            spmd.S(0),
        )
        self.assertEqual(
            _per_axis_types(shared_config.input_shardings["x"])[MeshAxisName.TP],
            spmd.S(0),
        )
        self.assertEqual(
            _per_axis_types(w13_config.input_shardings["input"])[MeshAxisName.TP],
            spmd.S(0),
        )

    def test_explicit_moe_tp_transitions_with_ep_without_sp(self):
        moe = MoE.__new__(MoE)
        x_TD = torch.randn(4, 8)
        padding_mask_T = torch.zeros(4, dtype=torch.bool)
        tp_group = object()

        with (
            patch(
                "torchtitan.models.common.moe.moe.spmd_sparse_mesh",
                return_value=object(),
            ),
            patch(
                "torchtitan.models.common.moe.moe.spmd_dense_sp_enabled",
                return_value=False,
            ),
            patch(
                "torchtitan.models.common.moe.moe.spmd_mesh_group",
                return_value=tp_group,
            ),
            patch(
                "torchtitan.models.common.moe.moe.spmd.redistribute",
                side_effect=lambda tensor, *_args, **_kwargs: tensor,
            ) as redistribute,
            patch(
                "torchtitan.models.common.moe.moe.remat.region",
                side_effect=lambda function, *_args, **_kwargs: function,
            ) as region,
            patch(
                "torchtitan.models.common.moe.moe.remat.recompute_needs_tensor"
            ) as recompute_needs_tensor,
        ):
            moe._maybe_shard_routed_branch_inputs_across_tp(x_TD, padding_mask_T)
            moe._maybe_zero_fill_routed_output_to_tp_partial(x_TD)
            moe._maybe_all_reduce_moe_output_across_tp(x_TD)
            self.assertEqual(
                redistribute.call_args_list,
                [
                    call(
                        x_TD,
                        tp_group,
                        src=spmd.I,
                        dst=spmd.S(0),
                        backward_options={"op_dtype": x_TD.dtype},
                    ),
                    call(
                        padding_mask_T,
                        tp_group,
                        src=spmd.R,
                        dst=spmd.S(0),
                        backward_options={"op_dtype": padding_mask_T.dtype},
                    ),
                    call(
                        x_TD,
                        tp_group,
                        src=spmd.S(0),
                        dst=spmd.P,
                        backward_options={"op_dtype": x_TD.dtype},
                    ),
                    call(
                        x_TD,
                        tp_group,
                        src=spmd.P,
                        dst=spmd.I,
                        backward_options={"op_dtype": x_TD.dtype},
                    ),
                ],
            )
            region.assert_called_once_with(
                spmd.redistribute,
                "tp_output_reduction",
                recompute=True,
            )
            # The zero-fill pins the routed output it reads; the block's residual
            # add pins the reduced output.
            recompute_needs_tensor.assert_called_once_with(x_TD)

    def test_routed_branch_rejects_tp_without_ep(self):
        moe = MoE.__new__(MoE)
        x_TD = torch.randn(4, 8)

        with (
            patch(
                "torchtitan.models.common.moe.moe.spmd_sparse_mesh",
                return_value=None,
            ),
            patch(
                "torchtitan.models.common.moe.moe.spmd_mesh_group",
                return_value=object(),
            ),
            self.assertRaisesRegex(
                AssertionError,
                "requires expert parallelism",
            ),
        ):
            moe._maybe_shard_routed_branch_inputs_across_tp(x_TD, None)

    def test_expert_branch_layouts_before_moe_boundary(self):
        for enable_sp, expected in (
            (False, spmd.P),
            (True, spmd.S(0)),
        ):
            with self.subTest(enable_sp=enable_sp):
                shared_experts = make_shared_expert_ffn_config(
                    dim=4,
                    hidden_dim=8,
                    w13_param_init={},
                    w2_param_init={},
                    enable_sp=enable_sp,
                )
                shared = shared_experts.sharding_config
                w2 = shared_experts.w2.sharding_config
                # Without SP, a plain Linear keeps the TP-Partial output for
                # the MoE combine; with SP, RowParallelLinear reduce-scatters.
                self.assertIs(
                    type(shared_experts.w2),
                    RowParallelLinear.Config if enable_sp else Linear.Config,
                )
                routed = make_routed_experts_config(
                    dim=4,
                    hidden_dim=8,
                    num_experts=2,
                    top_k=1,
                    param_init={},
                    enable_ep=True,
                ).sharding_config

                shared_output = shared.output_shardings
                w2_output = w2.output_shardings
                routed_output = routed.output_shardings
                assert isinstance(shared_output, SpmdType)
                assert isinstance(w2_output, SpmdType)
                assert isinstance(routed_output, SpmdType)
                self.assertEqual(
                    _per_axis_types(shared_output).get(MeshAxisName.TP),
                    expected,
                )
                self.assertEqual(
                    _per_axis_types(w2_output).get(MeshAxisName.TP), expected
                )
                self.assertEqual(
                    _per_axis_types(routed_output).get(MeshAxisName.TP),
                    spmd.S(0),
                )

    def test_explicit_padding_mask_sharding_with_sp(self):
        moe = MoE.__new__(MoE)
        x_TD = torch.randn(4, 8)
        padding_mask_T = torch.zeros(4, dtype=torch.bool)
        tp_group = object()

        with (
            patch(
                "torchtitan.models.common.moe.moe.spmd_sparse_mesh",
                return_value=object(),
            ),
            patch(
                "torchtitan.models.common.moe.moe.spmd_dense_sp_enabled",
                return_value=True,
            ),
            patch(
                "torchtitan.models.common.moe.moe.spmd_mesh_group",
                return_value=tp_group,
            ),
            patch(
                "torchtitan.models.common.moe.moe.spmd.redistribute",
                side_effect=lambda tensor, *_args, **_kwargs: tensor,
            ) as redistribute,
        ):
            (
                actual_x_TD,
                actual_padding_mask_T,
            ) = moe._maybe_shard_routed_branch_inputs_across_tp(x_TD, padding_mask_T)

        self.assertIs(actual_x_TD, x_TD)
        self.assertIs(actual_padding_mask_T, padding_mask_T)
        redistribute.assert_called_once_with(
            padding_mask_T,
            tp_group,
            src=spmd.R,
            dst=spmd.S(0),
            backward_options={"op_dtype": padding_mask_T.dtype},
        )

    def test_moe_without_ep_leaves_routed_weights_unsharded(self):
        routed = make_routed_experts_config(
            dim=4,
            hidden_dim=8,
            num_experts=2,
            top_k=1,
            param_init={},
            enable_ep=False,
        )
        for grouped_linear in (routed.w13, routed.w2):
            self.assertEqual(
                grouped_linear.sharding_config.state_shardings["weight"],
                dense_param_placement(tp=spmd.R),
            )


if __name__ == "__main__":
    unittest.main()
