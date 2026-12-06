# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import call, patch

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
    collect_routing_mismatch_metrics,
    MoE,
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
        _maybe_shard_routed_branch_inputs_across_tp=lambda x, mask, ids: (
            x,
            routed_mask_T,
            ids,
        ),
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

    def _build_moe(self):
        num_experts = 2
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

    def _build_replay_router(self, *, num_experts: int, top_k: int):
        router = make_router_config(
            dim=8,
            num_experts=num_experts,
            gate_param_init={"weight": nn.init.zeros_},
            score_func=Softmax.Config(),
            top_k=top_k,
            route_norm=True,
        ).build()
        with torch.no_grad():
            router.gate.weight.copy_(torch.randn(num_experts, 8))
        return router

    def test_router_routes_real_tokens_to_replayed_experts(self):
        torch.manual_seed(0)
        router = self._build_replay_router(num_experts=8, top_k=2)
        x_TD = torch.randn(4, 8)
        padding_mask_T = torch.tensor([False, False, False, True])
        _, own_expert_ids_TK, _ = router(x_TD, padding_mask_T=padding_mask_T)

        # Every real token gets a set its router didn't pick, out of id order.
        replayed_expert_ids_TK = ((own_expert_ids_TK + 1) % 8).sort(dim=-1).values
        expected_expert_ids_TK = torch.cat(
            [replayed_expert_ids_TK[:3], own_expert_ids_TK[3:]]
        )
        scores_TE = router.score_func(router.gate(x_TD))
        expected_scores_TK = scores_TE.gather(-1, expected_expert_ids_TK)
        expected_scores_TK = expected_scores_TK / (
            expected_scores_TK.sum(dim=-1, keepdim=True) + router.route_norm_epsilon
        )

        for dtype in (torch.uint8, torch.int16):
            with self.subTest(dtype=dtype):
                routed_expert_ids_TK = replayed_expert_ids_TK.flip(-1).to(dtype)
                # Padding rows arrive as zeros.
                routed_expert_ids_TK[3] = 0
                scores_TK, expert_ids_TK, routing_map_TE = router(
                    x_TD,
                    padding_mask_T=padding_mask_T,
                    routed_expert_ids_TK=routed_expert_ids_TK,
                )

                torch.testing.assert_close(expert_ids_TK, expected_expert_ids_TK)
                torch.testing.assert_close(scores_TK, expected_scores_TK)
                self.assertTrue(routing_map_TE.gather(-1, expected_expert_ids_TK).all())
                self.assertEqual(routing_map_TE.sum().item(), 4 * 2)

    def test_replaying_own_experts_in_any_order_changes_nothing(self):
        torch.manual_seed(0)
        router = self._build_replay_router(num_experts=16, top_k=4)
        x_TD = torch.randn(64, 8)
        expected = router(x_TD)
        own_expert_ids_TK = expected[1]
        shuffled_expert_ids_TK = own_expert_ids_TK.gather(
            -1, torch.rand(own_expert_ids_TK.shape).argsort(dim=-1)
        )
        sorted_expert_ids_TK = own_expert_ids_TK.sort(dim=-1).values

        for name, routed_expert_ids_TK in (
            ("shuffled", shuffled_expert_ids_TK),
            ("sorted", sorted_expert_ids_TK),
        ):
            with self.subTest(order=name):
                actual = router(x_TD, routed_expert_ids_TK=routed_expert_ids_TK)
                for actual_tensor, expected_tensor in zip(
                    actual, expected, strict=True
                ):
                    self.assertTrue(torch.equal(actual_tensor, expected_tensor))

    def test_moe_replay_equals_a_router_that_chose_those_experts(self):
        torch.manual_seed(0)
        num_experts, dim, top_k = 4, 8, 2
        expert_init = {
            "w1_EFD": nn.init.normal_,
            "w2_EDF": nn.init.normal_,
            "w3_EFD": nn.init.normal_,
        }
        replay_moe = make_moe_config(
            num_experts=num_experts,
            router=make_router_config(
                dim=dim,
                num_experts=num_experts,
                gate_param_init={"weight": nn.init.normal_},
                score_func=Softmax.Config(),
                top_k=top_k,
                route_norm=True,
            ),
            routed_experts=make_routed_experts_config(
                dim=dim,
                hidden_dim=16,
                num_experts=num_experts,
                top_k=top_k,
                param_init=expert_init,
                enable_ep=False,
            ),
            enable_sp=False,
        ).build()
        replay_moe.init_states()
        chosen_moe = copy.deepcopy(replay_moe)
        x_TD = torch.randn(6, dim)

        with torch.no_grad():
            own_expert_ids_TK = replay_moe.router(x_TD)[1]
        replayed_expert_ids_TK = (
            ((own_expert_ids_TK + 1) % num_experts).sort(dim=-1).values
        )
        chosen_moe.router._select_experts = (
            lambda *args, **kwargs: replayed_expert_ids_TK
        )

        replay_output_TD = replay_moe(x_TD, routed_expert_ids_TK=replayed_expert_ids_TK)
        chosen_output_TD = chosen_moe(x_TD)
        replay_output_TD.sum().backward()
        chosen_output_TD.sum().backward()

        self.assertTrue(torch.equal(replay_output_TD, chosen_output_TD))
        self.assertTrue(
            torch.equal(
                replay_moe.router.gate.weight.grad, chosen_moe.router.gate.weight.grad
            )
        )

    def test_routing_mismatch_counts(self):
        torch.manual_seed(0)
        router = self._build_replay_router(num_experts=8, top_k=2)
        router.train()
        x_TD = torch.randn(4, 8)
        padding_mask_T = torch.tensor([False, False, False, True])
        _, own_expert_ids_TK, _ = router(x_TD, padding_mask_T=padding_mask_T)
        # Token 0: its own set, reversed. Token 1: one expert differs. Token 2: both differ.
        # Token 3: padding, not counted.
        replayed_expert_ids_TK = torch.stack(
            [
                own_expert_ids_TK[0].flip(0),
                torch.stack(
                    [own_expert_ids_TK[1, 0], (own_expert_ids_TK[1, 1] + 1) % 8]
                ),
                (own_expert_ids_TK[2] + 1) % 8,
                torch.zeros(2, dtype=torch.long),
            ]
        )
        # (own_ids[1, 1] + 1) % 8 may be own_ids[1, 0]: then both of token 1's experts differ.
        num_differing_experts = 3 + int(
            (own_expert_ids_TK[1, 1] + 1) % 8 == own_expert_ids_TK[1, 0]
        )

        router(
            x_TD,
            padding_mask_T=padding_mask_T,
            routed_expert_ids_TK=replayed_expert_ids_TK,
        )
        expected = [3.0, 2.0, float(num_differing_experts), 6.0]
        self.assertEqual(router.routing_mismatch_counts.tolist(), expected)

        # A recompute and an eval forward add nothing.
        with patch(
            "torchtitan.models.common.moe.moe.remat.is_recomputing", return_value=True
        ):
            router(
                x_TD,
                padding_mask_T=padding_mask_T,
                routed_expert_ids_TK=replayed_expert_ids_TK,
            )
        router.eval()
        router(
            x_TD,
            padding_mask_T=padding_mask_T,
            routed_expert_ids_TK=replayed_expert_ids_TK,
        )
        self.assertEqual(router.routing_mismatch_counts.tolist(), expected)

    def _collect_routing_mismatch_metrics(
        self, counts_by_layer, *, num_layers=3, other_stage_counts_LC=None, **kwargs
    ):
        """Run `collect_routing_mismatch_metrics` on one stage whose routers hold `counts_by_layer`.

        A pipeline-stage reduce adds `other_stage_counts_LC`, another stage's counts.
        """
        layers = nn.ModuleDict()
        for layer_id, counts in counts_by_layer.items():
            block = nn.Module()
            block.router = self._build_replay_router(num_experts=8, top_k=2)
            block.router.routing_mismatch_counts.copy_(torch.tensor(counts))
            layers[str(layer_id)] = block
        model_part = nn.Module()
        model_part.layers = layers
        pp_mesh = SimpleNamespace(get_group=lambda: "pp")
        parallelism_context = SimpleNamespace(
            ep_enabled=False,
            tp=1,
            get_optional_mesh=lambda name: pp_mesh if name == "pp" else None,
        )

        def all_reduce(counts_LC, group):
            if other_stage_counts_LC is not None:
                counts_LC += other_stage_counts_LC

        # The routers are on CPU; keep the counts there too, also on a GPU box.
        with (
            patch("torchtitan.models.common.moe.moe.device_type", "cpu"),
            patch("torch.distributed.all_reduce", side_effect=all_reduce) as reduce,
        ):
            metrics = collect_routing_mismatch_metrics(
                SimpleNamespace(first_moe=object(), layers=[None] * num_layers),
                [model_part],
                parallelism_context,
                **kwargs,
            )
        return metrics, layers, reduce

    def test_collect_routing_mismatch_metrics(self):
        # Layer 0 is dense; layers 1 and 2 count [tokens, differing sets, differing experts, slots].
        metrics, layers, _ = self._collect_routing_mismatch_metrics(
            {1: [100.0, 10.0, 15.0, 200.0], 2: [100.0, 30.0, 40.0, 200.0]},
            per_layer=True,
        )
        self.assertEqual(
            metrics,
            {
                "moe_routing/set_mismatch_frac": 40 / 200,
                "moe_routing/expert_mismatch_frac": 55 / 400,
                "moe_routing/set_mismatch_frac/layer_1": 0.1,
                "moe_routing/set_mismatch_frac/layer_2": 0.3,
            },
        )
        # The counts restart from zero for the next optimizer step.
        for block in layers.values():
            self.assertFalse(block.router.routing_mismatch_counts.any())

        # No router replayed: no keys.
        self.assertEqual(
            self._collect_routing_mismatch_metrics({1: [0.0] * 4, 2: [0.0] * 4})[0],
            {},
        )

        # Layer 2 replayed, layer 1 got no ids: its block dropped them.
        with self.assertRaisesRegex(RuntimeError, r"MoE layers \[1\]"):
            self._collect_routing_mismatch_metrics(
                {1: [0.0] * 4, 2: [100.0, 30.0, 40.0, 200.0]}
            )

        # A stage with no MoE layer joins the reduction and logs the other stage's counts.
        other_stage_counts_LC = torch.tensor(
            [[0.0] * 4, [0.0] * 4, [100.0, 30.0, 40.0, 200.0]]
        )
        metrics, _, reduce = self._collect_routing_mismatch_metrics(
            {}, other_stage_counts_LC=other_stage_counts_LC
        )
        reduce.assert_called_once()
        self.assertEqual(metrics["moe_routing/set_mismatch_frac"], 0.3)

        # A model without MoE layers returns before any collective.
        with patch("torch.distributed.all_reduce") as reduce:
            self.assertEqual(
                collect_routing_mismatch_metrics(
                    SimpleNamespace(first_moe=None, layers=[None]),
                    [],
                    SimpleNamespace(),
                ),
                {},
            )
        reduce.assert_not_called()

    def test_padding_mask_enters_moe_replicated_and_router_sharded(self):
        for enable_sp in (False, True):
            with self.subTest(enable_sp=enable_sp):
                moe_config = moe_sharding.moe_sharding_config(enable_sp=enable_sp)
                assert moe_config.input_shardings is not None
                self.assertEqual(
                    _per_axis_types(moe_config.input_shardings["padding_mask_T"]),
                    _per_axis_types(token_id_placement()),
                )
                self.assertEqual(
                    _per_axis_types(moe_config.input_shardings["routed_expert_ids_TK"]),
                    _per_axis_types(token_id_placement(ndim=2)),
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
                self.assertEqual(
                    _per_axis_types(router_inputs["routed_expert_ids_TK"]),
                    _per_axis_types(token_id_placement(enable_sp=True, ndim=2)),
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
            moe._maybe_shard_routed_branch_inputs_across_tp(x_TD, padding_mask_T, None)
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
            moe._maybe_shard_routed_branch_inputs_across_tp(x_TD, None, None)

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

    def test_explicit_padding_mask_and_routed_ids_sharding_with_sp(self):
        moe = MoE.__new__(MoE)
        x_TD = torch.randn(4, 8)
        padding_mask_T = torch.zeros(4, dtype=torch.bool)
        routed_expert_ids_TK = torch.zeros(4, 2, dtype=torch.int32)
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
                actual_routed_expert_ids_TK,
            ) = moe._maybe_shard_routed_branch_inputs_across_tp(
                x_TD, padding_mask_T, routed_expert_ids_TK
            )

        self.assertIs(actual_x_TD, x_TD)
        self.assertIs(actual_padding_mask_T, padding_mask_T)
        self.assertIs(actual_routed_expert_ids_TK, routed_expert_ids_TK)
        self.assertEqual(
            redistribute.call_args_list,
            [
                call(
                    tensor,
                    tp_group,
                    src=spmd.R,
                    dst=spmd.S(0),
                    backward_options={"op_dtype": tensor.dtype},
                )
                for tensor in (padding_mask_T, routed_expert_ids_TK)
            ],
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
