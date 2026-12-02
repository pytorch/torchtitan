# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model config transforms."""

import copy
import unittest
from dataclasses import dataclass, field, fields, replace

import spmd_types as spmd

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    apply_transforms,
    AsyncTensorParallelTransform,
    ContextParallelTransform,
    convert_config_type,
    LMHeadFP32OutputTransform,
    LoRATransform,
    ModelConfigTransform,
    MXFP8LinearTransform,
    NVFP4LinearTransform,
    QuantizationTransform,
    TokenDispatcherTransform,
    transform_model_config_,
    TransformRelations,
)
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    Attention,
    FlexInnerAttention,
    MLAAttention,
    SlidingWindowFlexInnerAttention,
    SlidingWindowVarlenInnerAttention,
    VarlenInnerAttention,
)
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
    AllGatherKVSlidingWindowFlexInnerAttention,
    AllGatherKVSlidingWindowVarlenInnerAttention,
    AllGatherKVVarlenInnerAttention,
    UlyssesFlexInnerAttention,
    UlyssesSlidingWindowFlexInnerAttention,
)
from torchtitan.models.common.attention.cp_mla import (
    AllGatherKVMLAFlexAttention,
    UlyssesMLAAttention,
)
from torchtitan.models.common.decoder_sharding import mla_kv_projection_sharding_config
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
    SharedInputProjections,
)
from torchtitan.models.common.linear.async_linear import (
    AsyncColumnParallelLinear,
    AsyncRowParallelLinear,
    AsyncSharedInputProjections,
)
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    DeepEPTokenDispatcher,
)


def _llama3_cp_ready():
    from torchtitan.models.llama3 import build_model_config
    from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

    config = llama3_debugmodel()
    config.model = build_model_config(
        "debugmodel", attn_backend="flex", seq_len=512, parallelism=ParallelismConfig()
    )
    config.parallelism.context_parallel_degree = 2
    return config


class _Record(ModelConfigTransform):
    order: list[str] = []

    def transform(self, model):
        _Record.order.append(type(self).__qualname__)
        return model


class _First(_Record):
    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        relations.add_precedence(before=_Loose, after=cls)
        relations.add_precedence(before=cls, after=_Rival)
        relations.add_precedence(before=_Rival, after=_Loose)


class _Second(_Record):
    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        relations.add_precedence(before=_First, after=cls)


class _Third(_Record):
    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        relations.add_precedence(before=_Second, after=cls)


class _Rival(_Record):
    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        relations.add_conflict(_First, cls)


class _SelfConflicting(_Record):
    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        relations.add_conflict(cls, cls)


class _Loose(_Record):
    pass


class _Contributing(_Record):
    num_contributions = 0

    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        cls.num_contributions += 1
        relations.add_precedence(before=_First, after=cls)
        relations.add_conflict(cls, _Rival)


class _ContributingSubclass(_Contributing):
    pass


class _CycleFirst(_Record):
    num_contributions = 0

    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        cls.num_contributions += 1
        relations.add_precedence(before=cls, after=_CycleSecond)


class _CycleSecond(_Record):
    num_contributions = 0

    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        cls.num_contributions += 1
        relations.add_precedence(before=cls, after=_CycleFirst)


class _Boom(ModelConfigTransform):
    def transform(self, model):
        model.layers[0].attention.inner_attention.block_size = (1, 1)
        raise ValueError("boom")


class _ConvertedLinear(ColumnParallelLinear):
    @dataclass(kw_only=True, slots=True)
    class Config(ColumnParallelLinear.Config):
        pass


class TestConvertConfigType(unittest.TestCase):
    def test_keeps_the_fields_of_the_config_it_replaces(self):
        existing = FlexInnerAttention.Config()
        existing.block_size = (256, 128)
        existing.kernel_options = {"BACKEND": "FLASH"}

        swapped = convert_config_type(existing, AllGatherKVFlexInnerAttention)

        self.assertIsInstance(swapped, AllGatherKVFlexInnerAttention.Config)
        self.assertEqual(swapped.block_size, (256, 128))
        self.assertEqual(swapped.kernel_options, {"BACKEND": "FLASH"})

    def test_rejects_a_replacement_that_does_not_inherit_the_current_type(self):
        # A non-subclass would drop fields added by an earlier transform.
        existing = AllGatherKVFlexInnerAttention.Config()
        with self.assertRaisesRegex(ValueError, "must inherit"):
            convert_config_type(existing, FlexInnerAttention)


class TestOrdering(unittest.TestCase):
    def setUp(self):
        _Record.order = []
        _Contributing.num_contributions = 0
        _ContributingSubclass.num_contributions = 0
        _CycleFirst.num_contributions = 0
        _CycleSecond.num_contributions = 0
        self.config = _llama3_cp_ready()
        self.config.parallelism.context_parallel_degree = 1

    def test_precedence_chain_is_resolved(self):
        apply_transforms(
            self.config,
            [_Third(), _First(), _Second()],
        )
        self.assertEqual(_Record.order, ["_First", "_Second", "_Third"])

    def test_unrelated_transforms_keep_the_declared_order(self):
        apply_transforms(self.config, [_Second(), _Loose()])
        self.assertEqual(_Record.order, ["_Second", "_Loose"])

    def test_global_cycle_allows_an_acyclic_selected_subset(self):
        apply_transforms(
            self.config,
            [_First(), _Loose()],
        )

        self.assertEqual(_Record.order, ["_Loose", "_First"])

    def test_contributed_ordering_applies_to_subclasses(self):
        class _FirstSubclass(_First):
            pass

        apply_transforms(
            self.config,
            [_FirstSubclass(), _Loose()],
        )

        self.assertEqual(_Record.order, ["_Loose", _FirstSubclass.__qualname__])

    def test_rejects_a_contributed_conflict_in_either_order(self):
        for selected in ([_First(), _Rival()], [_Rival(), _First()]):
            with self.subTest(selected=[type(t).__qualname__ for t in selected]):
                with self.assertRaisesRegex(ValueError, "cannot be combined"):
                    apply_transforms(self.config, selected)

    def test_rejects_the_same_self_conflicting_instance_twice(self):
        transform = _SelfConflicting()
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            apply_transforms(
                self.config,
                [transform, transform],
            )

    def test_selected_transform_contributes_precedence_once(self):
        apply_transforms(
            self.config,
            [_Contributing(), _First(), _Contributing()],
        )

        self.assertEqual(
            _Record.order,
            ["_First", "_Contributing", "_Contributing"],
        )
        self.assertEqual(_Contributing.num_contributions, 1)

    def test_subclass_inherits_relation_contribution(self):
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            apply_transforms(
                self.config,
                [_ContributingSubclass(), _Rival()],
            )

        self.assertEqual(_ContributingSubclass.num_contributions, 1)
        self.assertEqual(_Record.order, [])

    def test_contributed_cycle_is_rejected_before_any_transform_runs(self):
        with self.assertRaisesRegex(ValueError, "unresolved"):
            apply_transforms(
                self.config,
                [_Loose(), _CycleFirst(), _CycleSecond()],
            )

        self.assertEqual(_CycleFirst.num_contributions, 1)
        self.assertEqual(_CycleSecond.num_contributions, 1)
        self.assertEqual(_Record.order, [])


class TestAtomicApplication(unittest.TestCase):
    def test_a_failure_leaves_the_caller_config_untouched(self):
        config = _llama3_cp_ready()
        config.parallelism.context_parallel_degree = 1
        attention = config.model.layers[0].attention
        before = attention.inner_attention.block_size

        with self.assertRaisesRegex(ValueError, "boom"):
            apply_transforms(config, [_Boom()])

        self.assertEqual(attention.inner_attention.block_size, before)

    def test_the_caller_config_is_not_the_returned_one(self):
        config = _llama3_cp_ready()
        result = apply_transforms(
            config,
            [
                ContextParallelTransform(
                    inner_attention_map={
                        FlexInnerAttention: AllGatherKVFlexInnerAttention
                    }
                )
            ],
        )
        self.assertIsNot(result, config)
        original = config.model.layers[0].attention.inner_attention
        self.assertNotIsInstance(original, AllGatherKVFlexInnerAttention.Config)


class TestTransformModel(unittest.TestCase):
    """The primitive runs on a model config alone, with no trainer config."""

    @staticmethod
    def _spec():
        from torchtitan.models.llama3 import build_model_config

        return build_model_config(
            "debugmodel", attn_backend="flex", parallelism=ParallelismConfig()
        )

    def test_rewrites_a_bare_model_config(self):
        model_config = self._spec()
        model_config = transform_model_config_(
            model_config,
            [
                ContextParallelTransform(
                    inner_attention_map={
                        FlexInnerAttention: AllGatherKVFlexInnerAttention
                    }
                )
            ],
        )
        inner = model_config.layers[0].attention.inner_attention
        self.assertIsInstance(inner, AllGatherKVFlexInnerAttention.Config)

    def test_does_not_validate(self):
        """A CP kernel without a CP degree passes here and fails in the trainer.

        Validation is the caller's job, so RL and ``build_model_config`` can rewrite
        a model config that no ``Trainer.Config`` owns yet.
        """
        model_config = self._spec()
        transform_model_config_(
            model_config,
            [
                ContextParallelTransform(
                    inner_attention_map={
                        FlexInnerAttention: AllGatherKVFlexInnerAttention
                    }
                )
            ],
        )

    def test_orders_transforms(self):
        _Record.order = []
        transform_model_config_(
            self._spec(),
            [_Third(), _First(), _Second()],
        )
        self.assertEqual(_Record.order, ["_First", "_Second", "_Third"])

    def test_token_dispatcher_transform_sets_ep_buffer_capacity(self):
        from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel

        config = deepseek_v3_debugmodel(
            parallelism=ParallelismConfig(
                expert_parallel_degree=2, tensor_parallel_degree=2
            )
        )
        transformed = apply_transforms(
            config,
            [
                TokenDispatcherTransform(
                    dispatcher=DeepEPTokenDispatcher, num_max_tokens_per_rank=128
                )
            ],
        )

        dispatchers = [
            routed_experts.token_dispatcher
            for _, routed_experts, _, _ in transformed.model.traverse(
                RoutedExperts.Config
            )
        ]
        self.assertTrue(dispatchers)
        for dispatcher in dispatchers:
            self.assertIsInstance(dispatcher, DeepEPTokenDispatcher.Config)
            self.assertEqual(dispatcher.num_max_tokens_per_rank, 128)

    def test_token_dispatcher_transform_validates_ep_buffer_capacity(self):
        with self.assertRaisesRegex(ValueError, "num_max_tokens_per_rank"):
            TokenDispatcherTransform(dispatcher=DeepEPTokenDispatcher)
        with self.assertRaisesRegex(ValueError, "does not take"):
            TokenDispatcherTransform(
                dispatcher=AllToAllTokenDispatcher, num_max_tokens_per_rank=128
            )

    def test_swap_keeps_the_tuning_of_the_kernel_it_replaces(self):
        config = _llama3_cp_ready()
        tuned = config.model.layers[0].attention.inner_attention
        tuned.block_size = (256, 128)
        tuned.kernel_options = {"BACKEND": "FLASH"}

        result = apply_transforms(
            config,
            [
                ContextParallelTransform(
                    inner_attention_map={
                        FlexInnerAttention: AllGatherKVFlexInnerAttention
                    }
                )
            ],
        )

        swapped = result.model.layers[0].attention.inner_attention
        self.assertIsInstance(swapped, AllGatherKVFlexInnerAttention.Config)
        self.assertEqual(swapped.block_size, (256, 128))
        self.assertEqual(swapped.kernel_options, {"BACKEND": "FLASH"})

    def test_rejects_a_kernel_that_is_not_context_parallel(self):
        with self.assertRaisesRegex(ValueError, "must inherit CPInnerAttention"):
            ContextParallelTransform(
                inner_attention_map={FlexInnerAttention: FlexInnerAttention}
            )

    def test_preserves_gpt_oss_sliding_window_backend(self):
        from torchtitan.models.gpt_oss import build_model_config

        model = build_model_config(
            "debugmodel",
            seq_len=128,
            attn_backend="flex",
            parallelism=ParallelismConfig(),
        )
        self.assertIsInstance(
            model.layers[0].attention.inner_attention,
            SlidingWindowFlexInnerAttention.Config,
        )
        self.assertIsInstance(
            model.layers[1].attention.inner_attention,
            FlexInnerAttention.Config,
        )

        ContextParallelTransform(
            inner_attention_map={
                FlexInnerAttention: AllGatherKVFlexInnerAttention,
                SlidingWindowFlexInnerAttention: (
                    AllGatherKVSlidingWindowFlexInnerAttention
                ),
            }
        ).transform(model)

        self.assertIsInstance(
            model.layers[0].attention.inner_attention,
            AllGatherKVSlidingWindowFlexInnerAttention.Config,
        )
        self.assertIsInstance(
            model.layers[1].attention.inner_attention,
            AllGatherKVFlexInnerAttention.Config,
        )

    def test_rejects_missing_attention_backend_override(self):
        from torchtitan.models.gpt_oss import build_model_config

        model = build_model_config(
            "debugmodel",
            seq_len=128,
            attn_backend="flex",
            parallelism=ParallelismConfig(),
        )
        transform = ContextParallelTransform(
            inner_attention_map={FlexInnerAttention: AllGatherKVFlexInnerAttention}
        )

        with self.assertRaisesRegex(
            ValueError,
            "No CP inner attention configured for SlidingWindowFlexInnerAttention",
        ):
            transform.transform(model)

    def test_preserves_muse_glimmer_sliding_window_backend(self):
        from torchtitan.models.muse_glimmer import build_model_config

        for attn_backend, transform, expected_backends in (
            (
                "flex",
                ContextParallelTransform(
                    inner_attention_map={
                        FlexInnerAttention: AllGatherKVFlexInnerAttention,
                        SlidingWindowFlexInnerAttention: (
                            AllGatherKVSlidingWindowFlexInnerAttention
                        ),
                    }
                ),
                {
                    AllGatherKVFlexInnerAttention.Config,
                    AllGatherKVSlidingWindowFlexInnerAttention.Config,
                },
            ),
            (
                "flex",
                ContextParallelTransform(
                    inner_attention_map={
                        FlexInnerAttention: UlyssesFlexInnerAttention,
                        SlidingWindowFlexInnerAttention: (
                            UlyssesSlidingWindowFlexInnerAttention
                        ),
                    }
                ),
                {
                    UlyssesFlexInnerAttention.Config,
                    UlyssesSlidingWindowFlexInnerAttention.Config,
                },
            ),
            (
                "varlen",
                ContextParallelTransform(
                    inner_attention_map={
                        VarlenInnerAttention: AllGatherKVVarlenInnerAttention,
                        SlidingWindowVarlenInnerAttention: (
                            AllGatherKVSlidingWindowVarlenInnerAttention
                        ),
                    }
                ),
                {
                    AllGatherKVVarlenInnerAttention.Config,
                    AllGatherKVSlidingWindowVarlenInnerAttention.Config,
                },
            ),
        ):
            model = build_model_config(
                "debugmodel",
                attn_backend=attn_backend,
                seq_len=128,
                parallelism=ParallelismConfig(),
            )
            self.assertEqual(
                {type(layer.attention.inner_attention) for layer in model.layers},
                (
                    {FlexInnerAttention.Config, SlidingWindowFlexInnerAttention.Config}
                    if attn_backend == "flex"
                    else {
                        VarlenInnerAttention.Config,
                        SlidingWindowVarlenInnerAttention.Config,
                    }
                ),
            )

            transform.transform(model)

            self.assertEqual(
                {type(layer.attention.inner_attention) for layer in model.layers},
                expected_backends,
            )

    def test_transforms_nested_kda_backend(self):
        from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
        from torchtitan.models.common.attention.kda import InnerKDA, KDA
        from torchtitan.models.kimi_k3 import build_model_config, KimiK3MultimodalModel

        model = build_model_config(
            "debugmodel_mm",
            attn_backend="flex",
            seq_len=128,
            parallelism=ParallelismConfig(),
        )

        ContextParallelTransform(
            inner_attention_map={
                MLAAttention: AllGatherKVMLAFlexAttention,
                InnerKDA: ContextParallelInnerKDA,
            }
        ).transform(model)

        assert isinstance(model, KimiK3MultimodalModel.Config)
        self.assertIsInstance(
            model.vision_encoder.block.attn.inner_attention,
            FlexInnerAttention.Config,
        )
        for layer in model.layers:
            if not isinstance(layer.attention, KDA.Config):
                self.assertIsInstance(
                    layer.attention.inner_attention,
                    AllGatherKVMLAFlexAttention.Config,
                )
            else:
                self.assertIsInstance(
                    layer.attention.inner_attention,
                    ContextParallelInnerKDA.Config,
                )

    def test_mla_projection_sharding_matches_cp_backend(self):
        @dataclass(kw_only=True, slots=True)
        class ModelConfig(Module.Config):
            layers: list[Attention.Config]
            mtp_layers: list[Attention.Config]

        for backend, cp in (
            (AllGatherKVMLAFlexAttention, spmd.R),
            (UlyssesMLAAttention, spmd.S(0)),
        ):
            with self.subTest(backend=backend.__name__):
                original_sharding = mla_kv_projection_sharding_config(cp=spmd.S(0))
                original_projection = Linear.Config(
                    in_features=32,
                    out_features=128,
                    sharding_config=original_sharding,
                )
                original_attention = MLAAttention.Config(
                    wkv_b=original_projection,
                    packed_kv_head_dim=32,
                    inner_attention=FlexInnerAttention.Config(),
                )
                model = ModelConfig(
                    layers=[
                        Attention.Config(n_heads=4, inner_attention=original_attention)
                    ],
                    mtp_layers=[
                        Attention.Config(n_heads=4, inner_attention=original_attention)
                    ],
                )
                ContextParallelTransform(
                    inner_attention_map={MLAAttention: backend}
                ).transform(model)

                for attention in model.layers + model.mtp_layers:
                    converted = attention.inner_attention
                    self.assertIsInstance(converted, backend.Config)
                    self.assertIsNot(converted.wkv_b, original_projection)
                    self.assertEqual(
                        converted.wkv_b,
                        replace(
                            original_projection,
                            sharding_config=mla_kv_projection_sharding_config(cp=cp),
                        ),
                    )
                self.assertIs(original_attention.wkv_b, original_projection)
                self.assertEqual(
                    original_projection.sharding_config,
                    mla_kv_projection_sharding_config(cp=spmd.S(0)),
                )

    def test_transforms_mtp_layers(self):
        from torchtitan.models.common.mtp import MTPDecoder
        from torchtitan_recipes.tests.models.deepseek_v3 import (
            deepseek_v3_debugmodel_mtp,
        )

        model = deepseek_v3_debugmodel_mtp(attn_backend="flex").model
        assert isinstance(model, MTPDecoder.Config)

        ContextParallelTransform(
            inner_attention_map={
                MLAAttention: AllGatherKVMLAFlexAttention,
            }
        ).transform(model)

        for layers in (model.layers, model.mtp_layers):
            self.assertTrue(layers)
            for layer in layers:
                self.assertIsInstance(
                    layer.attention.inner_attention,
                    AllGatherKVMLAFlexAttention.Config,
                )

    def test_lora_runs_after_context_parallelism(self):
        config = _llama3_cp_ready()

        result = apply_transforms(
            config,
            [
                LoRATransform(
                    rank=2,
                    alpha=4.0,
                    target_modules=["wqkv", "wo"],
                ),
                ContextParallelTransform(
                    inner_attention_map={
                        FlexInnerAttention: AllGatherKVFlexInnerAttention
                    }
                ),
            ],
        )

        inner = result.model.layers[0].attention.inner_attention
        self.assertIsInstance(inner, AllGatherKVFlexInnerAttention.Config)

        model = result.model.build()
        trainable = {
            name for name, param in model.named_parameters() if param.requires_grad
        }
        self.assertTrue(trainable)
        self.assertTrue(all("lora_a" in name or "lora_b" in name for name in trainable))


class TestAsyncTensorParallelTransform(unittest.TestCase):
    @staticmethod
    def _model_config():
        from torchtitan.models.llama3 import build_model_config

        return build_model_config("debugmodel", parallelism=ParallelismConfig())

    def test_replaces_all_parallel_linear_roles(self):
        model = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(self._model_config())

        for layer in model.layers:
            self.assertIsInstance(
                layer.attention.qkv_linear.wqkv, AsyncColumnParallelLinear.Config
            )
            self.assertIsInstance(layer.attention.wo, AsyncRowParallelLinear.Config)
            self.assertIsInstance(
                layer.feed_forward.w13, AsyncColumnParallelLinear.Config
            )
            self.assertIsInstance(layer.feed_forward.w2, AsyncRowParallelLinear.Config)

    def test_inplace_wgrad_accum_requires_explicit_opt_out(self):
        # Switching to async TP must not silently drop in-place WGRAD accumulation.
        model = self._model_config()
        with self.assertRaisesRegex(ValueError, "disable_inplace_wgrad_accum=True"):
            AsyncTensorParallelTransform(enable_sequence_parallel=True).transform(model)
        # The check runs before any conversion.
        self.assertNotIsInstance(
            model.layers[0].feed_forward.w2, AsyncRowParallelLinear.Config
        )

        model = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(model)
        self.assertFalse(model.layers[0].feed_forward.w2.inplace_wgrad_accum)
        self.assertFalse(model.layers[0].attention.qkv_linear.wqkv.inplace_wgrad_accum)

    def test_training_config_requires_tp_with_sequence_parallelism(self):
        # Async modules without TP used to warn and run the synchronous path.
        from torchtitan.config import DebugConfig, TrainingConfig
        from torchtitan.config.validation import validate_model_training_config

        def validate(parallelism: ParallelismConfig) -> None:
            validate_model_training_config(
                model,
                parallelism=parallelism,
                training=TrainingConfig(disable_accelerator_graphs=True),
                debug=DebugConfig(),
                activation_remat=None,
                max_num_documents=None,
            )

        model = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(self._model_config())
        for parallelism in (
            ParallelismConfig(),
            ParallelismConfig(tensor_parallel_degree=2, enable_sequence_parallel=False),
        ):
            with self.assertRaisesRegex(ValueError, "uses async tensor parallelism"):
                validate(parallelism)
        validate(ParallelismConfig(tensor_parallel_degree=2))

    def test_owner_that_gathers_itself_rejects_fused_gather(self):
        # KimiDSAAttention's indexer reads the gathered input, so it keeps its
        # own gather: the transform skips it, and placing the fused gather on it
        # by hand would be silently ignored, so validation rejects it.
        from torchtitan.config import DebugConfig, TrainingConfig
        from torchtitan.config.validation import validate_model_training_config
        from torchtitan.models.kimi_k3.dsa import KimiDSAAttention
        from torchtitan.models.kimi_k3_1 import build_model_config

        parallelism = ParallelismConfig(
            tensor_parallel_degree=2, expert_parallel_degree=2
        )
        model = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(build_model_config("debugmodel", parallelism=parallelism))

        def validate() -> None:
            validate_model_training_config(
                model,
                parallelism=parallelism,
                training=TrainingConfig(disable_accelerator_graphs=True),
                debug=DebugConfig(),
                activation_remat=None,
                max_num_documents=None,
            )

        validate()
        dsa_layers = [
            layer
            for layer in model.layers
            if isinstance(layer.attention, KimiDSAAttention.Config)
        ]
        self.assertTrue(dsa_layers)
        for layer in dsa_layers:
            self.assertIs(
                type(layer.attention.input_projections),
                SharedInputProjections.Config,
            )
        dsa_layers[0].attention.input_projections = AsyncSharedInputProjections.Config()
        with self.assertRaisesRegex(ValueError, "gathers its TP input itself"):
            validate()

    def test_sequence_parallel_disabled_raises(self):
        with self.assertRaisesRegex(
            ValueError,
            "requires sequence parallelism",
        ):
            AsyncTensorParallelTransform(
                enable_sequence_parallel=False, disable_inplace_wgrad_accum=True
            ).transform(self._model_config())

    def test_shared_expert_transforms_only_collective_owning_projection(self):
        from torchtitan.models.deepseek_v3 import build_model_config

        model = build_model_config("debugmodel", parallelism=ParallelismConfig())
        moe = model.layers[1].feed_forward
        assert moe is not None and moe.shared_experts is not None

        transformed = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(model)
        transformed_moe = transformed.layers[1].feed_forward
        assert transformed_moe is not None
        config = transformed_moe.shared_experts
        assert config is not None

        self.assertIs(type(config.w13), AsyncColumnParallelLinear.Config)
        self.assertIs(type(config.w2), AsyncRowParallelLinear.Config)

    def test_fuses_shared_input_gathers_with_their_projections(self):
        # KDA and MLA gather their input once for several plain Linears; async
        # TP must fuse those too, or they keep the whole gathered input.
        from torchtitan.models.kimi_k3 import build_model_config

        model = build_model_config("debugmodel", parallelism=ParallelismConfig())
        with self.assertRaisesRegex(ValueError, "disable_inplace_wgrad_accum=True"):
            AsyncTensorParallelTransform(enable_sequence_parallel=True).transform(
                copy.deepcopy(model)
            )

        transformed = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(copy.deepcopy(model))
        for layer in transformed.layers:
            attention = layer.attention
            self.assertIs(
                type(attention.input_projections), AsyncSharedInputProjections.Config
            )
            for name in attention._owner.input_projection_names:
                self.assertFalse(getattr(attention, name).inplace_wgrad_accum)

        # A projection that owns its own collective cannot join the fused gather.
        kda = model.layers[0].attention
        assert type(kda.input_projections) is SharedInputProjections.Config
        kda.beta = ColumnParallelLinear.Config(
            in_features=kda.beta.in_features, out_features=kda.beta.out_features
        )
        with self.assertRaisesRegex(ValueError, "layers.0.attention.beta"):
            AsyncTensorParallelTransform(
                enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
            ).transform(model)

    def test_muse_glimmer_shared_input_projections_are_plain_linears(self):
        from torchtitan.models.muse_glimmer import MODEL_FLAVORS

        build_config, max_context_length = MODEL_FLAVORS["debugmodel"]
        model = build_config(
            attn_backend="flex",
            seq_len=max_context_length,
            parallelism=ParallelismConfig(),
        )
        attention = model.layers[0].attention

        self.assertIs(type(attention.qkv_linear.wqkv), Linear.Config)
        self.assertIs(type(attention.o_gate), Linear.Config)
        self.assertIsInstance(attention.wo, RowParallelLinear.Config)

        transformed = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(model)
        attention = transformed.layers[0].attention
        self.assertIs(type(attention.qkv_linear.wqkv), Linear.Config)
        self.assertIs(type(attention.o_gate), Linear.Config)
        self.assertIsInstance(attention.wo, AsyncRowParallelLinear.Config)

    def test_gpt_oss_biased_output_projection_uses_async_row_parallel(self):
        from torchtitan.models.gpt_oss import build_model_config

        model = build_model_config(
            "debugmodel",
            seq_len=128,
            attn_backend="flex",
            parallelism=ParallelismConfig(),
        )
        self.assertIs(type(model.layers[0].attention.wo), RowParallelLinear.Config)
        self.assertTrue(model.layers[0].attention.wo.bias)

        transformed = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(model)

        self.assertIs(
            type(transformed.layers[0].attention.wo),
            AsyncRowParallelLinear.Config,
        )
        self.assertTrue(transformed.layers[0].attention.wo.bias)

    def test_async_transform_skips_projection_subclasses(self):
        config = copy.deepcopy(self._model_config().layers[0].feed_forward)
        config.w13 = _ConvertedLinear.Config(
            in_features=config.w13.in_features,
            out_features=config.w13.out_features,
            num_linears=config.w13.num_linears,
            param_init=config.w13.param_init,
        )

        transformed = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(config)

        self.assertIs(type(transformed.w13), _ConvertedLinear.Config)
        self.assertIs(type(transformed.w2), AsyncRowParallelLinear.Config)

    def test_async_transform_conflicts_with_lora(self):
        config = self._model_config()

        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            transform_model_config_(
                config,
                [
                    AsyncTensorParallelTransform(
                        enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
                    ),
                    LoRATransform(),
                ],
            )


class _RecordedQuantization(QuantizationTransform):
    def transform(self, model):
        _Record.order.append("quantization")
        return model


class _RecordedLoRA(LoRATransform):
    def transform(self, model):
        _Record.order.append("lora")
        return model


class _StandInQuantizedLinear(Linear):
    """Stands in for a quantized Linear such as MXFP8Linear, which needs torchao
    and an SM100 GPU."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        pass


@dataclass(kw_only=True, slots=True)
class _StandInLinearQuantization(QuantizationTransform):
    """Converts the stock projection configs whose FQN contains one of ``fqns``,
    as MXFP8LinearTransform does."""

    fqns: list[str] = field(default_factory=list)

    def transform(self, model):
        stock_config_types = (
            Linear.Config,
            ColumnParallelLinear.Config,
            RowParallelLinear.Config,
        )
        targets = [
            entry
            for entry in model.traverse(Linear.Config)
            if type(entry[1]) in stock_config_types
            and any(target_fqn in entry[0] for target_fqn in self.fqns)
        ]
        for _fqn, config, parent, attr in targets:
            new_config = _StandInQuantizedLinear.Config(
                **{f.name: getattr(config, f.name) for f in fields(Linear.Config)}
            )
            if isinstance(parent, list):
                parent[attr] = new_config
            else:
                setattr(parent, attr, new_config)
        return model


class TestQuantizationAndLMHeadRelations(unittest.TestCase):
    @staticmethod
    def _model_config():
        from torchtitan.models.llama3 import build_model_config

        return build_model_config("debugmodel", parallelism=ParallelismConfig())

    def test_quantization_runs_before_lora(self):
        _Record.order = []

        transform_model_config_(
            self._model_config(), [_RecordedLoRA(), _RecordedQuantization()]
        )

        self.assertEqual(_Record.order, ["quantization", "lora"])

    def test_fp32_lm_head_runs_before_lora(self):
        # After LoRA, lm_head is a frozen subclass of Linear.Config, which
        # LMHeadFP32OutputTransform rejects.
        model = transform_model_config_(
            self._model_config(),
            [
                LoRATransform(rank=2, alpha=4.0, target_modules=["wqkv", "wo"]),
                LMHeadFP32OutputTransform(),
            ],
        )

        self.assertIsInstance(model.lm_head, HiMidLoLinear.Config)

    def test_quantization_composes_with_fp32_lm_head(self):
        quantization = _StandInLinearQuantization(fqns=["layers."])
        for transforms in (
            [LMHeadFP32OutputTransform(), quantization],
            [quantization, LMHeadFP32OutputTransform()],
        ):
            model = transform_model_config_(self._model_config(), transforms)

            self.assertIsInstance(model.lm_head, HiMidLoLinear.Config)
            layer_linears = [
                linear_config
                for fqn, linear_config, _, _ in model.traverse(Linear.Config)
                if fqn.startswith("layers.")
            ]
            self.assertTrue(layer_linears)
            for linear_config in layer_linears:
                self.assertIsInstance(linear_config, _StandInQuantizedLinear.Config)

    def test_fp32_lm_head_rejects_a_quantized_lm_head(self):
        # Quantization runs first in either order, so the lm_head transform
        # finds the quantized lm_head.
        quantization = _StandInLinearQuantization(fqns=["lm_head"])
        for transforms in (
            [LMHeadFP32OutputTransform(), quantization],
            [quantization, LMHeadFP32OutputTransform()],
        ):
            with self.assertRaisesRegex(
                ValueError, "is a _StandInQuantizedLinear.Config"
            ):
                transform_model_config_(self._model_config(), transforms)

    def test_dense_quantization_conflicts_with_async_tensor_parallel(self):
        for quantization in (MXFP8LinearTransform(), NVFP4LinearTransform()):
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                transform_model_config_(
                    self._model_config(),
                    [
                        AsyncTensorParallelTransform(
                            enable_sequence_parallel=True,
                            disable_inplace_wgrad_accum=True,
                        ),
                        quantization,
                    ],
                )


if __name__ == "__main__":
    unittest.main()
