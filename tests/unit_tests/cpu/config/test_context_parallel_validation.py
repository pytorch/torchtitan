# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import inspect
import unittest
from dataclasses import dataclass, replace
from unittest import mock

from torchtitan.config.transform import ContextParallelTransform
from torchtitan.distributed.context_parallel import ContextParallelLoadBalancer
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    InnerAttention,
    LinearAttention,
    MLAAttention,
    VarlenInnerAttention,
)


class TestDecoderConfigCpValidation(unittest.TestCase):
    """``Trainer.Config.__post_init__`` applies the CP gates at config time."""

    @staticmethod
    def _config(*, cp: int, varlen: bool = False, cp_kernel: bool = False):
        from torchtitan.models.common.attention.cp_attention import (
            AllGatherKVFlexInnerAttention,
        )
        from torchtitan_recipes.tests.models.llama3 import (
            llama3_debugmodel,
            llama3_debugmodel_varlen_attn,
        )

        config = (
            llama3_debugmodel_varlen_attn(seq_len=512)
            if varlen
            else llama3_debugmodel(seq_len=512, attn_backend="flex")
        )
        if cp_kernel:
            # Apply the transform without its final validation.
            ContextParallelTransform(
                inner_attention_map={FlexInnerAttention: AllGatherKVFlexInnerAttention}
            ).transform(config.model)
        config.parallelism.context_parallel_degree = cp
        return config

    def test_allows_cp_kernel(self):
        config = self._config(cp=2, cp_kernel=True)
        config.__post_init__()

    def test_contiguous_cp_requires_divisibility_by_cp_only(self):
        config = self._config(cp=2, cp_kernel=True)
        config.parallelism.context_parallel_load_balancer = None
        config.training.num_tokens_per_microbatch_per_dp_rank = 6
        config.__post_init__()

    def test_ptrr_cp_requires_divisibility_by_cp_only(self):
        from torchtitan.distributed.context_parallel import (
            PTRRFlexAttentionCPLoadBalancer,
        )

        config = self._config(cp=2, cp_kernel=True)
        config.parallelism.context_parallel_load_balancer = (
            PTRRFlexAttentionCPLoadBalancer.Config()
        )
        config.training.num_tokens_per_microbatch_per_dp_rank = 6
        config.__post_init__()

    def test_allows_plain_flex_without_cp(self):
        config = self._config(cp=1)
        config.__post_init__()

    def test_load_balancer_compatibility(self):
        from torchtitan.distributed.context_parallel import (
            HeadTailCPLoadBalancer,
            PTRRFlexAttentionCPLoadBalancer,
        )
        from torchtitan.models.common.attention.cp_attention import (
            AllGatherKVSlidingWindowFlexInnerAttention,
            AllGatherKVSlidingWindowVarlenInnerAttention,
            AllGatherKVVarlenInnerAttention,
            SelectiveGatherKVSlidingWindowVarlenInnerAttention,
        )

        sliding_flex = AllGatherKVSlidingWindowFlexInnerAttention.Config(
            sliding_window_size=128
        )
        full_varlen = AllGatherKVVarlenInnerAttention.Config()
        sliding_varlen = AllGatherKVSlidingWindowVarlenInnerAttention.Config(
            sliding_window_size=128
        )
        selective_varlen = SelectiveGatherKVSlidingWindowVarlenInnerAttention.Config(
            sliding_window_size=128
        )
        head_tail = HeadTailCPLoadBalancer.Config()
        ptrr = PTRRFlexAttentionCPLoadBalancer.Config()
        for backend, load_balancer, should_raise in (
            (sliding_flex, head_tail, False),
            (sliding_flex, ptrr, False),
            (full_varlen, head_tail, False),
            (full_varlen, ptrr, True),
            (sliding_varlen, head_tail, False),
            (sliding_varlen, ptrr, True),
            (selective_varlen, head_tail, False),
            (selective_varlen, ptrr, True),
            (selective_varlen, None, False),
        ):
            with self.subTest(backend=backend, load_balancer=load_balancer):
                config = self._config(
                    cp=2, varlen=isinstance(backend, VarlenInnerAttention.Config)
                )
                for layer in config.model.layers:
                    layer.attention.inner_attention = replace(
                        backend,
                        sharding_config=layer.attention.inner_attention.sharding_config,
                    )
                config.parallelism.context_parallel_load_balancer = load_balancer
                self.assertEqual(
                    config.model.first_full_attention is not None,
                    backend.is_full_attention,
                )
                if should_raise:
                    with self.assertRaisesRegex(ValueError, "does not support"):
                        config.__post_init__()
                else:
                    config.__post_init__()

    def test_hybrid_linear_attention_requires_cp_transform(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.config.validation import validate_context_parallel
        from torchtitan.distributed.context_parallel import (
            HeadTailCPLoadBalancer,
            PTRRFlexAttentionCPLoadBalancer,
        )
        from torchtitan.models.common.attention.cp_attention import (
            AllGatherKVFlexInnerAttention,
        )
        from torchtitan.models.common.attention.cp_gdn import ContextParallelInnerGDN
        from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
        from torchtitan.models.common.attention.cp_mla import (
            AllGatherKVMLAFlexAttention,
        )
        from torchtitan.models.common.attention.gdn import InnerGDN
        from torchtitan.models.common.attention.kda import InnerKDA

        for name, linear, cp_linear in (
            ("qwen3_5", InnerGDN, ContextParallelInnerGDN),
            ("kimi_k3", InnerKDA, ContextParallelInnerKDA),
        ):
            with self.subTest(model=name):
                module = importlib.import_module(f"torchtitan.models.{name}")
                model = module.build_model_config(
                    "debugmodel", attn_backend="flex", parallelism=ParallelismConfig()
                )
                parallelism = ParallelismConfig(context_parallel_degree=2)
                ContextParallelTransform(
                    inner_attention_map={
                        FlexInnerAttention: AllGatherKVFlexInnerAttention,
                        MLAAttention: AllGatherKVMLAFlexAttention,
                        linear: cp_linear,
                    }
                ).transform(model)
                validate_context_parallel(model, parallelism)
                validate_context_parallel(
                    model,
                    replace(
                        parallelism,
                        context_parallel_load_balancer=HeadTailCPLoadBalancer.Config(),
                    ),
                )
                with self.assertRaisesRegex(ValueError, "does not support PTRR"):
                    validate_context_parallel(
                        model,
                        replace(
                            parallelism,
                            context_parallel_load_balancer=(
                                PTRRFlexAttentionCPLoadBalancer.Config()
                            ),
                        ),
                    )
                linear_attention = next(
                    layer.attention
                    for layer in model.layers
                    if isinstance(layer.attention, LinearAttention.Config)
                )
                plain_model = module.build_model_config(
                    "debugmodel", attn_backend="flex", parallelism=ParallelismConfig()
                )
                linear_attention.inner_attention = next(
                    layer.attention.inner_attention
                    for layer in plain_model.layers
                    if isinstance(layer.attention, LinearAttention.Config)
                )
                with self.assertRaisesRegex(ValueError, "CPInnerAttention"):
                    validate_context_parallel(model, parallelism)

    def test_rejects_cp_kernel_without_cp(self):
        config = self._config(cp=1, cp_kernel=True)
        with self.assertRaisesRegex(ValueError, "context parallel degree is 1"):
            config.__post_init__()

    def test_rejects_plain_flex_cp(self):
        config = self._config(cp=2)
        with self.assertRaisesRegex(ValueError, "AllGatherKVFlexInnerAttention"):
            config.__post_init__()

    def test_rejects_varlen_cp(self):
        config = self._config(cp=2, varlen=True)
        with self.assertRaisesRegex(ValueError, "CPInnerAttention"):
            config.__post_init__()

    def test_rejects_an_unrecognized_kernel_cp(self):
        class LocalOnlyAttention(InnerAttention):
            @dataclass(kw_only=True, slots=True)
            class Config(InnerAttention.Config):
                pass

        config = self._config(cp=2)
        for layer in config.model.layers:
            layer.attention.inner_attention = LocalOnlyAttention.Config()
        with self.assertRaisesRegex(ValueError, "CPInnerAttention"):
            config.__post_init__()


class TestUlyssesConfigValidation(unittest.TestCase):
    """Validate Ulysses configuration requirements."""

    @staticmethod
    def _config(
        *,
        cp: int = 2,
        tp: int = 1,
        load_balancer: ContextParallelLoadBalancer.Config | None = None,
        n_heads: int | None = None,
        n_kv_heads: int | None = None,
    ):
        from torchtitan.models.common.attention.cp_attention import (
            UlyssesFlexInnerAttention,
        )
        from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

        config = llama3_debugmodel(seq_len=512, attn_backend="flex")
        attention = config.model.layers[0].attention
        if n_heads is not None:
            attention.n_heads = n_heads
        if n_kv_heads is not None:
            attention.n_kv_heads = n_kv_heads
        ContextParallelTransform(
            inner_attention_map={FlexInnerAttention: UlyssesFlexInnerAttention}
        ).transform(config.model)
        config.parallelism.context_parallel_degree = cp
        config.parallelism.tensor_parallel_degree = tp
        config.parallelism.context_parallel_load_balancer = load_balancer
        return config

    def test_allows_none_for_contiguous_sharding(self):
        config = self._config(load_balancer=None)
        config.__post_init__()

    def test_rejects_reordering_load_balancer(self):
        from torchtitan.distributed.context_parallel import HeadTailCPLoadBalancer

        config = self._config(load_balancer=HeadTailCPLoadBalancer.Config())
        with self.assertRaisesRegex(ValueError, "must be None"):
            config.__post_init__()

    def test_sliding_only_ignores_load_balancer_but_validates_heads(self):
        from torchtitan.distributed.context_parallel import HeadTailCPLoadBalancer
        from torchtitan.models.common.attention.cp_attention import (
            UlyssesSlidingWindowFlexInnerAttention,
        )
        from torchtitan.models.common.decoder import Decoder

        config = self._config(load_balancer=HeadTailCPLoadBalancer.Config())
        model = config.model
        assert isinstance(model, Decoder.Config)
        for layer in model.layers:
            layer.attention.inner_attention = (
                UlyssesSlidingWindowFlexInnerAttention.Config(sliding_window_size=128)
            )
        self.assertIsNone(model.first_full_attention)
        config.__post_init__()

        model.layers[0].attention.n_heads = 3
        with self.assertRaisesRegex(ValueError, r"n_heads \(3\)"):
            config.__post_init__()

    def test_rejects_unknown_load_balancer(self):
        class OtherLoadBalancer(ContextParallelLoadBalancer):
            @dataclass(kw_only=True, slots=True)
            class Config(ContextParallelLoadBalancer.Config):
                pass

        config = self._config(load_balancer=OtherLoadBalancer.Config())
        with self.assertRaisesRegex(ValueError, "must be None"):
            config.__post_init__()

    def test_allows_kv_heads_dividing_tp_times_cp(self):
        config = self._config(cp=4, tp=2, n_heads=16, n_kv_heads=4)
        config.__post_init__()

    def test_rejects_kv_heads_neither_dividing_nor_divisible_by_cp(self):
        config = self._config(cp=4, tp=1, n_heads=12, n_kv_heads=3)
        with self.assertRaisesRegex(ValueError, r"n_kv_heads \(3\)"):
            config.__post_init__()

    def test_rejects_kv_heads_indivisible_by_tp(self):
        # Qwen3.5 attention has no fused qkv_linear, so the generic TP check
        # does not reject n_kv_heads and only the Ulysses check can.
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.config.validation import validate_context_parallel
        from torchtitan.models.common.attention.cp_attention import (
            UlyssesFlexInnerAttention,
        )
        from torchtitan.models.common.attention.cp_gdn import ContextParallelInnerGDN
        from torchtitan.models.common.attention.gdn import InnerGDN
        from torchtitan.models.qwen3_5 import build_model_config

        model = build_model_config(
            "debugmodel", attn_backend="flex", parallelism=ParallelismConfig()
        )
        ContextParallelTransform(
            inner_attention_map={
                FlexInnerAttention: UlyssesFlexInnerAttention,
                InnerGDN: ContextParallelInnerGDN,
            }
        ).transform(model)
        for layer in model.layers:
            if hasattr(layer.attention, "n_kv_heads"):
                layer.attention.n_heads = 8
        parallelism = ParallelismConfig(
            context_parallel_degree=2,
            tensor_parallel_degree=4,
            context_parallel_load_balancer=None,
        )
        with self.assertRaisesRegex(
            ValueError, r"is divisible by tensor_parallel_degree\."
        ):
            validate_context_parallel(model, parallelism)

    def test_rejects_num_head_chunks_indivisible_into_local_key_heads(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.config.validation import validate_context_parallel
        from torchtitan.models.common.attention.cp_attention import (
            UlyssesFlexInnerAttention,
        )
        from torchtitan.models.common.attention.cp_gdn import ContextParallelInnerGDN
        from torchtitan.models.common.attention.gdn import InnerGDN
        from torchtitan.models.qwen3_5 import build_model_config

        model = build_model_config(
            "debugmodel", attn_backend="flex", parallelism=ParallelismConfig()
        )
        ContextParallelTransform(
            inner_attention_map={
                FlexInnerAttention: UlyssesFlexInnerAttention,
                InnerGDN: ContextParallelInnerGDN,
            }
        ).transform(model)
        for layer in model.layers:
            inner = layer.attention.inner_attention
            if isinstance(inner, ContextParallelInnerGDN.Config):
                inner.num_head_chunks = 4
        parallelism = ParallelismConfig(
            context_parallel_degree=2, context_parallel_load_balancer=None
        )
        with self.assertRaisesRegex(ValueError, r"num_head_chunks \(4\)"):
            validate_context_parallel(model, parallelism)

    def test_rejects_heads_indivisible_by_tp_times_cp(self):
        config = self._config(cp=8, tp=2, n_heads=8, n_kv_heads=8)
        with self.assertRaisesRegex(ValueError, r"n_heads \(8\)"):
            config.__post_init__()

    def test_allows_heads_divisible_by_tp_times_cp(self):
        config = self._config(cp=4, tp=2, n_heads=8, n_kv_heads=8)
        config.__post_init__()

    def test_allows_different_cp_backends_with_contiguous_sharding(self):
        from dataclasses import fields

        from torchtitan.models.common.attention.cp_attention import (
            AllGatherKVFlexInnerAttention,
            UlyssesFlexInnerAttention,
        )

        config = self._config(cp=2, tp=1)
        layer = config.model.layers[1]
        existing = layer.attention.inner_attention
        self.assertIsInstance(existing, UlyssesFlexInnerAttention.Config)
        layer.attention.inner_attention = AllGatherKVFlexInnerAttention.Config(
            **{f.name: getattr(existing, f.name) for f in fields(existing)}
        )
        config.__post_init__()


class TestGptOssUlysses(unittest.TestCase):
    def _parallelize(self, inner_attention):
        from types import SimpleNamespace

        from torchtitan.distributed.local_compile import LocalCompileConfig
        from torchtitan.models.gpt_oss.model import GptOssModel

        with self.assertRaisesRegex(NotImplementedError, "Ulysses CP"):
            GptOssModel.parallelize(
                SimpleNamespace(
                    config=SimpleNamespace(
                        layers=[
                            SimpleNamespace(
                                attention=SimpleNamespace(
                                    inner_attention=inner_attention.Config()
                                )
                            )
                        ]
                    )
                ),
                parallelism_context=SimpleNamespace(cp_enabled=True),
                precision=None,
                parallelism=None,
                local_compile=LocalCompileConfig(),
                activation_remat=None,
                dump_folder="",
            )

    def test_rejects_flex(self):
        from torchtitan.models.common.attention.cp_attention import (
            UlyssesFlexInnerAttention,
        )

        self._parallelize(UlyssesFlexInnerAttention)

    def test_rejects_varlen(self):
        from torchtitan.models.common.attention.cp_attention import (
            UlyssesVarlenInnerAttention,
        )

        self._parallelize(UlyssesVarlenInnerAttention)


class TestHeadDivisibility(unittest.TestCase):
    """Validate when CP adds to head sharding."""

    @staticmethod
    def _config(
        *, inner_attention=None, cp: int = 1, tp: int = 1, n_heads: int, n_kv_heads: int
    ):
        from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

        config = llama3_debugmodel(seq_len=512, attn_backend="flex")
        attention = config.model.layers[0].attention
        attention.n_heads = n_heads
        attention.n_kv_heads = n_kv_heads
        if inner_attention is not None:
            ContextParallelTransform(
                inner_attention_map={FlexInnerAttention: inner_attention}
            ).transform(config.model)
        config.parallelism.context_parallel_degree = cp
        config.parallelism.tensor_parallel_degree = tp
        config.parallelism.context_parallel_load_balancer = None
        return config

    def test_all_gather_cp_keeps_cp_out_of_the_divisor(self):
        from torchtitan.models.common.attention.cp_attention import (
            AllGatherKVFlexInnerAttention,
        )

        config = self._config(
            inner_attention=AllGatherKVFlexInnerAttention,
            cp=4,
            tp=1,
            n_heads=2,
            n_kv_heads=2,
        )
        config.__post_init__()


class TestMlaConfigCpValidation(unittest.TestCase):
    @staticmethod
    def _config():
        from torchtitan.models.common.attention.cp_mla import UlyssesMLAAttention
        from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel

        config = deepseek_v3_debugmodel(attn_backend="flex")
        ContextParallelTransform(
            inner_attention_map={MLAAttention: UlyssesMLAAttention}
        ).transform(config.model)
        config.parallelism.context_parallel_degree = 2
        config.parallelism.context_parallel_load_balancer = None
        return config

    def test_transforms_mla_without_transforming_its_kernel(self):
        from torchtitan.models.common.attention.cp_mla import UlyssesMLAAttention

        config = self._config()
        for layer in config.model.layers:
            mla = layer.attention.inner_attention
            self.assertIsInstance(mla, UlyssesMLAAttention.Config)
            self.assertIs(type(mla.inner_attention), FlexInnerAttention.Config)
        config.__post_init__()

    def test_rejects_ulysses_mla_without_cp(self):
        config = self._config()
        config.parallelism.context_parallel_degree = 1
        with self.assertRaisesRegex(ValueError, "context parallel degree is 1"):
            config.__post_init__()

    def test_rejects_transform_to_plain_mla(self):
        with self.assertRaisesRegex(ValueError, "CPInnerAttention"):
            ContextParallelTransform(inner_attention_map={MLAAttention: MLAAttention})

    def test_rejects_plain_mla_with_a_cp_kernel(self):
        from torchtitan.models.common.attention.cp_attention import (
            UlyssesFlexInnerAttention,
        )
        from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel

        config = deepseek_v3_debugmodel(attn_backend="flex")
        for layer in config.model.layers:
            layer.attention.inner_attention.inner_attention = (
                UlyssesFlexInnerAttention.Config()
            )
        config.parallelism.context_parallel_degree = 2
        with self.assertRaisesRegex(ValueError, "CPInnerAttention"):
            config.__post_init__()

    def test_rejects_ulysses_mla_head_count_indivisible_by_cp(self):
        config = self._config()
        config.model.layers[0].attention.n_heads = 3
        with self.assertRaisesRegex(ValueError, r"n_heads \(3\)"):
            config.__post_init__()

    def test_rejects_ulysses_mla_reordering(self):
        from torchtitan.distributed.context_parallel import HeadTailCPLoadBalancer

        config = self._config()
        config.parallelism.context_parallel_load_balancer = (
            HeadTailCPLoadBalancer.Config()
        )
        with self.assertRaisesRegex(ValueError, "must be None"):
            config.__post_init__()


class TestShippedCpRecipes(unittest.TestCase):
    """Validate every shipped CP recipe after construction."""

    _MODULES = (
        "torchtitan_recipes.models.muse_glimmer",
        "tests.integration_tests.models",
        "tests.integration_tests.features",
        "tests.integration_tests.h100",
    )

    @classmethod
    def _recipes(cls):
        for name in cls._MODULES:
            module = importlib.import_module(name)
            for fn_name, fn in vars(module).items():
                # build_*_list functions return test definitions, not configs.
                if fn_name.startswith(("_", "build_")) or not inspect.isfunction(fn):
                    continue
                # Include local functions that take no arguments.
                if fn.__module__ != name or inspect.signature(fn).parameters:
                    continue
                yield f"{name}.{fn_name}", fn

    def test_every_cp_recipe_passes_the_gate(self):
        checked = 0
        for name, fn in self._recipes():
            with mock.patch(
                "torchtitan.config.transform.quantization.has_cuda_capability",
                return_value=True,
            ):
                config = fn()
            if config.parallelism.context_parallel_degree == 1:
                continue
            with self.subTest(recipe=name):
                config.__post_init__()
            checked += 1
        # Ensure recipe discovery found at least one CP recipe.
        self.assertGreater(checked, 0)

    def test_allows_mtp_cp(self):
        from torchtitan.config.transform import apply_transforms
        from torchtitan.models.common.attention.cp_mla import (
            AllGatherKVMLAFlexAttention,
        )
        from torchtitan_recipes.tests.models.deepseek_v3 import (
            deepseek_v3_debugmodel_mtp,
        )

        config = deepseek_v3_debugmodel_mtp(attn_backend="flex")
        config.parallelism.context_parallel_degree = 2
        apply_transforms(
            config,
            [
                ContextParallelTransform(
                    inner_attention_map={MLAAttention: AllGatherKVMLAFlexAttention}
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
