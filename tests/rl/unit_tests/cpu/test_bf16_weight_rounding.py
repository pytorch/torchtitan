# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import torch
from torchtitan.config import PrecisionConfig
from torchtitan.models.base.module import Module
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.rl.trainer.trainer import (
    MirroredState,
    stochastic_round_to_bf16_,
    Trainer,
)


class BF16WeightRoundingTest(unittest.TestCase):
    def test_rounding_matches_adjacent_value_oracle_for_all_random_bits(self) -> None:
        # Enumerating every possible random bit pattern gives exact probabilities,
        # including sign, subnormal, and exponent-boundary cases.
        values = torch.tensor(
            [1.0 + 2**-9, -(1.0 + 2**-9), 1.0 - 2**-10, 2**-130, -(2**-130)]
        )
        draws = values.repeat(65536, 1)
        bits = torch.arange(65536, dtype=torch.int32).unsqueeze(1).expand_as(draws)
        nearest = values.bfloat16()
        lower = torch.where(
            nearest.float() <= values,
            nearest,
            torch.nextafter(nearest, torch.full_like(nearest, -float("inf"))),
        ).float()
        upper = torch.where(
            nearest.float() >= values,
            nearest,
            torch.nextafter(nearest, torch.full_like(nearest, float("inf"))),
        ).float()
        probability_upper = (values.double() - lower.double()) / (
            upper.double() - lower.double()
        )
        expected = torch.where(
            values >= 0,
            torch.where(bits >= 65536 * (1 - probability_upper), upper, lower),
            torch.where(bits < 65536 * probability_upper, upper, lower),
        )

        with patch("torchtitan.rl.trainer.trainer.torch.randint", return_value=bits):
            stochastic_round_to_bf16_(draws, generator=torch.Generator())

        self.assertTrue(torch.equal(draws, expected))
        self.assertTrue(torch.equal(draws, draws.bfloat16().float()))
        torch.testing.assert_close(
            draws.double().mean(dim=0), values.double(), rtol=0, atol=0
        )

    def test_stochastic_rounding_is_unbiased_and_preserves_exact_grid_values(
        self,
    ) -> None:
        values = torch.tensor([1.0 + 2**-9, -(1.0 + 2**-9), 0.0123, 1.0])
        draws = values.repeat(200_000, 1)
        stochastic_round_to_bf16_(draws, generator=torch.Generator().manual_seed(0))

        self.assertTrue(torch.equal(draws, draws.bfloat16().float()))
        torch.testing.assert_close(draws.mean(dim=0), values, rtol=1e-4, atol=0)
        self.assertTrue(torch.all(draws[:, 3] == 1.0))
        exact = torch.tensor(
            [0.0, -0.0, 1.0, -1.0, 2**-133, -(2**-133), float("inf"), -float("inf")]
        )
        original_bits = exact.view(torch.int32).clone()
        stochastic_round_to_bf16_(exact, generator=torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(exact.view(torch.int32), original_bits))

    def test_copy_noise_depends_on_seed_policy_version_and_canonical_fqn(self) -> None:
        def copies(names, *, step=1, seed=0, wrapped=False):
            trainer = object.__new__(Trainer)
            model = Module()
            for name in names:
                model.register_parameter(
                    name, torch.nn.Parameter(torch.full((64,), 1.0 + 2**-8))
                )
            if wrapped:
                wrapper = Module()
                wrapper._checkpoint_wrapped_module = model
                model = wrapper
            trainer.engine = SimpleNamespace(
                model_parts=[model], num_completed_steps=step
            )
            trainer.config = SimpleNamespace(debug=SimpleNamespace(seed=seed))
            params = trainer._rounded_params()
            trainer._master_weights = {
                name: torch.empty_like(param) for name, param in params.items()
            }
            trainer._save_master_and_write_rounded_copy(params)
            return {name: param.detach().clone() for name, param in params.items()}

        rng_state = torch.random.get_rng_state()
        first = copies(["first", "second"])
        self.assertFalse(torch.equal(first["first"], first["second"]))
        self.assertFalse(
            torch.equal(first["first"], copies(["first"], step=2)["first"])
        )
        self.assertFalse(
            torch.equal(first["first"], copies(["first"], seed=42)["first"])
        )
        # A later PP stage, a replica, or a checkpoint wrapper keeps the same FQN noise.
        self.assertTrue(torch.equal(first["second"], copies(["second"])["second"]))
        self.assertTrue(
            torch.equal(
                first["second"], copies(["second", "first"], wrapped=True)["second"]
            )
        )
        self.assertTrue(
            torch.equal(first["first"], copies(["first"], seed=None)["first"])
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))

    def test_initial_copy_uses_restored_master_and_skips_frozen_and_preserved(
        self,
    ) -> None:
        for rounding in ("nearest", "stochastic"):
            with self.subTest(rounding=rounding):
                model = Module()
                model.register_parameter("weight", torch.nn.Parameter(torch.zeros(64)))
                model.register_parameter(
                    "frozen",
                    torch.nn.Parameter(
                        torch.full((64,), 1.0 + 2**-8), requires_grad=False
                    ),
                )
                model.norm = RMSNorm.Config(
                    normalized_shape=64, preserve_dtype_params=("weight",)
                ).build()
                restored = torch.full((64,), 1.0 + 2**-8)
                preserved = torch.full((64,), 0.0123)
                engine = MagicMock(device=torch.device("cpu"), model_parts=[model])
                engine.num_completed_steps = 7
                engine.parallelism_context.dp_enabled = False
                engine.parallelism_context.get_optional_mesh.return_value = None
                engine.device_memory_monitor.device_name = "cpu"
                engine.model_device_mem_stats.max_reserved_gib = 0.0
                engine.model_device_mem_stats.max_reserved_pct = 0.0

                def load_checkpoint():
                    with torch.no_grad():
                        model.weight.copy_(restored)
                        model.norm.weight.copy_(preserved)
                    return True

                engine.load_checkpoint.side_effect = load_checkpoint
                config = Trainer.Config(
                    model=MagicMock(), bf16_weight_rounding=rounding
                )
                with (
                    patch("torchtitan.rl.trainer.trainer.init_logger"),
                    patch("torchtitan.rl.trainer.trainer.sl.init_structured_logger"),
                    patch("torchtitan.rl.trainer.trainer.sl.log_trace_instant"),
                    patch(
                        "torchtitan.rl.trainer.trainer.validate_model_training_config"
                    ),
                    patch("torchtitan.rl.trainer.trainer.maybe_apply_numa_binding"),
                    patch(
                        "torchtitan.rl.trainer.trainer.utils.get_peak_flops",
                        return_value=1.0,
                    ),
                    patch(
                        "torchtitan.rl.trainer.trainer.TrainingEngine",
                        return_value=engine,
                    ),
                ):
                    trainer = Trainer(
                        config,
                        precision=PrecisionConfig(
                            dtype="float32", param_dtype="bfloat16"
                        ),
                        max_num_documents=None,
                        output_dir="unused",
                    )

                self.assertEqual(set(trainer._rounded_params()), {"weight"})
                self.assertTrue(torch.equal(model.norm.weight, preserved))
                self.assertTrue(torch.equal(model.frozen, restored))
                if rounding == "stochastic":
                    self.assertTrue(
                        torch.equal(trainer._master_weights["weight"], restored)
                    )
                    self.assertTrue(
                        torch.equal(model.weight, model.weight.bfloat16().float())
                    )
                    self.assertFalse(torch.equal(model.weight, restored))
                else:
                    self.assertIsNone(trainer._master_weights)
                    self.assertTrue(torch.equal(model.weight, restored))

    def test_optimizer_checkpoint_forward_and_push_use_the_correct_weights(
        self,
    ) -> None:
        for rounding in ("nearest", "stochastic"):
            for checkpoint_mode in ("disabled", "sync", "staged"):
                with self.subTest(rounding=rounding, checkpoint_mode=checkpoint_mode):
                    asyncio.run(self._check_optimizer_copies(rounding, checkpoint_mode))

    async def _check_optimizer_copies(self, rounding, checkpoint_mode) -> None:
        trainer = object.__new__(Trainer)
        model = Module()
        model.register_parameter(
            "weight", torch.nn.Parameter(torch.full((64,), 1.0 + 2**-8))
        )
        model.norm = RMSNorm.Config(
            normalized_shape=64, preserve_dtype_params=("weight",)
        ).build()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)
        engine = SimpleNamespace(
            model_parts=[model],
            device=torch.device("cpu"),
            num_completed_steps=4,
            optim=SimpleNamespace(
                lr_schedulers=SimpleNamespace(get_metrics=lambda: {"lr/SGD/0": 1e-6})
            ),
            parallelism_context=SimpleNamespace(
                dp_enabled=False, non_data_parallel_size=1
            ),
            has_quantization=False,
            step_profiler=MagicMock(),
            device_memory_monitor=SimpleNamespace(
                get_peak_stats=lambda: SimpleNamespace(
                    max_active_gib=0,
                    max_active_pct=0,
                    max_reserved_gib=0,
                    max_reserved_pct=0,
                    num_alloc_retries=0,
                    num_ooms=0,
                ),
                reset_peak_stats=MagicMock(),
            ),
        )
        trainer.engine = engine
        trainer.config = SimpleNamespace(debug=SimpleNamespace(seed=42))
        trainer._master_weights = None
        trainer._resume_state = MirroredState()
        trainer._push_model_state_dict_stream = None
        trainer._transfer_dtype = torch.bfloat16
        trainer._num_flops = 0
        trainer._step_num_tokens_per_dp_rank = 64
        trainer._step_compute_start = 0.0
        trainer.gpu_peak_flops = 1.0
        master = model.weight.detach().clone()
        if rounding == "stochastic":
            trainer._master_weights = {"weight": torch.empty_like(model.weight)}
            trainer._save_master_and_write_rounded_copy(trainer._rounded_params())
        seen = {}
        events = []

        def optim_step():
            events.append("optimizer")
            self.assertTrue(torch.equal(model.weight, master))
            optimizer.step()
            engine.num_completed_steps += 1
            seen["updated"] = model.weight.detach().clone()
            return torch.tensor(2.0)

        def stage():
            events.append("stage")
            seen["checkpoint"] = model.weight.detach().clone()

        def save_checkpoint(*, last_step):
            events.append("save")
            self.assertTrue(torch.equal(model.weight, seen["updated"]))
            if checkpoint_mode == "sync":
                seen["checkpoint"] = model.weight.detach().clone()
            return checkpoint_mode != "disabled"

        engine.optim_step = optim_step
        engine.save_checkpoint = save_checkpoint
        if checkpoint_mode != "disabled":
            engine.checkpointer = SimpleNamespace(maybe_wait_for_staging=stage)
        trainer._mark_model_state_dict_ready_for_push = lambda: events.append("ready")

        for step in range(2):
            events.clear()
            optimizer.zero_grad(set_to_none=True)
            forward_copy = model.weight.detach().clone()
            # Real CPU autograd at the live copy, not a mock gradient.
            (model.weight.square().sum() + model.norm.weight.square().sum()).backward()
            gradients = model.weight.grad.clone()
            expected_master = master - 1e-6 * gradients
            expected_preserved = (
                model.norm.weight.detach().clone() - 1e-6 * model.norm.weight.grad
            )
            with patch(
                "torchtitan.rl.trainer.trainer.collect_aux_loss_metrics",
                return_value={},
            ):
                result = await trainer.optim_step(
                    resume_state={"next_index": step}, last_step=step == 1
                )
            torch.testing.assert_close(seen["updated"], expected_master, rtol=0, atol=0)
            self.assertTrue(torch.equal(model.norm.weight, expected_preserved))
            self.assertEqual(result.policy_version, 5 + step)
            self.assertEqual(trainer._resume_state.value, {"next_index": step})
            if rounding == "stochastic":
                self.assertTrue(
                    torch.equal(trainer._master_weights["weight"], expected_master)
                )
                self.assertTrue(
                    torch.equal(model.weight, model.weight.bfloat16().float())
                )
                expected_events = (
                    ["optimizer", "save"]
                    + (["stage"] if checkpoint_mode != "disabled" else [])
                    + ["ready"]
                )
                self.assertTrue(torch.equal(gradients, 2 * forward_copy))
            else:
                self.assertTrue(torch.equal(model.weight, expected_master))
                expected_events = ["optimizer", "ready", "save"]
            self.assertEqual(events, expected_events)
            if rounding == "nearest" and checkpoint_mode == "staged":
                # Nearest still leaves the master live, so staging can finish later.
                stage()
            if checkpoint_mode != "disabled":
                self.assertTrue(torch.equal(seen["checkpoint"], expected_master))
            master = expected_master

            async def put_state_dict(state, key, **kwargs):
                self.assertTrue(torch.equal(state["weight"], model.weight))
                self.assertEqual(state["weight"].data_ptr(), model.weight.data_ptr())
                self.assertEqual(kwargs["transfer_dtype"], torch.bfloat16)
                self.assertEqual(
                    kwargs["preserve_dtype_keys"], frozenset({"norm.weight"})
                )

            with patch(
                "torchtitan.rl.trainer.trainer.ts.put_state_dict",
                new_callable=AsyncMock,
                side_effect=put_state_dict,
            ) as put:
                await trainer.push_model_state_dict()
            put.assert_awaited_once()

    def test_controller_rejects_stochastic_without_fp32_master_bf16_compute(
        self,
    ) -> None:
        from torchtitan_recipes.tests.rl.alphabet_sort import (
            rl_grpo_qwen3_5_debug_varlen,
        )

        config = rl_grpo_qwen3_5_debug_varlen(seq_len=128)
        for dtype in ("bfloat16", "float32"):
            for param_dtype in ("bfloat16", "float32", "float16"):
                with self.subTest(dtype=dtype, param_dtype=param_dtype):
                    precision = PrecisionConfig(dtype=dtype, param_dtype=param_dtype)
                    stochastic = replace(
                        config.trainer, bf16_weight_rounding="stochastic"
                    )
                    if dtype == "float32" and param_dtype == "bfloat16":
                        accepted = replace(
                            config, trainer=stochastic, precision=precision
                        )
                        self.assertEqual(
                            accepted.trainer.bf16_weight_rounding, "stochastic"
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "fp32 master weights"):
                            replace(config, trainer=stochastic, precision=precision)
                    # The new guard does not restrict the existing nearest path.
                    nearest = replace(config, precision=precision)
                    self.assertEqual(nearest.trainer.bf16_weight_rounding, "nearest")


if __name__ == "__main__":
    unittest.main()
