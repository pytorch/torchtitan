# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU unit tests for the recipe-local MLPerf Training v6.1 mllog wrapper."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec, MagicMock

import pytest

from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optim.optim import Optim
from torchtitan.components.optim.optimizer import AdamW, OptimizersContainer
from torchtitan.config import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.observability.metrics.processor import MetricsProcessor
from torchtitan_recipes.rl.mlperf_runner import draw_mlperf_seed, MLPerfRun


def _make_fake_controller(
    tmp_path: Path,
    *,
    seed: int,
    gbs: int = 512,
    num_steps: int = 10,
    val_top_p: float | None = 0.95,
    accuracy: float = 0.75,
) -> MagicMock:
    num_prompts = gbs // 16
    lr = round(math.sqrt(gbs / 256), 10) * 1e-6
    clip = round(0.125 / math.sqrt(gbs / 256), 11)

    config = SimpleNamespace(
        dump_folder=str(tmp_path),
        async_loop=AsyncLoopConfig(
            num_training_steps=num_steps,
            num_prompts_per_train_step=num_prompts,
            num_samples_per_prompt=16,
            target_offpolicy_steps=5,
            windowed_fifo_batches=None,
            validation=ValidationConfig(
                steps=251,
                temperature=0.1,
                top_p=val_top_p,
                num_samples_per_prompt=4,
                freq=None,
                validate_at_step_0=False,
                validate_after_training=False,
            ),
        ),
        trainer=SimpleNamespace(
            debug=DebugConfig(seed=seed),
            model=SimpleNamespace(max_context_length=65536),
            parallelism=ParallelismConfig(
                data_parallel_shard_degree=16,
                data_parallel_replicate_degree=1,
                tensor_parallel_degree=2,
                pipeline_parallel_degree=1,
                context_parallel_degree=1,
                expert_parallel_degree=16,
            ),
            optim=Optim.Config(
                max_norm=clip,
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=0, min_lr_factor=1.0, decay_type="cosine"
                ),
                optimizer=OptimizersContainer.Config(
                    optimizers=[
                        AdamW.Config(
                            pattern=".*",
                            lr=lr,
                            betas=(0.9, 0.999),
                            eps=1e-8,
                            weight_decay=0.0,
                        )
                    ]
                ),
            ),
        ),
        generator=SimpleNamespace(
            debug=DebugConfig(seed=seed),
            sampling=SamplingConfig(temperature=1.0, top_p=1.0),
            parallelism=InferenceParallelismConfig(
                data_parallel_degree=8,
                tensor_parallel_degree=1,
                expert_parallel_degree=8,
            ),
        ),
    )

    eval_metrics = [
        m.Metric(
            "validation_reward/best_of_4",
            m.Mean(value=accuracy * 251, count=251),
        )
    ]

    controller = MagicMock(spec=Controller)
    controller.config = config
    controller.start_step = 0
    controller.setup_async = AsyncMock()
    controller.run = AsyncMock()
    controller.validate = AsyncMock(return_value=eval_metrics)
    controller.metrics_processor = create_autospec(MetricsProcessor, instance=True)
    return controller


def _mlperf_config(controller: MagicMock, **overrides) -> MLPerfRun.Config:
    defaults = dict(
        org="example_org",
        platform="16xexample_system",
        config_filename="torchtitan_recipes.rl.verifiers_r2e_gym:rl_grpo_qwen3_5_397b_a17b_r2e_gym",
        lowest_numerical_precision_in_linear="fp8",
        lowest_numerical_precision_in_attn="bfloat16",
        lowest_numerical_precision_in_comm="bfloat16",
        controller_config=controller.config,
        max_trajectory_age_steps=20,
    )
    defaults.update(overrides)
    return MLPerfRun.Config(**defaults)


def test_mlperf_run_rejects_non_matching_step_or_validation_top_p(
    tmp_path: Path,
) -> None:
    pytest.importorskip("mlperf_logging")
    seed = draw_mlperf_seed()
    bad_steps = _make_fake_controller(tmp_path, seed=seed, num_steps=11)
    with pytest.raises(ValueError, match="num_training_steps == first_eval_step"):
        _mlperf_config(bad_steps).build(controller=bad_steps)
    bad_top_p = _make_fake_controller(tmp_path, seed=seed, val_top_p=None)
    with pytest.raises(ValueError, match="validation top_p=0.95"):
        _mlperf_config(bad_top_p).build(controller=bad_top_p)


def test_mlperf_run_passes_official_v61_compliance_and_seed_checkers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlperf_logging = pytest.importorskip("mlperf_logging")
    from mlperf_logging.mllog.mllog import MLLogger
    from mlperf_logging.package_checker.seed_checker import SeedChecker

    # Case 0: normal 10-min init. Case 1: 35-min init capped at 30 min - 1 ms.
    for run_idx, init_ms in enumerate([10 * 60 * 1000, 35 * 60 * 1000]):
        run_dir = tmp_path / f"run_{run_idx}"
        log_path = run_dir / "mlperf" / "result.txt"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = 1_784_866_000_000
        launcher_logger = logging.getLogger(f"test_launcher_{run_idx}")
        launcher_logger.handlers.clear()
        launcher_logger.propagate = False
        launcher_logger.setLevel(logging.INFO)
        launcher_logger.addHandler(logging.FileHandler(log_path, encoding="utf-8"))
        MLLogger(logger=launcher_logger).event("cache_clear", True, time_ms=t0)

        train_end_ms = t0 + 1_000 + init_ms + 3_500_000
        times = iter([t0 + 1_000, t0 + 1_000 + init_ms, train_end_ms])
        monkeypatch.setattr(
            "torchtitan_recipes.rl.mlperf_runner._now_ms", lambda: next(times)
        )

        controller = _make_fake_controller(
            run_dir, seed=draw_mlperf_seed(), num_steps=10, accuracy=0.75
        )
        mlperf_run = _mlperf_config(controller).build(controller=controller)
        asyncio.run(mlperf_run.setup_async())
        asyncio.run(mlperf_run.run())
        controller.metrics_processor.log.assert_called_once_with(
            step=10,
            metrics=controller.validate.return_value,
            is_validation=True,
        )

        events = [
            json.loads(line.split(":::MLLOG ", 1)[1])
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if ":::MLLOG " in line
        ]
        by_key = {e["key"]: e for e in events}
        assert by_key["run_stop"]["time_ms"] == train_end_ms
        assert by_key["run_stop"]["metadata"]["status"] == "success"
        if init_ms > 30 * 60 * 1000:
            assert (
                by_key["run_start"]["time_ms"] - by_key["init_start"]["time_ms"]
                == 30 * 60 * 1000 - 1
            )

        mlperf_root = str(Path(mlperf_logging.__file__).resolve().parent.parent)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mlperf_logging.compliance_checker",
                "--ruleset",
                "6.1.0",
                "--werror",
                str(log_path),
            ],
            capture_output=True,
            text=True,
            env={**__import__("os").environ, "PYTHONPATH": mlperf_root},
        )
        assert (
            proc.returncode == 0
        ), f"compliance_checker failed:\n{proc.stdout}\n{proc.stderr}"

        with pytest.raises(ValueError, match="already holds an MLPerf run"):
            _mlperf_config(controller).build(controller=controller)

    checker = SeedChecker("6.1.0")
    assert checker.check_seeds(
        [str(tmp_path / f"run_{i}" / "mlperf" / "result.txt") for i in range(2)]
    )
