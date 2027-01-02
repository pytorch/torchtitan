# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.attention.cp_attention import UlyssesVarlenInnerAttention
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

from tests.integration_tests import (
    get_importable_config_module,
    IntegrationTestDefinition,
    validate_fake_pg_compatibility,
)
from tests.integration_tests.features import (
    build_features_test_list,
    llama3_debugmodel_default,
    llama3_debugmodel_hf_checkpoint_load,
    muse_glimmer_debugmodel_fsdp2_per_group_accelerator_graph,
)
from tests.integration_tests.h100 import build_h100_tests_list
from tests.integration_tests.models import build_model_tests_list
from tests.integration_tests.run_tests import (
    _filter_tests,
    _parse_test_suites,
    main,
    run_single_test,
    run_tests,
)


def test_hf_checkpoint_load_path_comes_from_test_config(monkeypatch) -> None:
    test_output_dir = "/tmp/model_only_hf_checkpoint"
    monkeypatch.setenv("TORCHTITAN_TEST_OUTPUT_DIR", test_output_dir)

    config = llama3_debugmodel_hf_checkpoint_load()

    assert config.checkpointer.initial_load_path == (
        f"{test_output_dir}/hf_checkpoint/exports/step-10/"
    )


def test_spmd_typechecking_config_disables_local_compile() -> None:
    config = llama3_debugmodel_default()

    assert config.debug.spmd_typechecking
    assert config.model.local_compile.regions == []
    config.__post_init__()


@pytest.mark.parametrize("entrypoint", ["torchtitan.train", "torchtitan.rl.train"])
@pytest.mark.parametrize("output_dir", ["worker's outputs", "./-runs"])
def test_integration_run_exports_test_output_dir(
    monkeypatch, entrypoint: str, output_dir: str
) -> None:
    captured_args = []
    captured_env = None

    def fake_run_cmd(cmd, timeout=None, env=None):
        nonlocal captured_env
        captured_args.extend(shlex.split(cmd))
        captured_env = env
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setattr("tests.integration_tests.run_tests._run_cmd", fake_run_cmd)
    test = IntegrationTestDefinition(
        configs=[llama3_debugmodel],
        entrypoints=[entrypoint],
        test_name="output_dir_test",
        ngpu=1,
    )

    run_single_test(test, output_dir)

    expected_output_dir = str(Path(output_dir) / "output_dir_test")
    assert captured_args[-1] == f"--output-dir={expected_output_dir}"
    assert captured_env is not None
    assert captured_env["TORCHTITAN_TEST_OUTPUT_DIR"] == expected_output_dir
    if entrypoint == "torchtitan.train":
        assert captured_env["TORCH_TRACE"] == f"{expected_output_dir}/compile_trace"


@pytest.mark.parametrize(
    (
        "num_devices",
        "ngpu_arg",
        "test_ngpu",
        "execution_mode",
        "entrypoints",
        "parallel",
        "should_raise",
    ),
    [
        (7, 8, 8, "real_pg", (), True, True),
        (8, 8, 8, "real_pg", (), True, False),
        (7, 8, 8, "real_pg", (), False, True),
        (4, 8, 4, "real_pg", (), False, False),
        (4, 8, 4, "real_pg", ("torchtitan.rl.train",), True, False),
        (2, 8, 8, "fake_pg", (), True, True),
        (1, 1, 8, "fake_pg", (), True, False),
        (1, 8, 8, "fake_pg", (), False, False),
        (0, 8, 8, "fake_pg", (), False, True),
    ],
)
def test_run_tests_requires_visible_devices(
    monkeypatch,
    tmp_path: Path,
    num_devices,
    ngpu_arg,
    test_ngpu,
    execution_mode,
    entrypoints,
    parallel,
    should_raise,
) -> None:
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: num_devices)
    started = []

    def record_run(*args, **kwargs):
        started.append(kwargs)

    monkeypatch.setattr("tests.integration_tests.run_tests.run_single_test", record_run)
    test = IntegrationTestDefinition(
        configs=[llama3_debugmodel],
        test_name="device_check_test",
        ngpu=test_ngpu,
        entrypoints=list(entrypoints),
    )
    args = SimpleNamespace(
        test_name="all",
        ngpu=ngpu_arg,
        output_dir=str(tmp_path),
        execution_mode=execution_mode,
    )

    if should_raise:
        with pytest.raises(ValueError, match=f"only {num_devices} accelerator"):
            run_tests(args, [test], parallel=parallel)
        assert not started
    else:
        run_tests(args, [test], parallel=parallel)
        assert len(started) == 1
        if not parallel or entrypoints:
            assert "gpu_ids" not in started[0]
        else:
            assert all(gpu_id < num_devices for gpu_id in started[0]["gpu_ids"])


def test_parallel_run_overlaps_small_tests_after_large_tests(
    monkeypatch, tmp_path: Path
) -> None:
    # With eight 8-GPU tests ahead of them, the two 4-GPU tests must still
    # share the 8-GPU pool instead of running one after the other.
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 8)
    small_tests_overlap = threading.Barrier(2, timeout=5)
    started = []

    def fake_run(test_flavor, output_dir, **kwargs):
        started.append(test_flavor.test_name)
        if test_flavor.ngpu == 4:
            small_tests_overlap.wait()
        else:
            # Hold the GPUs long enough for every test to be submitted.
            time.sleep(0.01)

    monkeypatch.setattr("tests.integration_tests.run_tests.run_single_test", fake_run)
    small = [
        IntegrationTestDefinition(
            configs=[llama3_debugmodel], test_name=f"small{i}", ngpu=4
        )
        for i in range(2)
    ]
    large = [
        IntegrationTestDefinition(
            configs=[llama3_debugmodel], test_name=f"large{i}", ngpu=8
        )
        for i in range(8)
    ]
    args = SimpleNamespace(
        test_name="all", ngpu=8, output_dir=str(tmp_path), execution_mode="real_pg"
    )

    run_tests(args, small + large)

    assert started[:8] == [test.test_name for test in large]


def test_config_module_resolves_python_m_entrypoint(monkeypatch) -> None:
    def config_fn():
        return llama3_debugmodel()

    monkeypatch.setattr(config_fn, "__module__", "__main__")
    monkeypatch.setattr(
        sys.modules["__main__"],
        "__spec__",
        SimpleNamespace(name="tests.integration_tests.example"),
    )

    assert get_importable_config_module(config_fn) == "tests.integration_tests.example"


@pytest.mark.parametrize("use_seed_config", [True, False])
def test_numerics_run_seed_checkpoint(
    monkeypatch, tmp_path: Path, use_seed_config: bool
) -> None:
    captured_command = None

    def golden_config():
        config = llama3_debugmodel()
        config.model.local_compile.regions = []
        return config

    def seed_config():
        return llama3_debugmodel()

    def fake_run(command, **kwargs):
        nonlocal captured_command
        captured_command = command
        return subprocess.CompletedProcess(command, 0, stdout="")

    golden_path = tmp_path / "golden.txt"
    golden_path.write_text("# step loss\n1 1.0\n")
    monkeypatch.setattr("tests.integration_tests.run_tests.subprocess.run", fake_run)
    test = IntegrationTestDefinition(
        configs=[golden_config],
        test_name="seed_config_test",
        ngpu=1,
        golden_numerics_path=str(golden_path),
        loss_compare_seed_config=seed_config if use_seed_config else None,
    )

    run_single_test(test, str(tmp_path))

    assert captured_command is not None
    if use_seed_config:
        assert f"--seed-module={seed_config.__module__}" in captured_command
        assert f"--seed-config={seed_config.__name__}" in captured_command
        assert "--no-seed-checkpoint" not in captured_command
    else:
        assert "--no-seed-checkpoint" in captured_command


def test_numerics_run_rejects_local_compile_regions(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_run(command, **kwargs):
        raise AssertionError("loss_compare.py must not launch")

    golden_path = tmp_path / "golden.txt"
    golden_path.write_text("# step loss\n1 1.0\n")
    monkeypatch.setattr("tests.integration_tests.run_tests.subprocess.run", fake_run)
    assert llama3_debugmodel().model.local_compile.regions
    test = IntegrationTestDefinition(
        configs=[llama3_debugmodel],
        test_name="local_compile_golden_test",
        ngpu=1,
        golden_numerics_path=str(golden_path),
    )

    with pytest.raises(ValueError, match="local_compile.regions"):
        run_single_test(test, str(tmp_path))


def test_split_backward_pp_cases_exercise_varlen_accelerator_graphs() -> None:
    tests_by_name = {test.test_name: test for test in build_features_test_list()}

    for test_name in ("pp_looped_zero_bubble", "pp_zbv", "pp_custom_csv"):
        test = tests_by_name[test_name]
        config = test.configs[0]()
        assert not test.disabled
        assert not config.training.disable_accelerator_graphs
        assert isinstance(
            config.model.layers[0].attention.inner_attention,
            VarlenInnerAttention.Config,
        )


@pytest.mark.parametrize(
    ("test_name", "tp_degree", "ngpu"),
    [("fsdp+cp_ulysses_varlen", 1, 4), ("fsdp+tp+cp_ulysses_varlen", 2, 8)],
)
def test_varlen_cp_combinations_require_real_collectives(
    test_name, tp_degree, ngpu
) -> None:
    tests_by_name = {test.test_name: test for test in build_features_test_list()}
    test = tests_by_name[test_name]
    config = test.configs[0]()

    assert test.use_real_pg and not test.disabled
    assert test.ngpu == ngpu
    assert config.parallelism.data_parallel_shard_degree == 2
    assert config.parallelism.context_parallel_degree == 2
    assert config.parallelism.tensor_parallel_degree == tp_degree
    assert config.parallelism.context_parallel_load_balancer is None
    assert not config.training.disable_accelerator_graphs
    assert config.dataloader.max_num_documents is not None
    assert all(
        isinstance(layer.attention.inner_attention, UlyssesVarlenInnerAttention.Config)
        for layer in config.model.layers
    )
    config.__post_init__()


def test_per_group_accelerator_graph_integration_supports_fake_pg() -> None:
    tests_by_name = {test.test_name: test for test in build_features_test_list()}
    test = tests_by_name["fsdp_per_group_accelerator_graph"]
    config = test.configs[0]()

    assert test.configs == [muse_glimmer_debugmodel_fsdp2_per_group_accelerator_graph]
    assert not test.use_real_pg
    assert test.ngpu == 2
    assert config.parallelism.data_parallel_shard_degree == 2
    assert config.training.accelerator_graph_per_microbatch_group
    assert config.training.steps == 10
    assert config.training.num_tokens_per_train_step == (
        3 * test.ngpu * config.training.num_tokens_per_microbatch_per_dp_rank
    )


def test_parse_multiple_integration_test_suites() -> None:
    assert _parse_test_suites("features,models,h100,b200") == (
        "features",
        "models",
        "h100",
        "b200",
    )


def test_specialized_moe_backends_have_ep_coverage() -> None:
    specialized_names = {
        "fsdp+hybridep",
        "qwen3_fsdp+deepep",
    }
    h100_model_tests = [
        test for test in build_h100_tests_list() if test.test_name in specialized_names
    ]

    for test in h100_model_tests:
        for config_fn in test.configs:
            assert config_fn().parallelism.expert_parallel_degree > 1


def test_models_select_fake_and_real_pg_cases() -> None:
    model_tests = build_model_tests_list()
    fake_pg_model_tests = {
        test.test_name for test in model_tests if not test.use_real_pg
    }
    real_pg_model_tests = {test.test_name for test in model_tests if test.use_real_pg}

    assert {
        "deepseek_v3_fsdp+ep",
        "qwen3_moe_fsdp+tp+cp+ep_param_groups",
        "kimi_k2_5_muon_fsdp+ep",
        "muse_glimmer_text_fsdp",
        "muse_glimmer_mm_fsdp+tp+sp",
    } <= fake_pg_model_tests
    assert {
        "deepseek_v3_fsdp+cp+pp+ep",
        "deepseek_v4_fsdp+tp+ep+pp",
    } <= real_pg_model_tests


@pytest.mark.parametrize(
    ("test_name", "incompatibility"),
    [
        ("checkpoint", "checkpointing"),
        ("pipeline_parallel", "pipeline parallelism"),
    ],
)
def test_fake_pg_incompatible_test_requires_explicit_marker(
    test_name: str, incompatibility: str
) -> None:
    config = llama3_debugmodel(seq_len=2048)
    if test_name == "checkpoint":
        config.checkpointer = CheckpointManager.Config()
    elif test_name == "pipeline_parallel":
        config.parallelism.pipeline_parallel_degree = 2

    test = IntegrationTestDefinition(configs=[llama3_debugmodel], test_name=test_name)

    with pytest.raises(ValueError, match=incompatibility):
        validate_fake_pg_compatibility(test, config)

    test.use_real_pg = True
    validate_fake_pg_compatibility(test, config)


def test_test_name_selects_comma_separated_tests() -> None:
    tests = [
        IntegrationTestDefinition(configs=[llama3_debugmodel], test_name=name, ngpu=1)
        for name in ("a", "b", "c")
    ]
    args = SimpleNamespace(test_name="a, c", ngpu=8)

    runnable, _, _ = _filter_tests(args, tests)

    assert [t.test_name for t in runnable] == ["a", "c"]


def test_unknown_test_name_fails(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_tests",
            str(tmp_path / "outputs"),
            "--test_suite=models",
            "--test_name=llama3_fsdp+tp+cp,renamed_test",
        ],
    )

    with pytest.raises(SystemExit):
        main()

    assert (
        "no test named renamed_test in --test_suite models" in capsys.readouterr().err
    )
    assert not (tmp_path / "outputs").exists()


def test_pytorch_ci_model_tests_check_fake_pg_goldens() -> None:
    # PyTorch CI runs `scripts/ci/pytorch_ci_test_runner.sh model_tests` on one
    # GPU with Fake PG to catch PyTorch changes to these goldens.
    script = (
        Path(__file__).parents[3] / "scripts/ci/pytorch_ci_test_runner.sh"
    ).read_text()
    match = re.search(r'model_tests\).*?--test_name "([^"]+)"', script, re.DOTALL)
    assert match is not None
    tests = {t.test_name: t for t in build_model_tests_list()}

    for name in match.group(1).split(","):
        assert not tests[name].use_real_pg, name
        assert "{execution_mode}" in tests[name].golden_numerics_path, name
