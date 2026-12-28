# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from contextlib import contextmanager, nullcontext
from itertools import islice
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed._functional_collectives as funcol
import torch.nn as nn

from torchtitan.components import validator as validator_module
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.dataset import SingleDatasetConfig
from torchtitan.components.data.sources import IndexedJsonlSource
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.components.validator import Validator
from torchtitan.models.flux import validator as flux_validator_module
from torchtitan.models.flux.data import FluxTrainingMicrobatch
from torchtitan.models.flux.validator import FluxValidator
from torchtitan.observability.metrics import _read, HostRatio


class _ClosableLoader:
    def __init__(self, rows):
        self.rows = rows
        self.closed = False
        self.num_rewinds = 0

    def __iter__(self):
        return iter(self.rows)

    def close(self):
        self.closed = True

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        self.num_rewinds += 1


class _EchoModel(nn.Module):
    def preprocess_inputs(self, input_dict, **kwargs):
        del kwargs
        return input_dict["input"], input_dict["labels"], {}, {}

    def forward(self, inputs, **kwargs):
        del kwargs
        return inputs


class _FailingModel(_EchoModel):
    def forward(self, *args, **kwargs):
        del args, kwargs
        raise RuntimeError("validation failed")


class _FluxModel(nn.Module):
    def forward(self, **kwargs):
        return torch.zeros_like(kwargs["img"])


def _generic_validator(loader):
    validator = object.__new__(Validator)
    validator.config = SimpleNamespace(steps=1)
    validator._accelerator_graph_enabled = False
    validator._run_eval = None
    validator._cuda_graph_annotation_config = None
    validator.parallelism_context = SimpleNamespace(
        dp_enabled=False,
        pp_enabled=False,
        dp_cp_enabled=False,
        activate_spmd=lambda **kwargs: nullcontext(),
        get_optional_mesh=lambda axes: None,
    )
    validator.dl_config = SimpleNamespace(
        build=mock.Mock(return_value=loader), max_num_documents=None
    )
    validator.dp_world_size = 1
    validator.dp_rank = 0
    validator.tokenizer = mock.Mock()
    validator.vision_processor = None
    validator.build_mrope_positions = False
    validator.seq_len = 4
    validator.num_tokens_per_microbatch = 4
    validator.metrics_processor = SimpleNamespace(
        ntokens_since_last_log=0,
        reset=mock.Mock(),
        log_validation_async=mock.Mock(),
    )
    validator.loss_fn = lambda predictions, labels: (predictions.sum(), {})
    validator.parallelism = SimpleNamespace()
    validator._num_microbatches_per_step = 1
    validator._validation_dataloader = None
    validator._initial_dataloader_state = {}
    validator._checked_valid_tokens = False
    validator.pp_has_first_stage = True
    validator.pp_has_last_stage = True
    return validator


def _logged_validations(validator) -> list[tuple[int, dict[str, float]]]:
    """Return the step and host values of each queued validation log."""
    logs = []
    for call in validator.metrics_processor.log_validation_async.call_args_list:
        (step,) = call.args
        values = {"loss": call.kwargs["loss"], **call.kwargs["extra_metrics"]}
        logs.append((step, {key: float(_read(value)) for key, value in values.items()}))
    return logs


@pytest.mark.parametrize("num_groups", [1, 2])
def test_eval_wrapper_returns_each_real_run(monkeypatch, num_groups):
    from torchtitan.distributed.accelerator_graph import accelerator_graph_manager

    row = TokenizedTrainingMicrobatch(
        input=torch.ones(1, 1),
        labels=torch.ones(1, 1, dtype=torch.long),
        positions=torch.zeros(1, 1, dtype=torch.long),
        padding_mask=torch.zeros(1, 1, dtype=torch.bool),
        loss_token_counts=torch.tensor(1),
        routing_token_counts=torch.tensor([1]),
    )
    loader = _ClosableLoader([row] * num_groups)
    validator = _generic_validator(loader)
    validator.config.steps = num_groups
    validator._accelerator_graph_enabled = True
    accelerator_graph_manager.capture_allowed = False
    model = _EchoModel()
    model.register_buffer("counter", torch.tensor(0))
    calls = []

    def forward(inputs):
        assert not model.training
        assert not torch.is_grad_enabled()
        calls.append(inputs)
        model.counter.add_(1)
        torch.rand(())
        return inputs * model.counter

    monkeypatch.setattr(model, "forward", forward)
    wrap = mock.Mock(side_effect=lambda fn, **kwargs: fn)
    monkeypatch.setattr(validator_module, "wrap_with_accelerator_graph", wrap)
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    rng_before = torch.random.get_rng_state()
    validator.validate([model], step=1)
    assert len(calls) == num_groups
    assert _logged_validations(validator) == [(1, {"loss": (num_groups + 1) / 2})]
    assert not accelerator_graph_manager.capture_allowed
    validator.validate([model], step=2)
    assert len(calls) == 2 * num_groups
    assert _logged_validations(validator)[-1] == (
        2,
        {"loss": (3 * num_groups + 1) / 2},
    )
    torch.testing.assert_close(calls[-1], row.input, rtol=0, atol=0)
    assert model.training
    assert model.counter.item() == 2 * num_groups
    assert not loader.closed and loader.num_rewinds == 1
    validator.close()
    assert loader.closed
    assert not torch.equal(torch.random.get_rng_state(), rng_before)
    wrap.assert_called_once()
    assert wrap.call_args.kwargs == {
        "num_warmup_iterations": 1,
        "prepare_for_capture": None,
        "name": "validation",
        "annotation_config": None,
    }
    accelerator_graph_manager.capture_allowed = True


def test_validation_preprocessing_uses_validation_document_limit(monkeypatch):
    row = TokenizedTrainingMicrobatch(
        input=torch.ones(1, 1),
        labels=torch.ones(1, 1, dtype=torch.long),
        positions=torch.zeros(1, 1, dtype=torch.long),
        padding_mask=torch.zeros(1, 1, dtype=torch.bool),
        loss_token_counts=torch.tensor(1),
        routing_token_counts=torch.tensor([1]),
    )
    validator = _generic_validator(_ClosableLoader([row]))
    validator.dl_config.max_num_documents = 4
    model = _EchoModel()
    preprocess = mock.Mock(wraps=model.preprocess_inputs)
    monkeypatch.setattr(model, "preprocess_inputs", preprocess)
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    validator.validate([model], step=1)
    preprocess.assert_called_once()
    assert preprocess.call_args.kwargs == {
        "parallelism_context": validator.parallelism_context,
        "parallelism": validator.parallelism,
        "max_num_documents": 4,
    }
    torch.testing.assert_close(preprocess.call_args.args[0]["input"], row.input)


def test_validation_logs_loss_metrics(monkeypatch):
    """/mean metrics are raw sums normalized by the valid-token total; /max is not."""

    def microbatch(value, num_tokens):
        return TokenizedTrainingMicrobatch(
            input=torch.full((1, num_tokens), float(value)),
            labels=torch.ones(1, num_tokens, dtype=torch.long),
            positions=torch.zeros(1, num_tokens, dtype=torch.long),
            padding_mask=torch.zeros(1, num_tokens, dtype=torch.bool),
            loss_token_counts=torch.tensor(num_tokens),
            routing_token_counts=torch.tensor([num_tokens]),
        )

    validator = _generic_validator(
        _ClosableLoader([microbatch(1.0, num_tokens=1), microbatch(3.0, num_tokens=3)])
    )
    validator.config.steps = 2
    validator.loss_fn = lambda predictions, labels: (
        predictions.sum(),
        {"x/mean": 2 * predictions.sum(), "x/max": predictions.max()},
    )
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    validator.validate([_EchoModel()], step=1)
    # 4 valid tokens; raw sums 1 + 9 = 10.
    assert _logged_validations(validator) == [
        (
            1,
            {
                "loss": 10 / 4,
                "validation_metrics/x/mean": 20 / 4,
                "validation_metrics/x/max": 3.0,
            },
        )
    ]


@pytest.mark.parametrize("raises", [False, True])
def test_generic_validator_retains_loader_and_restores_model_mode(monkeypatch, raises):
    def microbatch():
        return TokenizedTrainingMicrobatch(
            input=torch.ones(1, 1),
            labels=torch.ones(1, 1, dtype=torch.long),
            positions=torch.zeros(1, 1, dtype=torch.long),
            padding_mask=torch.zeros(1, 1, dtype=torch.bool),
            loss_token_counts=torch.tensor(1),
            routing_token_counts=torch.tensor([1]),
        )

    loader = _ClosableLoader([microbatch(), microbatch()])
    validator = _generic_validator(loader)
    model = _FailingModel() if raises else _EchoModel()
    model.add_module("dropout", nn.Dropout())
    model.dropout.eval()
    modes = [module.training for module in model.modules()]
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    if raises:
        with pytest.raises(RuntimeError, match="validation failed"):
            validator.validate([model], step=1)
    else:
        validator.validate([model], step=1)

    # Trainer.close() owns teardown; a failed event leaves the loader reusable.
    assert not loader.closed
    assert [module.training for module in model.modules()] == modes
    validator.metrics_processor.reset.assert_called_once()
    validator.close()
    assert loader.closed


@pytest.mark.parametrize("accelerator_graph_enabled", [False, True])
def test_flux_validator_keeps_eager_validation_schedule(
    accelerator_graph_enabled, caplog
):
    from torchtitan.models.flux.tokenizer import FluxTokenizerContainer

    config = FluxValidator.Config(
        dataloader=GrainDataLoader.Config(dataset=mock.Mock()), steps=1, freq=10
    )
    validator = FluxValidator(
        config,
        parallelism=mock.Mock(),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=mock.Mock(spec=FluxTokenizerContainer),
        parallelism_context=mock.Mock(),
        loss_fn=mock.Mock(),
        seq_len=4,
        num_tokens_per_microbatch=4,
        accelerator_graph_enabled=accelerator_graph_enabled,
    )
    assert validator.should_validate(1)
    assert not validator.should_validate(2)
    assert validator.should_validate(10)
    assert not validator._accelerator_graph_enabled
    warned = "Flux validation runs without accelerator graphs" in caplog.text
    assert warned == accelerator_graph_enabled


def _flux_validator(loader):
    validator = object.__new__(FluxValidator)
    validator.config = FluxValidator.Config(
        dataloader=mock.Mock(),
        steps=1,
        save_img_count=0,
    )
    validator.parallelism_context = SimpleNamespace(
        dp_enabled=False,
        cp_enabled=False,
        dp_cp_enabled=False,
        activate_spmd=lambda **kwargs: nullcontext(),
        get_optional_mesh=lambda axes: None,
    )
    validator.dl_config = SimpleNamespace(
        build=mock.Mock(return_value=loader),
        dataset=mock.Mock(),
    )
    validator.dp_world_size = 1
    validator.dp_rank = 0
    validator.tokenizer = mock.Mock()
    validator.seq_len = 4
    validator.num_tokens_per_microbatch = 4
    validator.metrics_processor = SimpleNamespace(
        ntokens_since_last_log=0,
        reset=mock.Mock(),
        log_validation_async=mock.Mock(),
    )
    validator.loss_fn = lambda predictions, labels: (predictions.sum(), None)
    validator.all_timesteps = False
    validator.device = torch.device("cpu")
    validator._dtype = torch.float32
    validator.autoencoder = None
    validator.clip_encoder = None
    validator.t5_encoder = None
    validator.dump_folder = "."
    return validator


@pytest.mark.parametrize("raises", [False, True])
def test_flux_validator_closes_temporary_loader(monkeypatch, raises):
    microbatch = FluxTrainingMicrobatch(
        prompt=["test"],
        timestep=torch.tensor([0.5]),
        labels=torch.zeros(1, 1, 2, 2),
        t5=torch.zeros(1, 1),
        clip=torch.zeros(1, 1),
        loss_token_counts=torch.tensor(4),
        routing_token_counts=torch.tensor([4]),
    )
    loader = _ClosableLoader([microbatch, microbatch])
    validator = _flux_validator(loader)

    def preprocess_data(**kwargs):
        if raises:
            raise RuntimeError("validation failed")
        batch = kwargs["batch"]
        return {
            **batch,
            "img_encodings": torch.zeros(1, 1, 2, 2),
            "clip_encodings": torch.zeros(1, 1),
            "t5_encodings": torch.zeros(1, 1, 1),
        }

    monkeypatch.setattr(flux_validator_module, "preprocess_data", preprocess_data)
    monkeypatch.setattr(flux_validator_module, "pack_latents", lambda value: value)
    monkeypatch.setattr(
        flux_validator_module,
        "create_position_encoding_for_latents",
        lambda *args: torch.zeros(1, 1, 3),
    )
    monkeypatch.setattr(flux_validator_module.dist_utils, "device_type", "cpu")
    if raises:
        with pytest.raises(RuntimeError, match="validation failed"):
            validator.validate([_FluxModel()], step=1)
    else:
        validator.validate([_FluxModel()], step=1)

    assert loader.closed
    validator.metrics_processor.reset.assert_called_once()


def test_flux_validator_generates_at_batch_image_dimensions(monkeypatch):
    labels = torch.zeros(1, 3, 6, 10)
    loader = _ClosableLoader(
        [
            FluxTrainingMicrobatch(
                prompt=["test"],
                timestep=torch.tensor([0.5]),
                labels=labels,
                t5=torch.zeros(1, 1),
                clip=torch.zeros(1, 1),
                loss_token_counts=torch.tensor(labels.numel()),
                routing_token_counts=torch.tensor([labels.numel()]),
            )
        ]
    )
    validator = _flux_validator(loader)
    validator.config.save_img_count = 1
    generated = {}
    spmd_context_entries = 0
    spmd_context_active = False

    @contextmanager
    def spmd_context():
        nonlocal spmd_context_active, spmd_context_entries
        assert not spmd_context_active
        spmd_context_active = True
        spmd_context_entries += 1
        try:
            yield
        finally:
            spmd_context_active = False

    validator.parallelism_context.activate_spmd = lambda **kwargs: spmd_context()

    def generate_image(**kwargs):
        assert spmd_context_active
        generated.update(kwargs)
        return torch.zeros(3, kwargs["img_height"], kwargs["img_width"])

    monkeypatch.setattr(flux_validator_module, "generate_image", generate_image)
    monkeypatch.setattr(flux_validator_module, "save_image", lambda **kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(
        flux_validator_module,
        "preprocess_data",
        lambda **kwargs: {
            **kwargs["batch"],
            "img_encodings": torch.zeros(1, 1, 2, 2),
            "clip_encodings": torch.zeros(1, 1),
            "t5_encodings": torch.zeros(1, 1, 1),
        },
    )
    monkeypatch.setattr(flux_validator_module, "pack_latents", lambda value: value)
    monkeypatch.setattr(
        flux_validator_module,
        "create_position_encoding_for_latents",
        lambda *args: torch.zeros(1, 1, 3),
    )
    monkeypatch.setattr(flux_validator_module.dist_utils, "device_type", "cpu")

    validator.validate([_FluxModel()], step=1)

    assert generated["img_height"] == 6
    assert generated["img_width"] == 10
    assert spmd_context_entries == 2


def test_generic_validator_raises_on_zero_validation_batches(monkeypatch):
    loader = _ClosableLoader([])
    validator = _generic_validator(loader)
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    with pytest.raises(ValueError, match="zero batches"):
        validator.validate([_EchoModel()], step=1)


def _pipeline_validator(loader, *, has_loss_stage: bool) -> Validator:
    """Return a PP2 x DP validator for one rank, with its stage's evaluation stubbed.

    Under PP the loss stage returns the loss sum and metrics; other ranks
    return the -1 loss sentinel and no metrics.
    """
    validator = _generic_validator(loader)
    validator.parallelism_context.pp_enabled = True
    validator.parallelism_context.dp_enabled = True
    validator.parallelism_context.get_mesh = lambda axes: f"{axes} mesh"
    validator.parallelism_context.get_optional_mesh = lambda axes: f"{axes} mesh"
    validator.parallelism.num_pp_microbatches = 1
    validator.pp_has_last_stage = has_loss_stage
    validator._init_validate_fn = lambda model_parts: lambda prepared: (
        (
            torch.tensor(1.0),
            [{"x/mean": torch.tensor(2.0), "x/max": torch.tensor(1.0)}],
        )
        if has_loss_stage
        else (torch.full((1,), -1.0), [{}])
    )
    return validator


@pytest.mark.parametrize("has_loss_stage", [False, True])
def test_zero_valid_tokens_raise_on_every_pipeline_rank(monkeypatch, has_loss_stage):
    """Every pipeline rank raises, so none is left blocked in a collective."""
    microbatch = TokenizedTrainingMicrobatch(
        input=torch.ones(1, 1),
        labels=torch.full((1, 1), IGNORE_INDEX, dtype=torch.long),
        positions=torch.zeros(1, 1, dtype=torch.long),
        padding_mask=torch.zeros(1, 1, dtype=torch.bool),
        loss_token_counts=torch.tensor(0),
        routing_token_counts=torch.tensor([1]),
    )
    loader = _ClosableLoader([microbatch])
    validator = _pipeline_validator(loader, has_loss_stage=has_loss_stage)
    monkeypatch.setattr(funcol, "all_reduce", lambda tensor, **kwargs: tensor * 2)
    monkeypatch.setattr(funcol, "wait_tensor", lambda tensor: tensor)
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    with pytest.raises(ValueError, match="zero valid tokens"):
        validator.validate([_EchoModel()], step=1)


@pytest.mark.parametrize("has_loss_stage", [False, True])
def test_validation_reduces_and_syncs_only_where_needed(monkeypatch, has_loss_stage):
    """Ranks without the loss stage run no collective or host sync after the
    first pass, whose valid-token check every rank joins. Loss-stage ranks
    reduce on the device and log device tensors."""
    row = TokenizedTrainingMicrobatch(
        input=torch.ones(1, 1),
        labels=torch.ones(1, 1, dtype=torch.long),
        positions=torch.zeros(1, 1, dtype=torch.long),
        padding_mask=torch.zeros(1, 1, dtype=torch.bool),
        loss_token_counts=torch.tensor(1),
        routing_token_counts=torch.tensor([1]),
    )
    validator = _pipeline_validator(
        _ClosableLoader([row]), has_loss_stage=has_loss_stage
    )
    collectives = []

    def all_reduce(tensor, *, reduceOp, group):
        collectives.append((reduceOp, group))
        return tensor * 2  # two equal data-parallel ranks

    monkeypatch.setattr(funcol, "all_reduce", all_reduce)
    monkeypatch.setattr(funcol, "wait_tensor", lambda tensor: tensor)
    host_syncs = []
    for name in ("item", "tolist", "__bool__", "__float__", "__int__"):
        sync = getattr(torch.Tensor, name)
        monkeypatch.setattr(
            torch.Tensor,
            name,
            lambda tensor, *, _name=name, _sync=sync: (
                host_syncs.append(_name) or _sync(tensor)
            ),
        )
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")

    per_pass = []
    for step in (1, 2):
        validator.validate([_EchoModel()], step)
        per_pass.append((collectives.copy(), host_syncs.copy()))
        collectives.clear()
        host_syncs.clear()
    monkeypatch.undo()

    count = ("SUM", "dp mesh")
    loss_stage_collectives = [
        count,
        ("SUM", "loss mesh"),  # loss
        ("MAX", "loss mesh"),  # x/max
        ("SUM", "loss mesh"),  # x/mean
    ]
    assert per_pass == (
        [(loss_stage_collectives, ["item"]), (loss_stage_collectives, [])]
        if has_loss_stage
        else [([count], ["item"]), ([], [])]
    ), "unexpected collectives or host syncs per validation pass"
    for call in validator.metrics_processor.log_validation_async.call_args_list:
        assert isinstance(call.kwargs["loss"], HostRatio) == has_loss_stage
    expected = (
        {"loss": 1.0, "validation_metrics/x/mean": 2.0, "validation_metrics/x/max": 2.0}
        if has_loss_stage
        else {"loss": -1.0}
    )
    assert _logged_validations(validator) == [(1, expected), (2, expected)]


def test_pipeline_validator_does_not_keep_outputs(monkeypatch):
    # As training's step: otherwise the last stage keeps every microbatch's
    # output (logits) for a merged output the validator never uses.
    def microbatch():
        return TokenizedTrainingMicrobatch(
            input=torch.ones(1, 1),
            labels=torch.ones(1, 1, dtype=torch.long),
            positions=torch.zeros(1, 1, dtype=torch.long),
            padding_mask=torch.zeros(1, 1, dtype=torch.bool),
            loss_token_counts=torch.tensor(1),
            routing_token_counts=torch.tensor([1]),
        )

    validator = _generic_validator(_ClosableLoader([microbatch(), microbatch()]))
    validator.parallelism_context.pp_enabled = True
    validator._num_microbatches_per_step = 2
    validator.pp_has_first_stage = True
    validator.pp_has_last_stage = True

    def schedule_eval(*, target_mbs, losses, **kwargs):
        del kwargs
        losses.extend(torch.tensor(1.0) for _ in target_mbs)

    validator.pp_schedule = mock.Mock(eval=mock.Mock(side_effect=schedule_eval))
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    validator.validate([_EchoModel()], step=1)

    validator.pp_schedule.eval.assert_called_once()
    assert validator.pp_schedule.eval.call_args.kwargs.get("return_outputs") is False


def _validator_from_init(
    *,
    steps: int,
    dp_world_size: int,
    accelerator_graph_enabled: bool = False,
    num_tokens_per_step: int = -1,
) -> Validator:
    return Validator(
        Validator.Config(steps=steps, num_tokens_per_step=num_tokens_per_step),
        parallelism=mock.Mock(),
        dp_world_size=dp_world_size,
        dp_rank=0,
        tokenizer=mock.Mock(),
        parallelism_context=mock.Mock(pp_enabled=False),
        loss_fn=mock.Mock(),
        validation_context=nullcontext,
        metrics_processor=mock.Mock(),
        seq_len=4,
        num_tokens_per_microbatch=4,
        accelerator_graph_enabled=accelerator_graph_enabled,
        pp_has_first_stage=True,
        pp_has_last_stage=True,
    )


@pytest.mark.parametrize("accelerator_graph_enabled", [False, True])
def test_validator_uses_training_capture_mode(accelerator_graph_enabled, monkeypatch):
    from torchtitan.distributed.accelerator_graph import accelerator_graph_manager

    monkeypatch.setattr(validator_module, "accelerator_graphs_supported", lambda: True)
    monkeypatch.setattr(accelerator_graph_manager, "capture_allowed", True)
    validator = _validator_from_init(
        steps=1, dp_world_size=1, accelerator_graph_enabled=accelerator_graph_enabled
    )
    assert validator._accelerator_graph_enabled == accelerator_graph_enabled
    assert accelerator_graph_manager.capture_allowed != accelerator_graph_enabled
    assert validator.should_validate(2) == accelerator_graph_enabled


def test_validator_rejects_steps_neg1_when_dp_gt_1():
    with pytest.raises(ValueError, match="hang on validation collectives"):
        _validator_from_init(steps=-1, dp_world_size=2)


def test_validator_accepts_finite_pass_or_positive_steps():
    _validator_from_init(steps=-1, dp_world_size=1)
    _validator_from_init(steps=10, dp_world_size=8)


def test_validation_step_size_sets_non_pipeline_microbatches(monkeypatch):
    """Tokens per step become microbatches per step, consumed as one group."""
    validator = _validator_from_init(
        steps=1, dp_world_size=2, num_tokens_per_step=2 * 2 * 4
    )
    assert validator._num_microbatches_per_step == 2
    with pytest.raises(ValueError, match="must be divisible"):
        _validator_from_init(steps=1, dp_world_size=2, num_tokens_per_step=12)

    row = TokenizedTrainingMicrobatch(
        input=torch.ones(1, 1),
        labels=torch.ones(1, 1, dtype=torch.long),
        positions=torch.zeros(1, 1, dtype=torch.long),
        padding_mask=torch.zeros(1, 1, dtype=torch.bool),
        loss_token_counts=torch.tensor(1),
        routing_token_counts=torch.tensor([1]),
    )
    loader = _ClosableLoader([row, row, row])
    validator = _generic_validator(loader)
    validator._num_microbatches_per_step = 2
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    validator.validate([_EchoModel()], step=1)
    # One step of two microbatches; the third row is not read.
    assert _logged_validations(validator) == [(1, {"loss": 1.0})]
    assert validator.metrics_processor.ntokens_since_last_log == 2


def test_finite_validation_warns_about_a_short_final_group(monkeypatch, caplog):
    """steps=-1 scores whole steps; a short final group is reported, and its
    tokens are not counted as validated."""
    row = TokenizedTrainingMicrobatch(
        input=torch.ones(1, 1),
        labels=torch.ones(1, 1, dtype=torch.long),
        positions=torch.zeros(1, 1, dtype=torch.long),
        padding_mask=torch.zeros(1, 1, dtype=torch.bool),
        loss_token_counts=torch.tensor(1),
        routing_token_counts=torch.tensor([1]),
    )
    validator = _generic_validator(_ClosableLoader([row, row, row]))
    validator.config.steps = -1
    validator._num_microbatches_per_step = 2
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    with caplog.at_level("WARNING"):
        validator.validate([_EchoModel()], step=1)
    assert "skipped the final 1 of 2 microbatches" in caplog.text
    assert _logged_validations(validator) == [(1, {"loss": 1.0})]
    assert validator.metrics_processor.ntokens_since_last_log == 2


@pytest.mark.parametrize("steps", [2, -1])
def test_validator_rewinds_one_source_across_events(monkeypatch, tmp_path, steps):
    """Every event reads a fresh loader's rows without rebuilding the source.

    steps=-1 exhausts a finite pass, so the rewind must also restart an
    exhausted iterator.
    """
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "".join(json.dumps({"text": f"row {i} " * (i + 2)}) + "\n" for i in range(6))
    )
    loader_config = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(
            dataset=SingleDatasetConfig(
                source=IndexedJsonlSource.Config(patterns=(str(path),)),
                processor=TextProcessor.Config(),
            )
        ),
        shuffle=True,
        repeat=steps != -1,
    )
    build_args = dict(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=HuggingFaceTokenizer.Config().build(
            tokenizer_path="tests/assets/tokenizer"
        ),
        max_context_length=4,
        num_tokens_per_microbatch=4,
    )
    expected = loader_config.build(**build_args)
    expected_inputs = [
        row.input for row in islice(expected, steps if steps > 0 else None)
    ]
    expected.close()

    validator = _generic_validator(None)
    validator.config.steps = steps
    validator.dl_config = loader_config
    validator.tokenizer = build_args["tokenizer"]
    inputs = []
    validator.loss_fn = lambda predictions, labels: (
        inputs.append(predictions) or predictions.new_ones(()),
        {},
    )
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    with mock.patch.object(
        IndexedJsonlSource,
        "__init__",
        autospec=True,
        side_effect=IndexedJsonlSource.__init__,
    ) as build_source:
        try:
            for step in range(3):
                inputs.clear()
                validator.validate([_EchoModel()], step=step)
                assert len(inputs) == len(expected_inputs)
                for actual, reference in zip(inputs, expected_inputs, strict=True):
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            build_source.assert_called_once()
        finally:
            validator.close()


def test_validator_dataloader_accepts_only_local_balancer():
    """Rewinding joins the prefetch thread, which a communicating balancer could
    block; LocalBalancer only reorders this rank's window."""
    from torchtitan.components.data.balancing import GlobalBalancer, LocalBalancer

    def config(balancer):
        return Validator.Config(
            dataloader=GrainDataLoader.Config(dataset=mock.Mock(), balancer=balancer)
        )

    config(None)
    config(LocalBalancer.Config())
    with pytest.raises(ValueError, match="supports only LocalBalancer"):
        config(GlobalBalancer.Config())
