# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import subprocess
import sys
import weakref
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.components.data.types import (
    TokenizedTrainingMicrobatch,
    TrainingMicrobatch,
)
from torchtitan.components.optim import GradientClipper, Optim
from torchtitan.distributed.accelerator_graph import wrap_with_accelerator_graph
from torchtitan.experiments.graph_trainer.trainer import GraphTrainingEngine
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.observability.kernel_spans import KernelSpanRecorder
from torchtitan.observability.metrics import compute_training_performance_metrics
from torchtitan.observability.profiler import CuspyTraceProfiler, Profiler
from torchtitan.observability.sdc_replayer import SDCReplayer, SDCReplayMismatch
from torchtitan.trainer import Trainer
from torchtitan.training_engine import (
    ForwardBackwardResult,
    LossAndMetrics,
    TrainingEngine,
)


def test_common_imports_do_not_require_dist_moe() -> None:
    """Ordinary engine and recipe imports keep Dist-MoE optional."""
    script = r"""
import importlib.abc
import sys

class BlockDistMoe(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "dist_moe" or fullname.startswith("dist_moe."):
            raise ModuleNotFoundError("blocked optional import", name=fullname)
        return None

sys.meta_path.insert(0, BlockDistMoe())
import torchtitan.config.transform
import torchtitan.training_engine
import torchtitan_recipes.models.deepseek_v3 as recipes

try:
    recipes.deepseek_v3_671b_dist_moe_bf16(seq_len=128)
except ModuleNotFoundError as error:
    assert error.name == "dist_moe"
    assert "optional dist_moe package" in str(error)
else:
    raise AssertionError("Dist-MoE recipe unexpectedly loaded without its package")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _batch(
    loss_token_count: torch.Tensor | None = None,
    routing_token_counts: torch.Tensor | None = None,
) -> TokenizedTrainingMicrobatch:
    """One microbatch produced by ``Trainer.microbatch_generator``.

    Built fresh per call because tests may mutate its model-facing dictionary.
    """
    return TokenizedTrainingMicrobatch(
        input=torch.ones(1),
        labels=torch.ones(1, dtype=torch.long),
        positions=torch.zeros(1, dtype=torch.long),
        padding_mask=torch.zeros(1, dtype=torch.bool),
        loss_token_count=(
            torch.tensor(1) if loss_token_count is None else loss_token_count
        ),
        routing_token_counts=(
            torch.tensor([1]) if routing_token_counts is None else routing_token_counts
        ),
    )


class _DictTrainingMicrobatch(TrainingMicrobatch):
    def __init__(
        self,
        input_dict: dict[str, Any],
        loss_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._input_dict = input_dict
        self._loss_kwargs = loss_kwargs
        self.labels = input_dict["labels"]
        self.loss_token_count = torch.tensor(self.labels.numel())
        self.routing_token_counts = self.loss_token_count.unsqueeze(0)
        self.to_input_dict_calls: list[tuple[torch.device | str, bool]] = []

    def as_input_dict(self) -> dict[str, Any]:
        if self._loss_kwargs is None:
            return dict(self._input_dict)
        return {**self._input_dict, "loss_kwargs": dict(self._loss_kwargs)}

    def to_input_dict(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> dict[str, Any]:
        self.to_input_dict_calls.append((device, non_blocking))
        return super().to_input_dict(device, non_blocking=non_blocking)


def _dict_microbatch(
    input_dict: dict[str, Any],
    loss_kwargs: dict[str, Any] | None = None,
) -> TrainingMicrobatch:
    return _DictTrainingMicrobatch(input_dict, loss_kwargs)


def _training_loop(trainer: TrainingEngine) -> SimpleNamespace:
    if not hasattr(trainer, "optim_step"):
        trainer.optim_step = lambda: TrainingEngine.optim_step(trainer)
        trainer._sum_loss_token_count = partial(
            TrainingEngine._sum_loss_token_count, trainer
        )
        trainer.step_aux_loss_denominators = partial(
            TrainingEngine.step_aux_loss_denominators, trainer
        )
    if not hasattr(trainer.config, "model"):
        trainer.config.model = SimpleNamespace(traverse=lambda _: iter(()))

    return SimpleNamespace(
        engine=trainer,
        config=trainer.config,
        gradient_accumulation_steps=trainer.gradient_accumulation_steps,
        num_pp_microbatches=trainer.num_pp_microbatches,
        metrics_processor=trainer.metrics_processor,
        _local_num_flops_since_last_log=0,
    )


def test_microbatch_generator_preserves_labels() -> None:
    labels = torch.ones(1, dtype=torch.long)
    microbatch = TokenizedTrainingMicrobatch(
        input=torch.ones(1),
        labels=labels,
        positions=torch.zeros(1, dtype=torch.long),
        padding_mask=torch.zeros(1, dtype=torch.bool),
        loss_token_count=torch.tensor(1),
        routing_token_counts=torch.tensor([1]),
    )
    trainer = cast(
        Trainer,
        SimpleNamespace(
            config=SimpleNamespace(
                training=SimpleNamespace(
                    num_tokens_per_microbatch_per_dp_rank=1,
                )
            ),
            metrics_processor=SimpleNamespace(
                ntokens_since_last_log=0,
                data_loading_times=[],
            ),
        ),
    )

    output = next(Trainer.microbatch_generator(trainer, [microbatch]))

    assert output is microbatch
    assert output.labels is labels
    assert trainer.metrics_processor.ntokens_since_last_log == 1


def test_pp_forward_backward_microbatch_group_returns_sentinel_without_last_stage(
    monkeypatch,
) -> None:
    sentinel = torch.full((1,), -1.0)
    trainer = cast(
        TrainingEngine,
        SimpleNamespace(
            pp_has_last_stage=False,
            pp_schedule=SimpleNamespace(step=lambda **kwargs: None),
            parallelism_context=SimpleNamespace(
                activate_spmd=lambda **kwargs: contextlib.nullcontext(),
            ),
            config=SimpleNamespace(
                debug=SimpleNamespace(spmd_typechecking=False),
            ),
            device=torch.device("cpu"),
            _pp_loss_sentinel_on_non_last_stage=sentinel,
        ),
    )
    loss, loss_metrics = TrainingEngine._pp_forward_backward_microbatch_group(
        trainer,
        inputs=None,
        labels=None,
        model_kwargs=[{}],
        loss_kwargs=[{}],
    )

    assert loss is sentinel
    assert loss_metrics == [{}]


def test_pp_forward_backward_microbatch_group_releases_consumed_loss_graphs(
    monkeypatch,
) -> None:
    activation_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    loss_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    loss_containers: list[list[torch.Tensor]] = []
    gradients: list[torch.Tensor] = []

    def schedule_step(**kwargs) -> None:
        loss_containers.append(kwargs["losses"])
        assert "loss_kwargs" not in kwargs
        for value, mb_loss_kwargs in zip((1.0, 2.0), kwargs["loss_kwarg_mbs"]):
            activation = torch.tensor(value, requires_grad=True)
            loss = activation.square().view(())
            loss.backward()
            assert activation.grad is not None
            gradients.append(activation.grad.detach().clone())
            activation_refs.append(weakref.ref(activation))
            loss_refs.append(weakref.ref(loss))
            kwargs["losses"].append(loss)
            mb_loss_kwargs["loss_metrics"]["loss/mean"] = torch.tensor(value)

    trainer = cast(
        TrainingEngine,
        SimpleNamespace(
            pp_has_last_stage=True,
            pp_schedule=SimpleNamespace(step=schedule_step),
            parallelism_context=SimpleNamespace(
                activate_spmd=lambda **kwargs: contextlib.nullcontext(),
            ),
            config=SimpleNamespace(
                debug=SimpleNamespace(spmd_typechecking=False),
            ),
            device=torch.device("cpu"),
        ),
    )
    reporting_loss, loss_metrics = TrainingEngine._pp_forward_backward_microbatch_group(
        trainer,
        inputs=[(torch.ones(1),), (torch.ones(1),)],
        labels=[torch.ones(1), torch.ones(1)],
        model_kwargs=[{}, {}],
        loss_kwargs=[{}, {}],
    )

    torch.testing.assert_close(reporting_loss, torch.tensor(5.0))
    assert loss_metrics == [
        {"loss/mean": torch.tensor(1.0)},
        {"loss/mean": torch.tensor(2.0)},
    ]
    torch.testing.assert_close(torch.stack(gradients), torch.tensor([2.0, 4.0]))
    assert not reporting_loss.requires_grad
    assert reporting_loss.grad_fn is None
    assert loss_containers == [[]]
    assert all(reference() is None for reference in loss_refs)
    assert all(reference() is None for reference in activation_refs)


def test_preprocess_microbatch_groups_prepares_structured_pp_inputs(
    monkeypatch,
) -> None:
    spmd_context_active = False

    @contextlib.contextmanager
    def spmd_context(**kwargs):
        nonlocal spmd_context_active
        spmd_context_active = True
        yield
        spmd_context_active = False

    class _FakeModel:
        def preprocess_inputs(self, input_dict, **kwargs):
            assert spmd_context_active
            return (
                input_dict["input"] + 1,
                input_dict["labels"] + 2,
                {"positions": input_dict["positions"] + 3},
                input_dict["loss_kwargs"],
            )

    trainer = cast(
        TrainingEngine,
        SimpleNamespace(
            pp_has_first_stage=True,
            pp_has_last_stage=True,
            model_parts=[_FakeModel()],
            parallelism_context=SimpleNamespace(
                pp_enabled=True,
                cp=1,
                dp_replicate_enabled=False,
                activate_spmd=spmd_context,
            ),
            max_num_documents=4,
            preprocess_inputs_kwargs={},
            config=SimpleNamespace(
                parallelism="PARA",
                training=SimpleNamespace(
                    num_tokens_per_microbatch_per_dp_rank=1,
                ),
            ),
            ntokens_seen=0,
            local_loss_token_count=0,
            flops_estimator=lambda inputs: 100,
            _forward_backward_num_flops=0,
            device=torch.device("cpu"),
            _aux_loss_denominators=torch.tensor([1.0]),
        ),
    )
    microbatches = [
        _dict_microbatch(
            {
                "input": torch.tensor(1),
                "positions": torch.tensor(10),
                "labels": torch.tensor([3]),
            },
            {"advantages": torch.tensor([0.5])},
        ),
        _dict_microbatch(
            {
                "input": torch.tensor(2),
                "positions": torch.tensor(20),
                "labels": torch.tensor([4]),
            },
            {"advantages": torch.tensor([0.25])},
        ),
    ]
    (
        arg_mbs,
        kwarg_mbs,
        target_mbs,
        loss_kwarg_mbs,
    ) = TrainingEngine._preprocess_microbatch_group(trainer, microbatches)

    assert arg_mbs is not None
    assert target_mbs is not None
    assert loss_kwarg_mbs is not None
    torch.testing.assert_close(arg_mbs[0][0], torch.tensor(2))
    torch.testing.assert_close(arg_mbs[1][0], torch.tensor(3))
    torch.testing.assert_close(kwarg_mbs[0]["positions"], torch.tensor(13))
    torch.testing.assert_close(kwarg_mbs[1]["positions"], torch.tensor(23))
    torch.testing.assert_close(target_mbs[0], torch.tensor([5]))
    torch.testing.assert_close(target_mbs[1], torch.tensor([6]))
    torch.testing.assert_close(loss_kwarg_mbs[0]["advantages"], torch.tensor([0.5]))
    torch.testing.assert_close(loss_kwarg_mbs[1]["advantages"], torch.tensor([0.25]))
    assert trainer.ntokens_seen == 2
    assert trainer.local_loss_token_count == 2
    for microbatch in microbatches:
        assert isinstance(microbatch, _DictTrainingMicrobatch)
        assert microbatch.to_input_dict_calls == [(trainer.device, True)]


def test_pp_forward_backward_passes_loss_kwargs_and_nests_metrics() -> None:
    def pp_forward_backward(**kwargs):
        loss_kwargs = kwargs["loss_kwargs"]
        assert [mb_loss_kwargs["advantages"] for mb_loss_kwargs in loss_kwargs] == [
            0,
            1,
        ]
        metrics = [{"loss/mean": torch.tensor(float(index))} for index in range(2)]
        return torch.tensor(1.0), metrics

    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            parallelism_context=SimpleNamespace(
                pp_enabled=True,
                dp_replicate_enabled=False,
            ),
            model_parts=[],
            _pp_forward_backward_microbatch_group=pp_forward_backward,
        ),
    )

    _, loss_metrics = TrainingEngine._forward_backward_body(
        engine,
        [(None, [{}, {}], None, [{"advantages": 0}, {"advantages": 1}])],
        defer_fsdp_gradient_reduction=False,
    )

    assert loss_metrics == [
        [{"loss/mean": torch.tensor(0.0)}, {"loss/mean": torch.tensor(1.0)}]
    ]


@pytest.mark.parametrize(
    ("per_group_graph", "lazily", "set_to_none"),
    [(False, False, True), (True, False, False), (False, True, True)],
)
def test_forward_backward_runs_whole_accumulation(
    monkeypatch,
    per_group_graph: bool,
    lazily: bool,
    set_to_none: bool,
) -> None:
    captured: dict[str, Any] = {}
    events: list[str] = []

    class _FakeModel:
        def modules(self):
            return iter(())

        def preprocess_inputs(self, input_dict, *, aux_loss_denominators, **kw):
            loss_kwargs = input_dict["loss_kwargs"]
            captured["preprocess_kwargs"] = kw
            events.append(f"preprocess {input_dict['input']}")
            return (
                "INPUTS",
                torch.ones(7),
                {"positions": 1, "aux_loss_denominators": aux_loss_denominators},
                loss_kwargs,
            )

    losses = iter((torch.tensor(1.0), torch.tensor(2.0)))

    def forward_backward_body(*, inputs, labels, model_kwargs, loss_kwargs):
        captured.setdefault("fwd_bwd_args", []).append((inputs, labels, model_kwargs))
        events.append("forward")
        torch.testing.assert_close(loss_kwargs["advantages"], torch.tensor([0.1]))
        assert loss_kwargs["reduction"] == "sum"
        engine.loss_metrics = {"loss/mean": next(losses)}
        return engine.loss_metrics["loss/mean"]

    engine = object.__new__(TrainingEngine)
    engine.model_parts = [_FakeModel()]
    engine.max_num_documents = 4
    engine.parallelism_context = SimpleNamespace(
        pp_enabled=False,
        cp=1,
        dp_replicate_enabled=False,
        activate_spmd=contextlib.nullcontext,
    )
    engine.config = SimpleNamespace(
        parallelism=SimpleNamespace(
            fsdp_defer_gradient_reduction=False,
            fsdp_reshard_after_forward="default",
        ),
        training=SimpleNamespace(
            disable_accelerator_graphs=True,
            num_tokens_per_microbatch_per_dp_rank=7,
            preprocess_microbatch_groups_lazily=lazily,
        ),
    )
    engine.preprocess_inputs_kwargs = {"processor": "VALUE"}
    engine.flops_estimator = lambda inputs: 100
    engine.ntokens_seen = 100
    engine.num_completed_steps = 0
    engine.device = torch.device("cpu")
    engine.garbage_collector = SimpleNamespace(run=MagicMock())
    engine.optim = SimpleNamespace(zero_grad=MagicMock())
    engine._accelerator_graph_per_microbatch_group_enabled = per_group_graph
    engine._step_started = False
    engine._forward_backward_captures_whole_step = False
    engine.sdc_replayer = None
    engine._non_pp_forward_backward_microbatch = forward_backward_body
    engine._run_forward_backward = partial(
        TrainingEngine._forward_backward_body,
        engine,
        defer_fsdp_gradient_reduction=False,
        preprocess_microbatch_groups_lazily=lazily,
    )
    microbatches = [
        _dict_microbatch(
            {"input": index, "labels": torch.zeros(1)},
            {"advantages": torch.tensor([0.1]), "reduction": "sum"},
        )
        for index in range(2)
    ]
    result = TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[microbatch] for microbatch in microbatches],
        aux_loss_denominators=torch.tensor([2.0]),
    )

    torch.testing.assert_close(result.loss, torch.tensor(3.0))
    assert [metrics["loss/mean"].item() for [metrics] in result.loss_metrics] == [
        1.0,
        2.0,
    ]
    assert result.num_flops == 200
    assert engine.ntokens_seen == 114
    # Lazy preprocessing moves each microbatch to the device just before its forward.
    assert events == (
        ["preprocess 0", "forward", "preprocess 1", "forward"]
        if lazily
        else ["preprocess 0", "preprocess 1", "forward", "forward"]
    )
    assert engine.loss is result.loss
    assert engine.local_loss_token_count == 2
    assert engine._step_started
    engine.garbage_collector.run.assert_called_once_with(1)
    engine.optim.zero_grad.assert_called_once_with(set_to_none=set_to_none)
    for microbatch in microbatches:
        assert isinstance(microbatch, _DictTrainingMicrobatch)
        assert microbatch.to_input_dict_calls == [(engine.device, True)]
    for inputs, labels, model_kwargs in captured["fwd_bwd_args"]:
        assert inputs == "INPUTS"
        assert model_kwargs["positions"] == 1
        # Every microbatch gets the call's denominators.
        torch.testing.assert_close(
            model_kwargs["aux_loss_denominators"], torch.tensor([2.0])
        )
        assert labels.numel() == 7
    assert captured["preprocess_kwargs"] == {
        "parallelism_context": engine.parallelism_context,
        "parallelism": engine.config.parallelism,
        "max_num_documents": 4,
        "processor": "VALUE",
    }


def _streaming_engine(
    events: list[str], *, captures_whole_step: bool = False
) -> tuple[TrainingEngine, torch.nn.Parameter, list[torch.Tensor]]:
    """An eager engine whose microbatch loss is ``parameter * input``; the optimizer records
    the gradient it would clip."""
    parameter = torch.nn.Parameter(torch.ones(1))

    class _FakeModel:
        def preprocess_inputs(self, input_dict, *, aux_loss_denominators, **kwargs):
            events.append(
                f"preprocess {int(input_dict['input'])} "
                f"aux {float(aux_loss_denominators)}"
            )
            return input_dict["input"], input_dict["labels"], {}, {}

    def forward_backward_microbatch(*, inputs, labels, model_kwargs, loss_kwargs):
        loss = (parameter * inputs).sum()
        loss.backward()
        engine.loss_metrics = {}
        return loss.detach()

    def zero_grad(*, set_to_none):
        events.append("zero_grad")
        parameter.grad = None

    recorded_gradients: list[torch.Tensor] = []
    engine = object.__new__(TrainingEngine)
    engine.model_parts = [_FakeModel()]
    engine.max_num_documents = None
    engine.parallelism_context = SimpleNamespace(
        pp_enabled=False,
        cp=1,
        dp_enabled=False,
        dp_replicate_enabled=False,
        activate_spmd=contextlib.nullcontext,
    )
    engine.config = SimpleNamespace(
        parallelism=SimpleNamespace(),
        training=SimpleNamespace(
            max_context_length=8,
            num_tokens_per_microbatch_per_dp_rank=8,
            preprocess_microbatch_groups_lazily=False,
        ),
    )
    engine.preprocess_inputs_kwargs = {}
    engine.flops_estimator = lambda inputs: 1
    engine.ntokens_seen = 0
    engine.num_completed_steps = 0
    engine.local_loss_token_count = 0
    engine.device = torch.device("cpu")
    engine.garbage_collector = SimpleNamespace(
        run=lambda step: events.append(f"gc {step}")
    )
    engine.optim = SimpleNamespace(
        parameters=[parameter],
        zero_grad=zero_grad,
        step=lambda loss, *, current_step: (
            recorded_gradients.append(parameter.grad.clone()),
            torch.tensor(0.0),
        )[1],
    )
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine._step_started = False
    engine._forward_backward_captures_whole_step = captures_whole_step
    engine.sdc_replayer = None
    engine._non_pp_forward_backward_microbatch = forward_backward_microbatch
    engine._run_forward_backward = partial(
        TrainingEngine._forward_backward_body,
        engine,
        defer_fsdp_gradient_reduction=False,
    )
    return engine, parameter, recorded_gradients


def _microbatch(value: float, num_loss_tokens: int) -> _DictTrainingMicrobatch:
    """A microbatch with one input value and ``num_loss_tokens`` labels."""
    return _dict_microbatch(
        {"input": torch.tensor([value]), "labels": torch.zeros(num_loss_tokens)}
    )


def test_streamed_forward_backward_calls_form_one_step() -> None:
    events: list[str] = []
    engine, parameter, recorded_gradients = _streaming_engine(events)

    first_result = TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[_microbatch(1.0, 3)], [_microbatch(2.0, 4)]],
        aux_loss_denominators=torch.tensor([1.0]),
    )
    second_result = TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[_microbatch(3.0, 5)], [_microbatch(4.0, 6)]],
        aux_loss_denominators=torch.tensor([2.0]),
    )
    TrainingEngine.optim_step(engine)

    # The step's first call zeroes the gradients; the second adds to them. Each call's
    # microbatches get that call's auxiliary-loss denominators.
    assert events == [
        "gc 1",
        "zero_grad",
        "preprocess 1 aux 1.0",
        "preprocess 2 aux 1.0",
        "preprocess 3 aux 2.0",
        "preprocess 4 aux 2.0",
    ]
    torch.testing.assert_close(engine.loss, torch.tensor(10.0))
    # Summed gradient 1 + 2 + 3 + 4, divided once by the step's 3 + 4 + 5 + 6 loss tokens.
    torch.testing.assert_close(recorded_gradients, [torch.tensor([10.0 / 18])])
    assert engine.local_loss_token_count == 18
    torch.testing.assert_close(engine.global_loss_token_count, torch.tensor(18))
    # Each call reports its own microbatches' FLOPs; the RL trainer adds them up.
    assert (first_result.num_flops, second_result.num_flops) == (2, 2)
    assert not engine._step_started

    # The call after optim_step starts the next step.
    events.clear()
    TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[_microbatch(5.0, 2)]],
        aux_loss_denominators=torch.tensor([1.0]),
    )
    assert events == ["gc 2", "zero_grad", "preprocess 5 aux 1.0"]
    assert engine.local_loss_token_count == 2
    torch.testing.assert_close(engine.loss, torch.tensor(5.0))
    torch.testing.assert_close(parameter.grad, torch.tensor([5.0]))


@pytest.mark.parametrize("captures_whole_step", [False, True])
def test_a_captured_step_takes_one_forward_backward_call(
    captures_whole_step: bool,
) -> None:
    events: list[str] = []
    engine, _, _ = _streaming_engine(events, captures_whole_step=captures_whole_step)
    TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[_microbatch(1.0, 3)]],
        aux_loss_denominators=torch.tensor([1.0]),
    )
    events.clear()

    if not captures_whole_step:
        TrainingEngine.forward_backward(
            engine,
            microbatch_groups=[[_microbatch(2.0, 4)]],
            aux_loss_denominators=torch.tensor([1.0]),
        )
        assert events == ["preprocess 2 aux 1.0"]
        return
    # A whole-step graph sees only one call's gradients.
    with pytest.raises(
        RuntimeError, match="each optimizer step in one forward_backward"
    ):
        TrainingEngine.forward_backward(
            engine,
            microbatch_groups=[[_microbatch(2.0, 4)]],
            aux_loss_denominators=torch.tensor([1.0]),
        )
    assert events == []


@pytest.mark.parametrize("preprocess_lazily", [False, True])
def test_sdc_replay_checks_each_streamed_call(preprocess_lazily: bool) -> None:
    """Every call of a checked step is replayed; the second starts with the first's gradients."""
    events: list[str] = []
    engine, parameter, recorded_gradients = _streaming_engine(events)
    engine.config.training.preprocess_microbatch_groups_lazily = preprocess_lazily
    module = torch.nn.Module()
    module.weight = parameter
    engine.sdc_replayer = SDCReplayer(
        SDCReplayer.Config(num_steps=1, num_replays=2),
        modules=[module],
        device=torch.device("cpu"),
    )

    TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[_microbatch(1.0, 3)], [_microbatch(2.0, 4)]],
        aux_loss_denominators=torch.tensor([1.0]),
    )
    TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[_microbatch(3.0, 5)], [_microbatch(4.0, 6)]],
        aux_loss_denominators=torch.tensor([1.0]),
    )
    TrainingEngine.optim_step(engine)

    # Each microbatch is preprocessed once, though each call runs 3 times.
    assert events == [
        "gc 1",
        "zero_grad",
        "preprocess 1 aux 1.0",
        "preprocess 2 aux 1.0",
        "preprocess 3 aux 1.0",
        "preprocess 4 aux 1.0",
    ]
    assert engine.local_loss_token_count == 18
    # The same gradient as unchecked calls: 1 + 2 + 3 + 4, divided by 3 + 4 + 5 + 6.
    torch.testing.assert_close(recorded_gradients, [torch.tensor([10.0 / 18])])
    assert not engine.sdc_replayer.checks_current_step


def test_accelerator_graph_wrapper_returns_graph_owned_output():
    class PassthroughAcceleratorGraphWrapper:
        def __init__(
            self,
            fn,
            example_inputs,
            *,
            num_warmup_iterations,
            prepare_for_capture,
            name,
            annotation_config,
        ):
            self.fn = fn
            assert num_warmup_iterations == 0
            assert prepare_for_capture is None
            assert name is None

        def __call__(self, *args):
            return self.fn(*args)

    graph_loss = torch.tensor(0.0)
    fwd_bwd = MagicMock(return_value=graph_loss)

    with (
        patch("torchtitan.distributed.accelerator_graph.utils.device_type", "cuda"),
        patch(
            "torch.accelerator.current_accelerator",
            return_value=torch.device("cuda"),
        ),
        patch.object(torch.version, "hip", None),
        patch(
            "torchtitan.distributed.accelerator_graph.AcceleratorGraphWrapper",
            PassthroughAcceleratorGraphWrapper,
        ),
    ):
        runner = wrap_with_accelerator_graph(fwd_bwd)
        for value in (1.0, 2.0, 3.0):
            graph_loss.fill_(value)
            loss = runner(
                torch.ones(1),
                torch.ones(1),
                {"position": torch.ones(1)},
            )
            # Sanity check that the wrapper returns the same graph-owned object.
            assert loss is graph_loss

    assert fwd_bwd.call_count == 3
    _, _, extra_kwargs = fwd_bwd.call_args.args
    torch.testing.assert_close(extra_kwargs["position"], torch.ones(1))


def test_accelerator_graph_wrapper_preserves_structured_args_and_kwargs():
    class PassthroughAcceleratorGraphWrapper:
        def __init__(
            self,
            fn,
            example_inputs,
            *,
            num_warmup_iterations,
            prepare_for_capture,
            name,
            annotation_config,
        ):
            self.fn = fn
            assert num_warmup_iterations == 0
            assert prepare_for_capture is None
            assert name is None

        def __call__(self, *args):
            return self.fn(*args)

    fn = MagicMock(side_effect=lambda batches, *, scale: batches[1]["x"] * scale)
    with (
        patch("torchtitan.distributed.accelerator_graph.utils.device_type", "cuda"),
        patch(
            "torch.accelerator.current_accelerator",
            return_value=torch.device("cuda"),
        ),
        patch.object(torch.version, "hip", None),
        patch(
            "torchtitan.distributed.accelerator_graph.AcceleratorGraphWrapper",
            PassthroughAcceleratorGraphWrapper,
        ),
    ):
        run = wrap_with_accelerator_graph(fn)
        output = run(
            [{"x": torch.tensor(1.0)}, {"x": torch.tensor(2.0)}],
            scale=torch.tensor(3.0),
        )

    torch.testing.assert_close(output, torch.tensor(6.0))
    fn.assert_called_once()
    batches = fn.call_args.args[0]
    torch.testing.assert_close(batches[0]["x"], torch.tensor(1.0))
    torch.testing.assert_close(batches[1]["x"], torch.tensor(2.0))
    torch.testing.assert_close(fn.call_args.kwargs["scale"], torch.tensor(3.0))


@pytest.mark.parametrize(
    ("profiler", "annotation_config"),
    [
        (Profiler.Config(), None),
        (
            Profiler.Config(trace=CuspyTraceProfiler.Config()),
            {"backend": "cupti", "key_by": "auto"},
        ),
        (
            Profiler.Config(trace=CuspyTraceProfiler.Config(record_py_stacks=True)),
            {"backend": "cupti", "key_by": "auto", "record_py_stacks": True},
        ),
        (
            Profiler.Config(
                trace=CuspyTraceProfiler.Config(record_py_stacks=True),
                kernel_spans=KernelSpanRecorder.Config(),
            ),
            {"backend": "cupti", "key_by": "exec", "record_py_stacks": True},
        ),
    ],
)
def test_training_engine_configures_gradient_accumulation_accelerator_graph(
    profiler: Profiler.Config, annotation_config: dict[str, Any] | None
) -> None:
    model = torch.nn.Linear(2, 2)
    eager_forward_backward = MagicMock(return_value=(torch.tensor(1.0), []))
    accelerator_graph_forward_backward = MagicMock(return_value=(torch.tensor(2.0), []))
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            config=SimpleNamespace(
                dist_moe_runtime=None,
                sdc_replayer=None,
                debug=SimpleNamespace(spmd_typechecking=False),
                profiler=profiler,
                training=SimpleNamespace(
                    accelerator_graph_per_microbatch_group=False,
                    disable_accelerator_graphs=False,
                ),
                parallelism=SimpleNamespace(
                    enable_sequence_parallel=False,
                    fsdp_defer_gradient_reduction=True,
                    fsdp_reshard_after_forward="never",
                ),
            ),
            parallelism_context=SimpleNamespace(pp_enabled=False),
            model_parts=[model],
            _forward_backward_body=eager_forward_backward,
        ),
    )

    with (
        patch(
            "torchtitan.training_engine.wrap_fwd_bwd_with_accelerator_graph",
            return_value=accelerator_graph_forward_backward,
        ) as wrap,
        patch(
            "torchtitan.training_engine.accelerator_graphs_supported", return_value=True
        ),
        patch("torch.cuda.graph_annotations.is_available", return_value=True),
    ):
        TrainingEngine._initialize_forward_backward(engine)
        loss, _ = engine._run_forward_backward([(), ()])
        torch.testing.assert_close(loss, torch.tensor(2.0))

    wrap.assert_called_once()
    assert wrap.call_args.kwargs["num_warmup_iterations"] == 2
    assert tuple(wrap.call_args.kwargs["parameters"]) == tuple(model.parameters())
    assert wrap.call_args.kwargs["annotation_config"] == annotation_config
    accelerator_graph_forward_backward.assert_called_once()
    assert engine._forward_backward_accelerator_graph_enabled
    assert engine._forward_backward_captures_whole_step


def test_training_engine_replays_one_accelerator_graph_per_microbatch_group() -> None:
    graph_loss = torch.tensor(0.0)
    graph_metric = torch.tensor(0.0)

    def run_group(
        microbatch_groups: list[tuple[int]],
        *,
        preprocess_microbatch_groups_lazily: bool,
    ) -> LossAndMetrics:
        assert len(microbatch_groups) == 1
        assert not preprocess_microbatch_groups_lazily
        graph_loss.fill_(microbatch_groups[0][0])
        graph_metric.fill_(microbatch_groups[0][0])
        return graph_loss, [[{"group": graph_metric}]]

    group_runner = MagicMock(side_effect=run_group)
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            config=SimpleNamespace(
                dist_moe_runtime=None,
                sdc_replayer=None,
                debug=SimpleNamespace(spmd_typechecking=False),
                profiler=Profiler.Config(),
                training=SimpleNamespace(
                    accelerator_graph_per_microbatch_group=True,
                    disable_accelerator_graphs=False,
                ),
                parallelism=SimpleNamespace(
                    fsdp_defer_gradient_reduction=False,
                ),
            ),
            parallelism_context=SimpleNamespace(pp_enabled=False),
            _forward_backward_body=MagicMock(),
            # Set by TrainingEngine.__init__.
            _forward_backward_captures_whole_step=False,
        ),
    )

    with (
        patch(
            "torchtitan.training_engine.wrap_with_accelerator_graph",
            return_value=group_runner,
        ) as wrap_group,
        patch(
            "torchtitan.training_engine.wrap_fwd_bwd_with_accelerator_graph"
        ) as wrap_step,
        patch(
            "torchtitan.training_engine.accelerator_graphs_supported", return_value=True
        ),
    ):
        TrainingEngine._initialize_forward_backward(engine)
        loss, loss_metrics = engine._run_forward_backward(
            [(1,), (2,), (3,)], preprocess_microbatch_groups_lazily=False
        )

    torch.testing.assert_close(loss, torch.tensor(6.0))
    assert [metrics["group"].item() for [metrics] in loss_metrics] == [
        1.0,
        2.0,
        3.0,
    ]
    assert engine._accelerator_graph_per_microbatch_group_enabled
    assert engine._forward_backward_accelerator_graph_enabled
    assert not engine._forward_backward_captures_whole_step
    wrap_group.assert_called_once()
    wrap_step.assert_not_called()
    assert [call.args[0] for call in group_runner.call_args_list] == [
        [(1,)],
        [(2,)],
        [(3,)],
    ]


def test_training_engine_skips_gradient_accumulation_graph_when_unsupported() -> None:
    eager_forward_backward = MagicMock(return_value=(torch.tensor(1.0), []))
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            config=SimpleNamespace(
                dist_moe_runtime=None,
                sdc_replayer=None,
                debug=SimpleNamespace(spmd_typechecking=False),
                training=SimpleNamespace(
                    accelerator_graph_per_microbatch_group=False,
                    disable_accelerator_graphs=False,
                    preprocess_microbatch_groups_lazily=False,
                ),
                parallelism=SimpleNamespace(
                    enable_sequence_parallel=False,
                    fsdp_defer_gradient_reduction=False,
                ),
            ),
            parallelism_context=SimpleNamespace(pp_enabled=False),
            _forward_backward_body=eager_forward_backward,
            # Set by TrainingEngine.__init__.
            _forward_backward_captures_whole_step=False,
        ),
    )

    with (
        patch("torchtitan.training_engine.wrap_fwd_bwd_with_accelerator_graph") as wrap,
        patch(
            "torchtitan.training_engine.accelerator_graphs_supported",
            return_value=False,
        ),
    ):
        TrainingEngine._initialize_forward_backward(engine)
        loss, _ = engine._run_forward_backward([])
        torch.testing.assert_close(loss, torch.tensor(1.0))

    eager_forward_backward.assert_called_once()
    wrap.assert_not_called()
    assert not engine._forward_backward_accelerator_graph_enabled
    assert not engine._forward_backward_captures_whole_step


def test_graph_training_engine_rejects_optimizer_accelerator_graph() -> None:
    config = SimpleNamespace(optim=SimpleNamespace(enable_accelerator_graph=True))

    with (
        patch.object(TrainingEngine, "__init__") as init,
        pytest.raises(ValueError, match="not supported with GraphTrainer"),
    ):
        GraphTrainingEngine(
            config,
            model_config=MagicMock(),
            precision=MagicMock(),
            max_num_documents=None,
            output_dir="",
        )

    init.assert_not_called()


def test_graph_training_engine_rejects_local_compile() -> None:
    config = SimpleNamespace(optim=SimpleNamespace(enable_accelerator_graph=False))

    with (
        patch.object(TrainingEngine, "__init__") as init,
        pytest.raises(ValueError, match="local_compile"),
    ):
        GraphTrainingEngine(
            config,
            model_config=SimpleNamespace(
                local_compile=SimpleNamespace(regions=["loss"])
            ),
            precision=MagicMock(),
            max_num_documents=None,
            output_dir="",
        )

    init.assert_not_called()


def test_optim_update_clips_before_parameter_update() -> None:
    events = []
    optimizers = MagicMock()
    optimizers.step.side_effect = lambda: events.append("step")
    optim = object.__new__(Optim)
    optim.config = SimpleNamespace(max_norm=1.0)
    optim.parallelism_context = SimpleNamespace(
        pp_enabled=False,
        ep_enabled=False,
        get_optional_mesh=lambda name: None,
    )
    optim.parameters = []
    optim.optimizers = optimizers
    optim.gradient_clipper = GradientClipper(GradientClipper.Config())

    def clip_grad_norm(*args, **kwargs):
        events.append("clip")
        return torch.tensor(2.0)

    with patch(
        "torchtitan.components.optim.optim.dist_utils.clip_grad_norm_",
        side_effect=clip_grad_norm,
    ):
        grad_norm = optim._update(torch.tensor(1.0))

    torch.testing.assert_close(grad_norm, torch.tensor(2.0))
    assert events == ["clip", "step"]


def test_initialize_optim_builds_component() -> None:
    optim = MagicMock()
    optim_config = SimpleNamespace(build=MagicMock(return_value=optim))
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            config=SimpleNamespace(
                optim=optim_config,
                profiler=Profiler.Config(),
                training=SimpleNamespace(steps=10),
            ),
            model_parts=[MagicMock()],
            pp_has_last_stage=True,
            model_cls=SimpleNamespace(_register_optimizer_hooks=MagicMock()),
            parallelism_context=MagicMock(),
        ),
    )

    TrainingEngine._initialize_optim(engine)

    optim_config.build.assert_called_once_with(
        model_parts=engine.model_parts,
        parallelism_context=engine.parallelism_context,
        training_steps=10,
        pp_has_last_stage=True,
        cuda_graph_annotation_config=None,
    )
    engine.model_cls._register_optimizer_hooks.assert_called_once_with(
        optim.optimizers,
        engine.model_parts,
        engine.parallelism_context,
    )


def _optim_step_engine(
    *, local_loss_token_count: int, events: list[str] | None = None
) -> tuple[TrainingEngine, torch.nn.Parameter]:
    events = [] if events is None else events
    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([8.0, 4.0])
    loss = torch.tensor(1.0)
    optim = SimpleNamespace(
        parameters=[parameter, torch.nn.Parameter(torch.zeros(1))],
        step=lambda actual_loss, *, current_step: (
            events.append(f"optimization_{current_step}"),
            torch.testing.assert_close(actual_loss, loss),
            torch.tensor(2.0),
        )[2],
    )
    engine = object.__new__(TrainingEngine)
    engine.num_completed_steps = 2
    engine.loss = loss
    engine.local_loss_token_count = local_loss_token_count
    engine._step_started = True
    engine.device = torch.device("cpu")
    engine.parallelism_context = SimpleNamespace(dp_enabled=False)
    engine.checkpointer = SimpleNamespace(
        maybe_wait_for_staging=lambda: events.append("checkpoint")
    )
    engine.optim = optim
    engine.sdc_replayer = None
    return engine, parameter


def test_optim_step_divides_gradients_once_by_loss_token_count() -> None:
    events: list[str] = []
    engine, parameter = _optim_step_engine(local_loss_token_count=4, events=events)

    grad_norm = TrainingEngine.optim_step(engine)

    torch.testing.assert_close(grad_norm, torch.tensor(2.0))
    assert events == ["checkpoint", "optimization_3"]
    assert engine.num_completed_steps == 3
    torch.testing.assert_close(parameter.grad, torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(engine.global_loss_token_count, torch.tensor(4))
    assert not engine._step_started
    # A second optim_step without forward_backward would divide the same gradients again.
    with pytest.raises(RuntimeError, match="needs a forward_backward call"):
        TrainingEngine.optim_step(engine)
    torch.testing.assert_close(parameter.grad, torch.tensor([2.0, 1.0]))
    assert engine.num_completed_steps == 3


def test_optim_step_keeps_gradients_of_a_step_without_loss_tokens() -> None:
    engine, parameter = _optim_step_engine(local_loss_token_count=0)

    TrainingEngine.optim_step(engine)

    torch.testing.assert_close(parameter.grad, torch.tensor([8.0, 4.0]))
    torch.testing.assert_close(engine.global_loss_token_count, torch.tensor(0))
    assert engine.num_completed_steps == 3


@pytest.fixture
def no_registered_aux_losses():
    """Hide aux-loss metric groups registered by models built in earlier tests.

    ``AuxLoss._group_counts`` is process-global and never shrinks, so groups from
    an MoE model built elsewhere would make this mock-model step try to log
    them.
    """
    saved_group_counts = dict(AuxLoss._group_counts)
    AuxLoss._group_counts.clear()
    yield
    AuxLoss._group_counts.clear()
    AuxLoss._group_counts.update(saved_group_counts)


@pytest.mark.parametrize("failure_kind", ["none", "oom", "wrapped_oom"])
def test_train_passes_failure_to_profiler_close(failure_kind: str) -> None:
    """train() passes the failure that ended it, or None, to the memory snapshot.

    ``MemorySnapshotProfiler.close`` writes the exit snapshot only on an OOM.
    """
    oom = torch.OutOfMemoryError("test OOM")
    failure = None
    if failure_kind == "oom":
        failure = oom
    elif failure_kind == "wrapped_oom":
        # Pipeline parallelism wraps the OOM it catches in a RuntimeError.
        failure = RuntimeError("pipeline failure")
        failure.__cause__ = oom
    profiler = Profiler(Profiler.Config())
    memory_snapshot = MagicMock()
    profiler.memory_snapshot = memory_snapshot
    engine = SimpleNamespace(
        num_completed_steps=0,
        load_checkpoint=MagicMock(),
        start_profiler=MagicMock(),
        profiler=profiler,
    )
    engine.close_profiler = partial(TrainingEngine.close_profiler, engine)
    trainer = cast(
        Trainer,
        SimpleNamespace(
            config=SimpleNamespace(),
            engine=engine,
            dataloader=object(),
            metrics_processor=MagicMock(),
            microbatch_generator=MagicMock(return_value=iter(())),
            should_continue_training=MagicMock(return_value=failure is not None),
            train_step=MagicMock(side_effect=failure),
        ),
    )

    if failure is None:
        with patch("torchtitan.trainer.torch.distributed.get_rank", return_value=1):
            Trainer.train(trainer)
        memory_snapshot.close.assert_called_once_with(None)
    else:
        with pytest.raises(type(failure)) as excinfo:
            Trainer.train(trainer)
        assert excinfo.value is failure
        memory_snapshot.close.assert_called_once_with(failure)


@pytest.fixture
def fake_dp_mesh():
    """An 8-way DP mesh on a fake process group, whose collectives change nothing."""
    dist.init_process_group("fake", rank=0, world_size=8)
    yield init_device_mesh("cpu", (8,), mesh_dim_names=("dp",))
    dist.destroy_process_group()


@pytest.mark.parametrize("fake_dp", [False, True])
@pytest.mark.usefixtures("no_registered_aux_losses")
def test_trainer_accumulates_reused_accelerator_graph_losses(fake_dp, request):
    dp_mesh = request.getfixturevalue("fake_dp_mesh") if fake_dp else None
    graph_loss = torch.tensor(0.0)
    loss_values = iter((1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    passed_aux_loss_denominators: list[torch.Tensor] = []

    def forward_backward(*, microbatch_groups, aux_loss_denominators):
        assert len(microbatch_groups) == 3
        passed_aux_loss_denominators.append(aux_loss_denominators)
        trainer.local_loss_token_count = sum(
            int(microbatch.loss_token_count)
            for microbatch_group in microbatch_groups
            for microbatch in microbatch_group
        )
        trainer._step_started = True
        graph_loss.fill_(sum(next(loss_values) for _ in microbatch_groups))
        # A token-summed /mean metric of 3 per group, like the losses.
        loss_metrics = [
            [{"ce_loss/mean": torch.tensor(3.0)}] for _ in microbatch_groups
        ]
        return ForwardBackwardResult(graph_loss, loss_metrics, 600)

    metrics_processor = SimpleNamespace(
        should_log=MagicMock(return_value=True),
        step_last_log=0,
        reset=MagicMock(),
        log_async=MagicMock(),
        flush=MagicMock(),
    )
    trainer = cast(
        TrainingEngine,
        SimpleNamespace(
            config=SimpleNamespace(
                training=SimpleNamespace(
                    accelerator_graph_per_microbatch_group=False,
                    disable_accelerator_graphs=False,
                ),
            ),
            optim=SimpleNamespace(
                parameters=[],
                zero_grad=MagicMock(),
                lr_schedulers=SimpleNamespace(
                    get_metrics=MagicMock(return_value={}),
                ),
                step=MagicMock(return_value=torch.tensor(4.0)),
            ),
            parallelism_context=SimpleNamespace(
                dp_enabled=fake_dp,
                dp_replicate=1,
                dp_shard=1,
                pp_enabled=False,
                dp_cp_enabled=fake_dp,
                ep_enabled=False,
                dp_replicate_enabled=False,
                get_mesh=lambda name: dp_mesh,
                get_optional_mesh=lambda name: dp_mesh,
            ),
            gradient_accumulation_steps=3,
            num_pp_microbatches=1,
            device=torch.device("cpu"),
            forward_backward=forward_backward,
            loss=graph_loss,
            sdc_replayer=None,
            model_parts=[],
            model_config=SimpleNamespace(
                mtp_layers=None, traverse=lambda config_type: iter(())
            ),
            checkpointer=SimpleNamespace(maybe_wait_for_staging=MagicMock()),
            metrics_processor=metrics_processor,
            num_completed_steps=0,
            ntokens_seen=3,
        ),
    )
    # 4 routed tokens each; 2, 1 and 0 of them are loss tokens.
    data_iterator = iter(
        [_batch(torch.tensor(count), torch.tensor([4])) for count in (2, 1, 0)]
    )

    Trainer.train_step(_training_loop(trainer), data_iterator)

    # One denominator for the step: 12 routed tokens per 3 loss tokens.
    torch.testing.assert_close(passed_aux_loss_denominators, [torch.tensor([4.0])])
    metrics_processor.log_async.assert_called_once()
    args, kwargs = metrics_processor.log_async.call_args
    assert args[0] == 1
    # The summed loss 1 + 2 + 3 over the step's 3 loss tokens, and grad_norm.
    assert [float(value) for value in args[1:]] == [2.0, 2.0, 4.0]
    # The summed metric 3 + 3 + 3 over the step's 3 loss tokens.
    assert {k: float(v) for k, v in kwargs["extra_metrics"].items()} == {
        "n_tokens_seen": 3,
        "ce_loss/mean": 3.0,
    }
    # A fake process group sums nothing, so the DP mean is the local value.
    assert float(kwargs["num_flops"]) == 600.0
    torch.testing.assert_close(
        kwargs["trace_scalars"], {"global_valid_tokens": torch.tensor(3)}
    )
    # The first step after loading starts a new metrics window.
    metrics_processor.reset.assert_called_once()
    assert trainer.num_completed_steps == 1

    metrics_processor.should_log.return_value = False
    metrics_processor.log_async.reset_mock()
    metrics_processor.reset.reset_mock()
    Trainer.train_step(
        _training_loop(trainer),
        data_iterator=iter([_batch() for _ in range(3)]),
    )

    metrics_processor.log_async.assert_not_called()
    # The step emits the previous logged step after queuing its own work.
    metrics_processor.flush.assert_called()
    # A step in the middle of a window does not start a new one.
    metrics_processor.reset.assert_not_called()
    assert trainer.num_completed_steps == 2


@pytest.mark.parametrize("has_aux_loss", [True, False])
def test_step_aux_loss_denominators_sum_counts_over_dp_in_one_all_reduce(
    monkeypatch, has_aux_loss: bool
) -> None:
    all_reduced: list[torch.Tensor] = []

    def dist_sum_tensor(counts, mesh):
        all_reduced.append(counts.clone())
        # The other DP rank has 6 loss tokens and 8 routed tokens.
        return counts + torch.tensor([6, 8])

    monkeypatch.setattr(
        "torchtitan.training_engine.dist_utils.dist_sum_tensor", dist_sum_tensor
    )
    aux_loss_configs = [("router.aux_loss", AuxLoss.Config(coeff=1.0))] * has_aux_loss
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            device=torch.device("cpu"),
            parallelism_context=SimpleNamespace(
                dp_enabled=True, get_mesh=lambda name: name
            ),
            model_config=SimpleNamespace(
                traverse=lambda config_type: iter(aux_loss_configs)
            ),
        ),
    )

    # This rank: 4 routed tokens per microbatch, 2 and 0 of them loss tokens.
    denominators = TrainingEngine.step_aux_loss_denominators(
        engine,
        [
            [_batch(torch.tensor(2), torch.tensor([4]))],
            [_batch(torch.tensor(0), torch.tensor([4]))],
        ],
    )

    if has_aux_loss:
        # One all-reduce of [loss tokens, routed tokens]; then 16 routed per 8 loss tokens.
        torch.testing.assert_close(all_reduced, [torch.tensor([2, 8])])
        torch.testing.assert_close(denominators, torch.tensor([2.0]))
    else:
        # No auxiliary loss reads D: no collective, and this rank's 8 / 2.
        assert all_reduced == []
        torch.testing.assert_close(denominators, torch.tensor([4.0]))


class TestTrainStepLossMetricsUnderCP(DTensorTestBase):
    device_type = "cpu"

    @property
    def world_size(self):
        return 4

    @with_comms
    def test_max_loss_is_max_of_dp_rank_means(self):
        # DP2 x CP2. The collator counts the valid tokens of the whole CP group,
        # 4 per DP rank. The CP ranks of DP rank 0 hold loss sums 3 and 1, and
        # those of DP rank 1 hold 4 and 4, so the DP rank means are 1 and 2.
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "cp"))
        meshes = {
            "dp": mesh["dp"],
            "cp": mesh["cp"],
            "loss": mesh["dp", "cp"]._flatten("loss"),
        }
        local_loss_sum = (3.0, 1.0, 4.0, 4.0)[self.rank]
        metrics_processor = SimpleNamespace(
            should_log=MagicMock(return_value=True),
            step_last_log=1,
            log_async=MagicMock(),
            flush=MagicMock(),
        )
        engine = SimpleNamespace(
            config=SimpleNamespace(),
            optim=SimpleNamespace(
                lr_schedulers=SimpleNamespace(get_metrics=MagicMock(return_value={}))
            ),
            parallelism_context=SimpleNamespace(
                dp_enabled=True,
                dp_cp_enabled=True,
                get_mesh=meshes.__getitem__,
                get_optional_mesh=meshes.get,
            ),
            gradient_accumulation_steps=1,
            num_pp_microbatches=1,
            device=torch.device("cpu"),
            step_aux_loss_denominators=MagicMock(return_value=torch.tensor([1.0])),
            forward_backward=MagicMock(
                return_value=ForwardBackwardResult(torch.tensor(local_loss_sum), [], 0)
            ),
            optim_step=MagicMock(return_value=torch.tensor(1.0)),
            local_loss_token_count=4,
            global_loss_token_count=torch.tensor(8),
            metrics_processor=metrics_processor,
            num_completed_steps=0,
            ntokens_seen=0,
        )

        with patch("torchtitan.trainer.collect_aux_loss_metrics", return_value={}):
            Trainer.train_step(
                _training_loop(cast(TrainingEngine, engine)),
                iter([_batch(loss_token_count=torch.tensor(4))]),
            )

        _, global_avg_loss, global_max_loss, _ = metrics_processor.log_async.call_args[
            0
        ]
        torch.testing.assert_close(global_avg_loss, torch.tensor(1.5))
        torch.testing.assert_close(global_max_loss, torch.tensor(2.0))


@pytest.mark.parametrize("disable_accelerator_graphs", [False, True])
@pytest.mark.parametrize("per_group", [False, True])
def test_engine_prepares_pp_metadata_before_accelerator_graph(
    disable_accelerator_graphs, per_group
):
    engine = object.__new__(TrainingEngine)
    engine.config = SimpleNamespace(
        dist_moe_runtime=None,
        sdc_replayer=None,
        profiler=Profiler.Config(),
        training=SimpleNamespace(
            disable_accelerator_graphs=disable_accelerator_graphs,
            accelerator_graph_per_microbatch_group=per_group,
            preprocess_microbatch_groups_lazily=False,
        ),
        parallelism=SimpleNamespace(fsdp_defer_gradient_reduction=False),
        debug=SimpleNamespace(spmd_typechecking=False),
    )
    engine.parallelism_context = SimpleNamespace(
        pp_enabled=True, activate_spmd=lambda **kwargs: contextlib.nullcontext()
    )
    engine.device = torch.device("cpu")
    engine.model_parts = [torch.nn.Linear(4, 4)]
    engine.pp_schedule = MagicMock()
    with (
        patch(
            "torchtitan.training_engine.accelerator_graphs_supported", return_value=True
        ),
        patch("torchtitan.training_engine.wrap_with_accelerator_graph") as wrap_group,
        patch(
            "torchtitan.training_engine.wrap_fwd_bwd_with_accelerator_graph"
        ) as wrap_update,
        patch(
            "torchtitan.training_engine.prepare_pipeline_schedule_for_accelerator_graph"
        ) as prepare,
    ):
        engine._initialize_forward_backward()
        prepare.assert_not_called()
        if disable_accelerator_graphs:
            wrap_group.assert_not_called()
            wrap_update.assert_not_called()
            return
        wrap = wrap_group if per_group else wrap_update
        inputs, labels = torch.ones(1, 4), torch.zeros(1, 4)
        advantages = torch.ones(1, 4)
        # PP layout: (arg_mbs, kwarg_mbs, target_mbs, loss_kwarg_mbs).
        group = ([(inputs,)], [{}], [labels], [{"advantages": advantages}])
        # The graph wrapper passes the call's keywords to prepare_for_capture too.
        wrap.call_args.kwargs["prepare_for_capture"](
            [group], preprocess_microbatch_groups_lazily=False
        )
        assert prepare.call_args.args == (engine.pp_schedule,)
        assert prepare.call_args.kwargs["args"] == (inputs,)
        assert prepare.call_args.kwargs["target"] is labels
        loss_kwargs = prepare.call_args.kwargs["loss_kwargs"]
        assert loss_kwargs.keys() == {"advantages"}
        assert loss_kwargs["advantages"] is advantages


def test_engine_replay_checks_whole_accumulation() -> None:
    run_forward_backward = MagicMock(return_value=(torch.tensor(1.0), []))

    def replay(fn, **kwargs):
        fn()
        return fn()

    replayer = SimpleNamespace(run_fwd_bwd=MagicMock(side_effect=replay))
    engine = object.__new__(TrainingEngine)
    engine.config = SimpleNamespace(
        training=SimpleNamespace(
            disable_accelerator_graphs=True,
            preprocess_microbatch_groups_lazily=False,
            num_tokens_per_microbatch_per_dp_rank=1,
        ),
        parallelism=SimpleNamespace(
            fsdp_defer_gradient_reduction=False,
            fsdp_reshard_after_forward="default",
        ),
    )
    engine.parallelism_context = SimpleNamespace(
        dp_enabled=False, pp_enabled=False, cp=1, activate_spmd=contextlib.nullcontext
    )
    engine.model_parts = [
        SimpleNamespace(
            preprocess_inputs=lambda batch, **kwargs: (
                batch["input"],
                batch["labels"],
                {},
                {},
            )
        )
    ]
    engine.max_num_documents = None
    engine.preprocess_inputs_kwargs = {}
    engine.ntokens_seen = 0
    engine.device = torch.device("cpu")
    engine.garbage_collector = SimpleNamespace(run=MagicMock())
    engine.optim = SimpleNamespace(zero_grad=MagicMock())
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine._step_started = False
    engine._forward_backward_captures_whole_step = True
    engine.sdc_replayer = replayer
    engine.num_completed_steps = 0
    engine.flops_estimator = MagicMock(return_value=100)
    engine._run_forward_backward = run_forward_backward

    result = TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[_batch()], [_batch()]],
        aux_loss_denominators=torch.tensor([1.0]),
    )

    replayer.run_fwd_bwd.assert_called_once()
    assert replayer.run_fwd_bwd.call_args.kwargs["step"] == 1
    assert callable(replayer.run_fwd_bwd.call_args.kwargs["get_loss"])
    assert run_forward_backward.call_count == 2
    assert engine.flops_estimator.call_count == 2
    assert result.num_flops == 200

    engine._step_started = False  # optim_step ends the step.
    next_result = TrainingEngine.forward_backward(
        engine,
        microbatch_groups=[[_batch()]],
        aux_loss_denominators=torch.tensor([1.0]),
    )
    assert next_result.num_flops == 100
    assert result.num_flops == 200
    assert engine.flops_estimator.call_count == 3


def test_replay_failure_propagates_from_engine():
    mismatch = SDCReplayMismatch(
        step=1,
        local_step=1,
        replay=1,
        rank=0,
        signature_mismatch="loss",
    )
    engine = object.__new__(TrainingEngine)
    engine.config = SimpleNamespace(
        training=SimpleNamespace(
            disable_accelerator_graphs=True, preprocess_microbatch_groups_lazily=False
        ),
        parallelism=SimpleNamespace(
            fsdp_defer_gradient_reduction=False,
            fsdp_reshard_after_forward="default",
        ),
    )
    engine.parallelism_context = SimpleNamespace(dp_enabled=False, pp_enabled=False)
    engine.model_parts = []
    engine.device = torch.device("cpu")
    engine.garbage_collector = SimpleNamespace(run=MagicMock())
    engine.optim = SimpleNamespace(zero_grad=MagicMock())
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine._step_started = False
    engine._forward_backward_captures_whole_step = True
    engine.sdc_replayer = SimpleNamespace(run_fwd_bwd=MagicMock(side_effect=mismatch))
    engine.num_completed_steps = 0
    engine.flops_estimator = MagicMock(return_value=100)
    engine._preprocess_microbatch_groups = MagicMock(
        return_value=[("input", "labels", {}, {})]
    )
    engine._run_forward_backward = MagicMock()

    with pytest.raises(SDCReplayMismatch):
        TrainingEngine.forward_backward(
            engine,
            microbatch_groups=[[_batch()]],
            aux_loss_denominators=torch.tensor([1.0]),
        )


def test_loading_checkpoint_rearms_replay_schedule():
    replayer = SimpleNamespace(reset_schedule=MagicMock())
    trainer = cast(TrainingEngine, SimpleNamespace(sdc_replayer=replayer))

    TrainingEngine.load_state_dict(trainer, {"step": 12, "ntokens_seen": 34})

    assert trainer.num_completed_steps == 12
    assert trainer.ntokens_seen == 34
    replayer.reset_schedule.assert_called_once_with()

    disabled = cast(TrainingEngine, SimpleNamespace(sdc_replayer=None))
    TrainingEngine.load_state_dict(disabled, {"step": 1, "ntokens_seen": 2})
    assert disabled.num_completed_steps == 1


def test_seed_checkpoint_initialize_skips_forward_backward():
    events = []
    model_mem_stats = object()
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            device_memory_monitor=SimpleNamespace(
                get_peak_stats=lambda: (
                    events.append("model_memory"),
                    model_mem_stats,
                )[1]
            ),
            _initialize_model=MagicMock(
                side_effect=lambda *args, **kwargs: events.append("model")
            ),
            _initialize_optim=MagicMock(
                side_effect=lambda *args, **kwargs: events.append("optim")
            ),
            _initialize_checkpointer=MagicMock(
                side_effect=lambda *args, **kwargs: events.append("checkpointer")
            ),
            _initialize_forward_backward=MagicMock(
                side_effect=lambda **_kwargs: events.append("forward_backward")
            ),
            _dist_moe_runtime=None,
            state_dict_adapter=None,
        ),
    )
    TrainingEngine.initialize(
        engine,
        hf_assets_path="",
        create_seed_checkpoint=True,
    )

    assert events == [
        "model",
        "model_memory",
        "optim",
        "checkpointer",
    ]
    assert engine.model_device_mem_stats is model_mem_stats
    engine._initialize_model.assert_called_once_with(
        hf_assets_path="",
        create_seed_checkpoint=True,
    )
    engine._initialize_optim.assert_called_once_with()
    engine._initialize_checkpointer.assert_called_once_with(
        extra_states=None,
        sd_adapter=engine.state_dict_adapter,
    )
    engine._initialize_forward_backward.assert_not_called()


def test_compute_training_performance_metrics():
    metrics = compute_training_performance_metrics(
        num_tokens=20,
        elapsed_time=2.0,
        non_data_parallel_size=2,
        num_flops=4000,
        gpu_peak_flops=1000,
        has_quantization=False,
    )

    assert metrics == {
        "tokens_per_second": 5.0,
        "tflops": 1e-9,
        "mfu_percent": 100.0,
    }


def test_compute_training_performance_metrics_without_peak_flops():
    """An unknown device peak omits MFU but keeps TFLOPS."""
    metrics = compute_training_performance_metrics(
        num_tokens=20,
        elapsed_time=2.0,
        non_data_parallel_size=2,
        num_flops=4000,
        gpu_peak_flops=None,
        has_quantization=False,
    )

    assert metrics == {"tokens_per_second": 5.0, "tflops": 1e-9}


@pytest.mark.parametrize(
    ("device_type", "current_accelerator", "hip_version"),
    [
        ("cpu", None, None),
        ("cuda", "cuda", "6.3"),
    ],
)
def test_accelerator_graph_wrapper_is_noop_when_unsupported(
    device_type: str,
    current_accelerator: str | None,
    hip_version: str | None,
) -> None:
    fwd_bwd = MagicMock()

    with (
        patch(
            "torchtitan.distributed.accelerator_graph.utils.device_type", device_type
        ),
        patch(
            "torch.accelerator.current_accelerator",
            return_value=(
                torch.device(current_accelerator) if current_accelerator else None
            ),
        ),
        patch.object(torch.version, "hip", hip_version),
        patch("torchtitan.distributed.accelerator_graph.logger.warning") as warning,
    ):
        runner = wrap_with_accelerator_graph(fwd_bwd)

    assert runner is fwd_bwd
    warning.assert_called_once()


def test_accelerator_graph_accumulation_supports_eager_gradient_reduction() -> None:
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            parallelism_context=SimpleNamespace(pp_enabled=False),
            config=SimpleNamespace(
                dist_moe_runtime=None,
                profiler=Profiler.Config(),
                training=SimpleNamespace(
                    accelerator_graph_per_microbatch_group=False,
                    disable_accelerator_graphs=False,
                ),
                sdc_replayer=None,
                parallelism=SimpleNamespace(
                    fsdp_defer_gradient_reduction=False,
                    fsdp_reshard_after_forward="never",
                ),
            ),
            model_parts=[],
            _forward_backward_body=MagicMock(),
        ),
    )

    with (
        patch(
            "torchtitan.training_engine.wrap_fwd_bwd_with_accelerator_graph",
            side_effect=lambda fn, **_: fn,
        ),
        patch(
            "torchtitan.training_engine.accelerator_graphs_supported", return_value=True
        ),
    ):
        TrainingEngine._initialize_forward_backward(engine)
        engine._run_forward_backward([(), ()])

    engine._forward_backward_body.assert_called_once_with(
        [(), ()],
        defer_fsdp_gradient_reduction=False,
    )


@pytest.mark.parametrize("configured_defer", [False, True])
def test_initialize_forward_backward_uses_eager_fsdp_reduction_config(
    configured_defer: bool,
) -> None:
    forward_backward_body = MagicMock(return_value=(torch.tensor(1.0), []))
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            config=SimpleNamespace(
                dist_moe_runtime=None,
                training=SimpleNamespace(
                    accelerator_graph_per_microbatch_group=False,
                    disable_accelerator_graphs=True,
                ),
                parallelism=SimpleNamespace(
                    fsdp_defer_gradient_reduction=configured_defer,
                    fsdp_reshard_after_forward="default",
                ),
                sdc_replayer=None,
            ),
            parallelism_context=SimpleNamespace(
                pp_enabled=False,
            ),
            _forward_backward_body=forward_backward_body,
        ),
    )

    TrainingEngine._initialize_forward_backward(engine)
    engine._run_forward_backward([(), ()], preprocess_microbatch_groups_lazily=False)

    assert (
        forward_backward_body.call_args.kwargs["defer_fsdp_gradient_reduction"]
        is configured_defer
    )


class _RecordingFSDPPart:
    def __init__(self) -> None:
        self.requires_all_reduce_calls: list[bool] = []
        self.is_last_backward_calls: list[bool] = []
        self.reshard_after_backward_calls: list[bool] = []
        self.requires_gradient_sync_calls: list[bool] = []

    def set_requires_all_reduce(self, flag: bool, *, recurse: bool = True) -> None:
        assert recurse is True
        self.requires_all_reduce_calls.append(flag)

    def set_is_last_backward(self, flag: bool) -> None:
        self.is_last_backward_calls.append(flag)

    def set_reshard_after_backward(self, flag: bool) -> None:
        self.reshard_after_backward_calls.append(flag)

    def set_requires_gradient_sync(self, flag: bool, *, recurse: bool = True) -> None:
        assert recurse is True
        self.requires_gradient_sync_calls.append(flag)

    def parameters(self):
        return iter(())

    def preprocess_inputs(self, input_dict, **kwargs):
        return input_dict["input"], input_dict["labels"], {}, {}


def _run_forward_backward_recording_all_reduce(
    *,
    dp_replicate_enabled: bool,
    gradient_accumulation_steps: int,
    defer_fsdp_gradient_reduction: bool = False,
) -> list[bool]:
    part = _RecordingFSDPPart()
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            parallelism_context=SimpleNamespace(
                pp_enabled=False,
                dp_replicate_enabled=dp_replicate_enabled,
            ),
            model_parts=[part],
            _non_pp_forward_backward_microbatch=MagicMock(
                return_value=torch.tensor(1.0)
            ),
        ),
    )
    TrainingEngine._forward_backward_body(
        engine,
        [("input", "labels", {}, {})] * gradient_accumulation_steps,
        defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
    )
    return part.requires_all_reduce_calls


@pytest.mark.parametrize("defer_fsdp_gradient_reduction", [False, True])
def test_hsdp_skips_replicate_all_reduce_until_last_accum_group(
    defer_fsdp_gradient_reduction: bool,
) -> None:
    flags = _run_forward_backward_recording_all_reduce(
        dp_replicate_enabled=True,
        gradient_accumulation_steps=3,
        defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
    )
    assert flags == [False, False, True]


def test_hsdp_keeps_all_reduce_on_single_accum_group() -> None:
    flags = _run_forward_backward_recording_all_reduce(
        dp_replicate_enabled=True,
        gradient_accumulation_steps=1,
    )
    assert flags == [True]


@pytest.mark.parametrize("defer_fsdp_gradient_reduction", [False, True])
def test_pp_hsdp_skips_replicate_all_reduce_until_last_accum_group(
    defer_fsdp_gradient_reduction: bool,
) -> None:
    model_parts = [_RecordingFSDPPart(), _RecordingFSDPPart()]
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            parallelism_context=SimpleNamespace(
                pp_enabled=True,
                dp_replicate_enabled=True,
            ),
            model_parts=model_parts,
            _pp_forward_backward_microbatch_group=MagicMock(
                side_effect=((torch.tensor(1.0), [{}]), (torch.tensor(2.0), [{}]))
            ),
        ),
    )

    TrainingEngine._forward_backward_body(
        engine,
        [(None, [{}], None, [{}])] * 2,
        defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
    )

    for model_part in model_parts:
        assert model_part.requires_all_reduce_calls == [False, True]


def test_pure_fsdp_does_not_toggle_requires_all_reduce():
    flags = _run_forward_backward_recording_all_reduce(
        dp_replicate_enabled=False,
        gradient_accumulation_steps=3,
    )
    assert flags == []


@pytest.mark.parametrize("defer_fsdp_gradient_reduction", [False, True])
def test_fsdp_gradient_accumulation_reduction_policy(
    defer_fsdp_gradient_reduction: bool,
) -> None:
    fsdp_root = _RecordingFSDPPart()
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            parallelism_context=SimpleNamespace(
                pp_enabled=False,
                dp_replicate_enabled=False,
            ),
            model_parts=[fsdp_root],
            _non_pp_forward_backward_microbatch=MagicMock(
                side_effect=(torch.tensor(1.0), torch.tensor(2.0))
            ),
        ),
    )

    loss, loss_metrics = TrainingEngine._forward_backward_body(
        engine,
        [("input", "labels", {}, {})] * 2,
        defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
    )

    torch.testing.assert_close(loss, torch.tensor(3.0))
    assert loss_metrics == [[{}], [{}]]
    if defer_fsdp_gradient_reduction:
        assert fsdp_root.is_last_backward_calls == [False, True]
        assert fsdp_root.reshard_after_backward_calls == [False, True]
        assert fsdp_root.requires_gradient_sync_calls == [False, True]
    else:
        assert fsdp_root.is_last_backward_calls == []
        assert fsdp_root.reshard_after_backward_calls == []
        assert fsdp_root.requires_gradient_sync_calls == []


def test_pp_lazy_preprocessing_prepares_each_group_before_its_step() -> None:
    events: list[str] = []

    def preprocess(microbatch_group):
        events.append(f"preprocess group{int(microbatch_group[0].input.item())}")
        return TrainingEngine._preprocess_microbatch_group(engine, microbatch_group)

    def pp_step(*, finalize_gradients, **kwargs):
        events.append(f"step finalize={finalize_gradients}")
        return torch.tensor(1.0), [{}] * 2

    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            parallelism_context=SimpleNamespace(
                pp_enabled=True,
                dp_replicate_enabled=False,
                cp=1,
                activate_spmd=contextlib.nullcontext,
            ),
            model_parts=[
                SimpleNamespace(
                    preprocess_inputs=lambda *args, **kwargs: (None, None, {}, {})
                )
            ],
            _forward_backward_num_flops=0,
            local_loss_token_count=0,
            _aux_loss_denominators=torch.tensor([1.0]),
            pp_has_first_stage=False,
            pp_has_last_stage=False,
            device=torch.device("cpu"),
            max_num_documents=None,
            preprocess_inputs_kwargs={},
            ntokens_seen=0,
            config=SimpleNamespace(
                parallelism=None,
                training=SimpleNamespace(num_tokens_per_microbatch_per_dp_rank=1),
            ),
            flops_estimator=lambda inputs: inputs["input"].numel(),
            _preprocess_microbatch_group=preprocess,
            _pp_forward_backward_microbatch_group=pp_step,
        ),
    )

    microbatch_groups = [[_batch(), _batch()] for _ in range(2)]
    for index, group in enumerate(microbatch_groups):
        for microbatch in group:
            microbatch.input.fill_(index)

    TrainingEngine._forward_backward_body(
        engine,
        microbatch_groups,
        defer_fsdp_gradient_reduction=True,
        preprocess_microbatch_groups_lazily=True,
    )

    assert engine._forward_backward_num_flops == 4
    assert engine.local_loss_token_count == 4
    assert events == [
        "preprocess group0",
        "step finalize=False",
        "preprocess group1",
        "step finalize=True",
    ]


@pytest.mark.parametrize(
    ("defer_fsdp_gradient_reduction", "expected_finalize_gradients"),
    [(False, [True, True]), (True, [False, True])],
)
def test_pp_gradient_accumulation_finalization_policy(
    defer_fsdp_gradient_reduction: bool,
    expected_finalize_gradients: list[bool],
) -> None:
    pp_forward_backward = MagicMock(
        side_effect=((torch.tensor(1.0), [{}]), (torch.tensor(2.0), [{}]))
    )
    engine = cast(
        TrainingEngine,
        SimpleNamespace(
            parallelism_context=SimpleNamespace(
                pp_enabled=True,
                dp_replicate_enabled=False,
            ),
            model_parts=[],
            _pp_forward_backward_microbatch_group=pp_forward_backward,
        ),
    )

    loss, loss_metrics = TrainingEngine._forward_backward_body(
        engine,
        [(None, [{}], None, [{}])] * 2,
        defer_fsdp_gradient_reduction=defer_fsdp_gradient_reduction,
    )

    torch.testing.assert_close(loss, torch.tensor(3.0))
    assert [
        call.kwargs["finalize_gradients"] for call in pp_forward_backward.call_args_list
    ] == expected_finalize_gradients
    assert loss_metrics == [[{}], [{}]]
