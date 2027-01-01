# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from functools import partial
from importlib import import_module
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import call, MagicMock, Mock, patch, PropertyMock

import pytest
import torch

import torchtitan.experiments.torchft.trainer as ft
from torchtitan.components.checkpointer import LR_SCHEDULER, TRAIN_STATE
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim
from torchtitan.components.validator import Validator
from torchtitan.config import override
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.distributed import DistributedTopology, ParallelismContext
from torchtitan.experiments.torchft.optimizer import (
    TorchFTOptim,
    TorchFTOptimizersContainer,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.llama3 import build_model_config
from torchtitan.models.muse_glimmer import (
    build_model_config as build_muse_glimmer_config,
)
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.training_engine import ForwardBackwardResult, TrainingEngine


def test_decoder_accepts_wrapped_transformer_blocks() -> None:
    class WrappedBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = SimpleNamespace(inner_attention=torch.nn.Identity())
            self.attention_metadata: object | None = None

        def forward(
            self,
            x: torch.Tensor,
            attention_metadata: object,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None,
            aux_loss_denominator: torch.Tensor | None,
        ) -> torch.Tensor:
            del aux_loss_denominator
            self.attention_metadata = attention_metadata
            return x + 1

    model = object.__new__(Decoder)
    torch.nn.Module.__init__(model)
    model.tok_embeddings = torch.nn.Identity()
    wrapped_block = WrappedBlock()
    model.layers = torch.nn.ModuleDict({"0": wrapped_block})
    model.norm = torch.nn.Identity()
    model.lm_head = torch.nn.Identity()
    model._skip_lm_head = False

    tokens = torch.zeros(2, 3)
    output = model(
        tokens,
        positions=torch.arange(2),
        attention_metadata=cast(Any, {torch.nn.Identity: "metadata"}),
    )

    torch.testing.assert_close(output, tokens + 1)
    assert wrapped_block.attention_metadata == "metadata"


def test_ft_applies_ffn_lora_override_before_model_build(monkeypatch):
    # Restore shared registration and distributed state after this test.
    monkeypatch.setattr(import_module("torchtitan.config.override"), "_REGISTRY", {})

    @override(target=DenseFeedForward.Config)
    def ffn_lora(config):
        return LoRATransform(rank=1, alpha=1.0).transform(config)

    config = ft.FaultTolerantTrainer.Config(
        model=build_model_config(
            "debugmodel",
            seq_len=2048,
            attn_backend="flex",
            parallelism=ParallelismConfig(),
        ),
        tokenizer=None,
        loss=CrossEntropyLoss.Config(),
    )
    config.override.imports = [f"{__name__}.ffn_lora"]

    def initialize_distributed_runtime(engine):
        engine.device = torch.device("cpu")
        engine.parallelism_context = ParallelismContext.from_config(
            config.parallelism,
            DistributedTopology(world_size=1),
            dump_folder=config.dump_folder,
            process_group_options={},
        )
        engine.ft_manager = config.fault_tolerance.build()
        engine.garbage_collector = None
        engine.device_memory_monitor = SimpleNamespace()

    class ModelBuildReachedError(Exception):
        """Stop FT initialization at the model-build boundary."""

    built_ffns = []

    def build_model(model_config):
        built_ffns.append(model_config.layers[0].feed_forward.build())
        raise ModelBuildReachedError

    # Bypass hardware/data setup, but keep config updates and FFN building real.
    monkeypatch.setattr(
        ft.FaultTolerantTrainingEngine,
        "_initialize_distributed_runtime",
        initialize_distributed_runtime,
    )
    monkeypatch.setattr(
        ParallelismContext,
        "activate_spmd",
        lambda self: nullcontext(),
    )
    monkeypatch.setattr(
        type(config.dataloader),
        "build",
        lambda self, **kwargs: SimpleNamespace(max_num_documents=None),
    )
    monkeypatch.setattr(
        type(config.metrics),
        "build",
        lambda self, **kwargs: SimpleNamespace(color=""),
    )
    monkeypatch.setattr(type(config.model), "build", build_model)

    with pytest.raises(ModelBuildReachedError):
        ft.FaultTolerantTrainer(config)

    assert hasattr(built_ffns[0].w13, "lora_a"), "FT ignored the FFN LoRA override"


def test_ft_accepts_validation_with_training_accelerator_graphs():
    parallelism = ParallelismConfig()
    config = ft.FaultTolerantTrainer.Config(
        model=build_muse_glimmer_config(
            "debugmodel", seq_len=2048, attn_backend="flex", parallelism=parallelism
        ),
        tokenizer=None,
        loss=CrossEntropyLoss.Config(),
        parallelism=parallelism,
    )
    config.validator = Validator.Config(steps=1)
    config.training.disable_accelerator_graphs = False
    config.__post_init__()


def test_ft_accepts_eager_validation():
    parallelism = ParallelismConfig(pipeline_parallel_degree=2)
    config = ft.FaultTolerantTrainer.Config(
        model=build_muse_glimmer_config(
            "debugmodel", seq_len=2048, attn_backend="flex", parallelism=parallelism
        ),
        tokenizer=None,
        loss=CrossEntropyLoss.Config(),
        parallelism=parallelism,
    )
    config.training.disable_accelerator_graphs = True
    config.validator = Validator.Config(steps=1)
    config.__post_init__()


def test_ft_rejects_accelerator_graphed_fsdp_gradient_accumulation(monkeypatch) -> None:
    config = ft.FaultTolerantTrainer.Config(
        model=build_model_config(
            "debugmodel",
            seq_len=2048,
            attn_backend="flex",
            parallelism=ParallelismConfig(),
        ),
        tokenizer=None,
        loss=CrossEntropyLoss.Config(),
    )
    config.fault_tolerance.enable = True
    config.training.disable_accelerator_graphs = False
    config.training.num_tokens_per_train_step = (
        2 * config.training.num_tokens_per_microbatch_per_dp_rank
    )
    engine = SimpleNamespace(
        parallelism_context=SimpleNamespace(
            dp_enabled=False,
            pp_enabled=False,
            fsdp_enabled=True,
        ),
        ft_manager=SimpleNamespace(get_dp_info=lambda degree, rank: (degree, rank)),
        device_memory_monitor=SimpleNamespace(),
    )

    monkeypatch.setattr(
        ft, "FaultTolerantTrainingEngine", lambda *args, **kwargs: engine
    )
    monkeypatch.setattr(
        type(config.dataloader),
        "build",
        lambda self, **kwargs: SimpleNamespace(max_num_documents=None),
    )
    monkeypatch.setattr(
        type(config.metrics),
        "build",
        lambda self, **kwargs: SimpleNamespace(color=""),
    )
    monkeypatch.setattr(ft, "accelerator_graphs_supported", lambda: True)

    with pytest.raises(
        ValueError,
        match="does not support accelerator-graphed FSDP gradient accumulation",
    ):
        ft.FaultTolerantTrainer(config)


def test_ft_training_engine_rejects_optimizer_accelerator_graph() -> None:
    config = SimpleNamespace(
        optim=SimpleNamespace(enable_accelerator_graph=True),
    )

    with (
        patch.object(TrainingEngine, "__init__") as init,
        pytest.raises(ValueError, match="not supported with TorchFT"),
    ):
        ft.FaultTolerantTrainingEngine(
            config,
            model_config=MagicMock(),
            precision=MagicMock(),
            max_num_documents=None,
            output_dir="",
            fault_tolerance=MagicMock(),
        )

    init.assert_not_called()


@pytest.mark.parametrize(
    ("dp_degree", "cp_degree", "use_ft_pg", "committed"),
    [
        (1, 1, True, True),
        (1, 2, True, True),
        (2, 2, True, True),
        (1, 2, False, True),
        (2, 2, False, True),
        (2, 2, True, False),
    ],
)
def test_ft_averages_logged_loss_and_flops_by_active_replica_count(
    monkeypatch, dp_degree, cp_degree, use_ft_pg, committed
):
    dp_cp_enabled = dp_degree * cp_degree > 1
    loss_mesh = SimpleNamespace(size=lambda: dp_degree * cp_degree)
    dp_mesh = SimpleNamespace(size=lambda: dp_degree) if dp_degree > 1 else None
    ft_pg = Mock(size=lambda: 2) if use_ft_pg else None
    cp_mesh = SimpleNamespace()
    meshes = {"dp": dp_mesh, "cp": cp_mesh, "loss": loss_mesh}
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    engine = Mock(
        spec=ft.FaultTolerantTrainingEngine,
        config=Mock(training=Mock(disable_accelerator_graphs=True)),
        device=torch.device("cpu"),
        parallelism_context=Mock(
            dp_enabled=dp_degree > 1,
            dp_cp_enabled=dp_cp_enabled,
            pp_enabled=False,
            ep_enabled=False,
            dp_replicate=1,
            dp_shard=dp_degree,
            cp=cp_degree,
            get_mesh=Mock(side_effect=meshes.__getitem__),
            get_optional_mesh=Mock(side_effect=meshes.__getitem__),
        ),
        ft_manager=Mock(loss_sync_pg=ft_pg, group_size=4),
        optim=Mock(optimizers=optimizers, lr_schedulers=lr_schedulers),
        num_completed_steps=1,
        ntokens_seen=4,
        model_config=SimpleNamespace(mtp_layers=None),
        forward_backward=Mock(
            return_value=ForwardBackwardResult(torch.tensor(2.0), [], 400)
        ),
    )

    def optim_step():
        engine.num_completed_steps += committed
        engine.step_committed = committed
        return torch.tensor(0.0)

    engine.optim_step = Mock(side_effect=optim_step)
    trainer = Mock(
        spec=ft.FaultTolerantTrainer,
        engine=engine,
        metrics_processor=Mock(should_log=Mock(return_value=True)),
        config=Mock(
            dataloader=Mock(num_mtp_layers=0),
            model=Mock(traverse=lambda _: iter((("aux_loss", Mock(), None, None),))),
        ),
        _local_num_flops_since_last_log=0,
        gradient_accumulation_steps=1,
        num_pp_microbatches=1,
    )
    # When enabled, the FT group has two active replicas, despite group_size=4.
    logged_sums = [
        torch.tensor(4.0),
        torch.tensor(8),
        torch.tensor(400.0 * dp_degree * (2 if use_ft_pg else 1), dtype=torch.float64),
    ]

    def dist_sum_tensor(value, mesh, *ft_pg):
        # Token counts are summed over DP only; logged values also take ft_pg.
        if mesh is cp_mesh:
            return value * cp_degree
        return logged_sums.pop(0) if ft_pg else value * dp_degree

    monkeypatch.setattr(
        ft.dist_utils, "dist_sum_tensor", Mock(side_effect=dist_sum_tensor)
    )
    monkeypatch.setattr(
        ft.dist_utils, "dist_max_tensor", Mock(return_value=torch.tensor(2.0))
    )
    monkeypatch.setattr(ft, "collect_aux_loss_metrics", Mock(return_value={}))

    microbatch = SimpleNamespace(
        labels=torch.arange(4),
        loss_token_counts=torch.tensor(4),
        routing_token_counts=torch.tensor([4]),
        as_input_dict=lambda: {
            "positions": torch.arange(4),
            "padding_mask": torch.zeros(4, dtype=torch.bool),
        },
    )
    # The previous step's ft_pg all-reduces must finish before zero_grad in
    # forward_backward starts the next quorum.
    call_order = Mock()
    call_order.attach_mock(trainer.metrics_processor.flush, "flush")
    call_order.attach_mock(engine.forward_backward, "forward_backward")
    ft.FaultTolerantTrainer.train_step(trainer, iter([microbatch]))
    assert [name for name, _, _ in call_order.mock_calls] == [
        "flush",
        "forward_backward",
    ]

    engine.forward_backward.assert_called_once()
    forward_backward_args = engine.forward_backward.call_args.kwargs
    assert forward_backward_args["microbatch_groups"] == [[microbatch]]
    torch.testing.assert_close(
        forward_backward_args["global_loss_token_counts"], torch.tensor(4 * dp_degree)
    )
    torch.testing.assert_close(
        forward_backward_args["global_routing_token_counts"],
        torch.tensor([4 * dp_degree]),
    )
    if not committed:
        # A voted-out step runs again as the same step: no log, no reduction.
        trainer.metrics_processor.log_async.assert_not_called()
        assert [c.args[1] for c in ft.dist_utils.dist_sum_tensor.call_args_list] == [
            dp_mesh
        ]
        ft.dist_utils.dist_max_tensor.assert_not_called()
        return
    trainer.metrics_processor.log_async.assert_called_once()
    step, logged_loss, *_ = trainer.metrics_processor.log_async.call_args.args
    assert step == 2
    assert logged_loss == (4.0 if dp_cp_enabled and not use_ft_pg else 2.0)
    assert trainer.metrics_processor.log_async.call_args.kwargs["num_flops"] == 400
    reduces_flops = dp_cp_enabled and (dp_degree > 1 or use_ft_pg)
    logged_sum_calls = [
        call.args
        for call in ft.dist_utils.dist_sum_tensor.call_args_list
        if len(call.args) == 3
    ]
    assert len(logged_sum_calls) == 2 * dp_cp_enabled + reduces_flops
    if reduces_flops:
        _, reduced_mesh, reduced_ft_pg = logged_sum_calls[-1]
        assert reduced_mesh is dp_mesh
        assert reduced_ft_pg is ft_pg


class _CommittedStepManager:
    """TorchFT's Manager as the engine sees it: votes, and the committed step."""

    def __init__(self, votes, use_async_quorum=True):
        self.votes = iter(votes)
        self.use_async_quorum = use_async_quorum
        self.step = 0
        # A recovery to the healthy replica's TorchFT step, whose TorchTitan
        # step is that plus source_step_offset.
        self.recover_to = None
        self.source_step_offset = 0
        self.load_train_state = None

    def _recover(self):
        if self.recover_to is not None:
            self.step, self.recover_to = self.recover_to, None
            self.load_train_state(
                {"step": self.step + self.source_step_offset, "ntokens_seen": 4}
            )

    def start_quorum(self):
        # The synchronous quorum applies the healthy replica's step and state
        # in start_quorum, before the forward pass.
        if not self.use_async_quorum:
            self._recover()

    def should_commit(self):
        # The async quorum applies them in should_commit, before the vote.
        self._recover()
        vote = next(self.votes)
        self.step += vote
        return vote

    def current_step(self):
        return self.step


def _optimizer_and_lr_schedulers():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.ones_like(model.weight)
    optimizers = TorchFTOptimizersContainer(
        TorchFTOptimizersContainer.Config(
            optimizers=[AdamW.Config(pattern=r".*", lr=0.1, fused=False)],
        ),
        model_parts=[model],
    )
    lr_schedulers = LRSchedulersContainer.Config(warmup_steps=30).build(
        optimizers=optimizers, training_steps=30
    )
    return optimizers, lr_schedulers


def _train_state_loader(engine, lr_schedulers):
    """Load a train state as a checkpoint load or a recovery does: the step
    (TRAIN_STATE), the LR epoch (LR_SCHEDULER) and the learning rate in the
    optimizer's param groups (OPTIMIZER). ``lr_epoch`` is the LR epoch of a
    state whose LR epoch is not its step."""

    def load(state_dict, lr_epoch=None):
        ft.FaultTolerantTrainingEngine.load_state_dict(engine, state_dict)
        lr_schedulers.load_state_dict(
            {"last_epoch": state_dict["step"] if lr_epoch is None else lr_epoch}
        )
        for scheduler in lr_schedulers.schedulers:
            for group, lr in zip(
                scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True
            ):
                group["lr"] = lr

    return load


# A param-group LR from a checkpoint's optimizer state, unlike any scheduled LR.
_CHECKPOINT_LR = 0.0777


def _replica_group_logs(
    monkeypatch,
    votes,
    recover_to=None,
    source_step_offset=0,
    loaded_step=None,
    recover_attempt=-1,
    load_lr_schedule=True,
):
    """Run train_step on one replica group for each vote, with the engine's
    real optim_step, and return whether each attempt ran the log-step
    reduction over loss_sync_pg. The attempt at index ``recover_attempt`` (by
    default the last) recovers to ``recover_to``; ``loaded_step`` is the step
    of a checkpoint loaded first, with its LR schedule if ``load_lr_schedule``,
    or else with only the param groups' LR the checkpoint's optimizer state
    holds (``_CHECKPOINT_LR``)."""
    manager = _CommittedStepManager(votes=votes)
    manager.source_step_offset = source_step_offset
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    optimizers.configure_fault_tolerance(
        SimpleNamespace(manager=manager, use_async_quorum=True)
    )
    ft_pg = Mock(size=lambda: 3)
    loss_mesh = SimpleNamespace(size=lambda: 2)
    meshes = {"dp": None, "cp": None, "loss": loss_mesh}
    engine = Mock(
        spec=ft.FaultTolerantTrainingEngine,
        config=Mock(training=Mock(disable_accelerator_graphs=True)),
        device=torch.device("cpu"),
        parallelism_context=Mock(
            dp_enabled=False,
            dp_cp_enabled=True,
            pp_enabled=False,
            ep_enabled=False,
            dp_replicate=1,
            dp_shard=1,
            cp=2,
            get_mesh=Mock(side_effect=meshes.__getitem__),
            get_optional_mesh=Mock(side_effect=meshes.__getitem__),
        ),
        ft_manager=SimpleNamespace(
            enabled=True,
            use_async_quorum=True,
            manager=manager,
            loss_sync_pg=ft_pg,
            group_size=4,
        ),
        optim=SimpleNamespace(
            optimizers=optimizers,
            lr_schedulers=lr_schedulers,
            ema=None,
            _quorum_manager=manager,
            _is_first_step_call=False,
        ),
        num_completed_steps=0,
        ntokens_seen=4,
        loss=torch.tensor(2.0),
        model_config=SimpleNamespace(mtp_layers=None),
        forward_backward=Mock(
            return_value=ForwardBackwardResult(torch.tensor(2.0), [], 400)
        ),
    )

    # The real TorchFTOptim.step, with an update that only steps the
    # optimizers (the vote is in the container's step).
    def run_update(loss):
        optimizers.step()
        return torch.tensor(0.0)

    engine.optim._run_update = run_update
    engine.optim.step = partial(TorchFTOptim.step, engine.optim)
    engine.optim_step = lambda: ft.FaultTolerantTrainingEngine.optim_step(engine)
    type(engine).step_committed = PropertyMock(
        side_effect=lambda: optimizers.step_committed
    )
    engine.sdc_replayer = None
    manager.load_train_state = _train_state_loader(engine, lr_schedulers)
    if loaded_step is not None:
        if load_lr_schedule:
            manager.load_train_state({"step": loaded_step, "ntokens_seen": 4})
        else:
            # lr_scheduler excluded from loading: the LR epoch stays 0, and
            # the OPTIMIZER load restores the param groups' LR.
            ft.FaultTolerantTrainingEngine.load_state_dict(
                engine, {"step": loaded_step, "ntokens_seen": 4}
            )
            for group in optimizers.optimizers[0].param_groups:
                group["lr"] = _CHECKPOINT_LR
    log_freq = 10
    metrics_processor = SimpleNamespace(
        step_last_log=None, config=SimpleNamespace(log_freq=log_freq), flush=Mock()
    )
    metrics_processor.should_log = lambda step: MetricsProcessor.should_log(
        metrics_processor, step
    )
    reduced = []
    # The attempts that start a new metrics window.
    resets = []
    metrics_processor.reset = Mock(side_effect=lambda: resets.append(len(reduced)))
    # MetricsProcessor.log_async divides the time since the last log by this.
    end_to_end_divisors = []

    def log(step, *args, **kwargs):
        end_to_end_divisors.append(step - metrics_processor.step_last_log)
        metrics_processor.step_last_log = step

    metrics_processor.log_async = Mock(side_effect=log)
    trainer = Mock(
        spec=ft.FaultTolerantTrainer,
        engine=engine,
        metrics_processor=metrics_processor,
        config=Mock(
            dataloader=Mock(num_mtp_layers=0),
            model=Mock(traverse=lambda _: iter((("aux_loss", Mock(), None, None),))),
        ),
        _local_num_flops_since_last_log=0,
        gradient_accumulation_steps=1,
        num_pp_microbatches=1,
    )
    # A new tensor per call: the trainer divides the results in place.
    dist_sum = Mock(side_effect=lambda *args: torch.tensor(6.0))
    monkeypatch.setattr(ft.dist_utils, "dist_sum_tensor", dist_sum)
    monkeypatch.setattr(
        ft.dist_utils, "dist_max_tensor", Mock(return_value=torch.tensor(2.0))
    )
    monkeypatch.setattr(ft, "collect_aux_loss_metrics", Mock(return_value={}))
    microbatch = SimpleNamespace(
        labels=torch.arange(4),
        loss_token_counts=torch.tensor(4),
        routing_token_counts=torch.tensor([4]),
        as_input_dict=lambda: {
            "positions": torch.arange(4),
            "padding_mask": torch.zeros(4, dtype=torch.bool),
        },
    )
    recover_attempt %= len(votes)
    for attempt in range(len(votes)):
        if attempt == recover_attempt:
            manager.recover_to = recover_to
        dist_sum.reset_mock()
        ft.FaultTolerantTrainer.train_step(trainer, iter([microbatch]))
        reduced.append(any(c.args[2:] == (ft_pg,) for c in dist_sum.call_args_list))
    log_async = metrics_processor.log_async
    log_async.end_to_end_divisors = end_to_end_divisors
    log_async.resets = resets
    return reduced, engine.num_completed_steps, log_async, lr_schedulers


def test_ft_replica_groups_agree_on_the_log_step(monkeypatch) -> None:
    """Replica groups whose attempt counts differ agree on should_log.

    In the last quorum, all three groups commit step 20, a log step (every 10
    steps): A after 20 committed attempts, B after 21 attempts of which one
    was not committed, and C, which committed two steps of its own, then
    healed to step 19. All of them must run the reduction over loss_sync_pg
    there, or one of them waits in it while the others are in the next step's
    quorum.
    """
    a, a_step, a_log, _ = _replica_group_logs(monkeypatch, [True] * 20)
    b, b_step, _, _ = _replica_group_logs(
        monkeypatch, [True] * 18 + [False, True, True]
    )
    # C commits two steps of its own before it heals, so its step before the vote
    # (3) is not a log step: deciding should_log before should_commit would skip.
    c, c_step, c_log, c_lr_schedulers = _replica_group_logs(
        monkeypatch, [True] * 3, recover_to=19
    )
    # The schedulers are at the committed step, so a checkpoint saved next
    # records step 20.
    assert c_lr_schedulers.state_dict() == {"last_epoch": 20}

    assert [a[-1], b[-1], c[-1]] == [True, True, True]
    assert a_step == b_step == c_step == 20
    # So do steps 1 and 10, the other log steps.
    assert [i for i, r in enumerate(a) if r] == [0, 9, 19]
    assert [i for i, r in enumerate(b) if r] == [0, 9, 20]
    # The logged loss is the sum over the replicas divided by their count.
    assert a_log.call_args.args[:2] == (20, 2.0)
    assert c_log.call_args.args[:2] == (20, 2.0)
    # C stepped with step 20's learning rate, loaded in the recovery, and its
    # time since its last log (step 1) covers the two attempts it ran since.
    assert c_log.call_args.kwargs["extra_metrics"]["lr"] == pytest.approx(
        a_log.call_args.kwargs["extra_metrics"]["lr"]
    )
    assert a_log.end_to_end_divisors[-1] == 10
    assert c_log.end_to_end_divisors[-1] == 2


@pytest.mark.parametrize(
    "votes", [[True], [False, True]], ids=["vote-yes", "vote-no-then-yes"]
)
def test_ft_logs_the_learning_rate_the_optimizer_stepped_with(
    monkeypatch, votes
) -> None:
    """The logged LR is the one the optimizer stepped with, also when the LR
    schedule's epoch is not the step, as after a resume with lr_scheduler in
    checkpointer.exclude_from_loading while the optimizer state, with its
    param groups' LR, is loaded. A voted-out attempt undoes exactly one step
    of the LR schedule and restores the LR it was about to step with, so the
    retry steps with the same LR."""
    _, step, log, lr_schedulers = _replica_group_logs(
        monkeypatch, votes, loaded_step=19, load_lr_schedule=False
    )
    assert step == 20
    assert lr_schedulers.state_dict() == {"last_epoch": 1}
    assert log.call_args.kwargs["extra_metrics"]["lr"] == _CHECKPOINT_LR


def _learning_rates(num_steps):
    """The learning rate of each step of a replica group that never healed."""
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    learning_rates = []
    for _ in range(num_steps):
        learning_rates.append(optimizers.optimizers[0].param_groups[0]["lr"])
        lr_schedulers.step()
    return learning_rates


@pytest.mark.parametrize(
    "votes, recover_attempt, recover_to, source_step_offset, loaded_step, "
    "logged_step, end_to_end_divisors, resets",
    [
        # Forward: steps 1 to 3 are committed (step 1 logged), the fourth
        # attempt heals to step 10, a log step, and the vote fails: it is not
        # logged. Steps 11 to 20 (a log step) are committed. The window since
        # step 1 covers the 12 committed attempts, not the 7 steps the
        # recovery moved it by.
        ([True] * 3 + [False] + [True] * 10, 3, 10, 0, None, 20, [1, 12], [0, 1]),
        # Backward: a group relaunched from the checkpoint of step 25 heals
        # to the live step 19 (TorchFT step 9 of a run resumed from step 10)
        # and the vote fails, then it commits step 20, a log step.
        ([False, True], 0, 9, 10, 25, 20, [1], [0]),
        # Backward by one, from the checkpoint of step 30, a log step, to the
        # live step 29: without the shift, the time since the last log would be
        # divided by zero steps at step 30.
        ([False, True], 0, 19, 10, 30, 30, [1], [0]),
        # No recovery: the first attempt after log step 10 is voted out and
        # retried. The retry continues the window that the failed attempt
        # started (no new window at attempt 11), so step 20's log covers both
        # attempts' time and tokens, divided by its 10 committed attempts.
        (
            [True] * 10 + [False] + [True] * 10,
            10,
            None,
            0,
            None,
            20,
            [1, 9, 10],
            [0, 1, 10],
        ),
    ],
    ids=["heal-forward", "heal-backward", "heal-backward-to-log-step", "retry"],
)
def test_ft_voted_out_attempt_keeps_the_metrics_window(
    monkeypatch,
    votes,
    recover_attempt,
    recover_to,
    source_step_offset,
    loaded_step,
    logged_step,
    end_to_end_divisors,
    resets,
) -> None:
    """A voted-out attempt is not logged, and the next logged step's time since
    the last log is divided by the committed attempts the group ran since. A
    recovery moves the step whether the vote then passes or not, and a retry
    continues the window. The logged step has the LR epoch and the learning
    rate of a replica group that never healed."""
    reduced, step, log, lr_schedulers = _replica_group_logs(
        monkeypatch,
        votes,
        recover_to=recover_to,
        source_step_offset=source_step_offset,
        loaded_step=loaded_step,
        recover_attempt=recover_attempt,
    )
    assert reduced[recover_attempt] is False
    assert reduced[-1] is True
    assert step == logged_step
    assert lr_schedulers.state_dict() == {"last_epoch": logged_step}
    assert log.call_args.args[0] == logged_step
    assert log.call_args.kwargs["extra_metrics"]["lr"] == pytest.approx(
        _learning_rates(logged_step)[-1]
    )
    assert log.end_to_end_divisors == end_to_end_divisors
    assert log.resets == resets


@pytest.mark.parametrize(
    "use_async_quorum, loaded_step, source_step_offset, attempts",
    [
        # A run resumed from step 3: committed, not committed, committed, then
        # a recovery to the TorchFT step 22 of a replica group whose TorchTitan
        # step is also 22: the recovered train state replaces the
        # checkpoint's.
        (
            True,
            3,
            0,
            [(None, True, 4), (None, False, 4), (None, True, 5), (22, True, 23)],
        ),
        # A recovery to TorchFT step 9 of a group whose TorchTitan step is 19,
        # and the vote fails: the step stays at the healed step, and the next
        # quorum commits step 20.
        (
            True,
            None,
            10,
            [(None, True, 1), (None, True, 2), (9, False, 19), (None, True, 20)],
        ),
        # With use_async_quorum=False, the recovery is applied in start_quorum,
        # before the forward pass, not in should_commit. The step follows the
        # healed step whether the vote then passes or not.
        (False, None, 10, [(None, True, 1), (9, True, 20)]),
        (False, None, 10, [(None, True, 1), (9, False, 19)]),
    ],
    ids=["resume", "heal-vote-no", "sync-heal-vote-yes", "sync-heal-vote-no"],
)
def test_ft_engine_advances_the_step_and_learning_rate_only_on_commit(
    use_async_quorum, loaded_step, source_step_offset, attempts
) -> None:
    """After each optim_step, the step, the train state's step, the LR epoch
    and the learning rate advance only if TorchFT committed the step, from
    the train state that a recovery loaded, if any."""
    learning_rates = _learning_rates(25)
    manager = _CommittedStepManager(
        votes=[vote for _, vote, _ in attempts], use_async_quorum=use_async_quorum
    )
    manager.source_step_offset = source_step_offset
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    # TorchFTManager.use_async_quorum is True for every per-step quorum.
    optimizers.configure_fault_tolerance(
        SimpleNamespace(manager=manager, use_async_quorum=True)
    )

    engine = object.__new__(ft.FaultTolerantTrainingEngine)
    engine.ft_manager = SimpleNamespace(
        enabled=True, use_async_quorum=True, manager=manager
    )
    engine.optim = SimpleNamespace(
        optimizers=optimizers,
        lr_schedulers=lr_schedulers,
        ema=None,
        _quorum_manager=manager,
        _is_first_step_call=False,
        _run_update=lambda loss: optimizers.step(),
    )
    engine.optim.step = partial(TorchFTOptim.step, engine.optim)
    engine.loss = torch.tensor(1.0)
    engine.sdc_replayer = None
    engine.num_completed_steps = 0
    engine.ntokens_seen = 0
    manager.load_train_state = _train_state_loader(engine, lr_schedulers)
    if loaded_step is not None:
        manager.load_train_state({"step": loaded_step, "ntokens_seen": 0})

    for recover_to, vote, committed_step in attempts:
        manager.recover_to = recover_to
        optimizers.zero_grad()
        engine.optim_step()
        assert engine.num_completed_steps == committed_step
        assert engine.state_dict()["step"] == committed_step
        assert lr_schedulers.state_dict() == {"last_epoch": committed_step}
        assert optimizers.optimizers[0].param_groups[0]["lr"] == pytest.approx(
            learning_rates[committed_step]
        )
    assert engine.step_committed is vote


# The semi-sync methods of the stand-in: TorchFT's LocalSGD, and DiLoCo with
# one fragment and with two, as TorchTitan's TorchFT recipes have.
_SEMI_SYNC_METHODS = ["local_sgd", "diloco", "diloco-two-fragments"]


def _registered_train_state(engine):
    """The load and save functions that the engine registered with TorchFT's
    Manager for its train state, or None."""
    registered = [
        registration.args[1:]
        for registration in engine.ft_manager.manager.register_state_dict_fn.call_args_list
        if registration.args[0] == TRAIN_STATE
    ]
    assert len(registered) <= 1
    return registered[0] if registered else None


def _semi_sync_rank(
    semi_sync_method,
    syncs,
    fragment_sync_delay=0,
    with_checkpointer=True,
    writes_checkpoints=False,
):
    """One rank of a replica group in semi-sync training: its engine and the
    context manager of TorchFT's LocalSGD or DiLoCo (a quorum every 2 steps),
    with a Manager that follows ``syncs``.

    The train state of a recovery comes from a checkpointer, or with
    ``with_checkpointer=False`` from the engine itself (DiLoCo only).

    Each entry of ``syncs`` is one sync: what a recovery loads on this rank
    (a _train_state; None: no recovery, or this rank did not receive the
    state), TorchFT's step that the recovery sets (the highest step of the
    quorum), and the commit vote of the replica group.
    """
    local_sgd = pytest.importorskip("torchft.local_sgd")
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    model = torch.nn.Linear(1, 1, bias=False)
    engine = object.__new__(ft.FaultTolerantTrainingEngine)
    syncs = iter(syncs)
    torchft_step = 0
    vote = True

    def start_quorum(*args, **kwargs) -> None:
        # The synchronous quorum of semi-sync training applies a recovery
        # in start_quorum: TorchFT's step first, then the state.
        nonlocal torchft_step, vote
        recovery, max_step, vote = next(syncs)
        if recovery is not None:
            torchft_step = max_step
            load_train_state(*recovery)

    def should_commit(*args, **kwargs) -> bool:
        nonlocal torchft_step
        torchft_step += vote
        return vote

    manager = MagicMock()
    manager.start_quorum.side_effect = start_quorum
    manager.should_commit.side_effect = should_commit
    manager.current_step.side_effect = lambda: torchft_step
    manager.errored.return_value = None
    manager._use_async_quorum = False

    # TorchFTManager.use_async_quorum is False with a semi_sync_method: the
    # optimizers then start no quorum and take no vote of their own.
    ft_manager = SimpleNamespace(enabled=True, use_async_quorum=False, manager=manager)
    optimizers.configure_fault_tolerance(ft_manager)
    engine.ft_manager = ft_manager
    engine.optim = SimpleNamespace(
        optimizers=optimizers,
        lr_schedulers=lr_schedulers,
        ema=None,
        _is_first_step_call=False,
        _run_update=lambda loss: optimizers.step(),
    )
    # What TorchFTOptim.step runs with no quorum manager.
    engine.optim.step = partial(Optim.step, engine.optim)
    engine.loss = torch.tensor(1.0)
    engine.sdc_replayer = None
    engine.num_completed_steps = 0
    engine.ntokens_seen = 0
    engine.device = torch.device("cpu")
    if with_checkpointer:
        # The checkpointer gives TorchFT the train state. All that the engine
        # reads of it is whether it writes checkpoints.
        engine.checkpointer = SimpleNamespace(writes_checkpoints=writes_checkpoints)
        if writes_checkpoints:
            # The base engine's optim_step waits for a staged checkpoint.
            engine.checkpointer.maybe_wait_for_staging = lambda: None
        load_train_state = _train_state_loader(engine, lr_schedulers)
    else:
        # With DiLoCo the engine gives TorchFT its train state and LR
        # schedule, and a recovery hands them to the function that the engine
        # registered. An engine that registers nothing gets DiLoCo's own
        # state only, and no train state. With LocalSGD nothing gives TorchFT
        # a state, and TorchFT fails the recovery.
        engine.config = SimpleNamespace(checkpointer=None)
        engine.fault_tolerance = SimpleNamespace(
            semi_sync_method=semi_sync_method.split("-")[0]
        )
        engine._initialize_checkpointer(extra_states=None, sd_adapter=None)
        registered = _registered_train_state(engine)

        def load_train_state(state_dict, lr_epoch=None):
            assert semi_sync_method != "local_sgd", "TorchFT has no state to recover"
            if registered is None:
                return
            last_epoch = state_dict["step"] if lr_epoch is None else lr_epoch
            registered[0](
                {TRAIN_STATE: state_dict, LR_SCHEDULER: {"last_epoch": last_epoch}}
            )

    if semi_sync_method == "local_sgd":
        assert fragment_sync_delay == 0
        semi_sync = local_sgd.LocalSGD(manager, model, optimizers, sync_every=2)
    else:
        fragments = [model]
        if semi_sync_method == "diloco-two-fragments":
            fragments.append(torch.nn.Linear(1, 1, bias=False))
        semi_sync = local_sgd.DiLoCo(
            manager,
            fragments,
            optimizers,
            [
                torch.optim.SGD(fragment.parameters(), lr=0.7, foreach=True)
                for fragment in fragments
            ],
            # The fragments sync one after the other, each every sync_every
            # steps: a quorum every 2 steps.
            sync_every=2 * len(fragments),
            fragment_sync_delay=fragment_sync_delay,
        )
    return engine, semi_sync


def _semi_sync_steps(rank, num_steps, training_steps=None):
    """Run optim_steps on one rank of a replica group, ``num_steps`` of them or
    until it has ``training_steps`` steps, as the trainer's loop. Return after
    each one its step, the step in its train state, and its LR epoch."""
    engine, _ = rank
    steps, state_steps, lr_epochs = [], [], []
    while len(steps) < num_steps and (
        # FaultTolerantTrainer.should_continue_training
        training_steps is None
        or engine.num_completed_steps < training_steps
    ):
        engine.optim.optimizers.zero_grad()
        engine.optim_step()
        steps.append(engine.num_completed_steps)
        state_steps.append(engine.state_dict()["step"])
        lr_epochs.append(engine.optim.lr_schedulers.state_dict()["last_epoch"])
    return steps, state_steps, lr_epochs


def _replica_group_all_reduce(monkeypatch, num_ranks) -> None:
    """A stand-in for the process group of a replica group whose ranks are
    threads: an all_reduce returns when every rank has called it. A group of
    one rank must not reduce."""
    proposals: list[torch.Tensor] = []
    reduced: list[torch.Tensor] = []

    def reduce() -> None:
        reduced[:] = [torch.stack(proposals).max(dim=0).values]
        proposals.clear()

    all_ranks = threading.Barrier(num_ranks, action=reduce)

    def all_reduce(tensor, op, group=None) -> None:
        assert num_ranks > 1, "a replica group of one rank has nothing to reduce"
        assert op == torch.distributed.ReduceOp.MAX and group is None
        proposals.append(tensor.clone())
        all_ranks.wait(timeout=10)
        tensor.copy_(reduced[0])

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: num_ranks)


def _replica_group_steps(monkeypatch, ranks, num_steps, training_steps=None):
    """_semi_sync_steps on every rank of a replica group, each on a thread.
    Return the steps, the steps in the train states and the LR epochs of each
    rank."""
    _replica_group_all_reduce(monkeypatch, len(ranks))
    with ExitStack() as stack, ThreadPoolExecutor(len(ranks)) as executor:
        for _, semi_sync in ranks:
            stack.enter_context(semi_sync)
        return list(
            executor.map(
                lambda rank: _semi_sync_steps(rank, num_steps, training_steps), ranks
            )
        )


# What a replica group gives while it is in the optim_step of its step
# ``step + 1``: its train state, and the LR epoch that the rank receives with
# it when that is not the step.
def _train_state(step, lr_epoch=None):
    return {"step": step, "ntokens_seen": 4}, lr_epoch


@pytest.mark.parametrize(
    "semi_sync_method, fragment_sync_delay, vote, with_checkpointer, steps",
    [
        # A replica group that joined late. Its first sync, in its second
        # step, recovers from a group in its step 20: both complete step 20.
        ("local_sgd", 0, True, True, [1, 20, 21, 22]),
        ("diloco", 0, True, True, [1, 20, 21, 22]),
        # DiLoCo with fragment_sync_delay=1 starts the quorum, and recovers,
        # one step before it syncs and votes.
        ("diloco", 1, True, True, [20, 21, 22, 23]),
        # The sync that recovers is voted out: the group has the recovered
        # state, so it has its step.
        ("local_sgd", 0, False, True, [1, 20, 21, 22]),
        ("diloco", 0, False, True, [1, 20, 21, 22]),
        # Two fragments, as the TorchFT recipes have: the recovery also sets
        # TorchFT's step, which picks the fragment of the sync.
        ("diloco-two-fragments", 0, True, True, [1, 20, 21, 22]),
        ("diloco-two-fragments", 1, True, True, [20, 21, 22, 23]),
        # DiLoCo without a checkpointer, as the TorchFT recipes have: the
        # engine gives TorchFT the train state.
        ("diloco", 0, True, False, [1, 20, 21, 22]),
        ("diloco", 1, True, False, [20, 21, 22, 23]),
        ("diloco", 0, False, False, [1, 20, 21, 22]),
        ("diloco-two-fragments", 0, True, False, [1, 20, 21, 22]),
    ],
    ids=[
        "local_sgd",
        "diloco",
        "diloco-sync-delay",
        "local_sgd-voted-out",
        "diloco-voted-out",
        "diloco-two-fragments",
        "diloco-two-fragments-sync-delay",
        "diloco-no-checkpointer",
        "diloco-sync-delay-no-checkpointer",
        "diloco-voted-out-no-checkpointer",
        "diloco-two-fragments-no-checkpointer",
    ],
)
def test_ft_engine_takes_the_step_of_a_semi_sync_recovery(
    monkeypatch, semi_sync_method, fragment_sync_delay, vote, with_checkpointer, steps
) -> None:
    """With semi-sync training (LocalSGD, DiLoCo) the quorum starts in the
    optimizer's post-step hook, inside optim.step(). A recovery in it loads
    the train state that the healthy replica group gave during its own
    optim_step, so both complete the loaded step plus one. The recovered
    group then counts its steps with the others and ends with them. Its one
    rank reduces nothing."""
    rank = _semi_sync_rank(
        semi_sync_method,
        [(_train_state(19), 9, vote), (None, None, True)],
        fragment_sync_delay,
        with_checkpointer=with_checkpointer,
    )
    # The step, the step in the train state and the LR epoch.
    assert _replica_group_steps(monkeypatch, [rank], num_steps=4) == [(steps,) * 3]
    assert rank[0].ntokens_seen == 4
    # The learning rate follows the LR epoch.
    optimizer = rank[0].optim.optimizers.optimizers[0]
    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        _learning_rates(25)[steps[-1]]
    )


@pytest.mark.parametrize("semi_sync_method", ["diloco", "diloco-two-fragments"])
@pytest.mark.parametrize(
    "with_checkpointer", [True, False], ids=["checkpointer", "no-checkpointer"]
)
def test_ft_recovered_replica_group_stops_with_the_group_it_recovered_from(
    monkeypatch, with_checkpointer, semi_sync_method
) -> None:
    """A replica group that recovers from a group in its last step stops with
    it, also when DiLoCo's fragment_sync_delay puts the sync and its vote in a
    later step."""
    # sync_every=2 and fragment_sync_delay=1: DiLoCo starts a quorum in steps
    # 1, 3 and 5 of training.steps=5. The group recovers in its first step
    # from a group in its last step.
    rank = _semi_sync_rank(
        semi_sync_method,
        [(_train_state(4), 9, True)],
        fragment_sync_delay=1,
        with_checkpointer=with_checkpointer,
    )
    [(steps, _, _)] = _replica_group_steps(
        monkeypatch, [rank], num_steps=4, training_steps=5
    )
    assert steps == [5]


@pytest.mark.parametrize(
    "recoveries, vote, steps, lr_epochs",
    [
        # Both ranks recover, from groups in their step 20 (TorchFT picks the
        # replica group to recover from per rank).
        ([_train_state(19), _train_state(19)], True, [1, 20, 21, 22], None),
        # A step that an int32 can't hold.
        (
            [_train_state(2**40), _train_state(2**40)],
            True,
            [1, 2**40 + 1, 2**40 + 2, 2**40 + 3],
            None,
        ),
        # Both ranks recover step 19 with an LR epoch that is not the step,
        # the same one (a run resumed without its LR schedule) or another on
        # each rank: the group takes the step, and each LR schedule goes on
        # from its own epoch.
        (
            [_train_state(19, lr_epoch=29), _train_state(19, lr_epoch=29)],
            True,
            [1, 20, 21, 22],
            [[1, 30, 31, 32], [1, 30, 31, 32]],
        ),
        (
            [_train_state(19), _train_state(19, lr_epoch=9)],
            True,
            [1, 20, 21, 22],
            [[1, 20, 21, 22], [1, 10, 11, 12]],
        ),
        # The ranks recover from groups in other steps, or only rank 1
        # recovers, from a group ahead or behind: the group holds states of
        # two steps, and counts its own steps.
        ([_train_state(19), _train_state(29)], True, [1, 2, 3, 4], None),
        ([None, _train_state(19)], True, [1, 2, 3, 4], None),
        ([None, _train_state(0)], True, [1, 2, 3, 4], None),
        # Both ranks recover the step that they completed before this call:
        # the group takes it, so its step is the same for one more call.
        ([_train_state(0), _train_state(0)], True, [1, 1, 2, 3], None),
        # The recovery fails on rank 1, so the sync is voted out, and the
        # next sync recovers both ranks from a group in its step 22.
        ([_train_state(19), None], False, [1, 2, 3, 22], None),
    ],
    ids=[
        "same-step",
        "int64",
        "epoch-not-step",
        "two-epochs",
        "two-steps",
        "one-rank-ahead",
        "one-rank-behind",
        "not-ahead",
        "partial",
    ],
)
@pytest.mark.parametrize("semi_sync_method", _SEMI_SYNC_METHODS)
def test_ft_ranks_take_the_step_of_a_semi_sync_recovery_together(
    monkeypatch, semi_sync_method, recoveries, vote, steps, lr_epochs
) -> None:
    """The ranks of a replica group take the step of a recovery only when all
    of them have the same step, whatever their LR epochs are. They count
    their own steps otherwise, with an all-reduce in the replica group. So
    they have the same step after every optim_step, and agree on when to log
    and stop."""
    ranks = [
        _semi_sync_rank(
            semi_sync_method,
            [(recovery, 9, vote), (None if vote else _train_state(21), 10, True)],
        )
        for recovery in recoveries
    ]
    results = _replica_group_steps(monkeypatch, ranks, num_steps=4)
    assert [rank_steps for rank_steps, _, _ in results] == [steps] * 2
    if lr_epochs is not None:
        assert [rank_lr_epochs for _, _, rank_lr_epochs in results] == lr_epochs


@pytest.mark.parametrize("semi_sync_method", _SEMI_SYNC_METHODS)
def test_ft_ranks_take_a_recovered_step_behind_their_own(
    monkeypatch, semi_sync_method
) -> None:
    """Both ranks recover, in their second sync, from a group behind them:
    the step of the group goes back, as with a per-step quorum, and counts
    on from there."""
    ranks = [
        _semi_sync_rank(
            semi_sync_method,
            [(None, None, True), (_train_state(0), 9, True)],
        )
        for _ in range(2)
    ]
    results = _replica_group_steps(monkeypatch, ranks, num_steps=5)
    assert results == [([1, 2, 3, 1, 2],) * 3] * 2


def test_ft_engine_keeps_its_step_with_a_checkpointer_that_writes(monkeypatch) -> None:
    """With a checkpointer that writes checkpoints, the engine counts its own
    steps in semi-sync training, as the base engine does, though a recovery
    loads the train state of step 19. The ranks of the replica group reduce
    nothing."""
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        Mock(side_effect=AssertionError("no all-reduce on the base path")),
    )
    rank = _semi_sync_rank(
        "diloco",
        [(_train_state(19), 9, False), (None, None, True)],
        writes_checkpoints=True,
    )
    with rank[1]:
        steps = [1, 2, 3, 4]
        assert _semi_sync_steps(rank, num_steps=4) == (steps, steps, [1, 20, 21, 22])


@pytest.mark.parametrize(
    "recoveries, steps, lr_epochs, sdc_resets",
    [
        # Both ranks recover from groups in their step 20: both load the
        # train state, with its LR epoch.
        ([_train_state(19), _train_state(19)], [1, 20, 21, 22], [1, 20, 21, 22], 1),
        # Only rank 1 recovers, or the ranks recover other steps: the group
        # counts its own steps, and no rank loads anything.
        ([None, _train_state(19)], [1, 2, 3, 4], [1, 2, 3, 4], 0),
        ([_train_state(19), _train_state(29)], [1, 2, 3, 4], [1, 2, 3, 4], 0),
        # Only rank 1 recovers, and the step that both ranks have: the steps
        # agree, but rank 1 alone must not load.
        ([None, _train_state(1, lr_epoch=9)], [1, 2, 3, 4], [1, 2, 3, 4], 0),
    ],
    ids=["same-step", "one-rank-ahead", "two-steps", "one-rank-same-step"],
)
def test_ft_ranks_without_a_checkpointer_load_a_recovered_train_state_together(
    monkeypatch, recoveries, steps, lr_epochs, sdc_resets
) -> None:
    """DiLoCo with two fragments and no checkpointer, as the TorchFT recipes
    have. The engine keeps the train state of a recovery until the ranks of
    the replica group have reduced: all load it, or none does. A load on some
    ranks only would give them another LR schedule than their peers, and
    another schedule of the SDC replays, which run a collective."""
    ranks = [
        _semi_sync_rank(
            "diloco-two-fragments",
            [(recovery, 9, True), (None, None, True)],
            with_checkpointer=False,
        )
        for recovery in recoveries
    ]
    for engine, _ in ranks:
        engine.sdc_replayer = Mock()
    results = _replica_group_steps(monkeypatch, ranks, num_steps=4)
    assert results == [(steps, steps, lr_epochs)] * 2
    assert [engine.sdc_replayer.reset_schedule.call_count for engine, _ in ranks] == [
        sdc_resets
    ] * 2


def test_ft_engine_keeps_its_step_with_local_sgd_and_no_checkpointer(
    monkeypatch,
) -> None:
    """LocalSGD gives TorchFT no state, so a recovery without a
    checkpointer fails in TorchFT. The engine gives it no train state either
    (the recovery would then work with the step alone), and counts its own
    steps, as the base engine does."""
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        Mock(side_effect=AssertionError("no all-reduce on the base path")),
    )
    rank = _semi_sync_rank(
        "local_sgd", [(None, None, True), (None, None, True)], with_checkpointer=False
    )
    assert _registered_train_state(rank[0]) is None
    with rank[1]:
        steps = [1, 2, 3, 4]
        assert _semi_sync_steps(rank, num_steps=4) == (steps, steps, steps)


def test_ft_engine_gives_torchft_its_train_state_without_a_checkpointer() -> None:
    """DiLoCo without a checkpointer: the engine registers its train state
    and its LR schedule with TorchFT's Manager. A recovery hands a healthy
    replica group's to the engine, which loads nothing before its optim_step
    knows what the other ranks got."""
    healthy, _ = _semi_sync_rank("diloco", [], with_checkpointer=False)
    recovering, _ = _semi_sync_rank("diloco", [], with_checkpointer=False)
    healthy.num_completed_steps, healthy.ntokens_seen = 19, 76
    healthy.optim.lr_schedulers.load_state_dict({"last_epoch": 19})

    _, state_dict = _registered_train_state(healthy)
    load_state_dict, _ = _registered_train_state(recovering)
    given = state_dict()
    load_state_dict(given)

    assert given == {
        TRAIN_STATE: {"step": 19, "ntokens_seen": 76},
        LR_SCHEDULER: {"last_epoch": 19},
    }
    assert recovering.state_dict() == {"step": 0, "ntokens_seen": 0}
    assert recovering.optim.lr_schedulers.state_dict() == {"last_epoch": 0}


@pytest.mark.parametrize(
    "enabled, semi_sync_method, with_checkpointer",
    [
        (False, None, False),
        (True, None, False),
        (True, "diloco", True),
        (True, "local_sgd", False),
    ],
    ids=[
        "no-torchft",
        "per-step-quorum",
        "diloco-with-a-checkpointer",
        "local_sgd-without-a-checkpointer",
    ],
)
def test_ft_engine_registers_its_train_state_only_for_diloco_without_a_checkpointer(
    enabled, semi_sync_method, with_checkpointer
) -> None:
    """Without TorchFT there is nothing to register with. With a per-step
    quorum the engine registers nothing, as before. A checkpointer gives
    TorchFT the train state itself. LocalSGD gives TorchFT no state, so a
    recovery must not work with the train state alone."""
    engine = object.__new__(ft.FaultTolerantTrainingEngine)
    manager = MagicMock()
    engine.ft_manager = SimpleNamespace(enabled=enabled, manager=manager)
    if enabled:
        # TorchFTManager.use_async_quorum: no semi_sync_method.
        engine.ft_manager.use_async_quorum = semi_sync_method is None
    engine.fault_tolerance = SimpleNamespace(semi_sync_method=semi_sync_method)
    checkpointer_config = Mock() if with_checkpointer else None
    engine.config = SimpleNamespace(checkpointer=checkpointer_config)
    engine.model_parts = []
    engine.optim = SimpleNamespace(optimizers=None, lr_schedulers=None, ema=None)
    engine.output_dir = ""

    engine._initialize_checkpointer(extra_states=None, sd_adapter=None)

    assert _registered_train_state(engine) is None
    assert hasattr(engine, "checkpointer") == with_checkpointer


@pytest.mark.parametrize(
    "start_step, attempts, num_steps",
    [
        # A first step that is not committed would otherwise save step 0, the
        # seed checkpoint's step.
        (0, [(False, 0), (True, 1), (True, 1)], 2),
        # The first attempt recovers to step 5 and its vote fails: the step
        # moved, nothing was committed. Steps 6 and 7 are committed.
        (0, [(False, 5), (True, 1), (True, 1)], 7),
        # A run resumed from step 3 commits steps 4 and 5.
        (3, [(True, 1), (True, 1)], 5),
    ],
    ids=["vote-no", "recovery-vote-no", "resume"],
)
def test_ft_trainer_checkpoints_only_committed_steps(
    monkeypatch, start_step, attempts, num_steps
) -> None:
    """Only committed attempts are checkpointed (by the vote, not by whether
    the step moved), and the process group timeouts drop to the training
    value once, after the first committed attempt of the process, which is
    not step 1 after a recovery or a resume."""
    engine = SimpleNamespace(
        num_completed_steps=start_step,
        load_checkpoint=Mock(),
        save_checkpoint=Mock(),
        ft_manager=SimpleNamespace(enabled=True, replica_id=0),
        model_parts=[torch.nn.Linear(1, 1)],
        model_config=SimpleNamespace(),
        model_cls=None,
        optim=SimpleNamespace(optimizers=None),
        parallelism_context=None,
    )
    attempts_iter = iter(attempts)

    def train_step(data_iterator):
        engine.step_committed, moved = next(attempts_iter)
        engine.num_completed_steps += moved

    trainer = Mock(
        spec=ft.FaultTolerantTrainer,
        engine=engine,
        config=SimpleNamespace(
            profiler=SimpleNamespace(build=lambda **kwargs: MagicMock()),
            dump_folder="",
            fault_tolerance=None,
            validator=None,
            training=SimpleNamespace(steps=num_steps),
            comm=SimpleNamespace(train_timeout_seconds=1),
        ),
        dataloader=[],
        metrics_processor=Mock(),
        train_step=Mock(side_effect=train_step),
    )
    trainer.should_continue_training = (
        lambda: ft.FaultTolerantTrainer.should_continue_training(trainer)
    )
    monkeypatch.setattr(
        ft, "maybe_semi_sync_training", lambda *args, **kwargs: nullcontext()
    )
    set_pg_timeouts = Mock()
    monkeypatch.setattr(ft.dist_utils, "set_pg_timeouts", set_pg_timeouts)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)

    ft.FaultTolerantTrainer.train(trainer)

    assert trainer.train_step.call_count == len(attempts)
    assert engine.save_checkpoint.call_args_list == [
        call(last_step=False),
        call(last_step=True),
    ]
    set_pg_timeouts.assert_called_once_with(
        timeout=timedelta(seconds=1), parallelism_context=None
    )


def test_ft_engine_installs_all_reduce_hook_after_model_initialization() -> None:
    engine = object.__new__(ft.FaultTolerantTrainingEngine)
    engine.model_parts = [object()]
    engine.ft_manager = SimpleNamespace(maybe_set_all_reduce_hook=MagicMock())

    with patch.object(TrainingEngine, "_initialize_model") as initialize_model:
        ft.FaultTolerantTrainingEngine._initialize_model(
            engine,
            hf_assets_path="",
        )

    initialize_model.assert_called_once()
    engine.ft_manager.maybe_set_all_reduce_hook.assert_called_once_with(
        engine.model_parts
    )


@pytest.mark.parametrize("committed", [True, False])
def test_ft_optim_steps_the_lr_schedule_and_ema_only_on_commit(committed) -> None:
    """A step TorchFT votes out runs again, so TorchFTOptim.step leaves the LR
    schedule and the EMA for its retry."""
    optim = SimpleNamespace(
        optimizers=SimpleNamespace(step_committed=committed),
        lr_schedulers=Mock(),
        ema=Mock(),
        _quorum_manager=Mock(),
        _is_first_step_call=False,
        _run_update=Mock(return_value=torch.tensor(1.5)),
    )
    grad_norm = TorchFTOptim.step(optim, torch.tensor(2.0), current_step=7)
    assert grad_norm == 1.5
    assert optim.lr_schedulers.step.call_count == int(committed)
    assert optim.ema.step.call_args_list == ([call(7)] if committed else [])
