# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

import torchtitan.experiments.torchft.trainer as ft
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.validator import Validator
from torchtitan.config import override
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.distributed import DistributedTopology, ParallelismContext
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.moe import ExpertBalanceMetrics
from torchtitan.models.llama3 import build_model_config
from torchtitan.models.muse_glimmer import (
    build_model_config as build_muse_glimmer_config,
)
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


def test_ft_rejects_expert_balance_metrics() -> None:
    parallelism = ParallelismConfig()
    with pytest.raises(ValueError, match="not supported with TorchFT"):
        ft.FaultTolerantTrainer.Config(
            model=build_model_config(
                "debugmodel", seq_len=2048, attn_backend="flex", parallelism=parallelism
            ),
            tokenizer=None,
            loss=CrossEntropyLoss.Config(),
            parallelism=parallelism,
            expert_balance_metrics=ExpertBalanceMetrics.Config(),
        )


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
    ("dp_degree", "cp_degree", "use_ft_pg"),
    [(1, 1, True), (1, 2, True), (2, 2, True), (1, 2, False), (2, 2, False)],
)
def test_ft_averages_logged_loss_and_flops_by_active_replica_count(
    monkeypatch, dp_degree, cp_degree, use_ft_pg
):
    dp_cp_enabled = dp_degree * cp_degree > 1
    loss_mesh = SimpleNamespace(size=lambda: dp_degree * cp_degree)
    dp_mesh = SimpleNamespace(size=lambda: dp_degree) if dp_degree > 1 else None
    ft_pg = Mock(size=lambda: 2) if use_ft_pg else None
    cp_mesh = SimpleNamespace()
    meshes = {"dp": dp_mesh, "cp": cp_mesh, "loss": loss_mesh}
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
        optim=Mock(lr_schedulers=Mock(schedulers=[Mock(get_last_lr=lambda: [0.1])])),
        num_completed_steps=1,
        ntokens_seen=4,
        model_config=SimpleNamespace(mtp_layers=None),
        forward_backward=Mock(
            return_value=ForwardBackwardResult(torch.tensor(2.0), [], 400)
        ),
        optim_step=Mock(return_value=torch.tensor(0.0)),
    )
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
    trainer.metrics_processor.log_async.assert_called_once()
    _, logged_loss, *_ = trainer.metrics_processor.log_async.call_args.args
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
