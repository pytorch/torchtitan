# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

import torch
from torchstore import RankRole
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.rl.trainer.trainer import MirroredState, Trainer
from torchtitan.rl.trainer.training_batch_builder import TrainingMicrobatch
from torchtitan.rl.transport.model_state_dict import ModelStateDictTransport
from torchtitan.rl.transport.rdma_microbatch import (
    RDMAMicrobatch,
    RDMAMicrobatchPrefetcher,
)
from torchtitan.training_engine import ForwardBackwardResult, TrainingEngine


def test_mirrored_state_uses_a_fixed_opaque_template() -> None:
    source = MirroredState()
    assert source.state_dict().keys() == {"state"}
    source.value = {"next_index": 4, "pending_indices": [1, 3]}

    restored = MirroredState()
    restored.load_state_dict(source.state_dict())

    assert restored.loaded == source.value
    assert restored.state_dict().keys() == {"state"}


def test_initialize_torchstore_client_uses_publisher_role() -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        with patch(
            "torchtitan.rl.trainer.trainer.ts.client", new_callable=AsyncMock
        ) as client:
            await trainer.initialize_torchstore_client()

        client.assert_awaited_once_with(role=RankRole.PUBLISHER)

    asyncio.run(run())


def test_push_model_state_dict_puts_on_push_stream_in_worker() -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        trainer._model_state_dict_transport = None
        # Model parts are torchtitan Modules (BaseModel in the engine).
        weight_part = Module()
        weight_part.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2)))
        buffer_part = Module()
        buffer_part.norm = RMSNorm.Config(
            normalized_shape=2, preserve_dtype_params=("weight",)
        ).build()
        buffer_part.norm.register_buffer("scale", torch.tensor(3.0))
        buffer_part.register_buffer("cache", torch.ones(2), persistent=False)
        # Under PP, a rank publishes the merged state dicts of its model parts.
        trainer.engine = SimpleNamespace(model_parts=[weight_part, buffer_part])
        trainer._transfer_dtype = torch.bfloat16
        stream = MagicMock()
        trainer._push_model_state_dict_stream = stream
        main_thread_id = threading.get_ident()
        worker_thread_ids = []

        def enter_stream() -> None:
            worker_thread_ids.append(threading.get_ident())

        async def put_state_dict(*args, **kwargs) -> None:
            # The put must run while the push stream is current and idle.
            stream.__exit__.assert_not_called()
            stream.synchronize.assert_called_once()
            worker_thread_ids.append(threading.get_ident())

        stream.__enter__.side_effect = enter_stream
        with patch(
            "torchtitan.rl.trainer.trainer.ts.put_state_dict",
            new_callable=AsyncMock,
            side_effect=put_state_dict,
        ) as put:
            await trainer.push_model_state_dict()

        put.assert_awaited_once_with(
            ANY,
            "model_state_dict",
            direct_rdma=False,
            transfer_dtype=torch.bfloat16,
            preserve_dtype_keys=frozenset({"norm.weight", "norm.scale"}),
        )
        # The live model tensors are put; TorchStore owns the CPU copy.
        state_dict = put.await_args.args[0]
        assert set(state_dict) == {"weight", "norm.weight", "norm.scale"}
        assert state_dict["weight"].data_ptr() == weight_part.weight.data_ptr()
        assert state_dict["norm.scale"].data_ptr() == buffer_part.norm.scale.data_ptr()
        stream.__exit__.assert_called_once()
        assert len(worker_thread_ids) == 2
        assert worker_thread_ids[0] == worker_thread_ids[1]
        assert worker_thread_ids[0] != main_thread_id

    asyncio.run(run())


def test_push_model_state_dict_carries_the_trainable_params_and_the_buffers() -> None:
    """A push leaves out the frozen parameters, which generators load from the
    checkpoint: the LoRA base, or a router gate with freeze_gate."""

    async def push(model_part: Module) -> set[str]:
        model_part.register_buffer("expert_bias", torch.zeros(2))
        trainer = object.__new__(Trainer)
        trainer.engine = SimpleNamespace(model_parts=[model_part])
        trainer._transfer_dtype = None
        trainer._push_model_state_dict_stream = None
        trainer._model_state_dict_transport = None
        with patch(
            "torchtitan.rl.trainer.trainer.ts.put_state_dict", new_callable=AsyncMock
        ) as put:
            await trainer.push_model_state_dict()
        return set(put.await_args.args[0])

    lora_part = (
        LoRATransform(rank=1, alpha=1.0)
        .transform(Linear.Config(in_features=2, out_features=2))
        .build()
    )
    frozen_part = Module()
    frozen_part.gate = torch.nn.Parameter(torch.ones(2, 2), requires_grad=False)

    assert asyncio.run(push(lora_part)) == {
        "lora_a.weight",
        "lora_b.weight",
        "expert_bias",
    }
    assert asyncio.run(push(frozen_part)) == {"expert_bias"}


def test_push_model_state_dict_stages_on_push_stream() -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        weight_part = Module()
        weight_part.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2)))
        trainer.engine = SimpleNamespace(model_parts=[weight_part])
        stream = MagicMock()
        trainer._push_model_state_dict_stream = stream
        main_thread_id = threading.get_ident()
        staged = []
        sync_thread_ids = []

        def stage(model_state_dict) -> None:
            # Staging runs on the push stream from the actor thread.
            stream.__enter__.assert_called_once()
            stream.__exit__.assert_not_called()
            assert threading.get_ident() == main_thread_id
            staged.append(model_state_dict)

        stream.synchronize.side_effect = lambda: sync_thread_ids.append(
            threading.get_ident()
        )
        transport = object.__new__(ModelStateDictTransport)
        trainer._model_state_dict_transport = transport
        with patch.object(transport, "_stage", side_effect=stage):
            await trainer.push_model_state_dict()
        assert len(staged) == 1
        assert staged[0]["weight"].data_ptr() == weight_part.weight.data_ptr()
        stream.__exit__.assert_called_once()
        # The wait for staging is off the event loop.
        assert len(sync_thread_ids) == 1
        assert sync_thread_ids[0] != main_thread_id

    asyncio.run(run())


def test_rl_trainer_validates_model_training_config_before_initialization(
    tmp_path,
) -> None:
    class ValidationReachedError(Exception):
        pass

    model_config = MagicMock()
    config = Trainer.Config(
        model=model_config, training=TrainingConfig(disable_accelerator_graphs=True)
    )

    with patch(
        "torchtitan.rl.trainer.trainer.validate_model_training_config",
        side_effect=ValidationReachedError,
    ) as validate:
        with pytest.raises(ValidationReachedError):
            Trainer(
                config,
                precision=PrecisionConfig(),
                max_num_documents=None,
                output_dir=str(tmp_path),
            )

    validate.assert_called_once_with(
        model_config,
        parallelism=config.parallelism,
        training=config.training,
        debug=config.debug,
        activation_remat=config.activation_remat,
        max_num_documents=None,
    )


def test_forward_backward_uses_global_token_count() -> None:
    engine = SimpleNamespace(
        device=torch.device("cpu"),
        num_completed_steps=0,
        garbage_collector=SimpleNamespace(run=MagicMock()),
        optim=SimpleNamespace(zero_grad=MagicMock()),
        config=SimpleNamespace(
            training=SimpleNamespace(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=False,
            ),
            parallelism=SimpleNamespace(
                storage_sharding=SimpleNamespace(
                    defer_gradient_reduction=False,
                    reshard_after_forward="default",
                ),
            ),
        ),
        parallelism_context=SimpleNamespace(
            fsdp_enabled=False, dp_enabled=False, pp_enabled=False
        ),
        model_parts=[],
        _preprocess_microbatch_groups=MagicMock(
            return_value=[("input", "labels", {}, {}) for _ in range(3)]
        ),
        _run_forward_backward=MagicMock(return_value=(torch.tensor(1.0), [])),
        _accelerator_graph_per_microbatch_group_enabled=False,
        sdc_replayer=None,
        flops_estimator=lambda inputs: inputs["input"].numel(),
    )
    microbatch_groups = [[_rl_microbatch(token)] for token in range(3)]

    result = TrainingEngine.forward_backward(
        engine,
        microbatch_groups=microbatch_groups,
        global_loss_token_counts=17,
        global_routing_token_counts=torch.tensor([19]),
    )

    torch.testing.assert_close(result.loss, torch.tensor(1.0))
    engine.garbage_collector.run.assert_called_once_with(1)
    engine.optim.zero_grad.assert_called_once_with(set_to_none=True)
    assert engine.num_accumulation_steps == 3
    engine._preprocess_microbatch_groups.assert_called_once_with(
        microbatch_groups, global_routing_token_counts=torch.tensor([19])
    )


def test_close_stops_training_engine() -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        engine = SimpleNamespace(
            close=MagicMock(),
        )
        trainer.engine = engine
        trainer._resume_state = MirroredState()
        transport = SimpleNamespace(close=AsyncMock())
        trainer._model_state_dict_transport = transport

        await Trainer.close(trainer)

        transport.close.assert_awaited_once_with()
        engine.close.assert_called_once_with()

    asyncio.run(run())


def test_policy_version_is_restored_with_training_engine_state() -> None:
    trainer = object.__new__(Trainer)
    engine = object.__new__(TrainingEngine)
    engine.num_completed_steps = 0
    engine.ntokens_seen = 0
    engine.sdc_replayer = None
    trainer.engine = engine

    engine.load_state_dict({"step": 7, "ntokens_seen": 128})

    assert trainer.policy_version == 7


def test_get_resume_state_returns_restored_state() -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        trainer._resume_state = MirroredState()
        trainer._resume_state.loaded = {"next_index": 11}

        assert await trainer.get_resume_state() == {"next_index": 11}

    asyncio.run(run())


@pytest.mark.parametrize("rdma", [False, True])
def test_forward_backward_accumulates_microbatch_metrics(rdma: bool) -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        trainer._model_state_dict_transport = None
        engine = SimpleNamespace(
            num_completed_steps=4,
            ntokens_seen=10,
            sdc_replayer=None,
            model_config=SimpleNamespace(mtp_layers=None),
            device=torch.device("cpu"),
            pp_has_last_stage=True,
        )
        engine.forward_backward = MagicMock(
            return_value=ForwardBackwardResult(
                loss=torch.tensor(0.5),
                loss_metrics=[
                    [
                        {
                            "loss/mean": torch.tensor(1.0),
                            "loss/max": torch.tensor(4.0),
                        }
                    ],
                    [
                        {
                            "loss/mean": torch.tensor(2.0),
                            "loss/max": torch.tensor(3.0),
                        }
                    ],
                ],
                num_flops=0,
            )
        )
        trainer.engine = engine
        trainer.config = Trainer.Config(model=MagicMock())
        trainer.dp_rank = 1
        trainer._num_rdma_batches_read = 0
        trainer._reduce_forward_backward_metrics = MagicMock(
            side_effect=lambda *, sum_reduced_metrics, max_reduced_metrics: {
                key: float(value.item())
                for key, value in {
                    **sum_reduced_metrics,
                    **max_reduced_metrics,
                }.items()
            }
        )
        batch = TrainingMicrobatch(
            input=torch.tensor([1]),
            labels=torch.tensor([2]),
            positions=torch.tensor([0]),
            padding_mask=torch.tensor([False]),
            loss_token_counts=torch.tensor([1]),
            routing_token_counts=torch.tensor([1]),
            generator_logprobs=torch.tensor([0.0]),
            temperature=torch.tensor([1.0]),
            loss_mask=torch.tensor([True]),
            advantages=torch.tensor([1.0]),
        )

        # This rank's column (dp_rank 1); with RDMA, the trainer reads it.
        microbatches = (
            [
                MagicMock(
                    spec=RDMAMicrobatch,
                    read=AsyncMock(return_value=batch),
                    batch_index=0,
                    dp_rank=1,
                    microbatch_index=microbatch_index,
                )
                for microbatch_index in range(2)
            ]
            if rdma
            else [batch, batch]
        )

        result = await Trainer.forward_backward(
            trainer,
            [[microbatch] for microbatch in microbatches],
            torch.tensor([3]),
            torch.tensor([2]),
        )

        engine.forward_backward.assert_called_once_with(
            microbatch_groups=ANY,
            global_loss_token_counts=torch.tensor([3]),
            global_routing_token_counts=torch.tensor([2]),
        )
        # RDMAMicrobatches are read through the prefetcher; by value, the column is passed as is.
        groups = engine.forward_backward.call_args.kwargs["microbatch_groups"]
        assert isinstance(groups, RDMAMicrobatchPrefetcher) == rdma
        assert list(groups) == [[batch], [batch]]
        assert trainer._step_num_tokens_per_dp_rank == (
            2 * trainer.config.training.num_tokens_per_microbatch_per_dp_rank
        )
        if rdma:
            assert trainer._num_rdma_batches_read == 1
            # The read time is reported only when there was a read.
            assert result.pop("timing/trainer/read_microbatches/max") >= 0
        assert trainer._reduce_forward_backward_metrics.call_count == (3 if rdma else 2)
        assert result == {"loss/mean": 3.0, "loss/max": 4.0}

    asyncio.run(run())


@pytest.mark.parametrize(
    ("batch_index", "dp_rank", "microbatch_index"),
    [(1, 1, 0), (0, 0, 0), (0, 1, 1)],
    ids=["another_batch", "another_rank", "out_of_order"],
)
def test_forward_backward_rejects_a_misplaced_rdma_microbatch(
    batch_index: int, dp_rank: int, microbatch_index: int
) -> None:
    trainer = object.__new__(Trainer)
    trainer._model_state_dict_transport = None
    trainer.engine = SimpleNamespace(num_completed_steps=0)
    trainer.config = Trainer.Config(model=MagicMock())
    trainer.dp_rank = 1
    trainer._num_rdma_batches_read = 0
    wrong = MagicMock(
        spec=RDMAMicrobatch,
        batch_index=batch_index,
        dp_rank=dp_rank,
        microbatch_index=microbatch_index,
    )

    with pytest.raises(ValueError, match=r"expected \(0, 1, 0\)"):
        asyncio.run(
            Trainer.forward_backward(
                trainer, [[wrong]], torch.tensor([1]), torch.tensor([1])
            )
        )
    wrong.read.assert_not_called()


def _rl_microbatch(token: int) -> TrainingMicrobatch:
    return TrainingMicrobatch(
        input=torch.tensor([token]),
        labels=torch.tensor([token + 1]),
        positions=torch.tensor([0]),
        padding_mask=torch.tensor([False]),
        loss_token_counts=torch.tensor([1]),
        routing_token_counts=torch.tensor([1]),
        generator_logprobs=torch.tensor([0.0]),
        loss_mask=torch.tensor([True]),
        advantages=torch.tensor([1.0]),
        temperature=torch.tensor([0.7]),
    )


def test_forward_backward_preprocesses_images_before_training() -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        engine = SimpleNamespace(num_completed_steps=0, pp_has_last_stage=False)
        engine.forward_backward = MagicMock(
            return_value=ForwardBackwardResult(
                loss=torch.tensor(-1.0), loss_metrics=[[{}]], num_flops=0
            )
        )
        trainer.engine = engine
        trainer.config = Trainer.Config(model=MagicMock())
        trainer.dp_rank = 0
        preprocessed = _rl_microbatch(1)
        microbatch = MagicMock(spec=TrainingMicrobatch)
        microbatch.preprocess_images.return_value = preprocessed

        await Trainer.forward_backward(
            trainer, [[microbatch]], torch.tensor([1]), torch.tensor([1])
        )

        groups = engine.forward_backward.call_args.kwargs["microbatch_groups"]
        assert groups == [[preprocessed]]

    asyncio.run(run())


def test_forward_backward_without_last_pipeline_stage_returns_no_metrics() -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        trainer._model_state_dict_transport = None
        engine = SimpleNamespace(num_completed_steps=0, pp_has_last_stage=False)
        engine.forward_backward = MagicMock(
            return_value=ForwardBackwardResult(
                loss=torch.tensor(-1.0), loss_metrics=[[{}, {}], [{}, {}]], num_flops=0
            )
        )
        trainer.engine = engine
        trainer.config = Trainer.Config(model=MagicMock())
        trainer.dp_rank = 1
        trainer._reduce_forward_backward_metrics = MagicMock()
        # This rank's column: two pipeline steps of two microbatches each.
        microbatch_groups = [
            [_rl_microbatch(10 * group + index) for index in range(2)]
            for group in range(2)
        ]

        result = await Trainer.forward_backward(
            trainer, microbatch_groups, torch.tensor([3]), torch.tensor([2])
        )

        engine.forward_backward.assert_called_once_with(
            microbatch_groups=microbatch_groups,
            global_loss_token_counts=torch.tensor([3]),
            global_routing_token_counts=torch.tensor([2]),
        )
        assert trainer._step_num_tokens_per_dp_rank == (
            4 * trainer.config.training.num_tokens_per_microbatch_per_dp_rank
        )
        trainer._reduce_forward_backward_metrics.assert_not_called()
        assert result is None

    asyncio.run(run())


def test_optim_step_advances_profiler_and_reports_aux_loss_metrics() -> None:
    async def run() -> None:
        trainer = object.__new__(Trainer)
        device_mem_stats = SimpleNamespace(
            max_active_gib=3.0,
            max_active_pct=4.0,
            max_reserved_gib=5.0,
            max_reserved_pct=6.0,
            num_alloc_retries=0,
            num_ooms=0,
        )
        device_memory_monitor = SimpleNamespace(
            get_peak_stats=MagicMock(return_value=device_mem_stats),
            reset_peak_stats=MagicMock(),
        )
        engine = SimpleNamespace(
            optim=SimpleNamespace(
                lr_schedulers=SimpleNamespace(
                    get_metrics=MagicMock(
                        return_value={"lr/AdamW/0": 0.25, "lr/AdamW/1": 0.125}
                    )
                )
            ),
            parallelism_context=SimpleNamespace(
                non_data_parallel_size=1,
                dp_enabled=False,
                dp_cp_enabled=False,
                dp_replicate=1,
                dp_shard=1,
                get_optional_mesh=lambda _: None,
            ),
            num_completed_steps=4,
            ntokens_seen=12,
            has_quantization=False,
            device=torch.device("cpu"),
            device_memory_monitor=device_memory_monitor,
            optim_step=MagicMock(return_value=torch.tensor(2.0)),
            save_checkpoint=MagicMock(),
            step_profiler=MagicMock(),
        )
        engine.optim_step.side_effect = lambda: (
            setattr(engine, "num_completed_steps", engine.num_completed_steps + 1),
            torch.tensor(2.0),
        )[1]
        trainer.engine = engine
        trainer._resume_state = MirroredState()
        trainer.gpu_peak_flops = 1000
        trainer._step_compute_start = 0.0
        trainer._step_num_tokens_per_dp_rank = 10
        trainer._num_flops = 2000
        trainer._push_model_state_dict_stream = MagicMock()
        compute_stream = MagicMock()

        with (
            patch(
                "torchtitan.rl.trainer.trainer.torch.accelerator.current_stream",
                return_value=compute_stream,
            ),
            patch("torchtitan.rl.trainer.trainer.time.perf_counter", return_value=2.0),
            patch(
                "torchtitan.rl.trainer.trainer.collect_aux_loss_metrics",
                return_value={"aux_loss/mean": torch.tensor(0.5)},
            ),
            patch(
                "torchtitan.rl.trainer.trainer.compute_training_performance_metrics",
                return_value={
                    "tokens_per_second": 10.0,
                    "tflops": 2.0,
                    "mfu_percent": 50.0,
                },
            ) as compute_performance,
        ):
            result = await Trainer.optim_step(
                trainer,
                resume_state={"next_index": 3},
            )

        assert result.policy_version == 5
        trainer._push_model_state_dict_stream.wait_stream.assert_called_once_with(
            compute_stream
        )
        assert result.metrics == {
            "trainer/grad_norm/mean": 2.0,
            "trainer/lr/AdamW/0": 0.25,
            "trainer/lr/AdamW/1": 0.125,
            "trainer/policy_version": 5.0,
            "trainer/tokens_per_second": 10.0,
            "trainer/tflops": 2.0,
            "trainer/memory/max_active_gib": 3.0,
            "trainer/memory/max_active_percent": 4.0,
            "trainer/memory/max_reserved_gib": 5.0,
            "trainer/memory/max_reserved_percent": 6.0,
            "trainer/memory/num_alloc_retries": 0.0,
            "trainer/memory/num_ooms": 0.0,
            "trainer/mfu_percent": 50.0,
            "aux_loss/mean": 0.5,
        }
        engine.optim_step.assert_called_once_with()
        assert trainer._resume_state.value == {"next_index": 3}
        engine.save_checkpoint.assert_called_once_with(last_step=False)
        engine.step_profiler.assert_called_once_with()
        compute_performance.assert_called_once_with(
            num_tokens=10,
            elapsed_time=2.0,
            non_data_parallel_size=1,
            num_flops=2000.0,
            gpu_peak_flops=1000,
            has_quantization=False,
        )
        device_memory_monitor.get_peak_stats.assert_called_once_with()
        device_memory_monitor.reset_peak_stats.assert_called_once_with()

    asyncio.run(run())


def test_trainer_warmup_preserves_weights_buffers_and_respects_max_num_documents() -> (
    None
):
    """Warmup compiles forward/backward/clip without mutating parameters, buffers, optimizer
    state, or ntokens_seen, and pads documents past max_num_documents."""

    class _BufferMutatingModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 8))
            self.register_buffer("expert_counts", torch.tensor([1.0, 2.0, 3.0, 4.0]))

        def forward(self, microbatch: TrainingMicrobatch) -> torch.Tensor:
            with torch.no_grad():
                self.expert_counts.add_(1.0)
            return self.weight.sum() * (microbatch.input.float().mean() * 0.0 + 1.0)

    async def run() -> None:
        module = _BufferMutatingModule()
        initial_weight = module.weight.detach().clone()
        initial_counts = module.expert_counts.clone()
        optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3, foreach=True)
        clip_calls: list[int] = []
        seen_groups: list = []

        def fake_fwd_bwd(
            *,
            microbatch_groups,
            global_loss_token_counts,
            global_routing_token_counts,
        ):
            engine.ntokens_seen += 128
            for group in microbatch_groups:
                for microbatch in group:
                    loss = module(microbatch)
                    loss.backward()
            seen_groups.append(
                (
                    microbatch_groups,
                    global_loss_token_counts,
                    global_routing_token_counts,
                )
            )

        def fake_clip_grad_norm() -> torch.Tensor:
            clip_calls.append(1)
            return torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)

        device_memory_monitor = MagicMock()
        engine = SimpleNamespace(
            parallelism_context=SimpleNamespace(pp_enabled=False, pp=1),
            model_parts=[module],
            max_num_documents=2,
            ntokens_seen=42,
            forward_backward=fake_fwd_bwd,
            optim=SimpleNamespace(
                clip_grad_norm=fake_clip_grad_norm,
                zero_grad=optimizer.zero_grad,
                optimizers=[optimizer],
            ),
            device_memory_monitor=device_memory_monitor,
        )
        trainer = object.__new__(Trainer)
        trainer.engine = engine
        model_config = object.__new__(Decoder.Config)
        object.__setattr__(model_config, "vocab_size", 256)
        object.__setattr__(model_config, "max_context_length", 32)
        trainer.config = SimpleNamespace(
            training=SimpleNamespace(
                num_tokens_per_microbatch_per_dp_rank=128,
            ),
            parallelism=SimpleNamespace(num_pp_microbatches=4),
            model=model_config,
        )
        trainer.dp_rank = 0
        trainer.dp_size = 2

        await Trainer.warmup(trainer)

        # Weights, mutated forward buffers, grads, and ntokens_seen preserved; optimizer
        # state is materialized at step=0 with zero moments (bitwise identical to cold).
        assert torch.equal(module.weight, initial_weight)
        assert torch.equal(module.expert_counts, initial_counts)
        assert module.weight.grad is None
        state = optimizer.state[module.weight]
        assert state["step"].item() == 0
        assert torch.equal(state["exp_avg"], torch.zeros_like(module.weight))
        assert torch.equal(state["exp_avg_sq"], torch.zeros_like(module.weight))
        assert engine.ntokens_seen == 42
        assert len(clip_calls) == 1
        device_memory_monitor.reset_peak_stats.assert_called_once_with()

        # max_num_documents=2 with max_context_length=32 => 64 valid tokens + 64 padded tokens,
        # sent across 2 warmup microbatches (non-PP) to compile gradient accumulation too.
        groups, global_loss, global_routing = seen_groups[0]
        assert len(groups) == 1 and len(groups[0]) == 2
        microbatch = groups[0][0]
        assert microbatch.input.shape == (128,)
        assert microbatch.positions.dtype == torch.int64
        assert not bool(microbatch.padding_mask[:64].any())
        assert bool(microbatch.padding_mask[64:].all())
        assert not bool(microbatch.loss_mask[64:].any())
        assert bool(microbatch.loss_mask[:64].any())
        assert int(global_routing.item()) == 64 * 2 * 2
        assert int(global_loss.item()) == int(microbatch.loss_mask.sum().item()) * 2 * 2

        # PP > 1 sends one pipeline step of num_pp_microbatches synthetic microbatches.
        engine.parallelism_context = SimpleNamespace(pp_enabled=True, pp=2)
        await Trainer.warmup(trainer)
        pp_groups, _, pp_routing = seen_groups[1]
        assert len(pp_groups) == 1 and len(pp_groups[0]) == 4
        assert int(pp_routing.item()) == 64 * 2 * 4
        assert torch.equal(module.expert_counts, initial_counts)
        assert module.weight.grad is None

    asyncio.run(run())


def test_trainer_warmup_steps_prepopulated_zero_step_adamw_and_preserves_resumed() -> (
    None
):
    """Pre-allocated zero-step AdamW state (CPU moment offload) gets a zero-lr warmup step,
    while non-zero resumed optimizer state is left untouched."""

    async def run() -> None:
        fresh_param = torch.nn.Parameter(torch.randn(4, 4))
        resumed_param = torch.nn.Parameter(torch.randn(4, 4))
        initial_fresh = fresh_param.detach().clone()
        initial_resumed = resumed_param.detach().clone()

        fresh_opt = torch.optim.AdamW([fresh_param], lr=1e-3, weight_decay=0.1)
        fresh_opt.state[fresh_param] = {
            "step": torch.tensor(0.0),
            "exp_avg": torch.zeros_like(fresh_param),
            "exp_avg_sq": torch.zeros_like(fresh_param),
        }
        resumed_opt = torch.optim.AdamW([resumed_param], lr=1e-3, weight_decay=0.1)
        resumed_avg = torch.full_like(resumed_param, 0.25)
        resumed_sq = torch.full_like(resumed_param, 0.5)
        resumed_opt.state[resumed_param] = {
            "step": torch.tensor(5.0),
            "exp_avg": resumed_avg.clone(),
            "exp_avg_sq": resumed_sq.clone(),
        }

        fresh_step_calls: list[float] = []
        orig_fresh_step = fresh_opt.step

        def spy_fresh_step(closure=None):
            fresh_step_calls.append(float(fresh_opt.param_groups[0]["lr"]))
            return orig_fresh_step(closure=closure)

        fresh_opt.step = spy_fresh_step  # type: ignore[method-assign]
        resumed_step_calls: list[int] = []
        resumed_opt.step = lambda closure=None: resumed_step_calls.append(1)  # type: ignore[method-assign]

        def noop_fwd_bwd(**kwargs) -> None:
            pass

        def zero_all_grads(set_to_none: bool = True) -> None:
            fresh_opt.zero_grad(set_to_none=set_to_none)
            resumed_opt.zero_grad(set_to_none=set_to_none)

        engine = SimpleNamespace(
            parallelism_context=SimpleNamespace(pp_enabled=False, pp=1),
            model_parts=[],
            max_num_documents=None,
            ntokens_seen=0,
            forward_backward=noop_fwd_bwd,
            optim=SimpleNamespace(
                clip_grad_norm=lambda: torch.tensor(0.0),
                zero_grad=zero_all_grads,
                optimizers=[fresh_opt, resumed_opt],
            ),
            device_memory_monitor=MagicMock(),
        )
        trainer = object.__new__(Trainer)
        trainer.engine = engine
        model_config = object.__new__(Decoder.Config)
        object.__setattr__(model_config, "vocab_size", 256)
        object.__setattr__(model_config, "max_context_length", 128)
        trainer.config = SimpleNamespace(
            training=SimpleNamespace(num_tokens_per_microbatch_per_dp_rank=128),
            parallelism=SimpleNamespace(num_pp_microbatches=1),
            model=model_config,
        )
        trainer.dp_rank = 0
        trainer.dp_size = 1

        await Trainer.warmup(trainer)

        # Fresh pre-allocated zero-step AdamW ran one zero-lr step, then reset state and lr.
        assert fresh_step_calls == [0.0]
        assert fresh_opt.param_groups[0]["lr"] == 1e-3
        assert torch.equal(fresh_param, initial_fresh)
        assert fresh_param.grad is None
        assert fresh_opt.state[fresh_param]["step"].item() == 0
        assert torch.equal(
            fresh_opt.state[fresh_param]["exp_avg"], torch.zeros_like(fresh_param)
        )
        assert torch.equal(
            fresh_opt.state[fresh_param]["exp_avg_sq"], torch.zeros_like(fresh_param)
        )

        # Resumed optimizer (step=5) was neither stepped nor zeroed.
        assert resumed_step_calls == []
        assert torch.equal(resumed_param, initial_resumed)
        assert resumed_opt.state[resumed_param]["step"].item() == 5
        assert torch.equal(resumed_opt.state[resumed_param]["exp_avg"], resumed_avg)
        assert torch.equal(resumed_opt.state[resumed_param]["exp_avg_sq"], resumed_sq)

    asyncio.run(run())
