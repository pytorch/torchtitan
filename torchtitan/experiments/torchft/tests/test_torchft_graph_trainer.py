# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchFT with GraphTrainer's whole-step graph and SimpleFSDP."""

import contextlib
import dataclasses
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torchtitan_recipes.tests.graph_trainer.llama3 import (
    graph_trainer_llama3_debugmodel,
)

from torchtitan.experiments.graph_trainer.trainer import (
    GraphTrainer,
    GraphTrainingEngine,
)
from torchtitan.experiments.torchft import manager as manager_module
from torchtitan.experiments.torchft.config.job_config import FaultTolerance
from torchtitan.experiments.torchft.tests.conftest import (
    loopback_store,
    needs_reconfigure,
)
from torchtitan.experiments.torchft.trainer import (
    FaultTolerantTrainer,
    FaultTolerantTrainingEngine,
)


def _init_fields(config):
    return {
        f.name: getattr(config, f.name) for f in dataclasses.fields(config) if f.init
    }


def _torchft_optim(optim):
    """The TorchFT form of an Optim.Config, field by field: a per-step quorum
    needs TorchFTOptim with TorchFTOptimizersContainer."""
    from torchtitan.experiments.torchft.optimizer import (
        TorchFTOptim,
        TorchFTOptimizersContainer,
    )

    return TorchFTOptim.Config(
        **{
            **_init_fields(optim),
            "optimizer": TorchFTOptimizersContainer.Config(
                **_init_fields(optim.optimizer)
            ),
        }
    )


def _graph_trainer_config() -> GraphTrainer.Config:
    # The GraphTrainer Llama 3 debug model of the graph_trainer tests.
    return graph_trainer_llama3_debugmodel()


def test_ft_graph_trainer_takes_a_graph_trainer_config() -> None:
    """A GraphTrainer config converts field by field, compile included, and
    keeps GraphTrainer's config checks."""
    from torchtitan.experiments.torchft.graph_trainer import FaultTolerantGraphTrainer

    graph_config = _graph_trainer_config()
    graph_config.compile.memory_policy = "sac"
    config = FaultTolerantGraphTrainer.Config(**_init_fields(graph_config))
    assert config.compile is graph_config.compile
    assert isinstance(config, FaultTolerantTrainer.Config)
    assert not config.fault_tolerance.enable

    graph_config.training.preprocess_microbatch_groups_lazily = True
    with pytest.raises(ValueError, match="preprocess_microbatch_groups_lazily"):
        FaultTolerantGraphTrainer.Config(**_init_fields(graph_config))


def test_ft_graph_engine_combines_the_ft_and_graph_engines() -> None:
    """TorchFT's distributed runtime, optimizer, checkpointer and committed
    step, with GraphTrainer's parallelize arguments and traced step."""
    from torchtitan.experiments.torchft.graph_trainer import (
        FaultTolerantGraphTrainer,
        FaultTolerantGraphTrainingEngine,
    )

    engine_cls = FaultTolerantGraphTrainingEngine
    assert FaultTolerantGraphTrainer.engine_cls is engine_cls
    assert FaultTolerantTrainer.engine_cls is FaultTolerantTrainingEngine
    for name in (
        "__init__",
        "_initialize_distributed_runtime",
        "_initialize_model",
        "_initialize_optim",
        "_initialize_checkpointer",
        "load_state_dict",
        "optim_step",
    ):
        assert getattr(engine_cls, name) is getattr(FaultTolerantTrainingEngine, name)
    for name in (
        "_parallelize_kwargs",
        "_initialize_forward_backward",
        "_preprocess_microbatch_groups",
        "_forward_backward_body",
        "close",
    ):
        assert getattr(engine_cls, name) is getattr(GraphTrainingEngine, name)


def test_ft_graph_trainer_needs_the_torchft_optimizer_under_a_per_step_quorum() -> (
    None
):
    """As FaultTolerantTrainer.Config: optim_step reads the commit vote from
    the TorchFT optimizer container, so a per-step quorum with the stock
    optimizer raises; without TorchFT, or in semi-sync training, it doesn't."""
    from torchtitan.experiments.torchft.graph_trainer import FaultTolerantGraphTrainer

    graph_config = _graph_trainer_config()
    fields = _init_fields(graph_config)
    fields["fault_tolerance"] = FaultTolerance(enable=True)
    with pytest.raises(ValueError, match="TorchFTOptim.Config"):
        FaultTolerantGraphTrainer.Config(**fields)
    FaultTolerantGraphTrainer.Config(
        **{**fields, "optim": _torchft_optim(graph_config.optim)}
    )
    for fault_tolerance in (
        FaultTolerance(enable=False),
        FaultTolerance(enable=True, semi_sync_method="local_sgd"),
    ):
        FaultTolerantGraphTrainer.Config(
            **{**fields, "fault_tolerance": fault_tolerance}
        )


def test_ft_graph_trainer_rejects_paged_stash_under_a_per_step_quorum() -> None:
    """A deferred overflow check skips the step in the overflowing group only,
    after the others averaged its gradients in and committed them; a blocking
    one reruns the step, whose zero_grad starts a second quorum in it."""
    from torchtitan.experiments.torchft.graph_trainer import FaultTolerantGraphTrainer

    graph_config = _graph_trainer_config()
    graph_config.compile.memory_policy = "sac_and_paged_stash"
    fields = _init_fields(graph_config)
    fields["optim"] = _torchft_optim(graph_config.optim)
    for overflow_check in ("deferred", "blocking"):
        graph_config.compile.paged_stash.overflow_check = overflow_check
        fields["fault_tolerance"] = FaultTolerance(enable=True)
        with pytest.raises(ValueError, match="sac_and_paged_stash"):
            FaultTolerantGraphTrainer.Config(**fields)
        # Without TorchFT, or in semi-sync training, which has no per-step
        # quorum, paged stash stays allowed.
        for fault_tolerance in (
            FaultTolerance(enable=False),
            FaultTolerance(enable=True, semi_sync_method="local_sgd"),
        ):
            fields["fault_tolerance"] = fault_tolerance
            FaultTolerantGraphTrainer.Config(**fields)


def _ft_manager(
    *,
    group_size,
    replica_id,
    manager=None,
    use_async_quorum=True,
    process_group_timeout=timedelta(seconds=30),
):
    ft_manager = object.__new__(manager_module.TorchFTManager)
    ft_manager._manager = manager if manager is not None else object()
    ft_manager.group_size = group_size
    ft_manager.replica_id = replica_id
    ft_manager.use_async_quorum = use_async_quorum
    ft_manager._process_group_timeout = process_group_timeout
    # No _grad_buffers: allreduce_gradients creates it, as for a subclass
    # that builds the Manager without TorchFTManager.__init__.
    return ft_manager


def test_ft_graph_engine_counts_replica_groups_in_the_data_parallel_ranks() -> None:
    """A train step's tokens split over the replica groups too, as in
    FaultTolerantTrainer's gradient accumulation steps."""
    from torchtitan.experiments.torchft.graph_trainer import (
        FaultTolerantGraphTrainingEngine,
    )

    engine = object.__new__(FaultTolerantGraphTrainingEngine)
    engine.parallelism_context = SimpleNamespace(dp_replicate=1, dp_shard=2)
    engine.ft_manager = _ft_manager(group_size=3, replica_id=1)
    assert engine._num_data_parallel_ranks() == 6
    engine.ft_manager = manager_module.TorchFTManager(
        manager_module.TorchFTManager.Config()
    )
    assert engine._num_data_parallel_ranks() == 2


@pytest.mark.parametrize(
    "num_tokens_per_train_step, num_microbatches", [(-1, 1), (4 * 2 * 3 * 64, 4)]
)
def test_ft_graph_engine_builds_the_graph_runtime_for_its_share_of_the_tokens(
    num_tokens_per_train_step, num_microbatches
) -> None:
    """GraphRuntime runs this replica group's microbatches: a train step's
    tokens split over the in-group data-parallel ranks and the replica groups."""
    from torchtitan.experiments.graph_trainer import trainer as graph_trainer_module
    from torchtitan.experiments.torchft.graph_trainer import (
        FaultTolerantGraphTrainingEngine,
    )

    engine = object.__new__(FaultTolerantGraphTrainingEngine)
    engine.parallelism_context = SimpleNamespace(
        pp_enabled=False, dp_replicate=1, dp_shard=2
    )
    engine.ft_manager = _ft_manager(group_size=3, replica_id=0)
    engine.config = SimpleNamespace(
        parallelism=SimpleNamespace(
            storage_sharding=SimpleNamespace(defer_gradient_reduction=False)
        ),
        dist_moe_runtime=None,
        training=SimpleNamespace(
            num_tokens_per_train_step=num_tokens_per_train_step,
            num_tokens_per_microbatch_per_dp_rank=64,
            disable_accelerator_graphs=True,
        ),
        sdc_replayer=None,
        compile=SimpleNamespace(memory_policy="sac", trace_optimizer_step=False),
    )
    engine.model_parts = [torch.nn.Linear(1, 1)]
    engine.device = torch.device("cpu")
    engine.loss_fn = None
    built = {}

    def make_spmd_graph_runtime(model, *, gradient_accumulation_steps, **kwargs):
        built["gradient_accumulation_steps"] = gradient_accumulation_steps
        stage = SimpleNamespace(is_first=True, is_last=True)
        return SimpleNamespace(schedule=SimpleNamespace(_stages=[stage]))

    with patch.object(
        graph_trainer_module, "make_spmd_graph_runtime", make_spmd_graph_runtime
    ):
        engine._initialize_forward_backward()
    assert built["gradient_accumulation_steps"] == num_microbatches


def test_ft_graph_trainer_runs_the_microbatches_in_the_graph_runtime() -> None:
    """As GraphTrainer: GraphRuntime runs a train step's microbatches, so the
    train loop runs one gradient accumulation step."""
    from torchtitan.experiments.torchft.graph_trainer import FaultTolerantGraphTrainer

    def ft_trainer_init(self, config):
        self.engine = SimpleNamespace(
            parallelism_context=SimpleNamespace(pp_enabled=False),
            pp_schedule=SimpleNamespace(num_microbatches=4),
        )
        self.gradient_accumulation_steps = 4

    trainer = object.__new__(FaultTolerantGraphTrainer)
    with patch.object(FaultTolerantTrainer, "__init__", ft_trainer_init):
        FaultTolerantGraphTrainer.__init__(trainer, None)
    assert trainer.gradient_accumulation_steps == 1
    assert trainer.num_pp_microbatches == 4


def test_ft_graph_engine_reduces_gradients_before_the_optimizer_step() -> None:
    """The cross-replica reduction follows the traced forward/backward, before
    optim_step clips, votes and steps."""
    from torchtitan.experiments.torchft.graph_trainer import (
        FaultTolerantGraphTrainingEngine,
    )

    calls = []
    engine = object.__new__(FaultTolerantGraphTrainingEngine)
    engine.model_parts = [torch.nn.Linear(2, 2)]
    engine.ft_manager = SimpleNamespace(
        allreduce_gradients=lambda model_parts: calls.append(
            ("allreduce_gradients", model_parts)
        )
    )
    result = object()

    def forward_backward(self, **kwargs):
        calls.append(("forward_backward", kwargs))
        return result

    with patch.object(GraphTrainingEngine, "forward_backward", forward_backward):
        assert engine.forward_backward(microbatch_groups=[1]) is result
    assert calls == [
        ("forward_backward", {"microbatch_groups": [1]}),
        ("allreduce_gradients", engine.model_parts),
    ]


class _DoublingManager:
    """Stands in for torchft.Manager.allreduce: doubles each buffer it gets."""

    def __init__(self):
        self.buffers = []
        self.wait_timeouts = []

    def allreduce(self, tensor):
        self.buffers.append((tensor.dtype, tensor.numel()))
        tensor.mul_(2)
        return SimpleNamespace(
            wait=lambda timeout=None: self.wait_timeouts.append(timeout)
        )

    def errored(self):
        return None

    def is_participating(self):
        return True

    def wait_quorum(self):
        pass


class _PeerWithEveryGradientManager(_DoublingManager):
    """Stands in for torchft.Manager.allreduce of this group and one other,
    whose buffer is all ones: a gradient of ones for every parameter."""

    def allreduce(self, tensor):
        tensor.add_(1).div_(2)
        return SimpleNamespace(wait=lambda timeout=None: None)


@pytest.fixture
def one_rank_mesh():
    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
        yield dist.init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))
    finally:
        dist.destroy_process_group()


def test_allreduce_gradients_reduces_the_local_shards(one_rank_mesh) -> None:
    """Gradients that are sharded DTensors, as SimpleFSDP's are, reduce their
    local shard. One all-reduce per dtype; a parameter shared by two model
    parts reduces once; a parameter without a gradient contributes zeros and
    keeps no gradient."""
    sharded = torch.nn.Parameter(
        distribute_tensor(torch.zeros(4, 2), one_rank_mesh, [Shard(0)])
    )
    sharded.grad = distribute_tensor(
        torch.arange(8.0).reshape(4, 2), one_rank_mesh, [Shard(0)]
    )
    fp32 = torch.nn.Parameter(torch.zeros(10))
    fp32.grad = torch.ones(10)
    bf16 = torch.nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))
    bf16.grad = torch.ones(3, dtype=torch.bfloat16)
    no_grad = torch.nn.Parameter(torch.zeros(2))

    part0 = torch.nn.ParameterList([sharded, fp32, no_grad])
    part1 = torch.nn.ParameterList([bf16, fp32])
    manager = _DoublingManager()
    _ft_manager(group_size=2, replica_id=0, manager=manager).allreduce_gradients(
        [part0, part1]
    )

    assert isinstance(sharded.grad, DTensor)
    torch.testing.assert_close(
        sharded.grad.full_tensor(), 2 * torch.arange(8.0).reshape(4, 2)
    )
    torch.testing.assert_close(fp32.grad, torch.full((10,), 2.0))
    torch.testing.assert_close(bf16.grad, torch.full((3,), 2.0, dtype=torch.bfloat16))
    assert no_grad.grad is None
    # Each buffer ends with one has-gradient flag per parameter.
    assert manager.buffers == [
        (torch.float32, 8 + 10 + 2 + 3),
        (torch.bfloat16, 3 + 1),
    ]
    # Each all-reduce waits with the process group timeout. Without one, the
    # wait of torchft's ProcessGroupNCCL returns before the collective ends,
    # and a peer that dies during it hangs the next device sync instead of
    # aborting it.
    assert manager.wait_timeouts == [timedelta(seconds=30)] * 2


class _StoragePtrManager(_DoublingManager):
    """Also records which storage each reduced buffer lives in."""

    def __init__(self):
        super().__init__()
        self.storages = []

    def allreduce(self, tensor):
        self.storages.append(tensor.untyped_storage().data_ptr())
        return super().allreduce(tensor)


def test_allreduce_gradients_reuses_one_buffer_per_dtype_and_device() -> None:
    """Every step packs a dtype and device into the same buffer."""
    params = [torch.nn.Parameter(torch.zeros(n)) for n in (2, 4, 3)]
    manager = _StoragePtrManager()
    ft_manager = _ft_manager(group_size=2, replica_id=0, manager=manager)
    for _ in range(2):
        for i, param in enumerate(params):
            param.grad = torch.full(param.shape, float(i + 1))
        ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])
        for i, param in enumerate(params):
            torch.testing.assert_close(
                param.grad, torch.full(param.shape, 2.0 * (i + 1))
            )
    assert manager.buffers == [(torch.float32, 2 + 4 + 3 + 3)] * 2
    # One buffer for both steps.
    assert len(set(manager.storages)) == 1


def test_allreduce_gradients_stops_at_the_first_failed_allreduce() -> None:
    """After a failed all-reduce the step is voted out, and the collective may
    still use the buffer: the all-reduce of the next dtype is not posted, the
    gradients that weren't reduced stay as they are, and the buffer stays
    alive."""

    class _FailingManager(_StoragePtrManager):
        def errored(self):
            return RuntimeError("peer timed out") if self.buffers else None

    # fp32, then bf16: the bf16 all-reduce is not posted.
    params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(2)]
    params.append(torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)))
    for param in params:
        param.grad = torch.ones(4, dtype=param.dtype)
    manager = _FailingManager()
    ft_manager = _ft_manager(group_size=2, replica_id=0, manager=manager)
    ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])
    assert manager.buffers == [(torch.float32, 4 + 4 + 2)]
    for param in params:
        torch.testing.assert_close(param.grad, torch.ones(4, dtype=param.dtype))
    # The buffer the failed all-reduce got stays alive after the return, set
    # aside so that no step packs into it again.
    (failed,) = ft_manager._failed_grad_buffers
    assert manager.storages[0] == failed.untyped_storage().data_ptr()
    assert (torch.float32, torch.device("cpu")) not in ft_manager._grad_buffers


def test_allreduce_gradients_keeps_the_layout_when_a_gradient_is_none() -> None:
    """Rank r of every replica group must post the same buffers, whichever of
    its parameters got no gradient this step: a missing gradient contributes
    zeros to its place in the buffer, and stays None."""
    managers = []
    for missing in (set(), {1}, {0, 1, 2}):
        params = [torch.nn.Parameter(torch.zeros(n)) for n in (2, 3, 4)]
        for i, param in enumerate(params):
            if i not in missing:
                param.grad = torch.ones(param.shape)
        managers.append(_DoublingManager())
        _ft_manager(
            group_size=2, replica_id=0, manager=managers[-1]
        ).allreduce_gradients([torch.nn.ParameterList(params)])
        for i, param in enumerate(params):
            if i in missing:
                assert param.grad is None
            else:
                torch.testing.assert_close(param.grad, torch.full(param.shape, 2.0))
    for manager in managers:
        assert manager.buffers == [(torch.float32, 9 + 3)]


class _PeerBufferManager(_DoublingManager):
    """Stands in for torchft.Manager.allreduce of this group and one other
    whose buffer is given. A recovering group posts zeros, as torchft does,
    so it gets the other's buffer alone."""

    def __init__(self, peer_buffer, participating=True):
        super().__init__()
        self.peer_buffer = peer_buffer
        self.participating = participating

    def allreduce(self, tensor):
        self.buffers.append((tensor.dtype, tensor.numel()))
        if self.participating:
            tensor.add_(self.peer_buffer).div_(2)
        else:
            tensor.zero_().add_(self.peer_buffer)
        return SimpleNamespace(wait=lambda timeout=None: None)

    def is_participating(self):
        return self.participating


def test_allreduce_gradients_raises_when_another_group_has_one_of_two_missing_gradients() -> (
    None
):
    """Two parameters without a gradient here, of which the other group has
    one: the other would apply an update that this group skips."""
    params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(3)]
    params[2].grad = torch.ones(2)
    # The other group: gradients for params 0 and 2, flags 1, 0, 1.
    peer = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    ft_manager = _ft_manager(
        group_size=2, replica_id=0, manager=_PeerBufferManager(peer)
    )
    with pytest.raises(RuntimeError, match="replicas would drift"):
        ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])


def test_allreduce_gradients_raises_in_a_recovering_group_for_a_gradient_no_participant_has() -> (
    None
):
    """A recovering group posts zeros, flags too: a gradient here that the
    participants don't have would step this group only, with a zero gradient.
    When the participants have every gradient here, it takes their average."""
    params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
    for param in params:
        param.grad = torch.ones(2)
    # The participant: a gradient for param 1 only.
    peer = torch.tensor([0.0, 0.0, 3.0, 3.0, 0.0, 1.0])
    ft_manager = _ft_manager(
        group_size=2,
        replica_id=0,
        manager=_PeerBufferManager(peer, participating=False),
    )
    with pytest.raises(RuntimeError, match="recovering replica group"):
        ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])

    peer = torch.tensor([2.0, 2.0, 3.0, 3.0, 1.0, 1.0])
    ft_manager = _ft_manager(
        group_size=2,
        replica_id=0,
        manager=_PeerBufferManager(peer, participating=False),
    )
    ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])
    torch.testing.assert_close(params[0].grad, torch.full((2,), 2.0))
    torch.testing.assert_close(params[1].grad, torch.full((2,), 3.0))


def test_allreduce_gradients_waits_for_the_quorum_before_overwriting_a_kept_buffer() -> (
    None
):
    """A collective of an earlier step that timed out may still use the kept
    buffer until the quorum reconfigures the process group: the buffer is
    written only after wait_quorum, and an error the quorum sets stops it."""

    class _QuorumManager(_DoublingManager):
        def __init__(self):
            super().__init__()
            self.quorum_error = None
            self.buffer_at_quorum = None
            self.waited = False

        def wait_quorum(self):
            buffers = getattr(ft_manager, "_grad_buffers", {})
            buffer = buffers.get((torch.float32, torch.device("cpu")))
            self.buffer_at_quorum = None if buffer is None else buffer.clone()
            self.waited = True

        def errored(self):
            # The quorum sets its error while it is waited for.
            return self.quorum_error if self.waited else None

    param = torch.nn.Parameter(torch.zeros(2))
    manager = _QuorumManager()
    ft_manager = _ft_manager(group_size=2, replica_id=0, manager=manager)

    def step():
        manager.waited = False
        ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])

    param.grad = torch.ones(2)
    step()
    # The next step: the buffer still holds the last step's reduced values
    # when the quorum is waited for.
    param.grad = torch.full((2,), 5.0)
    step()
    torch.testing.assert_close(manager.buffer_at_quorum, torch.tensor([2.0, 2.0, 2.0]))
    torch.testing.assert_close(param.grad, torch.full((2,), 10.0))
    # The quorum fails: nothing is packed or posted.
    manager.quorum_error = RuntimeError("quorum failed")
    param.grad = torch.ones(2)
    step()
    assert len(manager.buffers) == 2
    torch.testing.assert_close(param.grad, torch.ones(2))


class _RecordingManager(_DoublingManager):
    """Records the values of each buffer before it reduces it, and can fail
    one call: then it keeps the tensor, as a failed collective that a peer
    still reads, and leaves it unreduced."""

    def __init__(self):
        super().__init__()
        self.posted = []
        self.fail_next = False
        self.error = None
        self.held = None

    def allreduce(self, tensor):
        self.posted.append(tensor.clone())
        if self.fail_next:
            self.fail_next = False
            self.error = RuntimeError("peer timed out")
            self.held = tensor
            return SimpleNamespace(wait=lambda timeout=None: None)
        return super().allreduce(tensor)

    def errored(self):
        return self.error


def test_allreduce_gradients_zeroes_a_missing_gradient_in_the_kept_buffer() -> None:
    """The kept buffer holds the last step's reduced values: a parameter
    without a gradient must post zeros, not those."""
    params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
    manager = _RecordingManager()
    ft_manager = _ft_manager(group_size=2, replica_id=0, manager=manager)
    for param in params:
        param.grad = torch.ones(2)
    ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])
    params[0].grad = None
    params[1].grad = torch.ones(2)
    ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])
    torch.testing.assert_close(
        manager.posted[1], torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    )
    assert params[0].grad is None


def test_allreduce_gradients_packs_the_step_after_a_failure_into_new_storage() -> (
    None
):
    """A failed all-reduce may still be read by a live peer after its error,
    across the next quorum on some process groups: the next step packs into
    new storage and leaves the failed buffer as it was, until the quorum
    after it."""
    param = torch.nn.Parameter(torch.zeros(1))
    manager = _RecordingManager()
    ft_manager = _ft_manager(group_size=2, replica_id=0, manager=manager)
    param.grad = torch.full((1,), 2.0)
    manager.fail_next = True
    ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])
    # The vote fails and the next quorum clears the error; the retry packs.
    manager.error = None
    param.grad = torch.full((1,), -9.0)
    ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])
    torch.testing.assert_close(manager.held, torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(param.grad, torch.full((1,), -18.0))
    # The retry's quorum released the failed buffer.
    assert "_failed_grad_buffers" not in ft_manager.__dict__


def test_allreduce_gradients_keeps_a_failed_buffer_through_a_quorum_with_an_error() -> (
    None
):
    """A quorum with an error may not have reconfigured the process group,
    so the failed buffer stays set aside, and nothing is packed."""
    param = torch.nn.Parameter(torch.zeros(1))
    manager = _RecordingManager()
    ft_manager = _ft_manager(group_size=2, replica_id=0, manager=manager)
    param.grad = torch.full((1,), 2.0)
    manager.fail_next = True
    ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])
    (failed,) = ft_manager._failed_grad_buffers
    # The next quorum fails too.
    param.grad = torch.full((1,), -9.0)
    ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])
    assert ft_manager._failed_grad_buffers == [failed]
    assert len(manager.posted) == 1
    torch.testing.assert_close(manager.held, torch.tensor([2.0, 1.0]))


class _ProcessGroupErrorManager(_DoublingManager):
    """Stands in for torchft.Manager whose process group failed a collective
    with no error at the wait, as torchft's ProcessGroupNCCL does when it
    aborts itself on its timeout: the Manager has no error, the group has."""

    def __init__(self, participating, native=False):
        super().__init__()
        self.participating = participating
        self.reported = None
        self.pg_error = None
        if native:
            # A c10d group: no errored(), each backend's get_error() instead.
            from torch._C._distributed_c10d import ErrorType

            backend = SimpleNamespace(
                get_error=lambda: (
                    ErrorType.SUCCESS if self.pg_error is None else ErrorType.TIMEOUT
                )
            )
            self._pg = SimpleNamespace(
                _device_types=[torch.device("cpu")], _get_backend=lambda d: backend
            )
        else:
            self._pg = SimpleNamespace(errored=lambda: self.pg_error)

    def allreduce(self, tensor):
        self.buffers.append((tensor.dtype, tensor.numel()))
        if not self.participating:
            tensor.zero_()
        self.pg_error = RuntimeError("aborted on timeout")
        return SimpleNamespace(wait=lambda timeout=None: None)

    def is_participating(self):
        return self.participating

    def errored(self):
        return self.reported

    def report_error(self, error):
        self.reported = error


@pytest.mark.parametrize("native", [False, True], ids=["torchft_pg", "native_pg"])
@pytest.mark.parametrize("participating", [True, False])
def test_allreduce_gradients_stops_at_a_process_group_error(
    participating, native
) -> None:
    """A wait that returns while only the process group has the error: the
    error goes to the Manager (the vote fails), no later all-reduce is posted,
    nothing is copied back, and a recovering group's zeroed flags don't
    raise. The retry packs into new storage and leaves the failed buffer,
    which a peer may still read, as it was."""
    params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(2)]
    for param in params:
        param.grad = torch.ones(4)
    manager = _ProcessGroupErrorManager(participating, native=native)
    ft_manager = _ft_manager(group_size=2, replica_id=0, manager=manager)
    posted = []
    allreduce = manager.allreduce

    def keep_posted(tensor):
        posted.append(tensor)
        return allreduce(tensor)

    def keep_posted_and_double(tensor):
        posted.append(tensor)
        return _DoublingManager.allreduce(manager, tensor)

    manager.allreduce = keep_posted
    ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])
    assert manager.buffers == [(torch.float32, 4 + 4 + 2)]
    assert manager.reported is not None
    for param in params:
        torch.testing.assert_close(param.grad, torch.ones(4))
    (failed,) = posted
    # The eight gradients and two flags, as packed, or zeroed in a
    # recovering group.
    failed_values = torch.ones(10) if participating else torch.zeros(10)
    torch.testing.assert_close(failed, failed_values)
    # The vote fails and the next quorum clears both errors; the retry
    # packs, and its all-reduce succeeds.
    manager.reported = None
    manager.pg_error = None
    manager.allreduce = keep_posted_and_double
    for param in params:
        param.grad = torch.full((4,), -9.0)
    ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])
    assert len(posted) == 2
    assert all(
        tensor.untyped_storage().data_ptr() != failed.untyped_storage().data_ptr()
        for tensor in posted[1:]
    )
    torch.testing.assert_close(failed, failed_values)
    for param in params:
        torch.testing.assert_close(param.grad, torch.full((4,), -18.0))
    assert "_failed_grad_buffers" not in ft_manager.__dict__


def test_allreduce_gradients_packs_nothing_with_an_error_already_set() -> None:
    """With an error at entry (the quorum's, say) the step is voted out and
    Manager.allreduce would send nothing: nothing is packed or posted, and
    the gradients stay as they are."""

    class _ErroredManager(_DoublingManager):
        def errored(self):
            return RuntimeError("quorum failed")

    for manager in (_ErroredManager(), _ProcessGroupErrorManager(True)):
        # The second has the error on its process group only.
        manager.pg_error = RuntimeError("aborted on timeout")
        param = torch.nn.Parameter(torch.zeros(2))
        param.grad = torch.ones(2)
        ft_manager = _ft_manager(group_size=2, replica_id=0, manager=manager)
        ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])
        assert manager.buffers == []
        assert getattr(ft_manager, "_grad_buffers", {}) == {}
        torch.testing.assert_close(param.grad, torch.ones(2))


def test_torchft_manager_waits_with_the_configured_timeout(
    monkeypatch,
) -> None:
    """A TorchFTManager built from its Config waits for each all-reduce with
    process_group_timeout_ms, not the stand-in timeout of the other tests."""
    torchft = pytest.importorskip("torchft")
    manager = _DoublingManager()
    monkeypatch.setattr(torchft, "Manager", lambda **kwargs: manager)
    monkeypatch.setattr(
        torchft.process_group,
        "ManagedProcessGroup",
        lambda _manager: SimpleNamespace(register=lambda name: None),
    )
    ft_manager = manager_module.TorchFTManager(
        manager_module.TorchFTManager.Config(
            enable=True, group_size=2, process_group_timeout_ms=1234
        )
    )
    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.ones(2)
    ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])
    assert manager.wait_timeouts == [timedelta(milliseconds=1234)]
    torch.testing.assert_close(param.grad, torch.full((2,), 2.0))


def test_allreduce_gradients_raises_for_a_gradient_only_another_group_has() -> None:
    """A group without a gradient that another group has would skip the update
    that the other applies, and the replicas would drift."""
    params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
    params[0].grad = torch.ones(2)
    ft_manager = _ft_manager(
        group_size=2, replica_id=0, manager=_PeerWithEveryGradientManager()
    )
    with pytest.raises(RuntimeError, match="replicas would drift"):
        ft_manager.allreduce_gradients([torch.nn.ParameterList(params)])


@pytest.mark.parametrize(
    "grad", [torch.ones(3), torch.ones(2, dtype=torch.float64)], ids=["shape", "dtype"]
)
def test_allreduce_gradients_raises_for_a_gradient_unlike_its_parameter(grad) -> None:
    """Rank r of every group must post the same layout: a gradient shard
    whose shape or dtype differs from its parameter's raises."""
    # torch refuses such a .grad on a real Parameter; a DTensor's local shard
    # is not checked that way, so stand in with a parameter-like object.
    weight = torch.zeros(2)
    param = SimpleNamespace(
        requires_grad=True,
        grad=grad,
        shape=weight.shape,
        dtype=weight.dtype,
        device=weight.device,
        nbytes=weight.nbytes,
    )
    model_part = SimpleNamespace(parameters=lambda: [param])
    with pytest.raises(ValueError, match="must match its parameter"):
        _ft_manager(
            group_size=2, replica_id=0, manager=_DoublingManager()
        ).allreduce_gradients([model_part])


def test_allreduce_gradients_skips_the_gradient_check_after_an_error() -> None:
    """After a reduction error the buffers may hold anything, and the vote
    fails: a missing gradient then raises nothing."""

    class _ErroredPeerManager(_PeerWithEveryGradientManager):
        def errored(self):
            return RuntimeError("peer failed")

    params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
    params[0].grad = torch.ones(2)
    _ft_manager(
        group_size=2, replica_id=0, manager=_ErroredPeerManager()
    ).allreduce_gradients([torch.nn.ParameterList(params)])
    assert params[1].grad is None


@pytest.mark.parametrize("enabled, use_async_quorum", [(False, True), (True, False)])
def test_allreduce_gradients_needs_a_per_step_quorum(enabled, use_async_quorum) -> None:
    """Without TorchFT, and in semi-sync training, whose outer step syncs the
    replica groups, the gradients stay as they are."""
    manager = _DoublingManager()
    ft_manager = _ft_manager(
        group_size=2, replica_id=0, manager=manager, use_async_quorum=use_async_quorum
    )
    if not enabled:
        ft_manager._manager = None
    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.ones(2)
    ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])
    assert manager.buffers == []
    torch.testing.assert_close(param.grad, torch.ones(2))


@contextlib.contextmanager
def _two_replica_groups(torchft, monkeypatch, timeout):
    """Two replica groups of one rank, each with a real TorchFT Manager on a
    native gloo process group with this timeout, and a Lighthouse, all on
    127.0.0.1. Yields the TorchFTManagers."""
    from torchft._torchft import LighthouseServer

    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    loopback = "127.0.0.1"
    native_store = loopback_store()
    native_store_port = native_store.port
    lighthouse = LighthouseServer(bind="127.0.0.1:0", min_replicas=2)
    lighthouse_port = lighthouse.address().rsplit(":", 1)[1]
    managers, pgs, ft_managers = [], [], []
    try:
        for replica_id in range(2):
            pg = manager_module.NativeProcessGroup(
                # gloo, not the accelerator's default backend: the tensors are on
                # the CPU.
                manager_module.NativeProcessGroup.Config(
                    backend="gloo", store_host="127.0.0.1", store_port=native_store_port
                ),
                replica_id=replica_id,
                group_size=2,
                timeout=timeout,
            ).pg
            pgs.append(pg)
            store = loopback_store()
            manager = torchft.Manager(
                pg=pg,
                min_replica_size=2,
                # The step-0 sync sends the state of one group to the other.
                load_state_dict=lambda state: None,
                state_dict=lambda: {},
                replica_id=str(replica_id),
                store_addr="127.0.0.1",
                store_port=store.port,
                rank=0,
                world_size=1,
                lighthouse_addr=f"http://{loopback}:{lighthouse_port}",
                hostname="127.0.0.1",
                use_async_quorum=True,
                timeout=timedelta(seconds=30),
            )
            managers.append(manager)
            ft_managers.append(
                _ft_manager(
                    group_size=2,
                    replica_id=replica_id,
                    manager=manager,
                    process_group_timeout=timeout,
                )
            )
        yield ft_managers
    finally:
        for manager in managers:
            manager.shutdown(wait=False)
        for pg in pgs:
            pg.shutdown()
        lighthouse.shutdown()
        del native_store


def _run_steps(ft_managers, grads_per_group):
    """Run one step on each group in parallel: quorum, allreduce_gradients and
    the commit vote. Returns each group's (committed, gradient)."""
    quorums = threading.Barrier(len(ft_managers))

    def step(ft_manager, grad):
        param = torch.nn.Parameter(torch.zeros(3))
        param.grad = grad.clone()
        ft_manager.manager.start_quorum()
        quorums.wait(timeout=60)
        ft_manager.allreduce_gradients([torch.nn.ParameterList([param])])
        return ft_manager.manager.should_commit(), param.grad

    with ThreadPoolExecutor(len(ft_managers)) as pool:
        futures = [pool.submit(step, *a) for a in zip(ft_managers, grads_per_group)]
        return [future.result(timeout=120) for future in futures]


@needs_reconfigure
def test_two_replica_groups_average_their_gradients(
    torchft_on_loopback, monkeypatch
) -> None:
    """Different gradients average over the participating groups, and both
    groups commit the step."""
    grads = [torch.full((3,), 1.0), torch.full((3,), 3.0)]
    with _two_replica_groups(
        torchft_on_loopback, monkeypatch, timedelta(seconds=30)
    ) as ft_managers:
        # At step 0, one group takes the state of the other (TorchFT's
        # init_sync) and does not participate: it contributes zeros, and both
        # groups get the same gradients.
        results = _run_steps(ft_managers, grads)
        assert [committed for committed, _ in results] == [True, True]
        torch.testing.assert_close(results[0][1], results[1][1])
        # Then both participate, and the gradients average.
        results = _run_steps(ft_managers, grads)
        assert [committed for committed, _ in results] == [True, True]
        for _, grad in results:
            torch.testing.assert_close(grad, torch.full((3,), 2.0))
        assert [m.manager.num_participants() for m in ft_managers] == [2, 2]


@needs_reconfigure
def test_a_group_whose_peer_never_reduces_votes_the_step_out(
    torchft_on_loopback, monkeypatch
) -> None:
    """Replica group 1 joins the quorum of a step but never posts its
    all-reduce, as a group that dies in the step. Group 0's allreduce_gradients
    returns after about the process group timeout, without raising, and the
    step is voted out."""
    timeout = timedelta(seconds=3)
    grads = [torch.full((3,), 1.0), torch.full((3,), 3.0)]
    with _two_replica_groups(torchft_on_loopback, monkeypatch, timeout) as ft_managers:
        # Steps 0 and 1 commit, so both groups participate in step 2.
        for _ in range(2):
            results = _run_steps(ft_managers, grads)
            assert [committed for committed, _ in results] == [True, True]
        survivor, silent = ft_managers
        quorums = threading.Barrier(2)

        def silent_step():
            silent.manager.start_quorum()
            quorums.wait(timeout=60)
            silent.manager.wait_quorum()

        with ThreadPoolExecutor(1) as pool:
            silent_future = pool.submit(silent_step)
            param = torch.nn.Parameter(torch.zeros(3))
            param.grad = grads[0].clone()
            survivor.manager.start_quorum()
            quorums.wait(timeout=60)
            start = time.monotonic()
            survivor.allreduce_gradients([torch.nn.ParameterList([param])])
            elapsed = time.monotonic() - start
            silent_future.result(timeout=60)
        assert survivor.manager.errored() is not None
        assert not survivor.manager.should_commit()
        assert elapsed < timeout.total_seconds() + 10, elapsed
