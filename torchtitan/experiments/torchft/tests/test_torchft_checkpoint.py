# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import functools
import io
import os
import shutil
import tempfile
import time
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dist_checkpoint
import torch.nn as nn
from torch.distributed._composable.fsdp.fully_shard import FSDPModule
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    parallelize_module,
    RowwiseParallel,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torch.utils.data import DataLoader

from torchtitan.components.checkpointer import CheckpointManager, DATALOADER

from torchtitan.components.optim import AdamW, EMA, LRSchedulersContainer
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.experiments.torchft.manager import TorchFTManager
from torchtitan.experiments.torchft.optimizer import TorchFTOptimizersContainer


class FakeOptimizersContainer:
    def __init__(self):
        self._fake_param = torch.tensor([1.0], dtype=torch.float32)

    def state_dict(self):
        return {"fake_param": self._fake_param}

    def load_state_dict(self, sd: dict):
        if "fake_param" in sd:
            self._fake_param = sd["fake_param"]

    def init_cache_state_dict(self):
        pass


class FakeLRSchedulersContainer:
    def state_dict(self):
        return {}

    def load_state_dict(self, sd: dict):
        pass


class FakeDataLoader(DataLoader):
    def __init__(self):
        super().__init__(dataset=[], batch_size=1)

    def state_dict(self):
        return {}

    def load_state_dict(self, sd: dict):
        pass


class DummyFuture:
    def __new__(cls):
        # Return a Mock that mimics Future instead of an instance of this class
        # That allows isinstance(DummyFuture, Future) to pass
        instance = mock.Mock(spec=Future)
        instance.result = mock.Mock()

        return instance


def fake_async_save(*args, **kwargs):
    return DummyFuture()


class DummyFTManager:
    """Mimics TorchFTManager for testing without requiring torchft."""

    def __init__(self, enabled=True, replica_id=0, participating_rank=0):
        self._enabled = enabled
        self.replica_id = replica_id
        if enabled:
            self.manager = mock.MagicMock()
            self.manager.participating_rank.return_value = participating_rank
        else:
            self.manager = None

    @property
    def enabled(self):
        return self._enabled


class TestFTCheckpointManager(unittest.TestCase):
    def setUp(self):
        self.base_temp_dir = tempfile.mkdtemp()
        self.test_folder = os.path.join(self.base_temp_dir, self._testMethodName)
        os.makedirs(self.test_folder, exist_ok=True)
        self.model_parts = [nn.Linear(2, 2)]
        self.optimizers = FakeOptimizersContainer()
        self.lr_schedulers = FakeLRSchedulersContainer()
        self.ema = None
        self.data_loader = FakeDataLoader()
        self.states = {
            "trainer": torch.tensor([1.2347]),
            DATALOADER: self.data_loader,
        }
        self.ft_manager = DummyFTManager(enabled=True, participating_rank=0)
        self.patcher_group = mock.patch(
            "torch.distributed.new_group", return_value="pg"
        )
        self.patcher_group.start()
        # Patch process group destruction
        self.patcher_destroy = mock.patch("torch.distributed.destroy_process_group")
        self.patcher_destroy.start()

    def tearDown(self):
        self.patcher_group.stop()
        self.patcher_destroy.stop()
        shutil.rmtree(self.base_temp_dir)
        time.sleep(0.1)

    @mock.patch("torch.cuda.Stream")
    @mock.patch.object(
        dist_checkpoint,
        "async_save",
        side_effect=fake_async_save,
    )
    def test_torchft_async_save_calls_maybe_wait_for_saving(
        self,
        mock_async_save,
        mock_cuda_stream,
    ):
        """
        Test that with FT enabled, AsyncMode.ASYNC via FT triggers correct waits.
        """
        config = TorchFTCheckpointManager.Config(
            async_mode="async",
            folder=self.test_folder,
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
            export_dtype="float32",
            exclude_from_loading=[],
            initial_load_path=None,
            initial_load_model_only=False,
            enable_ft_dataloader_checkpoints=True,
        )
        manager = TorchFTCheckpointManager(
            config,
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            sd_adapter=None,
            base_folder=self.test_folder,
            ft_manager=self.ft_manager,
        )

        # Initially no future
        self.assertIsNone(manager.save_future)
        manager.save(curr_step=5, last_step=False)
        self.assertIsNotNone(manager.save_future)

        manager.save_future.result.assert_not_called()
        prev_future = manager.save_future
        manager.save(curr_step=6, last_step=False)
        prev_future.result.assert_called_once()
        self.assertIsNotNone(manager.save_future)
        manager.save_future.result.assert_not_called()

        manager.close()

    def _manager(
        self,
        participating_rank: int,
        *,
        cursor_enabled: bool = True,
        exclude_from_loading: list[str] | None = None,
    ) -> TorchFTCheckpointManager:
        config = TorchFTCheckpointManager.Config(
            async_mode="disabled",
            folder=self.test_folder,
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
            export_dtype="float32",
            exclude_from_loading=exclude_from_loading or [],
            initial_load_path=None,
            initial_load_model_only=False,
            enable_ft_dataloader_checkpoints=cursor_enabled,
        )
        return TorchFTCheckpointManager(
            config,
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            sd_adapter=None,
            base_folder=self.test_folder,
            ft_manager=DummyFTManager(
                enabled=True, participating_rank=participating_rank
            ),
        )

    @mock.patch("torch.cuda.Stream")
    @mock.patch.object(dist_checkpoint, "async_save", side_effect=fake_async_save)
    def test_save_returns_whether_the_full_checkpoint_was_written(
        self,
        mock_async_save,
        mock_cuda_stream,
    ):
        # BaseCheckpointManager.save returns _save's result, so this override has
        # to report a bool. The per-replica dataloader checkpoint is a side
        # channel and does not count as writing the checkpoint.
        with mock.patch.object(dist_checkpoint, "save"):
            participating = self._manager(participating_rank=0)
            self.assertIs(True, participating.save(curr_step=5))
            participating.close()

            bystander = self._manager(participating_rank=1)
            self.assertIs(False, bystander.save(curr_step=5))
            bystander.close()

    def test_non_owner_skips_save_and_purge_when_cursor_disabled(self):
        manager = self._manager(participating_rank=1, cursor_enabled=False)
        self.addCleanup(manager.close)
        # Enable retention so the base purge conditions allow this rank to purge.
        manager.keep_latest_k = 2

        with (
            mock.patch("torch.distributed.get_rank", return_value=0),
            mock.patch.object(dist_checkpoint, "save") as full_save,
        ):
            saved = manager.save(curr_step=1)
            should_purge = manager._should_purge()

        self.assertIs(saved, False)
        full_save.assert_not_called()
        self.assertIs(should_purge, False)

    def test_load_restores_ft_checkpoint_after_main_checkpoint(self):
        manager = self._manager(participating_rank=0)
        main_checkpoint_id = manager._create_checkpoint_id(5)
        os.makedirs(main_checkpoint_id)
        open(os.path.join(main_checkpoint_id, ".metadata"), "w").close()
        ft_folder = manager._ft_folder()
        for step in (5, 6):
            checkpoint_id = manager._create_checkpoint_id(step, folder=ft_folder)
            os.makedirs(checkpoint_id)
            open(os.path.join(checkpoint_id, ".metadata"), "w").close()
        calls = []
        ft_grad_enabled = []
        loaded_checkpoint_ids = []

        def load_checkpoint(_states, checkpoint_id, **_kwargs):
            calls.append("ft" if checkpoint_id.startswith(ft_folder) else "main")
            loaded_checkpoint_ids.append(checkpoint_id)
            if checkpoint_id.startswith(ft_folder):
                ft_grad_enabled.append(torch.is_grad_enabled())

        with mock.patch.object(
            CheckpointManager,
            "_load_checkpoint",
            side_effect=load_checkpoint,
        ):
            self.assertTrue(manager.load())

        self.assertEqual(["main", "ft"], calls)
        self.assertEqual(
            loaded_checkpoint_ids,
            [main_checkpoint_id, manager._create_checkpoint_id(5, folder=ft_folder)],
        )
        self.assertEqual([False], ft_grad_enabled)
        manager.close()

    def test_load_skips_ft_checkpoint_when_dataloader_is_excluded(self):
        manager = self._manager(
            participating_rank=0, exclude_from_loading=["dataloader"]
        )
        main_checkpoint_id = manager._create_checkpoint_id(5)
        os.makedirs(main_checkpoint_id)
        open(os.path.join(main_checkpoint_id, ".metadata"), "w").close()
        ft_checkpoint_id = manager._create_checkpoint_id(5, folder=manager._ft_folder())
        os.makedirs(ft_checkpoint_id)
        open(os.path.join(ft_checkpoint_id, ".metadata"), "w").close()
        loads = []

        def load_checkpoint(states, checkpoint_id, **_kwargs):
            loads.append((checkpoint_id, set(states)))

        with mock.patch.object(
            CheckpointManager,
            "_load_checkpoint",
            side_effect=load_checkpoint,
        ):
            self.assertTrue(manager.load())

        self.assertEqual(len(loads), 1)
        self.assertEqual(loads[0][0], main_checkpoint_id)
        self.assertNotIn("dataloader", loads[0][1])
        manager.close()

    def _build_replica(self, replica_id, *, with_ema=False):
        model = nn.Linear(1, 1, bias=False)
        ft_manager = DummyFTManager(replica_id=replica_id)
        ft_manager.use_async_quorum = True
        ft_manager.manager.should_commit.return_value = True
        optimizers = TorchFTOptimizersContainer(
            TorchFTOptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=0.08,
                        weight_decay=0.0,
                        fused=False,
                    )
                ],
            ),
            model_parts=[model],
        )
        optimizers.configure_fault_tolerance(ft_manager)
        schedulers = LRSchedulersContainer.Config(warmup_steps=0).build(
            optimizers=optimizers, training_steps=8
        )
        ema = (
            EMA.Config(half_life_fractions=[0.05]).build(model_parts=[model])
            if with_ema
            else self.ema
        )
        checkpoint = TorchFTCheckpointManager(
            TorchFTCheckpointManager.Config(
                folder=os.path.join(self.test_folder, str(replica_id)),
                keep_latest_k=0,
                initial_load_model_only=False,
                enable_ft_dataloader_checkpoints=False,
            ),
            model_parts=[model],
            optimizers=optimizers,
            lr_schedulers=schedulers,
            ema=ema,
            extra_states={},
            sd_adapter=None,
            ft_manager=ft_manager,
        )
        self.addCleanup(checkpoint.close)
        (
            load_state_dict,
            state_dict,
        ) = ft_manager.manager.set_state_dict_fns.call_args.args
        return SimpleNamespace(
            model=model,
            optimizer=optimizers,
            scheduler=schedulers,
            ema=ema,
            state_dict=state_dict,
            load_state_dict=load_state_dict,
        )

    def test_optimizer_cache_metadata_changes_only_after_explicit_refresh(self):
        replica = self._build_replica(replica_id=0)
        cached_state = replica.optimizer.state_dict()
        cached_tensors = {
            key: cached_state[key]
            for key in (
                "state.weight.step",
                "state.weight.exp_avg",
                "state.weight.exp_avg_sq",
            )
        }

        param_group = replica.optimizer.optimizers[0].param_groups[0]
        param_group["lr"] = 0.04
        param_group["weight_decay"] = 0.1
        exported_state = replica.optimizer.state_dict()

        self.assertIs(exported_state, cached_state)
        self.assertEqual(exported_state["param_groups.weight.lr"], 0.08)
        self.assertEqual(exported_state["param_groups.weight.weight_decay"], 0.0)

        replica.optimizer._refresh_cached_state_dict()

        self.assertIs(replica.optimizer.state_dict(), cached_state)
        self.assertEqual(cached_state["param_groups.weight.lr"], 0.04)
        self.assertEqual(cached_state["param_groups.weight.weight_decay"], 0.1)
        for key, tensor in cached_tensors.items():
            with self.subTest(state_key=key):
                self.assertIs(cached_state[key], tensor)

    def test_live_sync_includes_ema_when_configured(self):
        """Regression test: the state_dict()/load_state_dict() closures used
        for TorchFT's live replica-to-replica quorum-recovery sync must
        include EMA when it's configured -- previously the hardcoded key
        whitelist silently excluded it, so a recovering replica never got a
        healthy replica's EMA state."""
        replica = self._build_replica(replica_id=0, with_ema=True)
        self.assertIsNotNone(replica.ema)
        exported = replica.state_dict()
        self.assertIn("ema", exported)
        # A dict-to-dict assertEqual here passes on CPython's identity
        # shortcut (state_dict() hands back the same tensor objects) and would
        # otherwise raise "Boolean value of Tensor is ambiguous". Compare the
        # keys, then the tensors elementwise.
        expected = replica.ema.state_dict()
        self.assertEqual(sorted(exported["ema"]), sorted(expected))
        for key, value in expected.items():
            torch.testing.assert_close(exported["ema"][key], value, rtol=0, atol=0)

    def test_joining_replica_restores_healthy_replica_learning_rate(self):
        healthy = self._build_replica(replica_id=0)
        joining = self._build_replica(replica_id=1)
        # Advance beyond the LR captured by a newly initialized optimizer cache.
        healthy.model.weight.grad = torch.ones_like(healthy.model.weight)
        for _ in range(3):
            healthy.optimizer.step()
            healthy.scheduler.step()
        healthy_lr = healthy.optimizer.optimizers[0].param_groups[0]["lr"]
        self.assertNotEqual(
            joining.optimizer.optimizers[0].param_groups[0]["lr"], healthy_lr
        )

        # Use the registered recovery callback and an independent transfer payload.
        payload = copy.deepcopy(healthy.state_dict())
        self.assertEqual(payload["optimizer"]["param_groups.weight.lr"], healthy_lr)
        joining.load_state_dict(payload)

        self.assertEqual(
            joining.optimizer.optimizers[0].param_groups[0]["lr"], healthy_lr
        )

    def test_first_rejoined_update_matches_healthy_replica(self):
        healthy = self._build_replica(replica_id=0)
        joining = self._build_replica(replica_id=1)
        healthy.model.weight.grad = torch.ones_like(healthy.model.weight)
        for _ in range(3):
            healthy.optimizer.step()
            healthy.scheduler.step()

        joining.load_state_dict(copy.deepcopy(healthy.state_dict()))
        joining.model.weight.grad = torch.ones_like(joining.model.weight)
        healthy.optimizer.step()
        joining.optimizer.step()

        torch.testing.assert_close(
            joining.model.weight, healthy.model.weight, rtol=0, atol=0
        )

    def test_live_sync_does_not_run_module_state_dict_hooks(self):
        """The quorum thread exports state mid-forward; FSDP2's state_dict
        pre-hook would swap unsharded params under the running forward."""
        replica = self._build_replica(replica_id=0)
        hook_calls = []
        replica.model.register_state_dict_pre_hook(
            lambda *args, **kwargs: hook_calls.append(args)
        )
        exported = replica.state_dict()
        self.assertEqual(hook_calls, [])
        self.assertEqual(
            exported["model"]["weight"].data_ptr(), replica.model.weight.data_ptr()
        )

    def _build_checkpoint(self, model, ft_manager):
        optimizers = TorchFTOptimizersContainer(
            TorchFTOptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=0.08, fused=False)],
            ),
            model_parts=[model],
        )
        checkpoint = TorchFTCheckpointManager(
            TorchFTCheckpointManager.Config(
                folder=self.test_folder,
                keep_latest_k=0,
                enable_ft_dataloader_checkpoints=False,
            ),
            model_parts=[model],
            optimizers=optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=None,
            extra_states={},
            sd_adapter=None,
            ft_manager=ft_manager,
        )
        self.addCleanup(checkpoint.close)
        return checkpoint

    def test_recovery_rejects_model_state_the_cache_cannot_track(self):
        # The recovery state is the model state dict cached at construction;
        # these entries are copies made then, so a peer would heal with stale
        # values.
        def split_weight(module, state_dict, prefix, local_metadata):
            weight = state_dict.pop(f"{prefix}weight")
            state_dict[f"{prefix}w0"] = weight[:, 0].contiguous()
            state_dict[f"{prefix}w1"] = weight[:, 1].contiguous()

        class WithExtraState(nn.Linear):
            def get_extra_state(self):
                return {"calls": 1}

            def set_extra_state(self, state):
                pass

        hooked = nn.Linear(2, 2, bias=False)
        hooked.register_state_dict_post_hook(split_weight)
        for model, keys in (
            (hooked, r"\['w0', 'w1'\]"),
            (WithExtraState(2, 2), r"\['_extra_state'\]"),
        ):
            with self.subTest(keys=keys):
                with self.assertRaisesRegex(
                    ValueError, rf"These entries do not: {keys}.*state_dict hook"
                ):
                    self._build_checkpoint(model, DummyFTManager())

    def test_recovery_accepts_model_state_that_shares_parameter_storage(self):
        # A hook entry that views a parameter tracks training, like the
        # parameters and persistent buffers themselves.
        def rename_weight(module, state_dict, prefix, local_metadata):
            weight = state_dict.pop(f"{prefix}weight")
            state_dict[f"{prefix}w0"] = weight[0]
            state_dict[f"{prefix}w1"] = weight[1]

        model = nn.Linear(2, 2)
        model.register_buffer("scale", torch.ones(2))
        model.register_state_dict_post_hook(rename_weight)
        self._build_checkpoint(model, DummyFTManager())

    def test_checkpoint_without_torchft_accepts_state_dict_hooks(self):
        # Only TorchFT recovery serves the cache without a refresh; checkpoint
        # saves call ModelWrapper.state_dict(), which refreshes hook entries.
        def split_weight(module, state_dict, prefix, local_metadata):
            weight = state_dict.pop(f"{prefix}weight")
            state_dict[f"{prefix}w0"] = weight[:, 0].contiguous()

        model = nn.Linear(2, 2, bias=False)
        model.register_state_dict_post_hook(split_weight)
        self._build_checkpoint(model, DummyFTManager(enabled=False))


class _FusedQKVModel(nn.Module):
    """A fused QKV projection, its output projection and a persistent buffer."""

    def __init__(self):
        super().__init__()
        self.tok_embeddings = nn.Embedding(16, 8)
        self.wqkv = nn.Linear(8, 24, bias=False)
        self.wo = nn.Linear(24, 8, bias=False)
        # Seed-dependent, so a recovery that dropped it would leave the joining
        # replica's own values and fail the round trip.
        self.register_buffer("scale", torch.rand(8))

    def forward(self, tokens):
        return self.wo(self.wqkv(self.tok_embeddings(tokens))) * self.scale


def _removes_checkpoint_folders(test):
    """Remove the checkpoint folders that ``_build_replica`` creates.

    The ranks of a ``DTensorTestBase`` test call the test method directly, so
    ``addCleanup`` callbacks don't run there.
    """

    @functools.wraps(test)
    def wrapper(self):
        self._checkpoint_folders = []
        try:
            return test(self)
        finally:
            for folder in self._checkpoint_folders:
                shutil.rmtree(folder, ignore_errors=True)

    return wrapper


class TestFTRecoveryStateWithFSDPAndTP(DTensorTestBase):
    """The recovery state_dict on a 2 x 2 (dp_shard x tp) mesh."""

    @property
    def world_size(self):
        return 4

    def _build_replica(self, seed):
        mesh = init_device_mesh(
            self.device_type, (2, 2), mesh_dim_names=("dp_shard", "tp")
        )
        torch.manual_seed(seed)
        model = _FusedQKVModel()
        parallelize_module(
            model,
            mesh["tp"],
            {"wqkv": ColwiseParallel(), "wo": RowwiseParallel()},
        )
        fully_shard(model, mesh=mesh["dp_shard"])
        ft_manager = DummyFTManager()
        ft_manager.use_async_quorum = True
        ft_manager.manager.should_commit.return_value = True
        optimizers = TorchFTOptimizersContainer(
            TorchFTOptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=0.08, fused=False)],
            ),
            model_parts=[model],
        )
        optimizers.configure_fault_tolerance(ft_manager)
        schedulers = LRSchedulersContainer.Config(warmup_steps=2).build(
            optimizers=optimizers, training_steps=8
        )
        folder = tempfile.mkdtemp()
        self._checkpoint_folders.append(folder)
        checkpoint = TorchFTCheckpointManager(
            TorchFTCheckpointManager.Config(
                folder=folder,
                keep_latest_k=0,
                enable_ft_dataloader_checkpoints=False,
            ),
            model_parts=[model],
            optimizers=optimizers,
            lr_schedulers=schedulers,
            ema=None,
            extra_states={},
            sd_adapter=None,
            ft_manager=ft_manager,
        )
        self.addCleanup(checkpoint.close)
        (
            load_state_dict,
            state_dict,
        ) = ft_manager.manager.set_state_dict_fns.call_args.args
        return SimpleNamespace(
            model=model,
            optimizers=optimizers,
            schedulers=schedulers,
            state_dict=state_dict,
            load_state_dict=load_state_dict,
        )

    @with_comms
    @_removes_checkpoint_folders
    def test_recovery_state_leaves_unsharded_parameters_in_place(self):
        # TorchFT reads the state on its quorum thread, while a forward or
        # backward on the training thread holds FSDP's unsharded parameters.
        replica = self._build_replica(seed=0)
        model = replica.model
        sharded_shape = model.wqkv.weight.to_local().shape
        model.unshard()
        unsharded_weight = model.wqkv.weight

        state = replica.state_dict()

        # Not assertIs: its message would print a parameter whose storage FSDP
        # freed when it resharded.
        self.assertTrue(
            model.wqkv.weight is unsharded_weight,
            "the recovery state resharded a parameter in use",
        )
        self.assertEqual(state["model"]["wqkv.weight"].to_local().shape, sharded_shape)
        model.reshard()

    @with_comms
    @_removes_checkpoint_folders
    def test_recovery_restores_the_healthy_replica_shards_and_learning_rate(self):
        healthy = self._build_replica(seed=0)
        joining = self._build_replica(seed=1)
        tokens = torch.arange(8, device=self.device_type).reshape(2, 4)
        for _ in range(3):
            healthy.model(tokens).sum().backward()
            healthy.optimizers.step()
            healthy.schedulers.step()
            healthy.optimizers.zero_grad()

        # The HTTP transport pickles the state.
        buffer = io.BytesIO()
        torch.save(healthy.state_dict(), buffer)
        buffer.seek(0)
        joining.load_state_dict(torch.load(buffer, weights_only=False))

        healthy_state = healthy.model.state_dict()
        joining_state = joining.model.state_dict()
        self.assertEqual(healthy_state.keys(), joining_state.keys())
        for key, value in healthy_state.items():
            torch.testing.assert_close(
                joining_state[key].to_local()
                if isinstance(value, DTensor)
                else joining_state[key],
                value.to_local() if isinstance(value, DTensor) else value,
                rtol=0,
                atol=0,
            )
        self.assertEqual(
            joining.optimizers.optimizers[0].param_groups[0]["lr"],
            healthy.optimizers.optimizers[0].param_groups[0]["lr"],
        )
        healthy_exp_avg = healthy.optimizers.optimizers[0].state[
            healthy.model.wqkv.weight
        ]["exp_avg"]
        joining_exp_avg = joining.optimizers.optimizers[0].state[
            joining.model.wqkv.weight
        ]["exp_avg"]
        torch.testing.assert_close(
            joining_exp_avg.to_local(), healthy_exp_avg.to_local(), rtol=0, atol=0
        )


class _FSDPModuleWithParamGroups(FSDPModule, nn.Module):
    """Use the real FSDP hook setter with only its parameter-group state."""

    def __new__(cls, *args, **kwargs):
        # FSDPModule.__new__ normally reconstructs the original unwrapped class.
        return object.__new__(cls)

    def __init__(self, param_groups):
        super().__init__()
        self.fsdp_state = SimpleNamespace(_fsdp_param_groups=param_groups)

    def _get_fsdp_state(self):
        return self.fsdp_state


class TestFTManager(unittest.TestCase):
    def test_multi_group_fsdp_installs_cross_replica_hook_on_every_group(self):
        dense_group = SimpleNamespace(_all_reduce_hook=None)
        expert_group = SimpleNamespace(_all_reduce_hook=None)
        model = nn.Sequential(_FSDPModuleWithParamGroups([dense_group, expert_group]))
        ft_manager = TorchFTManager(TorchFTManager.Config(enable=False))
        ft_manager._manager = mock.sentinel.manager
        ft_manager.use_async_quorum = True
        ft_manager.replicate_pg = mock.sentinel.replicate_pg
        dense_gradient = torch.tensor([1.0, 2.0])
        expert_gradient = torch.tensor([3.0, 4.0])

        ft_manager.maybe_set_all_reduce_hook([model])

        self.assertIsNotNone(dense_group._all_reduce_hook)
        self.assertIsNotNone(expert_group._all_reduce_hook)
        with mock.patch.object(dist, "all_reduce") as all_reduce:
            dense_group._all_reduce_hook(dense_gradient)
            expert_group._all_reduce_hook(expert_gradient)

        self.assertEqual(
            all_reduce.call_args_list,
            [
                mock.call(
                    dense_gradient,
                    group=mock.sentinel.replicate_pg,
                    op=dist.ReduceOp.AVG,
                ),
                mock.call(
                    expert_gradient,
                    group=mock.sentinel.replicate_pg,
                    op=dist.ReduceOp.AVG,
                ),
            ],
        )


if __name__ == "__main__":
    unittest.main()
