# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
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


class _TrainState:
    def __init__(self, step):
        self.step = step

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, sd: dict):
        self.step = sd["step"]


class _Manager(mock.MagicMock):
    """TorchFT's Manager with its checkpointed state. DCP saves an object's
    state_dict() only if its class defines state_dict and load_state_dict."""

    step = 0
    batches_committed = 0

    def state_dict(self):
        return {"step": self.step, "batches_committed": self.batches_committed}

    def load_state_dict(self, state_dict):
        self.step = state_dict["step"]
        self.batches_committed = state_dict["batches_committed"]


class DummyFTManager:
    """Mimics TorchFTManager for testing without requiring torchft."""

    def __init__(self, enabled=True, replica_id=0, participating_rank=0):
        self._enabled = enabled
        self.replica_id = replica_id
        self.use_async_quorum = True
        if enabled:
            self.manager = _Manager()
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
        self.optimizers = TorchFTOptimizersContainer(
            TorchFTOptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=0.08, fused=False)],
            ),
            model_parts=self.model_parts,
        )
        self.lr_schedulers = FakeLRSchedulersContainer()
        self.ema = None
        self.data_loader = FakeDataLoader()
        self.states = {
            "trainer": torch.tensor([1.2347]),
            DATALOADER: self.data_loader,
        }
        self.ft_manager = DummyFTManager(enabled=True, participating_rank=0)
        self.optimizers.configure_fault_tolerance(self.ft_manager)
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

    def _build_replica(
        self, replica_id, *, with_ema=False, train_state=None, per_step_quorum=True
    ):
        model = nn.Linear(1, 1, bias=False)
        ft_manager = DummyFTManager(replica_id=replica_id)
        ft_manager.use_async_quorum = per_step_quorum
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
                interval=1,
                keep_latest_k=0,
                initial_load_model_only=False,
                enable_ft_dataloader_checkpoints=False,
            ),
            model_parts=[model],
            optimizers=optimizers,
            lr_schedulers=schedulers,
            ema=ema,
            extra_states={"train_state": train_state or _TrainState(step=0)},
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
            manager=ft_manager.manager,
            checkpoint=checkpoint,
        )

    def test_late_owner_cannot_replace_shared_checkpoint(self):
        first = self._build_replica(replica_id=0)
        late = self._build_replica(replica_id=1)
        late.checkpoint.folder = first.checkpoint.folder
        with torch.no_grad():
            first.model.weight.fill_(1)
            late.model.weight.fill_(2)

        for step, final, model_only in (
            (20, False, False),
            (90, True, False),
            (100, True, True),
        ):
            with self.subTest(step=step):
                first.checkpoint.last_save_model_only = model_only
                late.checkpoint.last_save_model_only = model_only
                self.assertTrue(first.checkpoint.save(curr_step=step, last_step=final))
                with self.assertRaisesRegex(FileExistsError, f"step-{step}"):
                    late.checkpoint.save(curr_step=step, last_step=final)

                # A successful load at the expected step can still hide new weights.
                saved = {"weight": torch.zeros_like(first.model.weight)}
                dist_checkpoint.load(
                    saved, checkpoint_id=first.checkpoint._create_last_step_id(step)
                )
                torch.testing.assert_close(saved["weight"], first.model.weight)

    def test_conflict_stops_before_cursor_save_and_retention(self):
        manager = self._manager(participating_rank=0)
        self.addCleanup(manager.close)
        manager.last_save_model_only = True
        manager.last_save_in_hf = True
        checkpoint_id = manager._create_last_step_id(5)
        os.makedirs(checkpoint_id)
        open(os.path.join(checkpoint_id, "model.safetensors.index.json"), "w").close()
        with (
            mock.patch.object(manager, "_ft_save") as cursor,
            mock.patch.object(manager, "_purge_stale_checkpoints") as purge,
            mock.patch.object(manager, "_save_last_step"),
        ):
            with self.assertRaisesRegex(FileExistsError, "exports/step-5"):
                manager.save(curr_step=5, last_step=True)
            cursor.assert_not_called()
            purge.assert_not_called()

    def test_incomplete_checkpoint_can_be_retried(self):
        manager = self._manager(participating_rank=0, cursor_enabled=False)
        self.addCleanup(manager.close)
        checkpoint_id = manager._create_checkpoint_id(5)
        os.makedirs(checkpoint_id)
        open(os.path.join(checkpoint_id, "__0_0.distcp"), "wb").close()
        self.assertEqual(manager._find_load_step(), -1)
        self.assertTrue(manager.save(curr_step=5))
        self.assertEqual(manager._find_load_step(), 5)

    def test_resume_restores_the_torchft_step(self):
        """A persistent checkpoint holds TorchFT's Manager state, so a resumed
        replica group reports the checkpoint's step to the lighthouse, which
        runs its step-0 init_sync only when every group is at step 0. The
        recovery state_dict() leaves it out: TorchFT sends its own."""
        saved = self._build_replica(replica_id=0, train_state=_TrainState(step=16))
        saved.manager.step = 16
        saved.manager.batches_committed = 32
        self.assertTrue(saved.checkpoint.save(curr_step=16))
        self.assertNotIn("torchft", saved.state_dict())

        train_state = _TrainState(step=0)
        resumed = self._build_replica(replica_id=0, train_state=train_state)
        self.assertTrue(resumed.checkpoint.load())
        self.assertEqual(resumed.manager.step, 16)
        self.assertEqual(resumed.manager.batches_committed, 32)
        self.assertEqual(train_state.step, 16)

    def test_semi_sync_checkpoint_leaves_out_the_torchft_step(self):
        """With semi_sync_method the Manager's step advances only on syncs, so a
        group resumed between two syncs must not report the live groups' step
        (it would skip the heal). Its checkpoint doesn't hold TorchFT's state,
        and a resume leaves the Manager's step alone."""
        saved = self._build_replica(
            replica_id=0, train_state=_TrainState(step=16), per_step_quorum=False
        )
        saved.manager.step = 3
        self.assertNotIn("torchft", saved.checkpoint.states)
        self.assertTrue(saved.checkpoint.save(curr_step=16))

        resumed = self._build_replica(
            replica_id=0, train_state=_TrainState(step=0), per_step_quorum=False
        )
        resumed.manager.step = 0
        self.assertTrue(resumed.checkpoint.load())
        self.assertEqual(resumed.manager.step, 0)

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

    def test_recovery_model_state_is_captured_right_before_each_quorum(self):
        # TorchFT reads the recovery state on its quorum thread during the step,
        # so it must come from a snapshot taken on the training thread right
        # before start_quorum(), not from model.state_dict() at read time.
        model = self.model_parts[0]
        checkpoint = TorchFTCheckpointManager(
            TorchFTCheckpointManager.Config(
                folder=self.test_folder,
                keep_latest_k=0,
                enable_ft_dataloader_checkpoints=False,
            ),
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=None,
            extra_states={},
            sd_adapter=None,
            ft_manager=self.ft_manager,
        )
        self.addCleanup(checkpoint.close)
        _, state_dict = self.ft_manager.manager.set_state_dict_fns.call_args.args
        sent = []
        self.ft_manager.manager.start_quorum.side_effect = lambda: sent.append(
            state_dict()["model"]
        )

        with mock.patch.object(
            model, "state_dict", side_effect=AssertionError("state_dict() called")
        ):
            state_dict()

        # A parameter replaced after the checkpoint manager was built is only
        # seen through a snapshot refreshed before the quorum.
        model.weight = nn.Parameter(torch.full((2, 2), 3.0))
        self.optimizers.zero_grad()
        torch.testing.assert_close(
            sent[-1],
            {"weight": model.weight.detach(), "bias": model.bias.detach()},
            rtol=0,
            atol=0,
        )

    def test_semi_sync_recovery_reads_model_state_dict_when_asked(self):
        # Semi-sync training runs the quorum synchronously, outside zero_grad(),
        # so there is no pre-quorum snapshot: the recovery state comes from
        # model.state_dict() at read time.
        model = nn.Linear(2, 2, bias=False)
        ft_manager = DummyFTManager()
        ft_manager.use_async_quorum = False
        optimizers = TorchFTOptimizersContainer(
            TorchFTOptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=0.08, fused=False)],
            ),
            model_parts=[model],
        )
        optimizers.configure_fault_tolerance(ft_manager)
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
        _, state_dict = ft_manager.manager.set_state_dict_fns.call_args.args

        # A parameter replaced after the checkpoint manager was built, with no
        # zero_grad() in between, so only a read at request time sees it.
        model.weight = nn.Parameter(torch.full((2, 2), 3.0))
        sent = state_dict()["model"]
        torch.testing.assert_close(
            sent, {"weight": model.weight.detach()}, rtol=0, atol=0
        )


class TestFTRecoveryStateWithFSDP(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @with_comms
    def test_recovery_state_leaves_unsharded_parameters_in_place(self):
        # TorchFT reads the state on its quorum thread, while a forward or
        # backward on the training thread holds FSDP's unsharded parameters.
        model = nn.Sequential(nn.Linear(8, 24, bias=False), nn.Linear(24, 8))
        fully_shard(model, mesh=init_device_mesh(self.device_type, (2,)))
        ft_manager = DummyFTManager()
        optimizers = TorchFTOptimizersContainer(
            TorchFTOptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=0.08, fused=False)],
            ),
            model_parts=[model],
        )
        optimizers.configure_fault_tolerance(ft_manager)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = TorchFTCheckpointManager(
                TorchFTCheckpointManager.Config(
                    folder=folder,
                    keep_latest_k=0,
                    enable_ft_dataloader_checkpoints=False,
                ),
                model_parts=[model],
                optimizers=optimizers,
                lr_schedulers=FakeLRSchedulersContainer(),
                ema=None,
                extra_states={},
                sd_adapter=None,
                ft_manager=ft_manager,
            )
            try:
                _, state_dict = ft_manager.manager.set_state_dict_fns.call_args.args
                optimizers.zero_grad()

                sharded_shape = model[0].weight.to_local().shape
                model.unshard()
                unsharded_weight = model[0].weight
                state = state_dict()
                # Not assertIs: its message would print a parameter whose
                # storage FSDP freed when it resharded.
                self.assertTrue(
                    model[0].weight is unsharded_weight,
                    "the recovery state resharded a parameter in use",
                )
                self.assertEqual(
                    state["model"]["0.weight"].to_local().shape, sharded_shape
                )
            finally:
                model.reshard()
                checkpoint.close()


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
