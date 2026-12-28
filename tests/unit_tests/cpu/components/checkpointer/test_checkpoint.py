# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import queue as queue_lib
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import fsspec
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dist_checkpoint
import torch.nn as nn
from safetensors import safe_open
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.state_dict_saver import AsyncSaveResponse
from torch.utils.data import DataLoader
from torchtitan.components.checkpointer import dcp as dcp_module

from torchtitan.components.checkpointer.base import (
    BaseCheckpointManager,
    CheckpointStorage,
    DATALOADER,
    FilesystemCheckpointStorage,
    MODEL,
    ModelWrapper,
    ParamCheckpointType,
    purge_thread,
)
from torchtitan.components.checkpointer.dcp import AsyncMode, CheckpointManager
from torchtitan.components.optim import EMA
from torchtitan.config import CallableFunction
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.models.llama3 import MODEL_FLAVORS as LLAMA3_MODEL_FLAVORS
from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter
from torchtitan.observability import structured_logger as sl
from torchtitan.quantization._fsdp_tensor import _ShardedFSDPTensor


# These tests name the checkpoint folder after the running test, so a bare
# "initial_load" also matches log lines that only echo that path back. Match on
# a phrase from the message instead; spaces keep it from matching a path.
INITIAL_LOAD_SKIP_MARKER = "ignoring initial_load_path"


def initial_load_skip_logs(mock_log_method) -> list[str]:
    """Render the %-style calls to a mocked logger and keep the skip messages."""
    rendered = (
        fmt % tuple(args) for fmt, *args in (c.args for c in mock_log_method.mock_calls)
    )
    return [msg for msg in rendered if INITIAL_LOAD_SKIP_MARKER in msg]


class FakeOptimizersContainer:
    """A fake OptimizersContainer that returns fake state dicts."""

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
    """A fake LRSchedulersContainer that does nothing."""

    def __init__(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, sd: dict):
        pass


class FakeDataLoader(DataLoader):
    """A fake DataLoader that returns a fake batch."""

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

        # Add a custom attribute to the mock the done state
        instance.finished = False

        # When result() is called, it flips the finished flag
        def side_effect_result(*args, **kwargs):
            instance.finished = True
            return None

        instance.done.side_effect = lambda: instance.finished
        instance.result.side_effect = side_effect_result
        instance.result.return_value = None

        return instance


class DummyAsyncResult(AsyncSaveResponse):
    """Mock object that mimics the return value of dcp.async_save with pinned memory"""

    def __init__(self):
        self.upload_completion = DummyFuture()
        self.staging_completion = DummyFuture()


def fake_async_save(*args, **kwargs):
    # Check if this is async_with_pinned_mem mode by looking for async_stager parameter
    if kwargs.get("async_stager"):
        return DummyAsyncResult()
    else:
        return DummyFuture()


class DummyTrainerConfig:
    def __init__(self, dump_folder):
        self.dump_folder = dump_folder
        self.checkpointer = CheckpointManager.Config(
            async_mode="disabled",
            folder="test_folder",
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
            export_dtype="float32",
            exclude_from_loading=[],
            initial_load_path=None,
            initial_load_model_only=False,
        )


class TestCheckpointManager(unittest.TestCase):
    def test_rejects_manager_owned_extra_state_keys(self):
        with self.assertRaisesRegex(ValueError, "manager-owned keys"):
            CheckpointManager(
                model_parts=self.model_parts,
                optimizers=self.optimizers,
                lr_schedulers=self.lr_schedulers,
                ema=self.ema,
                extra_states={MODEL: object()},
                config=self.trainer_config.checkpointer,
                sd_adapter=None,
                base_folder=self.trainer_config.dump_folder,
            )

    def test_close_waits_for_async_work_before_releasing_resources(self):
        manager = CheckpointManager.__new__(CheckpointManager)
        manager.staging_future = mock.sentinel.staging_future
        manager.save_future = mock.sentinel.save_future

        calls = []
        manager._maybe_wait_for_staging = mock.Mock(
            side_effect=lambda: calls.append("staging")
        )
        manager._wait_for_saving = mock.Mock(side_effect=lambda: calls.append("saving"))
        manager._close = mock.Mock(side_effect=lambda: calls.append("close"))

        manager.close()

        self.assertEqual(calls, ["staging", "saving", "close"])

    def test_optimizer_and_checkpointer_import_order(self):
        for statement in (
            "from torchtitan.components.optim import LRSchedulersContainer; "
            "from torchtitan.components.checkpointer import CheckpointManager",
            "from torchtitan.components.checkpointer import CheckpointManager; "
            "from torchtitan.components.optim import LRSchedulersContainer",
        ):
            with self.subTest(statement=statement):
                subprocess.run([sys.executable, "-c", statement], check=True)

    def test_purge_exempt_is_built_from_config(self):
        self.trainer_config.checkpointer.purge_exempt = CallableFunction.Config(
            fn=lambda step: step % 2 == 0
        )
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        self.assertTrue(manager._is_purge_exempt(2))
        self.assertFalse(manager._is_purge_exempt(3))
        manager.close()

    @mock.patch("torchtitan.components.checkpointer.dcp.dcp.load")
    def test_quantized_hf_load_requests_quantized_names(self, mock_load):
        sd_adapter = mock.Mock()
        sd_adapter.from_hf.return_value = self.model_part.state_dict()
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=sd_adapter,
            base_folder=self.trainer_config.dump_folder,
        )

        manager._load_checkpoint(
            {MODEL: manager.states[MODEL]},
            "/hf",
            from_hf=True,
            from_quantized=True,
        )

        sd_adapter.to_hf.assert_called_once_with(mock.ANY, to_quantized_layout=True)
        sd_adapter.from_hf.assert_called_once_with(
            sd_adapter.to_hf.return_value, is_quantized_layout=True
        )
        sd_adapter.get_hf_storage_reader.assert_called_once_with("/hf", True)
        mock_load.assert_called_once_with(
            sd_adapter.to_hf.return_value,
            storage_reader=sd_adapter.get_hf_storage_reader.return_value,
            process_group=None,
        )
        manager.close()

    def test_hf_save_skips_index_entries_the_model_does_not_write(self):
        build_config, max_context_length = LLAMA3_MODEL_FLAVORS["debugmodel"]
        config = build_config(
            attn_backend="flex",
            seq_len=max_context_length,
            parallelism=ParallelismConfig(),
        )
        shard = "model-00001-of-00001.safetensors"
        weight_map = {"model.norm.weight": shard, "mtp.fc.weight": shard}
        index_path = os.path.join(self.test_folder, "model.safetensors.index.json")
        with open(index_path, "w") as f:
            json.dump({"weight_map": weight_map}, f)
        manager = CheckpointManager.__new__(CheckpointManager)
        manager.pg = None
        manager.sd_adapter = Llama3StateDictAdapter(
            config, hf_assets_path=self.test_folder
        )
        checkpoint_id = os.path.join(self.test_folder, "step-1")

        manager.dcp_save(
            {"norm.weight": torch.ones(4)},
            checkpoint_id,
            AsyncMode.DISABLED,
            to_hf=True,
        )

        with safe_open(os.path.join(checkpoint_id, shard), "pt") as f:
            self.assertEqual(list(f.keys()), ["model.norm.weight"])

    def setUp(self):
        self.base_temp_dir = tempfile.mkdtemp()
        self.test_folder = os.path.join(self.base_temp_dir, self._testMethodName)
        os.makedirs(self.test_folder, exist_ok=True)

        self.model_part = nn.Linear(2, 2)
        self.model_parts = [self.model_part]
        # TODO: Use a real OptimizerContainer here so that we can actually verify
        # some optimizer.state_dict() behavior (e.g., the key being the parameter name.)
        self.optimizers = FakeOptimizersContainer()
        self.lr_schedulers = FakeLRSchedulersContainer()
        self.ema = None
        self.data_loader = FakeDataLoader()
        self.states = {
            "trainer": torch.tensor([1.2347]),
            DATALOADER: self.data_loader,
        }

        ckpt_cfg = CheckpointManager.Config(
            async_mode="DISABLED",
            folder=self.test_folder,
            interval=1,
            keep_latest_k=2,
            last_save_model_only=False,
            export_dtype="float32",
            exclude_from_loading=[],
            initial_load_path=None,
            initial_load_model_only=False,
        )
        self.trainer_config = SimpleNamespace(
            checkpointer=ckpt_cfg,
            dump_folder=self.test_folder,
        )

        # Patch process group creation
        self.patcher_group = mock.patch(
            "torch.distributed.new_group", return_value="pg"
        )
        self.patcher_group.start()

    def tearDown(self):
        self.patcher_group.stop()
        shutil.rmtree(self.base_temp_dir)
        time.sleep(0.1)

    def fake_save(
        self,
        state_dict: dict,
        checkpoint_id: str,
        storage_writer=None,
        process_group=None,
    ):
        os.makedirs(checkpoint_id, exist_ok=True)
        sd_to_save = {}
        for key, val in state_dict.items():
            if hasattr(val, "state_dict"):
                sd_to_save[key] = val.state_dict()
            elif isinstance(val, torch.Tensor):
                sd_to_save[key] = val
        torch.save(sd_to_save, os.path.join(checkpoint_id, "state_dict.pt"))
        with open(os.path.join(checkpoint_id, ".metadata"), "wb"):
            pass

    def fake_load(self, states: dict, checkpoint_id=None, process_group=None):
        path = os.path.join(checkpoint_id, "state_dict.pt")
        loaded = torch.load(path, weights_only="False")
        for key, val in loaded.items():
            if key in states and hasattr(states[key], "load_state_dict"):
                states[key].load_state_dict(val)
            elif key in states and isinstance(states[key], torch.Tensor):
                states[key].copy_(val)

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    @mock.patch.object(dist_checkpoint, "load")
    def test_save_load_restores_state(self, mock_load, mock_save, mock_rank):
        mock_save.side_effect = self.fake_save
        mock_load.side_effect = self.fake_load
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        w0 = self.model_part.weight.clone()
        b0 = self.model_part.bias.clone()
        p0 = self.optimizers._fake_param.clone()
        manager.save(curr_step=1)
        with torch.no_grad():
            self.model_part.weight.zero_()
            self.model_part.bias.zero_()
        self.optimizers._fake_param = torch.tensor([42.0], dtype=torch.float32)
        manager.load(step=1)

        self.assertTrue(torch.equal(self.model_part.weight, w0))
        self.assertTrue(torch.equal(self.model_part.bias, b0))
        self.assertTrue(torch.equal(self.optimizers._fake_param, p0))
        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    @mock.patch.object(dist_checkpoint, "load")
    def test_save_and_purge_keeps_last_k_checkpoints(
        self, mock_load, mock_save, mock_rank
    ):
        mock_save.side_effect = self.fake_save
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        manager.save(curr_step=1)
        manager.save(curr_step=2)
        manager.save(curr_step=3)
        deadline = time.time() + 5.0

        while True:
            exist = sorted(os.listdir(self.test_folder))
            if exist == ["step-2", "step-3"]:
                break
            if time.time() > deadline:
                self.fail(f"Purge timed out; found {exist}")
            time.sleep(0.05)

        self.assertListEqual(sorted(os.listdir(self.test_folder)), ["step-2", "step-3"])
        calls = [c.kwargs.get("checkpoint_id") for c in mock_save.call_args_list]
        expected = [os.path.join(self.test_folder, f"step-{i}") for i in (1, 2, 3)]
        self.assertListEqual(calls, expected)
        sd = torch.load(
            os.path.join(self.test_folder, "step-3", "state_dict.pt"),
            weights_only=False,
        )
        self.assertIn("optimizer", sd)
        torch.testing.assert_close(sd["optimizer"]["fake_param"], torch.tensor([1.0]))
        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=1)
    @mock.patch.object(dist_checkpoint, "save")
    @mock.patch.object(dist_checkpoint, "load")
    def test_nonzero_rank_does_not_purge_or_save(self, mock_load, mock_save, mock_rank):
        mock_save.side_effect = self.fake_save
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        manager.save(curr_step=1)
        manager.save(curr_step=2)
        manager.save(curr_step=3)
        time.sleep(1)
        self.assertListEqual(
            sorted(os.listdir(self.test_folder)), ["step-1", "step-2", "step-3"]
        )
        self.assertEqual(len(mock_save.call_args_list), 3)
        manager.close()

    @mock.patch("torchtitan.components.checkpointer.base.logger")
    def test_load_returns_false_when_no_checkpoint_folder(self, mock_logger):
        cfg = self.trainer_config.checkpointer
        cfg.folder = "nonexistent"
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        self.assertFalse(manager.load(step=-1))
        mock_logger.info.assert_any_call(
            "No checkpoint was provided, this is a fresh start."
        )
        manager.close()

    def test_explicit_load_step_raises_when_checkpoint_folder_missing(self):
        cfg = self.trainer_config.checkpointer
        cfg.folder = "nonexistent"
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        with self.assertRaisesRegex(FileNotFoundError, "checkpointer.load_step=5"):
            manager.load(step=5)
        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "load")
    def test_load_finds_latest_and_calls_dcp_load(self, mock_load, mock_rank):
        ckpt_folder = os.path.join(self.test_folder, "checkpoints")
        os.makedirs(ckpt_folder, exist_ok=True)
        for s in (2, 5):
            d = os.path.join(ckpt_folder, f"step-{s}")
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, ".metadata"), "w").close()
        cfg = self.trainer_config.checkpointer
        cfg.folder = "checkpoints"
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        res = manager.load(step=-1)
        expected = os.path.join(ckpt_folder, "step-5")
        mock_load.assert_called_once()
        _, kwargs = mock_load.call_args
        self.assertEqual(kwargs.get("checkpoint_id"), expected)
        self.assertTrue(res)
        manager.close()

    @mock.patch("torchtitan.components.checkpointer.base.logger")
    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "load")
    def test_initial_load_path_used_when_folder_has_no_valid_checkpoints(
        self, mock_load, mock_rank, mock_logger
    ):
        initial_load_path = os.path.join(self.base_temp_dir, "initial", "step-100")
        os.makedirs(initial_load_path, exist_ok=True)
        open(os.path.join(initial_load_path, ".metadata"), "w").close()

        cfg = self.trainer_config.checkpointer
        cfg.initial_load_path = initial_load_path
        cfg.initial_load_model_only = True
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        res = manager.load(step=-1)

        mock_load.assert_called_once()
        _, kwargs = mock_load.call_args
        self.assertEqual(kwargs.get("checkpoint_id"), initial_load_path)
        self.assertTrue(res)
        # The initial load actually happened, so there is no skip to report.
        for level in (mock_logger.info, mock_logger.warning):
            self.assertFalse(initial_load_skip_logs(level))
        manager.close()

    @mock.patch("torchtitan.components.checkpointer.base.logger")
    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "load")
    def test_initial_load_path_ignored_when_folder_has_valid_checkpoints(
        self, mock_load, mock_rank, mock_logger
    ):
        # Resuming from checkpointer.folder is the fault-tolerance path: all
        # initial_* options are ignored so a job can keep the same arguments
        # across automatic restarts. Log it so users can see the skip.
        initial_load_path = os.path.join(self.base_temp_dir, "initial", "step-100")
        os.makedirs(initial_load_path, exist_ok=True)
        ckpt_folder = os.path.join(self.test_folder, "checkpoints")
        step_dir = os.path.join(ckpt_folder, "step-5")
        os.makedirs(step_dir, exist_ok=True)
        open(os.path.join(step_dir, ".metadata"), "w").close()

        cfg = self.trainer_config.checkpointer
        cfg.folder = "checkpoints"
        cfg.initial_load_path = initial_load_path
        cfg.initial_load_model_only = True
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        res = manager.load(step=-1)

        self.assertTrue(res)
        mock_load.assert_called_once()
        _, kwargs = mock_load.call_args
        self.assertEqual(kwargs.get("checkpoint_id"), step_dir)
        skip_messages = initial_load_skip_logs(mock_logger.info)
        self.assertEqual(len(skip_messages), 1)
        self.assertIn("step 5", skip_messages[0])
        # The skip is the normal fault-tolerance restart, so it must not warn.
        self.assertFalse(initial_load_skip_logs(mock_logger.warning))
        manager.close()

    @mock.patch("torchtitan.components.checkpointer.base.logger")
    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "load")
    def test_initial_load_in_hf_ignored_when_folder_has_valid_checkpoints(
        self, mock_load, mock_rank, mock_logger
    ):
        ckpt_folder = os.path.join(self.test_folder, "checkpoints")
        step_dir = os.path.join(ckpt_folder, "step-5")
        os.makedirs(step_dir, exist_ok=True)
        open(os.path.join(step_dir, ".metadata"), "w").close()

        cfg = self.trainer_config.checkpointer
        cfg.folder = "checkpoints"
        cfg.initial_load_in_hf = True
        cfg.initial_load_model_only = True
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        res = manager.load(step=-1)

        self.assertTrue(res)
        mock_load.assert_called_once()
        _, kwargs = mock_load.call_args
        self.assertEqual(kwargs.get("checkpoint_id"), step_dir)
        skip_messages = initial_load_skip_logs(mock_logger.info)
        self.assertEqual(len(skip_messages), 1)
        self.assertIn("step 5", skip_messages[0])
        # The skip is the normal fault-tolerance restart, so it must not warn.
        self.assertFalse(initial_load_skip_logs(mock_logger.warning))
        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "load")
    def test_explicit_load_step_raises_when_checkpoint_step_missing(
        self, mock_load, mock_rank
    ):
        ckpt_folder = os.path.join(self.test_folder, "checkpoints")
        os.makedirs(ckpt_folder, exist_ok=True)

        cfg = self.trainer_config.checkpointer
        cfg.folder = "checkpoints"
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        with self.assertRaisesRegex(FileNotFoundError, "checkpointer.load_step=5"):
            manager.load(step=5)

        mock_load.assert_not_called()
        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "load")
    def test_explicit_load_step_rejects_non_resumable_checkpoint(
        self, mock_load, mock_rank
    ):
        # An interrupted save leaves step-N with no .metadata, and a final HF
        # export has only the safetensors index. Neither can be read by
        # dcp.load, so reject them before opening the checkpoint.
        cfg = self.trainer_config.checkpointer
        cfg.folder = "checkpoints"
        step_dir = os.path.join(self.test_folder, "checkpoints", "step-5")
        for marker in (None, "model.safetensors.index.json"):
            with self.subTest(marker=marker):
                shutil.rmtree(step_dir, ignore_errors=True)
                os.makedirs(step_dir)
                if marker is not None:
                    open(os.path.join(step_dir, marker), "w").close()
                manager = CheckpointManager(
                    model_parts=self.model_parts,
                    optimizers=self.optimizers,
                    lr_schedulers=self.lr_schedulers,
                    ema=self.ema,
                    extra_states=self.states,
                    config=cfg,
                    sd_adapter=None,
                    base_folder=self.trainer_config.dump_folder,
                )

                with self.assertRaisesRegex(
                    ValueError, "step-5 is not a complete checkpoint"
                ):
                    manager.load(step=5)

                mock_load.assert_not_called()
                manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "load")
    def test_initial_load_path_rejects_non_resumable_checkpoint(
        self, mock_load, mock_rank
    ):
        # Same rule for a native initial load: an unfinished save, or an HF
        # checkpoint without initial_load_in_hf, must not reach dcp.load.
        initial_load_path = os.path.join(self.base_temp_dir, "initial", "step-100")
        cfg = self.trainer_config.checkpointer
        cfg.initial_load_path = initial_load_path
        cfg.initial_load_model_only = True
        for marker in (None, "model.safetensors.index.json"):
            with self.subTest(marker=marker):
                shutil.rmtree(initial_load_path, ignore_errors=True)
                os.makedirs(initial_load_path)
                if marker is not None:
                    open(os.path.join(initial_load_path, marker), "w").close()
                manager = CheckpointManager(
                    model_parts=self.model_parts,
                    optimizers=self.optimizers,
                    lr_schedulers=self.lr_schedulers,
                    ema=self.ema,
                    extra_states=self.states,
                    config=cfg,
                    sd_adapter=None,
                    base_folder=self.trainer_config.dump_folder,
                )

                with self.assertRaisesRegex(
                    ValueError, "step-100 is not a complete checkpoint"
                ):
                    manager.load(step=-1)

                mock_load.assert_not_called()
                manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    @mock.patch.object(dist_checkpoint, "load")
    def test_interval_respects_interval(self, mock_load, mock_save, mock_rank):
        """
        Test that save() only triggers on step 1 and multiples of interval, skipping others,
        but respects force flag to override interval.
        """
        cfg = self.trainer_config.checkpointer
        cfg.interval = 3
        cfg.keep_latest_k = 0
        mock_save.side_effect = self.fake_save
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        manager.save(curr_step=1)
        self.assertEqual(mock_save.call_count, 0)
        manager.save(curr_step=2)
        self.assertEqual(mock_save.call_count, 0)
        manager.save(curr_step=2, last_step=True)
        self.assertEqual(mock_save.call_count, 1)
        manager.save(curr_step=3)
        self.assertEqual(mock_save.call_count, 2)
        manager.save(curr_step=4)
        self.assertEqual(mock_save.call_count, 2)
        manager.save(curr_step=4, last_step=True)
        self.assertEqual(mock_save.call_count, 3)
        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    @mock.patch.object(dist_checkpoint, "load")
    def test_auto_resume_skips_final_model_only_export(
        self, mock_load, mock_save, mock_rank
    ):
        # Regression for #5054: the final model-only save cannot restore the
        # training state, so rerunning with more steps must resume from the
        # newest full checkpoint instead of failing on the export.
        mock_save.side_effect = self.fake_save
        mock_load.side_effect = self.fake_load
        cfg = self.trainer_config.checkpointer
        cfg.interval = 2
        cfg.keep_latest_k = 0
        cfg.last_save_model_only = True
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        manager.save(curr_step=2)
        manager.save(curr_step=3, last_step=True)
        self.assertEqual(["exports", "step-2"], sorted(os.listdir(self.test_folder)))
        self.assertEqual(
            ["step-3"], os.listdir(os.path.join(self.test_folder, "exports"))
        )

        self.assertTrue(manager.load())
        _, kwargs = mock_load.call_args
        self.assertEqual(
            os.path.join(self.test_folder, "step-2"), kwargs.get("checkpoint_id")
        )
        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    def test_seed_checkpoint_stays_at_step_zero(self, mock_save, mock_rank):
        # create_seed_checkpoint saves through the last-step path at step 0, and
        # load() restores step-0 as the model-only seed. Moving it under
        # exports/ would make every seeded run silently start from scratch.
        mock_save.side_effect = self.fake_save
        self.trainer_config.checkpointer.last_save_model_only = True
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        manager.save(curr_step=0, last_step=True)
        self.assertEqual(["step-0"], os.listdir(self.test_folder))
        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    @mock.patch.object(dist_checkpoint, "load")
    def test_last_save_model_only_and_initial_load_model_only(
        self, mock_load, mock_save, mock_rank
    ):
        mock_save.side_effect = self.fake_save
        mock_load.side_effect = self.fake_load
        # Phase 1: save model weights only
        self.trainer_config.checkpointer.last_save_model_only = True
        manager1 = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        manager1.save(curr_step=1, last_step=True)
        path1 = os.path.join(self.test_folder, "exports", "step-1")
        self.assertTrue(os.path.isdir(path1))
        # Phase 2: initial load from the export
        cfg = self.trainer_config.checkpointer
        cfg.last_save_model_only = False
        cfg.initial_load_model_only = True
        cfg.initial_load_path = path1
        cfg.folder = "new_checkpoints"
        self.trainer_config.dump_folder = self.test_folder
        manager2 = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        r1 = manager2.load(step=-1)
        self.assertTrue(r1)
        mock_load.assert_called_once()
        _, kwargs1 = mock_load.call_args
        self.assertEqual(kwargs1.get("checkpoint_id"), path1)
        # Phase 3: save a new run checkpoint, then load it from the current folder.
        manager2.save(curr_step=2, last_step=True)
        # New run checkpoints are saved under the configured output folder.
        step2_dir = os.path.join(self.test_folder, "new_checkpoints", "step-2")
        self.assertTrue(os.path.isdir(step2_dir))
        manager2.initial_load_path = None
        r2 = manager2.load(step=2)
        self.assertTrue(r2)
        self.assertEqual(mock_load.call_count, 2)
        args2, kwargs2 = mock_load.call_args_list[1]
        self.assertEqual(kwargs2.get("checkpoint_id"), step2_dir)
        manager1.close()
        manager2.close()

    @mock.patch("torchtitan.components.checkpointer.dcp.logger")
    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch("torch.cuda.Stream")
    @mock.patch("torch.accelerator.current_stream")
    @mock.patch("torchtitan.components.checkpointer.dcp.DefaultStager")
    @mock.patch("torchtitan.components.checkpointer.dcp.dist.new_group")
    @mock.patch.object(
        dist_checkpoint,
        "async_save",
        side_effect=fake_async_save,
    )
    def test_async_save_with_pinned_mem_assigns_staging_future(
        self,
        mock_async_save,
        mock_new_group,
        mock_default_stager,
        mock_current_stream,
        mock_cuda_stream,
        mock_rank,
        mock_logger,
    ):
        """
        Test that AsyncMode.ASYNC_WITH_PINNED_MEM correctly assigns the staging future.

        This test verifies that when using ASYNC_WITH_PINNED_MEM mode, the
        staging_future is properly captured from the save response. This handle
        is critical for ensuring that subsequent operations wait for the
        GPU-to-CPU transfer to complete before proceeding.
        """
        # Configure async mode with pinned memory
        trainer_config = DummyTrainerConfig(dump_folder=self.trainer_config.dump_folder)
        checkpoint_config = trainer_config.checkpointer
        checkpoint_config.async_mode = "async_with_pinned_mem"

        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=checkpoint_config,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        # Initially staging_future should be None
        self.assertIsNone(manager.staging_future)

        manager.save(curr_step=1, last_step=False)
        # Staging must wait for the optimizer step on the current stream.
        staging_stream = mock_default_stager.return_value._staging_stream
        staging_stream.wait_stream.assert_called_once_with(
            mock_current_stream.return_value
        )
        # After save, staging_future shouldn't be None ...
        self.assertIsNotNone(manager.staging_future)
        # ... and staging should be running
        self.assertFalse(manager.staging_future.done())

        # Verify that `maybe_wait_for_staging` actually waits for staging future to complete
        staging_future = manager.staging_future
        manager.save_future.add_done_callback.assert_called_once()
        manager.maybe_wait_for_staging()
        staging_future.result.assert_called_once()

        # After waiting, the staging future should be None
        self.assertIsNone(manager.staging_future)

        manager.close()

    @mock.patch("torchtitan.components.checkpointer.dcp.dist.new_group")
    @mock.patch.object(
        dist_checkpoint,
        "async_save",
        side_effect=fake_async_save,
    )
    def test_async_save_calls_maybe_wait_for_saving(
        self, mock_async_save, mock_new_group
    ):
        """
        Test that in AsyncMode.ASYNC, save() waits on previous async future.
        """
        # Configure async mode
        trainer_config = DummyTrainerConfig(dump_folder=self.trainer_config.dump_folder)
        checkpoint_config = trainer_config.checkpointer
        checkpoint_config.async_mode = "async"
        states = {"trainer": torch.tensor([0])}
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=states,
            config=checkpoint_config,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        # First save schedules async
        manager.save(curr_step=10, last_step=False)
        future = manager.save_future
        future.result.assert_not_called()

        # Second save should wait
        manager.save(curr_step=20, last_step=False)
        future.result.assert_called_once()

        # New future created
        new_future = manager.save_future
        new_future.result.assert_not_called()

    @mock.patch("torchtitan.components.checkpointer.dcp.dist.new_group")
    def test_purge_runs_before_this_step_save_is_issued(self, _mock_new_group):
        trainer_config = DummyTrainerConfig(dump_folder=self.trainer_config.dump_folder)
        checkpoint_config = trainer_config.checkpointer
        checkpoint_config.async_mode = "async"
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=checkpoint_config,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        save_future: Future[None] = Future()
        calls = []

        with (
            mock.patch.object(
                manager,
                "_purge_stale_checkpoints",
                side_effect=lambda *, saving_step: calls.append(("purge", saving_step)),
            ),
            mock.patch.object(
                manager,
                "dcp_save",
                side_effect=lambda *args, **kwargs: (
                    calls.append("save"),
                    save_future,
                )[1],
            ),
            mock.patch(
                "torchtitan.components.checkpointer.dcp.GarbageCollector.collect"
            ),
        ):
            self.assertTrue(manager.save(curr_step=10))

        self.assertEqual([("purge", 10), "save"], calls)
        save_future.set_result(None)
        manager.close()

    def test_async_save_logs_duration_when_future_completes(self):
        trainer_config = DummyTrainerConfig(dump_folder=self.trainer_config.dump_folder)
        checkpoint_config = trainer_config.checkpointer
        checkpoint_config.async_mode = "async"
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=checkpoint_config,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )
        save_future: Future[None] = Future()

        with (
            mock.patch.object(manager, "dcp_save", return_value=save_future),
            mock.patch(
                "torchtitan.components.checkpointer.dcp.GarbageCollector.collect"
            ),
            mock.patch.object(sl, "log_trace_scalar") as log_trace_scalar,
            mock.patch(
                "torchtitan.components.checkpointer.dcp.time.monotonic",
                side_effect=[0.0, 10.0, 10.5, 12.0],
            ),
        ):
            manager.save(curr_step=10, last_step=False)
            save_future.set_exception(RuntimeError("save failed"))

        log_trace_scalar.assert_called_once_with(
            {"train.checkpoint_write.native_dcp.execute.async_total.latency_ms": 2000.0}
        )
        with self.assertRaisesRegex(RuntimeError, "save failed"):
            manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    def test_enable_first_step_checkpoint(self, mock_save, mock_rank):
        """
        Test that enable_first_step_checkpoint triggers checkpoint save at step 1.
        """
        mock_save.side_effect = self.fake_save

        # Test with enable_first_step_checkpoint=False (default case)
        cfg = self.trainer_config.checkpointer
        cfg.interval = 10  # Set interval to 10 so step 1 wouldn't normally trigger save
        cfg.keep_latest_k = 0  # Disable purging to avoid confusion

        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        # Step 1 should not trigger save when enable_first_step_checkpoint=False
        # and not at interval
        manager.save(curr_step=1)
        self.assertEqual(mock_save.call_count, 0)

        # Step 10 should trigger save due to interval
        manager.save(curr_step=10)
        self.assertEqual(mock_save.call_count, 1)

        manager.close()

        # Test with enable_first_step_checkpoint=True
        mock_save.reset_mock()
        cfg.enable_first_step_checkpoint = True

        manager2 = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        # Step 1 should trigger save due to enable_first_step_checkpoint=True
        manager2.save(curr_step=1)
        self.assertEqual(mock_save.call_count, 1)

        # Step 2 should not trigger save (not at interval and not forced)
        manager2.save(curr_step=2)
        self.assertEqual(mock_save.call_count, 1)

        # Step 10 should trigger save due to interval
        manager2.save(curr_step=10)
        self.assertEqual(mock_save.call_count, 2)

        manager2.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    def test_non_persist_buffer_not_saved(self, mock_save, mock_rank):
        """Test that freqs_cis is not saved"""

        # Create a fake model with freqs_cis and other parameters
        class FakeModelWithFreqsCis(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(2, 2))
                self.bias = nn.Parameter(torch.randn(2))
                # Register freqs_cis as a buffer (common pattern in transformer models)
                self.register_buffer("freqs_cis", torch.randn(10, 5), persistent=False)
                self.other_param = nn.Parameter(torch.randn(3, 3))

        fake_model = FakeModelWithFreqsCis()
        mock_save.side_effect = self.fake_save

        cfg = self.trainer_config.checkpointer
        cfg.keep_latest_k = 0  # Disable purging

        manager = CheckpointManager(
            model_parts=[fake_model],
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        manager.save(curr_step=1)
        self.assertEqual(mock_save.call_count, 1)
        checkpoint_path = os.path.join(self.test_folder, "step-1", "state_dict.pt")
        saved_data = torch.load(checkpoint_path, weights_only=False)

        # Verify that freqs_cis is NOT in the saved state dict
        self.assertNotIn("freqs_cis", saved_data)
        # Verify that other parameters ARE in the saved state dict
        self.assertIn("weight", saved_data)
        self.assertIn("bias", saved_data)
        self.assertIn("other_param", saved_data)

        manager.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "save")
    def test_load_only_prevents_saving(self, mock_save, mock_rank):
        """
        Test that load_only=True prevents checkpoint saving.
        """
        mock_save.side_effect = self.fake_save

        # Configure load_only=True
        cfg = self.trainer_config.checkpointer
        cfg.load_only = True
        cfg.interval = 1  # Set low interval to ensure saves would normally trigger

        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        # Test various save conditions that would normally trigger saves
        manager.save(curr_step=1)  # Regular step save
        self.assertEqual(mock_save.call_count, 0)

        manager.save(curr_step=5)  # Interval-based save
        self.assertEqual(mock_save.call_count, 0)

        manager.save(curr_step=10, last_step=True)  # Last step save
        self.assertEqual(mock_save.call_count, 0)

        manager.close()

        # Verify that saves work normally when load_only=False
        mock_save.reset_mock()
        cfg.load_only = False

        manager2 = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        manager2.save(curr_step=1)  # Should trigger save now
        self.assertEqual(mock_save.call_count, 1)

        manager2.close()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    @mock.patch.object(dist_checkpoint, "load")
    @mock.patch.object(dist_checkpoint, "save")
    def test_verify_prefix(self, mock_save, mock_load, mock_rank):
        def fake_save(
            state_dict: dict,
            checkpoint_id: str,
            storage_writer=None,
            process_group=None,
        ):
            self.assertIn("bias", state_dict)
            self.assertIn("weight", state_dict)
            # No model prefix
            self.assertNotIn("model", state_dict)
            if "step-1" in checkpoint_id:
                self.assertIn("optimizer", state_dict)
                self.fake_save(state_dict, checkpoint_id)
            else:
                self.assertNotIn("optimizer", state_dict)
            return

        def fake_load(state_dict: dict, checkpoint_id=None, process_group=None):
            self.assertIn("bias", state_dict)
            self.assertIn("weight", state_dict)
            # No model prefix
            self.assertNotIn("model", state_dict)
            self.assertIn("optimizer", state_dict)

        self.trainer_config.checkpointer.last_save_model_only = True
        self.trainer_config.checkpointer.initial_load_model_only = False
        manager = CheckpointManager(
            model_parts=self.model_parts,
            optimizers=self.optimizers,
            lr_schedulers=self.lr_schedulers,
            ema=self.ema,
            extra_states=self.states,
            config=self.trainer_config.checkpointer,
            sd_adapter=None,
            base_folder=self.trainer_config.dump_folder,
        )

        mock_save.side_effect = fake_save
        mock_load.side_effect = fake_load
        manager.save(curr_step=1)
        manager.save(curr_step=2, last_step=True)
        manager.load(step=1)


class TestConfigPostInit(unittest.TestCase):
    def test_valid_default_config(self):
        """Verify that default values pass initialization."""
        try:
            CheckpointManager.Config()
        except Exception as e:
            self.fail(f"Default Config raised {type(e).__name__} unexpectedly!")

    def test_sanity_and_range_checks(self):
        """Test basic field validation like empty strings and negative numbers."""
        # Folder cannot be empty
        with self.assertRaisesRegex(ValueError, "folder.*cannot be empty"):
            CheckpointManager.Config(folder="   ")

        # Interval must be >= 1
        with self.assertRaisesRegex(ValueError, "interval.*at least 1"):
            CheckpointManager.Config(interval=0)

        # keep_latest_k range checks
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            CheckpointManager.Config(keep_latest_k=-1)
        with self.assertRaisesRegex(ValueError, "at least 2 checkpoint replicas"):
            CheckpointManager.Config(keep_latest_k=1)

        with self.assertRaisesRegex(
            ValueError, f"{MODEL} key shouldn't be in exclude_from_loading."
        ):
            CheckpointManager.Config(exclude_from_loading=[MODEL])

    def test_path_normalization(self):
        """initial_load_path is stripped and must be absolute or a remote URI."""
        # Leading/trailing whitespace is stripped.
        cfg = CheckpointManager.Config(initial_load_path="  /absolute/path/step-100  ")
        self.assertEqual(cfg.initial_load_path, "/absolute/path/step-100")

        # A remote URI is accepted (and stripped).
        cfg = CheckpointManager.Config(initial_load_path="  gs://bucket/run/step-100  ")
        self.assertEqual(cfg.initial_load_path, "gs://bucket/run/step-100")

        # A bare relative path is rejected.
        with self.assertRaisesRegex(ValueError, "absolute path or a remote"):
            CheckpointManager.Config(initial_load_path="relative/path/step-100")

    def test_dependency_assertions(self):
        """Test logic where one field requires another to be set."""
        # HF load needs model_only=True; initial_load_path stays optional.
        with self.assertRaisesRegex(ValueError, "requires initial_load_model_only"):
            CheckpointManager.Config(
                initial_load_in_hf=True, initial_load_model_only=False
            )
        CheckpointManager.Config(initial_load_in_hf=True, initial_load_path=None)

        # HF quantized requires HF enabled
        with self.assertRaisesRegex(ValueError, "requires initial_load_in_hf"):
            CheckpointManager.Config(
                initial_load_in_hf_quantized=True,
                initial_load_in_hf=False,
                initial_load_path="/path/step-1",
            )

        # HF last save requires model_only
        with self.assertRaisesRegex(ValueError, "requires last_save_model_only=True"):
            CheckpointManager.Config(last_save_in_hf=True, last_save_model_only=False)

    def test_remote_hf_rejected(self):
        """HF safetensors format is not supported with remote (fsspec) paths."""
        with self.assertRaisesRegex(
            ValueError, "last_save_in_hf is not supported with a remote"
        ):
            CheckpointManager.Config(
                folder="gs://bucket/run",
                last_save_in_hf=True,
                last_save_model_only=True,
            )

        with self.assertRaisesRegex(
            ValueError, "initial_load_in_hf is not supported with a remote"
        ):
            CheckpointManager.Config(
                initial_load_in_hf=True,
                initial_load_model_only=True,
                initial_load_path="gs://bucket/run/step-1",
            )

    def test_mode_normalization(self):
        """Test that async_mode is case-normalized."""
        cfg = CheckpointManager.Config(async_mode="ASYNC")
        self.assertEqual(cfg.async_mode, "async")

        with self.assertRaisesRegex(ValueError, "Invalid async_mode"):
            CheckpointManager.Config(async_mode="invalid_mode")

    @mock.patch("torchtitan.components.checkpointer.base.logger")
    def test_warnings(self, mock_logger):
        """Test that logical redundancies trigger warnings but don't crash."""

        # Redundant load_only vs first_step
        CheckpointManager.Config(load_only=True, enable_first_step_checkpoint=True)
        mock_logger.warning.assert_any_call(
            "checkpointer.load_only is True; enable_first_step_checkpoint will be ignored."
        )


class TestFindLoadStepRemote(unittest.TestCase):
    """_find_load_step must discover checkpoints on a remote (fsspec) folder,
    exercising listdir-basename reduction and per-dir metadata probing over the
    in-memory backend (no gcsfs/network)."""

    def setUp(self):
        self.name = f"test-{uuid.uuid4().hex}"
        self.root = f"memory://{self.name}"
        self._fs = fsspec.filesystem("memory")

    def tearDown(self):
        if self._fs.exists(f"/{self.name}"):
            self._fs.rm(f"/{self.name}", recursive=True)

    def _write(self, url):
        with fsspec.open(url, "wb") as f:
            f.write(b"x")

    def _manager(self):
        # The real storage adapter, so this keeps covering the fsspec path that
        # torchtitan.tools.filesystem provides.
        manager = CheckpointManager.__new__(CheckpointManager)
        manager._storage = FilesystemCheckpointStorage()
        return manager

    def test_returns_latest_resumable_step(self):
        self._write(f"{self.root}/step-10/.metadata")
        self._write(f"{self.root}/step-20/.metadata")
        # step-30 has no core metadata, so it cannot be resumed.
        self._write(f"{self.root}/step-30/some_shard")
        # Complete directories outside the canonical naming scheme must be ignored.
        self._write(f"{self.root}/step-40.backup/.metadata")
        self._write(f"{self.root}/foo-step-50/.metadata")
        self._write(f"{self.root}/step-060/.metadata")
        self._write(f"{self.root}/logs/events")

        self.assertEqual(self._manager()._find_load_step(folder=self.root), 20)

    def test_step_zero_is_resumable(self):
        self._write(f"{self.root}/step-0/.metadata")

        self.assertEqual(self._manager()._find_load_step(folder=self.root), 0)

    def test_skips_hf_only_export_when_selecting_resume_step(self):
        self._write(f"{self.root}/step-10/.metadata")
        self._write(f"{self.root}/step-20/model.safetensors.index.json")
        manager = self._manager()

        self.assertTrue(manager._is_valid_checkpoint(f"{self.root}/step-20"))
        self.assertEqual(manager._find_load_step(folder=self.root), 10)

    def test_missing_folder_returns_negative_one(self):
        self.assertEqual(self._manager()._find_load_step(folder=self.root), -1)


class TestFilesystemCheckpointStorage(unittest.TestCase):
    """The adapter must answer the CheckpointStorage protocol using
    torchtitan.tools.filesystem, including for remote fsspec URIs."""

    def setUp(self):
        self.storage = FilesystemCheckpointStorage()
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_satisfies_the_protocol(self):
        # A Protocol is structural, so nothing checks conformance at runtime.
        # Assert it here or a renamed method would only surface as an
        # AttributeError deep inside a save.
        self.assertIsInstance(self.storage, CheckpointStorage)

    def test_distinguishes_directories_from_files(self):
        directory = os.path.join(self.root, "step-1")
        os.makedirs(directory)
        file_path = os.path.join(directory, ".metadata")
        with open(file_path, "wb"):
            pass

        self.assertTrue(self.storage.isdir(directory))
        self.assertFalse(self.storage.isfile(directory))
        self.assertTrue(self.storage.isfile(file_path))
        self.assertFalse(self.storage.isdir(file_path))
        self.assertFalse(self.storage.isdir(os.path.join(self.root, "absent")))
        self.assertFalse(self.storage.isfile(os.path.join(self.root, "absent")))

    def test_listdir_returns_entry_names(self):
        os.makedirs(os.path.join(self.root, "step-1"))
        os.makedirs(os.path.join(self.root, "step-2"))

        self.assertEqual({"step-1", "step-2"}, set(self.storage.listdir(self.root)))

    def test_remove_deletes_a_populated_directory(self):
        directory = os.path.join(self.root, "step-1")
        os.makedirs(directory)
        with open(os.path.join(directory, ".metadata"), "wb"):
            pass

        self.storage.remove(directory)

        self.assertFalse(os.path.exists(directory))

    def test_reaches_remote_uris_through_fsspec(self):
        name = f"test-{uuid.uuid4().hex}"
        root = f"memory://{name}"
        memory_fs = fsspec.filesystem("memory")
        self.addCleanup(memory_fs.rm, f"/{name}", recursive=True)
        with fsspec.open(f"{root}/step-1/.metadata", "wb") as f:
            f.write(b"x")

        self.assertTrue(self.storage.isdir(f"{root}/step-1"))
        self.assertTrue(self.storage.isfile(f"{root}/step-1/.metadata"))
        self.assertEqual(["step-1"], self.storage.listdir(root))


class TestBaseCheckpointManagerTracing(unittest.TestCase):
    def _manager(self):
        manager = mock.Mock(spec=BaseCheckpointManager)
        manager._save.return_value = True
        manager.folder = "/checkpoint"
        # Set by __init__, so spec= does not cover them, but load() reads them.
        manager.initial_load_path = None
        manager.initial_load_in_hf = False
        manager.initial_load_in_hf_quantized = False
        # spec= turns this class attribute into a Mock, which load() treats as set.
        manager._resume_base_model_view = None
        manager.states = {}
        manager._storage = mock.Mock()
        manager._storage.isdir.return_value = True
        manager._create_checkpoint_id.return_value = "/checkpoint/step-10"
        manager._states_to_load.return_value = mock.sentinel.states
        return manager

    def test_save_and_load_trace_backend_hooks(self):
        events = []

        @contextmanager
        def trace_span(name):
            events.append(f"{name}_start")
            yield
            events.append(f"{name}_end")

        manager = self._manager()
        manager._save.side_effect = lambda *_args: events.append("save") or True
        manager._load_checkpoint.side_effect = lambda *_args, **_kwargs: events.append(
            "load"
        )

        with mock.patch.object(sl, "log_trace_span", side_effect=trace_span):
            self.assertTrue(BaseCheckpointManager.save(manager, curr_step=10))
            self.assertTrue(BaseCheckpointManager.load(manager, step=10))

        self.assertEqual(
            events,
            [
                "checkpoint_save_start",
                "save",
                "checkpoint_save_end",
                "checkpoint_load_start",
                "load",
                "checkpoint_load_end",
            ],
        )
        manager._save.assert_called_once_with(10, False)
        manager._load_checkpoint.assert_called_once_with(
            mock.sentinel.states,
            "/checkpoint/step-10",
            from_hf=False,
            from_quantized=False,
        )

    def test_public_save_and_load_disable_grad_before_backend_calls(self):
        manager = self._manager()
        grad_enabled = []
        manager._save.side_effect = (
            lambda *_args: grad_enabled.append(torch.is_grad_enabled()) or True
        )
        manager._load_checkpoint.side_effect = (
            lambda *_args, **_kwargs: grad_enabled.append(torch.is_grad_enabled())
        )

        BaseCheckpointManager.save(manager, curr_step=10)
        BaseCheckpointManager.load(manager, step=10)

        self.assertEqual([False, False], grad_enabled)


class TestShouldPurge(unittest.TestCase):
    """_should_purge lives on the base so every manager, and TorchFT's
    narrowing override, share one definition of who deletes checkpoints."""

    def _manager(self, *, keep_latest_k: int, folder_exists: bool = True):
        manager = CheckpointManager.__new__(CheckpointManager)
        manager.keep_latest_k = keep_latest_k
        manager.folder = "/checkpoint"
        manager._storage = mock.Mock()
        manager._storage.isdir.return_value = folder_exists
        return manager

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_rank_zero_with_retention_and_an_existing_folder_purges(self, _rank):
        self.assertTrue(self._manager(keep_latest_k=2)._should_purge())

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_retention_disabled_does_not_purge(self, _rank):
        self.assertFalse(self._manager(keep_latest_k=0)._should_purge())

    @mock.patch("torch.distributed.get_rank", return_value=1)
    def test_nonzero_rank_does_not_purge(self, _rank):
        self.assertFalse(self._manager(keep_latest_k=2)._should_purge())

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_absent_folder_does_not_purge(self, _rank):
        manager = self._manager(keep_latest_k=2, folder_exists=False)

        self.assertFalse(manager._should_purge())

        # Probed through the seam rather than the filesystem module, so a
        # manager on non-local storage asks its own backend.
        manager._storage.isdir.assert_called_once_with("/checkpoint")


class TestPurgeStaleCheckpoints(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

        self.manager = CheckpointManager.__new__(CheckpointManager)
        self.manager.keep_latest_k = 2
        self.manager.folder = self.root
        self.manager._storage = FilesystemCheckpointStorage()
        self.manager.purge_thread = mock.sentinel.purge_thread
        self.manager.purge_queue = mock.Mock()

    def _write_checkpoint(self, name, *, complete=True):
        path = os.path.join(self.root, name)
        os.makedirs(path)
        if complete:
            with open(os.path.join(path, ".metadata"), "wb"):
                pass

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_only_queues_stale_canonical_directories(self, _rank):
        self._write_checkpoint("step-1")
        self._write_checkpoint("step-2")
        self._write_checkpoint("step-100.backup")
        self._write_checkpoint("foo-step-101")
        self._write_checkpoint("step-0200")
        self._write_checkpoint("step-300", complete=False)

        self.manager._purge_stale_checkpoints(saving_step=400)

        self.assertEqual(
            [
                mock.call(os.path.join(self.root, "step-1")),
                mock.call(os.path.join(self.root, "step-300")),
            ],
            self.manager.purge_queue.put.call_args_list,
        )
        self.assertTrue(os.path.exists(os.path.join(self.root, "step-300")))


class TestSharedDiscoveryAndRetention(unittest.TestCase):
    """_find_load_step and _purge_stale_checkpoints live on the base; each
    manager supplies its resumable and completed-checkpoint predicates."""

    def _manager(self, *, keep_latest_k: int, entries: list[str]):
        manager = CheckpointManager.__new__(CheckpointManager)
        manager.keep_latest_k = keep_latest_k
        manager.folder = "/checkpoint"
        manager.purge_queue = queue_lib.Queue()
        manager.purge_thread = object()
        manager._storage = mock.Mock(spec=CheckpointStorage)
        manager._storage.isdir.return_value = True
        manager._storage.listdir.return_value = entries
        manager._storage.isfile.return_value = True
        return manager

    def _purged(self, manager) -> set[str]:
        purged = set()
        while not manager.purge_queue.empty():
            purged.add(manager.purge_queue.get_nowait())
        return purged

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_purge_reserves_a_slot_for_the_upcoming_save(self, _rank):
        manager = self._manager(keep_latest_k=2, entries=["step-1", "step-2", "step-3"])

        manager._purge_stale_checkpoints(saving_step=4)

        self.assertEqual(
            {"/checkpoint/step-1", "/checkpoint/step-2"},
            self._purged(manager),
        )

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_incomplete_directory_cannot_evict_a_valid_checkpoint(self, _rank):
        # An interrupted save leaves a step-N directory with no metadata. If it
        # occupied a slot it would push a checkpoint we can actually resume from
        # out of the retained set.
        manager = self._manager(keep_latest_k=2, entries=["step-1", "step-2", "step-3"])
        manager._storage.isfile.side_effect = lambda path: "step-3" not in path

        manager._purge_stale_checkpoints(saving_step=4)

        # k-1 valid ones stay (step-2), the incomplete step-3 is purged rather
        # than counted, and step-1 falls out normally.
        self.assertEqual(
            {"/checkpoint/step-1", "/checkpoint/step-3"},
            self._purged(manager),
        )
        manager._storage.remove.assert_not_called()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_abandoned_directories_are_queued_for_purge(self, _rank):
        manager = self._manager(keep_latest_k=2, entries=["step-1", "step-2"])
        manager._storage.isfile.return_value = False

        manager._purge_stale_checkpoints(saving_step=3)

        self.assertEqual(
            {"/checkpoint/step-1", "/checkpoint/step-2"},
            self._purged(manager),
        )
        manager._storage.remove.assert_not_called()

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_purge_keeps_exempt_checkpoints_outside_latest_k(self, _rank):
        manager = self._manager(
            keep_latest_k=2,
            entries=["step-1", "step-2", "step-3", "step-4", "step-5"],
        )
        manager.purge_exempt = CallableFunction.Config(
            fn=lambda step: step % 2 == 0
        ).build()

        manager._purge_stale_checkpoints(saving_step=6)

        self.assertEqual(
            {"/checkpoint/step-1", "/checkpoint/step-3"},
            self._purged(manager),
        )

    def test_parse_step_accepts_only_canonical_published_names(self):
        manager = CheckpointManager.__new__(CheckpointManager)

        self.assertEqual(0, manager._parse_step("step-0"))
        self.assertEqual(7, manager._parse_step("step-7"))
        for name in ("logs", "foo-step-9", "step-9.partial", "step-09"):
            with self.subTest(name=name):
                self.assertIsNone(manager._parse_step(name))

    @mock.patch("torch.distributed.get_rank", return_value=0)
    def test_purge_preserves_checkpoints_at_or_past_saving_step(self, _rank):
        # Directories at or past saving_step -- incomplete step-3 and step-5,
        # and valid step-4 -- may be rewritten by this save or a later one. A
        # background delete queued now could still be running then and remove
        # the new checkpoint, and step-4 must not take a keep_latest_k slot
        # from step-2.
        manager = self._manager(
            keep_latest_k=2,
            entries=["step-1", "step-2", "step-3", "step-4", "step-5"],
        )
        manager._storage.isfile.side_effect = (
            lambda path: "step-3" not in path and "step-5" not in path
        )

        manager._purge_stale_checkpoints(saving_step=3)

        self.assertEqual({"/checkpoint/step-1"}, self._purged(manager))
        manager._storage.remove.assert_not_called()

    def test_valid_checkpoint_accepts_dcp_or_hf_markers(self):
        manager = CheckpointManager.__new__(CheckpointManager)
        manager._storage = mock.Mock(spec=CheckpointStorage)

        for marker in (".metadata", "model.safetensors.index.json"):
            with self.subTest(marker=marker):
                manager._storage.isfile.side_effect = (
                    lambda path, marker=marker: path.endswith(marker)
                )
                self.assertTrue(manager._is_valid_checkpoint("/checkpoint/step-1"))

        manager._storage.isfile.side_effect = None
        manager._storage.isfile.return_value = False
        self.assertFalse(manager._is_valid_checkpoint("/checkpoint/step-1"))


class TestPurgeThread(unittest.TestCase):
    """A single failed deletion must not kill the daemon purge thread; otherwise
    keep_latest_k would silently stop purging for the rest of the run."""

    def test_survives_failed_delete(self):
        q: queue_lib.Queue[str | None] = queue_lib.Queue()
        q.put("fails")
        q.put("succeeds")
        q.put(None)
        q.put("ignored")

        calls: list[str] = []

        def rmtree(path):
            calls.append(path)
            if path == "fails":
                raise RuntimeError("transient backend error")

        purge_thread(q, rmtree)

        self.assertEqual(calls, ["fails", "succeeds"])


class TestModelWrapper(unittest.TestCase):
    """ModelWrapper.state_dict() must keep stable tensor storage across calls so
    the async pinned-memory stager (keyed by source storage) reuses its host
    buffers, while still reflecting current parameter values -- including for
    modules whose state_dict hooks emit freshly allocated tensors. CPU-only:
    checks storage identity and values, no actual staging.
    """

    def test_plain_param_cached_and_reflects_updates(self):
        class Plain(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(4))

        model = Plain()
        wrapper = ModelWrapper(model)

        sd1 = wrapper.state_dict()
        ptr = sd1["w"].untyped_storage().data_ptr()

        with torch.no_grad():
            model.w.fill_(2.0)

        sd2 = wrapper.state_dict()
        # Same dict and same storage; the cached view shares the parameter's
        # storage, so the update shows through with no copy.
        self.assertIs(sd2, sd1)
        self.assertEqual(sd2["w"].untyped_storage().data_ptr(), ptr)
        self.assertTrue(torch.all(sd2["w"] == 2.0))

    def test_hook_tensor_storage_stable_and_refreshed(self):
        class HookedModule(nn.Module):
            # Slice a non-leading dim so .contiguous() allocates new storage
            # disconnected from the parameter, mirroring DenseFeedForward's split.
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(4, 2, 3))
                self.register_state_dict_post_hook(self._split)

            @staticmethod
            def _split(module, state_dict, prefix, local_metadata):
                w = state_dict.pop(f"{prefix}w")
                state_dict[f"{prefix}a"] = w[:, 0].contiguous()
                state_dict[f"{prefix}b"] = w[:, 1].contiguous()

        model = HookedModule()
        wrapper = ModelWrapper(model)

        sd1 = wrapper.state_dict()
        self.assertIn("a", sd1)
        self.assertNotIn("w", sd1)
        ptr_a = sd1["a"].untyped_storage().data_ptr()
        self.assertTrue(torch.all(sd1["a"] == 0.0))

        with torch.no_grad():
            model.w.fill_(1.0)

        sd2 = wrapper.state_dict()
        # The storage object is reused (pinned staging buffers stay valid) ...
        self.assertEqual(sd2["a"].untyped_storage().data_ptr(), ptr_a)
        # ... and the in-place refresh picked up the updated parameter.
        self.assertTrue(torch.all(sd2["a"] == 1.0))

    def test_fsdp_unsharded_tensor_checkpoint(self):
        class FSDPWeight(_ShardedFSDPTensor):
            pass

        class WrappedBuffer(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w", FSDPWeight(torch.zeros(4)))

        model = WrappedBuffer()
        wrapper = ModelWrapper(model)
        state_dict = wrapper.state_dict()
        cached_weight = state_dict["w"]

        with torch.no_grad():
            model.w._tensor.fill_(2.0)

        refreshed = wrapper.state_dict()
        self.assertIs(refreshed, state_dict)
        self.assertIs(refreshed["w"], cached_weight)
        self.assertTrue(torch.all(refreshed["w"]._tensor == 2.0))

        wrapper.load_state_dict({"w": torch.full((4,), 3.0)})
        self.assertTrue(torch.all(model.w._tensor == 3.0))


class TestCheckpointManagerEMAResumeFlexibility(unittest.TestCase):
    """Exercises the real EMA + CheckpointManager save/load path (no dcp
    mocking) across combinations of ``ema`` being ``None`` vs. configured,
    differing between the save-time and resume-time run.

    Resuming with ``ema`` configured against a checkpoint that has no EMA
    state requires the caller to explicitly pass
    ``checkpoint.exclude_from_loading=["ema"]`` (matching how any other
    optional state is excluded) -- otherwise DCP raises its normal
    missing-key error. See test_missing_ema_without_exclude_raises below.
    """

    @classmethod
    def setUpClass(cls):
        cls._owns_pg = not dist.is_initialized()
        if cls._owns_pg:
            os.environ.setdefault("MASTER_ADDR", "localhost")
            os.environ.setdefault("MASTER_PORT", "29511")
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            dist.init_process_group(backend="gloo")

    @classmethod
    def tearDownClass(cls):
        if cls._owns_pg:
            dist.destroy_process_group()

    def setUp(self):
        self.base_temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.base_temp_dir, ignore_errors=True)

    def _build_manager(
        self,
        folder,
        model,
        *,
        with_ema,
        exclude_from_loading=(),
        initial_load_path=None,
        initial_load_model_only=True,
    ):
        ckpt_cfg = CheckpointManager.Config(
            async_mode="disabled",
            folder=folder,
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
            exclude_from_loading=list(exclude_from_loading),
            initial_load_path=initial_load_path,
            initial_load_model_only=initial_load_model_only,
        )
        ema = (
            EMA.Config(half_life_fractions=[0.05]).build(model_parts=[model])
            if with_ema
            else None
        )
        manager = CheckpointManager(
            config=ckpt_cfg,
            model_parts=[model],
            optimizers=FakeOptimizersContainer(),
            lr_schedulers=FakeLRSchedulersContainer(),
            ema=ema,
            extra_states={DATALOADER: FakeDataLoader()},
            sd_adapter=None,
            base_folder="",
        )
        return manager, ema

    def test_resume_with_ema_enabled_after_saving_with_ema_disabled(self):
        folder = os.path.join(self.base_temp_dir, "ckpt")
        model = nn.Linear(2, 2)
        manager, _ = self._build_manager(folder, model, with_ema=False)
        manager.save(curr_step=1)
        manager.close()

        model2 = nn.Linear(2, 2)
        with torch.no_grad():
            model2.weight.zero_()
            model2.bias.zero_()
        manager2, ema2 = self._build_manager(
            folder, model2, with_ema=True, exclude_from_loading=["ema"]
        )
        manager2.load(step=1)

        # No crash, and EMA cold-starts from the just-resumed model weights.
        self.assertTrue(torch.equal(model2.weight, model.weight))
        ema_weight = ema2.optimizers[0].state[model2.weight]["ema_params"][
            "half_life_0p05"
        ]
        self.assertTrue(torch.equal(ema_weight, model2.weight.detach()))
        manager2.close()

    def test_missing_ema_without_exclude_raises(self):
        """Resuming with EMA enabled against a checkpoint that has no EMA
        data raises DCP's normal missing-key error unless the caller
        explicitly excludes "ema" via exclude_from_loading."""
        folder = os.path.join(self.base_temp_dir, "ckpt")
        model = nn.Linear(2, 2)
        manager, _ = self._build_manager(folder, model, with_ema=False)
        manager.save(curr_step=1)
        manager.close()

        model2 = nn.Linear(2, 2)
        manager2, _ = self._build_manager(folder, model2, with_ema=True)
        # CheckpointException does not subclass Exception, so BaseException is
        # the only base that catches it -- but assert the type and the message
        # too, or a broken fixture (a missing folder, say) would also pass.
        with self.assertRaises(CheckpointException) as caught:
            manager2.load(step=1)
        self.assertIn("ema", str(caught.exception))
        manager2.close()

    def test_resume_with_ema_enabled_after_saving_with_ema_enabled(self):
        folder = os.path.join(self.base_temp_dir, "ckpt")
        model = nn.Linear(2, 2)
        manager, ema = self._build_manager(folder, model, with_ema=True)
        # step(1) would leave the EMA equal to the weights (decay is ~2**-20 at
        # the first firing), and a spurious reseed also sets EMA = weights, so
        # that value cannot tell the two apart. Use a sentinel no reseed can
        # produce: if the reseed fires on a normal resume -- silently
        # discarding the restored EMA -- this test fails.
        with torch.no_grad():
            for param_state in ema.optimizers[0].state.values():
                param_state["ema_params"]["half_life_0p05"].fill_(-31.5)
        saved_ema_weight = (
            ema.optimizers[0]
            .state[model.weight]["ema_params"]["half_life_0p05"]
            .clone()
        )
        manager.save(curr_step=1)
        manager.close()

        model2 = nn.Linear(2, 2)
        manager2, ema2 = self._build_manager(folder, model2, with_ema=True)
        manager2.load(step=1)

        ema_weight = ema2.optimizers[0].state[model2.weight]["ema_params"][
            "half_life_0p05"
        ]
        self.assertTrue(torch.allclose(ema_weight, saved_ema_weight))
        self.assertFalse(
            torch.allclose(ema_weight, model2.weight.detach()),
            "EMA was reseeded from the model weights on a normal resume",
        )
        manager2.close()

    def test_exclude_ema_honored_even_when_data_is_present(self):
        """Excluding "ema" via exclude_from_loading is honored
        unconditionally, even against a checkpoint that does have EMA data."""
        folder = os.path.join(self.base_temp_dir, "ckpt")
        model = nn.Linear(2, 2)
        manager, ema = self._build_manager(folder, model, with_ema=True)
        ema.step(1)
        manager.save(curr_step=1)
        manager.close()

        model2 = nn.Linear(2, 2)
        with torch.no_grad():
            model2.weight.fill_(9.0)
        manager2, ema2 = self._build_manager(
            folder, model2, with_ema=True, exclude_from_loading=["ema"]
        )
        manager2.load(step=1)

        # Cold-started from model2's own (unrelated) weights, not the saved
        # EMA value -- proves the checkpoint's real EMA data was never read.
        ema_weight = ema2.optimizers[0].state[model2.weight]["ema_params"][
            "half_life_0p05"
        ]
        self.assertTrue(torch.equal(ema_weight, model2.weight.detach()))
        manager2.close()

    def test_resume_with_ema_disabled_after_saving_with_ema_enabled(self):
        folder = os.path.join(self.base_temp_dir, "ckpt")
        model = nn.Linear(2, 2)
        manager, ema = self._build_manager(folder, model, with_ema=True)
        ema.step(1)
        manager.save(curr_step=1)
        manager.close()

        model2 = nn.Linear(2, 2)
        manager2, ema2 = self._build_manager(folder, model2, with_ema=False)
        manager2.load(step=1)  # must not crash; EMA state is simply never requested

        self.assertIsNone(ema2)
        # The real property: no "ema" key was requested from the checkpoint.
        from torchtitan.components.checkpointer import EMA as EMA_KEY

        self.assertNotIn(EMA_KEY, manager2.states)
        manager2.close()

    def test_partial_load_without_model_does_not_reseed_ema(self):
        """TorchFT heals a rejoining replica by loading only its per-replica
        dataloader state through the same _load_checkpoint. MODEL is absent
        there, so the reseed must not fire -- otherwise every replica heal
        would silently discard the EMA."""
        folder = os.path.join(self.base_temp_dir, "ckpt")
        model = nn.Linear(2, 2)
        manager, ema = self._build_manager(folder, model, with_ema=True)
        with torch.no_grad():
            for param_state in ema.optimizers[0].state.values():
                param_state["ema_params"]["half_life_0p05"].fill_(-31.5)
        manager.save(curr_step=1)
        sentinel = (
            ema.optimizers[0]
            .state[model.weight]["ema_params"]["half_life_0p05"]
            .clone()
        )

        # a dataloader-only load, exactly the shape of torchft's ft_states
        from torchtitan.components.checkpointer import DATALOADER

        checkpoint_id = manager._create_checkpoint_id(1)
        manager._load_checkpoint(
            {DATALOADER: manager.states[DATALOADER]},
            checkpoint_id,
            from_hf=False,
            from_quantized=False,
        )

        after = ema.optimizers[0].state[model.weight]["ema_params"]["half_life_0p05"]
        self.assertTrue(
            torch.equal(after, sentinel),
            "a load that did not include MODEL still reseeded the EMA",
        )
        manager.close()

    def test_model_only_load_reseeds_ema_from_loaded_weights(self):
        save_folder = os.path.join(self.base_temp_dir, "src_ckpt")
        model = nn.Linear(2, 2)
        with torch.no_grad():
            model.weight.fill_(7.0)
            model.bias.fill_(7.0)
        manager, _ = self._build_manager(save_folder, model, with_ema=False)
        manager.save(curr_step=1)
        manager.close()

        dest_folder = os.path.join(self.base_temp_dir, "dest_ckpt")  # never created
        model2 = nn.Linear(2, 2)  # random init != 7.0
        manager2, ema2 = self._build_manager(
            dest_folder,
            model2,
            with_ema=True,
            initial_load_path=os.path.join(save_folder, "step-1"),
            initial_load_model_only=True,
        )
        manager2.load()  # step=-1 default -> initial_load_path, model_only=True

        self.assertTrue(torch.equal(model2.weight, model.weight))
        ema_weight = ema2.optimizers[0].state[model2.weight]["ema_params"][
            "half_life_0p05"
        ]
        self.assertTrue(torch.equal(ema_weight, model2.weight.detach()))
        manager2.close()


class _TinyLoRA(nn.Module):
    """A frozen projection, a trained pretrained projection, an optional
    adapter, and a buffer."""

    def __init__(self, *, lora: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)
        self.proj.requires_grad_(False)
        self.vision = nn.Linear(2, 2)
        if lora:
            self.lora_a = nn.Linear(2, 2, bias=False)
        self.register_buffer("count", torch.rand(1))


class TestCheckpointManagerParamCheckpointTypeMap(unittest.TestCase):
    """Real CheckpointManager save/load with model_param_checkpoint_type_map
    (no dcp mocking)."""

    @classmethod
    def setUpClass(cls):
        cls._owns_pg = not dist.is_initialized()
        if cls._owns_pg:
            os.environ.setdefault("MASTER_ADDR", "localhost")
            os.environ.setdefault("MASTER_PORT", "29511")
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            dist.init_process_group(backend="gloo")

    @classmethod
    def tearDownClass(cls):
        if cls._owns_pg:
            dist.destroy_process_group()

    def setUp(self):
        self.base_temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base_temp_dir, ignore_errors=True)

    def _build_manager(
        self,
        folder,
        model,
        *,
        param_checkpoint_type=None,
        initial_load_path=None,
        initial_load_model_only=True,
    ):
        config = CheckpointManager.Config(
            folder=folder,
            interval=1,
            keep_latest_k=0,
            last_save_model_only=False,
            initial_load_path=initial_load_path,
            initial_load_model_only=initial_load_model_only,
        )
        # Set after construction, as recipes do.
        if param_checkpoint_type is not None:
            config.model_param_checkpoint_type_map = CallableFunction.Config(
                fn=param_checkpoint_type
            )
        return CheckpointManager(
            config=config,
            model_parts=[model],
            optimizers=FakeOptimizersContainer(),
            lr_schedulers=FakeLRSchedulersContainer(),
            ema=None,
            extra_states={DATALOADER: FakeDataLoader()},
            sd_adapter=None,
            base_folder=self.base_temp_dir,
        )

    def test_resume_reads_base_then_checkpoint(self):
        # A native base without LoRA keys.
        base_model = _TinyLoRA(lora=False)
        manager = self._build_manager("base", base_model)
        manager.save(curr_step=0, last_step=True)
        manager.close()
        base = os.path.join(self.base_temp_dir, "base", "step-0")

        location = LoRATransform(trainable_modules=["vision"]).param_checkpoint_type
        model = _TinyLoRA()
        lora_init = model.lora_a.weight.clone()
        manager = self._build_manager(
            "run", model, param_checkpoint_type=location, initial_load_path=base
        )
        # A fresh start reads the "base" and "checkpoint" params and buffers
        # from the base; the "new" adapter keeps its initial value.
        self.assertTrue(manager.load())
        self.assertTrue(torch.equal(model.proj.weight, base_model.proj.weight))
        self.assertTrue(torch.equal(model.vision.weight, base_model.vision.weight))
        self.assertTrue(torch.equal(model.count, base_model.count))
        self.assertTrue(torch.equal(model.lora_a.weight, lora_init))
        with torch.no_grad():
            model.vision.weight.add_(1.0)
            model.lora_a.weight.add_(1.0)
            model.count.add_(1.0)
        manager.save(curr_step=1)
        manager.close()
        step_1 = os.path.join(self.base_temp_dir, "run", "step-1")
        reader = dist_checkpoint.FileSystemReader(step_1)
        keys = set(reader.read_metadata().state_dict_metadata)
        self.assertLessEqual(
            {"vision.weight", "vision.bias", "lora_a.weight", "count"}, keys
        )
        self.assertFalse({"proj.weight", "proj.bias"} & keys)

        resumed = _TinyLoRA()
        manager = self._build_manager(
            "run", resumed, param_checkpoint_type=location, initial_load_path=base
        )
        self.assertTrue(manager.load())
        self.assertTrue(torch.equal(resumed.proj.weight, base_model.proj.weight))
        self.assertTrue(torch.equal(resumed.proj.bias, base_model.proj.bias))
        self.assertTrue(torch.equal(resumed.vision.weight, model.vision.weight))
        self.assertTrue(torch.equal(resumed.lora_a.weight, model.lora_a.weight))
        self.assertTrue(torch.equal(resumed.count, model.count))
        manager.close()

    def test_invalid_param_checkpoint_type_map_raises(self):
        with self.assertRaisesRegex(ValueError, "requires initial_load_path"):
            self._build_manager(
                "run",
                _TinyLoRA(),
                param_checkpoint_type=lambda key: ParamCheckpointType.NEW,
            )
        with self.assertRaisesRegex(ValueError, "requires initial_load_model_only"):
            self._build_manager(
                "run",
                _TinyLoRA(),
                param_checkpoint_type=lambda key: ParamCheckpointType.NEW,
                initial_load_path="/base",
                initial_load_model_only=False,
            )
        with self.assertRaisesRegex(
            ValueError, r"trainable parameters in BASE.*lora_a\.weight"
        ):
            self._build_manager(
                "run",
                _TinyLoRA(),
                param_checkpoint_type=lambda key: ParamCheckpointType.BASE,
                initial_load_path="/base",
            )
        # A step-0 seed in the folder holds the init, not the base, so it must
        # not override the base.
        for folder in ("base", "seeded"):
            manager = self._build_manager(folder, _TinyLoRA())
            manager.save(curr_step=0, last_step=True)
            manager.close()
        manager = self._build_manager(
            "seeded",
            _TinyLoRA(),
            param_checkpoint_type=lambda key: ParamCheckpointType.NEW,
            initial_load_path=os.path.join(self.base_temp_dir, "base", "step-0"),
        )
        with self.assertRaisesRegex(ValueError, "cannot load a step-0 seed"):
            manager.load()
        manager.close()


class TestCheckpointManagerGlooProcessGroup(unittest.TestCase):
    def test_sync_save_and_load_process_group_round_trip(self):
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo", store=dist.HashStore(), rank=0, world_size=1
            )
            self.addCleanup(dist.destroy_process_group)

        with tempfile.TemporaryDirectory() as root:
            sd_adapter = mock.Mock()
            sd_adapter.to_hf.side_effect = lambda sd, **_kw: {"hf.weight": sd["weight"]}
            sd_adapter.from_hf.side_effect = lambda sd, **_kw: {
                "weight": sd["hf.weight"]
            }
            sd_adapter.fqn_to_index_mapping = {"hf.weight": 1}
            sd_adapter.get_hf_storage_reader.side_effect = (
                lambda path, _quantized: dist_checkpoint.HuggingFaceStorageReader(path)
            )

            for async_mode, expect_pg in (("async", True), ("disabled", False)):
                with self.subTest(async_mode=async_mode):
                    model = nn.Linear(3, 2, bias=False)
                    with torch.no_grad():
                        model.weight.fill_(42.0)

                    with mock.patch.object(
                        dist, "new_group", wraps=dist.new_group
                    ) as wrapped_new_group:
                        manager = CheckpointManager(
                            CheckpointManager.Config(
                                async_mode=async_mode,
                                folder=os.path.join(root, async_mode),
                                interval=1,
                                keep_latest_k=0,
                                last_save_model_only=False,
                            ),
                            model_parts=[model],
                            optimizers=FakeOptimizersContainer(),
                            lr_schedulers=FakeLRSchedulersContainer(),
                            ema=None,
                            extra_states={},
                            sd_adapter=sd_adapter,
                        )
                    if manager.pg is not None:
                        self.addCleanup(dist.destroy_process_group, manager.pg)
                    self.addCleanup(manager.close)

                    if expect_pg:
                        wrapped_new_group.assert_called_once_with(backend="gloo")
                        self.assertIsNotNone(manager.pg)
                        self.assertEqual(dist.get_backend(manager.pg), "gloo")
                    else:
                        wrapped_new_group.assert_not_called()
                        self.assertIsNone(manager.pg)

                    hf_dir = os.path.join(root, async_mode, "hf")
                    with (
                        mock.patch.object(
                            dist_checkpoint, "save", wraps=dist_checkpoint.save
                        ) as wrapped_save,
                        mock.patch.object(
                            dcp_module,
                            "consolidate_safetensors_files_on_every_rank",
                            wraps=dcp_module.consolidate_safetensors_files_on_every_rank,
                        ) as wrapped_consolidate,
                    ):
                        manager.save(curr_step=1, last_step=True)
                        manager.dcp_save(
                            model.state_dict(),
                            hf_dir,
                            AsyncMode.DISABLED,
                            to_hf=True,
                        )
                        self.assertEqual(wrapped_save.call_count, 2)
                        for call in wrapped_save.call_args_list:
                            self.assertIs(call.kwargs["process_group"], manager.pg)
                        wrapped_consolidate.assert_called_once()
                        self.assertIs(
                            wrapped_consolidate.call_args.kwargs["process_group"],
                            manager.pg,
                        )

                    with mock.patch.object(
                        dist_checkpoint, "load", wraps=dist_checkpoint.load
                    ) as wrapped_load:
                        with torch.no_grad():
                            model.weight.zero_()
                        self.assertTrue(manager.load(step=1))
                        self.assertTrue(
                            torch.equal(
                                model.weight, torch.full_like(model.weight, 42.0)
                            )
                        )

                        with torch.no_grad():
                            model.weight.zero_()
                        manager._load_checkpoint(
                            {MODEL: manager.states[MODEL]},
                            hf_dir,
                            from_hf=True,
                            from_quantized=False,
                        )
                        self.assertTrue(
                            torch.equal(
                                model.weight, torch.full_like(model.weight, 42.0)
                            )
                        )
                        self.assertEqual(wrapped_load.call_count, 2)
                        for call in wrapped_load.call_args_list:
                            self.assertIs(call.kwargs["process_group"], manager.pg)


if __name__ == "__main__":
    unittest.main()
