# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.checkpoint.api import CheckpointException

from torchtitan.components.checkpointer.load_metadata import load_metadata_group


def _check_load(rank: int, path: Path, backend: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=(path / "store").as_uri(),
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
    )
    try:
        if backend == "nccl_rma" and not dist._supports_window():
            if rank == 0:
                (path / "unsupported").touch()
            return
        checkpoint = path / "checkpoint"
        if rank == 0:
            dcp.save(
                {"weight": torch.arange(7)}, checkpoint_id=checkpoint, no_dist=True
            )
        dist.barrier()
        windows: list[mock.Mock] = []
        new_window = getattr(dist, "_new_window", None)

        def observe_window(*args):
            window = mock.Mock(wraps=new_window(*args))
            windows.append(window)
            return window

        with (
            mock.patch.object(dist, "_new_window", observe_window, create=True),
            load_metadata_group(backend) as group,
        ):
            assert group is not None
            if backend == "nccl_rma":
                # More than one window slot, an unaligned tail and unequal plan sizes.
                payload = bytes([rank + 1]) * (2 * 1024 * 1024 + 3 - rank)
                plans = [None, None] if rank == 1 else None
                dist.gather_object(payload, plans, dst=1, group=group)
                reply = [None]
                dist.scatter_object_list(reply, plans, src=1, group=group)
                assert reply[0] == payload
                windows[0].reset_mock()
            state = {"weight": torch.full((7,), -1, device="cuda", dtype=torch.long)}
            dcp.load(state, checkpoint_id=checkpoint, process_group=group)
            torch.testing.assert_close(state["weight"].cpu(), torch.arange(7))
            if backend == "nccl_rma":
                # Check DCP itself used real one-sided operations on this window.
                assert len(windows) == 1
                assert any(
                    call.args[0].numel() > 8 for call in windows[0].put.call_args_list
                )
                windows[0].wait_signal.assert_called()
                windows.clear()
        with pytest.raises(CheckpointException), load_metadata_group(backend) as group:
            dcp.load(state, checkpoint_id=path / "missing", process_group=group)
        # Destroying either load group must leave the training group usable.
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.multi_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
@pytest.mark.parametrize("backend", ["gloo", "nccl_rma"])
def test_checkpoint_load_metadata(tmp_path, backend):
    if backend == "nccl_rma" and (
        not hasattr(dist, "_supports_window") or torch.cuda.nccl.version() < (2, 29)
    ):
        pytest.skip("requires NCCL windows")
    if backend == "nccl_rma" and not torch.cuda.can_device_access_peer(0, 1):
        pytest.skip("requires a GPU pair with peer access for the local RMA test")
    mp.spawn(_check_load, args=(tmp_path, backend), nprocs=2)
    if (tmp_path / "unsupported").exists():
        pytest.skip("the active process group does not support NCCL windows")
