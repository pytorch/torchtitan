# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pin each pytest-xdist worker to one GPU when GraphTrainer tests run with -n."""

import os

import pytest

# Run at import time (before test modules import torch/initialize CUDA) so each
# xdist worker sees only its assigned GPU. Multi-GPU files invoked without -n
# never set PYTEST_XDIST_WORKER and are unaffected.
_worker = os.environ.get("PYTEST_XDIST_WORKER")
if _worker is not None and _worker.startswith("gw") and _worker[2:].isdigit():
    _idx = int(_worker[2:])
    _parent_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if _parent_cvd:
        _devices = [d.strip() for d in _parent_cvd.split(",") if d.strip()]
        if _idx >= len(_devices):
            raise pytest.UsageError(
                f"Worker {_worker} requested GPU index {_idx}, "
                f"but CUDA_VISIBLE_DEVICES={_parent_cvd!r} has only {len(_devices)} device(s)"
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = _devices[_idx]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(_idx)


def pytest_configure(config: pytest.Config) -> None:
    if os.environ.get("PYTEST_XDIST_WORKER") is not None:
        return
    numprocesses = getattr(config.option, "numprocesses", None)
    if not isinstance(numprocesses, int) or numprocesses <= 0:
        return
    import torch

    visible = torch.cuda.device_count()
    if visible < numprocesses:
        raise pytest.UsageError(
            f"Requested -n {numprocesses}, but only {visible} CUDA device(s) are visible"
        )
