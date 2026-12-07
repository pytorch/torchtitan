#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run 1-GPU GraphTrainer pytest files sharded by class across an N-GPU runner.

Usage:
    python -m torchtitan.experiments.graph_trainer.tests.run_parallel_pytest \
        --ngpu 8 file1.py [file2.py ...]

Preflights CUDA device availability, dynamically collects all test classes (or
top-level functions) in a single pytest collection subprocess, and runs each
unit on a dedicated GPU (``CUDA_VISIBLE_DEVICES=i``) sharing the node's warm
Inductor/Triton caches with live prefixed output.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

_PRINT_LOCK = threading.Lock()


def _log(prefix: str, line: str) -> None:
    with _PRINT_LOCK:
        sys.stdout.write(f"[{prefix}] {line}")
        if not line.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()


def _preflight_gpus(ngpu: int) -> None:
    """Fail fast if fewer than ``ngpu`` CUDA devices are visible."""
    import torch

    visible = torch.cuda.device_count()
    if visible < ngpu:
        raise SystemExit(
            f"Requested --ngpu {ngpu}, but only {visible} CUDA device(s) are visible"
        )


def _collect_units(targets: list[str]) -> list[str]:
    """Collect unique ``file::Class`` / ``file::func`` units in one subprocess."""
    for target in targets:
        if "::" in target or not os.path.isfile(target):
            raise SystemExit(
                f"Expected a pytest test file path (no '::' node IDs or dirs), got: {target}"
            )

    collector_code = """
import json, sys, pytest

out_path = sys.argv[1]
targets = sys.argv[2:]
units = []
seen = set()

class _Collector:
    def pytest_collection_modifyitems(self, items):
        for item in items:
            # Group methods under their class (`file::Class`); for top-level
            # functions strip any parametrize suffix via `item.originalname`.
            member = item.cls.__name__ if item.cls is not None else item.originalname
            unit = f"{item.path}::{member}"
            if unit not in seen:
                seen.add(unit)
                units.append(unit)

rc = pytest.main(["--collect-only", "-q", *targets], plugins=[_Collector()])
if rc != 0:
    raise SystemExit(rc)
with open(out_path, "w") as f:
    json.dump(units, f)
"""
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as tf:
        out_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-c", collector_code, out_path, *targets],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(f"pytest collection failed (rc={proc.returncode})")
        with open(out_path) as f:
            units: list[str] = json.load(f)
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)

    if not units:
        raise SystemExit(f"No pytest units collected for targets: {targets}")
    return units


def _run_worker(name: str, gpu_id: int, unit: str) -> tuple[str, int, float]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"

    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-m", "pytest", unit, "-v"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _log(name, line)
    rc = proc.wait()
    elapsed = time.monotonic() - t0
    _log(name, f"===== finished (rc={rc}, {elapsed:.1f}s, GPU={gpu_id}) =====")
    return name, rc, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ngpu",
        type=int,
        required=True,
        help="Number of GPUs to shard 1-GPU test units across.",
    )
    parser.add_argument(
        "targets",
        nargs="+",
        help="Pytest test file paths containing 1-GPU tests.",
    )
    args = parser.parse_args()

    if args.ngpu < 1:
        parser.error("--ngpu must be >= 1")

    _preflight_gpus(args.ngpu)
    units = _collect_units(args.targets)
    _log("runner", f"Collected {len(units)} units across {args.ngpu} GPUs: {units}")

    gpu_pool: queue.Queue[int] = queue.Queue()
    for i in range(args.ngpu):
        gpu_pool.put(i)

    def _run_unit(unit: str) -> tuple[str, int, float]:
        gid = gpu_pool.get()
        try:
            short = unit.split("::", 1)[1]
            return _run_worker(f"gpu{gid}:{short}", gid, unit)
        finally:
            gpu_pool.put(gid)

    with ThreadPoolExecutor(max_workers=min(args.ngpu, len(units))) as pool:
        results = [f.result() for f in [pool.submit(_run_unit, u) for u in units]]

    failed = [r for r in results if r[1] != 0]
    _log("summary", "Per-worker results:")
    for name, rc, elapsed in sorted(results, key=lambda x: -x[2]):
        _log("summary", f"  {elapsed:6.1f}s  rc={rc}  {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
