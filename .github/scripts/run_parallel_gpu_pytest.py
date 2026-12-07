#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run single-GPU pytest files sharded by test class across an N-GPU runner.

Usage:
    python .github/scripts/run_parallel_gpu_pytest.py --ngpu 8 file1.py [file2.py ...]

Dynamically collects all pytest items via pytest's collection hook (no stdout
parsing, so warnings or newly added classes cannot break or be skipped),
preflights GPU availability, and dispatches each `file::Class` (or top-level
`file::func`) unit to a dedicated single GPU (`CUDA_VISIBLE_DEVICES=i`) with
isolated Inductor/Triton caches, `-p no:cacheprovider`, and live prefixed logs.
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
    """Fail fast if fewer than `ngpu` CUDA devices are visible to this runner."""
    import torch

    visible = torch.cuda.device_count()
    if visible < ngpu:
        raise SystemExit(
            f"Requested --ngpu {ngpu}, but only {visible} CUDA device(s) are visible"
        )


def _collect_units(targets: list[str]) -> list[str]:
    """Collect unique `file::Class` / `file::func` units via pytest hook."""
    for target in targets:
        if "::" in target or not os.path.isfile(target):
            raise SystemExit(
                f"Expected a pytest test file path (no '::' node IDs or dirs), got: {target}"
            )

    collector_code = """
import json, sys, pytest

out_path = sys.argv[1]
target = sys.argv[2]
units = []
seen = set()

class _Collector:
    def pytest_collection_modifyitems(self, items):
        for item in items:
            # Group methods under their class (`target::Class`); for top-level
            # functions use `item.originalname` (no parametrize suffix).
            member = item.cls.__name__ if item.cls is not None else item.originalname
            unit = f"{target}::{member}"
            if unit not in seen:
                seen.add(unit)
                units.append(unit)

rc = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", target], plugins=[_Collector()])
if rc != 0:
    raise SystemExit(rc)
with open(out_path, "w") as f:
    json.dump(units, f)
"""
    units: list[str] = []
    seen_all: set[str] = set()
    for target in targets:
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as tf:
            out_path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, "-c", collector_code, out_path, target],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                sys.stderr.write(proc.stdout)
                sys.stderr.write(proc.stderr)
                raise SystemExit(
                    f"pytest collection failed for {target} (rc={proc.returncode})"
                )
            with open(out_path) as f:
                for u in json.load(f):
                    if u not in seen_all:
                        seen_all.add(u)
                        units.append(u)
        finally:
            if os.path.exists(out_path):
                os.unlink(out_path)

    if not units:
        raise SystemExit(f"No pytest units collected for targets: {targets}")
    return units


def _run_worker(
    name: str,
    gpu_id: int,
    unit: str,
    cache_root: str,
) -> tuple[str, int, float]:
    safe = name.replace("/", "_").replace(":", "_")
    cdir = os.path.join(cache_root, safe)
    inductor_dir = os.path.join(cdir, "inductor")
    triton_dir = os.path.join(cdir, "triton")
    os.makedirs(inductor_dir, exist_ok=True)
    os.makedirs(triton_dir, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
    env["TRITON_CACHE_DIR"] = triton_dir
    env["PYTHONUNBUFFERED"] = "1"
    existing_addopts = env.get("PYTEST_ADDOPTS", "").strip()
    if "no:cacheprovider" not in existing_addopts:
        env["PYTEST_ADDOPTS"] = f"{existing_addopts} -p no:cacheprovider".strip()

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
        default=8,
        help="Number of GPUs to shard 1-GPU test units across (default: 8).",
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

    base_tmp = os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()
    gpu_pool: queue.Queue[int] = queue.Queue()
    for i in range(args.ngpu):
        gpu_pool.put(i)

    with tempfile.TemporaryDirectory(
        prefix="parallel_gpu_pytest_", dir=base_tmp
    ) as cache_root:

        def _run_unit(unit: str) -> tuple[str, int, float]:
            gid = gpu_pool.get()
            try:
                short = unit.split("::", 1)[1]
                return _run_worker(f"gpu{gid}:{short}", gid, unit, cache_root)
            finally:
                gpu_pool.put(gid)

        with ThreadPoolExecutor(max_workers=min(args.ngpu, len(units))) as pool:
            futs = [pool.submit(_run_unit, u) for u in units]
            results = [f.result() for f in futs]

    failed = [r for r in results if r[1] != 0]
    _log("summary", "Per-worker results:")
    for name, rc, elapsed in sorted(results, key=lambda x: -x[2]):
        _log("summary", f"  {elapsed:6.1f}s  rc={rc}  {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
