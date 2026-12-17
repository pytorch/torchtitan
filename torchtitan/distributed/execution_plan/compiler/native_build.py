# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""C++20 native builder and content-addressed disk cache for execution plan binaries.

Purpose and Design Rationale
----------------------------
Compiles both the unified lifetime-scoped GPU memory pool (`csrc/unified_pool.cpp`) and
Rust-generated native execution plans (`ep_plan_<hash>.cpp`) into optimized C++20 shared
libraries (`-O3 -std=c++20 -march=native -shared -fPIC`) directly against Python C-API
headers and CUDA Runtime (`libcudart`). All artifacts are content-addressed by SHA-256
and atomically installed via temporary file + ``os.replace`` so concurrent `torchrun`
ranks safely share one cache directory without corruption.

Any missing compiler, missing CUDA header, or compilation failure raises ``RuntimeError``
immediately with full compiler diagnostics (zero silent fallback).

Public API Overview
-------------------
- ``CudaToolchainPaths``: Immutable container holding `python_include`, `cuda_include`,
  `cuda_lib`, and `csrc_dir`.
- ``resolve_cuda_toolchain()``: Resolve CUDA include/lib paths from `CUDA_HOME`,
  installed `nvidia.cu13` / `nvidia.cuda_runtime` wheels, or `/usr/local/cuda`.
- ``build_unified_pool_so(cache_dir, cxx_compiler)``: Compile and cache
  `ep_unified_pool_<hash>.so` and return its absolute path.
- ``build_native_plan_so(source_code, module_name, cache_dir, cxx_compiler)``: Compile
  and cache a Rust-generated C++20 plan module `.so`.
- ``load_native_extension(module_name, so_path)``: Load a compiled Python C-API `.so`
  module via ``importlib``.
- ``compile_and_load_plan_module(graph, topology, compiled_plan_json, compile_policy)``:
  End-to-end Rust codegen -> C++20 build -> loaded native plan module.

Example
-------
>>> from torchtitan.distributed.execution_plan.compiler.native_build import CudaToolchainPaths
>>> isinstance(CudaToolchainPaths, type)
True
"""

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from torchtitan.distributed.execution_plan.config import CompilePolicyConfig
from torchtitan.distributed.execution_plan.ir import (
    ClusterTopology,
    TaskGraph,
    load_rust_core,
)
from torchtitan.distributed.execution_plan.schema.codec import load_proto_codec


@dataclass(frozen=True, slots=True)
class CudaToolchainPaths:
    """Resolved include and library directories for C++20 + CUDA Runtime builds."""

    python_include: Path
    cuda_include: Path
    cuda_lib: Path
    csrc_dir: Path


def _candidate_cuda_roots() -> list[Path]:
    roots: list[Path] = []
    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home:
        roots.append(Path(env_home))

    for pkg_name in ("nvidia.cu13", "nvidia.cuda_runtime", "nvidia.cu12"):
        spec = importlib.util.find_spec(pkg_name)
        if spec is not None and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                roots.append(Path(loc))

    roots.append(Path("/usr/local/cuda"))
    return roots


def resolve_cuda_toolchain() -> CudaToolchainPaths:
    """Locate `Python.h`, `cuda_runtime.h`, and `libcudart.so`, raising loudly if missing."""
    py_inc_raw = sysconfig.get_path("include")
    if not py_inc_raw or not (Path(py_inc_raw) / "Python.h").is_file():
        raise RuntimeError(
            f"Python C-API header Python.h not found under {py_inc_raw!r}."
        )
    py_inc = Path(py_inc_raw)

    cuda_inc: Path | None = None
    cuda_lib: Path | None = None
    for root in _candidate_cuda_roots():
        inc_cand = root / "include"
        if cuda_inc is None and (inc_cand / "cuda_runtime.h").is_file():
            cuda_inc = inc_cand
        for lib_sub in ("lib", "lib64"):
            lib_cand = root / lib_sub
            if cuda_lib is None and (
                (lib_cand / "libcudart.so").exists()
                or any(lib_cand.glob("libcudart.so.*"))
            ):
                cuda_lib = lib_cand

    if cuda_inc is None or cuda_lib is None:
        raise RuntimeError(
            "Unable to locate CUDA headers (cuda_runtime.h) and libcudart.so. "
            "Set CUDA_HOME or install nvidia-cuda-runtime / nvidia-cu13."
        )

    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    if not (csrc_dir / "runtime_abi.h").is_file():
        raise RuntimeError(f"Missing runtime ABI header at {csrc_dir / 'runtime_abi.h'}.")

    return CudaToolchainPaths(
        python_include=py_inc,
        cuda_include=cuda_inc,
        cuda_lib=cuda_lib,
        csrc_dir=csrc_dir,
    )


def _find_cudart_link_arg(cuda_lib: Path) -> str:
    direct = cuda_lib / "libcudart.so"
    if direct.exists():
        return "-lcudart"
    versioned = sorted(cuda_lib.glob("libcudart.so.*"))
    if versioned:
        return f"-l:{versioned[0].name}"
    raise RuntimeError(f"No libcudart shared library found in {cuda_lib}.")


def _run_cxx_compile(
    *,
    cxx_compiler: str,
    src_path: Path,
    out_so_path: Path,
    toolchain: CudaToolchainPaths,
    link_python_headers: bool,
) -> Path:
    if shutil.which(cxx_compiler) is None and not Path(cxx_compiler).is_file():
        raise RuntimeError(
            f"C++20 compiler {cxx_compiler!r} not found on PATH."
        )

    out_so_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = out_so_path.with_name(f"{out_so_path.name}.tmp.{os.getpid()}")
    cudart_arg = _find_cudart_link_arg(toolchain.cuda_lib)

    cmd = [
        cxx_compiler,
        "-O3",
        "-std=c++20",
        "-march=native",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-function",
        f"-I{toolchain.csrc_dir}",
        f"-I{toolchain.cuda_include}",
    ]
    if link_python_headers:
        cmd.append(f"-I{toolchain.python_include}")
    cmd.extend(
        [
            str(src_path),
            f"-L{toolchain.cuda_lib}",
            f"-Wl,-rpath,{toolchain.cuda_lib}",
            cudart_arg,
            "-ldl",
            "-lpthread",
            "-o",
            str(tmp_so),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if tmp_so.exists():
            tmp_so.unlink()
        raise RuntimeError(
            f"Native C++20 compilation failed (exit {proc.returncode}):\n"
            f"Command: {' '.join(cmd)}\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )

    os.replace(tmp_so, out_so_path)
    return out_so_path


def build_unified_pool_so(
    cache_dir: str | Path,
    cxx_compiler: str = "g++",
) -> Path:
    """Compile and cache `ep_unified_pool.so` from `csrc/unified_pool.cpp`."""
    toolchain = resolve_cuda_toolchain()
    abi_src = (toolchain.csrc_dir / "runtime_abi.h").read_bytes()
    pool_src = (toolchain.csrc_dir / "unified_pool.cpp").read_bytes()
    digest = hashlib.sha256(abi_src + pool_src + cxx_compiler.encode("utf-8")).hexdigest()[:16]

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"ep_unified_pool_{digest}.so"
    if so_path.is_file():
        return so_path

    return _run_cxx_compile(
        cxx_compiler=cxx_compiler,
        src_path=toolchain.csrc_dir / "unified_pool.cpp",
        out_so_path=so_path,
        toolchain=toolchain,
        link_python_headers=False,
    )


def build_native_plan_so(
    source_code: str,
    module_name: str,
    cache_dir: str | Path,
    cxx_compiler: str = "g++",
) -> Path:
    """Compile and cache a Rust-generated C++20 execution plan `.so`."""
    toolchain = resolve_cuda_toolchain()
    src_hash = hashlib.sha256(
        source_code.encode("utf-8") + cxx_compiler.encode("utf-8")
    ).hexdigest()[:16]

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"{module_name}_{src_hash}.so"
    if so_path.is_file():
        return so_path

    src_path = out_dir / f"{module_name}_{src_hash}.{os.getpid()}.cpp"
    src_path.write_text(source_code, encoding="utf-8")
    try:
        return _run_cxx_compile(
            cxx_compiler=cxx_compiler,
            src_path=src_path,
            out_so_path=so_path,
            toolchain=toolchain,
            link_python_headers=True,
        )
    finally:
        if src_path.exists():
            src_path.unlink()


def load_native_extension(module_name: str, so_path: str | Path) -> ModuleType:
    """Load a compiled Python C-API `.so` extension module by exact entry symbol name."""
    path_str = str(Path(so_path).resolve())
    loader = importlib.machinery.ExtensionFileLoader(module_name, path_str)
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None:
        raise RuntimeError(
            f"Failed to construct module spec for native extension {module_name} at {path_str}."
        )
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    sys.modules[module_name] = mod
    return mod


def compile_and_load_plan_module(
    graph: TaskGraph,
    topology: ClusterTopology,
    compiled_plan_json: str | None = None,
    compile_policy: CompilePolicyConfig | None = None,
    *,
    compiled_plan: dict[str, Any] | None = None,
) -> tuple[ModuleType, Path, dict[str, Any]]:
    """Generate C++20 source via Rust ``CppAotCodegenBackend``, compile ``.so``, and load it.

    Uses strongly-typed binary Protobuf transport (``generate_cpp_plan_source_pb``) when
    ``compiled_plan`` is provided (the primary V3 path), while still supporting legacy
    JSON callers passing ``compiled_plan_json``.
    """
    if compile_policy is None:
        raise ValueError("compile_policy must be provided.")
    core = load_rust_core()
    if compiled_plan is not None:
        codec = load_proto_codec()
        source_code = str(
            core.generate_cpp_plan_source_pb(
                codec.encode_task_graph(graph),
                codec.encode_topology(topology),
                codec.encode_compiled_plan(compiled_plan),
            )
        )
        m = re.search(r"PyInit_([A-Za-z0-9_]+)\s*\(", source_code)
        if m is None:
            raise RuntimeError("Generated C++ plan source missing PyInit_<module> symbol.")
        module_name = m.group(1)
        artifact: dict[str, Any] = {
            "entry_symbol": f"PyInit_{module_name}",
            "source_code": source_code,
        }
    else:
        if compiled_plan_json is None:
            raise ValueError("Either compiled_plan or compiled_plan_json must be provided.")
        artifact_json = core.generate_native_plan_code(
            graph.to_json(),
            topology.to_json(),
            compiled_plan_json,
        )
        artifact = json.loads(artifact_json)
        entry_symbol = str(artifact["entry_symbol"])
        if not entry_symbol.startswith("PyInit_"):
            raise RuntimeError(f"Invalid native extension entry symbol: {entry_symbol!r}.")
        module_name = entry_symbol[len("PyInit_") :]
        source_code = str(artifact["source_code"])

    so_path = build_native_plan_so(
        source_code=source_code,
        module_name=module_name,
        cache_dir=compile_policy.artifact_cache_dir,
        cxx_compiler=compile_policy.cxx_compiler,
    )
    mod = load_native_extension(module_name, so_path)
    return mod, so_path, artifact
