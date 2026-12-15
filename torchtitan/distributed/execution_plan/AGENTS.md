# Engineering Principles for ExecutionPlan (Python and C++/CUDA)

These rules govern every file under `torchtitan/distributed/execution_plan/` and complement `rust/execution_plan_core/AGENTS.md`.

## 1. Measurement Over Assumptions
- Never hardcode hardware microarchitecture assumptions (SM partition formulas, PCIe switch trees, fixed recompute multipliers, or analytical communication scaling constants).
- All execution latencies, recomputation deltas, transfer curves, and GPU clock-timed overlap slowdowns flow through `MeasurementOracle` using real streaming-captured activations and content-addressed disk caching.

## 2. No Fallbacks and Top-Level Imports Only
- Place all `import` statements strictly at the top of every Python file. Never import inside functions or conditional branches, and never wrap imports in `try/except`.
- Never silently switch to a fallback runtime, fallback communication backend, or eager fallback when an environment tool or package is absent. Validate requirements explicitly and fail loudly with `ValueError` or `RuntimeError`.
- Separate mutually exclusive backends (for example `ep_nccl.py` and `ep_deepep.py`) into distinct modules selected explicitly by configuration.

## 3. Minimal, Cleanly Abstracted Code
- Keep every module concise, single-responsibility, and easy to read.
- Use clear abstractions (ABCs, open-closed registries, immutable dataclasses, typed specifications) to keep complex distributed logic simple and composable.

## 4. No Traces of History
- Write all code, docstrings, comments, and documentation as if the system had always been designed this way.
- Never write "previously", "changed to", "now uses", "fixed", "updated", or version labels ("v1/v2").

## 5. Comprehensive File Headers and Academic References
- Immediately after the BSD license header, every code file starts with a detailed header covering its purpose, design rationale, and every publicly visible class, function, and method (signature contract, invariants, and usage example). Update the header whenever public symbols change.
- For any file implementing academic algorithms (streaming capture, selective rematerialization, context/expert/tensor parallelism, unified lifetime-scoped allocation, GPU-timed overlap probing, or distributed calibration), explain the concepts, state formal definitions, and list exact citations in a `References:` section at the end of the file header.

## 6. Strict Numerical Losslessness by Default
- Never silently degrade numerical precision. All compilation, rematerialization, offloading, and communication preserve exact model semantics by default.
- Low-precision execution (such as per-module FP8/MXFP8) is strictly opt-in through explicit user configuration and preserved transparently across sharding and compilation.

## 7. Single Native Engine, Unified Memory Pool, and OOM-Safe Probing
- Rust-generated native binaries (`plan_<hash>.so`) combined with AOTInductor blocks and segment CUDA Graphs are the sole runtime engine.
- Manage device memory through a single unified lifetime-scoped pool (`CUDAPluggableAllocator`), isolating cross-backward saved tensors via `saved_tensors_hooks` and respecting cross-stream CUDA Events before hole reuse.
- Every distributed GPU probe runs in rank lockstep behind an out-of-band CPU Gloo OOM barrier so single-rank OOM never stalls NCCL.

## 8. Language, Style, Attribution, and Commits
- Pure English ASCII only across all code, comments, docstrings, identifiers, and tests.
- Use `axis`/`axes` for `DeviceMesh` axes and `dim` for tensor dimensions and mesh dimensionality.
- Never change git author/committer identity and never mention any AI agent, tool, or model anywhere.
