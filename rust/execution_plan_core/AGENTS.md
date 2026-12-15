# Engineering Principles for ExecutionPlan Core (Rust)

These rules govern every file under `rust/execution_plan_core/` and take precedence over ad-hoc defaults.

## 1. Measurement Over Assumptions
- Make as few assumptions as possible about target hardware microarchitecture (SM counts, HBM channels, PCIe switch trees, NVLS/NCCL/DeepEP internals) and operator scaling formulas.
- Obtain operator timings, rematerialization deltas, communication bandwidths, and concurrent overlap slowdowns from empirical black-box microbenchmarks stored in `OracleTable` and cached on disk. Never hardcode magic scaling ratios or model-specific constants.

## 2. Empirical Data Over Synthetic Correlation Models
- Lazy probes execute on real logical activations captured via O(1)-layer streaming.
- Model MoE routing skew and cross-rank/cross-switch hardware correlations via empirical joint bootstrap replay of recorded step snapshots rather than fragile analytical correlation matrices.

## 3. No Fallbacks
- Never silently fall back to an alternative algorithm, weaker verifier, or degraded execution path when a dependency, capability, or probe is missing. Fail loudly with an explicit `PlanError`.
- Every optional backend or algorithm is selected explicitly through typed configuration and open-closed traits.

## 4. Minimal, Cleanly Abstracted Code
- Keep every module focused, concise, and readable by a human engineer.
- High-quality abstractions and design patterns (immutable IR, open-closed traits, strategy registries, separation of concerns) are encouraged because they simplify the system.

## 5. No Traces of History
- Code, comments, and documentation must read as if the design had always existed in its current form.
- Never write phrases such as "previously", "changed to", "now uses", "fixed", "replaces", or version tags like "v1/v2". Describe what is, not what was.

## 6. Comprehensive File Headers and Academic References
- Every source file begins (immediately after the BSD license header) with a thorough module header explaining its purpose, design rationale, and every public struct, enum, trait, function, and method (interface, invariants, and a concise usage example). Keep the header synchronized whenever the file changes.
- Every file implementing academic algorithms or theoretical formulations must explain the underlying concepts, state formal definitions clearly, and conclude its file header with a `References:` section citing the original papers.

## 7. Formal Safety Before Execution
- Every candidate plan must pass static two-level deadlock verification (augmented progress graph acyclicity including virtual collective barriers plus bounded per-device concurrent collective channels), unified lifetime-scoped sweep-line memory verification, and boundary state conservation before code generation or GPU execution.

## 8. Single Native Runtime and Unified Scoped Memory
- Generated native binaries (`plan_<hash>.so`) with block-level compiled kernels and segment CUDA Graphs form the sole execution runtime; simulation semantics must match lowered machine-code semantics identically.
- Model GPU memory as one unified lifetime-scoped pool with compile-time offset packing for long-lived tensors and bounded intra-unit hole reuse for transient dynamic allocations.

## 9. Open-Closed Extensibility and Polynomial Subproblem Decomposition
- Add new seeds, move operators, subproblem solvers, and codegen backends purely by implementing traits in `traits.rs` and registering them in `StrategyRegistry` without altering core IR, verifier, or simulator logic.
- Address exponential search subspaces (heterogeneous layouts, large microbatch counts) using symbolic wave templates and polynomial exact subproblem solvers (such as O(N * K^2) layout DP).

## 10. Language, Attribution, and Commits
- Everything in this repository must be pure English ASCII.
- Never alter git author or committer identity. Never mention any AI agent, tool, or model in code, comments, documentation, or commit messages.
- Only commit or push when explicitly requested by the user, and verify with full test suites (`RUSTFLAGS="-D warnings" cargo test`) first.
