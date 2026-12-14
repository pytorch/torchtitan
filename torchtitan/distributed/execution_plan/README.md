# Execution Plan

`torchtitan.distributed.execution_plan` provides a unified two-level execution
compiler and runtime for distributed PyTorch training, backed by a multi-threaded
Rust IR, stochastic simulator, formal verifier, and Open-Closed strategy optimizer
(`rust/execution_plan_core`).

## Architecture

1. **Level-1 TaskGraph IR (`capture.py`, `ir.py`, `rust/.../ir.rs`)**:
   Captures arbitrary `nn.Module` / `BaseModel` graphs (including looped transformers,
   skip connections, tied weights, and multi-branch graphs) on `meta` tensors into a
   finite, communication-free DAG of atomic `ExecUnit`s (`arity = 1` local units or
   `arity = k` gang-executed fused compute-communication units) and typed `Value`s
   (`State`, `Transient`, `AutogradCtx`).
2. **Three-Tier Hardware Profiling & Fine-Grained Tracing (`profiler.py`, `calibrate.rs`)**:
   - Single-GPU archetype profiling: full empirical BF16 duration samples, exact
     `saved_tensors_hooks` activation bytes, and 5-component memory including external
     `loss_fn` temporary workspace (`M_temp`).
   - Cluster topology & pairwise contention fingerprinting (NVLink, multi-node RDMA,
     PCIe D2H/H2D, SM-vs-NCCL and SM-vs-PCIe slowdown multipliers).
   - Optional Tier-3 real-cluster two-stage probing with zero-host-sync
     `cudaEventRecord` per-`ExecUnit` and per-`Comm` timing fed directly into
     regularized Huber residual calibration.
3. **Level-2 Multi-Threaded Rust Optimizer (`rust/execution_plan_core`)**:
   - Open-Closed plugin traits: 15 `SeedGenerator`s, 5 `MoveOperator`s, and 3
     `SubproblemSolver`s (including continuous multi-device water-filling across
     selective recomputation and PCIe-overlap-bounded host offloading).
   - Formal verification (`verify.rs`): static residency conservation + FSDP2
     collective lockstep symmetry, `O(|V|+|E|)` `G_prog` deadlock acyclicity, and
     `O(|V| log |V|)` sweep-line 5-component HBM envelope.
   - Tier-2 Rayon-parallel Monte-Carlo CRN stochastic re-ranking selecting diverse
     Pareto Top-K candidates.
4. **Zero-Host-Sync Runtime, Fused Local Chains & Startup OOM Gate (`runtime.py`, `transport.py`, `integration.py`)**:
   - Automatic model pruning and PyTorch FSDP2 sharding (`materialize_plan_model`).
   - Contiguous single-rank local autograd chain fusion preserving per-layer `Keep`,
     `Recompute`, and `HostOffload` policies while overlapping FSDP2 `AllGather` /
     `ReduceScatter` inside PyTorch's C++ autograd engine.
   - PipeOffload-compliant single-stream explicit-Event PCIe offload (`<= 3` pinned
     power-of-2 bins, 1-layer-ahead async H2D prefetch, zero `record_stream` leaks).
   - Bounded 256 MiB bucketed ring AllReduce gradient synchronization.
   - Deadlock-free 1-step startup OOM gate with per-unit 1-byte CPU Gloo consensus
     and CUDA caching-allocator retry detection: warns loudly, widens safety margin,
     and replans in Rust before entering the steady-state training loop.

## Building the Rust Extension

```bash
cd rust/execution_plan_core
cargo test --release
cargo build --release --features python
cp target/release/libexecution_plan_core.so ../../_execution_plan_core.abi3.so
```

## Usage in TorchTitan Recipes

```python
from torchtitan.distributed.execution_plan import ExecutionPlanner
from torchtitan_recipes.models.llama3 import llama3_8b

def llama3_8b_planned():
    config = llama3_8b()
    config.parallelism.pipeline_parallel_degree = 4
    config.parallelism.num_pp_microbatches = 16
    config.execution_plan = ExecutionPlanner.Config(
        mode="auto",
        plan_cache_dir="/shared/plans/llama3_8b",
    )
    return config
```
