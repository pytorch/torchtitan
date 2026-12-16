# FlexShard

FlexShard provides PyTorch-native building blocks for running optimizer compute
with layouts that differ from persistent DTensor parameter storage layouts. It
plans packed storage-to-compute redistribution and overlaps communication with
optimizer work. DistMuon is its initial consumer.

## Public API

The public API is exported from `torchtitan.distributed.flex_shard`:

- `ComputeLayout` describes temporary optimizer-compute sharding on named
  `DeviceMesh` axes using PyTorch DTensor placements plus `BlockShard` or
  `Owned`, and optionally the order in which several axes shard one tensor
  dimension.
- `ComputeLayout.compute_dtype` is the dtype the optimizer computes in for
  that parameter; `None` keeps the storage dtype. DistMuon runs Newton-Schulz
  in BF16 and accepts only `torch.bfloat16`, so every FP32 parameter sets it.
  Inputs are sent to the compute ranks and directions are sent back in this
  dtype.
- `BlockShard` shards complete contiguous blocks along one tensor dimension. It
  preserves the tensor's rank and global shape and never creates a tensor view.
- `Owned` assigns a complete subgroup-local logical tensor to one dynamically
  selected rank for the compute phase.
- `BucketConfig` groups and orders parameters by fully qualified name for
  packed redistribution and communication-compute overlap.
- `BlockShard.block_sizes` is a nonempty tuple describing a repeating sequence
  of independently shardable block sizes. Use `(R,)` for uniform blocks.
  For example, `(128, 64)` partitions
  384 rows into four blocks of 128, 64, 128, and 64 rows. Blocks are distributed
  by count, so ranks can own different numbers of rows. DistMuon runs
  Newton-Schulz and the aspect-ratio learning-rate adjustment independently
  for each block. Kimi's shared `wkv_a` projection uses `(512, 64)` to distribute
  its KV latent and RoPE key matrices separately.
- `DistMuon` consumes optimizer-agnostic per-parameter `ComputeLayout`
  values in `compute_sharding_by_fqn`. DistMuon's `BlockShard` path accepts
  only a 2D parameter with contiguous local DTensor storage. The placement
  must target tensor dimension 0; the leading dimension must be nonzero and
  divisible by the sum of `block_sizes`.
  With `block_sizes=(R,)`, each consecutive `R` rows forms one independent
  `[R, C]` matrix. Multiple block sizes allow these matrices to have different
  row counts. FlexShard routes the flat 2D compute tensor using the block
  boundaries. DistMuon's planning code constructs zero-copy strided
  `[M, R, C]` views directly from each rank's compute shape and logical starting
  row. For `(R,)`, the view is equivalent to unflattening the row dimension.
  A native matrix batch `[..., R, C]` uses `Shard(0)` to distribute its
  outermost batch dimension, or `Owned` to assign the complete batch to one
  rank. A single 2D matrix without
  `BlockShard` uses whole-matrix compute such as `Owned`. The builder validates
  named DTensor parameters and plans their storage-to-compute transitions.

Storage placements describe persistent ownership only; they do not define
Muon matrix boundaries. Flat matrix-batch compute may use `BlockShard` on one
or more non-unit mesh axes. Callers supply a mesh combining those axes into
one optimizer transport group (see "Transport meshes"). FlexShard routes
complete matrices across it and restores the original DTensor storage layout
after the update. This supports combined DP and TP storage, including the
strided shards produced when TP and FSDP shard the same tensor dimension.
Non-transport mesh axes retain their storage placement.

Native `[..., R, C]` parameters can redistribute `Replicate()`, a shard of the
matrix-row dimension, or a shard of the matrix-column dimension to `Shard(0)`
compute on one mesh axis, with every other non-unit storage mesh axis
preserving its existing batch ownership. Changed matrix axes may also combine
into one transport group; complete matrices are assigned across that group.
For example, expert storage `Shard(0), Shard(1)` on DP/TP preserves each DP
rank's expert range while TP redistributes matrix rows to whole-expert compute.

Several mesh axes may shard the same tensor dimension. By default they apply
in storage-mesh order; `shard_order_by_tensor_dim` states a different order,
outermost axis first. For example, preserving an EP-axis `Shard(0)` while
repartitioning its local expert domain over a preceding `edp_shard` axis uses
`Shard(0)` on both axes with `shard_order_by_tensor_dim={0: ("ep", "edp_shard")}`.
FlexShard derives each axis's split factor from the bound mesh, then lowers the
`edp_shard` placement to subgroup-local `Shard(0)` for optimizer execution.

Compute sharding is construction-time configuration. It is validated and
frozen when the optimizer is built, but is not stored in its state dict;
checkpoint restore must rebuild the optimizer with matching values.

### Transport meshes

FlexShard never creates process groups. `DistMuon(..., transport_meshes=...)`
takes a pool of caller-owned 1D meshes. Each bucket uses the pool mesh whose
ranks equal the storage ranks of its transport axes, in storage order; names
are not used. Without a match, a transport over one storage axis uses that
axis's existing group, and a transport over several axes raises.

## TorchTitan Kimi integration

The [Kimi test recipes](../../../torchtitan_recipes/tests/models/kimi_k2_7.py)
provide the first TorchTitan integration. Their shared optimizer configuration:

- Selects matrix parameters from attention, dense MLPs, routed and shared
  experts, and routers for DistMuon. Other parameters continue to use
  AdamW.
- Defines each selected parameter's compute layout, including per-head Muon
  for compatible attention projections.
- Groups layers into buckets so compute-ready work can overlap packed
  redistribution.

The same construction can be used by Kimi-family, Kimi-VL, and Moonlight
recipes.

## Momentum CPU offload

Pass `moment_cpu_offload_fqns=("layers.0.weight",)` to FlexShard `DistMuon` to
keep the named local parameters' momentum in pinned CPU memory. `None` (the
default) disables offload. In an offload-enabled run, pass `()` on ranks with
no selected shards so checkpoint state is initialized on every rank. FlexShard
stages the selected FQNs in runtime prepare order. TorchTitan recipes resolve
FQN globs to local names before calling FlexShard. Use `moment_cpu_offload_fqns=["*"]`
to select every Muon parameter.
See [CPU-offloaded moments](../../components/optim/CPU_OFFLOADED_MOMENTS.md) for
configuration, allocator and NUMA requirements.

Two device slots overlap momentum transfers with the existing optimizer work.
For three offloaded momenta in runtime prepare order:

```text
Parameter:       A (offloaded)  B (resident)  C (offloaded)  D (offloaded)
Staging slot:    0              -             1              0
H2D stream:      A, C at step start; D once A's D2H frees slot 0
Momentum update: A -> B -> C -> D
D2H stream:      A after its update, then C, then D
```

Redistribution, Newton-Schulz and parameter updates follow the existing schedule.

## Triton local optimizer updates

Enable Triton local momentum preparation, Newton-Schulz normalization, and
parameter updates on a constructed DistMuon optimizer before training:

```python
optimizer._set_kernels("triton")
```

This private interface is experimental and may change. It works on both FlexShard
DistMuon and TorchTitan's DistMuon wrapper. The default is PyTorch updates.
The Triton path requires CUDA FP32 or BF16 storage. New shapes/strides incur JIT
cost; small models can be slower, so benchmark on the intended workload.
Norm reduction, NS matrix multiplications, writeback and redistribution retain their
PyTorch implementations.

## Package boundary

FlexShard currently lives in TorchTitan while its API matures. We intend to
annex this directory into a standalone Python package and repository.

Keep this directory self-contained and PyTorch-only. Dependencies should flow
in one direction:

```text
TorchTitan components and models -> FlexShard -> PyTorch
```

FlexShard must not depend on TorchTitan model or training infrastructure.
