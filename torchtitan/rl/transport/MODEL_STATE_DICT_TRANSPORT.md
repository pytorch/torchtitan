# Model state dict transport

`ModelStateDictTransport` (`model_state_dict.py`) moves the trainer's
model state dict into the generators' prefetch buffers or GPU weights with
one-sided RDMA reads over a `torch.distributed._transport` backend
(`backend="nixl"`, the default, or `"mooncake"`). It is the default
`Controller.Config.model_state_dict_transport`; select Mooncake with:

```python
config.model_state_dict_transport = ModelStateDictTransport.Config(backend="mooncake")
```

It is a separate path rather than a TorchStore transport: the trainer and
generator shardings are known at init, so it plans every read once and stages
straight into registered memory, with no StorageVolume, key lookup or per-step
metadata exchange. The trainer stages a pinned CPU copy already resharded per
generator rank, so the optimizer can step while generators read and the
trainer keeps no persistent GPU copy.

`None` uses TorchStore instead. TODO: delete the TorchStore path once
this one has rolled out.

Use a PyTorch nightly from 2026-12-04 or later that includes
[batched transport reads](https://github.com/pytorch/pytorch/pull/205093).
NIXL groups reads natively with
[pytorch/pytorch#205182](https://github.com/pytorch/pytorch/pull/205182).

Mooncake needs `mooncake-transfer-engine-cuda13==0.3.14` (installed by
`scripts/install_rl_env.sh`). Without
https://github.com/pytorch/pytorch/pull/204113, host memory on other NUMA nodes
uses node 0's NICs, which can cut read bandwidth several times. On IPv6-only
hosts set `MC_USE_IPV6=1`; Mooncake's handshake otherwise resolves peer
hostnames over IPv4. Without RDMA devices Mooncake falls back to its NVLink
transport, which cannot read pinned CPU memory, and reads fail with
`Mooncake transfer submission failed`; set `MC_FORCE_TCP=1`.

NIXL needs `nixl==1.5.0` and `nixl-cu13==1.5.0` (installed by
`scripts/install_rl_env.sh`) and uses its UCX plugin; select NICs and
transports with the usual UCX variables, e.g. `UCX_NET_DEVICES`, `UCX_TLS` and
`UCX_MAX_RMA_RAILS`. These apply to the whole host, where all trainer GPUs may
then share one NIC. To give each trainer process its own, list one NIC per GPU:

```python
config.actor_system.trainer_ucx_net_devices_per_gpu = (
    "mlx5_0:1", "mlx5_4:1", "mlx5_8:1", "mlx5_12:1",
)
```

Leave the host's `UCX_NET_DEVICES` unset (all NICs) or list all of these NICs in
it, so generators and the training batch builder can reach every trainer.

## Layout

Every generator has the same sharding, so each trainer rank stages one copy of
its shards, laid out per generator rank (g0, g1). A piece is the intersection
of a trainer rank's box of a tensor with a generator rank's box, cast to the
generator's dtype. Generator ranks read their pieces from every trainer rank
straight into their registered prefetch buffers.

Example: one tensor of shape (8, 6), trainer FSDP 4 on dim 0, generator TP 2
on dim 1.

```
        trainer staging buffers (pinned, registered)
        rank 0        rank 1        rank 2        rank 3
       +------+------+------+------+------+------+------+------+
       | g0   | g1   | g0   | g1   | g0   | g1   | g0   | g1   |
       | 2x3  | 2x3  | 2x3  | 2x3  | 2x3  | 2x3  | 2x3  | 2x3  |
       +------+------+------+------+------+------+------+------+
          |      |      |      |      |      |      |      |
          v      |      v      |      v      |      v      |   read
       generator rank 0 (g0): (8, 3), rows 0-1, 2-3, 4-5, 6-7
                 v             v             v             v
       generator rank 1 (g1): (8, 3), rows 0-1, 2-3, 4-5, 6-7
```

Each piece is one read, into the generator rank's prefetch buffer of that key
at consecutive offsets in piece offset order. If every piece of a key is one
contiguous run of the generator shard, as above, that is where it belongs.
Otherwise the key's prefetch buffer holds its pieces packed, and the load
copies them into place: e.g. a row-parallel weight (FSDP `Shard(0)`, TP
`Shard(1)`) read by generator ranks split on dim 0 arrives in pieces that span
only part of each row. This keeps one read per piece, with no per-row reads
and no trainer collective, at the cost of a strided copy on load. When several
trainer ranks stage the same piece (HSDP replicas),
generator ranks are spread across them round-robin. Init raises if the trainer
does not cover every element of a generator shard, or on `Partial` and uneven
`_StridedShard` placements.

## Lifecycle

1. Init (`ActorSystem.initialize_model_state_dict_transport`): every generator
   reports its ranks' `shard_layout`s, which must match
   (`shared_rank_layouts`); each trainer rank allocates and registers its
   staging buffer (`register_trainer_source`); every generator rank connects to
   every trainer rank and plans its reads: with
   `model_state_dict_load_mode="cpu_prefetch"` into its registered prefetch
   buffers (`connect_generator`), with `"gpu_fetch"` into two GPU staging
   buffers of at most `gpu_staging_nbytes` (1 GiB by default) each
   (`connect_generator_gpu`).
2. Push: the trainer casts its shards and copies them into the staging buffer
   (`stage`), with no collectives.
3. Pull (`cpu_prefetch`): each generator rank submits its planned reads in one
   `read_batch_async` call. NIXL groups ranges by trainer, local memory type
   and remote memory type. The deadline is 60s plus the time this rank's bytes
   take at `min_read_bytes_per_s`. A timeout or cancellation can leave reads
   in flight. Restart the job.
4. Load: `cpu_prefetch` copies the weights from the prefetch buffers, unpacking
   packed keys (`copy_prefetched_`). `gpu_fetch` reads each load group (FSDP
   groups, then persistent parameters, then buffers) through a
   `DoubleBufferedReader` (`read_into`). The reader sees one flat list of the
   load's reads, in load order, and knows nothing of groups: `read_into` asks it
   for the next group's reads. It splits the reads into chunks that fill a
   staging buffer, cutting a staged piece between elements (between first-dim
   slices if its key is packed), so a chunk
   may span two groups, and reads each chunk into one staging buffer while the
   previous chunk is copied out of the other into its GPU shards; once a
   group's last piece is copied out, its FSDP group goes through the existing
   all-gather. The load's first chunk allocates and registers the two staging
   buffers, and its last group's read releases them:

   ```
              +-----------+-----------+-----------+
    RDMA read | g0 -> A   | g1a -> B  | g1b -> A  | ...
              +-----------+-----------+-----------+-----------+
    copy out              | g0 from A | g1a from B| g1b from A| ...
                          +-----------+-----------+-----------+
   ```

   A `gpu_fetch` timeout fails the load without reusing or unregistering its
   staging buffers. Transport shutdown drains pending reads before releasing
   their memory. If shutdown also times out, the job must restart.

The controller finishes pull N before push N+1, so a single staging buffer is
enough.
