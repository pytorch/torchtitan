# Model state dict delta transport

`ModelStateDictDeltaTransport` builds on [full sync](MODEL_STATE_DICT_TRANSPORT.md):
after the first pull, it can read only the words that changed since the preceding
push. Select it by placing `ModelStateDictDeltaTransport.Config` where
`ModelStateDictTransport.Config` goes.

This path uses `cpu_prefetch`. The trainer and generator each keep a full CPU copy.

## Delta sync at a glance

```text
Trainer GPU     Compare the old and new weights
       |
Trainer CPU     Pack the changes; optionally compress them
       |        RDMA: read only the records this generator needs
Generator CPU   Decode the records
       |
Generator GPU   Apply the changes while loading weights
```

```text
Old: [A B C D]
New: [A B E D]  ->  Send: skip 2 words, then XOR with (C XOR E)
```

The generator also updates its CPU copy for the next pull. The first pull reads
all weights, and so does any pull whose delta doesn't fit.

## Windows and pieces

The staging buffer is `ModelStateDictTransport`'s: each `StagedPiece` at its
`byte_offset`, padded to 16 bytes. `_WindowDiff` cuts it into 64 MiB windows;
`_windows_of` lists the windows a piece overlaps. A window can hold several
pieces, and a piece can span windows. This example uses 32-byte windows so the
whole layout fits in the diagram.

```text
 staging buffer (32 words = 64 bytes; word = 2 bytes)

 word:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        [ piece A "wq"     |pad  | piece B "wk"                                |pad        | C "norm"  |pad        ]
        |<----------- _Window 0 (start=0, end=32 bytes) -------->|<----------- _Window 1 (start=32, end=64) ------->|

 trainer rank's local tensors (bf16): "wq" (2, 3), "wk" (2, 6), "norm" (8,)

 Piece        key     local_index                  byte_offset  bytes  generator rank   _windows_of
 A            "wq"    (slice(0, 2), slice(0, 3))   0            12     0                [0]
 B            "wk"    (slice(0, 2), slice(0, 6))   16           24     0                [0, 1]
 C            "norm"  (slice(4, 8),)               48           8      1                [1]

 _Window 0: start=0,  end=32, pieces=[A, B]
 _Window 1: start=32, end=64, pieces=[B, C]
```

`_Window.pieces` holds the trainer's `StagingCopy` entries: each has a key, a
slice in the local tensor, and a view of the piece at its staging byte offset.

## Trainer: compare a window

The codec stages changes on the GPU, with no host synchronization. Per window:
read the window's previous contents back from the staging buffer (`old`),
assemble this push's window (`new`), stage the changes, then write `new` back.

Comparing one window at a time bounds the trainer's GPU scratch instead of
holding two copies of the whole staging buffer (about 2 x 12.5 GiB per trainer
rank on Qwen3.5-27B). At the default capacity, an isolated CUDA check measured
48 MiB of peak temporary allocation for the diff itself, excluding `old` and
`new`. This does not include the work of assembling pieces into a window.

```text
 per 64 MiB window, on the GPU (major arrays, not all temporaries):
   old      = staging window -> GPU        64 MiB
   new      = old + this push's pieces     64 MiB
   changed  = new != old                   32 MiB   (bool per word)
   positions = nonzero_static(changed)     ~16 MiB  (int64, capacity + 1)
   XORs                                     4 MiB
```

```text
 _Window 0, push N+1                              (int16 words of the window)

 window word:  0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
 old:          a  b  c  d  e  f  .  .  g  h  i  j  k  l  m  n      <- staging buffer (push N)
 new:          a  B  c  d  E  f  .  .  g  h  I  j  k  l  m  n      <- shards (push N+1)
 changed:         ^        ^                 ^

 _diff_tensor(old, new), with a toy capacity of 4:
   changed   = new != old
   indices   = nonzero_static(changed, size=5, fill_value=-1) -> [1, 4, 10, -1, -1]
   count     = number of nonnegative indices                 -> _counts[0] = 3
   positions = first 4 indices, replacing -1 with 0          -> [1, 4, 10, 0]
   xors      = new[positions] ^ old[positions]               -> [b^B, e^E, i^I, 0]
   copy (non_blocking) to the pinned _Window.positions and _Window.xors

 _Window 1, push N+1:
 window word:  0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
 changed:         ^                       ^
               (= staging word 17, in B)  (= staging word 25, in C)
   _counts[1] = 2,  positions = [1, 9, 0, 0],  xors = [p^P, q^Q, 0, 0]
```

The extra index tells us whether more than four changes were found without
summing the full window mask. Only the first `count` entries are valid when the
changes fit. The padding words between pieces come from `old`, so they never
change. The first push uses full-sync staging: there is nothing to compare yet.

## Trainer: one record per piece

`prepare_transfer` calls `SparseXorRecordCodec.encode` on staged changes. CPU
workers process one piece per task. They find each piece's part of each window
it overlaps with `np.searchsorted`, make positions relative to the piece, turn
them into gaps, and optionally compress the record.

A position is a changed word's index; a gap is the number of unchanged words
before it, since the previous changed word (or since the start). Positions
in the window use 4 bytes; gaps usually fit in 2 bytes and compress well.

```text
 piece B words:  0  1  2  3  4  5  6  7  8  9  10 11
 changed:              ^                    ^
                 |----|  |---------------|
                 2 unchanged  6 unchanged

 positions [2, 9]    index of each changed word
 gaps      [2, 6]    unchanged words before each changed word
 position = previous position + gap + 1     2 = -1 + 2 + 1,   9 = 2 + 6 + 1
```

```text
 piece A (words 0..5 of the staging buffer), window 0:
   window positions [1, 4, 10]  (first _counts[0] = 3)
   A's words in window 0: [0, 6)  -> searchsorted -> [1, 4]
   relative to A:  [1, 4]

 piece B (words 8..19), spans windows 0 and 1:
   window 0: words [8, 16)  -> [10]   -> relative to B: 10 - 8       = [2]
   window 1: words [0, 4)   -> [1]    -> relative to B: 1 + (16 - 8)  = [9]
   concatenated: [2, 9]

 piece C (words 24..27), window 1:
   window words [8, 12)     -> [9]    -> relative to C: 9 - 8 = [1]

 gaps = positions - previous position - 1   (np.diff(positions, prepend=-1) - 1)

            positions   gaps     XORs
 A          [1, 4]      [1, 2]   [b^B, e^E]
 B          [2, 9]      [2, 6]   [i^I, p^P]
 C          [1]         [1]      [q^Q]
```

A record is `[gap width | gaps | XORs]`, sent without compression by default.
The first byte gives the number of bytes per gap: 2, or 4 if a gap reaches 65536.
A 1-ulp change often leaves the high bits of the XOR zero, so XORs can compress
better than new values. To opt into zstd, install `zstandard` and set
`compression=ZstdDeltaCompression.Config()` using `model_state_dict_delta_compression`.

```text
 record of B (uncompressed):
 +--------------+-------------+-------------+-------------+-------------+
 | gap width: 2 | gap 2 (u16) | gap 6 (u16) | i^I (i16)   | p^P (i16)   |
 +--------------+-------------+-------------+-------------+-------------+
   1 B            gap width x count           2 B x count

 delta buffer: each generator rank's header, then the records of changed
 pieces, back to back in staging order
 offset:  0         h          h+nA            h+nA+nB
          [ headers | rec A    | rec B         | rec C   |      unused      ]

 a generator rank's header (int64), push 5, for a rank reading A, B and C:
   [5, 3,                    # push index, record count (-1: read the push whole)
     0, h,       nA,         # StagedPiece.byte_offset, offset, nbytes
    16, h+nA,    nB,
    48, h+nA+nB, nC]
```

A piece with no changes has no record and no header entry. The codec
knows the change count from the uncompressed record length:
`count = (size - 1) // (gap_width + 2)`.

## When a push is read whole

A generator reads every piece from the staging buffer, as full sync does, when:

- it is the first push;
- a window exceeded its limit of changed words (`SparseXorRecordCodec.Config.capacity_divisor`,
  16 by default; record count -1);
- the records did not fit the trainer's delta buffer (record count -1);
- its prefetch buffers do not hold the preceding push (the header's push index);
- this generator rank's records from a trainer rank do not fit its share of the
  receive buffer (this rank only).

The default 1/16 limit leaves room above the roughly 2% global change rate
measured on Qwen3.5-27B. A window can share capacity across pieces, so a small
piece that changes frequently does not need its own limit. At four bytes per
allowed change, the record buffers budget 8 MiB per 64 MiB covered before
rounding; headers, wide gaps, or concentrated changes can still exceed it.

## Generator: which records to read

`connect_generator` turns each of the rank's `Read`s (one
per piece) into a `_DeltaPlan` entry per trainer rank:

```text
 Read(source=0, byte_offset=0,  nbytes=12, key="wq", local_byte_offset=0)
 Read(source=0, byte_offset=16, nbytes=24, key="wk", local_byte_offset=64)

 _DeltaPlan (trainer rank 0), generator rank 0:
   records          = {0: Read(... key="wq" ...), 16: Read(... key="wk" ...)}
                      # trainer staging byte_offset -> the piece's Read
                      # "wk": local_byte_offset 64 = word 32; its first 64 bytes come from trainer rank 1
   delta_buffer     = DeltaTrainerSource.delta_remote_buffer
   receive_offset   = where trainer rank 0's records go in the receive buffer
   receive_capacity = codec.receive_capacity_nbytes(pieces A, B)
```

`read` first reads this rank's header from every trainer rank. `plan_pull` then keeps the
records the rank needs and reads each run of adjacent records with one RDMA read:

```text
 header entries:                0 (A)     16 (B)     48 (C)
 _DeltaPlan.records keys:       0         16                    -> needed: A, B

 delta buffer (trainer rank 0)  [ rec A | rec B | rec C ]
                                 \_____________/
                                  one run -> one RDMA read
                                       |
                                       v
 receive buffer                 [ rec A | rec B |   ...   ]
                                ^ receive_offset

 generator rank 1 needs only C  -> one read of [ rec C ]

 a needed record next to a skipped one splits the run:
 delta buffer                   [ rec A | rec X | rec B ]   (X: another rank's piece)
                                  read 1          read 2
```

## Generator: decompress and group

After the reads land, the codec's `decode` decompresses records on CPU threads
and packs the changes per load group: the keys one `copy_prefetched_` call of a
load gets (`load_groups`, e.g. one FSDP group). The final group also covers model
buffers, in their original dtypes.

```text
 receive buffer [ rec A | rec B ]
                    |       |   decompress and _decode_record (CPU threads)
                    v       v
          ("wq", 0):  gaps [1, 2]   XORs [b^B, e^E]
          ("wk", 32): gaps [2, 6]   XORs [i^I, p^P]
                    |
                    |   load_groups = [["wq", "wk"], ...]  -> both in group 0
                    v
 _SparseXorBatch.pack  (pinned buffers, one per group; sorts by key)
   gaps     [2, 6, 1, 2]                  # int32, every changed piece of the group
   xors     [i^I, p^P, b^B, e^E]          # int16
   starts   [0, 2]                       # index in gaps of each piece's first change
   shifts   [32, -42]                    # see next section
   keys     {"wk": (0, 2), "wq": (2, 4)}  # each key's slice of gaps / xors

 _GeneratorDelta._pending = {0: batch for group 0}
```

## The running sum: gaps to positions

A load copies a whole group's changes to the GPU once and turns gaps into
positions with one `cumsum`. Each piece restarts at its own word offset in its
key: `shifts` adds the jump from where the previous piece ended.

```text
 position of change i = position of change i-1 + gap_i + 1
                      = cumsum(gap + 1) - 1, restarted at each piece's offset

 pack():  previous_end = 0
   piece B: offset 32, gaps [2, 6]
            shift = offset - previous_end = 32 - 0 = 32
            previous_end = offset + sum(gaps) + count = 32 + 8 + 2 = 42
   piece A: offset 0,  gaps [1, 2]
            shift = 0 - 42 = -42
            previous_end = 0 + 3 + 2 = 5

 on_device(device):                         index:   0     1     2     3
   gaps                                             [2,    6,    1,    2]
   + 1                                              [3,    7,    2,    3]
   index_add_(starts=[0, 2], shifts=[32, -42])       [35,   7,  -40,    3]
   cumsum                                           [35,  42,    2,    5]
   - 1                                              [34,  41,    1,    4]
                                                     \____/     \____/
                                                    "wk" 34, 41  "wq" 1, 4
 check: "wk" = 32 + [2, 9] = [34, 41]
```

## Load: apply the changes

`ModelStateDictLoader.load` calls `copy_prefetched_` once per load group, on
each FSDP group's sharded bf16 parameters, before FSDP all-gathers (and
quantizes) them.

```text
 copy_prefetched_({"wq": param, "wk": param, ...})        one load group
   |
   +-- group_for_load(keys) -> check that the load includes every changed key
   +-- apply_ = batch.on_device(GPU): one group transfer, one running sum
   |     -> "wq": positions [1, 4],   XORs [b^B, e^E]
   |        "wk": positions [34, 41], XORs [i^I, p^P]
   |
   +-- "wq", plain tensor, prefetch buffer has its layout:
   |     param.copy_(prefetch["wq"])                 H2D, as full sync
   |     apply_("wq", param)                       param bits at [1, 4] ^= [b^B, e^E]
   |
   +-- "wk", packed key, or a tensor subclass (e.g. quantized parameter):
   |     tmp = prefetch["wk"].to(GPU)                contiguous copy
   |     apply_("wk", tmp)                         tmp bits at [34, 41] ^= [i^I, p^P]
   |     param.copy_(tmp)   or unpack tmp into param (ModelStateDictTransport._packed)
   |
   +-- keys with no changes: ModelStateDictTransport.copy_prefetched_
   |
   +-- finish_group_load(): after the last changed group, sync once and start CPU write-back

 ModelStateDictLoader.load, per group:
   reshard -> copy_prefetched_ (bf16 = push N+1) -> FSDP all-gather (+ quantize) -> forward
```

## Prefetch buffer write-back

After the load, the GPU copies hold push N+1 but the prefetch buffers still
hold push N. CPU threads XOR the same changes into them in the background
(`_write_back`, `batch.on_device(cpu)`), while the generator serves.

```text
 time ------------------------------------------------------------------------------------------>

 pull N+1                     |  generating with push N+1             | pull N+2
 read: RDMA, decode | load    |                                       | read
                    |  _write_back x groups (CPU threads) ------------+ |
                    |                                                 | |
                    |  prefetch buffers: push N ...... push N+1 <-----+ |
                                                                        |
 read N+2 starts:                                                       v
   delta read:  RDMA + decode (only the receive buffer)  -> overlaps the write-backs
                wait_write_backs()                       -> before the load copies prefetch
   whole read:  wait_write_backs() first                 -> the read overwrites prefetch
```

## Push and pull

```text
 Trainer.push_model_state_dict
   await transport.prepare_transfer(shards)
     stage -> wait for GPU copies -> encode and pack records -> write header
        |
        v
 controller -> router.pull_model_state_dict(version)
        |
        v
 Generator.prefetch_model_state_dict()
   transport.read()
     read this rank's header from every trainer rank
     records in every header, for the push after the prefetched one, that fit?
       yes -> read delta records -> decode -> wait_write_backs
       no  -> wait_write_backs -> whole read (ModelStateDictTransport.read)
```

The controller waits for every generator to load a push before starting the
next one, so a header is read only once its push is staged, and overwritten only
once every generator has loaded it.

## How this compares with Miles and humans&

| Path | Delta and handoff | Where the generator applies it |
| --- | --- | --- |
| TorchTitan (this path) | Sparse word XOR, optionally zstd on CPU; piece records over RDMA | To the group being loaded on the device; then to the existing CPU prefetch copy |
| [Miles disk-delta](https://github.com/radixark/miles/blob/main/miles/backends/training_utils/weight_update/protocols/delta.py) | CPU XOR or position/value overwrite with zstd; shared filesystem publishes versioned deltas | Patches a host-local checkpoint and reloads through the serving engine's disk path |
| [humans& GPU weight teleportation](https://humansand.ai/blog/gpu-accelerated-weight-teleportation) | Dense XOR masks; GPU Snappy with an outer zstd layer, published as a compressed update | CPU removes zstd; Blackwell's Decompression Engine and Triton stream the updates into live GPU weights in place, without a disk round trip per update |

TorchTitan keeps generator-side quantization and does not require a Blackwell
codec or a canonical serving checkpoint. Miles' disk handoff avoids keeping the
full generator base in RAM for that path; this transport does not. The humans&
steady-state GPU path is **not** disk-delta: it uses the live GPU weights as the
base and handles remapping to the serving layout. A disk-backed base or an
accelerator-native receiver would need a different storage or load path, not just a
replacement compressor. The workloads and weight formats differ, so the published
performance numbers are not directly comparable.
