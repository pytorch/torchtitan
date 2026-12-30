# Kimi K3.1

Kimi K3.1 Pro keeps the Kimi K3 backbone and replaces its 24 Gated MLA layers
with Gated DeepSeek Sparse Attention (DSA) at the same layer positions. This
folder holds only the K3.1 flavors; the model and the DSA layer
(`torchtitan/models/kimi_k3/dsa.py`) live in `torchtitan/models/kimi_k3/`.

## Prerequisites

Same as [Kimi K3](../kimi_k3/README.md).

## Architecture

Each DSA layer keeps the Kimi K3 MLA projections and output gate, and adds an
indexer with 32 heads of dimension 128 that selects 2048 tokens per query.
Top-k selection and the indexer loss come from
`torchtitan/models/common/attention/sparse_indexer.py`. The indexer is trained only by
the indexer loss. `build_model_config(..., indexer_loss_coeff=...)` sets its
coefficient (default 0.01); 0 turns the loss off.

Sparse attention runs Attention Gym `gather_attn` with `(latent, rope)` pairs.

## Supported Parallelisms

| Feature | Notes |
|---------|-------|
| FSDP2 | Supported |
| Tensor / sequence parallelism | Supported; each rank needs 16 to 128 query heads for the Attention Gym pair kernel |
| Expert parallelism | Supported |
| Pipeline parallelism | Supported |
| Context parallel | Native CP for KDA and all-gather K/V for DSA with contiguous partitions |

## Context parallelism

Set `context_parallel_load_balancer=None` and use `ContextParallelTransform`
with both `KimiSparseAttention -> AllGatherKVKimiSparseAttention` and
`InnerKDA -> ContextParallelInnerKDA`. See the H100 integration recipe
`kimi_k3_1_debugmodel_mm_allgather_kv_cp2`.

DSA shards queries and gathers the KV latent, shared key and indexer key.
For example, splitting two documents of lengths 3 and 5 across two ranks
gives rank 1 the last four queries of the second document. Its first query
can select positions 0 and 1 in that document. Attention Gym's
`paged_lightning_indexer` recovers this position from the visible prefix
length (5) and the local query count (4).

## Numerical Parity

`KimiK3StateDictAdapter` maps the released Hugging Face checkpoint, including
the indexer weights.

No Hugging Face model code is released for K3.1, so the forward reference is
vLLM's K3.1 DSA layer. One debug-model DSA layer (random weights, 1024 tokens)
matches it: in fp32 (reference kernel) the top-k is the same and the
relative L2 error is 6.6e-7; in bf16 the top-k overlap is 99.6% and the
relative L2 error is 7.2e-3 with the same top-k.
