# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Route embedding requests to persistent row owners using PyTorch collectives."""

# L = local requests, C = request slots per owner, S = C + 1 (slots plus the
# requester's validity flag), Q = P * C (slots across all owners),
# R = table rows, D = embedding features, P = ranks in the row mesh.

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import spmd_types as spmd
import torch
import torch.nn as nn
import torch.nn.functional as F
from spmd_types import rules
from torch.distributed.checkpoint.protocol import CheckpointableTensor

from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.functional_collectives import all_to_all_single, wait_tensor
from torch.distributed.tensor import DTensor, Shard
from torch.export import register_dataclass

from torchtitan.distributed.parallelism_context import MeshAxisName, ParallelismContext
from torchtitan.models.base.module import Module
from torchtitan.models.base.sharding import ShardingConfig


@dataclass(kw_only=True, frozen=True, slots=True)
class RowShardedEmbeddingMetadata:
    """Prepared request routing for one fixed set of input IDs.

    Shapes depend only on the request count and ``max_ids_per_owner``, so the
    routing can be refreshed in place for accelerator-graph replay.
    ``local_row_ids`` holds ``P * C`` received requests in requester order;
    unused slots read local row 0, and ``inverse_indices`` never selects them.
    """

    row_mesh: DeviceMesh
    input_ids: torch.Tensor
    local_row_ids: torch.Tensor
    inverse_indices: torch.Tensor


# Expose the routing tensors so graph input copying refreshes them on replay.
register_dataclass(RowShardedEmbeddingMetadata)


@torch.no_grad()
def prepare_row_sharded_embedding(
    input_ids: torch.Tensor,
    *,
    num_embeddings: int,
    row_mesh: DeviceMesh,
    max_ids_per_owner: int,
) -> RowShardedEmbeddingMetadata:
    """Route IDs to their row owners outside the model forward.

    The named one-dimensional mesh owns equal contiguous row shards, so
    ``num_embeddings`` must be divisible by the mesh size. Each requester sends
    every owner a fixed slot of ``max_ids_per_owner`` distinct IDs, an upper
    bound the caller derives from its ID layout, so no count reaches the host.
    The all-to-alls use equal splits sized from the local ``max_ids_per_owner``,
    so it must be equal on every rank of ``row_mesh``; derive it from
    rank-uniform quantities such as the table layout and the configured tokens
    per microbatch, never from the local IDs. A mismatch mis-sizes the
    exchange instead of raising. IDs outside ``[0, num_embeddings)`` or more
    distinct IDs than the bound for any owner fail an asynchronous assertion
    on every owner, after the exchange. Reuse the resulting metadata during
    activation recomputation.
    Every rank in the row mesh must participate, including ranks with no IDs.
    """
    if row_mesh.ndim != 1 or row_mesh.mesh_dim_names is None:
        raise ValueError("row_mesh must have one named axis")
    if num_embeddings < 1:
        raise ValueError("num_embeddings must be positive")
    if max_ids_per_owner < 1:
        raise ValueError("max_ids_per_owner must be positive")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must have dtype int32 or int64")
    if input_ids.device.type != row_mesh.device_type:
        raise ValueError("input_ids and row_mesh must use the same device type")

    num_owners = row_mesh.size()
    if num_embeddings % num_owners:
        raise ValueError("num_embeddings must be divisible by the row mesh size")
    rows_per_owner = num_embeddings // num_owners
    row_start = row_mesh.get_local_rank() * rows_per_owner
    # Use the same wire dtype when requesters supply different integer dtypes.
    ids_L = input_ids.reshape(-1).to(torch.int64)
    sorted_ids_L, order_L = ids_L.sort(stable=True)
    first_L = torch.ones_like(sorted_ids_L, dtype=torch.bool)
    first_L[1:] = sorted_ids_L[1:] != sorted_ids_L[:-1]
    # Invalid IDs may map outside [0, num_owners); clamp only to keep routing
    # well-formed until the validity assertion fails on every owner.
    owners_L = sorted_ids_L.div(rows_per_owner, rounding_mode="floor").clamp(
        0, num_owners - 1
    )
    # Sorted distinct IDs are grouped by their contiguous row owner.
    counts_P = torch.zeros(num_owners, dtype=torch.int64, device=ids_L.device)
    counts_P.scatter_add_(0, owners_L, first_L.long())
    slots_L = first_L.long().cumsum(0) - 1 - (counts_P.cumsum(0) - counts_P)[owners_L]
    valid = ((ids_L >= 0) & (ids_L < num_embeddings)).all() & (
        counts_P <= max_ids_per_owner
    ).all()
    # Each owner's row ends with the requester's validity flag; the extra
    # trailing element absorbs duplicate and overflowing IDs.
    request_buffer = torch.full(
        (num_owners * (max_ids_per_owner + 1) + 1,),
        -1,
        dtype=torch.int64,
        device=ids_L.device,
    )
    request_buffer.scatter_(
        0,
        torch.where(
            first_L & (slots_L < max_ids_per_owner),
            owners_L * (max_ids_per_owner + 1) + slots_L,
            request_buffer.numel() - 1,
        ),
        sorted_ids_L,
    )
    requests_PS = request_buffer[:-1].view(num_owners, max_ids_per_owner + 1)
    requests_PS[:, max_ids_per_owner] = valid.long()
    received_PS = wait_tensor(
        all_to_all_single(requests_PS.flatten(), None, None, row_mesh)
    ).view(num_owners, max_ids_per_owner + 1)
    torch._assert_async(
        received_PS[:, max_ids_per_owner].bool().all(),
        "input_ids must be in [0, num_embeddings) with at most max_ids_per_owner "
        "distinct IDs per owner on every requester",
    )
    local_row_ids = (received_PS[:, :max_ids_per_owner].flatten() - row_start).clamp(
        0, rows_per_owner - 1
    )
    inverse_indices = torch.empty_like(ids_L).scatter_(
        0,
        order_L,
        owners_L * max_ids_per_owner + slots_L.clamp(0, max_ids_per_owner - 1),
    )
    return RowShardedEmbeddingMetadata(
        row_mesh=row_mesh,
        input_ids=input_ids,
        local_row_ids=local_row_ids,
        inverse_indices=inverse_indices,
    )


class _OwnerLookup(torch.autograd.Function):
    """Owner lookup plus the response all-to-all, with an explicit backward.

    Forward: each owner reads the requested rows of its local shard and returns
    them to the requesters with one all-to-all over the row mesh. Backward: the
    reverse all-to-all returns the vector gradients to their owners, which sum
    them into their rows in the weight's dtype. The weight gradient is a DTensor
    with the weight's placements, built locally: no other collective runs, and
    DTensor's autograd is not involved.
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        weight_RD: DTensor,
        local_row_ids_Q: torch.Tensor,
        row_mesh: DeviceMesh,
        dtype: torch.dtype | None,
    ) -> torch.Tensor:
        local_weight_RD = weight_RD.to_local()
        ctx.save_for_backward(local_row_ids_Q)
        ctx.row_mesh = row_mesh
        ctx.num_local_rows = local_weight_RD.shape[0]
        ctx.weight_dtype = local_weight_RD.dtype
        ctx.weight_mesh = weight_RD.device_mesh
        ctx.weight_placements = weight_RD.placements
        ctx.weight_shape = weight_RD.shape
        ctx.weight_stride = weight_RD.stride()
        local_vectors_QD = F.embedding(local_row_ids_Q, local_weight_RD).to(
            dtype=dtype or local_weight_RD.dtype
        )
        # TODO: unlike FSDP's ring collectives, this all-to-all keeps NCCL buffers
        # for every DP peer, so its memory grows with DP. Measured only on 16 GPUs.
        return wait_tensor(all_to_all_single(local_vectors_QD, None, None, row_mesh))

    @staticmethod
    def spmd_typecheck(outputs, *, weight_RD, local_row_ids_Q):
        # The weight is a DTensor; the returned vectors differ on every rank.
        rules.ignore(weight_RD)
        rules.ignore(local_row_ids_Q)
        spmd.assert_local_type(
            outputs, {axis: spmd.V for axis in spmd.get_local_type(local_row_ids_Q)}
        )

    @staticmethod
    def backward(ctx, grad_returned_QD: torch.Tensor):  # pyrefly: ignore [bad-override]
        (local_row_ids_Q,) = ctx.saved_tensors
        grad_local_vectors_QD = wait_tensor(
            all_to_all_single(grad_returned_QD.contiguous(), None, None, ctx.row_mesh)
        )
        # The same reduction F.embedding's backward runs, in the weight's dtype.
        # Unused request slots carry zero gradient.
        grad_local_weight_RD = torch.ops.aten.embedding_backward(
            grad_local_vectors_QD.to(ctx.weight_dtype),
            local_row_ids_Q,
            ctx.num_local_rows,
            -1,
            False,
            False,
        )
        grad_weight_RD = DTensor.from_local(
            grad_local_weight_RD,
            ctx.weight_mesh,
            ctx.weight_placements,
            shape=ctx.weight_shape,
            stride=ctx.weight_stride,
            run_check=False,
        )
        return grad_weight_RD, None, None, None


def row_sharded_embedding(
    weight_RD: DTensor,
    metadata: RowShardedEmbeddingMetadata,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Look up owned rows and return vectors to the original requesters.

    ``weight_RD`` is a DTensor sharded ``Shard(0)`` on the row axis that
    ``metadata.row_mesh`` routes over; its other mesh axes (e.g. TP feature
    columns) stay local, so D is the local feature width. The output has shape
    ``[*metadata.input_ids.shape, D]`` and uses ``dtype``
    (the weight's dtype by default). Duplicate IDs are expanded on the requester
    with ``F.embedding`` so their gradients accumulate in the compute dtype,
    as in an ordinary mixed-precision embedding. Owners then sum the requester
    contributions in the master weight's dtype, without mesh-size division.
    ``_OwnerLookup`` spells out the only backward collective.

    The caller owns parameter sharding and FSDP exclusion. The gradient keeps
    the weight's placements. Weights remain fixed until the ordinary optimizer
    step.
    """
    returned_vectors_QD = _OwnerLookup.apply(
        weight_RD, metadata.local_row_ids, metadata.row_mesh, dtype
    )
    return F.embedding(metadata.inverse_indices, returned_vectors_QD).reshape(
        *metadata.input_ids.shape, returned_vectors_QD.shape[-1]
    )


def local_block(weight: DTensor) -> tuple[list[int], list[int]]:
    """This rank's local shape and global offsets of an evenly sharded table.

    Row-owned tables require rows divisible by the DP degree, so every shard
    has the same size.
    """
    mesh = weight.device_mesh
    coordinate = mesh.get_coordinate()
    assert coordinate is not None
    local_shape, offsets = list(weight.shape), [0] * weight.ndim
    # Apply shards in mesh-axis order.
    for mesh_axis, placement in enumerate(weight.placements):
        if isinstance(placement, Shard):
            dim = placement.dim
            assert local_shape[dim] % mesh.size(mesh_axis) == 0
            local_shape[dim] //= mesh.size(mesh_axis)
            offsets[dim] += coordinate[mesh_axis] * local_shape[dim]
    return local_shape, offsets


def checkpoint_fragment(
    local: torch.Tensor,
    *,
    global_shape: tuple[int, int],
    global_offsets: tuple[int, int],
) -> torch.Tensor:
    """Tag a local block with its DCP coordinates so each owner saves only it.

    DCP's public protocol supports coordinate fields on ordinary tensors:
    https://github.com/pytorch/pytorch/blob/1392e1f8e4903657d4391f3bd8fcc9ca8a74b758/torch/distributed/checkpoint/protocol.py
    """
    fragment = cast(CheckpointableTensor, local)
    fragment.global_shape = global_shape
    fragment.global_offsets = (global_offsets,)
    fragment.local_offsets = ((0, 0),)
    fragment.local_sizes = (tuple(local.shape),)
    return local


def max_ids_per_owner(
    head_vocab_sizes: Sequence[int],
    *,
    num_embeddings: int,
    num_tokens: int,
    num_owners: int,
) -> int:
    """Bound the distinct table IDs one requester sends to one row owner.

    Hash head h reads only its contiguous rows ``[offset_h, offset_h + size_h)``,
    once per token, so an owner receives at most ``min(num_tokens, overlap)``
    distinct IDs from each head, where ``overlap`` is the number of the head's
    rows it owns. The bound depends only on the table layout, never on the data.
    """
    rows_per_owner = num_embeddings // num_owners
    offsets = [0]
    for size in head_vocab_sizes:
        offsets.append(offsets[-1] + size)
    return max(
        sum(
            min(num_tokens, max(0, min(end, last) - max(begin, first)))
            for begin, end in zip(offsets[:-1], offsets[1:], strict=True)
        )
        for first, last in (
            (owner * rows_per_owner, (owner + 1) * rows_per_owner)
            for owner in range(num_owners)
        )
    )


def row_sharded_embedding_sharding_config() -> ShardingConfig:
    """DP owns rows; TP splits feature columns of the looked-up vectors."""
    dp, cp, tp = MeshAxisName.DP, MeshAxisName.CP, MeshAxisName.TP
    hashes = spmd.SpmdType(
        {dp: spmd.V, cp: spmd.V, tp: spmd.R}, spmd.PartitionSpec((dp, cp), None)
    )
    output = spmd.SpmdType(
        {dp: spmd.V, cp: spmd.V, tp: spmd.V},
        spmd.PartitionSpec((dp, cp), None, tp),
    )
    return ShardingConfig(
        state_shardings={
            "weight": spmd.SpmdType({dp: spmd.S(0), cp: spmd.R, tp: spmd.S(1)})
        },
        input_shardings={"input": hashes},
        # Callers gather the feature shards to TP-Replicate.
        output_shardings=output,
    )


def row_owner_mesh(parallelism_context: ParallelismContext) -> DeviceMesh | None:
    """The mesh whose ranks own a row-sharded table's rows, or None if local.

    DP ranks own the rows. TP shards the table's columns, which only the
    row-sharded lookup handles, so without a DP mesh (DP=1) under TP the
    size-1 dp_shard mesh owns all rows.
    """
    row_mesh = parallelism_context.get_optional_mesh("dp")
    if row_mesh is None and parallelism_context.get_optional_mesh("tp") is not None:
        row_mesh = parallelism_context.get_mesh("dp_shard")
    return row_mesh


class RowShardedEmbedding(nn.Embedding, Module):
    """Embedding table whose rows are owned by data-parallel ranks.

    Under TP each owner's rows are further split into feature columns. Lookups
    take routing from ``prepare_row_sharded_embedding``; without a row mesh the
    table is an ordinary local embedding. The model excludes the table from
    FSDP with ``exclude_row_sharded_embeddings_from_fsdp``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_embeddings: int
        embedding_dim: int

    row_mesh: DeviceMesh | None

    def __init__(self, config: Config):
        super().__init__(config.num_embeddings, config.embedding_dim)
        self.row_mesh = None

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        global_shape = torch.Size((self.num_embeddings, self.embedding_dim))
        global_stride = self.weight.stride()
        self.row_mesh = row_owner_mesh(parallelism_context)
        if self.row_mesh is not None and self.num_embeddings % self.row_mesh.size():
            # SPMD meta allocation pads uneven shards; owners store only valid rows.
            raise ValueError(
                "RowShardedEmbedding requires num_embeddings divisible by the "
                "DP degree"
            )
        super()._parallelize(parallelism_context)
        if self.row_mesh is not None:
            # The dense SPMD mesh (dp, cp, tp) carries the axes the sharding
            # config declares, so each placement maps directly.
            mesh = parallelism_context.spmd_dense_mesh()
            assert mesh.mesh_dim_names is not None
            assert self._sharding_config is not None
            layout = self._sharding_config.state_shardings["weight"]
            placements = tuple(
                spmd.spmd_type_to_dtensor_placement(layout.local_type[axis])
                for axis in mesh.mesh_dim_names
            )
            self.weight = torch.nn.Parameter(
                DTensor.from_local(
                    self.weight,
                    mesh,
                    placements,
                    shape=global_shape,
                    stride=global_stride,
                    run_check=False,
                ),
                requires_grad=self.weight.requires_grad,
            )

    def forward(
        self,
        input: torch.Tensor,
        *,
        routing: RowShardedEmbeddingMetadata | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if self.row_mesh is None:
            return F.embedding(input, self.weight).to(dtype=dtype or self.weight.dtype)
        if routing is None:
            raise ValueError(
                "A row-owned table requires lookup routing from preprocess_inputs"
            )
        # _parallelize shards the weight's rows over row_mesh (and its feature
        # columns over TP).
        return row_sharded_embedding(cast(DTensor, self.weight), routing, dtype=dtype)


def exclude_row_sharded_embeddings_from_fsdp(module: nn.Module) -> None:
    """Keep ancestor FSDP units from gathering row-owned tables.

    Call before applying FSDP to ``module``. An ignored-only FSDP child keeps
    ancestor FSDP units from gathering the table while retaining their
    lifecycle.
    """
    from torch.distributed.fsdp import fully_shard

    for table in module.modules():
        if isinstance(table, RowShardedEmbedding) and table.row_mesh is not None:
            fully_shard(
                table,
                mesh=table.row_mesh,
                ignored_params={table.get_parameter("weight")},
            )
