# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Experimental value outputs for FlexShard's traced copy-in and copy-out.

CopyOpShard uses the native Shard placement outside graph tracing. During
tracing, its custom ops allocate and fill their own outputs. Collective
launches and waits still appear separately in the graph. These ops run inside
FlexShard's existing autograd boundary and do not define backward formulas.
"""

import math

import torch
from flex_shard.custom_placements import Shard
from flex_shard.flex_shard.utils import is_graph_tracing


@torch.library.custom_op("torchtitan_flex_shard::copy_out", mutates_args=())
def copy_out(
    gathered: torch.Tensor,
    padded_local_numels: list[int],
    num_leading_elements: list[int],
    flattened_shapes: list[int],
    tensor_ranks: list[int],
    world_size: int,
    dtype: torch.dtype,
    local_copy: bool,
) -> list[torch.Tensor]:
    """Return full parameters backed by separate, freshly filled allocations."""
    buffers = [
        torch.empty(world_size * numel, dtype=dtype, device=gathered.device)
        for numel in padded_local_numels
    ]
    if local_copy:
        torch._foreach_copy_(buffers, list(gathered.split(padded_local_numels)))
    else:
        torch.ops.fsdp._all_gather_copy_out_(
            buffers, gathered, padded_local_numels, num_leading_elements, world_size
        )
    outputs, offset = [], 0
    for buffer, rank in zip(buffers, tensor_ranks, strict=True):
        shape = flattened_shapes[offset : offset + rank]
        outputs.append(buffer[: math.prod(shape)].view(shape))
        offset += rank
    return outputs


@copy_out.register_fake
def _copy_out_fake(
    gathered,
    padded_local_numels,
    num_leading_elements,
    flattened_shapes,
    tensor_ranks,
    world_size,
    dtype,
    local_copy,
):
    # Preserve padding and strides as well as shape: SAC reasons about storage.
    outputs, offset = [], 0
    for numel, rank in zip(padded_local_numels, tensor_ranks, strict=True):
        shape = flattened_shapes[offset : offset + rank]
        buffer = torch.empty(world_size * numel, dtype=dtype, device=gathered.device)
        outputs.append(buffer[: math.prod(shape)].view(shape))
        offset += rank
    return outputs


@torch.library.custom_op("torchtitan_flex_shard::copy_in", mutates_args=())
def copy_in(
    gradients: list[torch.Tensor],
    world_size: int,
    num_leading_dims: list[int],
    output_numel: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Pack gradients into a fresh buffer using the existing FSDP copy kernel."""
    output = torch.empty(output_numel, dtype=dtype, device=gradients[0].device)
    torch.ops.fsdp.chunk_cat_mixed_dtype(
        gradients,
        dim=0,
        num_chunks=world_size,
        out=output.view(world_size, -1),
        num_leading_dims=num_leading_dims,
    )
    return output


@copy_in.register_fake
def _copy_in_fake(gradients, world_size, num_leading_dims, output_numel, dtype):
    return torch.empty(output_numel, dtype=dtype, device=gradients[0].device)


class CopyOpShard(Shard):
    """A Shard placement with opaque buffer fills for tracing experiments.

    Select this placement through FlexShard's BucketSpec. Only fresh buffer
    fills change; eager persistent buffers and communication use native Shard.
    This prototype covers ordinary Shard storage, not BlockShard or MXFP8.
    """

    def _copy_out_unshard(
        self,
        gathered,
        infos,
        world_size,
        layout,
        persistent_buffers=None,
        local_copy_out=False,
    ):
        if not is_graph_tracing():
            return super()._copy_out_unshard(
                gathered,
                infos,
                world_size,
                layout,
                persistent_buffers,
                local_copy_out,
            )
        # Reusing an externally owned buffer would violate the custom-op schema.
        assert persistent_buffers is None
        outputs = copy_out(
            gathered,
            list(layout.padded_local_numels),
            [math.prod(info.global_shape[: info.placement.dim]) for info in infos],
            [size for info in infos for size in info.global_shape],
            [len(info.global_shape) for info in infos],
            world_size,
            infos[0].unsharded_dtype,
            local_copy_out,
        )
        return outputs, []

    def _pack_reduce_scatter_grad(self, tensors, infos, world_size):
        if not is_graph_tracing():
            return super()._pack_reduce_scatter_grad(tensors, infos, world_size)
        # Keep Shard's layout and noncontiguous-gradient handling. Only the
        # allocation and chunk-cat fill move inside the custom op.
        tensors = list(tensors)
        num_leading_dims = [0] * len(tensors)
        if world_size > 1:
            for index, (tensor, info) in enumerate(zip(tensors, infos, strict=True)):
                if info.placement.dim == 0:
                    continue
                if tensor.is_contiguous():
                    num_leading_dims[index] = info.placement.dim
                else:
                    tensors[index] = torch.cat(
                        torch.chunk(tensor, world_size, dim=info.placement.dim), dim=0
                    )
        padded_sizes = []
        for tensor, leading_dims in zip(tensors, num_leading_dims, strict=True):
            shape = list(tensor.shape)
            if leading_dims == 0:
                shape[0] = ((shape[0] + world_size - 1) // world_size) * world_size
            padded_sizes.append(torch.Size(shape))
        output = copy_in(
            tensors,
            world_size,
            num_leading_dims,
            sum(shape.numel() for shape in padded_sizes),
            infos[0].grad_reduce_dtype,
        )
        return output, Shard._ReduceGradLayout(padded_sizes)
