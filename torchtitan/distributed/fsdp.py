# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# TODO: Move this module into storage_sharding/ as its callers move onto
# StorageShardingConfig: decoder_storage_sharding_units and the mesh resolvers,
# which both configs use, to protocol.py, and the FSDP2-only helpers to fsdp.py.
# It stays here until then, so code that still calls FSDP2 directly (models that
# override _apply_fsdp, GraphTrainer) doesn't change.

import logging
from typing import Any, cast, NamedTuple, TYPE_CHECKING

import torch
import torch.nn as nn
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    DataParallelMeshDims,
    fully_shard,
    MixedPrecisionPolicy,
)
from torch.distributed.tensor import Shard

from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.distributed.fsdp_lifecycle import complete_fsdp_grouped_forward
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.storage_sharding.protocol import SymmMemScope
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import MoE

__all__ = [
    "StorageShardingUnit",
    "apply_fsdp_to_multimodal_encoder",
    "decoder_storage_sharding_units",
    "disable_fsdp_gradient_division",
    "enable_fsdp_reduce_scatter_native_copy",
    "enable_fsdp_symm_mem",
    "post_validate_fsdp_for_accelerator_graph",
    "get_fsdp_reshard_after_forward_policy",
    "linear_param_shard_placements",
    "mixed_precision_policy",
    "resolve_fsdp_mesh",
    "resolve_sparse_fsdp_mesh",
    "maybe_store_frozen_params_in_param_dtype_",
]

logger = logging.getLogger(__name__)


def post_validate_fsdp_for_accelerator_graph(model_parts: list[nn.Module]) -> None:
    """Finish grouped forwards and release full parameters for pool reuse.

    Eager and captured validation use the same cleanup. With ChunkedLossWrapper,
    the model skips lm_head, then the loss calls it after the root forward.
    A group containing norm and lm_head can still have norm pending. Validation
    has no backward callback to clear this state.
    """
    for model in model_parts:
        for module in model.modules():
            if not isinstance(module, FSDPModule):
                continue
            complete_fsdp_grouped_forward(module, None)
            module.reshard()


if TYPE_CHECKING:
    from torchtitan.models.common.decoder import Decoder


_DENSE_STORAGE_AXES = ["dp_replicate", "dp_shard", "cp", "tp"]
_SPARSE_STORAGE_AXES = ["dp_replicate", "edp_shard", "ep"]


def linear_param_shard_placements(
    module: nn.Module,
    *,
    include_unstacked_grouped: bool = False,
) -> dict[nn.Parameter, Shard]:
    """Shard linear parameters along their matrix-row dimension.

    A stacked Linear stores weight as ``[N, F, D]`` and bias as ``[N, F]``.
    A GroupedLinear prepends its group dimension, producing ``[E, N, F, D]``
    for stacked weights. FSDP's default ``Shard(0)`` would split a logical
    projection or group dimension, so shard the matrix rows instead.

    Args:
        module: Module tree whose linear parameters should be inspected.
        include_unstacked_grouped: Also return ordinary ``[E, F, D]`` grouped
            weights. This is used when the expert dimension is too small for
            the E/FSDP mesh and expert weights must shard their matrix rows.
    """
    placements: dict[nn.Parameter, Shard] = {}
    for child in module.modules():
        if isinstance(child, GroupedLinear):
            if child.num_linears == 1 and not include_unstacked_grouped:
                continue
        elif not isinstance(child, nn.Linear) or getattr(child, "num_linears", 1) == 1:
            continue
        weight = cast(nn.Parameter, child.weight)
        placements[weight] = Shard(weight.ndim - 2)
        if (bias := getattr(child, "bias", None)) is not None:
            placements[bias] = Shard(bias.ndim - 1)
    return placements


class StorageShardingUnit(NamedTuple):
    """Modules that a ``StorageShardingConfig`` shards together: one ``fully_shard``
    call with FSDP2, or one bucket with FlexShard.

    ``placements`` holds every parameter whose placement isn't ``Shard(0)``,
    plus all routed-expert parameters. ``routed_experts`` is the block's routed
    experts. Expert parallelism shards the parameters whose declared layout has
    the EP axis, normally the routed experts', over a separate mesh.
    """

    modules: list[nn.Module]
    reshard_after_forward: bool
    placements: dict[nn.Parameter, Shard]
    routed_experts: nn.Module | None = None


def decoder_storage_sharding_units(
    model: "Decoder",
    *,
    dp_mesh: DeviceMesh,
    reshard_after_forward_policy: str,
    pp_enabled: bool,
    ep_degree: int = 1,
    edp_mesh: DeviceMesh | None = None,
) -> tuple[
    StorageShardingUnit | None, StorageShardingUnit | None, list[StorageShardingUnit]
]:
    """Return a decoder's sharding units as
    ``(embedding, norm_and_lm_head, blocks)``.

    The embedding unit also holds the norm and output projection when weights
    are tied, and there is no ``norm_and_lm_head`` unit then. Each transformer
    block is a unit. The root unit, ``fully_shard(model)``, takes the parameters
    left over and doesn't reshard after forward.

    Args:
        model: The decoder.
        dp_mesh: The FSDP mesh, from ``resolve_fsdp_mesh``.
        reshard_after_forward_policy: "default", "always" or "never".
        pp_enabled: Whether pipeline parallelism is enabled.
        ep_degree: The expert-parallel degree.
        edp_mesh: The FSDP mesh for params whose declared layout has the EP
            axis, when ``ep_degree > 1``.
    """
    reshard_after_forward = get_fsdp_reshard_after_forward_policy(
        reshard_after_forward_policy, pp_enabled
    )
    embedding = norm_and_lm_head = None
    if model.enable_weight_tying:
        # When weights are tied, tok_embeddings and output share the same parameter.
        # Group them together in one FSDP unit to avoid duplicate all-gathers.
        embedding = StorageShardingUnit(
            [
                m
                for m in (model.tok_embeddings, model.norm, model.lm_head)
                if m is not None
            ],
            reshard_after_forward_policy == "always",
            {},
        )
    else:
        if model.tok_embeddings is not None:
            embedding = StorageShardingUnit(
                [model.tok_embeddings], reshard_after_forward, {}
            )
        # As an optimization, do not reshard_after_forward the last layers
        # by default since FSDP would prefetch them immediately.
        if model.norm is not None and model.lm_head is not None:
            norm_and_lm_head = StorageShardingUnit(
                [model.norm, model.lm_head],
                reshard_after_forward_policy == "always",
                {},
            )

    blocks = []
    for transformer_block in model.layers.values():
        # A stacked Linear keeps W1/W3 separate from the matrix-row dimension.
        # Shard matrix rows so every rank retains both projections.
        placements = linear_param_shard_placements(transformer_block)
        moe = next(
            (m for m in transformer_block.children() if isinstance(m, MoE)), None
        )
        if moe is not None:
            if ep_degree > 1:
                assert edp_mesh is not None
                expert_sharding_size = edp_mesh["edp_shard"].size() * ep_degree
            else:
                # FSDP cuts dim 0 only over its shard axes: ``dp_shard``,
                # plus ``cp`` when CP is on (see ``resolve_fsdp_mesh``).
                # ``dp_replicate`` replicates, and ``tp`` shards other dims
                # via the TP plan, so neither divides dim 0.
                expert_sharding_size = dp_mesh["dp_shard"].size()
                if "cp" in (dp_mesh.mesh_dim_names or ()):
                    expert_sharding_size *= dp_mesh["cp"].size()
            placements.update(
                {param: Shard(0) for param in moe.routed_experts.parameters()}
            )
            # Experts may shard their output features when there are more
            # expert shards than experts.
            if expert_sharding_size > moe.num_experts:
                placements.update(
                    linear_param_shard_placements(
                        moe.routed_experts,
                        include_unstacked_grouped=True,
                    )
                )
        blocks.append(
            StorageShardingUnit(
                [transformer_block],
                reshard_after_forward,
                placements,
                None if moe is None else moe.routed_experts,
            )
        )
    return embedding, norm_and_lm_head, blocks


def resolve_fsdp_mesh(
    parallelism_context: ParallelismContext,
    *,
    shard_on_cp_axis: bool = True,
) -> tuple[DeviceMesh, DataParallelMeshDims | None]:
    """Select the dense storage mesh and DataParallelMeshDims.

    ``dp_shard`` is always included (force-kept-alive in the dense storage mesh
    even at size 1) so FSDP can pick the DP submesh out of the multi-axis
    storage mesh inside ``DeviceMesh._concatenate([dp_mesh, tp_mesh])``.

    ``shard_on_cp_axis=False`` leaves CP in the storage mesh but outside FSDP's
    reduction axes. Parameters must then be CP-invariant, with their gradient
    contributions already reduced across CP before FSDP reduction.
    """
    storage_mesh = parallelism_context.get_activated_mesh(_DENSE_STORAGE_AXES)
    assert storage_mesh is not None

    if storage_mesh.size() == 1:
        # ``assert_type`` filters out inactive size-1 axes, so params get no
        # annotations under a size-1 full mesh. That leaves ``fully_shard()``
        # with no SPMD annotations to translate to DTensor params, so do not
        # pass a DataParallelMeshDims object to FSDP.
        return storage_mesh, None

    shard_axes = ["dp_shard"]
    if parallelism_context.cp_enabled and shard_on_cp_axis:
        shard_axes.append("cp")
    shard: str | tuple[str, ...] = (
        tuple(shard_axes) if len(shard_axes) > 1 else shard_axes[0]
    )
    replicate = "dp_replicate" if parallelism_context.dp_replicate_enabled else None

    return storage_mesh, DataParallelMeshDims(shard=shard, replicate=replicate)


def resolve_sparse_fsdp_mesh(
    parallelism_context: ParallelismContext,
) -> tuple[DeviceMesh | None, DataParallelMeshDims | None]:
    """Sparse counterpart of ``resolve_fsdp_mesh`` for routed experts.

    Returns ``(None, None)`` when EP is disabled; otherwise the sparse
    storage mesh + sparse DP axes. The FSDP axis is ``edp_shard`` and
    ``dp_replicate`` is shared with the dense path.
    """
    if not parallelism_context.ep_enabled:
        return None, None
    sparse_mesh = parallelism_context.get_activated_mesh(_SPARSE_STORAGE_AXES)
    assert sparse_mesh is not None
    replicate = "dp_replicate" if parallelism_context.dp_replicate_enabled else None
    return sparse_mesh, DataParallelMeshDims(shard="edp_shard", replicate=replicate)


def disable_fsdp_gradient_division(model: nn.Module) -> None:
    """
    Disable FSDP's automatic gradient division for all FSDP modules.

    Set gradient_divide_factor=1.0 to disable FSDP's automatic gradient division.
    We handle gradient scaling ourselves in the training loop with global token count.

    Note: This also works for ReplicateModule since it inherits from FSDPModule.

    Args:
        model: The model containing FSDP-wrapped or Replicate-wrapped modules
    """
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)


def enable_fsdp_symm_mem(model: nn.Module, scope: SymmMemScope) -> None:
    """Enable symmetric-memory communication for the FSDP modules ``scope`` selects."""
    if scope is None:
        return
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        if scope == "dense" and any(isinstance(m, MoE) for m in module.children()):
            continue
        module.set_force_sum_reduction_for_comms(True)
        module.set_symm_mem_for_comm()


def enable_fsdp_reduce_scatter_native_copy(model: nn.Module, enable: bool) -> None:
    """Install PyTorch's native-copy reduce-scatter input hook on every FSDP module."""
    if not enable:
        return

    try:
        from torch.distributed.fsdp.experimental import (
            reduce_scatter_input_fn_with_native_copy,
        )
    except ImportError as exc:
        raise RuntimeError(
            "parallelism.storage_sharding.reduce_scatter_native_copy requires "
            "torch.distributed.fsdp.experimental.reduce_scatter_input_fn_with_native_copy "
            f"(not available in torch {torch.__version__})."
        ) from exc

    if not hasattr(FSDPModule, "set_reduce_scatter_input_fn"):
        raise RuntimeError(
            "parallelism.storage_sharding.reduce_scatter_native_copy requires "
            "FSDPModule.set_reduce_scatter_input_fn "
            f"(not available in torch {torch.__version__})."
        )

    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_reduce_scatter_input_fn(
                reduce_scatter_input_fn_with_native_copy, recurse=False
            )


def get_fsdp_reshard_after_forward_policy(
    reshard_after_forward_policy: str, pp_enabled: bool
) -> bool:
    """Resolve a reshard_after_forward policy string to a boolean.

    Args:
        reshard_after_forward_policy: One of "always", "never", or "default".
        pp_enabled: Whether pipeline parallelism is enabled.

    Returns:
        Boolean indicating whether to reshard after forward.
    """
    match reshard_after_forward_policy:
        case "always":
            return True
        case "never":
            return False
        case "default":
            # For PP, by default do not reshard after forward to avoid per-microbatch
            # all-gathers, which can be expensive and non-overlapped
            return not pp_enabled
        case _:
            raise ValueError(
                f"Invalid reshard_after_forward_policy: {reshard_after_forward_policy}."
            )


def mixed_precision_policy(
    module: Module,
    *,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    cast_forward_inputs: bool = True,
) -> MixedPrecisionPolicy:
    """Build the FSDP mixed precision policy for the parameters of ``module``.

    Parameters listed in their module's ``preserve_dtype_params`` are
    all-gathered and computed in the wider of their own dtype and
    ``param_dtype``; the rest in ``param_dtype``.
    Call before ``fully_shard`` replaces the parameters: the override matches
    parameters by identity.
    """
    preserved = {param for _, param in module.named_preserve_dtype_params()}

    def param_dtype_override_fn(param: nn.Parameter) -> torch.dtype | None:
        if param not in preserved:
            return None
        return torch.promote_types(param.dtype, param_dtype)

    return MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=cast_forward_inputs,
        param_dtype_override_fn=param_dtype_override_fn if preserved else None,
    )


def maybe_store_frozen_params_in_param_dtype_(
    module: Module, precision: PrecisionConfig
) -> None:
    """Store the frozen parameters of ``module`` in ``precision.param_dtype`` when
    it is narrower than ``precision.dtype``.

    A frozen parameter is never updated and FSDP computes it in ``param_dtype``,
    so a wider dtype only costs memory. Parameters listed in
    ``preserve_dtype_params`` keep their dtype. Each tensor is
    swapped rather than assigned to ``param.data``, because setting ``.data`` would
    leave a quantized tensor subclass's inner tensor in the old dtype. Parameter
    identity (tied weights) and attributes (e.g. the SPMD type) are kept. Call
    before ``fully_shard``, which records parameter dtypes.
    """
    param_dtype = TORCH_DTYPE_MAP[precision.param_dtype]
    if param_dtype.itemsize >= TORCH_DTYPE_MAP[precision.dtype].itemsize:
        return
    preserved = {param for _, param in module.named_preserve_dtype_params()}
    for param in module.parameters():
        if param.requires_grad or param in preserved or param.dtype == param_dtype:
            continue
        new_param = nn.Parameter(param.detach().to(param_dtype), requires_grad=False)
        for name, value in param.__dict__.items():
            new_param.__dict__.setdefault(name, value)
        torch.utils.swap_tensors(param, new_param)


def apply_fsdp_to_multimodal_encoder(
    encoder: Module,
    dp_mesh: DeviceMesh,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    reshard_after_forward_policy: str = "default",
    pp_enabled: bool = False,
    cpu_offload: bool = False,
    *,
    dp_mesh_dims: DataParallelMeshDims | None = None,
    unshard_in_current_stream: bool = False,
) -> None:
    """Apply FSDP to a multimodal encoder as a single unit.

    One all-gather for all encoder parameters is more efficient than per-layer
    sharding for the relatively small modality tower. Call before
    ``FullyShardConfig.apply_to_decoder`` so the encoder is already sharded.

    ``cpu_offload`` must match the decoder's,
    ``parallelism.storage_sharding.enable_cpu_offloading``. Under it the trainer
    materializes the whole model on CPU, so an encoder sharded without
    ``CPUOffloadPolicy`` keeps CPU parameters while FSDP produces CUDA gradients
    for them, and backward dies with "attempting to assign a gradient with device
    type 'cuda' to a tensor with device type 'cpu'".
    """
    if unshard_in_current_stream:
        # The explicit prefetching chain in FullyShardConfig.apply_to_decoder does not
        # cover encoders, so their all-gathers would not overlap with compute.
        raise ValueError(
            "parallelism.storage_sharding.unshard_in_current_stream is not supported "
            "for models with multimodal encoders."
        )
    mp_policy = mixed_precision_policy(
        encoder, param_dtype=param_dtype, reduce_dtype=reduce_dtype
    )
    reshard_after_forward = get_fsdp_reshard_after_forward_policy(
        reshard_after_forward_policy, pp_enabled=pp_enabled
    )
    fsdp_config: dict[str, Any] = {
        "mesh": dp_mesh,
        "mp_policy": mp_policy,
        "reshard_after_forward": reshard_after_forward,
        "dp_mesh_dims": dp_mesh_dims,
    }
    if cpu_offload:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()
    fully_shard(encoder, **fsdp_config)
