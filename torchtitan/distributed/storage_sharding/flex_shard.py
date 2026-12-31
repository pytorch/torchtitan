# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FlexShard (meta-pytorch/flex_shard) as a ``StorageShardingConfig``, in place of
FSDP2's ``fully_shard``.

With ``parallelism.storage_sharding=FlexShardConfig()``, ``apply_to_decoder``
gives FlexShard one bucket per mesh in each FSDP2 unit, with the same mixed
precision and reshard policy.
For unquantized units, the buckets' collectives match FSDP2's byte for byte, so
training from the same parameters is bitwise identical. Units containing
``MXFP8Linear`` weights partition those weights into units of up to 128 rows
and all-gather them in 32x32 MXFP8 (using ``MixedBucketPlacement`` when a unit
mixes dense and MXFP8 parameters in one collective).

With expert parallelism, ``fully_shard`` gives an MoE block one group per mesh,
and the block gets one bucket per group: the parameters whose SPMD type has the
``ep`` axis on ``edp_shard``, the rest on ``dp_shard``. torchtitan declares what
EP did to each of the former from its type on ``ep``: split it, as the routed
experts' weights, which becomes the parameter's outer layout; or replicated it,
as ``output_postprocess``'s weight, whose grad is then summed over ``ep``.

FlexShard parameters and grads are plain local shards, with no DTensor.
``apply_to_decoder`` wraps each FlexShard parameter's ``param_init`` function
with flex_shard's ``init_from_full``: it fills the full parameter and the shard
keeps its part, as one device would initialize it, while each of FSDP2's DTensor
shards draws its own random values. ``_grad_norm`` reduces a bucket's grad norm
as DTensor does. Two more differences change only memory and
communication. FSDP2 skips the embedding's backward all-gather
(``set_unshard_in_backward``), which FlexShard can't yet, so it gathers the
embedding again in backward, with the same values. And an MoE block's expert
bucket hooks the routed experts, not the block, so FlexShard reshards them as
soon as the routed experts finish forward or backward, while FSDP2 keeps the
block's expert group unsharded until the whole block finishes. FlexShard is
imported only when it is selected.
"""

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from typing import Any, TYPE_CHECKING

import spmd_types as spmd
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from torchtitan.distributed.storage_sharding.protocol import StorageShardingConfig
from torchtitan.tools.utils import has_cuda_capability

if TYPE_CHECKING:
    # pyrefly: ignore [missing-import]
    from flex_shard import BucketSpec, Placement
    from spmd_types import SpmdType
    from torch.distributed.fsdp import DataParallelMeshDims

    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.components.loss import Loss
    from torchtitan.components.optim import Optim
    from torchtitan.config import DebugConfig, PrecisionConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.fsdp import StorageShardingUnit
    from torchtitan.models.base.model import BaseModel
    from torchtitan.models.common.decoder import Decoder

logger = logging.getLogger(__name__)

__all__ = ["FlexShardConfig"]


@dataclass(kw_only=True, slots=True)
class FlexShardConfig(StorageShardingConfig):
    """FlexShard matches FSDP2's collectives for unquantized buckets.
    ``validate_model`` and ``validate_trainer`` reject unsupported features. Each
    rejection is temporary: it goes once FlexShard supports the feature."""

    def validate_model(
        self,
        model_config: "BaseModel.Config",
        *,
        parallelism: "ParallelismConfig",
        training: "TrainingConfig",
        debug: "DebugConfig",
        precision: "PrecisionConfig",
    ) -> None:
        from torchtitan.config import TORCH_DTYPE_MAP
        from torchtitan.distributed.accelerator_graph import (
            accelerator_graphs_supported,
        )
        from torchtitan.distributed.parallelism_context import MeshAxisName
        from torchtitan.models.base.module import Module
        from torchtitan.models.common.decoder import Decoder
        from torchtitan.models.common.lora import is_lora_config
        from torchtitan.quantization.mxfp8 import MXFP8Linear
        from torchtitan.quantization.utils import (
            has_mxfp8_grouped_linear,
            has_mxfp8_linear,
            has_nvfp4_quantization,
            missing_mxfp8_cutedsl_packages,
        )

        # TODO: Remove each rejection once FlexShard supports the feature.
        unsupported = [
            f"parallelism.{name}={degree}"
            for name, degree in (
                (
                    "data_parallel_replicate_degree",
                    parallelism.data_parallel_replicate_degree,
                ),
                ("tensor_parallel_degree", parallelism.tensor_parallel_degree),
                ("context_parallel_degree", parallelism.context_parallel_degree),
                ("pipeline_parallel_degree", parallelism.pipeline_parallel_degree),
            )
            if degree != 1
        ]
        if self.symm_mem_scope is not None:
            unsupported.append(
                f"parallelism.storage_sharding.symm_mem_scope={self.symm_mem_scope!r}"
            )
        if self.enable_cpu_offloading:
            unsupported.append(
                "parallelism.storage_sharding.enable_cpu_offloading=True"
            )
        if self.unshard_in_current_stream:
            unsupported.append(
                "parallelism.storage_sharding.unshard_in_current_stream=True"
            )
        if self.defer_gradient_reduction:
            # FlexShard has no equivalent of FSDP2's set_is_last_backward.
            unsupported.append(
                "parallelism.storage_sharding.defer_gradient_reduction=True"
            )

        # Decoder._apply_fsdp is the only path that applies storage sharding, so
        # a model that overrides it would shard with FSDP2.
        model_cls = model_config._owner
        if getattr(model_cls, "_apply_fsdp", None) is not Decoder._apply_fsdp:
            name = (
                type(model_config).__qualname__
                if model_cls is None
                else model_cls.__name__
            )
            unsupported.append(f"models that override Decoder._apply_fsdp ({name})")
        # FlexShard's Shard placement all-gathers a bucket in one dtype.
        if any(
            module_config.preserve_dtype_params
            for _, module_config, _, _ in model_config.traverse(
                Module.Config, recurse=True
            )
        ):
            unsupported.append("preserve_dtype_params")
        # maybe_store_frozen_params_in_param_dtype_ stores frozen parameters in
        # precision.param_dtype when it is narrower than precision.dtype, while
        # trainable parameters stay in precision.dtype. A LoRA projection owns
        # both a frozen base weight and trainable adapters in the same bucket,
        # and FlexShard requires one storage dtype per bucket.
        if TORCH_DTYPE_MAP[precision.param_dtype].itemsize < TORCH_DTYPE_MAP[
            precision.dtype
        ].itemsize and any(
            is_lora_config(module_config)
            for _, module_config, _, _ in model_config.traverse(
                Module.Config, recurse=True
            )
        ):
            unsupported.append(
                "LoRA adapters with narrower "
                f"precision.param_dtype={precision.param_dtype!r} than "
                f"precision.dtype={precision.dtype!r} "
                "(set precision.dtype=precision.param_dtype for uniform bucket dtypes)"
            )
        # FlexShard parameters are plain local shards, and only param_init
        # initializes them as one device would: apply_to_decoder wraps it with
        # init_from_full. reset_parameters() would draw every rank's shard as the
        # whole parameter, with the same values. Norms without an elementwise
        # affine have no parameters for it to draw.
        if any(
            module_config.param_init is None
            and callable(getattr(module_config._owner, "reset_parameters", None))
            and getattr(module_config, "elementwise_affine", True)
            for _, module_config, _, _ in model_config.traverse(
                Module.Config, recurse=True
            )
        ):
            unsupported.append(
                "modules initialized by reset_parameters() (set param_init)"
            )
        mxfp8_linear_enabled = has_mxfp8_linear(model_config)
        if has_nvfp4_quantization(model_config):
            unsupported.append("NVFP4 weights")
        if has_mxfp8_grouped_linear(model_config):
            unsupported.append("MXFP8 grouped linear weights")
        if mxfp8_linear_enabled:
            assert MXFP8Linear is not None
            if not has_cuda_capability(10, 0) or has_cuda_capability(11, 0):
                unsupported.append("MXFP8 on architectures outside SM 10.x")
            if precision.param_dtype != "bfloat16":
                unsupported.append(
                    f"MXFP8 with precision.param_dtype={precision.param_dtype!r} "
                    "(requires 'bfloat16')"
                )
            if (
                isinstance(model_config, Decoder.Config)
                and model_config.enable_weight_tying
                and isinstance(model_config.lm_head, MXFP8Linear.Config)
            ):
                unsupported.append("MXFP8 lm_head with enable_weight_tying=True")
            if parallelism.expert_parallel_degree > 1 and any(
                isinstance(module_config, MXFP8Linear.Config)
                and module_config.sharding_config is not None
                and any(
                    MeshAxisName.EP in layout.local_type
                    for layout in module_config.sharding_config.state_shardings.values()
                )
                for _, module_config, _, _ in model_config.traverse(
                    Module.Config, recurse=True
                )
            ):
                unsupported.append("MXFP8Linear weights on the expert mesh")

        if not training.disable_accelerator_graphs and accelerator_graphs_supported():
            unsupported.append(
                "accelerator graphs (set training.disable_accelerator_graphs=True)"
            )
        if debug.spmd_typechecking:
            unsupported.append("debug.spmd_typechecking")
        self._raise_if_unsupported(unsupported)
        # Checked here because flex_shard is imported only once the model is
        # sharded, after distributed init and the model build.
        if find_spec("flex_shard") is None:
            raise ImportError(
                "parallelism.storage_sharding=FlexShardConfig() needs flex_shard "
                "(github.com/meta-pytorch/flex_shard), which isn't installed. "
                ".github/workflows/unit_test_gpu.yaml installs the commit torchtitan "
                "is tested with."
            )
        if mxfp8_linear_enabled:
            missing_cutedsl = missing_mxfp8_cutedsl_packages()
            if missing_cutedsl:
                raise ImportError(
                    "MXFP8Linear with parallelism.storage_sharding=FlexShardConfig() "
                    f"needs {', '.join(missing_cutedsl)}."
                )

    def validate_trainer(
        self,
        *,
        loss: "Loss.Config",
        checkpointer: "CheckpointManager.Config | None",
        optim: "Optim.Config",
        trainer: type | None,
    ) -> None:
        from torchtitan.components.loss import ChunkedLossWrapper
        from torchtitan.components.optim import DistMuon, GradientClipper
        from torchtitan.trainer import Trainer

        # TODO: Remove each rejection once FlexShard supports the feature. They
        # read the loss, checkpointer, optimizers and trainer, which
        # validate_model_training_config (config/validation.py), where
        # validate_model runs, doesn't receive, so TrainingEngine.Config's
        # __post_init__ calls this method instead.
        unsupported = []
        if isinstance(loss, ChunkedLossWrapper.Config):
            unsupported.append("ChunkedLossWrapper")
        if checkpointer is not None:
            unsupported.append("checkpointing")
        if optim.ema is not None:
            unsupported.append("optim.ema")
        if any(isinstance(o, DistMuon.Config) for o in optim.optimizer.optimizers):
            # DistMuon needs DTensor parameters.
            unsupported.append("DistMuon")
        # Only GradientClipper is known to clip through the storage sharding
        # config.
        # Another clipper might clip FlexShard's plain local shards by each rank's
        # own norm, with no error.
        if type(optim.gradient_clipper) is not GradientClipper.Config:
            unsupported.append(
                "gradient clippers other than GradientClipper "
                f"({type(optim.gradient_clipper).__qualname__})"
            )

        # Other trainers shard, reduce or publish parameters in ways that FlexShard
        # doesn't support yet: GraphTrainer shards with SimpleFSDP, TorchFT's
        # cross-replica all-reduce hooks FSDP2's parameter groups, and the RL
        # trainer publishes state_dict(), which holds local shards, as full weights.
        if trainer is not Trainer:
            name = (
                "None"
                if trainer is None
                else f"{trainer.__module__}.{trainer.__qualname__}"
            )
            unsupported.append(
                f"trainers other than torchtitan.trainer.Trainer ({name})"
            )
        self._raise_if_unsupported(unsupported)

    def apply_to_decoder(
        self,
        model: "Decoder",
        *,
        dp_mesh: DeviceMesh,
        dp_mesh_dims: "DataParallelMeshDims | None",
        edp_mesh: DeviceMesh | None,
        edp_mesh_dims: "DataParallelMeshDims | None",
        pp_enabled: bool,
        precision: "PrecisionConfig",
    ) -> None:
        """Shard ``model`` with FlexShard (meta-pytorch/flex_shard).

        Each bucket names the unit's modules, with its placements and reshard
        setting, and a root bucket takes the parameters left over, as
        ``fully_shard(model)`` does. Gradients are summed over ``dp_mesh`` without
        division, as ``disable_fsdp_gradient_division`` makes FSDP2 do. Unquantized
        buckets match FSDP2's collectives byte for byte; buckets holding
        ``MXFP8Linear`` weights use ``Mxfp8BucketedBlockShard`` (inside
        ``MixedBucketPlacement`` when paired with dense parameters) so each rank
        quantizes block-aligned chunks to 32x32 MXFP8 before all-gather. Each
        sharded parameter's ``param_init`` function is wrapped with flex_shard's
        ``init_from_full``, so the shards start as one device's initialization.

        With expert parallelism, ``edp_mesh`` is the sparse mesh, with the
        ``edp_shard`` and ``ep`` axes. ``fully_shard`` splits an MoE block into one
        group per mesh, so the block gets two buckets: the parameters whose SPMD
        type has the ``ep`` axis on ``edp_shard``, and its other parameters on
        ``dp_mesh``. The buckets prefetch as ``FullyShardConfig.apply_to_decoder``
        sets FSDP2's groups to.
        """
        from torchtitan.config import TORCH_DTYPE_MAP
        from torchtitan.distributed.fsdp import decoder_storage_sharding_units
        from torchtitan.quantization.mxfp8 import MXFP8Linear

        # FlexShard's buckets are 1D: validate_model allows only dp_shard and ep.
        del dp_mesh_dims, edp_mesh_dims
        mxfp8_modules = [
            module
            for module in model.modules()
            if MXFP8Linear is not None and isinstance(module, MXFP8Linear)
        ]
        if mxfp8_modules and precision.param_dtype != "bfloat16":
            raise ValueError(
                "parallelism.storage_sharding=FlexShardConfig() with MXFP8Linear "
                "requires precision.param_dtype='bfloat16'; "
                f"got {precision.param_dtype!r}."
            )

        dense_mesh, expert_mesh = self._resolve_meshes(
            dp_mesh=dp_mesh, edp_mesh=edp_mesh
        )
        embedding, norm_and_lm_head, blocks = decoder_storage_sharding_units(
            model,
            dp_mesh=dp_mesh,
            reshard_after_forward_policy=self.reshard_after_forward,
            pp_enabled=pp_enabled,
            ep_degree=1 if edp_mesh is None else edp_mesh["ep"].size(),
            edp_mesh=edp_mesh,
        )
        units = [unit for unit in (embedding, norm_and_lm_head) if unit is not None]
        units += blocks
        # The MoE blocks' parameters that FSDP2 stores over edp_mesh.
        expert_param_layouts = {}
        if edp_mesh is not None:
            for unit in units:
                if unit.routed_experts is not None:
                    expert_param_layouts |= self._expert_param_layouts(unit.modules)
        if any(module.weight in expert_param_layouts for module in mxfp8_modules):
            raise ValueError(
                "parallelism.storage_sharding=FlexShardConfig() does not support "
                "MXFP8Linear weights on the expert mesh yet."
            )

        # Partition unit and root parameters once before mutating the model
        # (unwrapping MXFP8 weights or declaring EP layouts), and validate that
        # every bucket shares a single storage dtype.
        unit_partitions: list[
            tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]
        ] = []
        params_in_units: set[torch.nn.Parameter] = set()
        for unit in units:
            unit_params = [
                param for module in unit.modules for param in module.parameters()
            ]
            params_in_units.update(unit_params)
            if expert_mesh is None or unit.routed_experts is None:
                unit_partitions.append((unit_params, []))
            else:
                unit_partitions.append(
                    (
                        [p for p in unit_params if p not in expert_param_layouts],
                        [p for p in unit_params if p in expert_param_layouts],
                    )
                )
        root_params = [
            param
            for _, param in model.named_parameters()
            if param not in params_in_units
        ]
        for bucket_params in (
            *(
                params
                for dense_params, expert_params in unit_partitions
                for params in (dense_params, expert_params)
            ),
            root_params,
        ):
            dtypes = {param.dtype for param in bucket_params}
            if len(dtypes) > 1:
                dtype_names = ", ".join(sorted(str(d) for d in dtypes))
                raise ValueError(
                    "parallelism.storage_sharding=FlexShardConfig() requires "
                    "every parameter in a bucket to share one storage dtype; "
                    f"got mixed dtypes ({dtype_names})."
                )

        # flex_shard is an optional dependency, needed only for FlexShardConfig.
        # pyrefly: ignore [missing-import]
        from flex_shard import (
            BucketSpec,
            custom_placements,
            flex_shard,
            MixedPrecisionPolicy,
        )

        # FlexShard shards plain parameters and builds the quantized wrapper
        # only for the lifetime of the gathered weight.
        unwrapped_by_old: dict[torch.nn.Parameter, torch.nn.Parameter] = {}
        for module in mxfp8_modules:
            old_weight = module.weight
            new_weight = module.unwrap_fsdp_weight_()
            assert isinstance(old_weight, torch.nn.Parameter)
            assert isinstance(new_weight, torch.nn.Parameter)
            unwrapped_by_old[old_weight] = new_weight
        mxfp8_weights = set(unwrapped_by_old.values())
        if edp_mesh is not None:
            expert_param_layouts = {
                unwrapped_by_old.get(param, param): layout
                for param, layout in expert_param_layouts.items()
            }
            self._declare_expert_parallelism(
                model, expert_param_layouts, edp_mesh=edp_mesh
            )
        mp_policy = MixedPrecisionPolicy(
            param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
            reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
        )
        # Shard dims other than 0, which FSDP2 gets from shard_placement_fn.
        shard_dims = {
            unwrapped_by_old.get(param, param): placement.dim
            for unit in units
            for param, placement in unit.placements.items()
        }

        def placement_fn(
            named_params: list[tuple[str, torch.nn.Parameter]],
            mesh: DeviceMesh,
        ) -> "dict[str, tuple[Placement, ...]]":
            del mesh
            return {
                fqn: (custom_placements.Shard(shard_dims.get(param, 0)),)
                for fqn, param in named_params
            }

        def mxfp8_placement_fn(
            named_params: list[tuple[str, torch.nn.Parameter]],
            mesh: DeviceMesh,
        ) -> "dict[str, tuple[Placement, ...]]":
            assert MXFP8Linear is not None
            world_size = mesh.size()
            mxfp8_placement = custom_placements.Mxfp8BucketedBlockShard(
                world_size=world_size,
                weight_factory=MXFP8Linear.make_unsharded_weight,
                scaling_mode=MXFP8Linear.SCALING_MODE,
            )
            if all(param in mxfp8_weights for _, param in named_params):
                return {fqn: (mxfp8_placement,) for fqn, _ in named_params}
            mixed = custom_placements.MixedBucketPlacement({})
            mxfp8_member = mixed.blockwise_quant_bucketed_block_shard(mxfp8_placement)
            placements: dict[str, tuple[Placement, ...]] = {}
            for fqn, param in named_params:
                if param in mxfp8_weights:
                    placements[fqn] = (mxfp8_member,)
                    continue
                dim = shard_dims.get(param, 0)
                if dim == 0:
                    placements[fqn] = (mixed.shard0,)
                else:
                    # Match Shard(dim) for stacked dense projections and biases,
                    # reducing by gcd so evenly divisible shapes share one
                    # MixedBucketPlacement BlockShard subgroup key.
                    size = param.shape[dim]
                    chunk = math.ceil(size / world_size)
                    raw_blocks = tuple(
                        max(0, min(chunk, size - rank * chunk))
                        for rank in range(world_size)
                    )
                    gcd = math.gcd(*raw_blocks)
                    blocks = tuple(count // gcd for count in raw_blocks)
                    placements[fqn] = (
                        mixed.block_shard(blocks_per_rank=blocks, dim=dim),
                    )
            return placements

        def bucket(
            patterns: list[str],
            reshard_after_forward: bool,
            mesh: DeviceMesh = dense_mesh,
            *,
            has_mxfp8: bool,
        ) -> BucketSpec:
            return BucketSpec(
                patterns,
                placement_fn=mxfp8_placement_fn if has_mxfp8 else placement_fn,
                mesh=mesh,
                mp_policy=mp_policy,
                gradient_divide_factor=1.0,
                reshard_after_forward=reshard_after_forward,
                fsdp2_compatible=not has_mxfp8,
            )

        module_fqns = {module: fqn for fqn, module in model.named_modules()}
        param_fqns = {param: fqn for fqn, param in model.named_parameters()}
        unit_buckets: list[list[BucketSpec]] = []
        for unit, (pre_dense_params, pre_expert_params) in zip(
            units, unit_partitions, strict=True
        ):
            dense_params = [unwrapped_by_old.get(p, p) for p in pre_dense_params]
            if expert_mesh is None or unit.routed_experts is None:
                patterns = [module_fqns[module] for module in unit.modules]
                unit_buckets.append(
                    [
                        bucket(
                            patterns,
                            unit.reshard_after_forward,
                            has_mxfp8=any(p in mxfp8_weights for p in dense_params),
                        )
                    ]
                )
                continue
            # Each bucket hooks the deepest common module of the parameters it
            # names: the routed experts for the expert bucket, and the block for
            # the other.
            expert_params = [unwrapped_by_old.get(p, p) for p in pre_expert_params]
            expert_fqns = [param_fqns[param] for param in expert_params]
            dense_fqns = [param_fqns[param] for param in dense_params]
            unit_buckets.append(
                [
                    bucket(
                        dense_fqns,
                        unit.reshard_after_forward,
                        has_mxfp8=any(p in mxfp8_weights for p in dense_params),
                    ),
                    bucket(
                        expert_fqns,
                        unit.reshard_after_forward,
                        expert_mesh,
                        has_mxfp8=False,
                    ),
                ]
            )
        buckets = [spec for specs in unit_buckets for spec in specs]
        # fully_shard(model) puts the remaining parameters in the root unit, which
        # FSDP2 does not reshard after forward.
        unwrapped_root_params = [unwrapped_by_old.get(p, p) for p in root_params]
        root_fqns = [param_fqns[param] for param in unwrapped_root_params]
        if root_fqns:
            buckets.append(
                bucket(
                    root_fqns,
                    reshard_after_forward=False,
                    has_mxfp8=any(p in mxfp8_weights for p in unwrapped_root_params),
                )
            )

        flex_shard_module = flex_shard(model, buckets=buckets)
        self._wrap_param_inits(model)
        if expert_mesh is not None:
            self._configure_prefetch(
                model,
                units=units,
                unit_buckets=unit_buckets,
                storages=flex_shard_module.sharded_bucket_storages,
                num_buckets=len(buckets),
            )
        logger.info("Applied FlexShard to the model")

    @torch.no_grad()
    def clip_grad_norm_(
        self,
        parameters: list[torch.nn.Parameter],
        max_norm: float,
        *,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None,
        edp_mesh: DeviceMesh | None,
        pp_mesh: DeviceMesh | None,
    ) -> torch.Tensor:
        # validate_model has checked that flex_shard is installed.
        # pyrefly: ignore [missing-import]
        import flex_shard

        # FlexShard grads are plain local shards over their bucket's mesh.
        params_by_mesh: dict[DeviceMesh, list[torch.Tensor]] = defaultdict(list)
        for p in parameters:
            if p.grad is not None:
                mesh = flex_shard.get_mesh(p)
                # The root bucket holds every parameter that no other bucket does.
                assert mesh is not None, tuple(p.shape)
                params_by_mesh[mesh].append(p)
        # Under EP, the expert buckets on edp_shard hold parameters that EP split
        # over ep, so their norm reduces over both. FSDP2's DTensor norm reduces
        # routed-expert grads over edp_shard and ep in one all-reduce, on
        # torchtitan's loss mesh, which spans the same ranks and which DTensor finds
        # by layout. _flatten returns that mesh, and raises if its layout differs.
        # _grad_norm counts the grads of the parameters EP replicated once.
        reduce_meshes = (
            {}
            if edp_mesh is None
            else {edp_mesh["edp_shard"]: edp_mesh._flatten("loss_mesh")}
        )
        norms = [
            self._grad_norm(
                params,
                bucket_mesh=mesh,
                mesh=reduce_meshes.get(mesh, mesh),
                norm_type=norm_type,
                error_if_nonfinite=error_if_nonfinite,
                foreach=foreach,
            )
            for mesh, params in params_by_mesh.items()
        ]
        # A rank without grads, e.g. a PP rank, contributes a norm of 0.
        if not norms:
            norms = [torch.nn.utils.get_total_norm([], norm_type, foreach=foreach)]
        return self._clip_grads_with_mesh_norms_(
            list(params_by_mesh.values()),
            norms,
            max_norm=max_norm,
            norm_type=norm_type,
            foreach=foreach,
            pp_mesh=pp_mesh,
        )

    @staticmethod
    def _raise_if_unsupported(unsupported: list[str]) -> None:
        if unsupported:
            raise ValueError(
                "parallelism.storage_sharding=FlexShardConfig() does not support "
                f"{', '.join(unsupported)} yet."
            )

    @staticmethod
    def _resolve_meshes(
        *, dp_mesh: DeviceMesh, edp_mesh: DeviceMesh | None
    ) -> tuple[DeviceMesh, DeviceMesh | None]:
        """The mesh of the dense buckets and, under expert parallelism, the mesh of
        the expert buckets, from the meshes ``apply_to_decoder`` receives."""
        # validate_model allows only dp_shard and ep.
        assert dp_mesh.mesh_dim_names == ("dp_shard",), dp_mesh.mesh_dim_names
        if edp_mesh is None:
            return dp_mesh, None
        assert edp_mesh.mesh_dim_names == ("edp_shard", "ep"), edp_mesh.mesh_dim_names
        # clip_grad_norm_ reduces the expert buckets' grad norm over ep too.
        return dp_mesh, edp_mesh["edp_shard"]

    @staticmethod
    def _declare_expert_parallelism(
        model: torch.nn.Module,
        expert_param_layouts: "dict[torch.nn.Parameter, SpmdType]",
        *,
        edp_mesh: DeviceMesh,
    ) -> None:
        """Declare what expert parallelism did to each parameter of the expert
        buckets, from its SPMD type on ep. Call before ``flex_shard()``.

        - ``S(dim)``: EP split the parameter along ``dim`` over ep, as the routed
          experts' weights along the experts. Its declared layout covers every ep
          rank's part, so the wrapped ``param_init`` functions initialize the whole
          parameter as one device would, and each shard is its slice.
        - ``R``: each ep rank holds the whole parameter, as ``output_postprocess``'s
          weight, which all experts share, and its grad covers only the tokens of
          that rank's experts. FSDP2 types the grad ``P`` and all-reduces it over ep
          before its reduce-scatter. FlexShard does the same for a parameter that
          declares ep as its partial-grad group.
        - Any other type raises.
        """
        # pyrefly: ignore [missing-import]
        from flex_shard import set_partial_grad_group

        # TODO: Drop once flex_shard() reads the parameters' SPMD types itself, as
        # fully_shard(..., dp_mesh_dims=...) does. Until then torchtitan declares EP's
        # layouts, through a flex_shard adapter that flex_shard doesn't export.
        # pyrefly: ignore [missing-import]
        from flex_shard.layout_adapters.spmd_types import spmd_types_to_global_layout

        from torchtitan.distributed.parallelism_context import MeshAxisName
        from torchtitan.distributed.spmd_types import _per_axis_types

        ep_group = edp_mesh["ep"].get_group()
        param_fqns = {param: fqn for fqn, param in model.named_parameters()}
        split_layouts = {}
        for param, layout in expert_param_layouts.items():
            ep_type = _per_axis_types(layout)[MeshAxisName.EP]
            if isinstance(ep_type, spmd.Shard):
                split_layouts[param_fqns[param]] = layout
            elif ep_type is spmd.R:
                set_partial_grad_group(param, ep_group)
            else:
                raise ValueError(
                    "parallelism.storage_sharding=FlexShardConfig() supports only "
                    "parameters typed S(dim) or R on ep under expert parallelism, "
                    f"but {param_fqns[param]} is {ep_type}."
                )
        spmd_types_to_global_layout(model, split_layouts, edp_mesh)

    @staticmethod
    def _wrap_param_inits(model: torch.nn.Module) -> None:
        """Wrap the ``param_init`` function of each FlexShard parameter of ``model``
        so that it fills the full parameter and the shard keeps its part: one
        device's initialization, whatever the sharding. Call after ``flex_shard()``.

        to_empty() replaces the parameters but keeps the modules, so the wrapped
        functions survive it. validate_model rejects modules without param_init,
        whose reset_parameters() would bypass this.
        """
        # pyrefly: ignore [missing-import]
        from flex_shard import get_flex_shard_global_layouts, init_from_full

        from torchtitan.models.base.module import Module
        from torchtitan.models.common.param_init import skip_param_init

        for fqn, layout in get_flex_shard_global_layouts(model).items():
            module_fqn, _, name = fqn.rpartition(".")
            module = model.get_submodule(module_fqn)
            assert isinstance(module, Module) and module._param_init is not None, fqn
            # A skipped init, e.g. tok_embeddings' with tied weights, which lm_head
            # initializes, stays a no-op on the shard.
            if module._param_init.get(name, skip_param_init) is not skip_param_init:
                # A new dict: modules built from one Config share its param_init.
                module._param_init = {
                    **module._param_init,
                    name: partial(
                        init_from_full, layout=layout, init_fn=module._param_init[name]
                    ),
                }

    @staticmethod
    def _configure_prefetch(
        model: "Decoder",
        *,
        units: "list[StorageShardingUnit]",
        unit_buckets: "list[list[BucketSpec]]",
        storages: list[Any],
        num_buckets: int,
    ) -> None:
        """Set the buckets' explicit prefetch to FSDP2's schedule under expert
        parallelism.

        ``unit_buckets`` holds each unit's buckets, an MoE block's expert bucket
        second, and ``storages`` the storages ``flex_shard()`` made for the
        ``num_buckets`` buckets it was given, in order.

        FlexShard's default prefetches the next bucket in forward order. A block's
        expert bucket would then gather the next block's dense bucket before EP's
        device-to-host sync, but the next block's expert bucket only from that
        block's start, after the sync. These lists match FSDP2's schedule instead,
        which gathers the whole next block from this block's start.
        """
        # Every bucket holds parameters, so there is one storage per bucket.
        assert len(storages) == num_buckets
        storages_in_order = iter(storages)
        unit_storages = {}
        for unit, specs in zip(units, unit_buckets):
            storages_of_unit = [next(storages_in_order) for _ in specs]
            unit_storages.update(dict.fromkeys(unit.modules, storages_of_unit))
            # FSDP2 unshards a block's expert group with the block, so the expert
            # bucket prefetches nothing itself.
            for storage in storages_of_unit[1:]:
                storage.set_buckets_to_forward_prefetch([])
                storage.set_buckets_to_backward_prefetch([])
        order = [
            unit_storages[module]
            for module in FlexShardConfig._decoder_prefetch_order(model)
        ]
        for current, following in zip(order, order[1:]):
            current[0].set_buckets_to_forward_prefetch(following)
            # In backward, FSDP2 prefetches a module's groups in reverse.
            following[0].set_buckets_to_backward_prefetch(current[::-1])

    @staticmethod
    def _grad_norm(
        params: list[torch.Tensor],
        *,
        bucket_mesh: DeviceMesh,
        mesh: DeviceMesh,
        norm_type: float,
        error_if_nonfinite: bool,
        foreach: bool | None,
    ) -> torch.Tensor:
        """The norm of the grads of FlexShard parameters ``params``, whose buckets
        shard them over ``bucket_mesh``, reduced over the 1D ``mesh``:
        ``bucket_mesh``, or the mesh ``clip_grad_norm_`` maps it to under expert
        parallelism.

        The grads are plain local shards. This reduces them in the order
        ``get_total_norm`` does for DTensor grads sharded over ``mesh``, so the
        result is bitwise equal: each grad's local norm, reduced over the mesh, then
        the norm of those norms.

        Under expert parallelism, ``mesh`` also spans ep. A parameter that EP split
        over ep has an outer layout. One that EP replicated, typed ``R`` on ep, has
        none, and ``mesh`` holds a copy of its grad's shard on each ep rank.
        DTensor divides the norm of a grad replicated over a mesh dim by the dim's
        size ``** (1 / p)`` before reducing it with the sharded grads' norms
        (``_NormPartial._partition_value``), so that its copies count once, and so
        does this.
        """
        # pyrefly: ignore [missing-import]
        from flex_shard import get_outer_layout

        grads = [p.grad for p in params if p.grad is not None]
        replicated = [get_outer_layout(p) is None for p in params if p.grad is not None]
        # From flex_shard's examples/deepseek_v3/train.py.
        # Keep one entry per parameter on every rank, even when a whole
        # block landed on a peer. The infinity norm is undefined on empty inputs.
        nonempty_grads = [g for g in grads if g.numel()]
        if not nonempty_grads:
            nonempty_norms: list[torch.Tensor] = []
        elif foreach is False:
            nonempty_norms = [
                torch.linalg.vector_norm(g, norm_type) for g in nonempty_grads
            ]
        else:
            # TODO: Switch to a public per-tensor foreach norm once PyTorch
            # exposes one (https://github.com/pytorch/pytorch/issues/133586).
            nonempty_norms = list(torch._foreach_norm(nonempty_grads, norm_type))
        if len(nonempty_grads) == len(grads):
            norm_list = nonempty_norms
        else:
            norm_iter = iter(nonempty_norms)
            zeros: dict[tuple[torch.dtype, torch.device], torch.Tensor] = {}
            norm_list = []
            for g in grads:
                if g.numel():
                    norm_list.append(next(norm_iter))
                else:
                    key = (g.dtype, g.device)
                    if key not in zeros:
                        zeros[key] = g.new_zeros(())
                    norm_list.append(zeros[key])
        copies = mesh.size() // bucket_mesh.size()
        # The infinity norm takes a max, which copies don't change.
        if copies > 1 and not math.isinf(norm_type):
            scale = math.pow(copies, 1 / norm_type)
            norm_list = [
                norm / scale if is_replicated else norm
                for norm, is_replicated in zip(norm_list, replicated, strict=True)
            ]
        norms = torch.stack(norm_list)
        if math.isinf(norm_type):
            dist.all_reduce(norms, op=dist.ReduceOp.MAX, group=mesh.get_group())
        else:
            norms **= norm_type
            dist.all_reduce(norms, group=mesh.get_group())
            norms **= 1.0 / norm_type
        total_norm = torch.linalg.vector_norm(norms, norm_type)
        if error_if_nonfinite and not torch.isfinite(total_norm):
            raise RuntimeError(
                f"The total norm of order {norm_type} for gradients from `parameters` "
                "is non-finite, so it cannot be clipped. To disable this error and "
                "scale the gradients by the non-finite norm anyway, set "
                "`error_if_nonfinite=False`"
            )
        return total_norm
