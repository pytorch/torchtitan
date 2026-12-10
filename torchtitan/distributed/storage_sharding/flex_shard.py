# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FlexShard (meta-pytorch/flex_shard) as a ``StorageShardingConfig``, in place of
FSDP2's ``fully_shard``.

With ``parallelism.storage_sharding=FlexShardConfig()``, ``apply_to_decoder``
gives FlexShard one ``fsdp2_compatible`` bucket for each unit FSDP2 would pass to
``fully_shard``, with the same placements, mixed precision and reshard policy.
The buckets' collectives then match FSDP2's byte for byte, so training from the
same parameters is bitwise identical.

With expert parallelism, ``fully_shard`` gives an MoE block one group per mesh,
and the block gets one bucket per group: the parameters whose SPMD type has the
``ep`` axis on ``edp_shard``, the rest on ``dp_shard``. torchtitan declares what
EP did to each of the former from its type on ``ep``: split it, as the routed
experts' weights, which becomes the parameter's outer layout; or replicated it,
as ``output_postprocess``'s weight, whose grad is then summed over ``ep``.
Likewise under tensor parallelism, each parameter is its tp rank's shard, and
declares TP's split as its outer layout, or tp as the group its grad is partial
over. Under context parallelism, the buckets shard over ``dp_shard`` and ``cp``
flattened into one axis, as ``fully_shard`` does.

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
block's expert group unsharded until the whole block finishes.
``partial_backwards`` keeps ``lm_head``'s bucket unsharded across
``ChunkedLossWrapper``'s chunks, as ``fsdp_partial_backwards`` keeps FSDP2's
group. FlexShard is imported only when it is selected.

FlexShard's state dicts hold plain local shards too, so each declares where its
shards sit in the full tensors (DCP's ``CheckpointableTensor``): the model's,
from ``apply_to_decoder``, and the optimizers', through
``declare_optimizer_state_layouts``. DCP then saves the same checkpoints as for
FSDP2's DTensors, and either backend loads the other's. The checkpointer loads
Hugging Face checkpoints into such shards from their layouts alone
(``components/checkpointer/local_shards.py``).
"""

import logging
import math
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from typing import Any, cast, TYPE_CHECKING

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from torchtitan.distributed.storage_sharding.protocol import StorageShardingConfig

if TYPE_CHECKING:
    # pyrefly: ignore [missing-import]
    from flex_shard import BucketSpec
    from spmd_types import SpmdType
    from torch.distributed.fsdp import DataParallelMeshDims

    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.components.optim import Optim
    from torchtitan.config import DebugConfig, PrecisionConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.fsdp import StorageShardingUnit
    from torchtitan.distributed.storage_sharding.protocol import (
        PartialBackwardHooks,
        PartialBackwards,
    )
    from torchtitan.models.base.model import BaseModel
    from torchtitan.models.common.decoder import Decoder

logger = logging.getLogger(__name__)

__all__ = ["FlexShardConfig"]


@dataclass(kw_only=True, slots=True)
class FlexShardConfig(StorageShardingConfig):
    """FlexShard, bitwise identical to FSDP2's ``fully_shard`` for what it
    supports. ``validate_model`` and ``validate_trainer`` reject the rest. Each
    rejection is temporary: it goes once FlexShard supports the feature."""

    def validate_model(
        self,
        model_config: "BaseModel.Config",
        *,
        parallelism: "ParallelismConfig",
        training: "TrainingConfig",
        debug: "DebugConfig",
    ) -> None:
        from torchtitan.distributed.accelerator_graph import (
            accelerator_graphs_supported,
        )
        from torchtitan.models.base.module import Module
        from torchtitan.models.common.decoder import Decoder
        from torchtitan.quantization.utils import has_quantization

        # TODO: Remove each rejection once FlexShard supports the feature.
        unsupported = [
            f"parallelism.{name}={degree}"
            for name, degree in (
                (
                    "data_parallel_replicate_degree",
                    parallelism.data_parallel_replicate_degree,
                ),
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
            # TODO: When allowing it, change _partial_backwards, which
            # sets lm_head's bucket's gradient sync to True instead of restoring it.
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
        # FlexShard stores parameters as plain tensors, which would drop the
        # quantized all-gather that MXFP8 and NVFP4 weights implement for FSDP2.
        if has_quantization(model_config):
            unsupported.append("MXFP8 and NVFP4 weights")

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

    def validate_trainer(
        self,
        *,
        checkpointer: "CheckpointManager.Config | None",
        optim: "Optim.Config",
        trainer: type | None,
    ) -> None:
        from torchtitan.components.checkpointer import CheckpointManager
        from torchtitan.components.optim import DistMuon, GradientClipper
        from torchtitan.trainer import Trainer

        # TODO: Remove each rejection once FlexShard supports the feature. They
        # read the checkpointer, optimizers and trainer, which
        # validate_model_training_config (config/validation.py), where
        # validate_model runs, doesn't receive, so TrainingEngine.Config's
        # __post_init__ calls this method instead.
        unsupported = []
        if checkpointer is not None:
            # FlexShard's state dicts hold local shards that declare their layouts
            # to DCP. Each of these would lose the layouts and treat every rank's
            # shard as the whole tensor, without an error.
            if not isinstance(checkpointer, CheckpointManager.Config):
                # TODO: Allow once torch_checkpointing's resharder reads the
                # layouts, not only DTensor placements.
                unsupported.append("checkpointers other than CheckpointManager")
            elif checkpointer.async_mode == "async_with_pinned_mem":
                # TODO: Allow once DCP's process-based async save keeps the
                # layouts, which torch.multiprocessing drops on the way to the save
                # process.
                unsupported.append("checkpointer.async_mode='async_with_pinned_mem'")
            # load_hf_into_local_shards doesn't load quantized checkpoints.
            if checkpointer.initial_load_in_hf_quantized:
                unsupported.append("checkpointer.initial_load_in_hf_quantized=True")
            # The state dict adapters need DTensor parameters.
            if checkpointer.last_save_in_hf:
                unsupported.append("checkpointer.last_save_in_hf=True")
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
        """Shard ``model`` with FlexShard (meta-pytorch/flex_shard), one
        ``fsdp2_compatible`` bucket per sharding unit.

        Each bucket names the unit's modules, with its placements and reshard
        setting, and a root bucket takes the parameters left over, as
        ``fully_shard(model)`` does. ``dp_mesh`` and ``dp_mesh_dims`` are the dense
        storage mesh and its data-parallel axes, as ``fully_shard`` gets them. The
        buckets shard over the mesh ``fully_shard`` shards over: ``dp_shard``, or
        under context parallelism, ``dp_shard`` and ``cp`` flattened into one axis.
        Gradients are summed over it without division, as
        ``disable_fsdp_gradient_division`` makes FSDP2 do. The buckets' collectives
        then match FSDP2's byte for byte. Each sharded parameter's ``param_init``
        function is wrapped with flex_shard's ``init_from_full``, so the shards start
        as one device's initialization. ``model.state_dict()`` declares each local
        shard's place in the full parameter, so DCP saves the same checkpoints as for
        FSDP2.

        Under tensor parallelism, each parameter is its tp rank's local shard, and
        declares before ``flex_shard()`` how TP splits it and its grad (see
        ``_declare_tensor_parallelism``).

        With expert parallelism, ``edp_mesh`` is the sparse mesh, with the
        ``edp_shard`` and ``ep`` axes. ``fully_shard`` splits an MoE block into one
        group per mesh, so the block gets two buckets: the parameters whose SPMD
        type has the ``ep`` axis on ``edp_shard``, and its other parameters on the
        dense buckets' mesh. The buckets prefetch as
        ``FullyShardConfig.apply_to_decoder`` sets FSDP2's groups to.
        """
        # flex_shard is an optional dependency, needed only for FlexShardConfig.
        # pyrefly: ignore [missing-import]
        from flex_shard import (
            BucketSpec,
            custom_placements,
            flex_shard,
            MixedPrecisionPolicy,
        )

        from torchtitan.config import TORCH_DTYPE_MAP
        from torchtitan.distributed.fsdp import decoder_storage_sharding_units

        del edp_mesh_dims
        dense_mesh, expert_mesh, tp_mesh = self._resolve_meshes(
            dp_mesh=dp_mesh, dp_mesh_dims=dp_mesh_dims, edp_mesh=edp_mesh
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
            self._declare_expert_parallelism(
                model, expert_param_layouts, edp_mesh=edp_mesh
            )
        if tp_mesh is not None:
            self._declare_tensor_parallelism(
                model, tp_mesh=tp_mesh, expert_params=set(expert_param_layouts)
            )
        mp_policy = MixedPrecisionPolicy(
            param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
            reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
        )
        # Shard dims other than 0, which FSDP2 gets from shard_placement_fn.
        shard_dims = {
            param: placement.dim
            for unit in units
            for param, placement in unit.placements.items()
        }

        def placement_fn(named_params, mesh):
            del mesh
            return {
                fqn: (custom_placements.Shard(shard_dims.get(param, 0)),)
                for fqn, param in named_params
            }

        def bucket(
            patterns: list[str],
            reshard_after_forward: bool,
            mesh: DeviceMesh = dense_mesh,
        ) -> BucketSpec:
            return BucketSpec(
                patterns,
                placement_fn=placement_fn,
                mesh=mesh,
                mp_policy=mp_policy,
                gradient_divide_factor=1.0,
                reshard_after_forward=reshard_after_forward,
                fsdp2_compatible=True,
            )

        module_fqns = {module: fqn for fqn, module in model.named_modules()}
        param_fqns = {param: fqn for fqn, param in model.named_parameters()}
        unit_buckets: list[list[BucketSpec]] = []
        for unit in units:
            if expert_mesh is None or unit.routed_experts is None:
                patterns = [module_fqns[module] for module in unit.modules]
                unit_buckets.append([bucket(patterns, unit.reshard_after_forward)])
                continue
            # Each bucket hooks the deepest common module of the parameters it
            # names: the routed experts for the expert bucket, and the block for
            # the other.
            unit_params = [
                param for module in unit.modules for param in module.parameters()
            ]
            expert_fqns = [
                param_fqns[param]
                for param in unit_params
                if param in expert_param_layouts
            ]
            dense_fqns = [
                param_fqns[param]
                for param in unit_params
                if param not in expert_param_layouts
            ]
            unit_buckets.append(
                [
                    bucket(dense_fqns, unit.reshard_after_forward),
                    bucket(expert_fqns, unit.reshard_after_forward, expert_mesh),
                ]
            )
        buckets = [spec for specs in unit_buckets for spec in specs]
        # fully_shard(model) puts the remaining parameters in the root unit, which
        # FSDP2 does not reshard after forward.
        params_in_units = {
            param
            for unit in units
            for module in unit.modules
            for param in module.parameters()
        }
        root_fqns = [
            fqn
            for fqn, param in model.named_parameters()
            if param not in params_in_units
        ]
        if root_fqns:
            buckets.append(bucket(root_fqns, reshard_after_forward=False))

        flex_shard_module = flex_shard(model, buckets=buckets)
        self._wrap_param_inits(model)
        self._declare_state_dict_layouts(model)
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
        dp_mesh: DeviceMesh | None,
        dp_mesh_dims: "DataParallelMeshDims | None",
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
        reduce_meshes = self._resolve_grad_norm_meshes(
            dp_mesh=dp_mesh, dp_mesh_dims=dp_mesh_dims, edp_mesh=edp_mesh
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

    def partial_backwards(
        self, model: nn.Module, *, module_fqn: str
    ) -> "PartialBackwards":
        return partial(
            self._partial_backwards, self._bucket(model, module_fqn=module_fqn)
        )

    def reshard_after_eval(self, model_parts: list[nn.Module]) -> None:
        # Closes the forward of norm and lm_head's bucket, which ChunkedLossWrapper
        # leaves open, as FSDP2's post_validate_fsdp_for_accelerator_graph does
        # for their group.
        for model in model_parts:
            cast(Any, model).reshard()

    def declare_optimizer_state_layouts(
        self,
        optimizers: list[torch.optim.Optimizer],
        *,
        model_parts: list[nn.Module],
    ) -> None:
        # FlexShard's states are plain local shards. flex_shard's hook makes an
        # optimizer's state dict declare their layouts, as the model's does. ``step``
        # declares none, so DCP saves it as replicated, as for FSDP2. flex_shard
        # raises NotImplementedError for optimizers other than Adam and AdamW.
        # validate_model has checked that flex_shard is installed.
        # pyrefly: ignore [missing-import]
        from flex_shard import is_flex_shard_param, register_optimizer_checkpoint_hook

        for model in model_parts:
            params = set(model.parameters())
            # Without data parallelism, nothing is sharded.
            if not any(is_flex_shard_param(param) for param in params):
                continue
            for optimizer in optimizers:
                # Each optimizer optimizes the parameters of one model part.
                if any(
                    param in params
                    for group in optimizer.param_groups
                    for param in group["params"]
                ):
                    register_optimizer_checkpoint_hook(optimizer, model)

    @staticmethod
    def _raise_if_unsupported(unsupported: list[str]) -> None:
        if unsupported:
            raise ValueError(
                "parallelism.storage_sharding=FlexShardConfig() does not support "
                f"{', '.join(unsupported)} yet."
            )

    @staticmethod
    def _resolve_meshes(
        *,
        dp_mesh: DeviceMesh,
        dp_mesh_dims: "DataParallelMeshDims | None",
        edp_mesh: DeviceMesh | None,
    ) -> tuple[DeviceMesh, DeviceMesh | None, DeviceMesh | None]:
        """The mesh of the dense buckets, under expert parallelism the mesh of the
        expert buckets, and under tensor parallelism the tp mesh, from the meshes
        ``apply_to_decoder`` receives: ``dp_mesh`` and ``dp_mesh_dims`` from
        ``resolve_fsdp_mesh``, and ``edp_mesh`` from ``resolve_sparse_fsdp_mesh``."""
        tp_mesh = dp_mesh["tp"] if "tp" in (dp_mesh.mesh_dim_names or ()) else None
        if dp_mesh_dims is None:
            # One rank, where fully_shard takes the mesh as it is.
            dense_mesh = dp_mesh
        else:
            # validate_model rejects HSDP.
            assert not dp_mesh_dims.replicate_names, dp_mesh_dims
            shard_names = dp_mesh_dims.shard_names
            # As fully_shard does. DeviceMesh caches a flattened mesh by name, so
            # both backends reduce on one process group.
            dense_mesh = (
                dp_mesh[shard_names[0]]
                if len(shard_names) == 1
                else dp_mesh[shard_names]._flatten("_".join(shard_names))
            )
        if edp_mesh is None:
            return dense_mesh, None, tp_mesh
        assert edp_mesh.mesh_dim_names == ("edp_shard", "ep"), edp_mesh.mesh_dim_names
        # clip_grad_norm_ reduces the expert buckets' grad norm over ep too.
        return dense_mesh, edp_mesh["edp_shard"], tp_mesh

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
    def _declare_tensor_parallelism(
        model: nn.Module,
        *,
        tp_mesh: DeviceMesh,
        expert_params: set[nn.Parameter],
    ) -> None:
        """Declare to FlexShard how tensor parallelism splits each parameter of
        ``model`` and its grad. Call before ``flex_shard()``.

        ``Module._parallelize`` leaves each parameter as its tp rank's local shard,
        with the SPMD type that FSDP2 lays it out by:

        - A parameter that TP splits declares where its shard sits in the full
          parameter, as its outer layout. flex_shard composes it with the bucket's
          split in the layouts the wrapped ``param_init`` functions use.
        - A parameter typed ``R`` on tp, e.g. a norm weight under sequence
          parallelism, has a grad that's partial over tp. FSDP2 types the grad
          ``P`` and all-reduces it over tp before its reduce-scatter. FlexShard does
          the same for a parameter that declares tp as its partial-grad group.
        - A parameter typed ``I`` on tp declares nothing: each tp rank computes
          its whole grad.
        - Any other type on tp, or none, raises. Untyped, a parameter would declare
          itself whole, and the grad norm would count it once per tp rank.

        The expert buckets' parameters, ``expert_params``, are skipped. MoE models
        need ``ep >= tp``, so they're typed on the sparse mesh, and
        ``_declare_expert_parallelism`` declares their layouts.
        """
        # pyrefly: ignore [missing-import]
        from flex_shard import set_partial_grad_group

        # TODO: Drop once flex_shard() reads the parameters' SPMD types itself, as
        # fully_shard(..., dp_mesh_dims=...) does. Until then torchtitan declares TP's
        # layouts, through a flex_shard adapter that flex_shard doesn't export.
        # pyrefly: ignore [missing-import]
        from flex_shard.layout_adapters.spmd_types import spmd_types_to_global_layout

        tp_group = tp_mesh.get_group()
        tp_axis = spmd.MeshAxis.of(tp_group)
        layouts = {}
        for fqn, param in model.named_parameters():
            if param in expert_params:
                continue
            local_type = spmd.get_local_type(param)
            tp_type = local_type.get(tp_axis)
            if tp_type is spmd.R:
                set_partial_grad_group(param, tp_group)
            elif tp_type is spmd.V or isinstance(tp_type, spmd.Shard):
                # Split by TP: V with its dim in the PartitionSpec, or S(dim). The
                # adapter raises for V without a dim.
                layouts[fqn] = spmd.SpmdType(
                    dict(local_type), spmd.get_partition_spec(param)
                )
            elif tp_type is not spmd.I:
                raise ValueError(
                    "parallelism.storage_sharding=FlexShardConfig() supports only "
                    "parameters typed R, I, V or S(dim) on tp under tensor "
                    f"parallelism, but {fqn} is {tp_type}."
                )
        spmd_types_to_global_layout(model, layouts, tp_mesh)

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
    def _resolve_grad_norm_meshes(
        *,
        dp_mesh: DeviceMesh | None,
        dp_mesh_dims: "DataParallelMeshDims | None",
        edp_mesh: DeviceMesh | None,
    ) -> dict[DeviceMesh, DeviceMesh]:
        """For each mesh of FlexShard buckets whose parameters another parallelism split
        before FlexShard sharded them, the mesh to reduce their grad norm over
        (``_grad_norm``): the mesh of FSDP2's DTensor grads for them, with the buckets'
        ranks as its first dim, or that mesh flattened if their DTensor norm reduces
        over it in one all-reduce. The grad norms of other buckets reduce over the
        buckets' own mesh.

        FlexShard knows only each bucket's mesh, so the meshes come from the ones
        ``apply_to_decoder`` sharded over, which ``clip_grad_norm_`` receives.
        Tensor parallelism splits the dense parameters over ``tp``, and expert
        parallelism splits the routed experts over ``ep``, whose buckets are on
        ``edp_shard``.
        """
        meshes = {}
        tp_mesh = None
        if dp_mesh is not None:
            dense_mesh, _, tp_mesh = FlexShardConfig._resolve_meshes(
                dp_mesh=dp_mesh, dp_mesh_dims=dp_mesh_dims, edp_mesh=None
            )
            if tp_mesh is not None:
                # FSDP2 lays the dense grads out as DTensors on (bucket mesh, tp). No
                # flattened mesh spans tp, so DTensor reduces their norm over the
                # bucket mesh, then tp.
                # TODO: Use a public DeviceMesh API once there is one. _concatenate
                # reuses the meshes' process groups instead of creating new ones.
                meshes[dense_mesh] = DeviceMesh._concatenate([dense_mesh, tp_mesh])
        if edp_mesh is not None:
            # FSDP2's routed-expert grads are DTensors on edp_mesh. Without TP,
            # torchtitan's loss mesh spans the same ranks, and DTensor finds it by
            # layout and reduces their norm over it in one all-reduce. _flatten
            # returns that mesh, and raises if its layout differs. With TP, no
            # flattened mesh does, so it reduces over edp_shard, then ep. Flattening
            # one here would make DTensor reduce differently with FSDP2 in the same
            # process.
            meshes[edp_mesh["edp_shard"]] = (
                edp_mesh if tp_mesh is not None else edp_mesh._flatten("loss_mesh")
            )
        return meshes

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
        shard them over ``bucket_mesh``, reduced over ``mesh``: ``bucket_mesh``, or
        the mesh ``_resolve_grad_norm_meshes`` gives for it.

        The grads are plain local shards. Like FSDP2's DTensor grads, each is sharded
        over the buckets' ranks, and over the rest of ``mesh`` if it has an outer
        layout: tensor or expert parallelism split it before ``flex_shard()``. Else
        its grad is the same on the rest of ``mesh``'s ranks, e.g. a norm weight's
        under TP, or that of a parameter typed ``R`` on ep under EP. This computes
        the norm as ``get_total_norm`` does for DTensor grads with that layout, so the
        result is bitwise equal. Each grad's local norm is partial over the ranks that
        shard it. Stacking the norms makes them partial over every dim that shards
        any grad: a norm replicated on such a dim is divided by the p-th root of the
        dim's size (``_NormPartial._partition_value``), so that its copies sum to it.
        The stacked norms are reduced over each dim in turn, and their norm is taken
        last. Taking it before the reduction isn't bitwise equal.

        ``mesh`` has a dim per reduction DTensor makes: the buckets' mesh, then tp
        under TP, or ep under EP with TP. Under EP without TP, DTensor reduces over
        ``edp_shard`` and ep in one all-reduce, on the 1D loss mesh, which holds a
        replicated grad's shard ``mesh.size() // bucket_mesh.size()`` times.
        """
        # pyrefly: ignore [missing-import]
        from flex_shard import get_outer_layout

        grads = [p.grad for p in params if p.grad is not None]
        replicated = [get_outer_layout(p) is None for p in params if p.grad is not None]
        # From flex_shard's examples/deepseek_v3/train.py.
        if foreach is False:
            norm_list = [torch.linalg.vector_norm(g, norm_type) for g in grads]
        else:
            norm_list = list(torch._foreach_norm(grads, norm_type))
        if mesh.ndim > 1:
            # The dims that shard some grad, over which the stacked norms are partial.
            dims = range(1 if all(replicated) else mesh.ndim)
            copies = [mesh.size(dim) for dim in dims[1:]]
        else:
            dims = range(1)
            copies = [mesh.size() // bucket_mesh.size()]
        # TODO: Use flex_shard's grad norm for its layouts once it has one. This
        # copies DTensor's scaling of replicated norms (_NormPartial), which has to
        # stay in step with DTensor's for the norm to stay bitwise equal. The
        # infinity norm takes a max, which copies don't change.
        if not math.isinf(norm_type):
            for size in copies:
                if size == 1:
                    continue
                scale = math.pow(size, 1 / norm_type)
                # Each norm on its own, so that no mask has to be copied to the device.
                norm_list = [
                    norm / scale if is_replicated else norm
                    for norm, is_replicated in zip(norm_list, replicated, strict=True)
                ]
        norms = torch.stack(norm_list)
        for dim in dims:
            # DTensor skips dims of size 1.
            if mesh.size(dim) == 1:
                continue
            if math.isinf(norm_type):
                dist.all_reduce(norms, op=dist.ReduceOp.MAX, group=mesh.get_group(dim))
            else:
                norms **= norm_type
                dist.all_reduce(norms, group=mesh.get_group(dim))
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

    @staticmethod
    def _declare_state_dict_layouts(model: nn.Module) -> None:
        """Make ``model.state_dict()`` declare where each FlexShard parameter's
        local shard sits in the full parameter. Call it after ``flex_shard(model)``.

        Without the layouts, DCP saves and loads each local shard as the whole
        parameter. Every state dict ``CheckpointManager`` saves or loads comes from
        ``model.state_dict()``, including the one it takes again after a load.
        """
        # pyrefly: ignore [missing-import]
        from flex_shard import set_state_dict_global_layouts

        # TODO: Drop once a FlexShard module's state_dict() declares its layouts.
        def hook(module, state_dict, prefix, local_metadata) -> None:
            set_state_dict_global_layouts(
                module,
                {
                    key.removeprefix(prefix): value
                    for key, value in state_dict.items()
                    if key.startswith(prefix)
                },
            )

        model.register_state_dict_post_hook(hook)

    @staticmethod
    def _bucket(model: nn.Module, *, module_fqn: str) -> Any:
        """The FlexShard bucket that holds the parameters of ``model``'s submodule
        ``module_fqn``, e.g. ``lm_head``'s, which also holds the final norm's, for
        ``_partial_backwards``. FlexShard must have sharded ``model``, and the buckets
        name their parameters by their names in ``model``. A shared parameter, e.g.
        ``lm_head``'s tied weight, goes by its first name, ``tok_embeddings.weight``,
        with the others among its shared names."""
        # TODO: Use flex_shard's lookup of a module's bucket once it has one, so
        # fsdp_partial_backwards can find it from the module as for FSDP2.
        prefix = f"{module_fqn}."
        buckets = [
            bucket
            for bucket in cast(Any, model).sharded_bucket_storages
            if any(
                name.startswith(prefix)
                for fqn, info in bucket.param_infos.items()
                for name in (fqn, *info.shared_fqns)
            )
        ]
        if len(buckets) != 1:
            raise ValueError(
                f"Expected one FlexShard bucket to hold {module_fqn}'s parameters, "
                f"but {len(buckets)} do."
            )
        return buckets[0]

    @staticmethod
    @contextmanager
    def _partial_backwards(
        bucket: Any, *, run_backward: bool, outer_backward_follows: bool
    ) -> Iterator["PartialBackwardHooks"]:
        """``fsdp_partial_backwards`` for a module whose FSDP2 group is the FlexShard
        ``bucket`` (``_bucket``), with the reduce-scatters FSDP2 issues for its
        group.

        A call of the module on its own leaves its bucket's forward open, so
        FlexShard runs no post-forward for it and finishes the bucket as soon as
        the call's input grads are ready: with gradient sync, it reduce-scatters
        and reshards; without, it keeps the grads, and reshards only with
        ``reshard_after_backward``. That backward finishes no other bucket, so
        unlike FSDP2, the other buckets need no changes. Gradient sync is on
        outside, since ``validate_model`` rejects deferred gradient
        reduction, so the last call's backward reduce-scatters the grads of all
        calls, as FSDP2's does.

        Without backward, the bucket's forward stays open, as FSDP2 leaves its
        group's; ``reshard_after_eval`` closes both.
        """
        from torchtitan.distributed.storage_sharding.protocol import (
            PartialBackwardHooks,
        )

        if run_backward and not outer_backward_follows:
            # Calls whose inputs don't require grad have no trigger that finishes
            # the bucket. FSDP2 completes each call's grouped forward instead.
            raise ValueError(
                "parallelism.storage_sharding=FlexShardConfig() does not support "
                "ChunkedLossWrapper with a frozen decoder yet."
            )
        reshard_after_backward = bucket.reshard_after_backward
        # TODO: Gradient sync is set to True, not restored, because FlexShard has
        # no public getter for it, and validate_model rejects
        # deferred gradient reduction, so it's always on outside. Allowing deferral
        # needs the caller's setting restored, and FlexShard's state of grads kept
        # without sync, to leave the last reduce-scatter to the decoder backward
        # when earlier microbatches kept grads, as FSDP2 does.
        try:
            bucket.set_requires_gradient_sync(False)
            bucket.set_reshard_after_backward(False)
            # The bucket's forward stays open, so outputs need no hooks.
            yield PartialBackwardHooks(
                lambda: bucket.set_requires_gradient_sync(True), lambda output: output
            )
        finally:
            bucket.set_requires_gradient_sync(True)
            bucket.set_reshard_after_backward(reshard_after_backward)
            # The last call's backward has resharded the bucket, unless there was
            # no backward.
            # TODO: FSDP2 keeps its group gathered here when the group also holds
            # a module whose backward follows (norm) and doesn't reshard after
            # forward, so norm's backward reuses it. A syncing FlexShard backward
            # always reshards, so norm's backward gathers the bucket again: one
            # all-gather more than FSDP2 per microbatch, with the same values.
            # Needs a FlexShard way to keep a bucket unsharded through a syncing
            # backward.
            bucket.reshard()
