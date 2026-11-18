# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of GraphTrainer's FlexShard backend: validation, initialization,
clipping, checkpointing, and the FX passes that schedule its collectives."""

import contextlib
import importlib.util
import math
import os
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import pytest
import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.fx as fx
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.device_mesh import init_device_mesh
from torch.fx.passes.fake_tensor_prop import FakeTensorProp
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_fsdp import FSDPTest
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    subtest,
    TestCase,
)
from torch.utils.checkpoint import CheckpointPolicy
from torch.utils.weak import WeakTensorKeyDictionary
from torchtitan_recipes.tests.graph_trainer import deepseek_v3
from torchtitan_recipes.tests.graph_trainer.deepseek_v3 import (
    graph_trainer_deepseek_v3_debugmodel_mxfp8,
)
from torchtitan_recipes.tests.graph_trainer.llama3 import (
    graph_trainer_llama3_debugmodel,
)
from torchtitan_recipes.tests.graph_trainer.qwen3 import graph_trainer_qwen3_debugmodel
from torchtitan_recipes.tests.models.deepseek_v3 import deepseek_v3_debugmodel_mtp
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.checkpointer.base import export_state_dict
from torchtitan.components.optim import DistMuon, GradientClipper, OptimizersContainer
from torchtitan.components.optim.ema import EMA
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.sharding_backend import FullyShardBackend
from torchtitan.experiments.graph_trainer import precompile_main
from torchtitan.experiments.graph_trainer.common_utils import (
    _MODULE_FQN,
    annotate_module_fqns,
)
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.deepseek_v3.model import (
    GraphTrainerDeepSeekV3Model,
)
from torchtitan.experiments.graph_trainer.fsdp_strategy import (
    get_fsdp_strategy,
    SIMPLE_FSDP_STRATEGY,
)
from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.graph_trainer.memory_policy import (
    _make_default_memory_policy,
    _make_full_memory_policy,
    tag_sac_policy,
    tag_with_memory_policy_pass,
)
from torchtitan.experiments.graph_trainer.passes import (
    apply_graph_passes,
    selective_activation_remat_pass,
)
from torchtitan.experiments.graph_trainer.remove_noop_passes import (
    canonicalize_graph_pass,
)
from torchtitan.experiments.graph_trainer.tests import _effectful_ops  # noqa: F401
from torchtitan.experiments.graph_trainer.trainer import GraphTrainingEngine
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.quantization.mxfp8 import MXFP8Linear
from torchtitan.tools.utils import has_cuda_capability, set_default_dtype
from torchtitan.trainer import Trainer

pytest.importorskip("flex_shard")

from flex_shard import (
    BucketSpec,
    flex_shard,
    FLEX_SHARD_META_ACTION,
    FLEX_SHARD_META_MESH_AXIS_NAMES,
    FLEX_SHARD_META_PARAM_FQNS,
    FLEX_SHARD_META_PHASE,
    get_placements,
    MixedPrecisionPolicy,
)
from flex_shard.custom_placements import Shard
from flex_shard.dist_muon.placement import make_mixed_placement_fn

from torchtitan.distributed.flex_shard_backend import FlexShardBackend
from torchtitan.experiments.graph_trainer.flex_shard import (
    _init_flex_shard_param,
    FLEX_SHARD_STRATEGY,
    GraphTrainerFlexShardBackend,
)
from torchtitan.experiments.graph_trainer.flex_shard_mxfp8 import (
    configure_flex_shard_mxfp8_blocks,
    FlexShardMXFP8Linear,
)
from torchtitan.experiments.graph_trainer.flex_shard_passes import (
    deduplicate_flex_shard_unshard_pass,
    flex_shard_fsdp_scheduling,
    forward_mutation_buffers,
    get_flex_shard_graph_regions,
    mark_flex_shard_unshard_recompute_regions_pass,
    prepare_flex_shard_recompute,
)


def _flex_shard_config(base=None, /, **changes):
    """Rebuild ``base`` (default: the llama3 debug model) with FlexShard selected.

    A dict value replaces fields of the config section of that name; any other
    value replaces the top-level field. Rebuilding re-runs the config
    validation that assigning a field would skip.
    """

    base = base or graph_trainer_llama3_debugmodel()
    changes["parallelism"] = {
        "fsdp_backend": GraphTrainerFlexShardBackend.Config(),
        **changes.get("parallelism", {}),
    }
    for name, value in changes.items():
        if isinstance(value, dict):
            changes[name] = replace(getattr(base, name), **value)
    return replace(base, **changes)


def _mxfp8_config_with_bf16_backward():
    """The MXFP8 debug model, as block storage needs it: bf16 inputs for backward."""
    config = graph_trainer_deepseek_v3_debugmodel_mxfp8()
    for _, linear, _, _ in config.model.traverse(MXFP8Linear.Config):
        linear.input_activation_format_for_backward = "bf16"
    return config


class TestInitFlexShardParam(TestCase):
    """What param_init does with a FlexShard parameter."""

    def _init(self, init_fn, placements):
        param = torch.nn.Parameter(torch.zeros(2))
        ep_groups = WeakTensorKeyDictionary()
        module = "torchtitan.experiments.graph_trainer.flex_shard"
        with (
            patch(f"{module}.get_placements", return_value=placements),
            patch(f"{module}.init_from_full") as init_from_full,
        ):
            _init_flex_shard_param(
                param,
                layout=spmd.SpmdType({}),
                global_layout="global_layout",
                init_fn=init_fn,
                parallelism_context=SimpleNamespace(
                    get_optional_mesh=lambda axis: None
                ),
                ep_groups=ep_groups,
            )
        return param, ep_groups, init_from_full

    def test_skip_param_init_leaves_the_shard_alone(self) -> None:
        param, ep_groups, init_from_full = self._init(skip_param_init, (Shard(0),))
        init_from_full.assert_not_called()
        self.assertIsNone(ep_groups[param])

    def test_initializes_the_shard_from_the_full_parameter(self) -> None:
        param, _, init_from_full = self._init(torch.nn.init.zeros_, (Shard(0),))
        init_from_full.assert_called_once_with(
            param, "global_layout", torch.nn.init.zeros_
        )

    def test_rejects_storage_it_cannot_initialize(self) -> None:
        with self.assertRaisesRegex(ValueError, "block-sharded"):
            self._init(torch.nn.init.zeros_, (object(),))


class TestFlexShardCustomPlacementTracing(FSDPTest):
    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    def test_mixed_placements_trace_remat_and_overlap(self) -> None:
        """Guard native mixed storage through tracing and annotation-based passes."""

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    torch.nn.Sequential(
                        torch.nn.Linear(8, 8),
                        torch.nn.ReLU(),
                        torch.nn.Linear(8, 8),
                    )
                    for _ in range(2)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = layer(x)
                return x

        torch.manual_seed(42)
        device = torch.accelerator.current_device_index()
        model = Model().to(device)
        annotate_module_fqns(model)
        mesh = init_device_mesh(
            next(model.parameters()).device.type,
            (self.world_size,),
            mesh_dim_names=("fsdp",),
        )
        named_params = list(model.named_parameters())
        placement_fn = make_mixed_placement_fn(
            owned_rank_by_fqn={
                fqn: int(fqn.split(".")[2]) // 2
                for fqn, _ in named_params
                if fqn.endswith("bias")
            },
            blocks_per_rank_by_fqn={
                fqn: (1, 3) for fqn, _ in named_params if fqn.endswith("weight")
            },
        )
        flex_shard(
            model,
            buckets=[
                BucketSpec(
                    [f"layers.{layer_id}.*"],
                    mesh=mesh,
                    placement_fn=placement_fn,
                    mp_policy=MixedPrecisionPolicy(
                        param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
                    ),
                    reshard_after_forward=False,
                )
                for layer_id in range(2)
            ],
        )
        bucket_fqns = {
            tuple(storage.param_infos) for storage in model.sharded_bucket_storages
        }
        torch.manual_seed(42 + self.rank)
        inputs = torch.randn(4, 8, device=device, dtype=torch.bfloat16)

        def _forward_backward(x) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            params = tuple(model.parameters())
            loss = model(x).float().square().sum()
            return loss, torch.autograd.grad(loss, params)

        def _eager_forward_backward(x) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            model.zero_grad(set_to_none=True)
            loss = model(x).float().square().sum()
            loss.backward()
            return loss.detach(), tuple(
                param.grad.detach().clone() for param in model.parameters()
            )

        with torch.compiler.config.patch(compile_on_one_rank=True):
            traced = minimal_fx_tracer(_forward_backward, module=model)(inputs)
        expected = _eager_forward_backward(inputs)
        self.assertEqual(
            run_traced(traced, module=model)(inputs), expected, atol=0, rtol=0
        )
        c10d = torch.ops._c10d_functional
        actions = {
            c10d.all_gather_into_tensor.default: "unshard",
            c10d.reduce_scatter_tensor.default: "reduce_grad",
        }

        def _collect_launches() -> defaultdict[
            tuple[Literal["unshard", "reduce_grad"], bool], list[fx.Node]
        ]:
            launches = defaultdict(list)
            phases = defaultdict(set)
            for node in traced.gm.graph.nodes:
                custom = node.meta.get("custom", {})
                action = custom.get(FLEX_SHARD_META_ACTION)
                if action in actions.values() and node.op != "placeholder":
                    phases[action].add(custom[FLEX_SHARD_META_PHASE])
                if node.target not in (*actions, c10d.wait_tensor.default):
                    continue
                self.assertIn(custom[FLEX_SHARD_META_PARAM_FQNS], bucket_fqns)
                self.assertEqual(custom[FLEX_SHARD_META_MESH_AXIS_NAMES], ("fsdp",))
                self.assertEqual(custom[FLEX_SHARD_META_PHASE], "execute")
                if node.target in actions:
                    self.assertEqual(action, actions[node.target])
                    launches[action, node.meta.get("autograd_backward", False)].append(
                        node
                    )
            self.assertEqual(
                dict(phases),
                {
                    action: {"prepare", "execute", "finish"}
                    for action in actions.values()
                },
            )
            return launches

        self.assertEqual(
            {key: len(nodes) for key, nodes in _collect_launches().items()},
            {("unshard", False): 2, ("reduce_grad", True): 2},
        )
        apply_graph_passes(
            traced.gm,
            traced.example_inputs,
            [canonicalize_graph_pass, deduplicate_flex_shard_unshard_pass],
        )
        config = SimpleNamespace(
            compile=GraphTrainerCompileConfig(memory_policy="full"),
            parallelism=ParallelismConfig(
                fsdp_reshard_after_forward="always",
                fsdp_backend=GraphTrainerFlexShardBackend.Config(),
            ),
        )
        tag_with_memory_policy_pass(traced.gm, config=config)
        apply_graph_passes(
            traced.gm,
            traced.example_inputs,
            [
                selective_activation_remat_pass,
                flex_shard_fsdp_scheduling,
            ],
        )
        launches = _collect_launches()
        self.assertEqual(len(launches["unshard", False]), 2)
        self.assertEqual(len(launches["reduce_grad", True]), 2)
        positions = {node: index for index, node in enumerate(traced.gm.graph.nodes)}
        for first, second in launches.values():
            wait = next(
                user for user in first.users if user.target is c10d.wait_tensor.default
            )
            self.assertLess(positions[second], positions[wait])
        self.assertEqual(
            run_traced(traced, module=model)(inputs), expected, atol=0, rtol=0
        )
        with torch.no_grad():
            for param in model.parameters():
                param.mul_(0.5)
        changed_expected = _eager_forward_backward(inputs)
        self.assertNotEqual(changed_expected[0], expected[0])
        self.assertEqual(
            run_traced(traced, module=model)(inputs), changed_expected, atol=0, rtol=0
        )
        traced.gm.graph.lint()


def _layout_problems(
    checkpoint_dir: str, expected_shapes: dict[str, tuple[int, ...]]
) -> list[str]:
    """Describe saved tensors that are not laid out as the unsharded model.

    A tensor's chunks must tile its global shape exactly once, and each parameter
    and its Adam state must have the parameter's unsharded shape.
    """

    problems = []
    saved = FileSystemReader(checkpoint_dir).read_metadata().state_dict_metadata
    for name, shape in expected_shapes.items():
        for key in (
            name,
            f"optimizer.state.{name}.exp_avg",
            f"optimizer.state.{name}.exp_avg_sq",
        ):
            tensor = saved.get(key)
            if not isinstance(tensor, TensorStorageMetadata) or (
                tuple(tensor.size) != shape
            ):
                problems.append(
                    f"{key} saved as {getattr(tensor, 'size', None)}, expected {shape}"
                )
    for name, tensor in saved.items():
        if not isinstance(tensor, TensorStorageMetadata):
            continue
        chunks = tensor.chunks
        in_bounds = all(
            0 <= offset and offset + size <= extent
            for chunk in chunks
            for offset, size, extent in zip(chunk.offsets, chunk.sizes, tensor.size)
        )
        disjoint = all(
            any(
                a_offset + a_size <= b_offset or b_offset + b_size <= a_offset
                for a_offset, a_size, b_offset, b_size in zip(
                    a.offsets, a.sizes, b.offsets, b.sizes
                )
            )
            for i, a in enumerate(chunks)
            for b in chunks[i + 1 :]
        )
        covered = sum(math.prod(chunk.sizes) for chunk in chunks)
        if not (in_bounds and disjoint and covered == math.prod(tensor.size)):
            problems.append(f"{name} chunks do not tile {tuple(tensor.size)}")
    return problems


class _FlexShardEngineTest(FSDPTest):
    """Two ranks, each with a GraphTrainingEngine built from a FlexShard config."""

    @property
    def world_size(self) -> int:
        return 2

    @contextlib.contextmanager
    def engine(self, config):
        config.training.disable_accelerator_graphs = True
        config.debug.seed = 42
        output_dir = f"{self.file_name}_output"
        os.makedirs(output_dir, exist_ok=True)
        with patch.dict(os.environ, {"LOCAL_RANK": str(self.rank)}):
            engine = GraphTrainingEngine(
                config,
                model_config=config.model,
                precision=config.precision,
                max_num_documents=None,
                output_dir=output_dir,
            )
            try:
                engine.initialize(hf_assets_path=config.hf_assets_path)
                yield engine
            finally:
                engine.close()
                dist.barrier()
                if self.rank == 0:
                    shutil.rmtree(output_dir)

    def dense_config(self):
        return _flex_shard_config(
            graph_trainer_llama3_debugmodel(),
            parallelism=dict(data_parallel_shard_degree=self.world_size),
        )

    def expert_parallel_config(self, *, dist_moe: bool):
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=self.world_size, expert_parallel_degree=2
        )
        if not dist_moe:
            config = deepseek_v3.graph_trainer_deepseek_v3_debugmodel(
                parallelism=parallelism
            )
            return _flex_shard_config(config)
        if importlib.util.find_spec("dist_moe") is None:
            self.skipTest("dist_moe is not installed")
        config = deepseek_v3.graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16(
            seq_len=128, parallelism=parallelism
        )
        # The tests never run the model, so they need no Dist-MoE runtime.
        config.dist_moe_runtime = None
        return _flex_shard_config(config)


class TestFlexShardCheckpoint(_FlexShardEngineTest):
    def _check_round_trip(self, config) -> None:
        """Catch local shards saved as replicas, including cast model exports."""

        # The model builds with unsharded shapes; parallelizing shards them later.
        with torch.device("meta"):
            expected_shapes = {
                name: tuple(param.shape)
                for name, param in config.model.build().named_parameters()
            }
        config.training.steps = 2
        config.optim.lr_scheduler.warmup_steps = 0
        config.checkpointer = CheckpointManager.Config(
            interval=1,
            last_save_model_only=False,
        )
        with self.engine(config) as engine:
            checkpoint_dir = os.path.join(f"{self.file_name}_output", "checkpoint")
            model = engine.model_parts[0]
            optimizers = engine.optim.optimizers

            def snapshot():
                return (
                    {
                        name: param.detach().clone()
                        for name, param in model.named_parameters()
                    },
                    {
                        name: value.detach().clone()
                        for name, value in optimizers.state_dict().items()
                        if isinstance(value, torch.Tensor)
                    },
                )

            def update(value):
                for param in model.parameters():
                    param.grad = torch.full_like(param, value + self.rank)
                optimizers.step()
                optimizers.zero_grad(set_to_none=True)

            update(1)
            saved = snapshot()
            engine.num_completed_steps = 1
            self.assertTrue(engine.save_checkpoint())
            # Every rank asserts, so a failure cannot leave the others waiting
            # in a collective.
            problems = [None]
            if self.rank == 0:
                problems[0] = _layout_problems(
                    os.path.join(checkpoint_dir, "step-1"), expected_shapes
                )
            dist.broadcast_object_list(problems, src=0)
            self.assertEqual(problems[0], [])
            update(2)
            uninterrupted = snapshot()
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                for value in optimizers.state_dict().values():
                    if isinstance(value, torch.Tensor):
                        value.zero_()
            engine.num_completed_steps = 0
            self.assertTrue(engine.load_checkpoint())
            self.assertEqual(engine.num_completed_steps, 1)
            self.assertEqual(snapshot(), saved, atol=0, rtol=0)
            update(2)
            self.assertEqual(snapshot(), uninterrupted, atol=0, rtol=0)

            # Export creates fresh BF16 tensors. Their layouts must still
            # describe the full parameter when DCP writes and reloads them.
            expected_export = export_state_dict(
                uninterrupted[0], dtype=torch.bfloat16, model_parts=[model]
            )
            engine.checkpointer.last_save_model_only = True
            engine.checkpointer.export_dtype = torch.bfloat16
            engine.num_completed_steps = 2
            self.assertTrue(engine.save_checkpoint(last_step=True))
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
            dcp.load(
                model.state_dict(),
                checkpoint_id=os.path.join(checkpoint_dir, "exports", "step-2"),
            )
            self.assertEqual(
                {name: param.detach() for name, param in model.named_parameters()},
                {
                    name: expected_export[name].to(param.dtype)
                    for name, param in model.named_parameters()
                },
                atol=0,
                rtol=0,
            )

    @skip_if_lt_x_gpu(2)
    def test_restore_optimizer_and_dtype_export(self) -> None:
        self._check_round_trip(self.dense_config())

    @skip_if_lt_x_gpu(2)
    def test_mxfp8_block_storage(self) -> None:
        if not has_cuda_capability(10, 0):
            self.skipTest("MXFP8 needs sm_100 or newer")
        config = _mxfp8_config_with_bf16_backward()
        config.parallelism.data_parallel_shard_degree = self.world_size
        self._check_round_trip(configure_flex_shard_mxfp8_blocks(config))

    @skip_if_lt_x_gpu(2)
    def test_expert_parallel(self) -> None:
        self._check_round_trip(self.expert_parallel_config(dist_moe=False))

    @skip_if_lt_x_gpu(2)
    def test_dist_moe_expert_parallel(self) -> None:
        self._check_round_trip(self.expert_parallel_config(dist_moe=True))


class TestFlexShardInitialization(_FlexShardEngineTest):
    @skip_if_lt_x_gpu(2)
    def test_shards_equal_one_device_initialization(self) -> None:
        """Each rank's shard is its slice of the whole parameter's initialization."""

        config = self.dense_config()
        with self.engine(config) as engine:
            shards = dict(engine.model_parts[0].named_parameters())
            torch.manual_seed(config.debug.seed)
            dtype = TORCH_DTYPE_MAP[config.precision.dtype]
            with torch.device("meta"), set_default_dtype(dtype):
                reference = config.model.build()
            reference.to_empty(device=engine.device)
            with torch.no_grad():
                reference.init_weights()
            for name, full in reference.named_parameters():
                (placement,) = get_placements(shards[name])
                with self.subTest(name):
                    self.assertEqual(
                        shards[name],
                        full.chunk(self.world_size, dim=placement.dim)[self.rank],
                        atol=0,
                        rtol=0,
                    )


class TestFlexShardGradClip(_FlexShardEngineTest):
    def _check_clip(self, config) -> None:
        """Clip like one device would: by the norm of the unsharded gradients."""
        with self.engine(config) as engine:
            params = [p for p in engine.model_parts[0].parameters() if p.requires_grad]
            generator = torch.Generator(device=engine.device).manual_seed(self.rank)
            grads = [
                torch.randn(
                    p.shape, generator=generator, device=p.device, dtype=p.dtype
                )
                for p in params
            ]
            # Every element of every parameter lives on exactly one rank.
            squared_norm = sum(grad.square().sum() for grad in grads)
            dist.all_reduce(squared_norm)
            norm = squared_norm.sqrt()
            for max_norm in (norm / 2, norm * 2):
                for param, grad in zip(params, grads):
                    param.grad = grad.clone()
                returned = engine.optim.gradient_clipper.clip_grad_norm_(
                    params,
                    max_norm.item(),
                    parallelism_context=engine.parallelism_context,
                )
                self.assertEqual(returned, norm, atol=0, rtol=1e-5)
                coefficient = min(1.0, max_norm.item() / (norm.item() + 1e-6))
                for param, grad in zip(params, grads):
                    self.assertEqual(param.grad, grad * coefficient, atol=0, rtol=1e-5)

    @skip_if_lt_x_gpu(2)
    def test_dense(self) -> None:
        self._check_clip(self.dense_config())

    @skip_if_lt_x_gpu(2)
    def test_expert_parallel(self) -> None:
        self._check_clip(self.expert_parallel_config(dist_moe=False))

    @skip_if_lt_x_gpu(2)
    def test_dist_moe_expert_parallel(self) -> None:
        self._check_clip(self.expert_parallel_config(dist_moe=True))


@dataclass(kw_only=True, slots=True)
class _OtherClipperConfig(GradientClipper.Config):
    pass


def _mtp_config():
    config = to_graph_trainer_config(
        deepseek_v3_debugmodel_mtp(), GraphTrainerDeepSeekV3Model.Config
    )
    config.compile = GraphTrainerCompileConfig()
    return config


def _tied_weights_config():
    return graph_trainer_qwen3_debugmodel()


def _config_without_param_init():
    config = graph_trainer_llama3_debugmodel()
    next(iter(config.model.traverse(Linear.Config)))[1].param_init = None
    return config


class TestFlexShardValidation(TestCase):
    """GraphTrainer.Config construction rejects what FlexShard cannot do yet."""

    @parametrize(
        "build,match",
        [
            subtest((partial(_flex_shard_config, **changes), match), name=name)
            for name, changes, match in (
                (
                    "hsdp",
                    dict(parallelism=dict(data_parallel_replicate_degree=2)),
                    "data_parallel_replicate_degree",
                ),
                (
                    "cpu_offload",
                    dict(
                        parallelism=dict(fsdp_enable_cpu_offloading=True),
                        debug=dict(distinct_seed_mesh_axes=["dp_shard"]),
                    ),
                    "fsdp_enable_cpu_offloading",
                ),
                (
                    "tensor_parallel",
                    dict(parallelism=dict(tensor_parallel_degree=2)),
                    "tensor_parallel_degree",
                ),
                (
                    "context_parallel",
                    dict(parallelism=dict(context_parallel_degree=2)),
                    "context_parallel_degree",
                ),
                (
                    "unshard_in_current_stream",
                    dict(parallelism=dict(fsdp_unshard_in_current_stream=True)),
                    "fsdp_unshard_in_current_stream",
                ),
                (
                    "spmd_typechecking",
                    dict(debug=dict(spmd_typechecking=True)),
                    "debug.spmd_typechecking",
                ),
                (
                    "offload_memory_policy",
                    dict(compile=dict(memory_policy="sac_and_offload")),
                    "sac_and_offload",
                ),
                (
                    "paged_stash_memory_policy",
                    dict(compile=dict(memory_policy="sac_and_paged_stash")),
                    "sac_and_paged_stash",
                ),
                (
                    "ag_rs_overlap",
                    dict(compile=dict(enable_fsdp_ag_rs_overlap=True)),
                    "enable_fsdp_ag_rs_overlap",
                ),
                (
                    "dense_region_overlap",
                    dict(compile=dict(enable_fsdp_dense_region_overlap=True)),
                    "enable_fsdp_dense_region_overlap",
                ),
                (
                    "autoparallel",
                    dict(compile=dict(enable_autoparallel=True)),
                    "enable_autoparallel",
                ),
                (
                    "dist_muon",
                    dict(
                        optim=dict(
                            optimizer=OptimizersContainer.Config(
                                optimizers=[
                                    DistMuon.Config(
                                        pattern=".*",
                                        compute_sharding_by_fqn={},
                                        bucket_configs=(),
                                    )
                                ]
                            )
                        )
                    ),
                    "DistMuon",
                ),
                (
                    "dist_muon_checkpointing",
                    dict(
                        checkpointer=CheckpointManager.Config(),
                        optim=dict(
                            optimizer=OptimizersContainer.Config(
                                optimizers=[
                                    DistMuon.Config(
                                        pattern=".*",
                                        compute_sharding_by_fqn={},
                                        bucket_configs=(),
                                    )
                                ]
                            )
                        ),
                    ),
                    "checkpointing optimizers other than Adam",
                ),
                (
                    "other_gradient_clipper",
                    dict(optim=dict(gradient_clipper=_OtherClipperConfig())),
                    "gradient clippers other than GradientClipper",
                ),
                (
                    "async_checkpoint_save",
                    dict(checkpointer=CheckpointManager.Config(async_mode="async")),
                    "async checkpoint saves",
                ),
                (
                    "hf_final_save",
                    dict(checkpointer=CheckpointManager.Config(last_save_in_hf=True)),
                    "HF checkpoints",
                ),
                (
                    "hf_initial_load",
                    dict(
                        checkpointer=CheckpointManager.Config(initial_load_in_hf=True)
                    ),
                    "HF checkpoints",
                ),
                (
                    "ema_with_checkpointing",
                    dict(
                        checkpointer=CheckpointManager.Config(),
                        optim=dict(ema=EMA.Config(decays=[0.999])),
                    ),
                    "optim.ema",
                ),
            )
        ]
        + [
            subtest(
                (lambda: _flex_shard_config(_mtp_config()), "multi-token"), name="mtp"
            ),
            subtest(
                (lambda: _flex_shard_config(_tied_weights_config()), "tied weights"),
                name="tied_weights",
            ),
            subtest(
                (
                    lambda: _flex_shard_config(_config_without_param_init()),
                    r"reset_parameters\(\)",
                ),
                name="module_without_param_init",
            ),
        ],
    )
    def test_rejects(self, build, match) -> None:
        with self.assertRaisesRegex(ValueError, match):
            build()

    @parametrize(
        "changes",
        [
            subtest({}, name="default"),
            subtest(dict(checkpointer=CheckpointManager.Config()), name="checkpoint"),
            subtest(
                dict(
                    checkpointer=CheckpointManager.Config(
                        load_only=True, async_mode="async", last_save_in_hf=True
                    )
                ),
                name="load_only_with_any_mode",
            ),
            subtest(
                dict(optim=dict(ema=EMA.Config(decays=[0.999]))),
                name="ema_without_checkpoint",
            ),
            *(
                subtest(
                    dict(compile=dict(memory_policy=policy)), name=f"{policy}_memory"
                )
                for policy in ("none", "default", "full", "eager", "min_cut")
            ),
        ],
    )
    def test_accepts(self, changes) -> None:
        _flex_shard_config(**changes)

    def test_default_backend_keeps_the_options_flex_shard_rejects(self) -> None:
        config = graph_trainer_llama3_debugmodel()
        for compile_changes in (
            dict(memory_policy="sac_and_offload"),
            dict(enable_fsdp_ag_rs_overlap=True),
            dict(enable_fsdp_dense_region_overlap=True),
        ):
            with self.subTest(**compile_changes):
                replace(config, compile=replace(config.compile, **compile_changes))

    def test_rejects_the_core_flex_shard_backend(self) -> None:
        config = graph_trainer_llama3_debugmodel()
        with self.assertRaisesRegex(ValueError, "trainers other than"):
            replace(
                config,
                parallelism=replace(
                    config.parallelism, fsdp_backend=FlexShardBackend.Config()
                ),
            )

    def test_mxfp8_weights_need_block_storage(self) -> None:
        if not has_cuda_capability(10, 0):
            self.skipTest("MXFP8 needs sm_100 or newer")
        with self.assertRaisesRegex(ValueError, "without block storage"):
            _flex_shard_config(graph_trainer_deepseek_v3_debugmodel_mxfp8())
        configure_flex_shard_mxfp8_blocks(_mxfp8_config_with_bf16_backward())

    def test_mxfp8_block_storage_rejects_mxfp8_backward_activations(self) -> None:
        if not has_cuda_capability(10, 0):
            self.skipTest("MXFP8 needs sm_100 or newer")
        # The recipe keeps some linears' inputs for backward in mxfp8.
        config = graph_trainer_deepseek_v3_debugmodel_mxfp8()
        with self.assertRaisesRegex(ValueError, "input_activation_format_for_backward"):
            configure_flex_shard_mxfp8_blocks(config)
        self.assertFalse(list(config.model.traverse(FlexShardMXFP8Linear.Config)))
        self.assertNotIsInstance(
            config.parallelism.fsdp_backend, GraphTrainerFlexShardBackend.Config
        )

    def test_requires_graph_trainer(self) -> None:
        config = llama3_debugmodel()
        for trainer in (None, Trainer):
            with self.subTest(trainer=trainer):
                with self.assertRaisesRegex(ValueError, "requires GraphTrainer"):
                    GraphTrainerFlexShardBackend.Config().build().validate_trainer(
                        loss=config.loss,
                        checkpointer=None,
                        optim=config.optim,
                        trainer=trainer,
                    )


class TestFlexShardRecipes(TestCase):
    """Recipes assign fsdp_backend after construction; rebuilding re-validates."""

    @parametrize(
        "module,name",
        [
            subtest((module, name), name=case)
            for case, module, name in (
                (
                    "numerics",
                    "numerics",
                    "llama3_graph_flex_shard_numerics",
                ),
                (
                    "numerics_gradient_accumulation",
                    "numerics",
                    "llama3_graph_flex_shard_gradient_accumulation_numerics",
                ),
                (
                    "numerics_gradient_accumulation_every_microbatch",
                    "numerics",
                    "llama3_graph_flex_shard_gradient_accumulation_every_microbatch_numerics",
                ),
                ("numerics_pp", "numerics", "llama3_graph_flex_shard_pp_numerics"),
                ("precompile", "precompile", "llama3_precompile_fsdp_flex_shard"),
                (
                    "b200_dist_moe",
                    "b200",
                    "graph_trainer_deepseek_v3_debugmodel_dist_moe_bf16_fsdp2_ep2_flex_shard",
                ),
            )
        ],
    )
    def test_recipe_is_valid(self, module, name) -> None:
        if module == "b200" and importlib.util.find_spec("dist_moe") is None:
            self.skipTest("dist_moe is not installed")
        recipes = importlib.import_module(
            f"torchtitan_recipes.tests.graph_trainer.{module}"
        )
        with patch.dict(os.environ, {"TORCHTITAN_PRECOMPILE_ARTIFACT_DIR": "unused"}):
            replace(getattr(recipes, name)())


class TestFlexShardPrecompile(TestCase):
    def test_parallelism_context_carries_the_configured_backend(self) -> None:
        """Precompile parallelizes with the backend the config selects."""

        def placement_fn(named_params, mesh):
            return {name: ("custom",) for name, _ in named_params}

        class ParallelizedError(Exception):
            pass

        class Model(torch.nn.Module):
            def parallelize(self, **kwargs):
                raise ParallelizedError

        config = SimpleNamespace(
            compile=SimpleNamespace(precompile_artifact_dir="unused"),
            parallelism=SimpleNamespace(
                data_parallel_replicate_degree=1,
                data_parallel_shard_degree=2,
                context_parallel_degree=1,
                tensor_parallel_degree=1,
                pipeline_parallel_degree=1,
                expert_parallel_degree=1,
                enable_sequence_parallel=False,
                fsdp_backend=GraphTrainerFlexShardBackend.Config(
                    placement_fn=placement_fn
                ),
            ),
            debug=SimpleNamespace(deterministic=False),
            override=SimpleNamespace(imports=[]),
            model=SimpleNamespace(build=Model),
            precision=SimpleNamespace(dtype="bfloat16", param_dtype="float32"),
            training=None,
            activation_remat=None,
            dump_folder="unused",
        )
        with (
            patch.object(precompile_main.dist, "init_process_group"),
            patch.object(precompile_main, "_register_coor_ops"),
            patch.object(precompile_main, "ParallelismContext") as context_cls,
            patch.object(torch.accelerator, "set_device_index"),
            patch("torch.distributed.config.compile_on_one_rank", False),
            self.assertRaises(ParallelizedError),
        ):
            precompile_main._common_setup(config)
        backend = context_cls.call_args.kwargs["sharding_backend"]
        self.assertIsInstance(backend, GraphTrainerFlexShardBackend)
        self.assertIs(backend.config.placement_fn, placement_fn)


class TestFlexShardGraphRegions(TestCase):
    """What GraphPP extracts of a FlexShard graph, from its annotations alone."""

    def setUp(self) -> None:
        super().setUp()

        self.get_regions = get_flex_shard_graph_regions
        self.graph = fx.Graph()

    def _node(
        self, target, *args, action=None, phase="execute", fqns=(), val="t", **meta
    ):
        node = self.graph.call_function(target, args)
        node.meta["val"] = torch.empty(2) if val == "t" else val
        if action is not None:
            node.meta["custom"] = {
                "flex_shard_action": action,
                "flex_shard_phase": phase,
                "flex_shard_param_fqns": fqns,
                "flex_shard_mesh_axis_names": ("fsdp",),
            }
        node.meta.update(meta)
        return node

    def _reduce_bucket(self, fqn, *, extra_input=None, collective=True):
        """A packed gradient buffer and the nodes that reduce it in place."""
        aten, c10d = torch.ops.aten, torch.ops._c10d_functional
        x = self.graph.placeholder(f"x_{fqn.replace('.', '_')}")
        x.meta["val"] = torch.empty(2)
        packed = self._node(aten.empty_like.default, x)
        region = dict(action="reduce_grad", fqns=(fqn,))
        scratch = self._node(aten.empty_like.default, packed, phase="prepare", **region)
        execution, source = [], packed
        if collective:
            reduced = self._node(
                c10d.reduce_scatter_tensor.default, packed, "sum", 1, "pg", **region
            )
            source = self._node(c10d.wait_tensor.default, reduced, **region)
            execution = [reduced, source]
        received = self._node(aten.empty_like.default, source, **region)
        args = (received, source) if extra_input is None else (received, extra_input)
        write = self._node(aten.copy_.default, *args, **region)
        output = self._node(aten.slice.Tensor, received, 0, 0, 2)
        return SimpleNamespace(
            packed=packed,
            scratch=scratch,
            execution=(*execution, received, write),
            output=output,
        )

    def _finish(self, *outputs):
        self.graph.output(tuple(outputs))
        return fx.GraphModule({}, self.graph)

    def test_each_reduction_extracts_only_its_execution_nodes(self) -> None:
        first, second = self._reduce_bucket("a.weight"), self._reduce_bucket("b.weight")
        regions = self.get_regions(self._finish(first.output, second.output))
        self.assertEqual(
            regions.reduce_grad_node_names,
            {node.name for bucket in (first, second) for node in bucket.execution},
        )
        self.assertEqual(
            regions.reduce_grad_inputs,
            (
                (first.output.name, first.packed.name),
                (second.output.name, second.packed.name),
            ),
        )

    def test_an_output_of_two_reductions_blocks_both(self) -> None:
        first, second, third = (
            self._reduce_bucket(f"{name}.weight") for name in ("a", "b", "c")
        )
        both = self._node(torch.ops.aten.add.Tensor, first.output, second.output)
        regions = self.get_regions(
            self._finish(first.output, both, second.output, third.output)
        )
        self.assertEqual(
            regions.reduce_grad_node_names, frozenset(n.name for n in third.execution)
        )
        self.assertEqual(
            regions.reduce_grad_inputs, ((third.output.name, third.packed.name),)
        )

    def test_a_reduction_needs_one_packed_input(self) -> None:
        extra = self.graph.placeholder("extra")
        extra.meta["val"] = torch.empty(2)
        bucket = self._reduce_bucket("a.weight", extra_input=extra)
        with self.assertRaisesRegex(ValueError, "requires one packed input"):
            self.get_regions(self._finish(bucket.output))

    def test_a_reduction_without_a_collective_is_not_extracted(self) -> None:
        bucket = self._reduce_bucket("a.weight", collective=False)
        regions = self.get_regions(self._finish(bucket.output))
        self.assertEqual(regions.reduce_grad_node_names, frozenset())
        self.assertEqual(regions.reduce_grad_inputs, ())

    def test_inputs_without_tensor_values_are_not_packed_inputs(self) -> None:
        scalar = self.graph.placeholder("scalar")
        scalar.meta["val"] = None
        bucket = self._reduce_bucket("a.weight", extra_input=scalar)
        regions = self.get_regions(self._finish(bucket.output))
        self.assertEqual(
            regions.reduce_grad_inputs, ((bucket.output.name, bucket.packed.name),)
        )

    def test_outputs_that_are_not_nodes_are_skipped(self) -> None:
        bucket = self._reduce_bucket("a.weight")
        regions = self.get_regions(self._finish(bucket.output, None))
        self.assertEqual(
            regions.reduce_grad_inputs, ((bucket.output.name, bucket.packed.name),)
        )

    def test_the_strategy_forwards_the_reduce_grad_input_flag(self) -> None:
        gm = self._finish(self._reduce_bucket("a.weight").output)
        for flag in (True, False):
            self.assertEqual(
                FLEX_SHARD_STRATEGY.graph_regions(gm, include_reduce_grad_inputs=flag),
                self.get_regions(gm, include_reduce_grad_inputs=flag),
            )
        regions = FLEX_SHARD_STRATEGY.graph_regions(
            gm, include_reduce_grad_inputs=False
        )
        self.assertEqual(regions.reduce_grad_inputs, ())

    def test_views_of_finished_gradients_join_their_reduction(self) -> None:
        aten, c10d = torch.ops.aten, torch.ops._c10d_functional
        x = self.graph.placeholder("x")
        x.meta["val"] = torch.empty(2)
        packed = self._node(aten.empty_like.default, x)
        region = dict(action="reduce_grad", fqns=("a.weight",))
        self._node(c10d.reduce_scatter_tensor.default, packed, "sum", 1, "pg", **region)
        received = self._node(aten.empty_like.default, packed, phase="finish", **region)
        unpacked = self._node(aten.view.default, received, [2])
        regions = self.get_regions(
            self._finish(unpacked), include_reduce_grad_inputs=False
        )
        self.assertIn(unpacked.name, regions.reduce_grad_node_names)
        self.assertEqual(unpacked.meta["custom"]["flex_shard_action"], "reduce_grad")

    def test_unshards_are_forward_nodes_and_their_tensor_outputs(self) -> None:
        aten = torch.ops.aten
        x = self.graph.placeholder("x")
        x.meta["val"] = torch.empty(2)
        region = dict(action="unshard", fqns=("a.weight",))
        gathered = self._node(aten.clone.default, x, **region)
        no_tensor = self._node(aten.view.default, gathered, [2], val=None, **region)
        weight = self._node(aten.view.default, gathered, [2], **region)
        used = self._node(aten.sin.default, weight)
        replay = self._node(aten.clone.default, x, autograd_backward=True, **region)
        regions = self.get_regions(self._finish(used, replay, no_tensor))
        self.assertEqual(
            regions.unshard_node_names, {gathered.name, no_tensor.name, weight.name}
        )
        self.assertEqual(regions.unshard_output_names, (weight.name,))


class TestFsdpStrategySelection(TestCase):
    def test_selects_by_backend(self) -> None:
        self.assertIs(get_fsdp_strategy(ParallelismConfig()), SIMPLE_FSDP_STRATEGY)
        flex_shard = ParallelismConfig(
            fsdp_backend=GraphTrainerFlexShardBackend.Config()
        )
        self.assertIs(get_fsdp_strategy(flex_shard), FLEX_SHARD_STRATEGY)

    def test_flex_shard_needs_its_backend_in_the_parallelism_context(self) -> None:
        context = SimpleNamespace(
            sharding_backend=FullyShardBackend(FullyShardBackend.Config())
        )
        with self.assertRaisesRegex(ValueError, "GraphTrainerFlexShardBackend"):
            FLEX_SHARD_STRATEGY.apply_to_model(
                torch.nn.Linear(1, 1),
                parallelism_context=context,
                precision=None,
                parallelism=None,
            )

    def test_rejects_unknown_backends(self) -> None:
        with self.assertRaisesRegex(ValueError, "SimpleFSDP"):
            get_fsdp_strategy(ParallelismConfig(fsdp_backend=FlexShardBackend.Config()))


class TestFlexShardStrategyHooks(TestCase):
    def setUp(self) -> None:
        super().setUp()

        self.fsdp_strategy = FLEX_SHARD_STRATEGY

    def test_scheduling_is_restricted_to_the_collectives_it_can_schedule(self) -> None:
        self.assertIs(
            self.fsdp_strategy.deduplicate_unshards_pass,
            deduplicate_flex_shard_unshard_pass,
        )
        self.assertIs(
            self.fsdp_strategy.scheduling_function, flex_shard_fsdp_scheduling
        )
        scheduling_pass = self.fsdp_strategy.scheduling_pass(
            module_bucket_plans=[], state_fqns=[]
        )
        self.assertIs(scheduling_pass.func, flex_shard_fsdp_scheduling)
        self.assertEqual((scheduling_pass.args, scheduling_pass.keywords), ((), {}))
        for flags, expected in (
            (
                (True, False, False),
                dict(schedule_all_gathers=True, schedule_reduce_scatters=False),
            ),
            (
                (False, True, False),
                dict(schedule_all_gathers=False, schedule_reduce_scatters=True),
            ),
            (
                (True, True, True),
                dict(schedule_all_gathers=True, schedule_reduce_scatters=True),
            ),
            ((False, False, True), None),
        ):
            with self.subTest(flags=flags):
                all_gathers, reduce_scatters, all_reduces = flags
                self.assertEqual(
                    self.fsdp_strategy.scheduling_options(
                        all_gathers=all_gathers,
                        reduce_scatters=reduce_scatters,
                        all_reduces=all_reduces,
                    ),
                    expected,
                )

    def test_metadata_inference_cleanup_reshards_and_drops_gradients(self) -> None:
        class Part(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.resharded = 0

            def reshard(self) -> None:
                self.resharded += 1

        part = Part()
        part.weight.grad = torch.ones(1)
        cleanup = self.fsdp_strategy.post_metadata_inference_cleanup([part])
        self.assertEqual(part.resharded, 0)
        cleanup()
        self.assertEqual(part.resharded, 1)
        self.assertIsNone(part.weight.grad)

    def test_checkpoint_hooks_cover_every_optimizer(self) -> None:
        optimizers = SimpleNamespace(optimizers=["adam", "adamw"])
        parts = [torch.nn.Linear(1, 1)]
        module = "torchtitan.experiments.graph_trainer.flex_shard"
        with patch(f"{module}.register_optimizer_checkpoint_hook") as register:
            self.fsdp_strategy.register_checkpoint_hooks(parts, optimizers)
        self.assertEqual(
            [call.args[0] for call in register.call_args_list], ["adam", "adamw"]
        )
        for call in register.call_args_list:
            self.assertIsInstance(call.args[1], torch.nn.ModuleList)
            self.assertEqual(list(call.args[1]), parts)

    def test_simple_fsdp_needs_none_of_these(self) -> None:
        gm = fx.GraphModule({}, fx.Graph())
        self.assertIsNone(SIMPLE_FSDP_STRATEGY.graph_regions(gm))
        self.assertIsNone(SIMPLE_FSDP_STRATEGY.post_metadata_inference_cleanup([]))
        SIMPLE_FSDP_STRATEGY.register_checkpoint_hooks(
            [], SimpleNamespace(optimizers=[])
        )


class TestFlexShardScheduling(TestCase):
    """Guard marked buffer writes, repeated buckets, and dependency-safe overlap."""

    def setUp(self) -> None:
        super().setUp()

        self.deduplicate = deduplicate_flex_shard_unshard_pass
        self.schedule = flex_shard_fsdp_scheduling
        self.mark_recompute_regions = mark_flex_shard_unshard_recompute_regions_pass
        self.flex_shard_passes_logger = (
            "torchtitan.experiments.graph_trainer.flex_shard_passes"
        )

    def _remat_bucket_graph(
        self,
    ) -> tuple[fx.GraphModule, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        graph = torch.fx.Graph()
        param, x, grad = [graph.placeholder(name) for name in ("param", "x", "grad")]
        gathered = graph.call_function(torch.ops.aten.cat.default, ([param, param],))
        buffer = graph.call_function(torch.ops.aten.empty_like.default, (gathered,))
        weight = graph.call_function(torch.ops.aten.view.default, (buffer, (4, 2)))
        copy = graph.call_function(
            torch.ops.aten._foreach_copy_.default, ([buffer], [gathered])
        )
        for node in (gathered, buffer, weight, copy):
            node.meta["custom"] = {
                "flex_shard_action": "unshard",
                "flex_shard_param_fqns": ("layers.0.weight",),
                "flex_shard_mesh_axis_names": ("fsdp",),
                "flex_shard_phase": "prepare"
                if node in (gathered, buffer)
                else "execute",
            }
        forward_weight = graph.call_function(torch.ops.aten.alias.default, (weight,))
        forward = graph.call_function(torch.ops.aten.mm.default, (x, forward_weight))
        transpose = graph.call_function(torch.ops.aten.t.default, (weight,))
        backward = graph.call_function(torch.ops.aten.mm.default, (grad, transpose))
        for node in (forward_weight, forward, transpose, backward):
            node.meta["custom"] = {"module_fqn": "layers.0"}
        transpose.meta["autograd_backward"] = backward.meta["autograd_backward"] = True
        graph.output((forward, backward))
        gm = torch.fx.GraphModule({}, graph)
        inputs = (torch.randn(2, 2), torch.randn(3, 4), torch.randn(3, 2))
        with torch._subclasses.FakeTensorMode() as mode:
            FakeTensorProp(gm, mode=mode).propagate(*inputs)
        return gm, inputs

    def test_forward_mutation_buffers_are_saved(self) -> None:
        """A buffer that a forward in-place op fills is saved, not recreated."""

        for policy_fn in (_make_default_memory_policy(), _make_full_memory_policy()):
            with self.subTest(policy_fn=policy_fn):
                graph = torch.fx.Graph()
                x = graph.placeholder("x")
                buffer = graph.call_function(torch.ops.aten.zeros_like.default, (x,))
                target = graph.call_function(
                    torch.ops.aten.view.default, (buffer, [2, 2])
                )
                source = graph.call_function(torch.ops.aten.view.default, (x, [2, 2]))
                writer = graph.call_function(
                    torch.ops.aten._foreach_copy_.default, ([target], [source])
                )
                writer.meta["custom"] = {_MODULE_FQN: "loss"}
                fwd = graph.call_function(torch.ops.aten.sin.default, (buffer,))
                bwd = graph.call_function(torch.ops.aten.mul.Tensor, (fwd, x))
                bwd.meta["autograd_backward"] = True
                graph.output(bwd)
                gm = torch.fx.GraphModule({}, graph)
                inputs = torch.arange(1.0, 5.0)
                expected = gm(inputs)
                tag_sac_policy(
                    gm,
                    policy_fn=policy_fn,
                    force_save_nodes=forward_mutation_buffers(gm),
                )
                selective_activation_remat_pass(gm)
                for node in (buffer, target):
                    self.assertEqual(node.meta["recompute"], CheckpointPolicy.MUST_SAVE)
                self.assertEqual(gm(inputs), expected, atol=0, rtol=0)

    def test_rematerializes_fresh_unshard_buffers(self) -> None:
        gm, inputs = self._remat_bucket_graph()
        gather = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.cat.default
        )[0]
        gm.mesh_device = torch.device("cpu")
        with gm.graph.inserting_before(gather):
            mesh_device = gm.graph.create_node("get_attr", "mesh_device")
            size = gm.graph.call_function(
                torch.ops.aten.sym_size.int, (gather.all_input_nodes[0], 0)
            )
        for node in (mesh_device, size):
            node.meta["custom"] = dict(
                gather.meta["custom"], flex_shard_phase="prepare"
            )
        allocation = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.empty_like.default
        )[0]
        allocation.kwargs = dict(allocation.kwargs, device=mesh_device)
        output = gm.graph.find_nodes(op="output")[0]
        # Shared device/shape queries must not pin one bucket for another layer.
        with gm.graph.inserting_before(output):
            shared_query_user = gm.graph.call_function(
                torch.ops.aten.zeros.default, ((size,),), {"device": mesh_device}
            )
        shared_query_user.meta["custom"] = {"module_fqn": "layers.1"}
        output.args = ((*output.args[0], shared_query_user),)
        gm.recompile()
        with torch._subclasses.FakeTensorMode() as mode:
            FakeTensorProp(gm, mode=mode).propagate(*inputs)
        expected = gm(*inputs)
        policy_fn = _make_full_memory_policy()
        self.mark_recompute_regions(gm, policy_fn=policy_fn)
        forward_alias = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.alias.default
        )[0]
        self.assertNotIn("flex_shard_action", forward_alias.meta["custom"])
        self.assertNotIn("recompute_region", forward_alias.meta)
        tag_sac_policy(gm, policy_fn=policy_fn)
        selective_activation_remat_pass(gm)
        self.assertEqual(gm(*inputs), expected)
        gathers = list(
            gm.graph.find_nodes(op="call_function", target=torch.ops.aten.cat.default)
        )
        self.assertEqual(len(gathers), 2)
        self.assertEqual(
            [n.meta.get("autograd_backward", False) for n in gathers], [False, True]
        )
        self.assertEqual(
            [n.meta["custom"]["module_fqn"] for n in gathers], ["layers.0", "layers.0"]
        )
        self.assertIsNot(
            gathers[0].meta["val"].untyped_storage(),
            gathers[1].meta["val"].untyped_storage(),
        )
        gm.graph.lint()

    def _unreplayable_bucket_graph(self) -> fx.GraphModule:
        """A bucket graph whose unshard writes into its own input."""
        gm, inputs = self._remat_bucket_graph()
        (param,) = gm.graph.find_nodes(op="placeholder", target="param")
        (copy,) = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten._foreach_copy_.default
        )
        with gm.graph.inserting_after(copy):
            writer = gm.graph.call_function(torch.ops.aten.zero_.default, (param,))
        writer.meta["custom"] = dict(copy.meta["custom"])
        gm.recompile()
        with torch._subclasses.FakeTensorMode() as mode:
            FakeTensorProp(gm, mode=mode).propagate(*inputs)
        return gm

    def test_warns_when_an_unshard_cannot_be_replayed(self) -> None:
        gm = self._unreplayable_bucket_graph()
        with self.assertLogs(self.flex_shard_passes_logger, "WARNING") as logs:
            self.mark_recompute_regions(gm, policy_fn=_make_full_memory_policy())
        self.assertIn("layers.0.weight (it writes into its inputs)", logs.output[0])
        self.assertFalse(
            any("recompute_region" in node.meta for node in gm.graph.nodes)
        )

    def test_raises_or_ignores_an_unreplayable_unshard_on_request(self) -> None:
        policy_fn = _make_full_memory_policy()
        with self.assertRaisesRegex(
            ValueError, r"layers\.0\.weight \(it writes into its inputs"
        ):
            self.mark_recompute_regions(
                self._unreplayable_bucket_graph(),
                policy_fn=policy_fn,
                unreplayable="raise",
            )
        with self.assertNoLogs(self.flex_shard_passes_logger, "WARNING"):
            self.mark_recompute_regions(
                self._unreplayable_bucket_graph(),
                policy_fn=policy_fn,
                unreplayable="ignore",
            )

    def test_reshard_policy_decides_how_an_unreplayable_unshard_is_reported(
        self,
    ) -> None:
        def prepare(reshard):
            return prepare_flex_shard_recompute(
                self._unreplayable_bucket_graph(),
                policy_fn=_make_full_memory_policy(),
                parallelism=ParallelismConfig(fsdp_reshard_after_forward=reshard),
            )

        with self.assertRaisesRegex(ValueError, "cannot replay"):
            prepare("always")
        with self.assertLogs(self.flex_shard_passes_logger, "WARNING"):
            prepare("default")
        with self.assertNoLogs(self.flex_shard_passes_logger, "WARNING"):
            prepare("never")

    def test_marks_without_a_warning_when_the_unshard_can_be_replayed(self) -> None:
        gm, _ = self._remat_bucket_graph()
        with self.assertNoLogs(self.flex_shard_passes_logger, "WARNING"):
            self.mark_recompute_regions(gm, policy_fn=_make_full_memory_policy())
        self.assertTrue(any("recompute_region" in node.meta for node in gm.graph.nodes))

    def test_skips_silently_what_it_is_not_meant_to_replay(self) -> None:
        for name, fqns, policy_fn in (
            (
                "saved_by_policy",
                ("layers.0.weight",),
                lambda node: CheckpointPolicy.MUST_SAVE,
            ),
            ("not_a_block", ("tok_embeddings.weight",), _make_full_memory_policy()),
        ):
            with self.subTest(name):
                gm, _ = self._remat_bucket_graph()
                for node in gm.graph.nodes:
                    if "flex_shard_action" in node.meta.get("custom", {}):
                        node.meta["custom"]["flex_shard_param_fqns"] = fqns
                with self.assertNoLogs(self.flex_shard_passes_logger, "WARNING"):
                    self.mark_recompute_regions(gm, policy_fn=policy_fn)
                self.assertFalse(
                    any("recompute_region" in node.meta for node in gm.graph.nodes)
                )

    def test_memory_policies_preserve_keep_unshard(self) -> None:
        for memory_policy, policy, pp_degree, expected_gathers in (
            (memory_policy, policy, pp_degree, expected_gathers)
            for memory_policy in ("default", "full", "eager")
            for policy, pp_degree, expected_gathers in (
                ("never", 1, 1),
                ("default", 2, 1),
                ("default", 1, 2),
            )
        ):
            with self.subTest(
                memory_policy=memory_policy, policy=policy, pp_degree=pp_degree
            ):
                gm, inputs = self._remat_bucket_graph()
                expected = gm(*inputs)
                config = SimpleNamespace(
                    compile=GraphTrainerCompileConfig(memory_policy=memory_policy),
                    parallelism=SimpleNamespace(
                        fsdp_reshard_after_forward=policy,
                        pipeline_parallel_degree=pp_degree,
                        fsdp_backend=GraphTrainerFlexShardBackend.Config(),
                    ),
                )
                tag_with_memory_policy_pass(gm, config=config)
                self.assertEqual(
                    len(
                        {
                            node.meta["recompute_region"]
                            for node in gm.graph.nodes
                            if "recompute_region" in node.meta
                        }
                    ),
                    1,
                )
                selective_activation_remat_pass(gm)
                self.assertEqual(gm(*inputs), expected, atol=0, rtol=0)
                self.assertEqual(
                    len(
                        gm.graph.find_nodes(
                            op="call_function", target=torch.ops.aten.cat.default
                        )
                    ),
                    expected_gathers,
                )

    def test_a_policy_without_a_function_only_gets_the_saves(self) -> None:
        gm, _ = self._remat_bucket_graph()
        (buffer,) = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.empty_like.default
        )
        saved = FLEX_SHARD_STRATEGY.prepare_memory_policy(
            gm, policy_fn=None, parallelism=ParallelismConfig(), save_unshards=False
        )
        self.assertIn(buffer, saved)
        self.assertFalse(
            any("recompute_region" in node.meta for node in gm.graph.nodes)
        )

    def test_a_region_is_saved_when_any_member_is(self) -> None:
        gm, _ = self._remat_bucket_graph()
        policy_fn = _make_full_memory_policy()
        self.mark_recompute_regions(gm, policy_fn=policy_fn)
        members = [node for node in gm.graph.nodes if "recompute_region" in node.meta]
        tag_sac_policy(gm, policy_fn=policy_fn, force_save_nodes={members[-1]})
        self.assertGreater(len(members), 1)
        self.assertEqual(
            {node.meta["recompute"] for node in members}, {CheckpointPolicy.MUST_SAVE}
        )

    def test_min_cut_keeps_unshard_buffers_saved(self) -> None:
        for policy in ("always", "default", "never"):
            with self.subTest(policy=policy):
                gm, inputs = self._remat_bucket_graph()
                expected = gm(*inputs)
                config = SimpleNamespace(
                    compile=GraphTrainerCompileConfig(memory_policy="min_cut"),
                    parallelism=SimpleNamespace(
                        fsdp_reshard_after_forward=policy,
                        pipeline_parallel_degree=1,
                        fsdp_backend=GraphTrainerFlexShardBackend.Config(),
                    ),
                )
                tag_with_memory_policy_pass(gm, config=config)
                (buffer,) = gm.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.empty_like.default
                )
                saved = [buffer]
                if policy == "never":
                    saved = [
                        node
                        for node in gm.graph.nodes
                        if "flex_shard_action" in node.meta.get("custom", {})
                    ]
                self.assertEqual(
                    {node.meta["recompute"] for node in saved},
                    {CheckpointPolicy.MUST_SAVE},
                )
                selective_activation_remat_pass(gm)
                self.assertEqual(gm(*inputs), expected, atol=0, rtol=0)

    def test_unshard_remat_preserves_mutations_and_explicit_saves(self) -> None:
        for change in (
            "input",
            "output",
            "internal_input",
            "alias",
            "save",
            "owner_save",
            "effect",
        ):
            with self.subTest(change=change):
                gm, inputs = self._remat_bucket_graph()
                nodes = {n.target: n for n in gm.graph.nodes}
                view = nodes[torch.ops.aten.view.default]
                param = nodes["param"]
                if change in ("input", "output", "internal_input"):
                    anchor = (
                        view
                        if change == "internal_input"
                        else nodes[torch.ops.aten.t.default]
                    )
                    target = view if change == "output" else param
                    with gm.graph.inserting_before(anchor):
                        update = gm.graph.call_function(
                            torch.ops.aten.zero_.default, (target,)
                        )
                    if change == "internal_input":
                        update.meta["custom"] = dict(view.meta["custom"])
                elif change == "alias":
                    view.args = (param, (2, 2))
                    inputs = (inputs[0], torch.randn(3, 2), inputs[2])
                elif change == "effect":
                    with gm.graph.inserting_before(view):
                        effect = gm.graph.call_function(
                            torch.ops.torchtitan_graph_trainer_test.ordered_identity.default,
                            (nodes[torch.ops.aten.empty_like.default],),
                        )
                    effect.meta["custom"] = dict(view.meta["custom"])
                gm.recompile()
                with torch._subclasses.FakeTensorMode() as mode:
                    FakeTensorProp(gm, mode=mode).propagate(*inputs)
                full_policy = _make_full_memory_policy(
                    "layers.*::aten.cat.default" if change == "owner_save" else ""
                )
                policy_fn = (
                    lambda node: CheckpointPolicy.MUST_SAVE
                    if change == "save" and node is nodes[torch.ops.aten.cat.default]
                    else full_policy(node)
                )
                self.mark_recompute_regions(gm, policy_fn=policy_fn)
                self.assertFalse(
                    any("recompute_region" in n.meta for n in gm.graph.nodes)
                )

    def _bucket(
        self, graph, source, action, *, fqn="layer.weight", backward=False
    ) -> tuple[fx.Node, fx.Node, fx.Node, fx.Node, fx.Node]:
        first_node = list(graph.nodes)[-1]
        send = graph.call_function(torch.ops.aten.empty_like.default, (source,))
        copy = graph.call_function(torch.ops.aten.copy_.default, (send, source))
        collective = (
            torch.ops._c10d_functional.all_gather_into_tensor.default
            if action == "unshard"
            else torch.ops._c10d_functional.reduce_scatter_tensor.default
        )
        args = (send, 2, "fsdp") if action == "unshard" else (send, "sum", 2, "fsdp")
        launch = graph.call_function(collective, args)
        wait = graph.call_function(
            torch.ops._c10d_functional.wait_tensor.default, (launch,)
        )
        finish = graph.call_function(torch.ops.aten.clone.default, (wait,))
        nodes = list(graph.nodes)
        for node in nodes[nodes.index(first_node) + 1 :]:
            node.meta["custom"] = {
                "flex_shard_action": action,
                "flex_shard_param_fqns": (fqn,),
                "flex_shard_mesh_axis_names": ("fsdp",),
                "flex_shard_phase": (
                    "prepare"
                    if node in (send, copy)
                    else "finish"
                    if node is finish
                    else "execute"
                ),
            }
            node.meta["autograd_backward"] = backward
        return send, copy, launch, wait, finish

    def _bucket_values(self, bucket) -> None:
        send, copy, launch, wait, finish = bucket
        send.meta["val"] = torch.empty(4)
        copy.meta["val"] = send.meta["val"]
        launch.meta["val"] = torch.empty(8)
        wait.meta["val"] = launch.meta["val"]
        finish.meta["val"] = torch.empty(8)

    def test_deduplicates_forward_but_preserves_backward_reductions(self) -> None:
        for mutation in (None, "input", "output", "chunk"):
            with self.subTest(mutation=mutation):
                graph = torch.fx.Graph()
                param = graph.placeholder("param")
                sibling = graph.placeholder("sibling")
                storage = torch.empty(8)
                param.meta["val"], sibling.meta["val"] = storage[:4], storage[4:]
                first = self._bucket(graph, param, "unshard")
                self._bucket_values(first)
                if mutation in ("input", "output"):
                    target = sibling if mutation == "input" else first[-1]
                    alias = graph.call_function(torch.ops.aten.alias.default, (target,))
                    alias.meta["val"] = target.meta["val"]
                    graph.call_function(torch.ops.aten.zero_.default, (alias,))
                second = self._bucket(graph, param, "unshard")
                backward = [
                    self._bucket(graph, param, "reduce_grad", backward=True)
                    for _ in range(2)
                ]
                for bucket in (second, *backward):
                    self._bucket_values(bucket)
                if mutation == "chunk":
                    for index, bucket in enumerate((first, second)):
                        for node in bucket:
                            node.meta["chunk_id"] = index
                graph.output(tuple(bucket[-1] for bucket in (first, second, *backward)))
                gm = torch.fx.GraphModule({}, graph)
                self.deduplicate(gm)
                self.assertEqual(second[2] in graph.nodes, mutation is not None)
                for bucket in (first, *backward):
                    self.assertIn(bucket[2], graph.nodes)
                outputs = list(graph.nodes)[-1].args[0]
                self.assertEqual(outputs[0] is outputs[1], mutation is None)

    def test_moves_buffer_writes_with_launch_and_unpacking_with_wait(self) -> None:
        for action in ("unshard", "reduce_grad"):
            with self.subTest(action=action):
                graph = torch.fx.Graph()
                param = graph.placeholder("param")
                groups = []
                for backward in (False, True):
                    first = self._bucket(graph, param, action, backward=backward)
                    compute = graph.call_function(torch.ops.aten.sin.default, (param,))
                    second = self._bucket(graph, param, action, backward=backward)
                    groups.append((first, compute, second))
                graph.output(
                    tuple(
                        bucket[-1]
                        for first, _, second in groups
                        for bucket in (first, second)
                    )
                )
                gm = torch.fx.GraphModule({}, graph)
                self.schedule(gm)
                positions = {node: index for index, node in enumerate(graph.nodes)}
                for first, compute, second in groups:
                    self.assertLess(positions[second[1]], positions[second[2]])
                    self.assertLess(positions[second[2]], positions[first[3]])
                    if action == "unshard":
                        self.assertLess(positions[first[4]], positions[compute])
                    else:
                        self.assertLess(positions[compute], positions[first[3]])
                        self.assertLess(positions[first[3]], positions[first[4]])
                self.assertLess(positions[groups[0][2][3]], positions[groups[1][0][2]])

    def test_reduce_scatter_wait_moves_with_gradient_cast(self) -> None:
        graph = torch.fx.Graph()
        param = graph.placeholder("param")
        first = self._bucket(graph, param, "reduce_grad", fqn="first.weight")
        cast = graph.call_function(
            torch.ops.aten._to_copy.default,
            (first[-1],),
            {"dtype": torch.float32},
        )
        alias = graph.call_function(torch.ops.aten.alias.default, (cast,))
        view = graph.call_function(torch.ops.aten.view.default, (alias, (8,)))
        for node in (alias, view):
            node.meta["custom"] = {"module_fqn": "loss"}
        cast.meta["custom"] = {
            **first[-1].meta["custom"],
            "flex_shard_phase": "finish",
        }
        compute = graph.call_function(torch.ops.aten.sin.default, (param,))
        second = self._bucket(graph, compute, "reduce_grad", fqn="second.weight")
        graph.output((view, second[-1]))
        gm = torch.fx.GraphModule({}, graph)
        self.schedule(gm)
        positions = {node: index for index, node in enumerate(graph.nodes)}
        self.assertLess(positions[compute], positions[second[2]])
        self.assertLess(positions[second[2]], positions[first[3]])
        self.assertLess(positions[first[-1]], positions[cast])
        self.assertLess(positions[cast], positions[alias])
        self.assertLess(positions[alias], positions[view])
        self.assertEqual(alias.meta["custom"]["module_fqn"], "loss")
        graph.lint()

    def test_dependent_bucket_cannot_cross_previous_wait(self) -> None:
        for action in ("unshard", "reduce_grad"):
            with self.subTest(action=action):
                graph = torch.fx.Graph()
                param = graph.placeholder("param")
                first = self._bucket(graph, param, action, fqn="first.weight")
                second = self._bucket(graph, first[-1], action, fqn="second.weight")
                graph.output(second[-1])
                gm = torch.fx.GraphModule({}, graph)
                before = list(graph.nodes)
                self.schedule(gm)
                self.assertEqual(list(graph.nodes), before)

    def test_scheduling_preserves_reads_and_writes_through_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as rendezvous:
            dist.init_process_group(
                "gloo",
                init_method=f"file://{rendezvous}/rendezvous",
                rank=0,
                world_size=1,
            )
            try:
                for action in ("unshard", "reduce_grad"):
                    for alias_kind in ("view", "storage"):
                        with self.subTest(action=action, alias_kind=alias_kind):
                            graph = torch.fx.Graph()
                            x0 = graph.placeholder("x0")
                            x1 = graph.placeholder("x1")
                            out = graph.placeholder("out")
                            sibling = graph.placeholder("sibling")
                            source = x1 if action == "unshard" else out
                            source.meta["val"] = torch.empty(4)
                            sibling.meta["val"] = source.meta["val"]
                            alias = (
                                graph.call_function(
                                    torch.ops.aten.view.default, (source, [4])
                                )
                                if alias_kind == "view"
                                else sibling
                            )
                            first = self._bucket(graph, x0, action, fqn="first.weight")
                            if action == "unshard":
                                graph.call_function(
                                    torch.ops.aten.add_.Tensor, (alias, 1)
                                )
                                read = first[-1]
                            else:
                                copy = graph.call_function(
                                    torch.ops.aten.copy_.default, (out, first[-1])
                                )
                                copy.meta = dict(first[-1].meta)
                                read = graph.call_function(
                                    torch.ops.aten.clone.default, (alias,)
                                )
                            second = self._bucket(
                                graph, x1, action, fqn="second.weight"
                            )
                            for bucket in (first, second):
                                launch = bucket[2]
                                launch.args = (
                                    (bucket[0], 1, dist.group.WORLD.group_name)
                                    if action == "unshard"
                                    else (
                                        bucket[0],
                                        "sum",
                                        1,
                                        dist.group.WORLD.group_name,
                                    )
                                )
                            graph.output((read, second[-1]))
                            gm = torch.fx.GraphModule({}, graph)

                            def _inputs() -> list[torch.Tensor]:
                                values = [torch.ones(4), torch.zeros(4), torch.zeros(4)]
                                values.append(values[1 if action == "unshard" else 2])
                                return values

                            expected = gm(*_inputs())
                            self.schedule(gm)
                            self.assertEqual(gm(*_inputs()), expected, atol=0, rtol=0)
            finally:
                dist.destroy_process_group()


instantiate_parametrized_tests(TestFlexShardValidation)
instantiate_parametrized_tests(TestFlexShardRecipes)


if __name__ == "__main__":
    run_tests()
