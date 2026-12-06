# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# @lint-ignore-every CITRINE

import unittest
from typing import Literal
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard, OffloadPolicy
from torch.distributed.tensor import distribute_tensor, DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.components.optim.optimizer import DistMuon as ConfigurableDistMuon
from torchtitan.components.optim.utils import (
    get_flat_optim_state_dict,
    init_optim_state,
    load_flat_optim_state_dict,
)
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    dist_muon as dist_muon_module,
    Owned,
)
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _RedistributionBucketPlan,
)
from torchtitan.distributed.flex_shard.dist_muon import (
    _adjust_muon_learning_rate,
    DistMuon,
)
from torchtitan.distributed.parallelism_context import ParallelismContext


def _flat_mesh(mesh: DeviceMesh) -> DeviceMesh:
    """1D mesh with its own group over every rank of ``mesh``, in mesh order.

    Every rank calls this once, so it suits a mesh that spans the whole world.
    """
    ranks = mesh.mesh.flatten().tolist()
    return DeviceMesh.from_group(
        dist.new_group(ranks),
        mesh.device_type,
        mesh=torch.tensor(ranks),
        mesh_dim_names=("_".join(mesh.mesh_dim_names or ()),),
    )


pytestmark = pytest.mark.multi_gpu


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
class TestDistMuon(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @property
    def device_type(self):
        return "cuda"

    @with_comms(eager_init=True)
    def test_capped_transport_uses_isolated_nccl_group(self):
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        mesh = parallelism_context.get_mesh("dp_shard")
        parent_group = mesh.get_group()
        parameter = nn.Parameter(
            distribute_tensor(
                torch.ones(4, 4, device=self.device_type), mesh, (Shard(0),)
            )
        )
        optimizer = ConfigurableDistMuon.Config(
            pattern=".*",
            compute_sharding_by_fqn={
                "matrix": ComputeLayout(
                    {"dp_shard": Owned()}, compute_dtype=torch.bfloat16
                )
            },
            bucket_configs=[BucketConfig(patterns=("matrix",))],
            max_nccl_ctas_for_comms=8,
        ).build(
            params=[{"params": [parameter], "param_names": ["matrix"]}],
            parallelism_context=parallelism_context,
        )
        redistribution_group = optimizer._bucket_plans[0].group.process_group
        redistribution_backend = redistribution_group._get_backend(
            torch.device(self.device_type, self.rank)
        )
        self.assertEqual(
            torch.distributed.get_backend(redistribution_group),
            torch.distributed.Backend.NCCL,
        )
        self.assertEqual(redistribution_backend.options.config.max_ctas, 8)
        self.assertEqual(redistribution_backend.options.config.split_share, 0)

        self.assertIsNot(redistribution_group, parent_group)
        self.assertEqual(
            torch.distributed.get_process_group_ranks(redistribution_group),
            torch.distributed.get_process_group_ranks(parent_group),
        )

        device = torch.device(self.device_type, self.rank)
        input_tensor = torch.arange(
            self.rank * self.world_size,
            (self.rank + 1) * self.world_size,
            device=device,
        )
        output_tensor = torch.empty_like(input_tensor)
        torch.distributed.all_to_all_single(
            output_tensor,
            input_tensor,
            group=redistribution_group,
        )
        expected = torch.tensor(
            [
                source_rank * self.world_size + self.rank
                for source_rank in range(self.world_size)
            ],
            device=device,
        )
        torch.testing.assert_close(output_tensor, expected)

    @parametrize("block_sizes", [(4,), (4, 2)])
    @with_comms(eager_init=True)
    def test_matches_plain_muon_across_flat_checkpoint(
        self, block_sizes: tuple[int, ...]
    ):
        lr = 0.03
        num_repeats = 3
        matrix_row_sizes = block_sizes * num_repeats
        num_rows = sum(matrix_row_sizes)
        # Both cases split a four-row matrix at the storage shard boundary.
        # Variable blocks give compute owners 10 and 8 rows, with the second
        # owner starting at the second position of the repeating pattern.
        weight_decay = 0.2
        mesh = init_device_mesh(
            self.device_type,
            (1, self.world_size),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
        redistribution_group = mesh.get_group("dp_shard")
        device = torch.device(self.device_type, self.rank)

        def make_parameter(value: torch.Tensor) -> torch.nn.Parameter:
            return torch.nn.Parameter(
                distribute_tensor(value.clone(), mesh, (Replicate(), Shard(0)))
            )

        def make_optimizer(
            redistributed: torch.nn.Parameter,
            local_blocks: torch.nn.Parameter,
            ns_steps: int = 2,
        ):
            redistributed_fqn = "layers.0.redistributed"
            local_blocks_fqn = "layers.0.local_blocks"
            return DistMuon(
                [
                    {
                        "params": [redistributed, local_blocks],
                        "param_names": [redistributed_fqn, local_blocks_fqn],
                    }
                ],
                compute_sharding_by_fqn={
                    redistributed_fqn: ComputeLayout(
                        shardings_by_mesh_axis={
                            "dp_shard": Owned(),
                        },
                        compute_dtype=torch.bfloat16,
                    ),
                    local_blocks_fqn: ComputeLayout(
                        shardings_by_mesh_axis={
                            "dp_shard": BlockShard(
                                dim=0,
                                block_sizes=block_sizes,
                            )
                        },
                        compute_dtype=torch.bfloat16,
                    ),
                },
                bucket_configs=[
                    BucketConfig(
                        patterns=("layers.0.*",),
                        name="layers.0",
                    )
                ],
                lr=lr,
                weight_decay=weight_decay,
                momentum=0.8,
                nesterov=True,
                ns_steps=ns_steps,
            )

        redistributed_value = (
            torch.arange(12, device=device).reshape(4, 3).float().div_(10).add_(1)
        )
        local_blocks_value = (
            torch.arange(12, 12 + num_rows * 3, device=device)
            .reshape(num_rows, 3)
            .float()
            .div_(10)
        )
        redistributed = make_parameter(redistributed_value)
        local_blocks = make_parameter(local_blocks_value)
        optimizer = make_optimizer(redistributed, local_blocks)
        self.assertIs(type(optimizer), DistMuon)
        with self.assertRaisesRegex(RuntimeError, "parameter groups are frozen"):
            optimizer.add_param_group({"params": []})

        reference_redistributed = torch.nn.Parameter(redistributed_value.clone())
        reference_local_blocks = tuple(
            torch.nn.Parameter(block.clone())
            for block in local_blocks_value.split(matrix_row_sizes)
        )
        reference_optimizer = torch.optim.Muon(
            [reference_redistributed, *reference_local_blocks],
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.8,
            nesterov=True,
            ns_steps=2,
        )

        def step_and_assert(
            current_optimizer,
            current_redistributed: torch.nn.Parameter,
            current_local_blocks: torch.nn.Parameter,
            redistributed_grad: torch.Tensor,
            local_blocks_grad: torch.Tensor,
        ) -> None:
            (plan,) = current_optimizer._bucket_plans
            self.assertIsInstance(plan, _RedistributionBucketPlan)
            self.assertIs(plan.group.process_group, redistribution_group)
            self.assertIs(
                plan.storage_to_compute_schedule.process_group,
                redistribution_group,
            )
            self.assertIs(
                plan.compute_to_storage_schedule.process_group,
                redistribution_group,
            )
            local_blocks_before = current_local_blocks.to_local().clone()
            reference_local_blocks_before = tuple(
                parameter.detach().clone() for parameter in reference_local_blocks
            )
            current_redistributed.grad = distribute_tensor(
                redistributed_grad.clone(), mesh, (Replicate(), Shard(0))
            )
            current_local_blocks.grad = distribute_tensor(
                local_blocks_grad.clone(), mesh, (Replicate(), Shard(0))
            )
            reference_redistributed.grad = redistributed_grad.clone()
            for parameter, grad in zip(
                reference_local_blocks,
                local_blocks_grad.split(matrix_row_sizes),
                strict=True,
            ):
                parameter.grad = grad.clone()

            current_optimizer.step()
            reference_optimizer.step()

            rank = mesh.get_local_rank("dp_shard")
            expected_redistributed = reference_redistributed.detach().chunk(
                self.world_size, dim=0
            )[rank]
            torch.testing.assert_close(
                current_redistributed.to_local(),
                expected_redistributed,
                rtol=0,
                atol=0,
            )

            expected_local_blocks = torch.cat(
                tuple(parameter.detach() for parameter in reference_local_blocks)
            ).chunk(self.world_size)[rank]
            expected_local_blocks_before = torch.cat(
                reference_local_blocks_before
            ).chunk(self.world_size)[rank]
            decay = 1 - lr * weight_decay
            adjusted_lrs = torch.cat(
                tuple(
                    parameter.new_full(
                        (parameter.shape[0], 1),
                        _adjust_muon_learning_rate(lr, None, parameter.shape),
                    )
                    for parameter in reference_local_blocks
                )
            ).chunk(self.world_size)[rank]
            actual_update = (
                local_blocks_before * decay - current_local_blocks.to_local()
            ) / adjusted_lrs
            expected_update = (
                expected_local_blocks_before * decay - expected_local_blocks
            ) / adjusted_lrs
            # Batched BF16 Newton-Schulz can differ slightly across GEMM schedules.
            torch.testing.assert_close(
                actual_update,
                expected_update,
                rtol=0,
                atol=2e-2,
            )

        first_redistributed_grad = (
            torch.arange(1, 13, device=device).reshape(4, 3).float().div_(17)
        )
        first_local_blocks_grad = (
            torch.arange(13, 13 + num_rows * 3, device=device)
            .reshape(num_rows, 3)
            .float()
            .div_(19)
        )
        step_and_assert(
            optimizer,
            redistributed,
            local_blocks,
            first_redistributed_grad,
            first_local_blocks_grad,
        )

        flat_state_dict = get_flat_optim_state_dict(optimizer)
        resumed_redistributed = make_parameter(redistributed.full_tensor().detach())
        resumed_local_blocks = make_parameter(local_blocks.full_tensor().detach())
        resumed_optimizer = make_optimizer(
            resumed_redistributed,
            resumed_local_blocks,
            ns_steps=3,
        )
        init_optim_state(resumed_optimizer)
        load_flat_optim_state_dict(resumed_optimizer, flat_state_dict)

        second_redistributed_grad = first_redistributed_grad.flip(0).contiguous()
        second_local_blocks_grad = first_local_blocks_grad.flip(0).contiguous()
        step_and_assert(
            resumed_optimizer,
            resumed_redistributed,
            resumed_local_blocks,
            second_redistributed_grad,
            second_local_blocks_grad,
        )

    @with_comms(eager_init=True)
    def test_newton_schulz_graph_replay_matches_eager_bitwise(self):
        mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp_shard",)
        )
        device = torch.device(self.device_type, self.rank)
        # The BlockShard parameter is redistributed (a 4-row block straddles the
        # shard boundary) into strided matrix-batch views; the Owned one is a
        # whole matrix on one rank.
        compute_sharding_by_fqn = {
            "layers.0.blocks": ComputeLayout(
                shardings_by_mesh_axis={
                    "dp_shard": BlockShard(dim=0, block_sizes=(4, 2))
                },
                compute_dtype=torch.bfloat16,
            ),
            "layers.0.owned": ComputeLayout(
                shardings_by_mesh_axis={"dp_shard": Owned()},
                compute_dtype=torch.bfloat16,
            ),
        }
        values = (
            torch.randn(
                18, 8, device=device, generator=torch.Generator(device).manual_seed(0)
            ),
            torch.randn(
                8, 12, device=device, generator=torch.Generator(device).manual_seed(1)
            ),
        )

        def make_optimizer():
            params = [
                torch.nn.Parameter(distribute_tensor(value.clone(), mesh, (Shard(0),)))
                for value in values
            ]
            optimizer = DistMuon(
                [{"params": params, "param_names": list(compute_sharding_by_fqn)}],
                compute_sharding_by_fqn=compute_sharding_by_fqn,
                bucket_configs=[BucketConfig(patterns=("layers.0.*",))],
                lr=0.03,
                adjust_lr_fn="match_rms_adamw",
            )
            return params, optimizer

        eager_params, eager_optimizer = make_optimizer()
        graph_params, graph_optimizer = make_optimizer()
        graphs = graph_optimizer._newton_schulz_graphs

        def step_and_assert(step: int) -> None:
            for params, optimizer, max_numel in (
                (eager_params, eager_optimizer, 0),
                (
                    graph_params,
                    graph_optimizer,
                    dist_muon_module._NS_CUDA_GRAPH_MAX_NUMEL,
                ),
            ):
                for param, value in zip(params, values, strict=True):
                    param.grad = distribute_tensor(
                        value.mul(step + 0.7).sin_(), mesh, (Shard(0),)
                    )
                with mock.patch.object(
                    dist_muon_module, "_NS_CUDA_GRAPH_MAX_NUMEL", max_numel
                ):
                    optimizer.step()
            for eager_param, graph_param in zip(
                eager_params, graph_params, strict=True
            ):
                torch.testing.assert_close(
                    graph_param.to_local(), eager_param.to_local(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    graph_optimizer.state[graph_param]["momentum_buffer"].to_local(),
                    eager_optimizer.state[eager_param]["momentum_buffer"].to_local(),
                    rtol=0,
                    atol=0,
                )

        # Step 0 runs eagerly, step 1 captures, step 2 replays.
        for step in range(3):
            step_and_assert(step)
        self.assertTrue(graphs._graphs)
        graph_optimizer.load_state_dict(graph_optimizer.state_dict())
        self.assertFalse(graphs._graphs)
        for step in range(3, 6):
            step_and_assert(step)
        self.assertTrue(graphs._graphs)


@instantiate_parametrized_tests
@unittest.skipUnless(torch.cuda.device_count() >= 4, "requires four CUDA devices")
class TestDistMuonNativeMatrixBatch(DTensorTestBase):
    @property
    def world_size(self):
        return 4

    @property
    def device_type(self):
        return "cuda"

    @parametrize(
        "storage_placement,compute_sharding",
        [
            subtest((Shard(1), Owned()), name="rows_to_owned"),
            subtest((Shard(1), Shard(0)), name="rows_to_matrix_shards"),
            subtest((Shard(2), Shard(0)), name="columns_to_matrix_shards"),
            subtest((Replicate(), Shard(0)), name="replicated_to_matrix_shards"),
        ],
    )
    @with_comms
    def test_gate_up_matches_independent_matrix_updates(
        self, storage_placement, compute_sharding
    ):
        lr = 0.03
        weight_decay = 0.2
        mesh = init_device_mesh(
            self.device_type,
            (self.world_size,),
            mesh_dim_names=("dp_shard",),
        )
        device = torch.device(self.device_type, self.rank)
        value = torch.arange(70, device=device).reshape(2, 7, 5).float().div_(17)
        storage_placements = (storage_placement,)
        parameter = torch.nn.Parameter(
            distribute_tensor(value.clone(), mesh, storage_placements)
        )
        fqn = "layers.0.feed_forward.w13.weight"
        optimizer = DistMuon(
            [{"params": [parameter], "param_names": [fqn]}],
            compute_sharding_by_fqn={
                fqn: ComputeLayout(
                    shardings_by_mesh_axis={"dp_shard": compute_sharding},
                    compute_dtype=torch.bfloat16,
                )
            },
            bucket_configs=[BucketConfig(patterns=(fqn,))],
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.8,
            nesterov=True,
            ns_steps=2,
            adjust_lr_fn="match_rms_adamw",
        )
        reference_parameters = [torch.nn.Parameter(matrix.clone()) for matrix in value]
        reference_optimizer = torch.optim.Muon(
            reference_parameters,
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.8,
            nesterov=True,
            ns_steps=2,
            adjust_lr_fn="match_rms_adamw",
        )
        adjusted_lr = lr * 0.2 * max(value.shape[-2:]) ** 0.5
        for step in range(3):
            gradient = value.mul(step + 0.7).add_(0.2).sin_()
            gradient[1].mul_(7)
            local_gradient = distribute_tensor(
                gradient.clone(), mesh, storage_placements
            ).to_local()
            optimizer.zero_grad()
            (parameter.to_local() * local_gradient).sum().backward()
            if storage_placement == Shard(2) and self.rank == self.world_size - 1:
                # The padded empty column shard and autograd disagree on strides.
                self.assertEqual(parameter.to_local().numel(), 0)
                self.assertNotEqual(
                    parameter.to_local().stride(), parameter.grad.to_local().stride()
                )
            before = parameter.to_local().clone()
            reference_before = torch.stack(
                [reference.detach().clone() for reference in reference_parameters]
            )
            for reference, reference_grad in zip(
                reference_parameters, gradient, strict=True
            ):
                reference.grad = reference_grad.clone()

            with mock.patch.object(
                optimizer, "_compute_update", wraps=optimizer._compute_update
            ) as compute_update:
                optimizer.step()
            if compute_sharding == Shard(0):
                self.assertEqual(compute_update.call_count, int(self.rank < 2))
                if self.rank < 2:
                    self.assertEqual(compute_update.call_args.args[1].shape, (1, 7, 5))
            reference_optimizer.step()

            expected = torch.stack(
                [reference.detach() for reference in reference_parameters]
            )
            actual_update = (
                before * (1 - lr * weight_decay) - parameter.to_local()
            ) / adjusted_lr
            expected_update = (
                reference_before * (1 - lr * weight_decay) - expected
            ) / adjusted_lr
            expected_local_update = distribute_tensor(
                expected_update, mesh, storage_placements
            ).to_local()
            # Batched BF16 Newton-Schulz can differ across GEMM schedules.
            torch.testing.assert_close(
                actual_update,
                expected_local_update,
                rtol=0,
                atol=2e-2,
            )
            self.assertEqual(parameter.placements, storage_placements)


@unittest.skipUnless(torch.cuda.device_count() >= 4, "requires four CUDA devices")
class TestDistMuonInitialExpertStorageContract(DTensorTestBase):
    @property
    def world_size(self):
        return 4

    @property
    def device_type(self):
        return "cuda"

    @with_comms
    def test_preserves_ep_shard_during_edp_shard_redistribution(self):
        lr = 0.03
        weight_decay = 0.2
        mesh = init_device_mesh(
            self.device_type,
            (2, 2),
            mesh_dim_names=("edp_shard", "ep"),
        )
        num_experts = 3
        self.assertLess(
            num_experts,
            mesh["edp_shard"].size() * mesh["ep"].size(),
        )
        device = torch.device(self.device_type, self.rank)
        value = (
            torch.arange(num_experts * 2 * 5 * 3, device=device)
            .reshape(num_experts, 2, 5, 3)
            .float()
            .div_(13)
        )
        storage_placements = (Shard(2), Shard(0))
        parameter = torch.nn.Parameter(
            distribute_tensor(value.clone(), mesh, storage_placements)
        )
        fqn = "layers.0.routed_experts.w13.weight"

        def make_optimizer(param, shard_order_by_tensor_dim):
            return DistMuon(
                [{"params": [param], "param_names": [fqn]}],
                lr=lr,
                weight_decay=weight_decay,
                momentum=0.0,
                nesterov=False,
                ns_steps=2,
                compute_sharding_by_fqn={
                    fqn: ComputeLayout(
                        shardings_by_mesh_axis={
                            "edp_shard": Shard(0),
                            "ep": Shard(0),
                        },
                        shard_order_by_tensor_dim=shard_order_by_tensor_dim,
                        compute_dtype=torch.bfloat16,
                    )
                },
                bucket_configs=[BucketConfig(patterns=(fqn,))],
            )

        expected_shard_order = {0: ("ep", "edp_shard")}
        # The storage-mesh order shards over edp_shard first, which loses the exact
        # EP-axis ownership that the redistribution has to preserve.
        for default_order in ({}, {0: ("edp_shard", "ep")}):
            with self.assertRaisesRegex(
                ValueError,
                r"must declare shard_order_by_tensor_dim=\{0: \('ep', 'edp_shard'\)\}",
            ):
                make_optimizer(parameter, default_order)

        optimizer = make_optimizer(parameter, expected_shard_order)
        grad = (
            torch.arange(value.numel(), device=device)
            .reshape_as(value)
            .float()
            .mul_(0.37)
            .add_(0.2)
            .sin_()
        )
        parameter.grad = distribute_tensor(grad.clone(), mesh, storage_placements)

        mesh_coordinate = mesh.get_coordinate()
        assert mesh_coordinate is not None
        edp_shard_coordinate, ep_coordinate = mesh_coordinate
        ep_num_experts, ep_offset = Shard.local_shard_size_and_offset(
            num_experts,
            mesh["ep"].size(),
            ep_coordinate,
        )
        edp_shard_num_experts, edp_shard_offset = Shard.local_shard_size_and_offset(
            ep_num_experts,
            mesh["edp_shard"].size(),
            edp_shard_coordinate,
        )
        compute_offset = ep_offset + edp_shard_offset
        expected_compute = (
            grad.narrow(0, compute_offset, edp_shard_num_experts)
            .contiguous()
            .to(torch.bfloat16)
        )
        expected_direction = grad.to(torch.bfloat16).mul_(0.5).add_(0.25).float()
        expected_parameter = value.clone().mul_(1 - lr * weight_decay)
        expected_parameter.add_(
            expected_direction,
            alpha=-_adjust_muon_learning_rate(lr, None, value.shape[1:]),
        )
        captured_compute = None

        def capture_compute(_compute_layout, compute):
            nonlocal captured_compute
            captured_compute = compute.clone()
            compute.mul_(0.5).add_(0.25)

        with mock.patch.object(
            optimizer,
            "_compute_update",
            side_effect=capture_compute,
        ):
            optimizer.step()

        if expected_compute.numel():
            self.assertIsNotNone(captured_compute)
            torch.testing.assert_close(
                captured_compute,
                expected_compute,
                rtol=0,
                atol=0,
            )
        else:
            self.assertIsNone(captured_compute)

        torch.testing.assert_close(
            parameter.full_tensor(),
            expected_parameter,
            rtol=0,
            atol=0,
        )
        self.assertEqual(parameter.placements, storage_placements)

        compute_ready_local = value.narrow(
            0,
            compute_offset,
            edp_shard_num_experts,
        ).contiguous()
        # The compute-ready storage already carries the declared shard order.
        compute_ready_parameter = torch.nn.Parameter(
            DTensor.from_local(
                compute_ready_local,
                mesh,
                (_StridedShard(0, split_factor=mesh["ep"].size()), Shard(0)),
                shape=value.shape,
                stride=value.stride(),
                run_check=False,
            )
        )
        compute_ready_optimizer = make_optimizer(
            compute_ready_parameter,
            expected_shard_order,
        )
        compute_ready_layout = compute_ready_optimizer._parameter_compute_layouts[0]
        self.assertTrue(compute_ready_layout.storage_is_compute_ready)


class _CpuOffloadModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            layer
            for _ in range(4)
            for layer in (nn.Linear(16, 8, bias=False), nn.Linear(8, 16, bias=False))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
class TestDistMuonCpuOffload(DTensorTestBase):
    """FSDP2 CPU offload with Newton-Schulz staged onto the accelerator."""

    @property
    def world_size(self):
        return 2

    @property
    def device_type(self):
        return "cuda"

    @with_comms(backend="cpu:gloo,cuda:nccl")
    def test_accelerator_ns_device_matches_gpu_resident_run(self):
        mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp_shard",)
        )
        compute_sharding_by_fqn = {
            f"layers.{index}.weight": ComputeLayout(
                shardings_by_mesh_axis={
                    "dp_shard": (
                        BlockShard(dim=0, block_sizes=(4,))
                        if index in (5, 6)
                        else Owned()
                    )
                },
                compute_dtype=torch.bfloat16,
            )
            for index in range(8)
        }
        inputs = torch.randn(
            4, 16, generator=torch.Generator().manual_seed(self.rank)
        ).to(self.device_type)

        def run(*, offload: bool, ns_device: Literal["accelerator"] | None):
            torch.manual_seed(0)
            model = _CpuOffloadModel()
            policy = CPUOffloadPolicy() if offload else OffloadPolicy()
            for module in (*model.layers, model):
                fully_shard(module, mesh=mesh, offload_policy=policy)
            names, params = zip(*model.named_parameters())
            optimizer = DistMuon(
                [{"params": list(params), "param_names": list(names)}],
                compute_sharding_by_fqn=compute_sharding_by_fqn,
                # Five owned matrices and one compute-ready matrix exercise
                # staging-slot reuse in a mixed bucket, followed by a local-only
                # bucket and another redistribution.
                bucket_configs=[
                    BucketConfig(
                        patterns=tuple(f"layers.{index}.weight" for index in range(6))
                    ),
                    BucketConfig(patterns=("layers.6.weight",)),
                    BucketConfig(patterns=("layers.7.weight",)),
                ],
                lr=0.03,
                weight_decay=0.2,
                momentum=0.8,
                ns_steps=2,
                ns_device=ns_device,
            )
            ns_devices: list[torch.device] = []
            step_stream = torch.cuda.Stream()
            original = dist_muon_module._compute_muon_direction

            def record_device(prepared, **kwargs):
                ns_devices.append(prepared.device)
                self.assertEqual(torch.cuda.current_stream(), step_stream)
                return original(prepared, **kwargs)

            with mock.patch.object(
                dist_muon_module, "_compute_muon_direction", record_device
            ):
                for step in range(3):
                    if step == 1:
                        optimizer.load_state_dict(optimizer.state_dict())
                    model(inputs).square().sum().backward()
                    caller = torch.cuda.current_stream()
                    step_stream.wait_stream(caller)
                    with torch.cuda.stream(step_stream):
                        optimizer.step()
                    caller.wait_stream(step_stream)
                    optimizer.zero_grad()
            return params, optimizer, ns_devices

        gpu_params, gpu_optimizer, gpu_ns_devices = run(offload=False, ns_device=None)
        host_params, host_optimizer, host_ns_devices = run(
            offload=True, ns_device="accelerator"
        )

        rank_device = torch.device(self.device_type, self.rank)
        self.assertTrue(host_ns_devices)
        self.assertTrue(all(d == rank_device for d in host_ns_devices))
        self.assertEqual(host_ns_devices, gpu_ns_devices)
        # Parameters and momentum stay on the host.
        for param in host_params:
            self.assertEqual(param.to_local().device.type, "cpu")
        for state in host_optimizer.state.values():
            self.assertEqual(state["momentum_buffer"].to_local().device.type, "cpu")
        # Both runs use the same GPU kernels, so the offloaded update matches
        # the GPU-resident one exactly. These matrices are too small for host
        # Newton-Schulz to differ, so the device check above is what pins it.
        for host_param, gpu_param in zip(host_params, gpu_params, strict=True):
            torch.testing.assert_close(
                host_param.to_local(), gpu_param.to_local().cpu(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                host_optimizer.state[host_param]["momentum_buffer"].to_local(),
                gpu_optimizer.state[gpu_param]["momentum_buffer"].to_local().cpu(),
                rtol=0,
                atol=0,
            )


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
class TestDistMuonTensorParallelCudaGraph(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @property
    def device_type(self):
        return "cuda"

    @with_comms
    def test_tp_storage_matches_unsharded_update_in_cuda_graph(self):
        """Check whole matrices, head blocks, and expert matrices exactly once."""
        torch.manual_seed(42)
        mesh = init_device_mesh(
            self.device_type,
            (1, 2),
            mesh_dim_names=("dp_shard", "tp"),
        )
        device = torch.device(self.device_type, self.rank)
        lr = 0.03
        weight_decay = 0.2
        matrix_rows = 2

        values = {
            "layers.0.per_head": (
                torch.arange(36, device=device).reshape(12, 3).float().div_(13)
            ),
            "layers.0.whole": (
                torch.arange(16, device=device).reshape(4, 4).float().div_(11)
            ),
            "layers.0.experts": (
                torch.arange(24, device=device).reshape(4, 3, 2).float().div_(7)
            ),
        }
        placements = {
            "layers.0.per_head": (
                _StridedShard(0, split_factor=mesh["tp"].size()),
                Shard(0),
            ),
            "layers.0.whole": (Shard(0), Shard(1)),
            "layers.0.experts": (Shard(0), Shard(1)),
        }
        parameters = {
            fqn: torch.nn.Parameter(
                distribute_tensor(value.clone(), mesh, placements[fqn])
            )
            for fqn, value in values.items()
        }
        gradients = {
            fqn: value.clone().mul_(0.37).add_(0.2).sin_()
            for fqn, value in values.items()
        }
        for fqn, parameter in parameters.items():
            parameter.grad = distribute_tensor(
                gradients[fqn].clone(),
                mesh,
                placements[fqn],
            )

        transport_mesh = _flat_mesh(mesh)
        optimizer = DistMuon(
            [
                {
                    "params": list(parameters.values()),
                    "param_names": list(parameters),
                }
            ],
            compute_sharding_by_fqn={
                "layers.0.per_head": ComputeLayout(
                    shardings_by_mesh_axis={
                        "dp_shard": BlockShard(0, (matrix_rows,)),
                        "tp": BlockShard(0, (matrix_rows,)),
                    },
                    compute_dtype=torch.bfloat16,
                ),
                "layers.0.whole": ComputeLayout(
                    shardings_by_mesh_axis={
                        "dp_shard": Owned(),
                        "tp": Owned(),
                    },
                    compute_dtype=torch.bfloat16,
                ),
                "layers.0.experts": ComputeLayout(
                    shardings_by_mesh_axis={"dp_shard": Shard(0), "tp": Shard(0)},
                    compute_dtype=torch.bfloat16,
                ),
            },
            bucket_configs=[
                BucketConfig(patterns=("layers.0.per_head", "layers.0.whole")),
                BucketConfig(patterns=("layers.0.experts",)),
            ],
            transport_meshes=(transport_mesh,),
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.0,
            nesterov=False,
            ns_steps=2,
        )
        transport_group = transport_mesh.get_group()
        plan = optimizer._bucket_plans[0]
        self.assertIs(plan.group.process_group, transport_group)
        self.assertIs(plan.storage_to_compute_schedule.process_group, transport_group)
        self.assertIs(plan.compute_to_storage_schedule.process_group, transport_group)

        captured_compute_by_fqn: dict[str, torch.Tensor] = {}

        def matrix_dependent_direction(tensor, matrix_shape):
            matrices = tensor.reshape(-1, *matrix_shape)
            return matrices.cumsum(dim=-2).cumsum(dim=-1).reshape_as(tensor)

        def make_direction(compute_layout, compute):
            matrix_shape = (
                (matrix_rows, compute_layout.param.shape[-1])
                if type(compute_layout.compute_sharding) is BlockShard
                else tuple(compute_layout.param.shape[-2:])
            )
            # Match the NS conversion even when the local scratch is FP32.
            prepared = compute.to(torch.bfloat16)
            captured_compute_by_fqn[compute_layout.fqn] = prepared.detach().clone()
            compute.copy_(matrix_dependent_direction(prepared, matrix_shape))

        with mock.patch.object(
            optimizer,
            "_compute_update",
            side_effect=make_direction,
        ):
            optimizer.step()
            for fqn, parameter in parameters.items():
                original = distribute_tensor(values[fqn].clone(), mesh, placements[fqn])
                with torch.no_grad():
                    parameter.to_local().copy_(original.to_local())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                optimizer.step()
            graph.replay()

        compute_shapes = {
            "layers.0.per_head": (matrix_rows, values["layers.0.per_head"].shape[1]),
            "layers.0.whole": values["layers.0.whole"].shape,
            "layers.0.experts": values["layers.0.experts"].shape[1:],
        }
        for fqn, matrix_shape in compute_shapes.items():
            expected_matrices = (
                gradients[fqn].to(torch.bfloat16).reshape(-1, *matrix_shape)
            )
            matrix_match_counts = torch.zeros(
                expected_matrices.shape[0],
                dtype=torch.int64,
                device=device,
            )
            captured_compute = captured_compute_by_fqn.get(fqn)
            if captured_compute is not None and captured_compute.numel():
                captured_matrices = captured_compute.reshape(-1, *matrix_shape)
                matches = (
                    captured_matrices.flatten(1)[:, None]
                    == expected_matrices.flatten(1)[None]
                ).all(dim=-1)
                self.assertTrue(matches.any(dim=1).all())
                matrix_match_counts.add_(matches.sum(dim=0))
            dist.all_reduce(matrix_match_counts)
            torch.testing.assert_close(
                matrix_match_counts,
                torch.ones_like(matrix_match_counts),
            )

        for fqn, parameter in parameters.items():
            expected = values[fqn].mul(1 - lr * weight_decay)
            expected_direction = matrix_dependent_direction(
                gradients[fqn].to(torch.bfloat16), compute_shapes[fqn]
            ).to(values[fqn].dtype)
            expected.add_(
                expected_direction,
                alpha=-_adjust_muon_learning_rate(lr, None, compute_shapes[fqn]),
            )
            torch.testing.assert_close(
                parameter.full_tensor(),
                expected,
                rtol=0,
                atol=0,
            )


@unittest.skipUnless(torch.cuda.device_count() >= 4, "requires four CUDA devices")
class TestDistMuonMatchesUnshardedMuon(DTensorTestBase):
    @property
    def world_size(self):
        return 4

    @property
    def device_type(self):
        return "cuda"

    @parametrize(
        "mesh_shape",
        [
            subtest((4, 1), name="dp_only"),
            subtest((1, 4), name="tp_only"),
            subtest((2, 2), name="dp_tp"),
        ],
    )
    @with_comms
    def test_mixed_bucket_matches_unsharded_muon(self, mesh_shape: tuple[int, int]):
        """Each DP/TP storage layout matches unsharded ``torch.optim.Muon``.

        The first bucket mixes whole matrices and head blocks of two sizes.
        ``a_replicated`` is TP-replicated: each region is received from one
        holder but returned to every TP holder. It sorts first in the bucket, so
        returned fragments written in place would overwrite the later
        parameters' unread input; the shared bucket must match per-parameter
        buckets exactly. Experts keep their DP ownership and use their own
        bucket.
        """
        torch.manual_seed(42)
        block_rows = (8, 4)
        shapes = {
            "a_replicated": (8, 16),
            "b_whole": (16, 32),
            "c_heads": (24, 16),
            "d_experts": (4, 8, 4),
        }
        values = {
            fqn: torch.randn(shape, device="cuda") for fqn, shape in shapes.items()
        }
        gradients = [
            {fqn: torch.randn(shape, device="cuda") for fqn, shape in shapes.items()}
            for _ in range(2)
        ]
        hyperparameters = {
            "lr": 0.02,
            "weight_decay": 0.1,
            "momentum": 0.95,
            "nesterov": True,
            "adjust_lr_fn": "match_rms_adamw",
        }
        owned = ComputeLayout(
            shardings_by_mesh_axis={"dp_shard": Owned(), "tp": Owned()},
            compute_dtype=torch.bfloat16,
        )
        compute_sharding_by_fqn = {
            "a_replicated": owned,
            "b_whole": owned,
            "c_heads": ComputeLayout(
                shardings_by_mesh_axis={
                    "dp_shard": BlockShard(0, block_rows),
                    "tp": BlockShard(0, block_rows),
                },
                compute_dtype=torch.bfloat16,
            ),
            "d_experts": ComputeLayout(
                shardings_by_mesh_axis={"dp_shard": Shard(0), "tp": Shard(0)},
                compute_dtype=torch.bfloat16,
            ),
        }

        mesh = init_device_mesh("cuda", mesh_shape, mesh_dim_names=("dp_shard", "tp"))
        tp_degree = mesh_shape[1]
        # TP shards head rows first and FSDP shards within each TP shard, as
        # when both shard the same dimension.
        head_placements = (
            (Shard(0), Replicate())
            if tp_degree == 1
            else (_StridedShard(0, split_factor=tp_degree), Shard(0))
        )
        placements = {
            "a_replicated": (Shard(0), Replicate()),
            "b_whole": (Shard(0), Shard(1)),
            "c_heads": head_placements,
            "d_experts": (Shard(0), Shard(1)),
        }

        def make_parameters():
            return {
                fqn: nn.Parameter(
                    distribute_tensor(value.clone(), mesh, placements[fqn])
                )
                for fqn, value in values.items()
            }

        parameters = make_parameters()
        # One bucket per parameter keeps every compute input unshared, so it is
        # the exact, GEMM-schedule-independent reference for the shared bucket.
        separate_parameters = make_parameters()
        transport_mesh = _flat_mesh(mesh)
        dense_patterns = ("a_replicated", "b_whole", "c_heads")

        def build(transport_meshes, parameters=parameters, separate=False):
            dense_buckets = (
                [BucketConfig(patterns=(fqn,)) for fqn in dense_patterns]
                if separate
                else [BucketConfig(patterns=dense_patterns)]
            )
            return DistMuon(
                [
                    {
                        "params": list(parameters.values()),
                        "param_names": list(parameters),
                    }
                ],
                compute_sharding_by_fqn=compute_sharding_by_fqn,
                bucket_configs=[*dense_buckets, BucketConfig(patterns=("d_experts",))],
                transport_meshes=transport_meshes,
                **hyperparameters,
            )

        # FlexShard only consumes caller-created groups: neither the
        # missing-mesh error nor construction may create one.
        caller_owns_groups = AssertionError("caller owns groups")
        with (
            mock.patch.object(DeviceMesh, "_flatten", side_effect=caller_owns_groups),
            mock.patch.object(dist, "new_group", side_effect=caller_owns_groups),
            mock.patch.object(dist, "split_group", side_effect=caller_owns_groups),
        ):
            if min(mesh_shape) > 1:
                with self.assertRaisesRegex(ValueError, "needs a transport mesh"):
                    build(())
            optimizer = build((transport_mesh,))
            separate_optimizer = build(
                (transport_mesh,), parameters=separate_parameters, separate=True
            )

        def split(fqn, tensor):
            if fqn == "c_heads":
                return tensor.split(block_rows * 2)
            if fqn == "d_experts":
                return tensor.unbind()
            return (tensor,)

        references = {
            fqn: [nn.Parameter(matrix.clone()) for matrix in split(fqn, value)]
            for fqn, value in values.items()
        }
        reference_optimizer = torch.optim.Muon(
            [reference for group in references.values() for reference in group],
            **hyperparameters,
        )
        for step_gradients in gradients:
            for fqn in values:
                for parameter in (parameters[fqn], separate_parameters[fqn]):
                    parameter.grad = distribute_tensor(
                        step_gradients[fqn].clone(), mesh, placements[fqn]
                    )
                for reference, gradient in zip(
                    references[fqn], split(fqn, step_gradients[fqn]), strict=True
                ):
                    reference.grad = gradient.clone()
            optimizer.step()
            separate_optimizer.step()
            reference_optimizer.step()

        for fqn, parameter in parameters.items():
            torch.testing.assert_close(
                parameter.full_tensor(),
                separate_parameters[fqn].full_tensor(),
                rtol=0,
                atol=0,
                msg=f"{fqn} differs between shared and per-parameter buckets",
            )
            expected = [reference.detach() for reference in references[fqn]]
            # Head blocks and experts run batched BF16 Newton-Schulz, which can
            # differ from per-matrix calls across GEMM schedules: allow 2e-2 of
            # the lr-normalized update per step, as the tests above do.
            batched = fqn in ("c_heads", "d_experts")
            torch.testing.assert_close(
                parameter.full_tensor(),
                torch.stack(expected) if fqn == "d_experts" else torch.cat(expected),
                rtol=0,
                atol=len(gradients) * 2e-2 * hyperparameters["lr"] if batched else 0,
                msg=fqn,
            )


instantiate_parametrized_tests(TestDistMuon)
instantiate_parametrized_tests(TestDistMuonMatchesUnshardedMuon)


if __name__ == "__main__":
    unittest.main()
