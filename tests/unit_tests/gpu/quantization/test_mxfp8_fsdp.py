# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.elastic.utils.distributed import get_free_port
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Shard


pytest.importorskip("torchao")
pytest.importorskip("torchao.prototype.moe_training.kernels.mxfp8")

import torchtitan.quantization.mxfp8.tensor as mxfp8_tensor  # noqa: E402
from torchtitan.distributed.accelerator_graph import (  # noqa: E402
    accelerator_graph_teardown,
    AcceleratorGraphWrapper,
)
from torchtitan.distributed.fsdp import linear_param_shard_placements  # noqa: E402
from torchtitan.experiments.graph_trainer.simple_fsdp import (  # noqa: E402
    data_parallel,
    disable_active_parametrization,
    MixedPrecisionPolicy as SimpleFSDPMixedPrecisionPolicy,
)
from torchtitan.quantization._fsdp_tensor import _UnshardedFSDPTensor  # noqa: E402
from torchtitan.quantization.mxfp8.linear import MXFP8Linear  # noqa: E402
from torchtitan.quantization.mxfp8.tensor import (  # noqa: E402
    _LinearShardedTensorWithMXFP8Compute,
)


# Every test here spawns a two-rank process group, so the whole module belongs
# to the multi_gpu lane. Without the marker the tests land in the single-GPU
# lane instead, where the device-count guard skips all of them.
pytestmark = [
    pytest.mark.multi_gpu,
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs"),
    pytest.mark.skipif(
        torch.cuda.is_available() and torch.cuda.get_device_capability() < (10, 0),
        reason="MXFP8 requires SM100 or later",
    ),
]


def _get_weight_param(linear):
    # TODO: Replace private FSDPParam state/_unsharded_inner_tensors inspection
    # once FSDP2 exposes public per-parameter unsharded buffer introspection
    # (https://github.com/pytorch/pytorch/issues/120003).
    state = fully_shard.state(linear)
    param_group = state._fsdp_param_group
    assert param_group is not None
    return next(
        param
        for param in param_group.fsdp_params
        if param._module_info.param_name == "weight"
    )


class _SaveTensorsForBackward(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, x: torch.Tensor, *tensors: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(*tensors)
        return x.clone()

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad_output: torch.Tensor):
        _ = ctx.saved_tensors
        return (grad_output, *(None for _ in ctx.saved_tensors))


def _run_reshard_after_forward(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    """Test RAF=true release and refill of FSDP-managed MXFP8 operands.

    Forward and backward use separate unshards. Each reshard must release both
    the temporary BF16 all-gather output and the MXFP8 operand storage, while a
    later unshard must refill the same stable inner tensor objects.
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp_shard",))
        linear = (
            MXFP8Linear.Config(
                in_features=128,
                out_features=128,
                bias=False,
            )
            .build()
            .cuda()
            .bfloat16()
        )
        linear.compile()
        fully_shard(
            linear,
            mesh=mesh,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            ),
            reshard_after_forward=True,
        )
        assert isinstance(
            linear.weight.to_local(), _LinearShardedTensorWithMXFP8Compute
        )

        input_MK = torch.randn(
            64,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        output_MN = linear(input_MK)
        weight_param = _get_weight_param(linear)
        inner_tensor_ids = tuple(map(id, weight_param._unsharded_inner_tensors))
        assert isinstance(
            linear.weight.to_local(), _LinearShardedTensorWithMXFP8Compute
        )
        assert all(
            tensor.untyped_storage().size() == 0
            for tensor in weight_param.all_gather_outputs
        )
        assert all(
            tensor.untyped_storage().size() == 0
            for tensor in weight_param._unsharded_inner_tensors
        )

        output_MN.sum().backward()
        assert isinstance(
            linear.weight.to_local(), _LinearShardedTensorWithMXFP8Compute
        )
        assert tuple(map(id, weight_param._unsharded_inner_tensors)) == inner_tensor_ids
        assert all(
            tensor.untyped_storage().size() == 0
            for tensor in weight_param.all_gather_outputs
        )
        assert all(
            tensor.untyped_storage().size() == 0
            for tensor in weight_param._unsharded_inner_tensors
        )

        # Saving the managed gather and scale tensors for backward verifies via
        # public autograd unpacking that FSDP refill preserves version counters.
        probed_input = _SaveTensorsForBackward.apply(
            input_MK.detach().requires_grad_(True),
            *weight_param.all_gather_outputs,
            *weight_param._unsharded_inner_tensors,
        )
        linear(probed_input).sum().backward()
    finally:
        dist.destroy_process_group()


def _run_pp_cache_lifecycle(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    """Test RAF=false cache reuse across pipeline-parallel microbatches.

    The first unshard quantizes the weight once. Multiple forwards and
    backwards reuse those MXFP8 operands until the last backward requests
    a reshard. The next generation must quantize again while reusing the same
    unsharded inner tensor objects.
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    original_quantize_weight = mxfp8_tensor._quantize_mxfp8_weight
    num_quantize_calls = 0

    def counted_quantize_weight(weight_NK: torch.Tensor):
        nonlocal num_quantize_calls
        num_quantize_calls += 1
        return original_quantize_weight(weight_NK)

    mxfp8_tensor._quantize_mxfp8_weight = counted_quantize_weight
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp_shard",))
        linear = (
            MXFP8Linear.Config(
                in_features=128,
                out_features=128,
                bias=False,
            )
            .build()
            .cuda()
            .bfloat16()
        )
        fully_shard(
            linear,
            mesh=mesh,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            ),
            reshard_after_forward=False,
        )
        linear.set_is_last_backward(False)
        linear.set_reshard_after_backward(False)
        linear.set_requires_gradient_sync(False)

        inputs = [
            torch.randn(
                64,
                128,
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            for _ in range(2)
        ]
        outputs = [linear(input_MK) for input_MK in inputs]
        assert num_quantize_calls == 1, num_quantize_calls
        weight_param = _get_weight_param(linear)
        assert isinstance(linear.weight, _UnshardedFSDPTensor)
        operands = linear.weight.operands
        assert operands is not None
        # 128x128 on 2 ranks has 32-aligned (64, 128) shards, so FSDP2 gathers
        # FP8 qdata + scales, manages both swizzled scale storages, and aliases
        # qdata zero-copy from all_gather_outputs[0] without tracking it twice.
        assert [tensor.dtype for tensor in weight_param.all_gather_outputs] == [
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
        ]
        managed_storages = {
            tensor.untyped_storage() for tensor in weight_param._unsharded_inner_tensors
        }
        assert (
            operands.weight_scale_fprop_swizzled.untyped_storage() in managed_storages
        )
        assert (
            operands.weight_scale_dgrad_swizzled.untyped_storage() in managed_storages
        )
        assert operands.weight_qdata_dgrad_NK.untyped_storage() not in managed_storages
        assert (
            operands.weight_qdata_dgrad_NK.untyped_storage()
            == weight_param.all_gather_outputs[0].untyped_storage()
        )
        assert (
            operands.weight_qdata_dgrad_NK.data_ptr()
            == operands.weight_qdata_fprop_KN.data_ptr()
        )
        assert (
            operands.weight_qdata_dgrad_NK.data_ptr()
            == weight_param.all_gather_outputs[0].data_ptr()
        )
        inner_tensor_ids = tuple(map(id, weight_param._unsharded_inner_tensors))
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param.all_gather_outputs
        )
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param._unsharded_inner_tensors
        )

        outputs[0].sum().backward()
        assert num_quantize_calls == 1, num_quantize_calls
        assert isinstance(linear.weight, _UnshardedFSDPTensor)
        assert linear.weight.operands is not None
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param.all_gather_outputs
        )
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param._unsharded_inner_tensors
        )

        linear.set_is_last_backward(True)
        linear.set_reshard_after_backward(True)
        linear.set_requires_gradient_sync(True)
        outputs[1].sum().backward()
        assert num_quantize_calls == 1
        assert isinstance(
            linear.weight.to_local(), _LinearShardedTensorWithMXFP8Compute
        )
        assert all(
            tensor.untyped_storage().size() == 0
            for tensor in weight_param.all_gather_outputs
        )
        assert all(
            tensor.untyped_storage().size() == 0
            for tensor in weight_param._unsharded_inner_tensors
        )

        output_MN = linear(inputs[0].detach())
        assert num_quantize_calls == 2
        assert isinstance(linear.weight, _UnshardedFSDPTensor)
        assert linear.weight.operands is not None
        assert tuple(map(id, weight_param._unsharded_inner_tensors)) == inner_tensor_ids
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param.all_gather_outputs
        )
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param._unsharded_inner_tensors
        )
        output_MN.sum().backward()
    finally:
        mxfp8_tensor._quantize_mxfp8_weight = original_quantize_weight
        dist.destroy_process_group()


def _run_accelerator_graph_cache_lifecycle(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    """Test that the RAF=false MXFP8 cache is safe for CUDA graph replay.

    Warmup, capture, and replay must not re-quantize the weight or change the
    cached operand addresses. An explicit reshard after graph teardown must
    release the FSDP-managed operand storage.
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    original_quantize_weight = mxfp8_tensor._quantize_mxfp8_weight
    num_quantize_calls = 0

    def counted_quantize_weight(weight_NK: torch.Tensor):
        nonlocal num_quantize_calls
        num_quantize_calls += 1
        return original_quantize_weight(weight_NK)

    mxfp8_tensor._quantize_mxfp8_weight = counted_quantize_weight
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp_shard",))
        linear = (
            MXFP8Linear.Config(
                in_features=128,
                out_features=128,
                bias=False,
            )
            .build()
            .cuda()
            .bfloat16()
        )
        fully_shard(
            linear,
            mesh=mesh,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            ),
            reshard_after_forward=False,
        )
        linear.set_is_last_backward(False)
        linear.set_reshard_after_backward(False)
        linear.set_requires_gradient_sync(False)

        def forward_backward(
            input_MK: torch.Tensor,
        ) -> torch.Tensor:
            output_MN = linear(input_MK)
            output_MN.sum().backward()
            return output_MN

        input_MK = torch.randn(
            64,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )

        # Establish the FSDP unsharded generation and its prepared weights on
        # the current stream before CUDA-graph warmup moves to its side stream.
        forward_backward(input_MK)
        torch.cuda.synchronize()
        assert num_quantize_calls == 1
        weight_param = _get_weight_param(linear)

        def _operand_addresses():
            current = _get_weight_param(linear)
            return (
                current.all_gather_outputs[0].data_ptr(),
                *(tensor.data_ptr() for tensor in current._unsharded_inner_tensors),
            )

        cache_addresses = _operand_addresses()
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param.all_gather_outputs
        )
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param._unsharded_inner_tensors
        )

        graphed_step = AcceleratorGraphWrapper(
            forward_backward,
            (input_MK,),
            static_input_indices=(0,),
            should_check_address=True,
            num_warmup_iterations=1,
        )

        # RAF=false keeps the prepared weights alive, so CUDA-graph warmup,
        # capture, and replay reuse the same tensor objects and addresses.
        graphed_step(input_MK)
        assert num_quantize_calls == 1

        captured_output_MN = graphed_step(input_MK).clone()
        with torch.no_grad():
            input_MK.copy_(torch.randn_like(input_MK))
        replay_output_MN = graphed_step(input_MK).clone()
        torch.cuda.synchronize()

        assert graphed_step._graph is not None
        assert num_quantize_calls == 1
        assert _operand_addresses() == cache_addresses
        assert all(
            tensor.untyped_storage().size() > 0
            for tensor in weight_param.all_gather_outputs
        )
        assert not torch.equal(captured_output_MN, replay_output_MN)

        graphed_step.teardown()
        linear.reshard()
        assert all(
            tensor.untyped_storage().size() == 0
            for tensor in weight_param.all_gather_outputs
        )
        assert all(
            tensor.untyped_storage().size() == 0
            for tensor in weight_param._unsharded_inner_tensors
        )
    finally:
        mxfp8_tensor._quantize_mxfp8_weight = original_quantize_weight
        accelerator_graph_teardown()
        dist.destroy_process_group()


def _run_simple_fsdp(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    """Test GraphTrainer SimpleFSDP unsharded tensors and gradient propagation."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    original_quantize_weight = mxfp8_tensor._quantize_mxfp8_weight
    num_quantize_calls = 0

    def counted_quantize_weight(weight_NK: torch.Tensor):
        nonlocal num_quantize_calls
        num_quantize_calls += 1
        return original_quantize_weight(weight_NK)

    mxfp8_tensor._quantize_mxfp8_weight = counted_quantize_weight
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("fsdp",))
        linear = (
            MXFP8Linear.Config(
                in_features=128,
                out_features=128,
                bias=False,
                # SimpleFSDP's parametrization output is not the leaf
                # parameter, so it cannot add into weight.grad in place.
                inplace_wgrad_accum=False,
            )
            .build()
            .cuda()
            .bfloat16()
        )
        linear = data_parallel(
            linear,
            mesh,
            mode="fully_shard",
            mp_policy=SimpleFSDPMixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            ),
            # apply_simple_fsdp() composes this for real GraphTrainer runs.
        )
        sharded_weight = linear._parameters["weight"]
        assert isinstance(
            sharded_weight._local_tensor, _LinearShardedTensorWithMXFP8Compute
        )

        input_MK = torch.randn(
            64,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        output_MN = linear(input_MK)
        output_MN.sum().backward()

        assert output_MN.shape == (64, 128)
        # SimpleFSDP's parametrization all-gathers and quantizes on every
        # ``self.weight`` read; Linear.forward reads it once.
        assert num_quantize_calls == 1, num_quantize_calls
        assert input_MK.grad is not None
        assert sharded_weight.grad is not None
    finally:
        mxfp8_tensor._quantize_mxfp8_weight = original_quantize_weight
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "target",
    [
        _run_reshard_after_forward,
        _run_pp_cache_lifecycle,
        _run_accelerator_graph_cache_lifecycle,
        _run_simple_fsdp,
    ],
    ids=[
        "reshard-after-forward",
        "pp-cache",
        "cuda-graph-cache",
        "simple-fsdp",
    ],
)
def test_mxfp8_fsdp_tensor_lifecycle(target):
    mp.spawn(
        target,
        args=(2, get_free_port()),
        nprocs=2,
        join=True,
    )


def _build_fully_sharded_mxfp8_linear(mesh, reduce_dtype: torch.dtype) -> MXFP8Linear:
    torch.manual_seed(0)
    linear = (
        MXFP8Linear.Config(in_features=128, out_features=128, bias=False)
        .build()
        .cuda()
        .bfloat16()
    )
    fully_shard(
        linear,
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=reduce_dtype,
        ),
        reshard_after_forward=False,
    )
    return linear


def _run_fused_wgrad_accum(
    rank: int,
    world_size: int,
    port: int,
    reduce_dtype: torch.dtype,
) -> None:
    """Test WGRAD accumulation across PP-style microbatches under FSDP.

    FSDP gives the unsharded parameter a grad_dtype equal to the reduce dtype,
    so with gradient sync disabled it keeps the running unsharded gradient on
    the parameter instead of moving it into a separate accumulator. The second
    microbatch must fold into it with scaled_addmm_, and the reduced gradient
    must equal two single-microbatch ones.
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    original_scaled_addmm_ = torch.nn.functional.scaled_addmm_
    num_scaled_addmm_calls = 0

    def counting_scaled_addmm_(*args, **kwargs):
        nonlocal num_scaled_addmm_calls
        num_scaled_addmm_calls += 1
        return original_scaled_addmm_(*args, **kwargs)

    torch.nn.functional.scaled_addmm_ = counting_scaled_addmm_
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp_shard",))
        torch.manual_seed(1)
        x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        reference = _build_fully_sharded_mxfp8_linear(mesh, reduce_dtype)
        reference(x).sum().backward()
        expected = reference.weight.grad.to_local().float() * 2

        linear = _build_fully_sharded_mxfp8_linear(mesh, reduce_dtype)
        linear.set_is_last_backward(False)
        linear.set_reshard_after_backward(False)
        linear.set_requires_gradient_sync(False)
        linear(x).sum().backward()
        linear.set_is_last_backward(True)
        linear.set_reshard_after_backward(True)
        linear.set_requires_gradient_sync(True)
        linear(x).sum().backward()

        assert num_scaled_addmm_calls == 1, num_scaled_addmm_calls
        torch.testing.assert_close(
            linear.weight.grad.to_local().float(), expected, rtol=2e-2, atol=2e-2
        )
    finally:
        torch.nn.functional.scaled_addmm_ = original_scaled_addmm_
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "reduce_dtype",
    [
        pytest.param(torch.bfloat16, id="bf16-reduce"),
        pytest.param(torch.float32, id="fp32-reduce"),
    ],
)
def test_mxfp8_fsdp_fused_wgrad_accum(reduce_dtype):
    mp.spawn(
        _run_fused_wgrad_accum,
        args=(2, get_free_port(), reduce_dtype),
        nprocs=2,
        join=True,
    )


def _run_simple_fsdp_disabled_parametrization(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    """Test that disable_active_parametrization() yields the raw parameter.

    Models call it around ``init_states()`` to inspect and initialize weights.
    Building an unsharded tensor there would quantize the still-sharded shard as
    if it were the logical tensor, so the disable has to cover that step too.
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("fsdp",))
        linear = (
            MXFP8Linear.Config(in_features=128, out_features=128, bias=False)
            .build()
            .cuda()
            .bfloat16()
        )
        linear = data_parallel(
            linear,
            mesh,
            mode="fully_shard",
            mp_policy=SimpleFSDPMixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            ),
        )

        # Reading the parametrized weight all-gathers, so every rank has to
        # reach both of these.
        active_weight = linear.weight
        with disable_active_parametrization():
            disabled_weight = linear.weight

        assert isinstance(active_weight, _UnshardedFSDPTensor)
        assert isinstance(disabled_weight, DTensor)
        assert isinstance(
            disabled_weight._local_tensor, _LinearShardedTensorWithMXFP8Compute
        )
        assert not isinstance(disabled_weight._local_tensor, _UnshardedFSDPTensor)
    finally:
        dist.destroy_process_group()


def test_simple_fsdp_disable_active_parametrization():
    mp.spawn(
        _run_simple_fsdp_disabled_parametrization,
        args=(2, get_free_port()),
        nprocs=2,
        join=True,
    )


def _run_fsdp_mxfp8_all_gather(rank: int, world: int, port: int, raf: bool) -> None:
    """Verify MXFP8 FSDP2 all-gather parity (Shard(0) + Shard(1)) and fallback release."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    try:
        mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("dp_shard",))
        pol = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )

        class _BF16AllGatherMXFP8Tensor(_LinearShardedTensorWithMXFP8Compute):
            def _is_local_shard_mxfp8_aligned(self) -> bool:
                return False

        def _build(num_linears: int, *, force_bf16_ag: bool) -> MXFP8Linear:
            torch.manual_seed(7)
            cfg = MXFP8Linear.Config(
                in_features=256,
                out_features=256,
                num_linears=num_linears,
                bias=False,
            )
            # Keep default fp32 master weights to match production training.
            mod = cfg.build().cuda()
            if force_bf16_ag:
                mod.weight = torch.nn.Parameter(
                    _BF16AllGatherMXFP8Tensor(mod.weight._tensor),
                    requires_grad=mod.weight.requires_grad,
                )
            placements = linear_param_shard_placements(mod)
            fully_shard(
                mod,
                mesh=mesh,
                mp_policy=pol,
                reshard_after_forward=raf,
                shard_placement_fn=placements.get if placements else None,
            )
            return mod

        for num_linears in (1, 2):
            baseline = _build(num_linears, force_bf16_ag=True)
            mxfp8_ag = _build(num_linears, force_bf16_ag=False)
            opt_base = torch.optim.AdamW(baseline.parameters(), lr=1e-2, foreach=True)
            opt_ag = torch.optim.AdamW(mxfp8_ag.parameters(), lr=1e-2, foreach=True)
            expected_bytes = num_linears * (256 * 256 + 8 * 8)

            for step in range(3):
                torch.manual_seed(100 + step + rank * 17)
                x_base = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
                x_base.requires_grad_(True)
                x_ag = x_base.detach().clone().requires_grad_(True)

                y_base = baseline(x_base)
                y_base.sum().backward()
                opt_base.step()
                opt_base.zero_grad()

                y_ag = mxfp8_ag(x_ag)
                y_ag.sum().backward()
                opt_ag.step()
                opt_ag.zero_grad()

                assert torch.equal(y_ag, y_base)
                assert x_ag.grad is not None and x_base.grad is not None
                assert torch.equal(x_ag.grad, x_base.grad)
                w_ag = mxfp8_ag.weight.to_local()._tensor
                assert torch.equal(w_ag, baseline.weight.to_local()._tensor)

                wp = _get_weight_param(mxfp8_ag)
                outs = wp.all_gather_outputs
                dtypes = [t.dtype for t in outs]
                assert dtypes == [torch.float8_e4m3fn, torch.float8_e8m0fnu]
                assert sum(t.numel() * t.element_size() for t in outs) == expected_bytes
                managed = (*outs, *wp._unsharded_inner_tensors)
                assert all(t.untyped_storage().size() == 0 for t in managed)

        if not raf:
            # Verify BF16 fallback weights release their gather buffer right
            # after forward under RAF=False for both init-time unaligned shards
            # (96x128 -> two 48x128 shards) and runtime Shard(-1) fallbacks.
            for out_f, shard_fn, init_release in (
                (96, None, True),
                (128, lambda _: Shard(-1), False),
            ):
                fb = (
                    MXFP8Linear.Config(in_features=128, out_features=out_f, bias=False)
                    .build()
                    .cuda()
                )
                fully_shard(
                    fb,
                    mesh=mesh,
                    mp_policy=pol,
                    reshard_after_forward=False,
                    shard_placement_fn=shard_fn,
                )
                assert (
                    fb.weight.to_local().fsdp_should_release_all_gather_outputs_after_post_all_gather()
                    is init_release
                )
                x_fb = torch.randn(
                    64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
                )
                y_fb = fb(x_fb)
                wp = _get_weight_param(fb)
                assert isinstance(fb.weight, _UnshardedFSDPTensor)
                fb_ops = fb.weight.operands
                assert fb_ops is not None
                fb_operands = (
                    fb_ops.weight_qdata_dgrad_NK,
                    fb_ops.weight_scale_fprop_swizzled,
                    fb_ops.weight_scale_dgrad_swizzled,
                )
                managed_storages = {
                    t.untyped_storage() for t in wp._unsharded_inner_tensors
                }
                assert {t.untyped_storage() for t in fb_operands} <= managed_storages
                assert [t.dtype for t in wp.all_gather_outputs] == [torch.bfloat16]
                assert all(
                    t.untyped_storage().size() == 0 for t in wp.all_gather_outputs
                )
                assert all(
                    t.untyped_storage().size() > 0
                    for t in (*fb_operands, *wp._unsharded_inner_tensors)
                )
                y_fb.sum().backward()
                assert all(
                    t.untyped_storage().size() == 0
                    for t in (
                        *fb_operands,
                        *wp.all_gather_outputs,
                        *wp._unsharded_inner_tensors,
                    )
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("raf", [True, False], ids=["raf-true", "raf-false"])
def test_mxfp8_fsdp_all_gather(raf):
    args = (2, get_free_port(), raf)
    mp.spawn(_run_fsdp_mxfp8_all_gather, args=args, nprocs=2, join=True)
