# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
from unittest.mock import patch

import pytest
import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.elastic.utils.distributed import get_free_port

pytest.importorskip("torchao")
pytest.importorskip("torchao.prototype.moe_training.kernels.mxfp8")
flex_shard_pkg = pytest.importorskip("flex_shard")

from flex_shard import BucketSpec, flex_shard, MixedPrecisionPolicy  # noqa: E402
from flex_shard.custom_placements import (  # noqa: E402
    Mxfp8BucketedBlockShard,
    Shard as FlexShardPlacement,
)
from torchtitan.components.optim import GradientClipper  # noqa: E402
from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP  # noqa: E402
from torchtitan.config.configs import DebugConfig  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402
from torchtitan.config.transform import (  # noqa: E402
    MXFP8LinearTransform,
    transform_model_config_,
)
from torchtitan.distributed import utils as dist_utils  # noqa: E402
from torchtitan.distributed.activation_remat import (  # noqa: E402
    DefaultActivationRematConfig,
)
from torchtitan.distributed.local_compile import LocalCompileConfig  # noqa: E402
from torchtitan.distributed.parallelism_context import ParallelismContext  # noqa: E402
from torchtitan.distributed.storage_sharding import (  # noqa: E402
    FlexShardConfig,
    FullyShardConfig,
)
from torchtitan.models.common.linear import Linear  # noqa: E402
from torchtitan.models.common.param_init import skip_param_init  # noqa: E402
from torchtitan.models.llama3 import (  # noqa: E402
    build_model_config as build_llama3_config,
)
from torchtitan.models.qwen3 import (  # noqa: E402
    build_model_config as build_qwen3_config,
)
from torchtitan.quantization.mxfp8 import MXFP8Linear  # noqa: E402
from torchtitan.quantization.utils import missing_mxfp8_cutedsl_packages  # noqa: E402

from torchtitan.tools.utils import set_default_dtype  # noqa: E402

pytestmark = [
    pytest.mark.multi_gpu,
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs"),
    pytest.mark.skipif(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] != 10,
        reason="MXFP8 requires SM 10.x",
    ),
    pytest.mark.skipif(
        bool(missing_mxfp8_cutedsl_packages()),
        reason="FlexShard MXFP8 all-gather requires CuTeDSL runtime packages",
    ),
]

_SEQ_LEN = 128


def _init_dist(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", rank),
    )


def _run_unaligned_per_param_bucket_and_gather_bytes(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    """Verify 96x128 weights across 2 ranks stay 32-aligned and bit-exact.

    Per-parameter Shard(0) splits a 96x128 weight across 2 ranks into 48x128
    shards, which cannot be quantized independently in 32-row tiles.
    FlexShard's 128-row bucketed block sharding keeps each rank's chunk 32-row
    aligned, reduces gathered bytes, and matches BF16 all-gather + 32x32 MXFP8 cast
    bit for bit.
    """
    _init_dist(rank, world_size, port)
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp_shard",))

        def make_stack() -> nn.Sequential:
            assert MXFP8Linear is not None
            torch.manual_seed(7)
            layers = nn.Sequential(
                MXFP8Linear.Config(
                    in_features=128, out_features=96, bias=False
                ).build(),
                MXFP8Linear.Config(
                    in_features=96, out_features=128, bias=False
                ).build(),
            ).cuda()
            for module in layers.modules():
                if isinstance(module, MXFP8Linear):
                    module.unwrap_fsdp_weight_()
            return layers

        mxfp8_model = make_stack()
        bf16_ref_model = make_stack()

        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        assert MXFP8Linear is not None
        mxfp8_placement = Mxfp8BucketedBlockShard(
            world_size=world_size,
            weight_factory=MXFP8Linear.make_unsharded_weight,
            scaling_mode=MXFP8Linear.SCALING_MODE,
        )
        flex_shard(
            mxfp8_model,
            buckets=[
                BucketSpec(
                    ["*"],
                    placement_fn=lambda named, _m: {
                        fqn: (mxfp8_placement,) for fqn, _ in named
                    },
                    mesh=mesh,
                    mp_policy=mp_policy,
                    gradient_divide_factor=1.0,
                    reshard_after_forward=True,
                )
            ],
        )
        flex_shard(
            bf16_ref_model,
            buckets=[
                BucketSpec(
                    ["*"],
                    placement_fn=lambda named, _m: {
                        fqn: (FlexShardPlacement(0),) for fqn, _ in named
                    },
                    mesh=mesh,
                    mp_policy=mp_policy,
                    gradient_divide_factor=1.0,
                    reshard_after_forward=True,
                    fsdp2_compatible=True,
                )
            ],
        )

        # Per-param Shard(0) gives 48 rows on 0.weight (48 % 32 != 0), whereas
        # Mxfp8BucketedBlockShard assigns whole 96-row / 128-row units (% 32 == 0).
        assert dict(bf16_ref_model.named_parameters())["0.weight"].shape == (48, 128)
        for fqn, param in mxfp8_model.named_parameters():
            assert param.shape[-2] % 32 == 0, (fqn, param.shape)
            assert param.shape[-1] % 32 == 0, (fqn, param.shape)

        torch.manual_seed(100 + rank)
        x_mxfp8 = torch.randn(
            64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        x_ref = x_mxfp8.detach().clone().requires_grad_(True)

        def measure_step_ag_bytes(
            mod: nn.Module, x: torch.Tensor
        ) -> tuple[torch.Tensor, int]:
            ag_bytes = 0
            orig_ag = dist.all_gather_into_tensor
            orig_ag_single = dist.all_gather_single
            orig_ag_list = dist.all_gather

            def wrapped_ag(output_tensor, input_tensor, group=None, async_op=False):
                nonlocal ag_bytes
                ag_bytes += output_tensor.numel() * output_tensor.element_size()
                return orig_ag(
                    output_tensor, input_tensor, group=group, async_op=async_op
                )

            def wrapped_ag_single(output, input, group=None, async_op=False):
                nonlocal ag_bytes
                ag_bytes += output.numel() * output.element_size()
                return orig_ag_single(output, input, group=group, async_op=async_op)

            def wrapped_ag_list(tensor_list, tensor, group=None, async_op=False):
                nonlocal ag_bytes
                ag_bytes += sum(t.numel() * t.element_size() for t in tensor_list)
                return orig_ag_list(tensor_list, tensor, group=group, async_op=async_op)

            with (
                patch.object(dist, "all_gather_into_tensor", side_effect=wrapped_ag),
                patch.object(dist, "all_gather_single", side_effect=wrapped_ag_single),
                patch.object(dist, "all_gather", side_effect=wrapped_ag_list),
            ):
                out = mod(x)
                out.float().sum().backward()
            return out.detach(), ag_bytes

        out_mxfp8, mxfp8_ag_bytes = measure_step_ag_bytes(mxfp8_model, x_mxfp8)
        out_ref, bf16_ag_bytes = measure_step_ag_bytes(bf16_ref_model, x_ref)

        # Count output buffers for both gathers, including scale padding.
        assert 0 < mxfp8_ag_bytes < int(0.6 * bf16_ag_bytes), (
            mxfp8_ag_bytes,
            bf16_ag_bytes,
        )
        assert torch.equal(out_mxfp8, out_ref)
        assert torch.equal(x_mxfp8.grad, x_ref.grad)

        # Each rank owns one weight and an empty shard of the other. Check
        # the global norm and a real optimizer update on both kinds of shard.
        params = list(mxfp8_model.parameters())
        assert any(p.numel() == 0 and p.grad is not None for p in params)
        expected = torch.stack(
            [p.grad.abs().amax() for p in params if p.numel()]
        ).amax()
        dist.all_reduce(expected, op=dist.ReduceOp.MAX)
        norm = FlexShardConfig().clip_grad_norm_(
            params,
            1.0,
            norm_type=float("inf"),
            foreach=True,
            edp_mesh=None,
            pp_mesh=None,
        )
        assert torch.equal(norm, expected)
        optim = torch.optim.AdamW(params, lr=1e-3, foreach=True)
        optim.step()
        for param in params:
            assert optim.state[param]["exp_avg_sq"].shape == param.shape
    finally:
        dist.destroy_process_group()


def test_mxfp8_flex_shard_unaligned_per_param_bucket_and_gather_bytes() -> None:
    mp.spawn(
        _run_unaligned_per_param_bucket_and_gather_bytes,
        args=(2, get_free_port()),
        nprocs=2,
        join=True,
    )


def _build_mxfp8_decoder(
    *,
    world_size: int,
    reshard_after_forward: str,
    with_remat_and_compile: bool,
    ep: int = 1,
    moe: bool = False,
):
    sharding = FlexShardConfig(reshard_after_forward=reshard_after_forward)
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=world_size,
        expert_parallel_degree=ep,
        storage_sharding=sharding,
    )
    parallelism_context = ParallelismContext(
        dp_replicate=1,
        dp_shard=world_size,
        cp=1,
        tp=1,
        pp=1,
        ep=ep,
        world_size=world_size,
        enable_sequence_parallel=False,
        storage_sharding=parallelism.storage_sharding,
    )
    if moe:
        model_config = build_qwen3_config(
            "debugmodel_moe",
            parallelism=parallelism,
            seq_len=_SEQ_LEN,
            attn_backend="flex",
        )
        mxfp8_transform = MXFP8LinearTransform(fqns=["attention.", "lm_head"])
    else:
        model_config = build_llama3_config(
            "debugmodel_mxfp8",
            parallelism=parallelism,
            seq_len=_SEQ_LEN,
            attn_backend="flex",
        )
        # Exercise 96-row unaligned per-param shards (96 / 2 = 48 % 32 != 0) on
        # lm_head and stacked w13 + Shard(1) bias inside MixedBucketPlacement.
        model_config.vocab_size = 96
        model_config.tok_embeddings.num_embeddings = 96
        model_config.lm_head.out_features = 96
        for layer_cfg in model_config.layers:
            layer_cfg.feed_forward.w13.out_features = 96
            layer_cfg.feed_forward.w13.bias = True
            layer_cfg.feed_forward.w13.param_init = {
                **layer_cfg.feed_forward.w13.param_init,
                "bias": nn.init.zeros_,
            }
            layer_cfg.feed_forward.w2.in_features = 96
        # Cover a shared dense embedding/output bucket alongside MXFP8 blocks.
        if reshard_after_forward == "never":
            model_config.enable_weight_tying = True
            model_config.tok_embeddings.param_init = {"weight": skip_param_init}
        mxfp8_transform = MXFP8LinearTransform(
            fqns=["layers."] if model_config.enable_weight_tying else [],
            linears_saving_inputs_for_backward_in_mxfp8=["feed_forward.w2"],
        )

    if with_remat_and_compile:
        for _, linear_cfg, _, _ in model_config.traverse(Linear.Config):
            linear_cfg.inplace_wgrad_accum = False
    model_config = transform_model_config_(model_config, [mxfp8_transform])
    # Configure determinism before model.parallelize(), as TrainingEngine does,
    # so LocalCompileConfig.apply() binds FlexInnerAttention without max_autotune.
    dist_utils.set_determinism(
        parallelism_context,
        torch.device("cuda"),
        DebugConfig(seed=42, deterministic=True),
        distinct_seed_mesh_axes=[],
    )
    with parallelism_context.activate_spmd(), torch.device("meta"):
        model = model_config.build()
    model = model.parallelize(
        parallelism_context=parallelism_context,
        precision=PrecisionConfig(),
        parallelism=parallelism,
        local_compile=LocalCompileConfig(),
        activation_remat=(
            DefaultActivationRematConfig() if with_remat_and_compile else None
        ),
        dump_folder="",
    )
    if with_remat_and_compile:
        for layer in model.layers.values():
            layer.compile()
    with parallelism_context.activate_spmd():
        model.to_empty(device="cuda")
        with torch.no_grad():
            model.init_weights(buffer_device=None)
    return model, model_config, parallelism, parallelism_context


def _run_decoder_lifecycle_and_training(
    rank: int,
    world_size: int,
    port: int,
    reshard_after_forward: str,
    with_remat_and_compile: bool,
) -> None:
    _init_dist(rank, world_size, port)
    try:
        model, model_config, parallelism, parallelism_context = _build_mxfp8_decoder(
            world_size=world_size,
            reshard_after_forward=reshard_after_forward,
            with_remat_and_compile=with_remat_and_compile,
        )
        for fqn, param in model.named_parameters():
            assert flex_shard_pkg.is_flex_shard_param(param), fqn

        clipper = GradientClipper.Config().build()
        optim = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
        positions = torch.arange(_SEQ_LEN, device="cuda")

        ag_bytes = 0
        orig_ag = dist.all_gather_into_tensor

        def counting_ag(output_tensor, input_tensor, group=None, async_op=False):
            nonlocal ag_bytes
            ag_bytes += output_tensor.numel() * output_tensor.element_size()
            return orig_ag(output_tensor, input_tensor, group=group, async_op=async_op)

        for step in range(3):
            gen = torch.Generator().manual_seed(500 * step + rank)
            tokens = torch.randint(
                model_config.vocab_size, (_SEQ_LEN,), generator=gen
            ).cuda()
            labels = torch.randint(
                model_config.vocab_size, (_SEQ_LEN,), generator=gen
            ).cuda()
            inputs, labels_out, model_kwargs, _ = model.preprocess_inputs(
                {"input": tokens, "labels": labels, "positions": positions},
                parallelism_context=parallelism_context,
                parallelism=parallelism,
            )
            with (
                patch.object(dist, "all_gather_into_tensor", side_effect=counting_ag),
                parallelism_context.activate_spmd(),
            ):
                wo = model.layers["0"].attention.wo
                if not with_remat_and_compile:
                    seen_blockwise_weight = False

                    def _record_weight(mod: nn.Module, _inp: tuple) -> None:
                        nonlocal seen_blockwise_weight
                        if type(mod.weight) is not nn.Parameter:
                            seen_blockwise_weight = True

                    handle = wo.register_forward_pre_hook(_record_weight)
                    try:
                        logits = model(inputs, **model_kwargs)
                    finally:
                        handle.remove()
                    assert seen_blockwise_weight
                else:
                    logits = model(inputs, **model_kwargs)
                if reshard_after_forward == "always":
                    assert type(wo.weight) is nn.Parameter
                else:
                    assert type(wo.weight) is not nn.Parameter
                loss = F.cross_entropy(logits.float(), labels_out)
                with spmd.no_typecheck():
                    loss.backward()
            assert type(wo.weight) is nn.Parameter
            grad_norm = clipper.clip_grad_norm_(
                list(model.parameters()), 1.0, parallelism_context=parallelism_context
            )
            assert torch.isfinite(loss) and torch.isfinite(grad_norm)
            optim.step()
            if model_config.enable_weight_tying:
                assert model.tok_embeddings.weight is model.lm_head.weight
            optim.zero_grad()
        assert ag_bytes > 0
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("reshard_after_forward", "with_remat_and_compile"),
    [
        ("always", False),
        ("never", False),
        ("always", True),
    ],
    ids=["raf-always", "raf-never", "raf-always-remat-compile"],
)
def test_mxfp8_flex_shard_decoder_lifecycle(
    reshard_after_forward: str,
    with_remat_and_compile: bool,
) -> None:
    mp.spawn(
        _run_decoder_lifecycle_and_training,
        args=(2, get_free_port(), reshard_after_forward, with_remat_and_compile),
        nprocs=2,
        join=True,
    )


def _run_moe_dense_mxfp8_with_ep(rank: int, world_size: int, port: int) -> None:
    _init_dist(rank, world_size, port)
    try:
        model, model_config, parallelism, parallelism_context = _build_mxfp8_decoder(
            world_size=world_size,
            reshard_after_forward="always",
            with_remat_and_compile=False,
            ep=world_size,
            moe=True,
        )
        clipper = GradientClipper.Config().build()
        optim = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
        positions = torch.arange(_SEQ_LEN, device="cuda")
        for step in range(2):
            gen = torch.Generator().manual_seed(900 * step + rank)
            tokens = torch.randint(
                model_config.vocab_size, (_SEQ_LEN,), generator=gen
            ).cuda()
            labels = torch.randint(
                model_config.vocab_size, (_SEQ_LEN,), generator=gen
            ).cuda()
            inputs, labels_out, model_kwargs, _ = model.preprocess_inputs(
                {"input": tokens, "labels": labels, "positions": positions},
                parallelism_context=parallelism_context,
                parallelism=parallelism,
                global_routing_token_counts=torch.tensor(
                    [_SEQ_LEN * world_size], device="cuda"
                ),
            )
            with parallelism_context.activate_spmd():
                logits = model(inputs, **model_kwargs)
                loss = F.cross_entropy(logits.float(), labels_out)
                with spmd.no_typecheck():
                    loss.backward()
            grad_norm = clipper.clip_grad_norm_(
                list(model.parameters()), 1.0, parallelism_context=parallelism_context
            )
            assert torch.isfinite(loss) and torch.isfinite(grad_norm)
            optim.step()
            optim.zero_grad()
    finally:
        dist.destroy_process_group()


def test_mxfp8_flex_shard_moe_dense_layers_with_ep() -> None:
    mp.spawn(
        _run_moe_dense_mxfp8_with_ep,
        args=(2, get_free_port()),
        nprocs=2,
        join=True,
    )


def _run_flex_shard_vs_fully_shard_numerics(
    rank: int, world_size: int, port: int, master_dtype: str
) -> None:
    """Compare FlexShardConfig against in-repo FullyShardConfig at dp_shard=2.

    Both backends cast master weights to BF16 before 32x32 MXFP8 quantization
    (``_ShardedFSDPTensor.fsdp_pre_all_gather`` for FSDP2 and
    ``BlockwiseQuantBucketedBlockShard._pack_local_quantized_chunks`` for
    FlexShard). At ``world_size == 2``, 2-rank gradient reduce-scatter addition
    is commutative, so both BF16 and FP32 master weights produce bitwise-equal
    loss and gradient norm across all 3 steps. At ``world_size >= 4``, 128-row
    block ownership differs from per-parameter ``Shard(dim)`` (``Shard(0)`` for
    2D weights, ``Shard(1)`` for stacked 3D weights), which changes gradient
    reduce-scatter ownership and multi-rank reduction order across ranks.
    """
    _init_dist(rank, world_size, port)
    try:
        from torch.distributed.tensor import DTensor

        precision = PrecisionConfig(dtype=master_dtype, param_dtype="bfloat16")
        dtype = TORCH_DTYPE_MAP[precision.dtype]
        positions = torch.arange(_SEQ_LEN, device="cuda")
        ref_cfg = build_llama3_config(
            "debugmodel_mxfp8",
            parallelism=ParallelismConfig(data_parallel_shard_degree=1),
            seq_len=_SEQ_LEN,
            attn_backend="flex",
        )
        ref_cfg = transform_model_config_(
            ref_cfg,
            [
                MXFP8LinearTransform(
                    linears_saving_inputs_for_backward_in_mxfp8=["feed_forward.w2"]
                )
            ],
        )
        with torch.device("meta"):
            ref_model = ref_cfg.build()
            if master_dtype == "bfloat16":
                ref_model.to(dtype=torch.bfloat16)
        ref_model.to_empty(device="cuda")
        torch.manual_seed(42)
        with torch.no_grad():
            ref_model.init_weights(buffer_device=None)
            full_weights = {
                fqn: (
                    mod.unwrap_fsdp_weight_().detach().clone()
                    if isinstance(mod, MXFP8Linear) and fqn.endswith(".weight")
                    else param.detach().clone()
                )
                for fqn, param in ref_model.named_parameters()
                for mod in [ref_model.get_submodule(fqn.rpartition(".")[0])]
            }
        del ref_model

        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=world_size,
            enable_sequence_parallel=False,
        )
        traces: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for name, sharding in (
            ("fully_shard", FullyShardConfig(reshard_after_forward="always")),
            ("flex_shard", FlexShardConfig(reshard_after_forward="always")),
        ):
            parallelism = ParallelismConfig(
                data_parallel_shard_degree=world_size,
                storage_sharding=sharding,
            )
            parallelism_context.storage_sharding = sharding
            model_config = build_llama3_config(
                "debugmodel_mxfp8",
                parallelism=parallelism,
                seq_len=_SEQ_LEN,
                attn_backend="flex",
            )
            model_config = transform_model_config_(
                model_config,
                [
                    MXFP8LinearTransform(
                        linears_saving_inputs_for_backward_in_mxfp8=["feed_forward.w2"]
                    )
                ],
            )
            with (
                parallelism_context.activate_spmd(),
                torch.device("meta"),
                set_default_dtype(dtype),
            ):
                model = model_config.build()
            # Configure determinism before model.parallelize(), as TrainingEngine
            # does, so LocalCompileConfig.apply() binds FlexInnerAttention with
            # identical non-autotuned options for both backends.
            dist_utils.set_determinism(
                parallelism_context,
                torch.device("cuda"),
                DebugConfig(seed=42, deterministic=True),
                distinct_seed_mesh_axes=[],
            )
            model = model.parallelize(
                parallelism_context=parallelism_context,
                precision=precision,
                parallelism=parallelism,
                local_compile=LocalCompileConfig(),
                activation_remat=None,
                dump_folder="",
            )
            with parallelism_context.activate_spmd():
                model.to_empty(device="cuda")
                with torch.no_grad():
                    model.init_weights(buffer_device=None)
                    flex_layouts = (
                        flex_shard_pkg.get_flex_shard_global_layouts(model)
                        if name == "flex_shard"
                        else {}
                    )
                    for fqn, param in model.named_parameters():
                        assert param.dtype == dtype, (fqn, param.dtype, dtype)
                        full = full_weights[fqn]
                        if isinstance(param, DTensor):
                            shard_dim = param.placements[0].dim  # type: ignore[attr-defined]
                            param.to_local().copy_(
                                full.chunk(world_size, dim=shard_dim)[rank]
                            )
                        else:
                            gl = flex_layouts[fqn]
                            for g_off, l_off, l_sz in zip(
                                gl.global_offsets,
                                gl.local_offsets,
                                gl.local_sizes,
                                strict=True,
                            ):
                                src = tuple(
                                    slice(o, o + s)
                                    for o, s in zip(g_off, l_sz, strict=True)
                                )
                                dst = tuple(
                                    slice(o, o + s)
                                    for o, s in zip(l_off, l_sz, strict=True)
                                )
                                param[dst].copy_(full[src])
            clipper = GradientClipper.Config().build()
            optim = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
            run_steps: list[tuple[torch.Tensor, torch.Tensor]] = []
            for step in range(3):
                gen = torch.Generator().manual_seed(700 * step + rank)
                tokens = torch.randint(
                    model_config.vocab_size, (_SEQ_LEN,), generator=gen
                ).cuda()
                labels = torch.randint(
                    model_config.vocab_size, (_SEQ_LEN,), generator=gen
                ).cuda()
                inputs, labels_out, model_kwargs, _ = model.preprocess_inputs(
                    {"input": tokens, "labels": labels, "positions": positions},
                    parallelism_context=parallelism_context,
                    parallelism=parallelism,
                )
                with parallelism_context.activate_spmd():
                    logits = model(inputs, **model_kwargs)
                    loss = F.cross_entropy(logits.float(), labels_out)
                    with spmd.no_typecheck():
                        loss.backward()
                grad_norm = clipper.clip_grad_norm_(
                    list(model.parameters()),
                    1.0,
                    parallelism_context=parallelism_context,
                )
                run_steps.append((loss.detach().clone(), grad_norm.detach().clone()))
                optim.step()
                for state in optim.state.values():
                    assert state["exp_avg_sq"].dtype == dtype
                optim.zero_grad()
            traces[name] = run_steps

        for step_idx, ((fsdp_loss, fsdp_gn), (flex_loss, flex_gn)) in enumerate(
            zip(traces["fully_shard"], traces["flex_shard"], strict=True)
        ):
            assert torch.equal(flex_loss, fsdp_loss), (
                master_dtype,
                step_idx,
                flex_loss.item(),
                fsdp_loss.item(),
            )
            assert torch.equal(flex_gn, fsdp_gn), (
                master_dtype,
                step_idx,
                flex_gn.item(),
                fsdp_gn.item(),
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("master_dtype", ["bfloat16", "float32"])
def test_mxfp8_flex_shard_vs_fully_shard_numerics(master_dtype: str) -> None:
    mp.spawn(
        _run_flex_shard_vs_fully_shard_numerics,
        args=(2, get_free_port(), master_dtype),
        nprocs=2,
        join=True,
    )
