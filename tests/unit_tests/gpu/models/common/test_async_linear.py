# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The async tensor-parallel linear backend, at the module and config level.

Three layers, cheapest first. If you are adding a new fused module, this file is
the template:

1. ``TestAsyncTensorParallelConfig`` -- no devices. Do synchronous and async
   projections share communication contracts, including after LoRA conversion?
2. ``TestAsyncTensorParallelSharding`` -- a 2-rank gloo mesh. Do those contracts
   survive a real ``parallelize``? Still no CUDA: nothing here runs the fused ops.
3. Numerics for the underlying primitives live in ``test_distributed_linear.py`` (2
   GPUs), and an integration entry in ``tests/integration_tests/h100.py`` runs a
   real training step end to end; see ``dist_gemm`` there.

The CUDA-guarded numerics classes need 2 GPUs with P2P access (symmetric memory), so
they carry the ``multi_gpu`` marker and skip without P2P. CI's A10G runners have none,
so the B200 job (``integration_test_b200.yaml``) runs this file.
"""

import unittest
from unittest.mock import patch

import pytest
import spmd_types as spmd
import torch
from spmd_types.checker import typecheck
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.common_utils import requires_cuda_p2p_access

from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import AsyncTensorParallelTransform
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import QKVLinear
from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    dense_sequence_parallel_placement,
)
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.async_linear import (
    AsyncColumnParallelLinear,
    AsyncRowParallelLinear,
)

DIM = 256
N_HEADS = 8


class TestAsyncTensorParallelSharding(DTensorTestBase):
    """Projection contracts and synchronous boundary behavior.

    Nothing here runs the fused ops, so these tests need no CUDA and run in CI
    on a gloo mesh. Anything that calls symmetric memory belongs in a
    CUDA-guarded class.
    """

    @property
    def world_size(self) -> int:
        return 2

    def _parallelism_context(self) -> ParallelismContext:
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=self.world_size,
            pp=1,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=True,
        )
        with patch(
            "torchtitan.distributed.parallelism_context.device_type", self.device_type
        ):
            parallelism_context.build_mesh()
        return parallelism_context

    @with_comms
    def test_stacked_w13_typechecks(self):
        from torchtitan.distributed.spmd_types import (
            set_current_spmd_mesh,
            set_spmd_meshes,
        )
        from torchtitan.models.common.config_utils import make_ffn_config

        input_layout = dense_sequence_parallel_placement()
        init = {"weight": torch.nn.init.zeros_}
        ffn_config = make_ffn_config(
            dim=DIM,
            hidden_dim=128,
            w13_param_init=init,
            w2_param_init=init,
            enable_sp=True,
        )
        feed_forward = ffn_config.build().to(self.device_type)
        parallelism_context = self._parallelism_context()
        feed_forward._parallelize(parallelism_context)

        x_local = torch.randn(8, DIM, device=self.device_type, requires_grad=True)
        mesh = parallelism_context.spmd_dense_mesh()
        set_spmd_meshes(
            dense_mesh=mesh,
            sparse_mesh=None,
            dense_sp_enabled=parallelism_context.sp_enabled,
        )
        with set_current_spmd_mesh(mesh), typecheck(local=False):
            spmd.assert_type(x_local, input_layout)
            output = feed_forward(x_local)
            output.sum().backward()

        self.assertEqual(output.shape, x_local.shape)

    @with_comms
    def test_gpt_oss_attention_reshapes_gathered_tokens(self):
        from torchtitan.distributed.spmd_types import (
            set_current_spmd_mesh,
            set_spmd_meshes,
        )
        from torchtitan.models.gpt_oss import build_model_config

        class _IdentityRope(torch.nn.Module):
            def forward(self, q, k, positions):
                return q, k

        class _AttentionOutput(torch.nn.Module):
            def forward(self, q, k, v, *, out_transform=None, **kwargs):
                if out_transform is None:
                    return q
                lse = torch.zeros(q.shape[:2], device=q.device, dtype=q.dtype)
                return out_transform(q, lse)

        config = build_model_config(
            "debugmodel",
            seq_len=128,
            attn_backend="flex",
            parallelism=ParallelismConfig(
                enable_sequence_parallel=True, expert_parallel_degree=1
            ),
        )
        attention = config.layers[0].attention.build().to(self.device_type)
        attention.rope = _IdentityRope()
        attention.inner_attention = _AttentionOutput()

        parallelism_context = self._parallelism_context()
        attention._parallelize(parallelism_context)

        x_local = torch.randn(8, config.dim, device=self.device_type)
        mesh = parallelism_context.spmd_dense_mesh()
        set_spmd_meshes(
            dense_mesh=mesh,
            sparse_mesh=None,
            dense_sp_enabled=parallelism_context.sp_enabled,
        )
        with set_current_spmd_mesh(mesh):
            output = attention(x_local, None, None)

        self.assertEqual(output.shape, x_local.shape)


@pytest.mark.multi_gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= 2, "symmetric memory requires two CUDA devices"
)
# Symmetric memory maps the peer GPU's memory, so it needs CUDA P2P access.
@requires_cuda_p2p_access()
class TestAsyncQKVNumerics(DTensorTestBase):
    """The async inner projection must preserve fused QKV behavior."""

    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    def test_matches_standard_qkv_linear(self):
        R = self.world_size
        device = self.device_type
        dim, head_dim, num_heads, num_kv_heads = 64, 16, 8, 4
        num_tokens = 8 * R
        out_features = (num_heads + 2 * num_kv_heads) * head_dim

        stock_config = QKVLinear.Config(
            head_dim=head_dim,
            n_heads=num_heads,
            n_kv_heads=num_kv_heads,
            wqkv=Linear.Config(in_features=dim, out_features=out_features),
        )
        async_config = QKVLinear.Config(
            head_dim=head_dim,
            n_heads=num_heads,
            n_kv_heads=num_kv_heads,
            wqkv=AsyncColumnParallelLinear.Config(
                in_features=dim,
                out_features=out_features,
            ),
        )
        input_layout = dense_sequence_parallel_placement()
        async_config.wqkv.sharding_config = colwise_sharding_config(
            input_layout=input_layout
        )
        stock = stock_config.build().to(device=device, dtype=torch.bfloat16)
        async_qkv = async_config.build().to(device=device, dtype=torch.bfloat16)

        torch.manual_seed(0)
        with torch.no_grad():
            stock.wqkv.weight.copy_(torch.randn_like(stock.wqkv.weight))
            async_qkv.wqkv.weight.copy_(stock.wqkv.weight)

        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=R,
            pp=1,
            ep=1,
            world_size=R,
            enable_sequence_parallel=True,
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", device):
            parallelism_context.build_mesh()
        async_qkv._parallelize(parallelism_context)

        x_TD = torch.randn(
            num_tokens,
            dim,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        expected = stock(x_TD)
        torch.stack([output.sum() for output in expected]).sum().backward()

        x_local_TD = x_TD.detach().chunk(R, 0)[self.rank].contiguous().requires_grad_()
        with parallelism_context.activate_spmd(), typecheck(local=False):
            spmd.assert_type(x_local_TD, input_layout)
            actual = async_qkv(x_local_TD)
            torch.stack([output.sum() for output in actual]).sum().backward()

        for actual_projection, expected_projection in zip(actual, expected):
            torch.testing.assert_close(
                actual_projection,
                expected_projection.chunk(R, -2)[self.rank],
                atol=2e-2,
                rtol=2e-2,
            )
        torch.testing.assert_close(
            x_local_TD.grad,
            x_TD.grad.chunk(R, 0)[self.rank],
            atol=2e-2,
            rtol=2e-2,
        )
        torch.testing.assert_close(
            async_qkv.wqkv.weight.grad,
            stock.wqkv.weight.grad.chunk(R, 0)[self.rank],
            atol=2e-2,
            rtol=2e-2,
        )


@pytest.mark.multi_gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= 2, "symmetric memory requires two CUDA devices"
)
@requires_cuda_p2p_access()
class TestAsyncFeedForwardNumerics(DTensorTestBase):
    """The async FFN projections must match the standard FFN under TP+SP.

    DistGEMM must all-gather the sequence-sharded input before w13 and
    reduce-scatter w2's output. The forward runs with global SPMD typechecking
    to exercise the local boundary around the stacked w13 projection.
    """

    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    def test_matches_standard_feed_forward(self):
        from torchtitan.models.common.config_utils import make_ffn_config

        R = self.world_size
        dev = self.device_type
        dim, hidden, num_tokens = 64, 128, 16 * R
        init = {"weight": torch.nn.init.zeros_}

        torch.manual_seed(0)
        standard = (
            make_ffn_config(
                dim=dim,
                hidden_dim=hidden,
                w13_param_init=init,
                w2_param_init=init,
                enable_sp=True,
            )
            .build()
            .to(dev)
        )
        base_async_config = make_ffn_config(
            dim=dim,
            hidden_dim=hidden,
            w13_param_init=init,
            w2_param_init=init,
            enable_sp=True,
        )
        async_config = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(base_async_config)
        input_layout = dense_sequence_parallel_placement()
        dist_gemm = async_config.build().to(dev)

        with torch.no_grad():
            for m in (standard, dist_gemm):
                for w in (m.w13.weight, m.w2.weight):
                    torch.manual_seed(hash(tuple(w.shape)) % 2**31)
                    w.copy_(torch.randn_like(w) * 0.1)

        x = torch.randn(num_tokens, dim, device=dev, requires_grad=True)
        ref = standard(x)
        ref.sum().backward()

        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=R,
            pp=1,
            ep=1,
            world_size=R,
            enable_sequence_parallel=True,
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", dev):
            parallelism_context.build_mesh()
        dist_gemm._parallelize(parallelism_context)

        x_shard = x.detach().chunk(R, 0)[self.rank].contiguous().requires_grad_()
        with parallelism_context.activate_spmd(), typecheck(local=False):
            spmd.assert_type(x_shard, input_layout)
            out_shard = dist_gemm(x_shard)
            out_shard.sum().backward()

        # DistGEMM returns this rank's sequence shard of the full result.
        torch.testing.assert_close(
            out_shard, ref.chunk(R, 0)[self.rank], atol=2e-3, rtol=2e-3
        )
        torch.testing.assert_close(
            x_shard.grad, x.grad.chunk(R, 0)[self.rank], atol=2e-3, rtol=2e-3
        )
        torch.testing.assert_close(
            dist_gemm.w13.weight.grad,
            standard.w13.weight.grad.chunk(R, 1)[self.rank],
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            dist_gemm.w2.weight.grad,
            standard.w2.weight.grad.chunk(R, 1)[self.rank],
            atol=2e-3,
            rtol=2e-3,
        )


@pytest.mark.multi_gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= 2, "symmetric memory requires two CUDA devices"
)
@requires_cuda_p2p_access()
class TestAsyncFusedSwiGLUNumerics(DTensorTestBase):
    """The Triton-activation FFN with TP overlap must match native SwiGLU.

    Same communication contract as TestAsyncFeedForwardNumerics, with the
    Triton SiLU-and-multiply override composed on top. Lives here rather than in
    test_fused_swiglu.py, which is CPU-only by design.
    """

    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    def test_matches_native_feed_forward(self):
        from torchtitan.distributed.spmd_types import (
            set_current_spmd_mesh,
            set_spmd_meshes,
        )
        from torchtitan.models.common.config_utils import make_ffn_config
        from torchtitan_recipes.overrides.fused_swiglu import fused_swiglu

        R = self.world_size
        dev = self.device_type
        dim, hidden, num_tokens = 64, 128, 16 * R
        init = {"weight": torch.nn.init.zeros_}

        def make():
            return make_ffn_config(
                dim=dim,
                hidden_dim=hidden,
                w13_param_init=init,
                w2_param_init=init,
                enable_sp=True,
            )

        torch.manual_seed(0)
        native = make().build().to(dev)
        async_config = AsyncTensorParallelTransform(
            enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
        ).transform(make())
        async_config.activation_fn = fused_swiglu(async_config.activation_fn)
        fused = async_config.build().to(dev)
        self.assertIsInstance(fused, DenseFeedForward)
        self.assertIsInstance(fused.w13, AsyncColumnParallelLinear)
        self.assertIsInstance(fused.w2, AsyncRowParallelLinear)

        with torch.no_grad():
            for w in (native.w13.weight, native.w2.weight):
                torch.manual_seed(hash(tuple(w.shape)) % 2**31)
                w.copy_(torch.randn_like(w) * 0.1)

        x = torch.randn(num_tokens, dim, device=dev)
        ref = native(x)

        # w13.weight is (2, hidden/R, dim), with this rank's colwise slice of
        # both projections.
        with torch.no_grad():
            fused.w13.weight = torch.nn.Parameter(
                native.w13.weight.chunk(R, 1)[self.rank].contiguous()
            )
            fused.w2.weight = torch.nn.Parameter(
                native.w2.weight.chunk(R, 1)[self.rank].contiguous()
            )

        mesh = init_device_mesh(self.device_type, (R,), mesh_dim_names=("tp",))
        set_spmd_meshes(dense_mesh=mesh, sparse_mesh=None, dense_sp_enabled=True)
        with set_current_spmd_mesh(mesh):
            out_shard = fused(x.chunk(R, 0)[self.rank].contiguous())

        torch.testing.assert_close(
            out_shard, ref.chunk(R, 0)[self.rank], atol=2e-3, rtol=2e-3
        )


if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
