# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import socket
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.utils._python_dispatch import TorchDispatchMode

from torchtitan.distributed.flex_shard import (
    BucketConfig,
    ComputeLayout,
    DistMuon,
    Owned,
)
from torchtitan.distributed.flex_shard.kernels.cuda.triton import muon
from torchtitan.quantization._fsdp_tensor import _ShardedFSDPTensor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _TestShardedFSDPTensor(_ShardedFSDPTensor):
    """Minimal _ShardedFSDPTensor exercising the MXFP8 wrapper dispatch contract."""

    def _build_operands(self, logical_tensor, out=None):
        raise NotImplementedError


class _RejectingWrapper(torch.Tensor):
    @staticmethod
    def __new__(cls, inner: torch.Tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            inner.shape,
            strides=inner.stride(),
            dtype=inner.dtype,
            device=inner.device,
        )

    def __init__(self, inner: torch.Tensor) -> None:
        self._inner = inner

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        del types, args, kwargs
        raise NotImplementedError(f"unsupported op {func}")


class _RecordingDispatchMode(TorchDispatchMode):
    def __init__(self) -> None:
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("transposed", [False, True])
def test_decay_and_update_wrapper_and_plain_match_eager(dtype, transposed):
    torch.manual_seed(0)
    base = torch.randn(130, 65, device="cuda", dtype=dtype)
    direction_base = torch.randn(130, 65, device="cuda", dtype=torch.bfloat16)
    param_plain = base.clone().t() if transposed else base.clone()
    param_inner = base.clone().t() if transposed else base.clone()
    param_ref = base.clone().t() if transposed else base.clone()
    direction = direction_base.t() if transposed else direction_base

    param_ref.mul_(0.97).add_(direction, alpha=-0.02)
    param_wrapped = _TestShardedFSDPTensor(param_inner)

    with mock.patch.object(
        muon, "_decay_and_update_op", side_effect=AssertionError("unexpected dispatch")
    ):
        muon.decay_and_update_(param_plain, direction, decay=0.97, alpha=-0.02)
    muon.decay_and_update_(param_wrapped, direction, decay=0.97, alpha=-0.02)
    torch.cuda.synchronize()

    torch.testing.assert_close(param_plain, param_ref, rtol=0, atol=0)
    torch.testing.assert_close(param_inner, param_ref, rtol=0, atol=0)

    # Integer decay/alpha arguments (e.g., weight_decay=0 -> decay=1) must pass schema.
    muon.decay_and_update_(param_wrapped, direction, decay=1, alpha=0)
    torch.cuda.synchronize()
    torch.testing.assert_close(param_inner, param_ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_momentum_wrapper_and_plain_match_eager(dtype, nesterov, transposed):
    torch.manual_seed(1)
    grad_base = torch.randn(67, 131, device="cuda", dtype=dtype)
    buf_base = torch.randn(67, 131, device="cuda", dtype=dtype)
    grad_plain = grad_base.clone().t() if transposed else grad_base.clone()
    buf_plain = buf_base.clone().t() if transposed else buf_base.clone()
    out_plain = torch.empty(grad_plain.shape, device="cuda", dtype=torch.bfloat16)

    grad_inner = grad_plain.clone()
    buf_inner = buf_plain.clone()
    out_inner = torch.empty_like(out_plain)

    buf_ref = buf_plain.clone()
    out_ref = torch.empty_like(out_plain)
    buf_ref.lerp_(grad_plain, 0.1)
    if nesterov:
        torch.lerp(grad_plain, buf_ref, 0.9, out=out_ref)
    else:
        out_ref.copy_(buf_ref)

    with mock.patch.object(
        muon, "_momentum_op", side_effect=AssertionError("unexpected dispatch")
    ):
        muon.momentum_(
            grad_plain,
            buf_plain,
            out_plain,
            weight=0.1,
            momentum=0.9,
            nesterov=nesterov,
        )
    muon.momentum_(
        _TestShardedFSDPTensor(grad_inner),
        _TestShardedFSDPTensor(buf_inner),
        _TestShardedFSDPTensor(out_inner),
        weight=0.1,
        momentum=0.9,
        nesterov=nesterov,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(buf_plain, buf_ref, rtol=0, atol=0)
    torch.testing.assert_close(out_plain, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(buf_inner, buf_ref, rtol=0, atol=0)
    torch.testing.assert_close(out_inner, out_ref, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(64, 128), (3, 33, 65)])
@pytest.mark.parametrize("transposed", [False, True])
def test_normalize_wrapper_and_plain_match_eager(shape, transposed):
    torch.manual_seed(2)
    base = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    y_plain = base.clone().transpose(-2, -1) if transposed else base.clone()
    y_inner = y_plain.clone()
    y_ref = y_plain.clone()
    norm = y_plain.norm(dim=(-2, -1), keepdim=True)
    y_ref.div_(norm.clamp_min(1e-7))

    with mock.patch.object(
        muon, "_normalize_op", side_effect=AssertionError("unexpected dispatch")
    ):
        muon.normalize_(y_plain, norm, 1e-7)
    muon.normalize_(
        _TestShardedFSDPTensor(y_inner), _TestShardedFSDPTensor(norm.clone()), 1e-7
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(y_plain, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(y_inner, y_ref, rtol=0, atol=0)


def test_empty_tensors_are_noops():
    empty = _TestShardedFSDPTensor(torch.empty(0, 16, device="cuda"))
    direction = torch.empty(0, 16, device="cuda", dtype=torch.bfloat16)
    norm = torch.empty(0, 1, device="cuda", dtype=torch.bfloat16)
    muon.decay_and_update_(empty, direction, decay=0.9, alpha=-0.1)
    muon.momentum_(empty, empty, direction, weight=0.1, momentum=0.9, nesterov=True)
    muon.normalize_(direction, norm, 1e-7)
    torch.cuda.synchronize()


def test_rejecting_wrapper_fails_cleanly_without_cuda_fault():
    p = _RejectingWrapper(torch.randn(16, 32, device="cuda"))
    d = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="flex_shard.muon_decay_and_update_"):
        muon.decay_and_update_(p, d, decay=0.9, alpha=-0.01)

    g = _RejectingWrapper(torch.randn(16, 32, device="cuda"))
    b = torch.randn(16, 32, device="cuda")
    o = torch.empty(16, 32, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="flex_shard.muon_momentum_"):
        muon.momentum_(g, b, o, weight=0.1, momentum=0.9, nesterov=True)

    y = _RejectingWrapper(torch.randn(16, 32, device="cuda", dtype=torch.bfloat16))
    n = torch.ones(1, 1, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="flex_shard.muon_normalize_"):
        muon.normalize_(y, n, 1e-7)

    # Confirm the CUDA context remains healthy after all rejected launches.
    probe = torch.ones(4, device="cuda") + 1
    torch.cuda.synchronize()
    assert probe.sum().item() == 8.0


def test_dispatch_mode_and_fake_tensor_route_through_triton_op():
    p = torch.randn(32, 64, device="cuda")
    d = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    buf = torch.randn(32, 64, device="cuda")
    out = torch.empty(32, 64, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    norm = y.norm(dim=(-2, -1), keepdim=True)

    with _RecordingDispatchMode() as mode:
        muon.decay_and_update_(p, d, decay=0.99, alpha=-0.01)
        muon.momentum_(p, buf, out, weight=0.1, momentum=0.9, nesterov=True)
        muon.normalize_(y, norm, 1e-7)

    assert "flex_shard.muon_decay_and_update_.default" in mode.ops
    assert "flex_shard.muon_momentum_.default" in mode.ops
    assert "flex_shard.muon_normalize_.default" in mode.ops

    with FakeTensorMode():
        fp = torch.empty(32, 64, device="cuda")
        fd = torch.empty(32, 64, device="cuda", dtype=torch.bfloat16)
        fb = torch.empty(32, 64, device="cuda")
        fo = torch.empty(32, 64, device="cuda", dtype=torch.bfloat16)
        fy = torch.empty(32, 64, device="cuda", dtype=torch.bfloat16)
        fn = torch.empty(1, 1, device="cuda", dtype=torch.bfloat16)
        muon.decay_and_update_(fp, fd, decay=0.99, alpha=-0.01)
        muon.momentum_(fp, fb, fo, weight=0.1, momentum=0.9, nesterov=True)
        muon.normalize_(fy, fn, 1e-7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dist_muon_triton_matches_eager_on_sharded_fsdp_tensor(dtype):
    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{_free_port()}",
            rank=0,
            world_size=1,
        )
    try:
        torch.cuda.set_device(0)
        torch.manual_seed(7)
        mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("dp_shard",))
        init_w = torch.randn(256, 512, device="cuda", dtype=dtype)
        init_g = torch.randn(256, 512, device="cuda", dtype=dtype)

        def run_step(use_triton: bool) -> torch.Tensor:
            inner = init_w.clone()
            weight = nn.Parameter(
                DTensor.from_local(
                    _TestShardedFSDPTensor(inner), mesh, [Shard(0)], run_check=False
                )
            )
            weight.grad = DTensor.from_local(
                init_g.clone(), mesh, [Shard(0)], run_check=False
            )
            optimizer = DistMuon(
                [{"params": [weight], "param_names": ["weight"]}],
                compute_sharding_by_fqn={
                    "weight": ComputeLayout(
                        {"dp_shard": Owned()}, compute_dtype=torch.bfloat16
                    )
                },
                bucket_configs=[BucketConfig(name="all", patterns=("weight",))],
            )
            if use_triton:
                optimizer._set_kernels("triton")
            optimizer.step()
            torch.cuda.synchronize()
            return inner

        expected = run_step(use_triton=False)
        actual = run_step(use_triton=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        if created_pg:
            dist.destroy_process_group()


def test_triton_ops_pass_opcheck():
    p = torch.randn(64, 128, device="cuda")
    d = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    buf = torch.randn(64, 128, device="cuda")
    out = torch.empty(64, 128, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(2, 32, 64, device="cuda", dtype=torch.bfloat16)
    norm = y.norm(dim=(-2, -1), keepdim=True)
    yt = torch.randn(2, 64, 32, device="cuda", dtype=torch.bfloat16).transpose(-2, -1)
    nt = yt.norm(dim=(-2, -1), keepdim=True)

    for op, args in (
        (torch.ops.flex_shard.muon_decay_and_update_.default, (p, d, 0.99, -0.01)),
        (torch.ops.flex_shard.muon_momentum_.default, (p, buf, out, 0.1, 0.9, True)),
        (torch.ops.flex_shard.muon_normalize_.default, (y, norm, 1e-7)),
        (torch.ops.flex_shard.muon_normalize_.default, (yt, nt, 1e-7)),
    ):
        results = torch.library.opcheck(op, args)
        assert all(status == "SUCCESS" for status in results.values()), results
