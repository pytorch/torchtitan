# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast

import pytest
import torch
from torch.distributed.tensor import DTensor

from torchtitan.distributed.storage_sharding import FullyShardConfig, SymmMemScope


@pytest.mark.parametrize("scope", ["all", "dense"])
def test_storage_sharding_config_accepts_symm_mem_scopes(
    scope: SymmMemScope, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda: (9, 0))

    config = FullyShardConfig(symm_mem_scope=scope)

    assert config.symm_mem_scope == scope


def test_storage_sharding_config_rejects_unknown_symm_mem_scope() -> None:
    with pytest.raises(
        ValueError,
        match=r"symm_mem_scope must be one of: .* \(got 'sparse'\)",
    ):
        FullyShardConfig(symm_mem_scope="sparse")  # pyrefly: ignore [bad-argument-type]


@pytest.mark.parametrize("norm_type", [2.0, float("inf")])
def test_clip_grad_norm_combines_gradients_on_different_meshes(
    tmp_path, norm_type: float
) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import distribute_tensor, Replicate

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1
    )
    try:
        # Mimic a decoder on a flattened FSDP mesh, an encoder on the unflattened
        # storage mesh, and EP experts on the sparse mesh.
        meshes = [
            init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp_shard_cp", "tp")),
            init_device_mesh("cpu", (1, 1, 1), mesh_dim_names=("dp_shard", "cp", "tp")),
            init_device_mesh("cpu", (1, 1), mesh_dim_names=("edp_shard", "ep")),
        ]
        grads = [torch.randn(4, 3) for _ in meshes]
        params = []
        for mesh, grad in zip(meshes, grads, strict=True):
            placements = [Replicate()] * mesh.ndim
            param = distribute_tensor(torch.zeros(4, 3), mesh, placements)
            param.grad = distribute_tensor(grad.clone(), mesh, placements)
            params.append(param)

        total_norm = FullyShardConfig().clip_grad_norm_(
            params,
            1.0,
            norm_type=norm_type,
            foreach=None,
            edp_mesh=None,
            pp_mesh=None,
        )

        expected_norm = torch.nn.utils.get_total_norm(grads, norm_type)
        torch.testing.assert_close(total_norm, expected_norm)
        clip_coef = torch.clamp(1.0 / (expected_norm + 1e-6), max=1.0)
        for param, grad in zip(params, grads, strict=True):
            torch.testing.assert_close(
                cast(DTensor, param.grad).to_local(), grad * clip_coef
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_empty_grad_norm_without_pipeline_uses_default_device(device: str) -> None:
    with torch.device(device):
        norm = FullyShardConfig().clip_grad_norm_(
            [],
            2.0,
            error_if_nonfinite=True,
            foreach=True,
            edp_mesh=None,
            pp_mesh=None,
        )
        torch.testing.assert_close(norm, torch.nn.utils.get_total_norm([]))


@pytest.mark.parametrize("value,norm_type", [(100.0, 20.0), (1e20, 2.0)])
def test_pipeline_grad_norm_preserves_double_precision(
    tmp_path, value: float, norm_type: float
) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1
    )
    try:
        param = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        param.grad = param.new_tensor([value])
        norm = FullyShardConfig().clip_grad_norm_(
            [param],
            2.0,
            norm_type=norm_type,
            error_if_nonfinite=True,
            foreach=True,
            edp_mesh=None,
            pp_mesh=init_device_mesh("cpu", (1,), mesh_dim_names=("pp",)),
        )
        torch.testing.assert_close(norm, param.new_tensor(value))
        torch.testing.assert_close(param.grad, param.new_tensor([2.0]))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("norm_type", [float("-inf"), float("inf"), 2.0])
@pytest.mark.parametrize("foreach", [True, False, None])
def test_flex_shard_rejects_nan_before_clipping(
    tmp_path, norm_type: float, foreach: bool | None
) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from torchtitan.distributed.storage_sharding import FlexShardConfig

    pytest.importorskip("flex_shard")
    # pyrefly: ignore [missing-import]
    from flex_shard.flex_shard.sharded_param import set_sharding_info

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1
    )
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
        # Replacing NaN with +inf would let the -inf norm pick the finite grad.
        grads = [torch.tensor([float("nan")]), torch.tensor([3.0])]
        params = []
        for grad in grads:
            param = torch.nn.Parameter(torch.zeros_like(grad))
            param.grad = grad.clone()
            set_sharding_info(param, (), param.shape, param.stride(), mesh)
            params.append(param)

        with pytest.raises(RuntimeError, match="non-finite"):
            FlexShardConfig().clip_grad_norm_(
                params,
                1.0,
                norm_type=norm_type,
                error_if_nonfinite=True,
                foreach=foreach,
                edp_mesh=None,
                pp_mesh=None,
            )
        for param, grad in zip(params, grads, strict=True):
            torch.testing.assert_close(param.grad, grad, rtol=0, atol=0, equal_nan=True)
    finally:
        dist.destroy_process_group()
