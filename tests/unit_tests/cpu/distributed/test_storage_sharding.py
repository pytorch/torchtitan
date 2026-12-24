# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast

import pytest
import torch
from torch.distributed.tensor import DTensor

from torchtitan.distributed.storage_sharding import (
    FlexShardConfig,
    FullyShardConfig,
    SymmMemScope,
)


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


@pytest.mark.parametrize("norm_type", [2.0, float("inf")])
@pytest.mark.parametrize("foreach", [True, False, None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_flex_shard_grad_norm_handles_empty_local_shards(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    norm_type: float,
    foreach: bool | None,
    dtype: torch.dtype,
) -> None:
    flex_shard = pytest.importorskip("flex_shard")
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1
    )
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
        monkeypatch.setattr(flex_shard, "get_mesh", lambda _p: mesh)
        nonempty = torch.nn.Parameter(torch.zeros(4, 4, dtype=dtype))
        empty = torch.nn.Parameter(torch.zeros(0, 4, dtype=dtype))
        # Local 2-norm is 400.0, whose square overflows FP16 unless widened to FP32.
        nonempty.grad = torch.full((4, 4), 100.0, dtype=dtype)
        empty.grad = torch.empty(0, 4, dtype=dtype)

        total_norm = FlexShardConfig().clip_grad_norm_(
            [nonempty, empty],
            max_norm=1e6,
            norm_type=norm_type,
            error_if_nonfinite=True,
            foreach=foreach,
            edp_mesh=None,
            pp_mesh=None,
        )
        assert total_norm.dtype == dtype
        expected = torch.linalg.vector_norm(nonempty.grad, norm_type)
        torch.testing.assert_close(total_norm, expected)

        empty_only_norm = FlexShardConfig().clip_grad_norm_(
            [empty],
            max_norm=1e6,
            norm_type=norm_type,
            error_if_nonfinite=True,
            foreach=foreach,
            edp_mesh=None,
            pp_mesh=None,
        )
        assert torch.equal(empty_only_norm, empty.grad.new_zeros(()))
    finally:
        dist.destroy_process_group()
