# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from datetime import timedelta
from typing import cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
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


def _clip_on_pipeline_stage(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        config = FullyShardConfig()
        pp = init_device_mesh("cpu", (2,), mesh_dim_names=("pp",))

        def check(
            grads: list[torch.Tensor], expected: torch.Tensor, *, norm_type: float = 2.0
        ) -> None:
            params = [torch.nn.Parameter(torch.zeros_like(g)) for g in grads]
            for p, grad in zip(params, grads, strict=True):
                p.grad = grad.clone()
            norm = config.clip_grad_norm_(
                params,
                2.0,
                norm_type=norm_type,
                foreach=True,
                edp_mesh=None,
                pp_mesh=pp,
            )
            torch.testing.assert_close(norm, expected)
            coef = torch.clamp(2.0 / (expected + 1e-6), max=1.0)
            for p, grad in zip(params, grads, strict=True):
                torch.testing.assert_close(p.grad, grad * coef)

        # Reusing a config must not carry the first call's dtype to the next.
        check([], torch.tensor(0.0))
        large = torch.tensor([1e20], dtype=torch.float64)
        check([large] if rank else [], large[0])

        # Rewrap only one side of the same group. Local object identity must
        # never determine which collective a rank issues.
        if rank:
            pp = DeviceMesh.from_group(pp.get_group(), "cpu", mesh_dim_names=("pp",))
        grad = torch.tensor([3.0, 4.0])
        check([grad], torch.tensor(50.0).sqrt())
        check([grad.bfloat16()], torch.tensor(50.0).sqrt())
        check([grad.double()] if rank else [grad], torch.tensor(50.0).double().sqrt())
        check([grad, large] if rank else [grad], large[0])
        high_order = torch.tensor([100.0], dtype=torch.float64)
        check([high_order] if rank else [], high_order[0], norm_type=20.0)
        assert config == FullyShardConfig()
    finally:
        dist.destroy_process_group()


def test_pipeline_grad_norm_uses_global_dtype(tmp_path) -> None:
    mp.spawn(_clip_on_pipeline_stage, args=(str(tmp_path / "rendezvous"),), nprocs=2)
