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
def test_flex_shard_grad_norm_handles_empty_local_shards(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    norm_type: float,
    foreach: bool | None,
) -> None:
    flex_shard = pytest.importorskip("flex_shard")
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.testing._internal.distributed.fake_pg import FakeStore

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1
    )
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
        monkeypatch.setattr(flex_shard, "get_mesh", lambda _p: mesh)
        nonempty = torch.nn.Parameter(torch.zeros(4, 4))
        empty = torch.nn.Parameter(torch.zeros(0, 4))
        empty_second = torch.nn.Parameter(torch.zeros(0, 4))
        nonempty.grad = torch.full((4, 4), 3.0)
        empty.grad = torch.empty(0, 4)
        empty_second.grad = torch.empty(0, 4)

        # Place an empty shard first so index scattering is exercised.
        total_norm = FlexShardConfig().clip_grad_norm_(
            [empty, nonempty, empty_second],
            max_norm=1e6,
            norm_type=norm_type,
            error_if_nonfinite=True,
            foreach=foreach,
            edp_mesh=None,
            pp_mesh=None,
        )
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

    # Verify norm_list stays aligned with replicated flags when copies > 1
    # (e.g. EP with edp_shard < loss_mesh) and empty shards are interspersed.
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    try:
        edp_mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("edp_shard", "ep"))
        bucket_mesh = edp_mesh["edp_shard"]
        monkeypatch.setattr(flex_shard, "get_mesh", lambda _p: bucket_mesh)
        empty_sharded = torch.nn.Parameter(torch.zeros(0, 4))
        nonempty_replicated = torch.nn.Parameter(torch.zeros(4, 4))
        empty_replicated = torch.nn.Parameter(torch.zeros(0, 4))
        nonempty_sharded = torch.nn.Parameter(torch.zeros(4, 4))
        empty_sharded.grad = torch.empty(0, 4)
        nonempty_replicated.grad = torch.full((4, 4), 2.0)
        empty_replicated.grad = torch.empty(0, 4)
        nonempty_sharded.grad = torch.full((4, 4), 6.0)
        sharded_params = {empty_sharded, nonempty_sharded}
        monkeypatch.setattr(
            flex_shard,
            "get_outer_layout",
            lambda p: object() if p in sharded_params else None,
        )
        aligned_norm = FlexShardConfig().clip_grad_norm_(
            [empty_sharded, nonempty_replicated, empty_replicated, nonempty_sharded],
            max_norm=1e6,
            norm_type=norm_type,
            error_if_nonfinite=True,
            foreach=foreach,
            edp_mesh=edp_mesh,
            pp_mesh=None,
        )
        rep_norm = torch.linalg.vector_norm(nonempty_replicated.grad, norm_type)
        sharded_norm = torch.linalg.vector_norm(nonempty_sharded.grad, norm_type)
        if norm_type == float("inf"):
            expected_aligned = torch.maximum(rep_norm, sharded_norm)
        else:
            scaled_rep = rep_norm / (2 ** (1.0 / norm_type))
            expected_aligned = torch.linalg.vector_norm(
                torch.stack([scaled_rep, sharded_norm]), norm_type
            )
        torch.testing.assert_close(aligned_norm, expected_aligned)
    finally:
        dist.destroy_process_group()
