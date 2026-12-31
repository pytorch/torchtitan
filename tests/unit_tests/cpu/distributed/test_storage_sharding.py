# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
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


def _flex_shard_grad_norm_worker(
    rank: int,
    rendezvous: str,
    norm_type: float,
) -> None:
    import flex_shard

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2
    )
    try:
        dp_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",))
        edp_mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("edp_shard", "ep"))
        bucket_mesh = edp_mesh["edp_shard"]
        for foreach in (True, False, None):
            with patch.object(flex_shard, "get_mesh", lambda _p: dp_mesh):
                # Rank 0 owns no rows while rank 1 owns the whole block (e.g. a
                # single-block MXFP8 weight), exercising empty-only local norms
                # and cross-rank Gloo reduction.
                peer_owned = torch.nn.Parameter(torch.zeros(0 if rank == 0 else 4, 4))
                peer_owned.grad = (
                    torch.empty(0, 4) if rank == 0 else torch.full((4, 4), 3.0)
                )
                peer_norm = FlexShardConfig().clip_grad_norm_(
                    [peer_owned],
                    max_norm=1e6,
                    norm_type=norm_type,
                    error_if_nonfinite=True,
                    foreach=foreach,
                    edp_mesh=None,
                    pp_mesh=None,
                )
                expected_peer = torch.linalg.vector_norm(
                    torch.full((4, 4), 3.0), norm_type
                )
                torch.testing.assert_close(peer_norm, expected_peer)

                all_empty = torch.nn.Parameter(torch.zeros(0, 4))
                all_empty.grad = torch.empty(0, 4)
                empty_only_norm = FlexShardConfig().clip_grad_norm_(
                    [all_empty],
                    max_norm=1e6,
                    norm_type=norm_type,
                    error_if_nonfinite=True,
                    foreach=foreach,
                    edp_mesh=None,
                    pp_mesh=None,
                )
                assert torch.equal(empty_only_norm, all_empty.grad.new_zeros(()))

            # Verify norm_list stays aligned with replicated flags across a real
            # 2-rank Gloo reduction when copies > 1 (EP with edp_shard < loss_mesh)
            # and empty shards are interspersed on different ranks.
            sharded_leading = torch.nn.Parameter(torch.zeros(0 if rank == 0 else 4, 4))
            replicated_nonempty = torch.nn.Parameter(torch.zeros(4, 4))
            replicated_empty = torch.nn.Parameter(torch.zeros(0, 4))
            sharded_trailing = torch.nn.Parameter(torch.zeros(4 if rank == 0 else 0, 4))
            sharded_leading.grad = (
                torch.empty(0, 4) if rank == 0 else torch.full((4, 4), 5.0)
            )
            replicated_nonempty.grad = torch.full((4, 4), 2.0)
            replicated_empty.grad = torch.empty(0, 4)
            sharded_trailing.grad = (
                torch.full((4, 4), 6.0) if rank == 0 else torch.empty(0, 4)
            )
            sharded_params = {sharded_leading, sharded_trailing}
            with (
                patch.object(flex_shard, "get_mesh", lambda _p: bucket_mesh),
                patch.object(
                    flex_shard,
                    "get_outer_layout",
                    lambda p: object() if p in sharded_params else None,
                ),
            ):
                aligned_norm = FlexShardConfig().clip_grad_norm_(
                    [
                        sharded_leading,
                        replicated_nonempty,
                        replicated_empty,
                        sharded_trailing,
                    ],
                    max_norm=1e6,
                    norm_type=norm_type,
                    error_if_nonfinite=True,
                    foreach=foreach,
                    edp_mesh=edp_mesh,
                    pp_mesh=None,
                )
                # Replicated grad counts once across the 2 EP ranks; sharded grads
                # contribute from the rank that owns them (rank 1 and rank 0).
                expected_aligned = torch.linalg.vector_norm(
                    torch.stack(
                        [
                            torch.linalg.vector_norm(
                                torch.full((4, 4), 5.0), norm_type
                            ),
                            torch.linalg.vector_norm(
                                torch.full((4, 4), 2.0), norm_type
                            ),
                            torch.linalg.vector_norm(
                                torch.full((4, 4), 6.0), norm_type
                            ),
                        ]
                    ),
                    norm_type,
                )
                torch.testing.assert_close(aligned_norm, expected_aligned)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("norm_type", [2.0, float("inf")])
def test_flex_shard_grad_norm_handles_empty_local_shards(
    tmp_path,
    norm_type: float,
) -> None:
    pytest.importorskip("flex_shard")
    mp.spawn(
        _flex_shard_grad_norm_worker,
        args=(str(tmp_path / "rendezvous"), norm_type),
        nprocs=2,
        join=True,
    )
