# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Every full-scale Kimi K3 recipe builds, selecting Dist-MoE before graph validation."""

import pytest

from torchtitan_recipes.models import kimi_k3


@pytest.mark.parametrize(
    "recipe",
    [
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_512_4k,
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_512_16k,
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_512_64k,
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_512_256k,
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_512_1m,
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_256_4k,
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_256_16k,
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_256_64k,
        kimi_k3.kimi_k3_dist_moe_mxfp8_gb300_256_256k,
    ],
)
def test_full_recipe_selects_dist_moe_before_graph_validation(
    monkeypatch, recipe
) -> None:
    """Graph support validates the transformed backend, not the stock dispatcher."""
    pytest.importorskip(
        "dist_moe", reason="Full MXFP8 recipes require the optional Dist-MoE package"
    )
    monkeypatch.setattr(
        "torchtitan.distributed.accelerator_graph.accelerator_graphs_supported",
        lambda: True,
    )
    # The recipes' dense MXFP8 transform checks for SM100+ and the CuTeDSL
    # runtime at config time.
    monkeypatch.setattr(
        "torchtitan.config.transform.quantization.has_cuda_capability",
        lambda major, minor: True,
    )
    monkeypatch.setattr(
        "torchtitan.config.transform.quantization._missing_cutedsl_runtime_packages",
        list,
    )
    recipe()
