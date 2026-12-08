# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from scripts.checkpoint_conversion.numerical_tests_inkling2 import hf_config
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.inkling2 import build_model_config
from torchtitan.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter
from torchtitan.tools.utils import set_default_dtype


@pytest.mark.parametrize("flavor", ["debug-small", "debug-mini"])
def test_canonical_hf_checkpoint_loads_and_exports_every_tensor(tmp_path, flavor):
    pytest.importorskip("transformers.models.inkling2")
    from transformers import AutoModelForCausalLM

    config = hf_config(flavor)
    hf = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).state_dict()
    # Include values not representable in BF16 in every FP32 control, including
    # the router correction buffer, which is normally initialized to zero.
    for value in hf.values():
        if value.dtype == torch.float32:
            value.uniform_(-0.1, 0.1)
    save_file(hf, tmp_path / "model.safetensors")
    config = build_model_config(flavor, parallelism=ParallelismConfig())
    with set_default_dtype(torch.bfloat16):
        model = config.build()
    adapter = model.state_dict_adapter_cls(config, None)
    dest = adapter.to_hf(model.state_dict())
    assert dest.keys() == hf.keys()
    dcp.load(
        dest, storage_reader=adapter.get_hf_storage_reader(str(tmp_path)), no_dist=True
    )
    loaded = adapter.from_hf(dest)
    model.load_state_dict(loaded, strict=True)
    gate, up = model.layers["0"].feed_forward.routed_experts.w13.weight.unbind(1)
    hf_gate, hf_up = hf["model.layers.0.mlp.experts.gate_up_proj"].chunk(2, dim=1)
    torch.testing.assert_close(gate, hf_gate, rtol=0, atol=0)
    torch.testing.assert_close(up, hf_up, rtol=0, atol=0)
    torch.testing.assert_close(adapter.to_hf(model.state_dict()), hf, rtol=0, atol=0)


def test_hf_io_accepts_expert_shards_but_rejects_disjoint_gate_and_up_rows():
    config = build_model_config("debug-small", parallelism=ParallelismConfig())
    adapter = Inkling2StateDictAdapter(config, None)
    key = "layers.0.feed_forward.routed_experts.w13.weight"
    weight = torch.arange(2 * 2 * 8 * 4).view(2, 2, 8, 4)
    dist.init_process_group("fake", store=FakeStore(), rank=1, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        expert = distribute_tensor(weight, mesh, [Shard(0)], src_data_rank=None)
        exported = adapter.to_hf({key: expert})
        hf_weight = exported["model.layers.0.mlp.experts.gate_up_proj"]
        assert isinstance(hf_weight, DTensor)
        torch.testing.assert_close(hf_weight.to_local(), weight[1:].flatten(1, 2))
        restored = adapter.from_hf(exported)[key]
        assert isinstance(restored, DTensor)
        assert restored.placements == expert.placements
        torch.testing.assert_close(restored.to_local(), expert.to_local())
        features = distribute_tensor(weight, mesh, [Shard(2)], src_data_rank=None)
        with pytest.raises(ValueError, match="feature-sharded W13"):
            adapter.to_hf({key: features})
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("flavor", ["debug-small", "debug-mini"])
def test_published_scales_and_interleaved_rows_load_into_unmodified_causallm(
    tmp_path, flavor
):
    pytest.importorskip("transformers.models.inkling2")
    from scripts.checkpoint_conversion.convert_inkling2_checkpoint import (
        convert_checkpoint,
    )
    from transformers import AutoModelForCausalLM
    from transformers.core_model_loading import revert_weight_conversion

    config = hf_config(flavor)
    raw, output = tmp_path / "raw", tmp_path / "text"
    config.save_pretrained(raw)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    if flavor == "debug-mini":
        # The public snapshot stores Q/MLP and K/V separately. Distinguish all
        # four query streams when comparing the merged HF message parameter.
        with torch.no_grad():
            query = model.model.message_input.query
            query.copy_(torch.arange(query.numel()).view_as(query))
    state = revert_weight_conversion(model, model.state_dict())
    groups = {}
    for key, value in list(state.items()):
        if ".mlp.experts." not in key:
            transform = "cast"
            dtype = str(value.dtype).removeprefix("torch.")
        elif key.endswith("w13_weight"):
            # Distinct HF gate/up rows, negative high nibble, different FP4 block scales.
            e, rows, d = value.shape
            transform, dtype = "nvfp4_nearest", "uint8"
            state[key] = torch.full((e, rows, d // 2), 0xD1, dtype=torch.uint8)
            state[key][:, 1::2].fill_(0x3E)
            scale = torch.full((e, rows, d // 16), 0.25)
            scale[..., 1::2] = 0.5
            state[key + "_scale"] = scale.to(torch.float8_e4m3fn)
            state[key + "_amax"] = torch.arange(1, e + 1, dtype=torch.float32)
            state[key + "_outer_scale_denominator"] = torch.tensor([8.0])
        else:
            transform, dtype = "mxfp8_nearest", "float8_e4m3fn"
            e, rows, d = value.shape
            state[key] = torch.full_like(value, -1.5, dtype=torch.float8_e4m3fn)
            state[key + "_scale"] = (
                torch.arange(e, dtype=torch.uint8)
                .view(e, 1, 1)
                .expand(e, rows, d // 32)
                .contiguous()
                + 126
            )
        group = groups.setdefault(
            (transform, dtype),
            {"tensors": [], "weight_transform": transform, "output_dtype": dtype},
        )
        group["tensors"].append(key)
        if transform == "nvfp4_nearest":
            group.update(
                weight_scale_format="amax_denominator", weight_block_shape=[1, 16]
            )
        elif transform == "mxfp8_nearest":
            group["weight_block_shape"] = [32, 32]
    save_file(state, raw / "model.safetensors")
    (raw / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(state, "model.safetensors")})
    )
    (raw / "hf_quant_config.json").write_text(
        json.dumps({"model": {"parameter_groups": list(groups.values())}})
    )
    convert_checkpoint(raw, output)
    trained, info = AutoModelForCausalLM.from_pretrained(
        output, output_loading_info=True, dtype=torch.bfloat16
    )
    assert not any(info.values()), info
    experts = trained.model.layers[0].mlp.experts
    gate, up = experts.gate_up_proj.chunk(2, dim=1)
    for expert in range(config.n_routed_experts):
        outer = (expert + 1) / 8
        for act, pair in [(gate, [0.5, -3]), (up, [-4, 1.5])]:
            expected = torch.tensor(pair * 8) * outer
            for block, inner in enumerate([0.25, 0.5]):
                assert torch.equal(
                    act[expert, 0, block * 16 : (block + 1) * 16],
                    (inner * expected).bfloat16(),
                )
        assert (experts.down_proj[expert] == -1.5 * 2 ** (expert - 1)).all()
    assert all(p.requires_grad for p in trained.parameters())
    if flavor == "debug-mini":
        assert torch.equal(
            trained.model.message_input.query, model.model.message_input.query
        )
    torch.testing.assert_close(
        trained.lm_head.weight, model.lm_head.weight, rtol=0, atol=0
    )

    # A broadcastable outer scale would otherwise change many experts silently.
    key = "model.llm.layers.0.mlp.experts.w13_weight_amax"
    state[key] = state[key][:1].clone()
    save_file(state, raw / "model.safetensors")
    with pytest.raises(ValueError, match="Wrong storage shape"):
        convert_checkpoint(raw, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()
