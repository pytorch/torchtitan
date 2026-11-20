# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import pytest
import spmd_types as spmd
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder,
    resolve_fsdp_mesh,
    resolve_sparse_fsdp_mesh,
)
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.utils import clip_grad_norm_
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.decoder_sharding import dense_param_placement
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.moe.sharding import replicated_param_placement_sparse
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.qwen3.model import Qwen3Model


pytestmark = pytest.mark.multi_gpu


def _qwen3_moe_config(
    num_experts: int = 8, *, enable_sp: bool = False, enable_ep: bool = False
) -> Qwen3Model.Config:
    """Build a tiny, sharded Qwen3 MoE config with a configurable number of experts."""
    from torchtitan.models.common import (
        CosSinRoPE,
        Linear,
        RMSNorm,
        VocabParallelEmbedding,
    )
    from torchtitan.models.common.decoder_sharding import (
        lm_head_sharding_config,
        norm_sharding_config,
        token_embedding_sharding_config,
    )

    # Use a tiny variant of the standard MoE debug config, overriding
    # num_experts to exercise the expert-sharding branches.
    from torchtitan.models.qwen3.flavors import _build_qwen3_moe_layers

    dim = 256
    head_dim = 128
    n_layers = 4
    vocab_size = 2048

    return Qwen3Model.Config(
        max_context_length=4096,
        vocab_size=vocab_size,
        dim=dim,
        norm=RMSNorm.Config(
            normalized_shape=dim,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=_build_qwen3_moe_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=16,
            n_kv_heads=8,
            head_dim=head_dim,
            moe_hidden_dim=768,
            num_experts=num_experts,
            # top_k must not exceed num_experts (router selects top_k of them).
            top_k=min(8, num_experts),
            # Most tests only inspect expert-parameter sharding. The postprocess
            # test also runs forward and backward with the default flex backend.
            attn_backend="flex",
            rope=CosSinRoPE.Config(
                dim=head_dim,
                max_context_length=4096,
                theta=1000000.0,
            ),
            enable_sp=enable_sp,
            enable_ep=enable_ep,
        ),
    )


def _build_qwen3_moe_model(
    num_experts: int = 8, *, enable_ep: bool = False
) -> Qwen3Model:
    return Qwen3Model(_qwen3_moe_config(num_experts, enable_ep=enable_ep))


def _get_expert_shard_dims(model: Qwen3Model) -> tuple[int | None, int | None]:
    """Return the W13 and W2 shard dimensions."""
    for layer in model.layers.values():
        if isinstance(layer.feed_forward, MoE):
            routed_experts = layer.feed_forward.routed_experts
            return (
                _shard_dim(routed_experts.w13.weight),
                _shard_dim(routed_experts.w2.weight),
            )
    return None, None


def _shard_dim(param: torch.Tensor) -> int | None:
    """Return a DTensor parameter's shard dimension, if any."""
    for placement in getattr(param, "placements", ()):
        if isinstance(placement, Shard):
            return placement.dim
    return None


class TestApplyFsdpMoESharding(DTensorTestBase):
    """Test apply_fsdp_to_decoder expert sharding behavior with ep_degree=1 and ep_degree>1."""

    @property
    def world_size(self):
        return 4

    @with_comms
    def test_no_ep_fsdp_gt_num_experts_shards_feature_dimensions(self):
        """When FSDP cannot shard E, it shards each projection's feature dim."""
        dp_mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp_shard",)
        )
        model = _build_qwen3_moe_model(num_experts=2).to(self.device_type)

        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            ep_degree=1,
        )

        self.assertEqual(_get_expert_shard_dims(model), (2, 1))

    @with_comms
    def test_no_ep_fsdp_le_num_experts_shards_dim0(self):
        """ep_degree=1, fsdp_size(4) <= num_experts(4) -> Shard(0)."""
        dp_mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp_shard",)
        )
        model = _build_qwen3_moe_model(num_experts=4).to(self.device_type)

        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            ep_degree=1,
        )

        self.assertEqual(_get_expert_shard_dims(model), (0, 0))

    @with_comms
    def test_with_ep_fsdp_gt_num_experts_shards_feature_dimensions(self):
        """Sparse FSDP also falls back to each projection's feature dim."""
        # edp_mesh: 2D mesh [edp_shard=2, ep=2], dp_mesh: 1D mesh [4]
        edp_mesh = init_device_mesh(
            self.device_type, (2, 2), mesh_dim_names=("edp_shard", "ep")
        )
        dp_mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp_shard",)
        )
        model = _build_qwen3_moe_model(num_experts=2, enable_ep=True)
        model = model.to(self.device_type)

        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            ep_degree=2,
            edp_mesh=edp_mesh,
        )

        self.assertEqual(_get_expert_shard_dims(model), (2, 1))

    @with_comms
    def test_with_ep_fsdp_le_num_experts_shards_dim0(self):
        """edp_shard(1) * ep(4) = 4 <= num_experts(4) -> Shard(0)."""
        # Not square: a bug that reads the ep axis size for edp_shard fails here.
        edp_mesh = init_device_mesh(
            self.device_type, (1, 4), mesh_dim_names=("edp_shard", "ep")
        )
        dp_mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp_shard",)
        )
        model = _build_qwen3_moe_model(num_experts=4, enable_ep=True)
        model = model.to(self.device_type)

        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            ep_degree=4,
            edp_mesh=edp_mesh,
        )

        self.assertEqual(_get_expert_shard_dims(model), (0, 0))

    @with_comms
    def test_with_ep_preserves_model_specific_expert_layout(self):
        """Model-specific grouped experts retain expert-axis sharding."""
        from torchtitan.models.gpt_oss import build_model_config

        config = build_model_config(
            "debugmodel",
            seq_len=128,
            attn_backend="flex",
            parallelism=ParallelismConfig(expert_parallel_degree=2),
        )
        for layer_config in config.layers:
            layer_config.feed_forward.routed_experts.w13.out_features = 16
            layer_config.feed_forward.routed_experts.w2.in_features = 16
        model = config.build().to(self.device_type)
        edp_mesh = init_device_mesh(
            self.device_type, (2, 2), mesh_dim_names=("edp_shard", "ep")
        )
        dp_mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp_shard",)
        )

        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            ep_degree=2,
            edp_mesh=edp_mesh,
        )

        for layer in model.layers.values():
            routed_experts = layer.feed_forward.routed_experts
            self.assertEqual(
                {_shard_dim(param) for param in routed_experts.parameters()},
                {0},
            )

    @with_comms
    def test_with_ep_places_output_postprocess_by_declared_layout(self):
        """FSDP puts the postprocess weight on the mesh its layout declares.

        The regular MoE declares it on the sparse expert mesh. Dist-MoE
        declares it on the dense mesh because it runs on the token owner.
        Both layouts must reduce the same gradient.
        """
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=2,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        parallelism_context.build_mesh()
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallelism_context)
        assert edp_mesh is not None

        layouts = {
            "sparse": (replicated_param_placement_sparse(), edp_mesh),
            "dense": (dense_param_placement(tp=spmd.R), dp_mesh),
        }
        reference_grads = {}
        for layout_name, (placement, postprocess_mesh) in layouts.items():
            with self.subTest(layout=layout_name):
                config = _qwen3_moe_config(enable_sp=False, enable_ep=True)
                output_postprocess = RMSNorm.Config(
                    normalized_shape=config.dim,
                    sharding_config=ShardingConfig(
                        state_shardings={"weight": placement}
                    ),
                )
                for layer_config in config.layers:
                    assert layer_config.feed_forward is not None
                    layer_config.feed_forward.routed_experts.output_postprocess = (
                        output_postprocess
                    )
                    # The bare model call below supplies no aux-loss
                    # denominator; this test only checks postprocess sharding.
                    layer_config.feed_forward.router.aux_loss = None
                torch.manual_seed(0)
                model = config.build().to(self.device_type)
                model.init_states()
                model._parallelize(parallelism_context)

                apply_fsdp_to_decoder(
                    model,
                    dp_mesh,
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.float32,
                    pp_enabled=False,
                    ep_degree=2,
                    edp_mesh=edp_mesh,
                    dp_mesh_dims=dp_mesh_dims,
                    edp_mesh_dims=edp_mesh_dims,
                )

                for layer in model.layers.values():
                    routed_experts = layer.feed_forward.routed_experts
                    postprocess = routed_experts.output_postprocess
                    assert postprocess is not None
                    self.assertEqual(
                        dict(routed_experts.token_dispatcher.named_parameters()), {}
                    )
                    self.assertIs(routed_experts.w13.weight.device_mesh, edp_mesh)
                    self.assertIs(routed_experts.w2.weight.device_mesh, edp_mesh)
                    self.assertIs(postprocess.weight.device_mesh, postprocess_mesh)

                optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=True)
                tokens = (
                    torch.arange(8, device=self.device_type) + 8 * self.rank
                ) % config.vocab_size
                positions = torch.arange(8, device=self.device_type)
                attention_metadata = model._get_attention_metadata(positions)
                with parallelism_context.activate_spmd():
                    model(
                        tokens,
                        positions=positions,
                        attention_metadata=attention_metadata,
                    ).sum().backward()

                state_dict = model.state_dict()
                for layer_id, layer in model.layers.items():
                    postprocess = layer.feed_forward.routed_experts.output_postprocess
                    assert postprocess is not None
                    postprocess_grad = postprocess.weight.grad
                    assert postprocess_grad is not None
                    self.assertEqual(
                        postprocess_grad.placements,
                        postprocess.weight.placements,
                    )
                    grad = postprocess_grad.full_tensor()
                    if layout_name == "sparse":
                        # Clipping below scales the gradient in place.
                        reference_grads[layer_id] = grad.clone()
                    else:
                        torch.testing.assert_close(grad, reference_grads[layer_id])
                    weight_key = (
                        f"layers.{layer_id}.feed_forward.routed_experts."
                        "output_postprocess.weight"
                    )
                    self.assertEqual(state_dict[weight_key].shape, (config.dim,))
                clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                for layer in model.layers.values():
                    postprocess = layer.feed_forward.routed_experts.output_postprocess
                    assert postprocess is not None
                    full_weight = postprocess.weight.full_tensor()
                    ep_replicas = [
                        torch.empty_like(full_weight)
                        for _ in range(edp_mesh["ep"].size())
                    ]
                    dist.all_gather(
                        ep_replicas,
                        full_weight,
                        group=edp_mesh["ep"].get_group(),
                    )
                    for replica in ep_replicas[1:]:
                        self.assertEqual(replica, ep_replicas[0])
                model.load_state_dict(state_dict)

    @with_comms
    def test_no_ep_hsdp_ignores_dp_replicate(self):
        """ep_degree=1 under HSDP: dp_replicate must not count as shard degree.

        The mesh is (dp_replicate=2, dp_shard=2), so FSDP cuts dim 0 of the
        expert weights 2 ways, and 2 <= num_experts(2) -> Shard(0). Counting
        dp_replicate gives 2*2=4 > 2 -> Shard(1), which pads dim 0 needlessly
        and changes the on-disk checkpoint layout.
        """
        dp_mesh = init_device_mesh(
            self.device_type, (2, 2), mesh_dim_names=("dp_replicate", "dp_shard")
        )
        model = _build_qwen3_moe_model(num_experts=2).to(self.device_type)

        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            ep_degree=1,
        )

        self.assertEqual(_get_expert_shard_dims(model), (0, 0))


class TestSharedOuterLoRAExpertParallel(DTensorTestBase):
    """A LoRA factor shared across experts keeps one value on every EP rank after a step."""

    @property
    def world_size(self):
        return 4

    @with_comms
    def test_shared_factor_stays_replicated_across_ep(self):
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=2,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        parallelism_context.build_mesh()
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallelism_context)
        assert edp_mesh is not None

        config = _qwen3_moe_config(num_experts=4, enable_sp=False, enable_ep=True)
        for layer_config in config.layers:
            assert layer_config.feed_forward is not None
            # The bare model call below supplies no aux-loss denominator.
            layer_config.feed_forward.router.aux_loss = None
        config = LoRATransform(
            rank=8,
            alpha=16.0,
            expert_adapter_layout="shared_outer",
            target_modules=["routed_experts.w13", "routed_experts.w2"],
        ).transform(config)
        model = config.build().to(self.device_type)
        model.init_states()
        model._parallelize(parallelism_context)
        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            ep_degree=2,
            edp_mesh=edp_mesh,
            dp_mesh_dims=dp_mesh_dims,
            edp_mesh_dims=edp_mesh_dims,
        )

        shared_factors = []
        for layer in model.layers.values():
            experts = layer.feed_forward.routed_experts
            self.assertIsInstance(experts.w13.lora_a, Linear)
            self.assertIsInstance(experts.w2.lora_b, Linear)
            for shared in (experts.w13.lora_a, experts.w2.lora_b):
                self.assertIs(shared.weight.device_mesh, edp_mesh)
                shared_factors.append(shared.weight)
            for per_expert in (experts.w13.lora_b, experts.w2.lora_a):
                self.assertIs(per_expert.weight.device_mesh, edp_mesh)
                self.assertEqual(per_expert.weight.full_tensor().shape[0], 4)
            # perturb the zero-initialized B factors so every adapter factor,
            # shared or per expert, receives a nonzero gradient
            with torch.no_grad():
                experts.w13.lora_b.weight.normal_()
                experts.w2.lora_b.weight.normal_()

        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=0.01, foreach=True
        )
        tokens = (
            torch.arange(8, device=self.device_type) + 8 * self.rank
        ) % config.vocab_size
        positions = torch.arange(8, device=self.device_type)
        attention_metadata = model._get_attention_metadata(positions)
        with parallelism_context.activate_spmd():
            model(
                tokens,
                positions=positions,
                attention_metadata=attention_metadata,
            ).sum().backward()
        for weight in shared_factors:
            assert weight.grad is not None
            self.assertEqual(weight.grad.placements, weight.placements)
        clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        ep_group = edp_mesh["ep"].get_group()
        for weight in shared_factors:
            local_weight = weight.to_local()
            ep_replicas = [
                torch.empty_like(local_weight) for _ in range(edp_mesh["ep"].size())
            ]
            dist.all_gather(ep_replicas, local_weight, group=ep_group)
            for replica in ep_replicas[1:]:
                self.assertEqual(replica, ep_replicas[0])


class TestLinearStackingDistributed(DTensorTestBase):
    """Distributed coverage for stacked FFNs and ordinary linear weights."""

    @property
    def world_size(self):
        return 4

    @with_comms
    def test_w13_shards_dim_one(self):
        from torchtitan.models.llama3 import build_model_config
        from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter

        config = build_model_config("debugmodel", parallelism=ParallelismConfig())
        model = config.build().to(self.device_type)
        dp_mesh = init_device_mesh(self.device_type, (self.world_size,))
        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
        )

        w13 = model.layers["0"].feed_forward.w13
        self.assertIsInstance(w13, Linear)
        shard_dims = {
            placement.dim
            for placement in w13.weight.placements
            if isinstance(placement, Shard)
        }
        self.assertEqual(shard_dims, {1})
        state_dict = model.state_dict()
        self.assertEqual(
            state_dict["layers.0.feed_forward.w13.weight"].shape,
            (2, 768, 256),
        )

        adapter = Llama3StateDictAdapter(config, hf_assets_path=None)
        hf_state_dict = adapter.to_hf(state_dict)
        gate = hf_state_dict["model.layers.0.mlp.gate_proj.weight"]
        gate_shard_dims = {
            placement.dim
            for placement in gate.placements
            if isinstance(placement, Shard)
        }
        self.assertEqual(gate.shape, (768, 256))
        self.assertEqual(gate_shard_dims, {0})

        state_dict = adapter.from_hf(hf_state_dict)
        restored_w13 = state_dict["layers.0.feed_forward.w13.weight"]
        restored_shard_dims = {
            placement.dim
            for placement in restored_w13.placements
            if isinstance(placement, Shard)
        }
        self.assertEqual(restored_w13.shape, (2, 768, 256))
        self.assertEqual(restored_shard_dims, {1})
        model.load_state_dict(state_dict)

    @with_comms
    def test_tp_fsdp_initializes_gate_and_up_separately(self):
        from torchtitan.models.common.config_utils import fused_gate_up_param_init
        from torchtitan.models.llama3 import build_model_config

        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=2,
            pp=1,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=True,
        )
        parallelism_context.build_mesh()
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)

        sharded_config = build_model_config(
            "debugmodel",
            parallelism=ParallelismConfig(
                tensor_parallel_degree=2,
                enable_sequence_parallel=True,
            ),
        )
        sharded_config.layers[0].feed_forward.w13.param_init = fused_gate_up_param_init(
            {"weight": lambda tensor: torch.nn.init.constant_(tensor, 1)},
            {"weight": lambda tensor: torch.nn.init.constant_(tensor, 3)},
        )
        with torch.device("meta"):
            sharded = sharded_config.build()
        sharded._parallelize(parallelism_context)
        apply_fsdp_to_decoder(
            sharded,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
            dp_mesh_dims=dp_mesh_dims,
        )
        sharded.to_empty(device=self.device_type)
        sharded.layers["0"].feed_forward.w13.init_states()

        actual_w13 = sharded.layers["0"].feed_forward.w13.weight.full_tensor()
        torch.testing.assert_close(actual_w13[0], torch.ones_like(actual_w13[0]))
        torch.testing.assert_close(actual_w13[1], 3 * torch.ones_like(actual_w13[1]))

        state_dict = sharded.state_dict()
        self.assertEqual(
            state_dict["layers.0.feed_forward.w13.weight"].shape, (2, 768, 256)
        )
        sharded.load_state_dict(state_dict)

    @with_comms
    def test_deepseek_v4_tp_keeps_attention_sink_two_dimensional(self):
        from torchtitan.models.deepseek_v4 import build_model_config

        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=2,
            pp=1,
            ep=2,
            world_size=self.world_size,
            enable_sequence_parallel=True,
        )
        parallelism_context.build_mesh()
        config = build_model_config(
            "debugmodel",
            parallelism=ParallelismConfig(
                tensor_parallel_degree=2,
                expert_parallel_degree=2,
                enable_sequence_parallel=True,
            ),
        )
        model = config.build().to(self.device_type)

        model._parallelize(parallelism_context)

        self.assertEqual(model.layers["0"].attention.attn_sink.weight.ndim, 2)

    @with_comms
    def test_qwen3_tied_hf_state_dict_loads_after_fsdp(self):
        from torchtitan.models.qwen3 import build_model_config
        from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

        config = build_model_config("debugmodel", parallelism=ParallelismConfig())
        model = config.build().to(self.device_type)
        model.init_states()
        dp_mesh = init_device_mesh(self.device_type, (self.world_size,))
        apply_fsdp_to_decoder(
            model,
            dp_mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
        )

        adapter = Qwen3StateDictAdapter(config, hf_assets_path=None)
        state_dict = adapter.from_hf(adapter.to_hf(model.state_dict()))
        self.assertEqual(state_dict["tok_embeddings.weight"].ndim, 2)
        self.assertEqual(state_dict["lm_head.weight"].ndim, 2)
        model.load_state_dict(state_dict)


if __name__ == "__main__":
    unittest.main()
