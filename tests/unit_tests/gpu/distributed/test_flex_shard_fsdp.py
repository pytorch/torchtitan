# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``parallelism.storage_sharding=FlexShardConfig()`` against FSDP2, bit for bit."""

from itertools import product

import pytest
import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optim import GradientClipper
from torchtitan.config import PrecisionConfig
from torchtitan.config.configs import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.storage_sharding import (
    FlexShardConfig,
    FullyShardConfig,
    StorageShardingConfig,
)
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.models.llama3 import build_model_config as build_llama3_config
from torchtitan.models.muse_spark import build_model_config as build_muse_spark_config
from torchtitan.models.qwen3 import build_model_config as build_qwen3_config

flex_shard = pytest.importorskip("flex_shard")

pytestmark = pytest.mark.multi_gpu

_SEQ_LEN = 128


def _use_storage_sharding(
    parallelism: ParallelismConfig, parallelism_context: ParallelismContext
) -> None:
    # Both backends shard over one context's meshes: a second context would
    # build new ones, which FSDP2's mesh check rejects. So before each model
    # shards or trains, the context takes its storage sharding config, as
    # from_config does.
    parallelism_context.storage_sharding = parallelism.storage_sharding


def _build_tied_llama3_config(flavor: str, **kwargs):
    """Llama 3 ``<flavor>_tied``: ``flavor`` with lm_head's weight shared with
    tok_embeddings, set up as the tied Llama 3 flavors (1B, 3B) do."""
    model_config = build_llama3_config(flavor.removesuffix("_tied"), **kwargs)
    model_config.enable_weight_tying = True
    model_config.tok_embeddings.param_init = {"weight": skip_param_init}
    return model_config


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class TestFlexShardDecoder(DTensorTestBase):
    @property
    def world_size(self) -> int:
        # Sums of four values make the reduction order observable.
        return 4

    @with_comms
    def test_low_precision_grad_norm_matches_dtensor(self):
        """Catch low-precision power/reduction rounding and FP16 overflow."""
        from flex_shard.custom_placements import Shard as FlexShard

        mesh = init_device_mesh(
            self.device_type, (2, 2), mesh_dim_names=("edp_shard", "ep")
        )
        mesh._flatten("loss_mesh")
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            model = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(
                        torch.zeros(2, size, device=self.device_type, dtype=dtype)
                    )
                    for size in (8, 6)
                ]
            )
            for parameter in model:
                flex_shard.set_global_layout(
                    parameter,
                    flex_shard.GlobalLayout(
                        (4, parameter.shape[1]),
                        ((2 * mesh.get_local_rank("ep"), 0),),
                        ((0, 0),),
                        (tuple(parameter.shape),),
                    ),
                )
            flex_shard.flex_shard(
                model,
                buckets=[
                    flex_shard.BucketSpec(
                        ["*"],
                        mesh=mesh["edp_shard"],
                        placement_fn=lambda params, _: {
                            name: (FlexShard(1),) for name, _ in params
                        },
                        mp_policy=flex_shard.MixedPrecisionPolicy(
                            param_dtype=dtype, reduce_dtype=dtype
                        ),
                    )
                ],
            )
            parameters = list(model.parameters())
            generator = torch.Generator().manual_seed(41 + self.rank)
            grads = [
                (torch.randn(size, generator=generator).to(dtype) * 30)
                .reshape(parameter.shape)
                .to(self.device_type)
                for size, parameter in zip((8, 6), parameters, strict=True)
            ]
            for foreach, norm_type, max_norm in product(
                (False, True), (2.0, 3.0, float("inf")), (0.75, 1e9)
            ):
                reference = [
                    torch.nn.Parameter(
                        DTensor.from_local(
                            torch.zeros_like(grad), mesh, [Shard(1), Shard(0)]
                        )
                    )
                    for grad in grads
                ]
                for parameter, native_parameter, grad in zip(
                    parameters, reference, grads, strict=True
                ):
                    parameter.grad = grad.clone()
                    native_parameter.grad = DTensor.from_local(
                        grad.clone(), mesh, [Shard(1), Shard(0)]
                    )
                expected = FullyShardConfig().clip_grad_norm_(
                    reference,
                    max_norm,
                    norm_type=norm_type,
                    foreach=foreach,
                    edp_mesh=mesh,
                    pp_mesh=None,
                )
                actual = FlexShardConfig().clip_grad_norm_(
                    parameters,
                    max_norm,
                    norm_type=norm_type,
                    foreach=foreach,
                    edp_mesh=mesh,
                    pp_mesh=None,
                )
                self.assertEqual(actual.dtype, expected.dtype)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for parameter, native_parameter in zip(
                    parameters, reference, strict=True
                ):
                    torch.testing.assert_close(
                        parameter.grad,
                        native_parameter.grad.to_local(),
                        rtol=0,
                        atol=0,
                    )

    def _build(
        self,
        build_config,
        flavor: str,
        storage_sharding: StorageShardingConfig,
        parallelism_context: ParallelismContext,
    ):
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=self.world_size,
            expert_parallel_degree=parallelism_context.ep,
            storage_sharding=storage_sharding,
        )
        model_config = build_config(
            flavor,
            parallelism=parallelism,
            seq_len=_SEQ_LEN,
            attn_backend="flex",
        )
        _use_storage_sharding(parallelism, parallelism_context)
        with parallelism_context.activate_spmd(), torch.device("meta"):
            model = model_config.build()
        model = model.parallelize(
            parallelism_context=parallelism_context,
            precision=PrecisionConfig(),
            parallelism=parallelism,
            local_compile=LocalCompileConfig(),
            activation_remat=None,
            dump_folder="",
        )
        dist_utils.set_determinism(
            parallelism_context,
            torch.device(self.device_type),
            DebugConfig(seed=0),
            distinct_seed_mesh_axes=[],
        )
        with parallelism_context.activate_spmd():
            model.to_empty(device=self.device_type)
            with torch.no_grad():
                model.init_weights(buffer_device=None)
        return model, model_config, parallelism, parallelism_context

    def _assert_initialized_as_one_device(
        self, model, model_config, parallelism, parallelism_context, context
    ) -> None:
        # One device's model, initialized from the same seed.
        del parallelism
        with parallelism_context.activate_spmd(), torch.device("meta"):
            reference = model_config.build()
        dist_utils.set_determinism(
            parallelism_context,
            torch.device(self.device_type),
            DebugConfig(seed=0),
            distinct_seed_mesh_axes=[],
        )
        with parallelism_context.activate_spmd():
            reference.to_empty(device=self.device_type)
            with torch.no_grad():
                reference.init_weights(buffer_device=None)
        full_params = dict(reference.named_parameters())
        for fqn, param in model.named_parameters():
            (placement,) = flex_shard.get_placements(param)
            expected = full_params[fqn]
            mesh = parallelism_context.get_mesh("dp_shard")
            if parallelism_context.ep > 1 and ".routed_experts." in fqn:
                # EP splits the experts, and edp_shard shards each EP rank's part.
                # A parameter all experts share, e.g. output_postprocess's, is
                # whole on each EP rank.
                if ".output_postprocess." not in fqn:
                    ep_mesh = parallelism_context.get_mesh("ep")
                    expected = expected.chunk(ep_mesh.size())[ep_mesh.get_local_rank()]
                mesh = parallelism_context.get_mesh("edp_shard")
            expected = expected.chunk(mesh.size(), placement.dim)
            self.assertTrue(
                torch.equal(param, expected[mesh.get_local_rank()]),
                msg=f"{context} init {fqn}",
            )

    def _train(
        self, model, model_config, parallelism, parallelism_context, microbatches
    ):
        _use_storage_sharding(parallelism, parallelism_context)
        gradient_clipper = GradientClipper.Config().build()
        optim = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
        # One packed sequence per microbatch, as the data loader produces.
        positions = torch.arange(_SEQ_LEN, device=self.device_type)
        history = []
        for step in range(3):
            losses = []
            for microbatch in range(microbatches):
                generator = torch.Generator().manual_seed(
                    1000 * step + 10 * microbatch + self.rank
                )
                tokens, labels = (
                    torch.randint(
                        model_config.vocab_size, (_SEQ_LEN,), generator=generator
                    ).to(self.device_type)
                    for _ in range(2)
                )
                inputs, labels, model_kwargs, _ = model.preprocess_inputs(
                    {"input": tokens, "labels": labels, "positions": positions},
                    parallelism_context=parallelism_context,
                    parallelism=parallelism,
                    # The trainer's count for MoE load balancing, without padding.
                    global_routing_token_counts=torch.tensor(
                        [_SEQ_LEN * self.world_size * microbatches],
                        device=self.device_type,
                    ),
                )
                with parallelism_context.activate_spmd():
                    logits = model(inputs, **model_kwargs)
                    loss = F.cross_entropy(logits.float(), labels)
                    with spmd.no_typecheck():
                        loss.backward()
                losses.append(loss.detach())
            grad_norm = gradient_clipper.clip_grad_norm_(
                list(model.parameters()), 1.0, parallelism_context=parallelism_context
            )
            grads = {
                fqn: _local(param.grad).clone()
                for fqn, param in model.named_parameters()
                if param.grad is not None
            }
            optim.step()
            optim.zero_grad()
            history.append((losses, grad_norm, grads, self._local_params(model)))
        return history

    def _local_params(self, model) -> dict[str, torch.Tensor]:
        return {
            fqn: _local(param).detach().clone()
            for fqn, param in model.named_parameters()
        }

    def _assert_equal_tensors(self, expected, actual, context: str) -> None:
        self.assertEqual(list(expected), list(actual), msg=context)
        for fqn, expected_tensor in expected.items():
            self.assertTrue(
                torch.equal(expected_tensor, actual[fqn]), msg=f"{context} {fqn}"
            )

    def _check_matches_fsdp2(self, *, ep: int, cases) -> None:
        # One context, as in training: both backends shard over its meshes.
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=ep,
            world_size=self.world_size,
            enable_sequence_parallel=False,
        )
        for (build_config, flavor), reshard_after_forward, microbatches in cases:
            context = (
                f"{flavor} "
                f"reshard_after_forward={reshard_after_forward} "
                f"microbatches={microbatches}"
            )
            fsdp2, *fsdp2_setup = self._build(
                build_config,
                flavor,
                FullyShardConfig(reshard_after_forward=reshard_after_forward),
                parallelism_context,
            )
            flex, *flex_setup = self._build(
                build_config,
                flavor,
                FlexShardConfig(reshard_after_forward=reshard_after_forward),
                parallelism_context,
            )
            for fqn, param in flex.named_parameters():
                self.assertTrue(flex_shard.is_flex_shard_param(param), msg=fqn)
            self._assert_initialized_as_one_device(flex, *flex_setup, context)
            # Each of FSDP2's DTensor shards draws its own random values, so
            # start FlexShard from FSDP2's parameters.
            flex_params = dict(flex.named_parameters())
            with torch.no_grad():
                for fqn, param in fsdp2.named_parameters():
                    flex_params[fqn].copy_(_local(param))
            expected_history = self._train(fsdp2, *fsdp2_setup, microbatches)
            actual_history = self._train(flex, *flex_setup, microbatches)
            for step, (expected, actual) in enumerate(
                zip(expected_history, actual_history, strict=True)
            ):
                step_context = f"{context} step {step}"
                for expected_loss, actual_loss in zip(
                    expected[0], actual[0], strict=True
                ):
                    self.assertTrue(
                        torch.equal(expected_loss, actual_loss),
                        msg=f"{step_context} loss",
                    )
                self.assertTrue(
                    torch.equal(expected[1], actual[1]), msg=f"{step_context} grad norm"
                )
                self._assert_equal_tensors(
                    expected[2], actual[2], f"{step_context} grad"
                )
                self._assert_equal_tensors(
                    expected[3], actual[3], f"{step_context} param"
                )

    @with_comms
    def test_matches_fsdp2(self):
        # Two microbatches cover one, and the reshard policy doesn't depend on
        # the model.
        self._check_matches_fsdp2(
            ep=1,
            cases=[
                ((build_llama3_config, "debugmodel"), "default", 2),
                ((build_qwen3_config, "debugmodel_moe"), "always", 2),
                ((_build_tied_llama3_config, "debugmodel_tied"), "default", 2),
            ],
        )

    @with_comms
    def test_matches_fsdp2_with_expert_parallelism(self):
        # Each MoE block's routed experts shard over edp_shard (dp_shard / ep
        # ranks) within each EP rank's experts, and the rest over dp_shard.
        self._check_matches_fsdp2(
            ep=2,
            cases=product(
                [(build_qwen3_config, "debugmodel_moe")], ["default"], (1, 2)
            ),
        )

    @with_comms
    def test_matches_fsdp2_for_muse_spark_with_expert_parallelism(self):
        # Muse Spark's routed experts end in output_postprocess, a norm whose
        # weight all experts share: whole on each EP rank, with a grad from its
        # experts' tokens only, which is summed over ep.
        self._check_matches_fsdp2(
            ep=2,
            cases=product(
                [(build_muse_spark_config, "debugmodel")], ["default"], (1, 2)
            ),
        )
