# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``parallelism.storage_sharding=FlexShardConfig()`` against FSDP2, bit for bit."""

import copy
import gc
import os
from contextlib import nullcontext
from itertools import product
from typing import Any, cast, Literal
from unittest.mock import patch

import pytest
import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.distributed.distributed_c10d as c10d
import torch.nn as nn
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torch.testing._internal.distributed.checkpoint_utils import with_temp_dir

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import AdamW, GradientClipper, OptimizersContainer
from torchtitan.config import PrecisionConfig
from torchtitan.config.configs import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import ContextParallelTransform
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.accelerator_graph import (
    accelerator_graph_teardown,
    NUM_ACCELERATOR_GRAPH_WARMUP_STEPS,
    wrap_fwd_bwd_with_accelerator_graph,
    wrap_with_accelerator_graph,
)
from torchtitan.distributed.fsdp import post_validate_fsdp_for_accelerator_graph
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.storage_sharding import (
    FlexShardConfig,
    FullyShardConfig,
    StorageShardingConfig,
)
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
)
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.models.deepseek_v3 import build_model_config as build_deepseek_v3_config
from torchtitan.models.llama3 import build_model_config as build_llama3_config
from torchtitan.models.muse_spark import build_model_config as build_muse_spark_config
from torchtitan.models.qwen3 import build_model_config as build_qwen3_config

flex_shard = pytest.importorskip("flex_shard")

pytestmark = pytest.mark.multi_gpu

# Tokens per cp rank: CP's flex attention needs a 128-token block on each.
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


class _CallCounter:
    """Counts the calls to ``fn``. ``Mock(wraps=fn)`` would also keep each
    call's arguments, here every reduce-scatter's buffers, alive until the test
    ends, which runs CI's GPUs out of memory."""

    def __init__(self, fn) -> None:
        self.fn = fn
        self.call_count = 0

    def __call__(self, *args, **kwargs):
        self.call_count += 1
        return self.fn(*args, **kwargs)


class _HiddenStates(nn.Module):
    """A decoder whose forward skips lm_head, as with ChunkedLossWrapper."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


@instantiate_parametrized_tests
class TestFlexShardDecoder(DTensorTestBase):
    @property
    def world_size(self) -> int:
        # Sums of four values make the reduction order observable.
        return 4

    def _build(
        self,
        build_config,
        flavor: str,
        storage_sharding: StorageShardingConfig,
        parallelism_context: ParallelismContext,
    ):
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=parallelism_context.dp_shard,
            tensor_parallel_degree=parallelism_context.tp,
            enable_sequence_parallel=parallelism_context.enable_sequence_parallel,
            context_parallel_degree=parallelism_context.cp,
            expert_parallel_degree=parallelism_context.ep,
            storage_sharding=storage_sharding,
        )
        model_config = build_config(
            flavor,
            parallelism=parallelism,
            seq_len=_SEQ_LEN * parallelism_context.cp,
            attn_backend="flex",
        )
        if parallelism_context.cp_enabled:
            # As the CP recipes convert it.
            model_config = ContextParallelTransform(
                inner_attention_map={FlexInnerAttention: AllGatherKVFlexInnerAttention}
            ).transform(model_config)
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
        # Ranks are laid out (dp_shard, cp, tp), and the buckets shard over
        # dp_shard and cp flattened.
        tp = parallelism_context.tp
        tp_rank, bucket_rank = self.rank % tp, self.rank // tp
        for fqn, param in model.named_parameters():
            (placement,) = flex_shard.get_placements(param)
            expected = full_params[fqn]
            if parallelism_context.ep > 1 and ".routed_experts." in fqn:
                # EP splits the experts, and edp_shard shards each EP rank's part.
                # A parameter all experts share, e.g. output_postprocess's, is
                # whole on each EP rank.
                if ".output_postprocess." not in fqn:
                    ep_mesh = parallelism_context.get_mesh("ep")
                    expected = expected.chunk(ep_mesh.size())[ep_mesh.get_local_rank()]
                edp_shard = parallelism_context.get_mesh("edp_shard")
                expected = expected.chunk(edp_shard.size(), placement.dim)
                expected = expected[edp_shard.get_local_rank()]
            else:
                # TP splits a parameter in the dim where its tp rank's shape
                # differs, and the bucket shards that shard.
                for dim, (full, local) in enumerate(
                    zip(expected.shape, flex_shard.get_global_shape(param))
                ):
                    if full != local:
                        expected = expected.chunk(tp, dim)[tp_rank]
                expected = expected.chunk(self.world_size // tp, placement.dim)
                expected = expected[bucket_rank]
            self.assertTrue(torch.equal(param, expected), msg=f"{context} init {fqn}")

    def _train(
        self,
        model,
        model_config,
        parallelism,
        parallelism_context,
        microbatches,
        *,
        optim=None,
        chunked_loss: bool = False,
        validate: bool = False,
        accelerator_graph: Literal["step", "microbatch_group"] | None = None,
    ):
        _use_storage_sharding(parallelism, parallelism_context)
        gradient_clipper = GradientClipper.Config().build()
        if optim is None:
            optim = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
        # Vocab-parallel under TP, as in the recipes.
        loss_config = CrossEntropyLoss.Config(global_vocab_size=model_config.vocab_size)
        if chunked_loss:
            # As the training engine sets it up.
            loss_fn = ChunkedLossWrapper.Config(loss_fn=loss_config).build()
            loss_fn.set_lm_head(model.lm_head)
            model._skip_lm_head = True
        else:
            loss_fn = loss_config.build()
        # Made outside the graphs: a host-to-device copy can't be captured.
        global_loss_token_count = torch.tensor(_SEQ_LEN, device=self.device_type)

        def forward_backward(prepared_microbatches) -> torch.Tensor:
            losses = []
            for inputs, labels, model_kwargs in prepared_microbatches:
                with parallelism_context.activate_spmd():
                    output = model(inputs, **model_kwargs)
                    loss, _ = loss_fn(output, labels, global_loss_token_count)
                    with spmd.no_typecheck():
                        loss.backward()
                losses.append(loss.detach())
            return torch.stack(losses)

        @torch.no_grad()
        def run_validation(inputs, labels, model_kwargs) -> torch.Tensor:
            # As the validator runs it: without grad, then its cleanup.
            with parallelism_context.activate_spmd():
                output = model(inputs, **model_kwargs)
                loss, _ = loss_fn(output, labels, global_loss_token_count)
                post_validate_fsdp_for_accelerator_graph([model])
            return loss

        # As the training engine wraps it: eager warmup calls, one capture,
        # then replays. "step" captures a step's microbatches, and validation
        # in the training graphs' pool, before the training capture. With
        # "microbatch_group", each microbatch is a group, and its graph is
        # replayed for each, accumulating into the existing sharded grads.
        run_forward_backward = forward_backward
        if accelerator_graph == "step":
            run_forward_backward = wrap_fwd_bwd_with_accelerator_graph(
                forward_backward,
                parameters=model.parameters(),
                num_warmup_iterations=NUM_ACCELERATOR_GRAPH_WARMUP_STEPS,
            )
            run_validation = wrap_with_accelerator_graph(
                run_validation, num_warmup_iterations=1
            )
        elif accelerator_graph == "microbatch_group":
            run_group = wrap_with_accelerator_graph(
                forward_backward,
                num_warmup_iterations=NUM_ACCELERATOR_GRAPH_WARMUP_STEPS,
            )

            def run_forward_backward(prepared_microbatches) -> torch.Tensor:
                # A replay overwrites the previous replay's outputs.
                return torch.cat(
                    [
                        run_group([prepared]).clone()
                        for prepared in prepared_microbatches
                    ]
                )

        # One packed sequence per microbatch, as the data loader produces. CP
        # shards it, and the tp and cp ranks of a data-parallel rank share it.
        seq_len = _SEQ_LEN * parallelism_context.cp
        positions = torch.arange(seq_len, device=self.device_type)
        dp_rank = self.rank // (parallelism_context.cp * parallelism_context.tp)
        history = []
        # With graphs: the warmup calls, the capture and at least one replay.
        num_steps = (
            3 if accelerator_graph is None else NUM_ACCELERATOR_GRAPH_WARMUP_STEPS + 2
        )
        for step in range(num_steps):
            losses, prepared_microbatches = [], []
            # A validation step before each training step, as the validator
            # runs it, without grad.
            for microbatch in range(-1 if validate else 0, microbatches):
                generator = torch.Generator().manual_seed(
                    1000 * step + 10 * microbatch + dp_rank
                )
                tokens, labels = (
                    torch.randint(
                        model_config.vocab_size, (seq_len,), generator=generator
                    ).to(self.device_type)
                    for _ in range(2)
                )
                # In the SPMD context, as the trainer does, so that CP shards
                # the inputs.
                with parallelism_context.activate_spmd():
                    inputs, labels, model_kwargs, _ = model.preprocess_inputs(
                        {"input": tokens, "labels": labels, "positions": positions},
                        parallelism_context=parallelism_context,
                        parallelism=parallelism,
                        # The trainer's count for MoE load balancing, without
                        # padding.
                        global_routing_token_counts=torch.tensor(
                            [seq_len * parallelism_context.dp_shard * microbatches],
                            device=self.device_type,
                        ),
                    )
                if microbatch < 0:
                    losses.append(run_validation(inputs, labels, model_kwargs).clone())
                else:
                    prepared_microbatches.append((inputs, labels, model_kwargs))
            losses += list(run_forward_backward(prepared_microbatches).clone())
            grad_norm = gradient_clipper.clip_grad_norm_(
                list(model.parameters()), 1.0, parallelism_context=parallelism_context
            )
            grads = {
                fqn: _local(param.grad).clone()
                for fqn, param in model.named_parameters()
                if param.grad is not None
            }
            optim.step()
            # As the training engine: the per-group graph accumulates into the
            # grads that existed at capture.
            optim.zero_grad(set_to_none=accelerator_graph != "microbatch_group")
            history.append((losses, grad_norm, grads, self._local_params(model)))
        if accelerator_graph is not None:
            accelerator_graph_teardown()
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

    def _check_matches_fsdp2(
        self,
        *,
        ep: int,
        cases,
        tp: int = 1,
        cp: int = 1,
        sequence_parallel: bool = False,
        chunked_loss: bool = False,
        validate: bool = False,
        frozen_decoder: bool = False,
        accelerator_graph: Literal["step", "microbatch_group"] | None = None,
    ) -> None:
        # One context, as in training: both backends shard over its meshes.
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size // (tp * cp),
            cp=cp,
            tp=tp,
            pp=1,
            ep=ep,
            world_size=self.world_size,
            enable_sequence_parallel=sequence_parallel,
        )
        for (build_config, flavor), reshard_after_forward, microbatches in cases:
            context = (
                f"{flavor} "
                f"reshard_after_forward={reshard_after_forward} "
                f"microbatches={microbatches} chunked_loss={chunked_loss} "
                f"validate={validate} frozen_decoder={frozen_decoder} "
                f"accelerator_graph={accelerator_graph}"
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
            if frozen_decoder:
                # Only lm_head trains, e.g. under LoRA on lm_head alone.
                for model in (fsdp2, flex):
                    for fqn, param in model.named_parameters():
                        param.requires_grad_(fqn.startswith("lm_head."))
            histories, num_reduce_scatters = [], []
            for model, setup in ((fsdp2, fsdp2_setup), (flex, flex_setup)):
                # FSDP2 calls dist.reduce_scatter_single, and FlexShard
                # dist.reduce_scatter_tensor, which calls c10d's.
                reduce_scatter = _CallCounter(c10d.reduce_scatter_single)
                with patch.object(
                    c10d, "reduce_scatter_single", reduce_scatter
                ), patch.object(dist, "reduce_scatter_single", reduce_scatter):
                    histories.append(
                        self._train(
                            model,
                            *setup,
                            microbatches,
                            chunked_loss=chunked_loss,
                            validate=validate,
                            accelerator_graph=accelerator_graph,
                        )
                    )
                num_reduce_scatters.append(reduce_scatter.call_count)
            # Grads are grouped into reduce-scatters as FSDP2 groups them, e.g.
            # ChunkedLossWrapper's lm_head grads of all chunks into one, which
            # values can't show when the sums are exact. The first check makes
            # sure the patches see the reduce-scatters, which a shard group of
            # one rank skips.
            if self.world_size // tp > 1:
                self.assertGreater(num_reduce_scatters[0], 0, msg=context)
            self.assertEqual(
                num_reduce_scatters[0],
                num_reduce_scatters[1],
                msg=f"{context} reduce-scatters",
            )
            expected_history, actual_history = histories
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
            # Free this case's models and histories before the next case builds
            # its own, so that the cases' memory doesn't add up on CI's GPUs.
            del fsdp2, flex, model, histories, expected_history, actual_history
            del fsdp2_setup, flex_setup, setup, flex_params, expected, actual
            gc.collect()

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
    def test_matches_fsdp2_with_chunked_loss(self):
        # ChunkedLossWrapper, the recipes' loss, runs lm_head on its own on each
        # chunk, with a backward each. lm_head's bucket keeps its grads on the
        # unsharded parameters across the chunks, as FSDP2's group does, and
        # reduce-scatters them at the last chunk. With tied weights, the bucket
        # is also tok_embeddings'. A validation step before each training step
        # runs the chunks without grad.
        self._check_matches_fsdp2(
            ep=1,
            cases=[
                ((build_llama3_config, "debugmodel"), "default", 2),
                ((build_qwen3_config, "debugmodel_moe"), "always", 2),
                ((_build_tied_llama3_config, "debugmodel_tied"), "default", 2),
            ],
            chunked_loss=True,
            validate=True,
        )

    @with_comms
    def test_matches_fsdp2_with_chunked_loss_and_frozen_decoder(self):
        # With only lm_head trainable, the chunks' inputs need no grad, so no
        # decoder backward follows, and the last chunk's backward finishes the
        # step.
        self._check_matches_fsdp2(
            ep=1,
            cases=[((build_llama3_config, "debugmodel"), "default", 2)],
            chunked_loss=True,
            frozen_decoder=True,
        )

    @with_comms
    def test_chunked_loss_with_lm_head_in_two_buckets(self):
        # FlexShard assigns buckets by parameter, so lm_head's weight and bias
        # can be in two buckets, which FSDP2's groups can't. Both hook lm_head,
        # so its methods act on both: ChunkedLossWrapper keeps them gathered
        # with their grads across the chunks, and each reduce-scatters once, at
        # the last chunk.
        from flex_shard.custom_placements import per_param_placements

        mesh = init_device_mesh(self.device_type, (self.world_size,))
        torch.manual_seed(0)
        reference = _HiddenStates().to(self.device_type)
        model = copy.deepcopy(reference)
        flex_shard.flex_shard(
            model,
            buckets=[
                flex_shard.BucketSpec(
                    patterns,
                    placement_fn=per_param_placements,
                    mesh=mesh,
                )
                for patterns in (["body.*"], ["lm_head.weight"], ["lm_head.bias"])
            ],
        )
        self.assertIsInstance(model.lm_head, flex_shard.FlexShardModule)
        # Every rank trains on the same tokens, so the grads, averaged over
        # ranks, are one device's.
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(16, 8, generator=generator).to(self.device_type)
        labels = torch.randint(32, (16,), generator=generator).to(self.device_type)

        def train(module: nn.Module) -> None:
            loss_fn = ChunkedLossWrapper.Config(num_chunks=4).build()
            loss_fn.set_lm_head(module.lm_head)
            for _ in range(2):
                loss, _ = loss_fn(module(x), labels)
                loss.backward()

        train(reference)
        reduce_scatter = _CallCounter(c10d.reduce_scatter_single)
        with patch.object(c10d, "reduce_scatter_single", reduce_scatter):
            train(model)
        # One per bucket and step.
        self.assertEqual(reduce_scatter.call_count, 2 * 3)
        reference_params = dict(reference.named_parameters())
        for fqn, param in model.named_parameters():
            expected = reference_params[fqn].grad.chunk(self.world_size)[self.rank]
            self.assertEqual(param.grad, expected, msg=fqn)

    @with_comms
    def test_matches_fsdp2_with_accelerator_graphs(self):
        # As the recipes train by default: in accelerator graphs, with
        # ChunkedLossWrapper, whose per-chunk backwards run inside the graph,
        # and with a validation graph in the same pool. EP stays 1: graphs
        # under EP need HybridEP, and FlexShard under EP supports only the
        # all-to-all dispatcher.
        self._check_matches_fsdp2(
            ep=1,
            cases=product(
                (
                    (build_llama3_config, "debugmodel"),
                    (build_qwen3_config, "debugmodel_moe"),
                ),
                ("default",),
                (1, 2),
            ),
            chunked_loss=True,
            validate=True,
            accelerator_graph="step",
        )

    @with_comms
    def test_matches_fsdp2_with_accelerator_graph_per_microbatch_group(self):
        # training.accelerator_graph_per_microbatch_group: each replay
        # reduce-scatters its microbatch's grads and adds them to the sharded
        # grads in place.
        self._check_matches_fsdp2(
            ep=1,
            cases=product(
                (
                    (build_llama3_config, "debugmodel"),
                    (build_qwen3_config, "debugmodel_moe"),
                ),
                ("default",),
                (2,),
            ),
            chunked_loss=True,
            accelerator_graph="microbatch_group",
        )

    @with_comms
    def test_matches_fsdp2_with_expert_parallelism(self):
        # Each MoE block's routed experts shard over edp_shard (dp_shard / ep
        # ranks) within each EP rank's experts, and the rest over dp_shard. The
        # loss is ChunkedLossWrapper's, as in the Qwen3 MoE recipes.
        self._check_matches_fsdp2(
            ep=2,
            cases=product(
                [(build_qwen3_config, "debugmodel_moe")], ("default", "always"), (1, 2)
            ),
            chunked_loss=True,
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

    @with_comms
    def test_matches_fsdp2_for_deepseek_v3(self):
        # DeepSeek V3 without MTP layers shards through Decoder._apply_fsdp, as
        # the other decoders do. Its debug model adds MLA attention, a dense
        # first block before the MoE blocks, and shared experts next to the
        # routed ones. The loss is ChunkedLossWrapper's, as in its recipes.
        self._check_matches_fsdp2(
            ep=2,
            cases=product(
                [(build_deepseek_v3_config, "debugmodel")], ("default",), (1, 2)
            ),
            chunked_loss=True,
        )

    @with_comms
    def test_matches_fsdp2_with_tensor_parallelism(self):
        # TP splits a parameter in one dim, which the bucket shards within each
        # tp rank's shard when it is the bucket's dim too. Under sequence
        # parallelism, the norm weights are typed R on tp, as are Qwen3's QK
        # norms and router: each tp rank's grad is partial, and both backends
        # all-reduce it over tp before the reduce-scatter. The grad norm reduces
        # over dp_shard, then tp. Qwen3 MoE needs ep >= tp, and the experts'
        # norm reduces over edp_shard, then ep.
        self._check_matches_fsdp2(
            ep=2,
            tp=2,
            sequence_parallel=True,
            cases=product(
                (
                    (build_llama3_config, "debugmodel"),
                    (build_qwen3_config, "debugmodel_moe"),
                ),
                ("default",),
                (1, 2),
            ),
            chunked_loss=True,
        )

    @with_comms
    def test_matches_fsdp2_with_tensor_parallelism_without_sequence_parallelism(
        self,
    ):
        # Without sequence parallelism, the norm weights are typed I on tp: each
        # tp rank computes their whole grad, so neither backend all-reduces it.
        self._check_matches_fsdp2(
            ep=1,
            tp=2,
            cases=product([(build_llama3_config, "debugmodel")], ("default",), (1, 2)),
        )

    @with_comms
    def test_matches_fsdp2_with_tensor_and_context_parallelism(self):
        # Needs 4 ranks. The buckets shard over dp_shard and cp, flattened, and
        # the grad norm of the dense parameters reduces over that mesh, then tp.
        self._check_matches_fsdp2(
            ep=1,
            tp=2,
            cp=2,
            cases=product([(build_llama3_config, "debugmodel")], ("default",), (1,)),
        )

    @with_comms
    def test_matches_fsdp2_with_context_parallelism(self):
        # Each cp rank's grads cover its own tokens. FSDP2 sums them in its
        # reduce-scatter over dp_shard and cp, flattened into one axis, and so
        # do FlexShard's buckets. Qwen3's routed experts shard over it too.
        self._check_matches_fsdp2(
            ep=1,
            cp=2,
            cases=product(
                (
                    (build_llama3_config, "debugmodel"),
                    (build_qwen3_config, "debugmodel_moe"),
                ),
                ("default",),
                (1, 2),
            ),
        )

    @with_comms
    @with_temp_dir
    @parametrize("tp", [1, 2])
    def test_checkpoints_match_fsdp2(self, tp: int):
        # FlexShard loads FSDP2's checkpoint of the model and its AdamW states,
        # and saves it again chunk for chunk and bit for bit, also as a bf16
        # export. With ep=2, the routed experts are split over ep, then over
        # edp_shard. With tp=2, TP splits the dense parameters in dim 0 or 1,
        # and the buckets shard each tp rank's part. Under sequence
        # parallelism, the norm weights are replicated over tp, so both
        # backends save each of their chunks once.
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size // tp,
            cp=1,
            tp=tp,
            pp=1,
            ep=2,
            world_size=self.world_size,
            enable_sequence_parallel=tp > 1,
        )

        def build(storage_sharding, folder, **config):
            model, *setup = self._build(
                build_qwen3_config,
                "debugmodel_moe",
                storage_sharding,
                parallelism_context,
            )
            optimizers = OptimizersContainer(
                OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=".*", lr=1e-3)]
                ),
                model_parts=[model],
            )
            # As Optim does.
            storage_sharding.declare_optimizer_state_layouts(
                optimizers.optimizers, model_parts=[model]
            )
            checkpointer = CheckpointManager(
                CheckpointManager.Config(
                    folder=folder,
                    interval=1,
                    keep_latest_k=0,
                    export_dtype="bfloat16",
                    **config,
                ),
                model_parts=[model],
                optimizers=optimizers,
                lr_schedulers=cast(Any, None),
                ema=None,
                extra_states={},
                sd_adapter=None,
                base_folder=self.temp_dir,
            )
            return model, setup, optimizers, checkpointer

        model, setup, optimizers, checkpointer = build(FullyShardConfig(), "fsdp2")
        self._train(model, *setup, 1, optim=optimizers)
        checkpointer.save(3)
        checkpointer.save(3, last_step=True)
        checkpointer.close()

        # FlexShard's own initialization differs from FSDP2's, so only a load
        # gives it FSDP2's values.
        flex, _, flex_optimizers, checkpointer = build(
            FlexShardConfig(),
            "flex",
            initial_load_path=os.path.join(self.temp_dir, "fsdp2", "step-3"),
            initial_load_model_only=False,
        )
        self.assertTrue(checkpointer.load())
        # Saving again gives the same checkpoint even if ranks swapped their
        # shards, so check that each rank loaded FSDP2's.
        self._assert_equal_tensors(
            self._local_params(model), self._local_params(flex), "loaded param"
        )
        self._assert_equal_tensors(
            self._optimizer_states(model, optimizers),
            self._optimizer_states(flex, flex_optimizers),
            "loaded AdamW state",
        )
        checkpointer.save(3)
        checkpointer.save(3, last_step=True)
        checkpointer.close()
        for checkpoint in ("step-3", os.path.join("exports", "step-3")):
            self._assert_equal_checkpoints(
                os.path.join(self.temp_dir, "fsdp2", checkpoint),
                os.path.join(self.temp_dir, "flex", checkpoint),
            )

    def _optimizer_states(self, model, optimizers) -> dict[str, torch.Tensor]:
        states = {p: s for o in optimizers.optimizers for p, s in o.state.items()}
        return {
            f"{fqn} {name}": _local(value)
            for fqn, param in model.named_parameters()
            for name, value in states[param].items()
        }

    def _check_hf_loads_match_fsdp2(self, *, ep: int, cases, tp: int = 1) -> None:
        # For each case, FSDP2 trains three steps and exports a Hugging Face
        # checkpoint. A fresh FlexShard model, from its own initialization,
        # loads it, with groups of at most group_bytes (None: the default), and
        # each shard must equal its box of the exported parameters.
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size // tp,
            cp=1,
            tp=tp,
            pp=1,
            ep=ep,
            world_size=self.world_size,
            enable_sequence_parallel=tp > 1,
        )

        def build(build_config, flavor, storage_sharding, folder, **config):
            model, *setup = self._build(
                build_config, flavor, storage_sharding, parallelism_context
            )
            checkpointer = CheckpointManager(
                CheckpointManager.Config(folder=os.path.join(flavor, folder), **config),
                model_parts=[model],
                optimizers=cast(Any, None),
                lr_schedulers=cast(Any, None),
                ema=None,
                extra_states={},
                sd_adapter=type(model).state_dict_adapter_cls(model.config, None),
                base_folder=self.temp_dir,
            )
            return model, setup, checkpointer

        for (build_config, flavor), group_bytes in cases:
            fsdp2, setup, export = build(
                build_config,
                flavor,
                FullyShardConfig(),
                "fsdp2",
                last_save_in_hf=True,
            )
            self._train(fsdp2, *setup, 1)
            export.save(3, last_step=True)
            export.close()
            flex, _, checkpointer = build(
                build_config,
                flavor,
                FlexShardConfig(),
                "flex",
                initial_load_path=os.path.join(
                    self.temp_dir, flavor, "fsdp2", "exports", "step-3"
                ),
                initial_load_in_hf=True,
            )
            with (
                patch(
                    "torchtitan.components.checkpointer.local_shards._HF_LOAD_GROUP_BYTES",
                    group_bytes,
                )
                if group_bytes is not None
                else nullcontext(),
                patch.object(dcp, "load", wraps=dcp.load) as load,
            ):
                self.assertTrue(checkpointer.load())
            checkpointer.close()
            # One rank reads each Hugging Face tensor.
            reads: list[Any] = [None] * self.world_size
            dist.all_gather_object(
                reads, [key for call in load.call_args_list for key in call.args[0]]
            )
            read_keys = [key for keys in reads for key in keys]
            self.assertEqual(len(read_keys), len(set(read_keys)), msg=f"{flavor} reads")
            exported = {
                fqn: cast(DTensor, param).full_tensor()
                for fqn, param in fsdp2.named_parameters()
            }
            layouts = flex_shard.get_flex_shard_global_layouts(flex)
            mismatches = [
                fqn
                for fqn, param in flex.named_parameters()
                if not all(
                    torch.equal(
                        param[_box(local_offset, size)],
                        exported[fqn][_box(global_offset, size)],
                    )
                    for global_offset, local_offset, size in zip(
                        layouts[fqn].global_offsets,
                        layouts[fqn].local_offsets,
                        layouts[fqn].local_sizes,
                        strict=True,
                    )
                )
            ]
            # Fail on every rank together. Otherwise a rank whose shards match
            # would wait in the next case's collectives for one that failed.
            all_mismatches: list[Any] = [None] * self.world_size
            dist.all_gather_object(all_mismatches, mismatches)
            self.assertFalse(
                any(all_mismatches),
                msg=f"{flavor} FlexShard shards, by rank: {all_mismatches}",
            )

    @with_comms
    @with_temp_dir
    @parametrize("tp", [1, 2])
    def test_hf_loads_match_fsdp2(self, tp: int):
        # Llama 3 splits the packed QKV and the stacked w13, and permutes the
        # query and key rows for rotary embeddings. The plain debug model loads
        # in one group. With tied weights, to_hf gives no tensor for lm_head's
        # weight, whose shard tok_embeddings' Hugging Face tensor fills. Each of
        # its parameters loads alone, so a conversion that needs another
        # parameter fails, as it would across the groups of a larger model. TP
        # splits wo and w2 in their last dim, so each shard holds columns of its
        # rows of o_proj and down_proj, and the other weights in a leading dim.
        # The buckets then shard each tp rank's part.
        cases = [((build_llama3_config, "debugmodel"), None if tp == 1 else 1)]
        if tp == 1:
            cases.append(((_build_tied_llama3_config, "debugmodel_tied"), 1))
        self._check_hf_loads_match_fsdp2(ep=1, cases=cases, tp=tp)

    @with_comms
    @with_temp_dir
    def test_hf_loads_match_fsdp2_with_expert_parallelism(self):
        # Qwen3 splits the routed experts into one tensor per expert, which
        # ep=2 splits over EP ranks, then edp_shard. Each parameter loads alone.
        self._check_hf_loads_match_fsdp2(
            ep=2, cases=[((build_qwen3_config, "debugmodel_moe"), 1)]
        )

    def _assert_equal_checkpoints(self, expected_dir: str, actual_dir: str) -> None:
        """Assert that two DCP checkpoints hold the same keys, the same chunks
        of full tensors of the same shapes and dtypes, and the same values.

        Rank 0 compares and shares the outcome, so a mismatch fails every rank
        at once instead of leaving the others in a collective.
        """
        error: list[Exception | None] = [None]
        if self.rank == 0:
            key = "keys"
            try:
                metadata = [
                    dcp.FileSystemReader(path).read_metadata().state_dict_metadata
                    for path in (expected_dir, actual_dir)
                ]
                self.assertEqual(sorted(metadata[0]), sorted(metadata[1]))
                for key, expected in metadata[0].items():
                    actual = metadata[1][key]
                    self.assertIs(type(actual), type(expected))
                    if isinstance(expected, TensorStorageMetadata):
                        self.assertEqual(
                            (actual.size, actual.properties.dtype, _chunks(actual)),
                            (
                                expected.size,
                                expected.properties.dtype,
                                _chunks(expected),
                            ),
                        )
                states = []
                for path in (expected_dir, actual_dir):
                    dcp_to_torch_save(path, f"{path}.pt")
                    states.append(torch.load(f"{path}.pt", weights_only=False))
                for key, expected in states[0].items():
                    if isinstance(expected, torch.Tensor):
                        self.assertTrue(torch.equal(expected, states[1][key]))
                    else:
                        self.assertEqual(expected, states[1][key])
            except Exception as e:
                error = [AssertionError(f"{actual_dir} vs {expected_dir}, {key}: {e}")]
        dist.broadcast_object_list(error)
        if error[0] is not None:
            raise error[0]


def _box(offsets, sizes) -> tuple[slice, ...]:
    return tuple(
        slice(offset, offset + size)
        for offset, size in zip(offsets, sizes, strict=True)
    )


def _chunks(
    metadata: TensorStorageMetadata,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """A checkpointed tensor's non-empty chunks as (offsets, sizes) pairs.

    FSDP2 also saves an empty chunk for each rank without data.
    """
    return sorted(
        (tuple(chunk.offsets), tuple(chunk.sizes))
        for chunk in metadata.chunks
        if all(chunk.sizes)
    )
