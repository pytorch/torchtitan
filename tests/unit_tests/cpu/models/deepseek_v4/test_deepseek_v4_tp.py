# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.mtp import get_mtp_token_counts, MTPLossWrapper
from torchtitan.models.deepseek_v4 import build_model_config

_NUM_TOKENS = 256
_NUM_MTP_LAYERS = 1


class TestDeepSeekV4TensorParallelGradients(DTensorTestBase):
    """TP=2 gradients of the MTP debug model match a one-rank run."""

    device_type = "cpu"

    @property
    def world_size(self):
        return 2

    @with_comms
    @parametrize("enable_sp", (False, True))
    def test_gradients_match_one_rank(self, enable_sp):
        torch.set_num_threads(1)
        with (
            mock.patch.dict(AuxLoss._group_counts, clear=True),
            mock.patch.dict(AuxLoss.group_acc, clear=True),
        ):
            reference = _build_model(ParallelismConfig(), parallelism_context=None)
            torch.manual_seed(0)
            reference.init_states(buffer_device=torch.device("cpu"))
            # Snapshot before the forward, which may update buffers.
            reference_state = {
                name: tensor.detach().clone()
                for name, tensor in (
                    *reference.named_parameters(),
                    *reference.named_buffers(remove_duplicate=False),
                )
            }
            reference_grads = _gradients(
                reference, parallelism_context=None, parallelism=ParallelismConfig()
            )

        parallelism = ParallelismConfig(
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
            enable_sequence_parallel=enable_sp,
        )
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=2,
            pp=1,
            ep=2,
            world_size=self.world_size,
            enable_sequence_parallel=enable_sp,
        )
        with (
            mock.patch.dict(AuxLoss._group_counts, clear=True),
            mock.patch.dict(AuxLoss.group_acc, clear=True),
            mock.patch("torchtitan.distributed.parallelism_context.device_type", "cpu"),
            mock.patch.object(dist, "all_to_all", _uneven_all_to_all),
        ):
            parallelism_context.build_mesh()
            model = _build_model(parallelism, parallelism_context=parallelism_context)
            with parallelism_context.activate_spmd(), torch.no_grad():
                model.to_empty(device="cpu")
                for name, tensor in (
                    *model.named_parameters(),
                    *model.named_buffers(remove_duplicate=False),
                ):
                    _copy_full_tensor(tensor, reference_state[name])
            grads = _gradients(
                model,
                parallelism_context=parallelism_context,
                parallelism=parallelism,
            )

        self.assertEqual(grads.keys(), reference_grads.keys())
        for name, grad in grads.items():
            reference_grad = reference_grads[name]
            # A gradient summed twice over TP is off by 1.0, and one that misses
            # the TP reduction of the vocab-sharded lm_head backward by ~0.3.
            # Rounding stays below ~1e-2: the routed experts compute in bf16,
            # and the few-element hc_scale gradients sum cancelling terms.
            rel_error = (grad - reference_grad).norm() / reference_grad.norm()
            self.assertLess(rel_error.item(), 5e-2, name)


def _build_model(parallelism, *, parallelism_context):
    config = build_model_config(
        "debugmodel",
        parallelism=parallelism,
        seq_len=_NUM_TOKENS,
        n_mtp_layers=_NUM_MTP_LAYERS,
    )
    config.local_compile.regions = []
    if parallelism_context is None:
        with torch.device("meta"):
            model = config.build()
        model.to_empty(device="cpu")
        return model
    with parallelism_context.activate_spmd(), torch.device("meta"):
        model = config.build()
    model = model.parallelize(
        parallelism_context=parallelism_context,
        parallelism=parallelism,
        activation_remat=None,
        dump_folder="",
        local_compile=config.local_compile,
        precision=PrecisionConfig(param_dtype="float32", reduce_dtype="float32"),
    )
    for module in model.modules():
        if isinstance(module, FSDPModule):
            # gloo has no PREMUL_SUM.
            module.set_force_sum_reduction_for_comms(True)
    return model


def _uneven_all_to_all(output_chunks, input_chunks, group=None, async_op=False):
    """``dist.all_to_all`` for gloo, whose list variant needs equal chunk sizes.

    The EP token dispatch sends a different number of tokens to each rank.
    """
    assert not async_op
    output = torch.empty(
        sum(chunk.shape[0] for chunk in output_chunks),
        *input_chunks[0].shape[1:],
        dtype=input_chunks[0].dtype,
    )
    dist.all_to_all_single(
        output,
        torch.cat(input_chunks),
        output_split_sizes=[chunk.shape[0] for chunk in output_chunks],
        input_split_sizes=[chunk.shape[0] for chunk in input_chunks],
        group=group,
    )
    for chunk, received in zip(
        output_chunks,
        output.split([chunk.shape[0] for chunk in output_chunks]),
        strict=True,
    ):
        chunk.copy_(received)


def _copy_full_tensor(tensor, full_tensor):
    if isinstance(tensor, DTensor):
        shape, offset = compute_local_shape_and_global_offset(
            full_tensor.shape, tensor.device_mesh, tensor.placements
        )
        index = tuple(slice(o, o + s) for o, s in zip(offset, shape, strict=True))
        tensor.to_local().copy_(full_tensor[index])
    else:
        tensor.copy_(full_tensor)


def _gradients(model, *, parallelism_context, parallelism):
    """Run one forward and backward with the MTP loss and return full gradients."""
    generator = torch.Generator().manual_seed(1234)
    tokens = torch.randint(0, 2048, (_NUM_TOKENS + 1,), generator=generator)
    batch = {
        "input": tokens[:-1],
        "labels": tokens[1:],
        "positions": torch.arange(_NUM_TOKENS),
        "padding_mask": torch.zeros(_NUM_TOKENS, dtype=torch.bool),
    }
    loss_token_counts, routing_token_counts = get_mtp_token_counts(
        target_mask=torch.ones(_NUM_TOKENS, dtype=torch.bool),
        positions=batch["positions"],
        padding_mask=batch["padding_mask"],
        num_mtp_layers=_NUM_MTP_LAYERS,
    )
    loss_fn = MTPLossWrapper.Config(
        loss_fn=CrossEntropyLoss.Config(global_vocab_size=model.lm_head.out_features)
    ).build()
    if parallelism_context is None:
        # One rank: no mesh to annotate the inputs on.
        context = SimpleNamespace(
            cp_enabled=False, activate_spmd=contextlib.nullcontext
        )
        skip_annotation = mock.patch(
            "torchtitan.models.common.mtp.annotate_input_spmd_types",
            side_effect=lambda _parallelism_context, batch, _input_sharding: batch,
        )
    else:
        context = parallelism_context
        skip_annotation = contextlib.nullcontext()
    with skip_annotation, context.activate_spmd():
        inputs, labels, model_kwargs, loss_kwargs = model.preprocess_inputs(
            batch,
            parallelism_context=context,
            parallelism=parallelism,
            global_routing_token_counts=routing_token_counts,
        )
        loss, _ = loss_fn(
            model(inputs, **model_kwargs),
            labels,
            global_loss_token_counts=loss_token_counts,
            **loss_kwargs,
        )
        loss.backward()
    return {
        name: (
            parameter.grad.full_tensor()
            if isinstance(parameter.grad, DTensor)
            else parameter.grad
        )
        for name, parameter in model.named_parameters()
    }


instantiate_parametrized_tests(TestDeepSeekV4TensorParallelGradients)
