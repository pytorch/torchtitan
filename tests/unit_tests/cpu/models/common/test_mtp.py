# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re
from unittest import mock

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.mtp import MTPLossWrapper
from torchtitan.models.deepseek_v3 import build_model_config

_NUM_MTP_LAYERS = 2
_SEQ_LEN = 8


def _projection(in_features: int, out_features: int) -> Linear:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        bias=False,
        # The in-place weight-gradient path needs a CUDA-only matmul.
        inplace_wgrad_accum=False,
        sharding_config=replicated_state_sharding_config("weight"),
    ).build()


class _Block(Module):
    """Stands in for a decoder layer."""

    def __init__(self, dim: int):
        super().__init__()
        self.projection = _projection(dim, dim)

    def forward(self, h, *args, **kwargs):
        return self.projection(h)


class _MTPBlock(Module):
    """Stands in for an MTP layer: returns the hidden state for the next depth
    and the prediction hidden state."""

    def __init__(self, dim: int):
        super().__init__()
        self.projection = _projection(2 * dim, dim)

    def forward(self, mtp_input_embed, prev_depth_hidden, *args, **kwargs):
        h = self.projection(torch.cat([mtp_input_embed, prev_depth_hidden], dim=-1))
        return h, h


def _fsdp_unit(fqns) -> str:
    """Name an FSDP unit by its top-level modules, e.g. ``norm+lm_head``."""
    names = []
    for fqn in fqns:
        name = re.match(r"((?:mtp_)?layers\.\d+|[^.]+)", fqn).group(1)
        if name not in names:
            names.append(name)
    return "+".join(names)


def _units(events, kind: str) -> list[str]:
    return [unit for event_kind, unit in events if event_kind == kind]


class TestMTPFSDPGathers(DTensorTestBase):
    """The MTP pass gathers ``tok_embeddings`` once and the ``norm``/``lm_head``
    unit once per step, and backward reshards that unit first without
    gathering it again, with or without chunked loss and deferred gradient
    reduction."""

    device_type = "cpu"

    @property
    def world_size(self):
        return 4

    @with_comms
    @parametrize(
        "loss_config",
        (
            MTPLossWrapper.Config(),
            ChunkedLossWrapper.Config(num_chunks=2, loss_fn=MTPLossWrapper.Config()),
        ),
        name_fn=lambda loss_config: type(loss_config).__qualname__.split(".")[0],
    )
    # True sets up explicit prefetching, as EP > 1 also does.
    @parametrize("unshard_in_current_stream", (False, True))
    def test_gathers(self, loss_config, unshard_in_current_stream):
        torch.set_num_threads(1)
        parallelism = ParallelismConfig(
            storage_sharding=FullyShardConfig(
                unshard_in_current_stream=unshard_in_current_stream
            )
        )

        # wrap fsdp reshard and all-gather to records events
        events = []
        all_gather = _fsdp_param_group.foreach_all_gather
        to_sharded = _fsdp_param_group.FSDPParamGroup._to_sharded

        def record_all_gather(fsdp_params, *args, **kwargs):
            events.append(("gather", _fsdp_unit(p._param_fqn for p in fsdp_params)))
            return all_gather(fsdp_params, *args, **kwargs)

        def record_reshard(group):
            if group.is_unsharded:
                events.append(
                    ("reshard", _fsdp_unit(p._param_fqn for p in group.fsdp_params))
                )
            return to_sharded(group)

        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=self.world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=False,
            storage_sharding=parallelism.storage_sharding,
        )
        with (
            mock.patch("torchtitan.distributed.parallelism_context.device_type", "cpu"),
            mock.patch.object(
                _fsdp_param_group, "foreach_all_gather", record_all_gather
            ),
            mock.patch.object(
                _fsdp_param_group.FSDPParamGroup, "_to_sharded", record_reshard
            ),
            parallelism_context.activate_spmd(),
        ):

            # build model
            config = build_model_config(
                "debugmodel",
                parallelism=parallelism,
                num_mtp_layers=_NUM_MTP_LAYERS,
                seq_len=_SEQ_LEN,
            )
            config.lm_head.inplace_wgrad_accum = False
            with torch.device("meta"):
                model = config.build()
                for key in model.layers:
                    model.layers[key] = _Block(config.dim)
                for depth in range(_NUM_MTP_LAYERS):
                    model.mtp_layers[depth] = _MTPBlock(config.dim)
            model.parallelize(
                parallelism_context=parallelism_context,
                precision=PrecisionConfig(),
                parallelism=parallelism,
                local_compile=LocalCompileConfig(),
                activation_remat=None,
                dump_folder="",
            )
            for module in model.modules():
                if isinstance(module, FSDPModule):
                    module.set_force_sum_reduction_for_comms(True)

            # initialize model
            model.to_empty(device=self.device_type)
            torch.manual_seed(42)
            with torch.no_grad():
                for parameter in model.parameters():
                    torch.nn.init.normal_(parameter, std=0.02)
            vocab_size = model.lm_head.weight.shape[0]
            loss_fn = loss_config.build()
            if isinstance(loss_fn, ChunkedLossWrapper):
                # As the training engine sets up chunked loss.
                loss_fn.set_lm_head(model.lm_head)
                model._skip_lm_head = True
            tokens = tuple(
                torch.randint(vocab_size, (_SEQ_LEN,))
                for _ in range(_NUM_MTP_LAYERS + 1)
            )
            labels = tuple(
                torch.randint(vocab_size, (_SEQ_LEN,))
                for _ in range(_NUM_MTP_LAYERS + 1)
            )
            valid_masks = tuple(
                torch.ones(_SEQ_LEN, dtype=torch.bool) for _ in range(_NUM_MTP_LAYERS)
            )
            counts = torch.full((_NUM_MTP_LAYERS + 1,), _SEQ_LEN)

            def train_step(num_microbatches):
                """Return each microbatch's forward and backward FSDP events."""
                microbatch_events = []
                for microbatch in range(num_microbatches):
                    # Same calls as the engine makes with
                    # storage_sharding.defer_gradient_reduction.
                    final = microbatch == num_microbatches - 1
                    model.set_is_last_backward(final)
                    model.set_reshard_after_backward(final)
                    model.set_requires_gradient_sync(final)
                    events.clear()
                    predictions = model(
                        tokens,
                        torch.arange(_SEQ_LEN),
                        mtp_input_valid_masks=valid_masks,
                    )
                    loss, _ = loss_fn(predictions, labels, counts)
                    forward_events = list(events)
                    events.clear()
                    loss.backward()
                    microbatch_events.append((forward_events, list(events)))
                return microbatch_events

            steps = {"immediate": train_step(1), "deferred": train_step(3)}

        for label, microbatch_events in steps.items():
            with self.subTest(reduction=label):
                for forward_events, backward_events in microbatch_events:
                    # Once for the trunk and once for the whole MTP pass.
                    self.assertEqual(
                        _units(forward_events, "gather").count("tok_embeddings"), 2
                    )
                    self.assertNotIn(
                        "tok_embeddings", _units(backward_events, "gather")
                    )
                first_forward_events = microbatch_events[0][0]
                self.assertEqual(
                    _units(first_forward_events, "gather").count("layers.0"), 1
                )
                # The head unit stays gathered across deferred microbatches.
                all_events = [
                    event
                    for forward_events, backward_events in microbatch_events
                    for event in forward_events + backward_events
                ]
                self.assertEqual(_units(all_events, "gather").count("norm+lm_head"), 1)
                self.assertIn("norm+lm_head", _units(first_forward_events, "gather"))
                self.assertEqual(_units(all_events, "reshard").count("norm+lm_head"), 1)
                last_backward_events = microbatch_events[-1][1]
                self.assertEqual(
                    _units(last_backward_events, "reshard")[0], "norm+lm_head"
                )


instantiate_parametrized_tests(TestMTPFSDPGathers)
