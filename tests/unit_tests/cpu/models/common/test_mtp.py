# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import re
from unittest import mock

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.pipelining import PipelineStage
from torch.distributed.pipelining.schedules import PipelineScheduleMulti
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.loss import ChunkedLossWrapper, IGNORE_INDEX
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.distributed.utils import get_local_tensor
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.mtp import (
    MTPGradientClipper,
    MTPLossWrapper,
    roll_mtp_sequence,
)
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
    # False is a final PP stage holding the MTP layers but no decoder layers.
    @parametrize("trunk", (True, False))
    def test_gathers(self, loss_config, unshard_in_current_stream, trunk):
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
                for key in list(model.layers):
                    if trunk:
                        model.layers[key] = _Block(config.dim)
                    else:
                        del model.layers[key]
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
            hidden = torch.randn(
                _SEQ_LEN, config.dim, dtype=torch.bfloat16, requires_grad=True
            )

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
                        tokens[0] if trunk else hidden,
                        torch.arange(_SEQ_LEN),
                        mtp_input_valid_masks=valid_masks,
                        mtp_input_tokens=tokens[1:],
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
                        _units(forward_events, "gather").count("tok_embeddings"),
                        2 if trunk else 1,
                    )
                    self.assertNotIn(
                        "tok_embeddings", _units(backward_events, "gather")
                    )
                first_forward_events = microbatch_events[0][0]
                self.assertEqual(
                    _units(first_forward_events, "gather").count("layers.0"),
                    1 if trunk else 0,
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


class TestMTPPipeline(DTensorTestBase):
    """Real two-rank eager PP for an MTP model against the unsplit model.

    ``MTPDecoder.pipeline`` places the MTP layer and a ``tok_embeddings``
    replica on the final stage; the replica's owner is the other PP rank
    under 1F1B and the same rank under ZBVZeroBubble. The test checks the
    stage ownership, the post-init synchronization of the replica, the
    gradients after a pipeline step, ``MTPGradientClipper`` (the embedding
    counts once in the norm; both copies end with the same summed and clipped
    gradient), and that both copies take identical AdamW updates.
    """

    device_type = "cpu"

    @property
    def world_size(self):
        return 2

    @with_comms
    @parametrize("schedule", ("1F1B", "ZBVZeroBubble"))
    def test_matches_unsplit_model(self, schedule):
        torch.set_num_threads(1)
        num_microbatches = 4
        max_norm = 0.01
        parallelism = ParallelismConfig(
            pipeline_parallel_degree=2,
            pipeline_parallel_schedule=schedule,
            num_pp_microbatches=num_microbatches,
        )
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=1,
            pp=2,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=False,
            storage_sharding=parallelism.storage_sharding,
        )
        with (
            mock.patch("torchtitan.distributed.parallelism_context.device_type", "cpu"),
            parallelism_context.activate_spmd(),
        ):
            config = build_model_config(
                "debugmodel",
                parallelism=parallelism,
                num_mtp_layers=1,
                seq_len=_SEQ_LEN,
            )
            config.lm_head.inplace_wgrad_accum = False

            def build():
                model = config.build()
                for key in model.layers:
                    model.layers[key] = _Block(config.dim)
                model.mtp_layers[0] = _MTPBlock(config.dim)
                return model

            torch.manual_seed(42)
            reference = build()
            with torch.no_grad():
                for parameter in reference.parameters():
                    torch.nn.init.normal_(parameter, std=0.02)
            with torch.device("meta"):
                model = build()
            loss_config = MTPLossWrapper.Config(mtp_scale=0.5)
            pipeline_kwargs = dict(
                parallelism_context=parallelism_context,
                training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=_SEQ_LEN),
                # fp32 compute, as in the unsplit reference.
                precision=PrecisionConfig(param_dtype="float32"),
                activation_remat=None,
                dump_folder="",
                device=torch.device("cpu"),
                model_config=config,
                loss_fn=loss_config.build(),
                local_compile=LocalCompileConfig(),
            )
            # An explicit split must already hold the replica on the last stage.
            num_layers = len(config.layers)
            # layers.0 off the first stage would make the last stage embed the
            # hidden state it receives; norm off the last stage leaves the MTP
            # pass without it.
            layers = [f"layers.{i}" for i in range(num_layers)]
            for split in (
                [
                    ["tok_embeddings", "layers.0"],
                    [*layers[1:], "norm", "lm_head", "mtp_layers.0"],
                ],
                [
                    ["tok_embeddings"],
                    [*layers, "norm", "lm_head", "tok_embeddings", "mtp_layers.0"],
                ],
                [
                    ["tok_embeddings", *layers, "norm"],
                    ["lm_head", "tok_embeddings", "mtp_layers.0"],
                ],
            ):
                with self.assertRaisesRegex(ValueError, "exactly the first and last"):
                    model.pipeline(
                        parallelism=dataclasses.replace(
                            parallelism,
                            pipeline_parallel_module_fqns_per_model_part=split,
                        ),
                        **pipeline_kwargs,
                    )
            schedule_runner, model_parts, has_first, has_last = model.pipeline(
                parallelism=parallelism, **pipeline_kwargs
            )

            # 1. Ownership: tok_embeddings on the first and last stages, the MTP
            # layer only on the last; both copies keep the canonical FQN.
            pp_rank = self.rank
            replica_pp_rank = 0 if schedule == "ZBVZeroBubble" else 1
            for part in model_parts:
                self.assertEqual(part._tok_embeddings_pp_ranks, (0, replica_pp_rank))
                if part.mtp_layers:
                    self.assertIsNotNone(part.tok_embeddings, "final stage replica")
                    self.assertIsNotNone(part.lm_head)
            local_fqns = {
                fqn for part in model_parts for fqn, _ in part.named_parameters()
            }
            self.assertEqual(
                "tok_embeddings.weight" in local_fqns, pp_rank in (0, replica_pp_rank)
            )

            # 2. Post-init synchronization fills a perturbed replica.
            reference_state = reference.state_dict()
            for part in model_parts:
                part.to_empty(device="cpu")
                with torch.no_grad():
                    for fqn, parameter in part.named_parameters():
                        get_local_tensor(parameter).copy_(reference_state[fqn])
                    if part.mtp_layers:
                        get_local_tensor(part.tok_embeddings.weight).zero_()
            with torch.no_grad():
                type(model)._synchronize_shared_parameters(
                    model_parts, parallelism_context
                )
            for part in model_parts:
                if part.tok_embeddings is not None:
                    torch.testing.assert_close(
                        get_local_tensor(part.tok_embeddings.weight),
                        reference.tok_embeddings.weight,
                        rtol=0,
                        atol=0,
                        msg="tok_embeddings copy differs after synchronization",
                    )

            # 3. One pipeline step against the unsplit model. The final stage
            # reads the shifted tokens from the model kwargs.
            torch.manual_seed(0)
            vocab_size = config.vocab_size
            positions = torch.arange(_SEQ_LEN)
            microbatches = []
            for _ in range(num_microbatches):
                tokens = torch.randint(vocab_size, (_SEQ_LEN,))
                labels = torch.randint(vocab_size, (_SEQ_LEN,))
                shifted, valid = roll_mtp_sequence(
                    tokens,
                    shift=1,
                    positions=positions,
                    fill_value=0,
                    return_valid_mask=True,
                )
                shifted_labels = roll_mtp_sequence(
                    labels, shift=1, positions=positions, fill_value=IGNORE_INDEX
                )
                microbatches.append((tokens, shifted, valid, (labels, shifted_labels)))
            counts = torch.tensor(
                [num_microbatches * _SEQ_LEN, num_microbatches * (_SEQ_LEN - 1)]
            )
            # Every stage declares its boundaries, so the real PP group never
            # runs dynamic metadata inference on uninitialized receive buffers;
            # the final stage returns the stacked logits of both objectives.
            stages = (
                schedule_runner._stages
                if isinstance(schedule_runner, PipelineScheduleMulti)
                else [schedule_runner._stage]
            )
            for stage in stages:
                if stage.is_last:
                    self.assertEqual(
                        [meta.shape for meta in stage._user_meta.outputs],
                        [torch.Size([2 * _SEQ_LEN, vocab_size])],
                    )
            reference_loss_fn = loss_config.build()
            for tokens, shifted, valid, labels in microbatches:
                predictions = reference(
                    tokens,
                    positions,
                    mtp_input_valid_masks=(valid,),
                    mtp_input_tokens=(shifted,),
                )
                reference_loss_fn(predictions, labels, counts)[0].backward()
            with mock.patch.object(
                PipelineStage,
                "_forward_metadata_inference",
                side_effect=AssertionError("dynamic metadata inference ran"),
            ):
                schedule_runner.step(
                    arg_mbs=[(mb[0],) for mb in microbatches] if has_first else None,
                    kwarg_mbs=[
                        {
                            "positions": positions,
                            "mtp_input_valid_masks": (mb[2],),
                            "mtp_input_tokens": (mb[1],),
                        }
                        for mb in microbatches
                    ],
                    target_mbs=[mb[3] for mb in microbatches] if has_last else None,
                    losses=[] if has_last else None,
                    loss_kwarg_mbs=[
                        {"global_loss_token_counts": counts} for _ in microbatches
                    ],
                    return_outputs=False,
                )

            # 4. Clip: the logical embedding counts once in the norm.
            clipper = MTPGradientClipper.Config().build(model_parts=model_parts)
            parameters = [p for part in model_parts for p in part.parameters()]
            total_norm = clipper.clip_grad_norm_(
                parameters, max_norm, parallelism_context=parallelism_context
            )
            expected_norm = torch.nn.utils.clip_grad_norm_(
                reference.parameters(), max_norm
            )
            torch.testing.assert_close(total_norm, expected_norm)
            self.assertGreater(float(expected_norm), max_norm, "clipping must apply")
            reference_parameters = dict(reference.named_parameters())
            for part in model_parts:
                for fqn, parameter in part.named_parameters():
                    torch.testing.assert_close(
                        get_local_tensor(parameter.grad),
                        reference_parameters[fqn].grad,
                        msg=f"clipped gradient of {fqn}",
                    )

            # 5. Both copies take identical AdamW updates.
            optimizer = torch.optim.AdamW(parameters, lr=0.01)
            reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
            optimizer.step()
            reference_optimizer.step()
            copies = [
                part.tok_embeddings.weight
                for part in model_parts
                if part.tok_embeddings is not None
            ]
            for copy in copies:
                torch.testing.assert_close(
                    get_local_tensor(copy),
                    reference.tok_embeddings.weight,
                    msg="updated embedding",
                )
            pp_group = parallelism_context.get_mesh("pp").get_group()
            if len(copies) == 1:
                # The canonical owner sends its copy and AdamW state to the
                # replica owner, which compares them bitwise with its own.
                own = [copies[0].detach(), *optimizer.state[copies[0]].values()]
                for tensor in map(get_local_tensor, own):
                    if pp_rank == 0:
                        torch.distributed.send(tensor, group=pp_group, group_dst=1)
                    else:
                        canonical = torch.empty_like(tensor)
                        torch.distributed.recv(canonical, group=pp_group, group_src=0)
                        torch.testing.assert_close(canonical, tensor, rtol=0, atol=0)
            elif copies:
                canonical, replica = copies
                torch.testing.assert_close(
                    get_local_tensor(canonical),
                    get_local_tensor(replica),
                    rtol=0,
                    atol=0,
                )
                for name, value in optimizer.state[canonical].items():
                    torch.testing.assert_close(
                        get_local_tensor(value),
                        get_local_tensor(optimizer.state[replica][name]),
                        rtol=0,
                        atol=0,
                        msg=f"AdamW {name} of the two copies",
                    )


instantiate_parametrized_tests(TestMTPPipeline)


class TestMTPPipelineSharded(DTensorTestBase):
    """PP2 x FSDP2: each embedding owner exchanges its local FSDP shard with the
    peer holding the matching shard over the PP group.

    The canonical ``tok_embeddings`` (stage 0, PP rank 0) and its replica
    (stage 1, PP rank 1) must stay bitwise identical in weights, gradients and
    AdamW state after initialization sync, a pipeline step, clipping and an
    update, on every data-parallel rank.
    """

    device_type = "cpu"

    @property
    def world_size(self):
        return 4

    @with_comms
    def test_sharded_copies_stay_identical(self):
        torch.set_num_threads(1)
        num_microbatches = 2
        parallelism = ParallelismConfig(
            pipeline_parallel_degree=2,
            pipeline_parallel_schedule="1F1B",
            num_pp_microbatches=num_microbatches,
            data_parallel_shard_degree=2,
        )
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=1,
            pp=2,
            ep=1,
            world_size=self.world_size,
            enable_sequence_parallel=False,
            storage_sharding=parallelism.storage_sharding,
        )
        with (
            mock.patch("torchtitan.distributed.parallelism_context.device_type", "cpu"),
            parallelism_context.activate_spmd(),
        ):
            config = build_model_config(
                "debugmodel",
                parallelism=parallelism,
                num_mtp_layers=1,
                seq_len=_SEQ_LEN,
            )
            config.lm_head.inplace_wgrad_accum = False
            with torch.device("meta"):
                model = config.build()
                for key in model.layers:
                    model.layers[key] = _Block(config.dim)
                model.mtp_layers[0] = _MTPBlock(config.dim)
            schedule_runner, model_parts, has_first, has_last = model.pipeline(
                parallelism=parallelism,
                parallelism_context=parallelism_context,
                training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=_SEQ_LEN),
                precision=PrecisionConfig(param_dtype="float32"),
                activation_remat=None,
                dump_folder="",
                device=torch.device("cpu"),
                model_config=config,
                loss_fn=MTPLossWrapper.Config(mtp_scale=0.5).build(),
                local_compile=LocalCompileConfig(),
            )
            # Gloo has no PREMUL_SUM reduction.
            for part in model_parts:
                for module in part.modules():
                    if isinstance(module, FSDPModule):
                        module.set_force_sum_reduction_for_comms(True)
            # Every rank draws different initial weights; the post-init sync
            # must make the two copies equal shard by shard.
            torch.manual_seed(self.rank)
            for part in model_parts:
                part.to_empty(device="cpu")
                with torch.no_grad():
                    for parameter in part.parameters():
                        torch.nn.init.normal_(parameter, std=0.02)
            with torch.no_grad():
                type(model)._synchronize_shared_parameters(
                    model_parts, parallelism_context
                )

            positions = torch.arange(_SEQ_LEN)
            microbatches = []
            for _ in range(num_microbatches):
                tokens = torch.randint(config.vocab_size, (_SEQ_LEN,))
                labels = torch.randint(config.vocab_size, (_SEQ_LEN,))
                shifted, valid = roll_mtp_sequence(
                    tokens,
                    shift=1,
                    positions=positions,
                    fill_value=0,
                    return_valid_mask=True,
                )
                shifted_labels = roll_mtp_sequence(
                    labels, shift=1, positions=positions, fill_value=IGNORE_INDEX
                )
                microbatches.append((tokens, shifted, valid, (labels, shifted_labels)))
            counts = torch.tensor(
                [num_microbatches * _SEQ_LEN, num_microbatches * (_SEQ_LEN - 1)]
            )
            schedule_runner.step(
                arg_mbs=[(mb[0],) for mb in microbatches] if has_first else None,
                kwarg_mbs=[
                    {
                        "positions": positions,
                        "mtp_input_valid_masks": (mb[2],),
                        "mtp_input_tokens": (mb[1],),
                    }
                    for mb in microbatches
                ],
                target_mbs=[mb[3] for mb in microbatches] if has_last else None,
                losses=[] if has_last else None,
                loss_kwarg_mbs=[
                    {"global_loss_token_counts": counts} for _ in microbatches
                ],
                return_outputs=False,
            )
            parameters = [p for part in model_parts for p in part.parameters()]
            MTPGradientClipper.Config().build(model_parts=model_parts).clip_grad_norm_(
                parameters, 0.01, parallelism_context=parallelism_context
            )
            optimizer = torch.optim.AdamW(parameters, lr=0.01)
            optimizer.step()

            (copy,) = [
                part.tok_embeddings.weight
                for part in model_parts
                if part.tok_embeddings is not None
            ]
            pp_mesh = parallelism_context.get_mesh("pp")
            pp_rank = pp_mesh.get_local_rank()
            own = [copy.detach(), copy.grad, *optimizer.state[copy].values()]
            names = ["weight", "grad", *optimizer.state[copy]]
            for name, tensor in zip(names, map(get_local_tensor, own), strict=True):
                if pp_rank == 0:
                    torch.distributed.send(
                        tensor.contiguous(), group=pp_mesh.get_group(), group_dst=1
                    )
                else:
                    canonical = torch.empty_like(tensor)
                    torch.distributed.recv(
                        canonical, group=pp_mesh.get_group(), group_src=0
                    )
                    torch.testing.assert_close(
                        canonical, tensor, rtol=0, atol=0, msg=f"embedding {name}"
                    )


def test_clipper_skips_frozen_embedding_copies():
    """Frozen embedding copies (e.g. LoRA) have no gradients to exchange; the
    clipper clips the trainable parameters and still leaves the replica out."""
    canonical, replica = (
        torch.nn.Parameter(torch.zeros(4, 2), requires_grad=False) for _ in range(2)
    )
    trainable = torch.nn.Parameter(torch.zeros(2))
    trainable.grad = torch.ones(2)
    with mock.patch(
        "torchtitan.models.common.mtp._tok_embeddings_copies",
        return_value=(canonical, replica, (0, 1)),
    ):
        clipper = MTPGradientClipper.Config().build(model_parts=[])
    with mock.patch(
        "torchtitan.components.optim.optim.GradientClipper.clip_grad_norm_",
        return_value=torch.tensor(1.0),
    ) as base_clip:
        clipper.clip_grad_norm_(
            [canonical, replica, trainable], 1.0, parallelism_context=None
        )
    clipped = base_clip.call_args.args[0]
    assert all(p is not replica for p in clipped), "replica must not count twice"
