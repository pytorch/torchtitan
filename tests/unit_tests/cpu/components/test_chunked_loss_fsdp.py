# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import itertools
from functools import partial
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.pipelining import PipelineStage
from torch.distributed.tensor import DTensor
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import apply_fsdp_to_decoder
from torchtitan.distributed.pipeline_parallel import _build_pipeline_schedule
from torchtitan.models.base.module import Module


class _Decoder(torch.nn.Module):
    def __init__(self, *, tied=False, frozen=False):
        super().__init__()
        self.frozen_decoder = frozen
        self.tok_embeddings = torch.nn.Embedding(16, 8) if tied else None
        self.projection = torch.nn.Linear(8, 8)
        self.norm = torch.nn.LayerNorm(8)
        self.lm_head = torch.nn.Linear(8, 16)
        if tied:
            self.lm_head.weight = self.tok_embeddings.weight
        if frozen:
            self.projection.requires_grad_(False)
            self.norm.requires_grad_(False)

    def forward(self, inputs):
        if self.tok_embeddings is not None:
            inputs = self.tok_embeddings(inputs)
            if self.frozen_decoder:
                inputs = inputs.detach()
        return self.norm(self.projection(inputs))

    def sample_inputs(self, device):
        if self.tok_embeddings is not None:
            return torch.randint(16, (8,), device=device)
        return torch.randn(8, 8, device=device)


def _policies(head):
    state_ctx = head._get_fsdp_state()._state_ctx
    return state_ctx.is_last_backward, tuple(
        (
            state._auto_reshard_after_forward,
            tuple(
                (
                    group.post_forward_mesh_info,
                    group.reshard_after_backward,
                    group.reduce_grads,
                    group.all_reduce_grads,
                )
                for group in state._fsdp_param_groups
            ),
        )
        for state in state_ctx.all_states
    )


def _decoder_prefetch(head):
    state = head._get_fsdp_state()
    return tuple(
        tuple(group._post_forward_indices)
        for owner in state._state_ctx.all_states
        for group in owner._fsdp_param_groups
        if group not in state._fsdp_param_groups
    )


def _compare(actual, expected, label):
    if not torch.allclose(actual, expected, rtol=2e-5, atol=2e-6):
        difference = (actual - expected).abs().max().item()
        raise RuntimeError(f"{label}: maximum absolute difference {difference}")


def _recover_from_chunk_failure(model, loss_fn, count, set_policy, device):
    # Fail with earlier microbatches' full or HSDP partial gradients live.
    for _ in range(2):
        set_policy(False)
        inputs = model.sample_inputs(device)
        labels = torch.randint(16, (8,), device=device)
        loss, _ = loss_fn(model(inputs), labels, count)
        loss.backward()
    set_policy(True)
    inputs = model.sample_inputs(device)
    labels = torch.randint(16, (8,), device=device)
    hidden = model(inputs)
    expected_policies = _policies(model.lm_head)
    real_loss = loss_fn.loss_fn
    chunks = 0

    def fail_second_chunk(*args, **kwargs):
        nonlocal chunks
        chunks += 1
        if chunks == 2:
            raise RuntimeError("controlled chunk failure")
        return real_loss(*args, **kwargs)

    loss_fn.loss_fn = fail_second_chunk
    try:
        loss_fn(hidden, labels, count)
    except RuntimeError as error:
        if str(error) != "controlled chunk failure":
            raise
    else:
        raise RuntimeError("The controlled chunk failure did not execute")
    if _policies(model.lm_head) != expected_policies:
        raise RuntimeError("A failed chunk changed the caller's FSDP policy")
    del hidden
    model.reset_iter_state()
    if _policies(model.lm_head) != expected_policies:
        raise RuntimeError("FSDP reset changed the caller's policy")
    loss_fn.loss_fn = real_loss


def _exercise_pipeline_accumulation(rank, world_size, device):
    # A singleton PP group per rank exercises real schedule finalization while
    # all four ranks participate in HSDP's sharding and replica collectives.
    pipeline_groups = [dist.new_group([index]) for index in range(world_size)]
    for schedule_name, replicated, deferred, frozen, tied in itertools.product(
        ("GPipe", "1F1B"), (False, True), (False, True), (False, True), (False, True)
    ):
        mesh = init_device_mesh(
            device.type,
            (2, 2) if replicated else (world_size,),
            mesh_dim_names=("dp_replicate", "dp_shard")
            if replicated
            else ("dp_shard",),
        )
        torch.manual_seed(42)
        model = _Decoder(tied=tied, frozen=frozen).to(device)
        reference = copy.deepcopy(model)
        fully_shard(model.projection, mesh=mesh)
        modules = [model.norm, model.lm_head]
        if tied:
            modules.insert(0, model.tok_embeddings)
        fully_shard(modules, mesh=mesh, reshard_after_forward=False)
        fully_shard(model, mesh=mesh)
        loss_fn = ChunkedLossWrapper.Config(num_chunks=4).build()
        loss_fn.set_lm_head(model.lm_head)
        count = torch.tensor(48, device=device)
        stage = PipelineStage(model, 0, 1, device, group=pipeline_groups[rank])
        schedule = _build_pipeline_schedule(
            parallelism=ParallelismConfig(pipeline_parallel_schedule=schedule_name),
            num_microbatches=3,
            stages=[stage],
            loss_fn=partial(loss_fn, global_loss_token_counts=count),
        )
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.01, momentum=0.9, foreach=True
        )
        reference_optimizer = torch.optim.SGD(
            reference.parameters(), lr=0.01, momentum=0.9, foreach=True
        )
        label = f"{schedule_name}/{replicated=}/{deferred=}/{frozen=}/{tied=}"
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            for accumulation in range(2):
                torch.manual_seed(1000 + 100 * step + 10 * rank + accumulation)
                inputs = [model.sample_inputs(device) for _ in range(3)]
                targets = [torch.randint(16, (8,), device=device) for _ in range(3)]
                model.set_requires_all_reduce(accumulation == 1)
                losses = []
                with patch.object(
                    dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single
                ) as reduce_scatter:
                    # Metadata inference is a separate discarded backward.
                    cleanup = schedule.register_post_metadata_inference_cleanup(
                        reduce_scatter.reset_mock
                    )
                    try:
                        schedule.step(
                            arg_mbs=[(value,) for value in inputs],
                            target_mbs=targets,
                            losses=losses,
                            return_outputs=False,
                            finalize_gradients=not deferred or accumulation == 1,
                        )
                    finally:
                        cleanup.remove()
                expected_reductions = (
                    (1 if frozen else 2) if not deferred or accumulation == 1 else 0
                )
                if reduce_scatter.call_count != expected_reductions:
                    raise RuntimeError(
                        f"{label}/{accumulation=}: expected {expected_reductions} "
                        f"reductions at finalization, got {reduce_scatter.call_count}"
                    )
                for value, target, loss in zip(inputs, targets, losses, strict=True):
                    expected_loss = (
                        torch.nn.functional.cross_entropy(
                            reference.lm_head(reference(value)), target, reduction="sum"
                        )
                        / count
                    )
                    expected_loss.backward()
                    _compare(loss.detach(), expected_loss.detach(), f"{label}/loss")
            for (name, parameter), (_, expected) in zip(
                model.named_parameters(), reference.named_parameters(), strict=True
            ):
                if parameter.requires_grad:
                    dist.all_reduce(expected.grad)
                    expected.grad.div_(world_size)
                    _compare(
                        parameter.grad.full_tensor(),
                        expected.grad,
                        f"{label}/{name}/gradient",
                    )
            optimizer.step()
            reference_optimizer.step()
            for (name, parameter), (_, expected) in zip(
                model.named_parameters(), reference.named_parameters(), strict=True
            ):
                _compare(parameter.full_tensor(), expected, f"{label}/{name}/updated")


def _exercise_multi_output_head(device, world_size):
    mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("dp_shard",))
    torch.manual_seed(42)
    model = _Decoder(frozen=True).to(device)
    reference = copy.deepcopy(model)
    fully_shard([model.norm, model.lm_head], mesh=mesh, reshard_after_forward=False)
    fully_shard(model, mesh=mesh)
    loss_fn = ChunkedLossWrapper.Config(num_chunks=2).build()
    loss_fn.set_lm_head(model.lm_head)

    def two_output_loss(predictions, labels, count):
        losses = [
            torch.nn.functional.cross_entropy(prediction, label, reduction="sum")
            for prediction, label in zip(predictions, labels, strict=True)
        ]
        return (losses[0] + 0.25 * losses[1]) / count, {}

    loss_fn.loss_fn = two_output_loss
    inputs = model.sample_inputs(device)
    labels = tuple(torch.randint(16, (8,), device=device) for _ in range(2))
    count = torch.tensor(16, device=device)
    hidden = model(inputs)
    events = []
    forward_hook = model.lm_head.register_forward_pre_hook(
        lambda *_: events.append("forward")
    )
    unshard = model.lm_head.unshard

    def record_unshard():
        events.append("unshard")
        return unshard()

    group = model.lm_head._get_fsdp_state()._fsdp_param_groups[0]
    reshard = group.reshard

    def record_reshard():
        was_unsharded = group.is_unsharded
        reshard()
        if was_unsharded and group.is_sharded:
            events.append("reshard")

    try:
        with (
            patch.object(model.lm_head, "unshard", record_unshard),
            patch.object(group, "reshard", record_reshard),
        ):
            loss, _ = loss_fn((hidden, hidden * 0.5), labels, count)
    finally:
        forward_hook.remove()
    if events != ["unshard"] + ["forward"] * (2 * loss_fn.num_chunks) + ["reshard"]:
        raise RuntimeError(f"Unexpected multi-output head pass order: {events}")
    ref_hidden = reference(inputs)
    expected_loss, _ = two_output_loss(
        (reference.lm_head(ref_hidden), reference.lm_head(ref_hidden * 0.5)),
        labels,
        count,
    )
    expected_loss.backward()
    _compare(loss.detach(), expected_loss.detach(), "multi-output/loss")
    for (name, parameter), (_, expected) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if parameter.requires_grad:
            dist.all_reduce(expected.grad)
            expected.grad.div_(world_size)
            _compare(
                parameter.grad.full_tensor(),
                expected.grad,
                f"multi-output/{name}/gradient",
            )


class TestChunkedLossFSDP(DTensorTestBase):
    device_type = "cpu"

    @property
    def world_size(self):
        return 4

    @with_comms
    def test_separate_chunked_head_reuses_forward_prefetch(self):
        torch.set_num_threads(1)
        device = torch.device(self.device_type, self.rank)
        mesh = init_device_mesh(
            self.device_type, (self.world_size,), mesh_dim_names=("dp_shard",)
        )

        class Decoder(Module):
            def __init__(self):
                super().__init__()
                self.enable_weight_tying = False
                self.tok_embeddings = None
                self.layers = torch.nn.ModuleDict(
                    {"0": torch.nn.Linear(8, 8, bias=False)}
                )
                self.norm = torch.nn.LayerNorm(8)
                self.lm_head = torch.nn.Linear(8, 16, bias=False)

            def forward(self, inputs):
                return self.norm(self.layers["0"](inputs))

        torch.manual_seed(42)
        original = Decoder().to(device)
        changed = copy.deepcopy(original)
        num_head_elements = original.lm_head.weight.numel()
        num_norm_elements = sum(p.numel() for p in original.norm.parameters())
        torch.manual_seed(43 + self.rank)
        inputs = torch.randn(8, 8, device=device)
        labels = torch.randint(16, (8,), device=device)
        count = torch.tensor(8 * self.world_size, device=device)
        scores = []
        for model, split in ((original, False), (changed, True)):
            apply_fsdp_to_decoder(
                model,
                mesh,
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                pp_enabled=False,
                ep_degree=2,  # Enable explicit prefetch with dense stand-ins.
                reshard_after_forward_policy="always",
                separate_chunked_lm_head=split,
            )
            for module in model.modules():
                if isinstance(module, FSDPModule):
                    # Gloo does not accept PREMUL_SUM, even with factor one.
                    module.set_force_sum_reduction_for_comms(True)
            loss_fn = ChunkedLossWrapper.Config(num_chunks=4).build()
            loss_fn.set_lm_head(model.lm_head)
            real_all_gather = dist.all_gather_single
            gathers = []

            def record_all_gather(output, input, *args, **kwargs):
                gathers.append(input.numel())
                return real_all_gather(output, input, *args, **kwargs)

            with patch.object(dist, "all_gather_single", record_all_gather):
                hidden = model(inputs)
                loss, _ = loss_fn(hidden, labels, count)
                loss.backward()
            num_elements = (
                num_head_elements if split else num_head_elements + num_norm_elements
            )
            num_shard_elements = num_elements // self.world_size
            # When the modules share a unit, its weights are needed for both
            # the deferred head and the decoder's norm backward. With two
            # units the head consumes its prefetch once and stays sharded
            # throughout the norm backward.
            if split:
                self.assertEqual(gathers.count(num_shard_elements), 1)
            else:
                self.assertGreater(gathers.count(num_shard_elements), 1)
            scores.append(
                (loss.detach(), [p.grad.to_local() for p in model.parameters()])
            )

        self.assertTrue(torch.equal(scores[0][0], scores[1][0]))
        for original_grad, changed_grad in zip(scores[0][1], scores[1][1], strict=True):
            self.assertTrue(torch.equal(original_grad, changed_grad))

    @with_comms
    def test_accumulation_and_recovery(self):
        torch.set_num_threads(1)
        device = torch.device(self.device_type, self.rank)
        for layout, replicated, deferred, frozen in itertools.product(
            ("separate", "grouped", "tied"), (False, True), (False, True), (False, True)
        ):
            with self.subTest(
                layout=layout, replicated=replicated, deferred=deferred, frozen=frozen
            ):
                mesh = init_device_mesh(
                    self.device_type,
                    (2, 2) if replicated else (self.world_size,),
                    mesh_dim_names=("dp_replicate", "dp_shard")
                    if replicated
                    else ("dp_shard",),
                )
                torch.manual_seed(42)
                model = _Decoder(tied=layout == "tied", frozen=frozen).to(device)
                reference = copy.deepcopy(model)
                fully_shard(model.projection, mesh=mesh)
                if layout != "separate":
                    modules = [model.norm, model.lm_head]
                    if layout == "tied":
                        modules.insert(0, model.tok_embeddings)
                    fully_shard(
                        modules,
                        mesh=mesh,
                        reshard_after_forward=False,
                    )
                else:
                    fully_shard(model.norm, mesh=mesh)
                    fully_shard(model.lm_head, mesh=mesh, reshard_after_forward=False)
                fully_shard(model, mesh=mesh)
                loss_fn = ChunkedLossWrapper.Config(num_chunks=4).build()
                loss_fn.set_lm_head(model.lm_head)
                optimizer = torch.optim.SGD(
                    model.parameters(), lr=0.01, momentum=0.9, foreach=True
                )
                reference_optimizer = torch.optim.SGD(
                    reference.parameters(), lr=0.01, momentum=0.9, foreach=True
                )
                count = torch.tensor(24, device=device)

                def set_policy(final):
                    model.set_requires_gradient_sync(final or not deferred)
                    model.set_reshard_after_backward(final or not deferred)
                    model.set_is_last_backward(final if deferred else True)
                    if replicated:
                        model.set_requires_all_reduce(final)

                _recover_from_chunk_failure(model, loss_fn, count, set_policy, device)

                for step in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    reference_optimizer.zero_grad(set_to_none=True)
                    with patch.object(
                        dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single
                    ) as reduce_scatter:
                        for microbatch in range(3):
                            final = microbatch == 2
                            set_policy(final)
                            torch.manual_seed(
                                1000 + 100 * step + 10 * self.rank + microbatch
                            )
                            inputs = model.sample_inputs(device)
                            labels = torch.randint(16, (8,), device=device)
                            hidden = model(inputs)
                            expected_policies = _policies(model.lm_head)
                            decoder_prefetch = _decoder_prefetch(model.lm_head)
                            events = []
                            forward_hook = model.lm_head.register_forward_pre_hook(
                                lambda *_: events.append("forward")
                            )
                            unshard = model.lm_head.unshard

                            def record_unshard():
                                events.append("unshard")
                                return unshard()

                            try:
                                with patch.object(
                                    model.lm_head, "unshard", record_unshard
                                ):
                                    loss, _ = loss_fn(hidden, labels, count)
                            finally:
                                forward_hook.remove()
                            if events != ["unshard"] + ["forward"] * loss_fn.num_chunks:
                                raise RuntimeError(
                                    f"Unexpected head pass order: {events}"
                                )
                            if (
                                not frozen
                                and _decoder_prefetch(model.lm_head) != decoder_prefetch
                            ):
                                raise RuntimeError(
                                    "Chunk backward cleared decoder prefetch state"
                                )
                            if _policies(model.lm_head) != expected_policies:
                                raise RuntimeError(
                                    "Chunked loss changed the caller's FSDP policy"
                                )
                            if (
                                layout == "separate"
                                and not frozen
                                and (final or not deferred)
                            ):
                                assert isinstance(
                                    model.lm_head.weight, DTensor
                                )  # resharded
                            with patch.object(
                                dist, "all_gather_single", wraps=dist.all_gather_single
                            ) as all_gather:
                                loss.backward()
                            # Only projection is gathered: the head group is not
                            # gathered again in backward.
                            # TODO: Drop the stale backward prefetch of a head
                            # that runs after projection once
                            # https://github.com/pytorch/pytorch/pull/200476 lands,
                            # and change the > below to ==.
                            stale_prefetch = layout != "tied" and deferred and final
                            expected_gathers = 0 if frozen else 1 + stale_prefetch
                            if all_gather.call_count > expected_gathers:
                                raise RuntimeError(
                                    f"Expected {expected_gathers} backward all-gathers, "
                                    f"got {all_gather.call_count}"
                                )
                            expected_loss = (
                                torch.nn.functional.cross_entropy(
                                    reference.lm_head(reference(inputs)),
                                    labels,
                                    reduction="sum",
                                )
                                / count
                            )
                            expected_loss.backward()
                            _compare(loss.detach(), expected_loss.detach(), "loss")
                    if deferred:
                        expected_reductions = (
                            1 if frozen else (3 if layout == "separate" else 2)
                        )
                        if reduce_scatter.call_count != expected_reductions:
                            raise RuntimeError(
                                f"Expected {expected_reductions} reductions after accumulation, "
                                f"got {reduce_scatter.call_count}"
                            )
                    for (name, parameter), (_, expected) in zip(
                        model.named_parameters(),
                        reference.named_parameters(),
                        strict=True,
                    ):
                        if parameter.requires_grad:
                            dist.all_reduce(expected.grad)
                            expected.grad.div_(self.world_size)
                            _compare(
                                parameter.grad.full_tensor(),
                                expected.grad,
                                f"{name}/gradient",
                            )
                    optimizer.step()
                    reference_optimizer.step()
                    for (name, parameter), (_, expected) in zip(
                        model.named_parameters(),
                        reference.named_parameters(),
                        strict=True,
                    ):
                        _compare(parameter.full_tensor(), expected, f"{name}/updated")

        _exercise_pipeline_accumulation(self.rank, self.world_size, device)
        _exercise_multi_output_head(device, self.world_size)
