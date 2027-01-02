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
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    FSDPMeshInfo,
    ShardPlacementResult,
)
from torch.distributed.pipelining import PipelineStage
from torch.distributed.tensor import DTensor
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.components.loss import (
    ChunkedLossWrapper,
    CrossEntropyLoss,
    IGNORE_INDEX,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.pipeline_parallel import _build_pipeline_schedule
from torchtitan.distributed.spmd_types import set_current_spmd_mesh, set_spmd_meshes
from torchtitan.models.common.decoder_sharding import (
    cp_vocab_parallel_lm_head_sharding_config,
    cp_vocab_parallel_token_embedding_sharding_config,
)
from torchtitan.models.common.embedding import VocabParallelEmbedding
from torchtitan.models.common.linear import Linear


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


def _exercise_mixed_precision_grad_dtype(device):
    # The chunk backwards must keep the forward grad_dtype of the decoder layers
    # outside the lm_head unit. Otherwise their backward writes fp32 gradients.
    # The units match apply_to_decoder with a CP-sharded lm_head: [norm, lm_head]
    # is one unit, and the lm_head weight has a DP-only mesh.
    mesh = init_device_mesh(device.type, (2, 2), mesh_dim_names=("dp_shard", "cp"))
    dp_cp_mesh = mesh._flatten("dp_shard_cp")
    dp_only = ShardPlacementResult(
        placement=None, mesh_info=FSDPMeshInfo(mesh=mesh["dp_shard"], shard_mesh_dim=0)
    )
    torch.manual_seed(42)
    model = _Decoder().to(device)
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32
    )
    fully_shard(model.projection, mesh=dp_cp_mesh, mp_policy=policy)
    fully_shard(
        [model.norm, model.lm_head],
        mesh=dp_cp_mesh,
        mp_policy=policy,
        reshard_after_forward=False,
        shard_placement_fn={model.lm_head.weight: dp_only}.get,
    )
    fully_shard(model, mesh=dp_cp_mesh, mp_policy=policy)
    loss_fn = ChunkedLossWrapper.Config(num_chunks=2).build()
    loss_fn.set_lm_head(model.lm_head)
    hidden = model(model.sample_inputs(device))
    layer_params = [
        fsdp_param._unsharded_param
        for group in model.projection._get_fsdp_state()._fsdp_param_groups
        for fsdp_param in group.fsdp_params
    ]
    expected = [param.grad_dtype for param in layer_params]
    labels = torch.randint(16, (8,), device=device)
    loss, _ = loss_fn(hidden, labels, torch.tensor(8, device=device))
    if [param.grad_dtype for param in layer_params] != expected:
        raise RuntimeError("Chunk backward changed the decoder grad_dtype")
    loss.backward()


def _exercise_cp_vocab_parallel(device, world_size, *, z_loss_weight):
    # Each CP rank holds 1/cp of the tokens and of the lm_head vocab rows. The
    # loss and metrics summed over CP, the hidden-state gradient, and the
    # lm_head gradient must match a full-vocab reference. Only the last rank
    # has ignored labels, so the ranks hold different numbers of valid tokens.
    mesh = init_device_mesh(
        device.type, (1, world_size, 1), mesh_dim_names=("dp", "cp", "tp")
    )
    rank = mesh.get_local_rank("cp")
    num_local_tokens, dim, vocab = 4, 8, 16
    torch.manual_seed(0)
    hidden = torch.randn(num_local_tokens * world_size, dim, device=device)
    weight = torch.randn(vocab, dim, device=device)
    labels = torch.randint(vocab, (num_local_tokens * world_size,), device=device)
    labels[-num_local_tokens::2] = IGNORE_INDEX
    num_valid = (labels != IGNORE_INDEX).sum()

    reference_hidden = hidden.clone().requires_grad_()
    reference_weight = weight.clone().requires_grad_()
    logits = reference_hidden @ reference_weight.T
    ce = F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX, reduction="sum")
    reference_loss = ce
    reference_metrics = {}
    if z_loss_weight is not None:
        lse = torch.logsumexp(logits, dim=-1)
        z = torch.where(labels != IGNORE_INDEX, lse.square(), 0).sum()
        reference_loss = ce + z_loss_weight * z
        reference_metrics = {
            "ce_loss/mean": ce / num_valid,
            "z_loss/mean": z / num_valid,
        }
    (reference_loss / num_valid).backward()

    own_tokens = slice(rank * num_local_tokens, (rank + 1) * num_local_tokens)
    vocab_rows = slice(rank * vocab // world_size, (rank + 1) * vocab // world_size)
    lm_head = (
        Linear.Config(
            in_features=dim,
            out_features=vocab // world_size,
            inplace_wgrad_accum=False,
            sharding_config=cp_vocab_parallel_lm_head_sharding_config(),
        )
        .build()
        .to(device)
    )
    with torch.no_grad():
        lm_head.weight.copy_(weight[vocab_rows])
    loss_fn = ChunkedLossWrapper.Config(
        num_chunks=2,
        loss_fn=CrossEntropyLoss.Config(
            global_vocab_size=vocab, z_loss_weight=z_loss_weight
        ),
    ).build()
    loss_fn.set_lm_head(lm_head)
    local_hidden = hidden[own_tokens].clone().requires_grad_()
    with set_current_spmd_mesh(mesh):
        loss, metrics = loss_fn(local_hidden, labels[own_tokens], num_valid)
    loss.backward()

    loss = loss.detach()
    for value in (loss, *metrics.values()):
        dist.all_reduce(value, group=mesh.get_group("cp"))
    torch.testing.assert_close(loss, reference_loss.detach() / num_valid)
    torch.testing.assert_close(metrics, reference_metrics)
    torch.testing.assert_close(local_hidden.grad, reference_hidden.grad[own_tokens])
    torch.testing.assert_close(lm_head.weight.grad, reference_weight.grad[vocab_rows])


class _Embedder(torch.nn.Module):
    def forward(self, tokens):
        return self.tok_embeddings(tokens)


def _exercise_cp_vocab_parallel_tied(device):
    # DP2 x CP2 with the token embedding and lm_head sharing one CP-sharded
    # weight in one FSDP unit, as apply_to_decoder builds it. The tied weight
    # gets both the embedding and the lm_head gradient, reduced over DP only.
    mesh = init_device_mesh(device.type, (2, 2, 1), mesh_dim_names=("dp", "cp", "tp"))
    dp_rank, cp_rank = mesh.get_local_rank("dp"), mesh.get_local_rank("cp")
    num_local_tokens, dim, vocab = 4, 8, 16
    num_tokens = num_local_tokens * 2
    torch.manual_seed(0)
    weight = torch.randn(vocab, dim, device=device)
    tokens = torch.randint(vocab, (2, num_tokens), device=device)
    labels = torch.randint(vocab, (2, num_tokens), device=device)
    labels[-1, ::3] = IGNORE_INDEX
    num_valid = (labels != IGNORE_INDEX).sum()

    reference_weight = weight.clone().requires_grad_()
    for dp in range(2):
        logits = F.embedding(tokens[dp], reference_weight) @ reference_weight.T
        loss = F.cross_entropy(
            logits, labels[dp], ignore_index=IGNORE_INDEX, reduction="sum"
        )
        (loss / num_valid).backward()

    vocab_rows = slice(cp_rank * vocab // 2, (cp_rank + 1) * vocab // 2)
    own_tokens = slice(cp_rank * num_local_tokens, (cp_rank + 1) * num_local_tokens)
    model = _Embedder()
    model.tok_embeddings = VocabParallelEmbedding.Config(
        num_embeddings=vocab,
        embedding_dim=dim,
        sharding_config=cp_vocab_parallel_token_embedding_sharding_config(),
    ).build()
    model.lm_head = Linear.Config(
        in_features=dim,
        out_features=vocab // 2,
        inplace_wgrad_accum=False,
        sharding_config=cp_vocab_parallel_lm_head_sharding_config(),
    ).build()
    with torch.no_grad():
        model.lm_head.weight.copy_(weight[vocab_rows])
    model.tok_embeddings.weight = model.lm_head.weight
    dp_cp_mesh = mesh["dp", "cp"]._flatten("dp_cp")
    dp_only = ShardPlacementResult(
        placement=None, mesh_info=FSDPMeshInfo(mesh=mesh["dp"], shard_mesh_dim=0)
    )
    fully_shard(
        [model.tok_embeddings, model.lm_head],
        mesh=dp_cp_mesh,
        shard_placement_fn={model.lm_head.weight: dp_only}.get,
    )
    fully_shard(model, mesh=dp_cp_mesh)
    loss_fn = ChunkedLossWrapper.Config(
        num_chunks=2, loss_fn=CrossEntropyLoss.Config(global_vocab_size=vocab)
    ).build()
    loss_fn.set_lm_head(model.lm_head)
    set_spmd_meshes(dense_mesh=mesh, sparse_mesh=None, dense_sp_enabled=False)
    with set_current_spmd_mesh(mesh):
        hidden = model(tokens[dp_rank, own_tokens])
        loss, _ = loss_fn(hidden, labels[dp_rank, own_tokens], num_valid)
    loss.backward()

    # FSDP averages the gradient over the DP ranks of the DP-only mesh.
    torch.testing.assert_close(
        model.lm_head.weight.grad.full_tensor(),
        reference_weight.grad[vocab_rows] / 2,
    )


class TestChunkedLossFSDP(DTensorTestBase):
    device_type = "cpu"

    @property
    def world_size(self):
        return 4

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
                            # The head group is not gathered again in backward:
                            # projection is, and so is a separately sharded norm.
                            # FSDP stops implicit backward prefetch at each
                            # forward's start, here the chunks' head forward, so
                            # norm's gather no longer runs early inside loss_fn.
                            expected_gathers = (
                                0 if frozen else (2 if layout == "separate" else 1)
                            )
                            if all_gather.call_count != expected_gathers:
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
        _exercise_mixed_precision_grad_dtype(device)
        for z_loss_weight in (None, 1e-2):
            _exercise_cp_vocab_parallel(
                device, self.world_size, z_loss_weight=z_loss_weight
            )
        _exercise_cp_vocab_parallel_tied(device)
