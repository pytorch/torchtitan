# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TP2 + EP2 parameter gradients match one device, with and without SP.

A missing or duplicated TP gradient reduction gives every TP rank the same
wrong gradient, so comparing ranks with each other cannot catch it; this test
compares each full gradient with an unparallelized copy of the model.

T: tokens, V: vocabulary.
"""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.tensor import distribute_tensor, DTensor
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.loss import cross_entropy_loss
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.deepseek_v4_1 import build_model_config

pytestmark = pytest.mark.multi_gpu

_NUM_TOKENS = 32


def _build(parallelism):
    # FP32 and the eager attention keep the comparison exact up to reduction
    # order; quantization would round differently on each side.
    config = build_model_config(
        "debugmodel_mm",
        parallelism=parallelism,
        seq_len=_NUM_TOKENS,
        indexer_loss_coeff=0.01,
        quantize=False,
        attention_backend="reference",
    )
    config.local_compile.regions = []
    return config


class TestDeepSeekV41TensorParallel(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @with_comms
    @parametrize("enable_sp", [True, False])
    def test_tp_gradients_match_one_device(self, enable_sp):
        torch.manual_seed(42)
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            # As in training, SPMD state is thread-local, so backward must run
            # on this thread.
            with torch.autograd.set_multithreading_enabled(False):
                self._compare(enable_sp=enable_sp)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def _compare(self, *, enable_sp):
        device = torch.device(self.device_type, self.rank)
        generator = torch.Generator().manual_seed(0)
        tokens_T = torch.randint(0, 2048, (_NUM_TOKENS,), generator=generator)
        labels_T = torch.randint(0, 2048, (_NUM_TOKENS,), generator=generator)
        types_T = torch.tensor([-1, -1, 0, 1, 1, 2, 1, 1, 2, 3] + [-1] * 22)
        pixels = torch.randn(36, 12, generator=generator)
        grid_thw = torch.tensor([[1, 6, 6]])
        tokens_T, labels_T, types_T, pixels, grid_thw = (
            t.to(device) for t in (tokens_T, labels_T, types_T, pixels, grid_thw)
        )

        # One device: the same weights on every rank, no parallelism.
        reference = _build(ParallelismConfig()).build()
        reference.to(device)
        reference.init_states(buffer_device=device)
        reference.train()
        logits_TV = reference(
            tokens_T,
            token_types=types_T,
            pixel_values=pixels,
            grid_thw=grid_thw,
            aux_loss_denominators=torch.tensor([_NUM_TOKENS], device=device),
        )
        F.cross_entropy(logits_TV, labels_T, reduction="sum").backward()

        parallelism = ParallelismConfig(
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
            enable_sequence_parallel=enable_sp,
        )
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=2,
            pp=1,
            ep=2,
            world_size=2,
            enable_sequence_parallel=enable_sp,
        )
        config = _build(parallelism)
        with torch.device("meta"):
            model = config.build()
        model.parallelize(
            parallelism_context=context,
            precision=PrecisionConfig(
                dtype="float32", param_dtype="float32", reduce_dtype="float32"
            ),
            parallelism=parallelism,
            local_compile=config.local_compile,
            activation_remat=None,
            dump_folder=str(Path(self.file_name).parent),
        )
        with context.activate_spmd():
            model.to_empty(device=device)
            model.init_states(buffer_device=device)
            with torch.no_grad():
                expected = dict(reference.state_dict())
                for name, value in model.state_dict().items():
                    source = expected[name]
                    if isinstance(value, DTensor):
                        value.to_local().copy_(
                            distribute_tensor(
                                source, value.device_mesh, value.placements
                            ).to_local()
                        )
                    else:
                        value.copy_(source)
            model.train()
            inputs, labels, model_kwargs, _ = model.preprocess_inputs(
                {
                    "input": tokens_T,
                    "labels": labels_T,
                    "positions": torch.arange(_NUM_TOKENS, device=device),
                    "padding_mask": torch.zeros(
                        _NUM_TOKENS, dtype=torch.bool, device=device
                    ),
                    "token_types": types_T,
                    "pixel_values": pixels,
                    "grid_thw": grid_thw,
                },
                parallelism_context=context,
                parallelism=parallelism,
                global_routing_token_counts=torch.tensor([_NUM_TOKENS], device=device),
            )
            # The vocab-sharded logits need the vocab-parallel loss.
            cross_entropy_loss(
                model(inputs, **model_kwargs),
                labels,
                global_vocab_size=config.lm_head.out_features,
                reduction="sum",
            ).backward()

        reference_grads = {
            name: parameter.grad
            for name, parameter in reference.named_parameters()
            if parameter.grad is not None
        }
        # Near-cancelling tiny gradients (e.g. some mHC biases) are dominated by
        # reduction-order noise; a reduction bug also scales the large
        # gradients of the same module.
        threshold = 1e-3 * max(grad.norm() for grad in reference_grads.values())
        for name, parameter in model.named_parameters():
            expected_grad = reference_grads.get(name)
            if expected_grad is None or expected_grad.norm() < threshold:
                continue
            grad = parameter.grad
            assert grad is not None, name
            grad = grad.full_tensor() if isinstance(grad, DTensor) else grad
            # A missing or duplicated reduction scales a gradient by the TP
            # degree; reduction order alone stays far inside this bound.
            scale = (grad * expected_grad).sum() / expected_grad.square().sum()
            assert 0.95 < scale.item() < 1.05, (name, scale.item())
            # A mis-sliced shard keeps the scale near 1 but not the direction;
            # FP32 noise here stays below 1e-2 (largest: router gates).
            error = (grad - expected_grad).norm() / expected_grad.norm()
            assert error.item() < 2e-2, (name, error.item())


instantiate_parametrized_tests(TestDeepSeekV41TensorParallel)
