# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import pytest
import torch
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import create_varlen_metadata_for_document
from torchtitan.models.inkling import build_model_config
from torchtitan.models.inkling.attention import short_convolution
from torchtitan.tools.utils import set_default_dtype

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires the CUDA short convolution kernel",
)


@pytest.mark.parametrize("lengths", [(19,), (7, 1, 8, 3)], ids=["dense", "packed"])
def test_residual_depthwise_convolution_and_gradients(lengths: tuple[int, ...]):
    rng = torch.Generator().manual_seed(42)
    channels, width = 16, 4
    x = torch.randn(sum(lengths), channels, generator=rng).bfloat16().requires_grad_()
    weight = torch.randn(channels, 1, width, generator=rng, requires_grad=True)
    probe = torch.randn(x.shape, generator=rng).bfloat16()
    positions = torch.cat([torch.arange(length) for length in lengths]).cuda()
    offsets = None
    if len(lengths) > 1:
        # The final physical segment is padding; unused metadata slots repeat T.
        offsets = create_varlen_metadata_for_document(
            positions,
            padding_mask=torch.arange(x.size(0), device="cuda") >= sum(lengths[:-1]),
            max_num_documents=len(lengths) - 1,
            max_context_length=max(lengths),
        ).cu_seq_q

    x_cuda = x.detach().cuda()
    weight_cuda = weight.detach().cuda()
    if len(lengths) > 1:
        x_cuda = x_cuda.T.contiguous().T
        weight_cuda = weight_cuda.transpose(0, 2).contiguous().transpose(0, 2)
    x_cuda.requires_grad_()
    weight_cuda.requires_grad_()
    actual = short_convolution(x_cuda, weight_cuda, positions, cu_seqlens=offsets)
    dx, dw = torch.autograd.grad(actual, (x_cuda, weight_cuda), probe.cuda())

    # Each document has independent zero history. Differentiate the two input
    # branches separately, as the residual and convolution both read BF16 x.
    expected_docs = []
    for doc in x.split(lengths):
        conv = F.conv1d(
            doc.double().T, weight.double(), groups=channels, padding=width - 1
        )[:, : len(doc)].T
        expected_docs.append((conv + doc.double()) / math.sqrt(width + 1))
    expected = torch.cat(expected_docs).bfloat16()
    expected_dx, expected_dw = torch.autograd.grad(expected, (x, weight), probe)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(dx.cpu(), expected_dx, rtol=0, atol=0)
    # dW sums up to T FP32 products; its reduction order is backend dependent.
    torch.testing.assert_close(dw.cpu(), expected_dw, rtol=2e-6, atol=2e-6)


def test_decoder_preserves_document_boundaries_without_metadata():
    torch.manual_seed(42)
    config = build_model_config(
        "debug-small", seq_len=16, parallelism=ParallelismConfig()
    )
    with torch.device("cuda"), set_default_dtype(torch.bfloat16):
        model = config.build()
        model.init_states()
        embeddings = torch.randn(12, config.dim, requires_grad=True)
        positions = torch.cat([torch.arange(7), torch.arange(5)])

    logits = model.forward_embeddings(embeddings, positions=positions)
    with torch.no_grad():
        independent = model.forward_embeddings(embeddings[7:])
    # Packing changes the shapes of BF16 expert matmuls, but not document visibility.
    eps = torch.finfo(embeddings.dtype).eps
    torch.testing.assert_close(logits[7:], independent, rtol=eps, atol=eps)
    (grad,) = torch.autograd.grad(logits[7:, 0].sum(), embeddings)
    assert not grad[:7].count_nonzero()
    assert grad[7:].count_nonzero()
