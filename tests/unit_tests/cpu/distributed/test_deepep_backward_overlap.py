# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the DeepEP backward launch/wait wrappers.

Communication is mocked: these tests check the wrapper protocol and fake kernels,
not CUDA communication or numerical equivalence of DeepEP kernels. Importing the
production wrappers requires the optional DeepEP and torch_remat packages.
"""

import gc
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

pytest.importorskip("deep_ep")
pytest.importorskip("torch_remat")

from torchtitan.distributed.deepep import deepep


@pytest.fixture
def cuda_streams(monkeypatch):
    state = SimpleNamespace(current=object(), entered=[])

    @contextmanager
    def stream_context(stream):
        previous = state.current
        state.current = stream
        state.entered.append(stream)
        try:
            yield
        finally:
            state.current = previous

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: state.current)
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    return state


@pytest.fixture
def cached_handle(monkeypatch, cuda_streams):
    monkeypatch.setattr(deepep, "_handle_cache", {})
    monkeypatch.setattr(deepep, "_pending_dispatch_bwd_cache", {})
    key, handle_id = deepep._get_next_handle_id()
    handle = object()
    deepep._handle_cache[key] = handle
    return handle_id, handle


@pytest.mark.parametrize("with_scores", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_launch_defers_wait_and_preserves_synchronous_outputs(
    monkeypatch, cached_handle, cuda_streams, with_scores, input_dtype
):
    handle_id, handle = cached_handle
    grad_recv_x = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    grad_recv_scores = (
        torch.arange(8, dtype=torch.bfloat16).reshape(4, 2) if with_scores else None
    )
    combined_x = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8)
    combined_scores = (
        torch.arange(6, dtype=torch.float32).reshape(3, 2) if with_scores else None
    )
    calls = []

    def wait():
        calls.append("wait")
        return combined_x, combined_scores

    event = SimpleNamespace(current_stream_wait=Mock(side_effect=wait))

    def combine(x, **kwargs):
        assert x is grad_recv_x
        assert kwargs["handle"] is handle
        weights = kwargs["topk_weights"]
        if with_scores:
            torch.testing.assert_close(weights, grad_recv_scores.float())
            assert weights.dtype == torch.float32
        else:
            assert weights is None
        if kwargs.get("async_with_compute_stream"):
            assert kwargs["defer_epilogue"] is True
            calls.append("launch")
            return event
        return combined_x, combined_scores, None

    monkeypatch.setattr(deepep, "_buffer", SimpleNamespace(combine=combine))
    expected = deepep._dispatch_bwd_op_impl(
        grad_recv_x, grad_recv_scores, handle_id, 3, 2, input_dtype
    )
    get_stream = Mock(return_value=cuda_streams.current)
    monkeypatch.setattr(torch.cuda, "current_stream", get_stream)
    pending_id = deepep._launch_dispatch_bwd_op_impl(
        grad_recv_x, grad_recv_scores, handle_id
    )
    get_stream.assert_called_once_with(grad_recv_x.device)
    pending_key = pending_id.item()
    assert pending_id.device.type == "cpu"
    assert pending_id.dtype == torch.int64
    assert deepep._pending_dispatch_bwd_cache[pending_key] is event
    assert calls == ["launch"]
    event.current_stream_wait.assert_not_called()

    calls.append("independent_weight_gradient")
    actual = deepep._wait_dispatch_bwd_op_impl(
        grad_recv_x, pending_id, 3, 2, input_dtype
    )
    assert calls == ["launch", "independent_weight_gradient", "wait"]
    event.current_stream_wait.assert_called_once_with()
    assert pending_key not in deepep._pending_dispatch_bwd_cache
    assert deepep._handle_cache[handle_id.item()] is handle
    for result, reference in zip(actual, expected, strict=True):
        assert result.shape == reference.shape
        assert result.dtype == reference.dtype == input_dtype
        assert result.device == reference.device
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    if with_scores:
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)

    del pending_id
    gc.collect()
    event.current_stream_wait.assert_called_once_with()
    assert not cuda_streams.entered


@pytest.mark.parametrize("forward", [False, True])
def test_pending_id_finalizer_drains_on_launch_stream(
    monkeypatch, cached_handle, cuda_streams, forward
):
    handle_id, _ = cached_handle
    launch_stream = cuda_streams.current

    def wait():
        assert cuda_streams.current is launch_stream

    event = SimpleNamespace(current_stream_wait=Mock(side_effect=wait))
    buffer = Mock()
    monkeypatch.setattr(deepep, "_buffer", buffer)
    if forward:
        cache = {}
        monkeypatch.setattr(deepep, "_pending_dispatch_cache", cache)
        buffer.dispatch.return_value = event
        pending_id = deepep._launch_dispatch_op_impl(
            torch.empty(4, 8),
            torch.empty(4, 2, dtype=torch.int64),
            torch.empty(4, 2),
            8,
            4,
        )
    else:
        cache = deepep._pending_dispatch_bwd_cache
        buffer.combine.return_value = event
        pending_id = deepep._launch_dispatch_bwd_op_impl(
            torch.empty(4, 8), None, handle_id
        )
    pending_key = pending_id.item()
    assert pending_key in cache
    event.current_stream_wait.assert_not_called()

    other_stream = object()
    cuda_streams.current = other_stream
    del pending_id
    gc.collect()

    assert pending_key not in cache
    event.current_stream_wait.assert_called_once_with()
    assert cuda_streams.entered == [launch_stream]
    assert cuda_streams.current is other_stream


def test_failed_epilogue_removes_pending_entry(
    monkeypatch, cached_handle, cuda_streams
):
    handle_id, _ = cached_handle
    event = SimpleNamespace(
        current_stream_wait=Mock(side_effect=RuntimeError("epilogue failed"))
    )
    monkeypatch.setattr(
        deepep, "_buffer", SimpleNamespace(combine=Mock(return_value=event))
    )
    grad_recv_x = torch.empty(4, 8)
    pending_id = deepep._launch_dispatch_bwd_op_impl(grad_recv_x, None, handle_id)

    with pytest.raises(RuntimeError, match="epilogue failed"):
        deepep._wait_dispatch_bwd_op_impl(grad_recv_x, pending_id, 3, 2, torch.bfloat16)

    assert pending_id.item() not in deepep._pending_dispatch_bwd_cache
    del pending_id
    gc.collect()
    event.current_stream_wait.assert_called_once_with()
    assert not cuda_streams.entered


def test_abandoned_epilogue_failure_restores_stream_without_retry(
    monkeypatch, cached_handle, cuda_streams
):
    handle_id, _ = cached_handle
    launch_stream = cuda_streams.current

    def wait():
        assert cuda_streams.current is launch_stream
        raise RuntimeError("epilogue failed")

    event = SimpleNamespace(current_stream_wait=Mock(side_effect=wait))
    monkeypatch.setattr(
        deepep, "_buffer", SimpleNamespace(combine=Mock(return_value=event))
    )
    pending_id = deepep._launch_dispatch_bwd_op_impl(torch.empty(4, 8), None, handle_id)
    pending_key = pending_id.item()
    other_stream = object()
    cuda_streams.current = other_stream

    with pytest.raises(RuntimeError, match="epilogue failed"):
        deepep._finish_pending_dispatch(
            deepep._pending_dispatch_bwd_cache, pending_key, launch_stream
        )

    assert pending_key not in deepep._pending_dispatch_bwd_cache
    assert cuda_streams.current is other_stream
    del pending_id
    gc.collect()
    event.current_stream_wait.assert_called_once_with()
    assert cuda_streams.entered == [launch_stream]


def test_unsupported_deferred_combine_does_not_cache_pending_event(
    monkeypatch, cached_handle
):
    handle_id, _ = cached_handle
    monkeypatch.setattr(
        deepep,
        "_buffer",
        SimpleNamespace(
            combine=Mock(side_effect=TypeError("unexpected keyword defer_epilogue"))
        ),
    )
    with pytest.raises(RuntimeError, match="DeepEP v2.5"):
        deepep._launch_dispatch_bwd_op_impl(torch.empty(4, 8), None, handle_id)

    assert not deepep._pending_dispatch_bwd_cache


def test_fake_wait_reuses_original_token_symbol_without_new_dynamic_sizes():
    shape_env = ShapeEnv()
    num_recv_tokens = shape_env.create_unbacked_symint()
    num_tokens = shape_env.create_unbacked_symint()
    with FakeTensorMode(shape_env=shape_env):
        grad_recv_x = torch.empty(
            (num_recv_tokens, 16), dtype=torch.bfloat16, device="cuda"
        )
        handle_id = torch.empty(1, dtype=torch.int64, device="cpu")
        symbols_before = set(shape_env.var_to_range)
        pending_id = torch.ops.deepep.launch_dispatch_bwd(grad_recv_x, None, handle_id)
        grad_x, grad_scores = torch.ops.deepep.wait_dispatch_bwd(
            grad_recv_x, pending_id, num_tokens, 2, torch.float32
        )

    assert pending_id.device.type == "cpu"
    assert pending_id.dtype == torch.int64
    assert pending_id.shape == (1,)
    assert grad_x.device.type == grad_scores.device.type == "cuda"
    assert grad_x.dtype == grad_scores.dtype == torch.float32
    assert grad_x.shape[0].node.expr == num_tokens.node.expr
    assert grad_scores.shape[0].node.expr == num_tokens.node.expr
    assert grad_x.shape[1] == 16
    assert grad_scores.shape[1] == 2
    assert set(shape_env.var_to_range) == symbols_before


def test_handle_keys_are_independent_and_exact(monkeypatch):
    # A Python float intermediary would lose adjacent integer keys here.
    monkeypatch.setattr(deepep, "_handle_counter", 2**53)
    key_a, token_a = deepep._get_next_handle_id()
    key_b, token_b = deepep._get_next_handle_id()

    assert (key_a, key_b) == (2**53 + 1, 2**53 + 2)
    for key, token in ((key_a, token_a), (key_b, token_b)):
        assert token.device.type == "cpu"
        assert token.dtype == torch.int64
        assert token.shape == (1,)
        assert token.item() == key
    assert token_a.data_ptr() != token_b.data_ptr()


def test_two_pending_combines_can_wait_out_of_order(monkeypatch, cached_handle):
    handle_id, _ = cached_handle
    x = torch.ones(4, 8)
    observed = []

    def combine(x, **kwargs):
        def wait():
            observed.append(x)
            return x, None

        return SimpleNamespace(current_stream_wait=wait)

    monkeypatch.setattr(deepep, "_buffer", SimpleNamespace(combine=combine))
    first = deepep._launch_dispatch_bwd_op_impl(x, None, handle_id)
    second = deepep._launch_dispatch_bwd_op_impl(x + 1, None, handle_id)
    assert first.item() != second.item()
    assert len(deepep._pending_dispatch_bwd_cache) == 2
    for token, value in ((second, x + 1), (first, x)):
        actual, _ = deepep._wait_dispatch_bwd_op_impl(x, token, 4, 2, x.dtype)
        torch.testing.assert_close(actual, value, rtol=0, atol=0)
    assert not deepep._pending_dispatch_bwd_cache
    with pytest.raises(KeyError):
        deepep._wait_dispatch_bwd_op_impl(x, first, 4, 2, x.dtype)
    del first, second
    gc.collect()
    assert len(observed) == 2
