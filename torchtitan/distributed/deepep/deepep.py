# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
DeepEP v2 primitives for MoE Expert Parallel, on the unified ``EPBuffer`` API.

DeepEP v2 (>= 2.0.0) collapses the v1 two-path design -- high-throughput (HT,
``buffer.dispatch``/``combine``) and low-latency (LL,
``buffer.low_latency_dispatch``/``combine``) -- into a SINGLE ``dispatch``/``combine``
on ``deep_ep.EPBuffer`` (``ElasticBuffer`` before v2.5). There is one buffer, one
dispatch/combine op pair (plus the split launch/wait dispatch and the backward ops), and one
``DispatchState`` for both modes; only ``dispatch`` branches. The branch is chosen at
runtime by the GRAD context, not by prefill-vs-decode: ``dispatch_tokens`` forces the
compact path whenever ``torch.is_grad_enabled()`` (training), so the expand path is taken
only by an inference forward (no grad) that also set ``cuda_graph_compatible=True`` -- which covers
BOTH prefill and decode. Combine is handle-driven and mode-agnostic.

- training (``cuda_graph_compatible=False``, the default; also forced under autograd): ``do_expand=False`` +
  ``do_cpu_sync=True`` -- a compact, deduplicated layout. ``_permute_tokens`` gathers it
  into expert-major order using ``handle.num_recv_tokens_per_expert_list`` for the grouped
  GEMM. Full autograd is provided by the custom ops below (dispatch backward is a combine,
  combine backward is a dispatch). The total received count is data-dependent and needs a
  host sync, so this path is NOT CUDA-graph-compatible.
- inference -- BOTH prefill and decode (``cuda_graph_compatible=True``, under no_grad): ``do_expand=True`` +
  ``do_cpu_sync=False`` -- the static "one-token-per-expert-slot" expanding layout,
  routing-independent (correct even as gating changes between captured replays) and with no
  host sync, so the MoE forward is CUDA-graph-capturable. Per-expert offsets come from the
  device-side ``handle.psum_num_recv_tokens_per_expert`` (no CPU sync). Inference-only: the
  expanding layout "must not be backward" per the DeepEP kernels.

Routing scores are applied in plain PyTorch, so autograd handles the score
gradient, the custom ops stay pure communication, and combine works unchanged
in both modes (``combine`` ignores ``topk_weights`` in expand mode anyway).
"""

import weakref
from dataclasses import dataclass

import torch
import torch_remat as remat
from torch.distributed import ProcessGroup

try:
    from deep_ep import EPBuffer
except ImportError:
    try:
        # DeepEP < 2.5 named the unified buffer ``ElasticBuffer``.
        from deep_ep import ElasticBuffer as EPBuffer
    except ImportError as e:
        raise ImportError(
            "DeepEP v2 (>= 2.0.0, EPBuffer or ElasticBuffer) is required for this "
            "module. Install from: https://github.com/deepseek-ai/DeepEP"
        ) from e


# Global buffer (single buffer per process, recreated if the group changes or a
# larger size is needed). v2 uses ONE buffer for both training and inference.
_buffer: EPBuffer | None = None

# Global cache for dispatch handles (EPHandle objects), keyed by an int handle_id.
# The torch.library custom ops can only pass tensors across the op boundary, so we
# smuggle the opaque EPHandle through a CPU int64 handle_id tensor + this cache.
# SAC saves the handle_id tensor; we use it to retrieve the non-tensor handle.
# Combine removes the entry it uses. Under FullAC with absorbed scores, dispatch
# replays while combine is saved. A finalizer in _dispatch_op_impl removes unused
# replay handles.
# TODO: Return opaque handles and delete this cache once upstream supports them:
# https://github.com/meta-pytorch/remat/issues/10
_handle_cache: dict = {}
_handle_counter: int = 0

# Deferred dispatches (DeepEP v2.5 ``defer_epilogue``) between ``launch_dispatch`` and
# ``wait_dispatch``, keyed like the handles by a CPU int64 pending_id tensor.
_pending_dispatch_cache: dict = {}

# Deferred backward combines between ``launch_dispatch_bwd`` and
# ``wait_dispatch_bwd``. Keep each event alive until its reduce epilogue runs.
_pending_dispatch_bwd_cache: dict = {}
# Cached gradient dispatches retain their output and event until the wait.
_pending_combine_bwd_cache: dict = {}


def _get_next_handle_id() -> torch.Tensor:
    """Generate a unique handle_id tensor on CPU to avoid a GPU-CPU sync."""
    global _handle_counter
    _handle_counter += 1
    return torch.tensor([_handle_counter], dtype=torch.int64, device="cpu")


# ============================================================================
# Custom Op Registration for SAC Integration + autograd
# ============================================================================
#
# EPBuffer.dispatch/combine are not autograd-aware. We wrap them in
# torch.library custom ops so (a) SAC saves the comm outputs instead of recomputing
# them and (b) we attach manual backward: dispatch backward is a combine and combine
# backward is a dispatch (the DeepEP forward/backward duality). The opaque EPHandle
# is passed across the op boundary via a CPU handle_id + _handle_cache.
#
# Every op has a fake kernel and the backward communications are ops of their own
# (``dispatch_bwd``/``combine_bwd``), so the whole training step can be traced with
# fake tensors (the graph trainer): no DeepEP call runs at trace time and the
# data-dependent received row count becomes an unbacked size.

_lib = torch.library.Library("deepep", "DEF")

# dispatch returns: (recv_x, recv_topk_idx, recv_scores, num_recv_per_expert, handle_id).
# recv_topk_idx is the per-received-token local-expert assignment, used by the compact
# path to gather tokens into expert-major order (it is an empty placeholder in expand mode,
# whose static layout is already expert-grouped). num_local_experts only sizes the
# per-expert counts of the fake kernel.
_lib.define(
    "dispatch(Tensor x, Tensor topk_idx, Tensor topk_weights, "
    "int num_experts, int num_local_experts, int num_tokens_per_rank, "
    "bool cuda_graph_compatible) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
)
# launch_dispatch/wait_dispatch split the compact training dispatch into the
# asynchronous launch (DeepEP v2.5 ``defer_epilogue``) and the host-synchronized
# epilogue that materializes the received tokens. Work queued between the two ops
# runs while the dispatch is in flight; ``dispatch_tokens`` queues nothing between
# them, the graph trainer schedules independent work there with a pass. The wait op
# takes the dispatch inputs so its outputs get the dispatch autograd edges.
_lib.define(
    "launch_dispatch(Tensor x, Tensor topk_idx, Tensor topk_weights, "
    "int num_experts, int num_tokens_per_rank) -> Tensor"
)
_lib.define(
    "wait_dispatch(Tensor x, Tensor topk_idx, Tensor topk_weights, Tensor pending_id, "
    "int num_local_experts) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
)
# The dispatch backward (a combine of the gradients) and the combine backward (a
# dispatch of the gradient over the cached layout) as ops, so a traced joint graph
# contains the backward communication instead of running DeepEP at trace time.
_lib.define(
    "dispatch_bwd(Tensor grad_recv_x, Tensor? grad_recv_scores, Tensor handle_id, "
    "SymInt num_tokens, int num_topk, ScalarType input_dtype) -> (Tensor, Tensor)"
)
# The graph trainer may split dispatch backward to schedule independent expert
# weight gradients while the combine communication is in flight. The CUDA tensor
# argument to wait also supplies its device and hidden size to the fake kernel.
_lib.define(
    "launch_dispatch_bwd(Tensor grad_recv_x, Tensor? grad_recv_scores, "
    "Tensor handle_id) -> Tensor"
)
_lib.define(
    "wait_dispatch_bwd(Tensor grad_recv_x, Tensor pending_id, SymInt num_tokens, "
    "int num_topk, ScalarType input_dtype) -> (Tensor, Tensor)"
)
# combine returns: combined_x. ``will_backward`` is the caller's outer grad state
# (torch.is_grad_enabled() evaluated before the op): it is the only reliable signal for
# whether a backward will consume the cached handle, since inside a custom-op forward
# autograd disables grad regardless of the outer context. When False (generator no_grad /
# inference), the op frees the handle itself. ``num_tokens`` (the dispatch input row
# count) sizes the fake kernel's output.
_lib.define(
    "combine(Tensor x, Tensor handle_id, bool will_backward, SymInt num_tokens) -> Tensor"
)
_lib.define(
    "combine_bwd(Tensor grad_combined, Tensor handle_id, SymInt num_recv_tokens) -> Tensor"
)
_lib.define("launch_combine_bwd(Tensor grad_combined, Tensor handle_id) -> Tensor")
_lib.define(
    "wait_combine_bwd(Tensor grad_combined, Tensor pending_id, SymInt num_recv_tokens) -> Tensor"
)
# Ordered effects, so graph-level selective checkpointing (the graph trainer's memory
# policy) saves both ops instead of replaying them in backward. DeepEP assigns receive
# slots with atomics, so a replayed dispatch can receive rows in another order, while
# backward routes the gradients with the forward's handle. torch_remat ignores effects
# and follows the enclosing regions' recompute settings. Dispatch replay requires a
# deterministic buffer; absorbed combine is never replayed.
for _op_name in (
    "dispatch",
    "launch_dispatch",
    "wait_dispatch",
    "dispatch_bwd",
    "launch_dispatch_bwd",
    "wait_dispatch_bwd",
    "combine",
    "combine_bwd",
    "launch_combine_bwd",
    "wait_combine_bwd",
):
    _lib._register_effectful_op(f"deepep::{_op_name}", torch.library.EffectType.ORDERED)


# Fallback dispatch/combine SM count when deep_ep's bandwidth heuristic cannot run
# (see _resolve_dispatch_num_sms). num_sms only affects performance, not correctness;
# 20 matches vLLM's deep_ep integration (all2all.py uses num_sms=20).
_DEEPEP_MULTINODE_NUM_SMS = 20


def _resolve_dispatch_num_sms(buffer, num_experts: int, num_topk: int) -> int:
    """SM count for the dispatch kernel (also reused by combine via the handle).

    deep_ep's get_theoretical_num_sms() derives the count from link bandwidths,
    but its RDMA-bandwidth auto-detect can report 0 GB/s on some multi-node
    topologies, making the heuristic divide by zero. On that failure, fall back
    to a fixed count (_DEEPEP_MULTINODE_NUM_SMS); num_sms only affects
    performance, not correctness. dispatch() stores the value on the returned
    handle and combine() reuses it.
    """
    try:
        return buffer.get_theoretical_num_sms(num_experts, num_topk)
    except ZeroDivisionError:
        num_device_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
        return min(_DEEPEP_MULTINODE_NUM_SMS, num_device_sms)


def _dispatch_outputs(
    recv_x: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    recv_scores: torch.Tensor,
    handle,
    cuda_graph_compatible: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cache the handle and build the op outputs shared by the dispatch ops."""
    handle_id = _get_next_handle_id()
    handle_key = handle_id.item()
    _handle_cache[handle_key] = handle
    # weakref.finalize(obj, fn) calls fn() once obj is garbage-collected.
    weakref.finalize(handle_id, lambda: _handle_cache.pop(handle_key, None))

    # Per-local-expert received-token counts for the grouped GEMM.
    if cuda_graph_compatible:
        # Expand mode: no host sync allowed. Recover per-expert counts from the
        # device-side inclusive prefix sum (expert_alignment defaults to 1, so this is
        # a plain prefix sum). RoutedExperts.forward cumsums these into grouped-mm offs.
        psum = handle.psum_num_recv_tokens_per_expert
        num_recv_per_expert = torch.diff(psum, prepend=psum.new_zeros(1)).to(
            torch.int32
        )
        # Expand layout is already expert-grouped; no gather needed -> empty placeholder
        # (a torch.library op must return a Tensor, not None).
        recv_topk_idx = recv_x.new_empty(0, dtype=torch.long)
    else:
        # Compact mode: exact counts are a CPU list (available after the host sync).
        num_recv_per_expert = torch.tensor(
            handle.num_recv_tokens_per_expert_list, dtype=torch.int32, device="cpu"
        )
    return recv_x, recv_topk_idx, recv_scores, num_recv_per_expert, handle_id


def _fake_dispatch_outputs(
    x: torch.Tensor, topk_idx: torch.Tensor, num_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fake compact dispatch outputs; the received row count is an unbacked size."""
    num_recv = torch.library.get_ctx().new_dynamic_size()
    num_topk = topk_idx.shape[1]
    recv_x = x.new_empty((num_recv, x.shape[1]))
    recv_topk_idx = topk_idx.new_empty((num_recv, num_topk))
    recv_scores = x.new_empty((num_recv, num_topk), dtype=torch.float32)
    num_recv_per_expert = torch.empty(
        num_local_experts, dtype=torch.int32, device="cpu"
    )
    handle_id = torch.empty(1, dtype=torch.int64, device="cpu")
    return recv_x, recv_topk_idx, recv_scores, num_recv_per_expert, handle_id


@torch.library.impl(_lib, "dispatch", "CUDA")
def _dispatch_op_impl(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    num_local_experts: int,
    num_tokens_per_rank: int,
    cuda_graph_compatible: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute DeepEP v2 dispatch.

    ``cuda_graph_compatible=False`` (training / any grad-enabled forward): the COMPACT (non-expand)
    layout. ``recv_x`` is
    DEDUPLICATED -- one row per unique received token -- while ``recv_topk_idx`` gives each
    token's local-expert assignments (-1 for picks not on this rank). ``dispatch_tokens``
    gathers this into expert-major order for the grouped GEMM (matching the v1 path). A host
    sync gives exact per-expert counts, so it is NOT CUDA-graph-compatible.
    ``cuda_graph_compatible=True`` (inference, both prefill and decode): the static ``do_expand`` layout, already
    expert-grouped (tokens packed in ``[0:sum(counts)]``, tail unused) with no host sync, so
    the forward is CUDA-graph-capturable; per-expert counts come from the device-side
    ``psum_num_recv_tokens_per_expert``.
    """
    del num_local_experts  # the counts come from the handle; the fake kernel needs it
    buffer = _buffer
    assert buffer is not None, "Buffer must be initialized before dispatch"

    # Resolve num_sms ourselves and pass it explicitly: the resolver calls deep_ep's
    # bandwidth heuristic but catches its multi-node RDMA-bandwidth divide-by-zero, so
    # dispatch() never falls into that heuristic internally with the default num_sms=0.
    # See _resolve_dispatch_num_sms.
    num_sms = _resolve_dispatch_num_sms(buffer, num_experts, topk_idx.shape[1])
    recv_x, recv_topk_idx, recv_scores, handle, _event = buffer.dispatch(
        x,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        # Denote C = num_tokens_per_rank. DeepEP uses C as the per-rank layout stride
        # (global token ID = rank * C + local token ID) and, in expand mode,
        # to size recv_x. MoE physically pads x so C is identical across ranks.
        num_max_tokens_per_rank=num_tokens_per_rank,
        num_sms=num_sms,
        do_expand=cuda_graph_compatible,
        do_cpu_sync=not cuda_graph_compatible,
    )
    return _dispatch_outputs(
        recv_x, recv_topk_idx, recv_scores, handle, cuda_graph_compatible
    )


@torch.library.register_fake("deepep::dispatch")
def _dispatch_op_fake(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    num_local_experts: int,
    num_tokens_per_rank: int,
    cuda_graph_compatible: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if cuda_graph_compatible:
        raise NotImplementedError(
            "The expand dispatch layout (cuda_graph_compatible=True) has no fake kernel"
        )
    return _fake_dispatch_outputs(x, topk_idx, num_local_experts)


def _finish_pending_dispatch(
    pending_cache: dict, pending_key: int, compute_stream: torch.cuda.Stream
) -> None:
    """Drain an abandoned dispatch or combine before releasing its retained input tensors."""
    event = pending_cache.pop(pending_key, None)
    if event is not None:
        # With EP_AVOID_RECORD_STREAM=1 the event owns the communication inputs.
        # Queue the wait and epilogue on the launch stream before releasing them,
        # so subsequent allocator reuse on that stream remains ordered.
        with torch.cuda.stream(compute_stream):
            event.current_stream_wait()


@torch.library.impl(_lib, "launch_dispatch", "CUDA")
def _launch_dispatch_op_impl(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    num_tokens_per_rank: int,
) -> torch.Tensor:
    """Launch a compact dispatch and defer its epilogue to ``wait_dispatch``."""
    buffer = _buffer
    assert buffer is not None, "Buffer must be initialized before dispatch"
    try:
        event = buffer.dispatch(
            x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_tokens_per_rank,
            num_sms=_resolve_dispatch_num_sms(buffer, num_experts, topk_idx.shape[1]),
            do_expand=False,
            do_cpu_sync=True,
            async_with_compute_stream=True,
            defer_epilogue=True,
        )
    except TypeError as e:
        raise RuntimeError(
            "Split dispatch requires DeepEP v2.5 or newer (defer_epilogue)"
        ) from e
    pending_id = _get_next_handle_id()
    pending_key = int(pending_id.item())
    _pending_dispatch_cache[pending_key] = event
    weakref.finalize(
        pending_id,
        _finish_pending_dispatch,
        _pending_dispatch_cache,
        pending_key,
        torch.cuda.current_stream(x.device),
    )
    return pending_id


@torch.library.register_fake("deepep::launch_dispatch")
def _launch_dispatch_op_fake(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    num_tokens_per_rank: int,
) -> torch.Tensor:
    return torch.empty(1, dtype=torch.int64, device="cpu")


@torch.library.impl(_lib, "wait_dispatch", "CUDA")
def _wait_dispatch_op_impl(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    pending_id: torch.Tensor,
    num_local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the deferred epilogue of ``launch_dispatch`` on the current stream."""
    del num_local_experts  # the counts come from the handle; the fake kernel needs it
    event = _pending_dispatch_cache.pop(pending_id.item())
    recv_x, recv_topk_idx, recv_scores, handle = event.current_stream_wait()
    return _dispatch_outputs(recv_x, recv_topk_idx, recv_scores, handle, False)


@torch.library.register_fake("deepep::wait_dispatch")
def _wait_dispatch_op_fake(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    pending_id: torch.Tensor,
    num_local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _fake_dispatch_outputs(x, topk_idx, num_local_experts)


@torch.library.impl(_lib, "dispatch_bwd", "CUDA")
def _dispatch_bwd_op_impl(
    grad_recv_x: torch.Tensor,
    grad_recv_scores: torch.Tensor | None,
    handle_id: torch.Tensor,
    num_tokens: int,
    num_topk: int,
    input_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward for dispatch: a combine of the gradients.

    The combine reduces grad_recv_x back to the original tokens (grad for x); passing
    grad_recv_scores as the combine's topk_weights yields the gradient for the
    dispatched routing scores (DeepEP combine returns the reduced weights too). The
    score gradient is an empty placeholder when no score gradient was requested.
    """
    buffer = _buffer
    assert buffer is not None, "Buffer must be initialized before combine"
    handle = _handle_cache.get(handle_id.item())
    assert handle is not None, f"Handle not found for handle_id={handle_id.item()}"

    grad_x, grad_scores, _event = buffer.combine(
        grad_recv_x,
        handle=handle,
        topk_weights=grad_recv_scores.float() if grad_recv_scores is not None else None,
    )
    return _dispatch_bwd_outputs(grad_x, grad_scores, num_tokens, num_topk, input_dtype)


def _dispatch_bwd_outputs(
    grad_x: torch.Tensor,
    grad_scores: torch.Tensor | None,
    num_tokens: int,
    num_topk: int,
    input_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve the dispatch input dtype and the optional score placeholder."""
    grad_x = grad_x.to(input_dtype)
    if grad_scores is None:
        grad_scores = grad_x.new_empty((num_tokens, num_topk))
    return grad_x, grad_scores.to(input_dtype)


@torch.library.register_fake("deepep::dispatch_bwd")
def _dispatch_bwd_op_fake(
    grad_recv_x: torch.Tensor,
    grad_recv_scores: torch.Tensor | None,
    handle_id: torch.Tensor,
    num_tokens: int,
    num_topk: int,
    input_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fake_dispatch_bwd_outputs(grad_recv_x, num_tokens, num_topk, input_dtype)


def _fake_dispatch_bwd_outputs(
    grad_recv_x: torch.Tensor,
    num_tokens: int,
    num_topk: int,
    input_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_x = grad_recv_x.new_empty(
        (num_tokens, grad_recv_x.shape[1]), dtype=input_dtype
    )
    grad_scores = grad_recv_x.new_empty((num_tokens, num_topk), dtype=input_dtype)
    return grad_x, grad_scores


@torch.library.impl(_lib, "launch_dispatch_bwd", "CUDA")
def _launch_dispatch_bwd_op_impl(
    grad_recv_x: torch.Tensor,
    grad_recv_scores: torch.Tensor | None,
    handle_id: torch.Tensor,
) -> torch.Tensor:
    """Launch the dispatch gradient combine and defer its reduce epilogue."""
    buffer = _buffer
    assert buffer is not None, "Buffer must be initialized before combine"
    handle = _handle_cache.get(handle_id.item())
    assert handle is not None, f"Handle not found for handle_id={handle_id.item()}"

    compute_stream = torch.cuda.current_stream()
    try:
        event = buffer.combine(
            grad_recv_x,
            handle=handle,
            topk_weights=(
                grad_recv_scores.float() if grad_recv_scores is not None else None
            ),
            async_with_compute_stream=True,
            defer_epilogue=True,
        )
    except TypeError as e:
        raise RuntimeError(
            "Split dispatch backward requires DeepEP v2.5 or newer (defer_epilogue)"
        ) from e
    pending_id = _get_next_handle_id()
    pending_key = int(pending_id.item())
    _pending_dispatch_bwd_cache[pending_key] = event
    weakref.finalize(
        pending_id,
        _finish_pending_dispatch,
        _pending_dispatch_bwd_cache,
        pending_key,
        compute_stream,
    )
    return pending_id


@torch.library.register_fake("deepep::launch_dispatch_bwd")
def _launch_dispatch_bwd_op_fake(
    grad_recv_x: torch.Tensor,
    grad_recv_scores: torch.Tensor | None,
    handle_id: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(1, dtype=torch.int64, device="cpu")


@torch.library.impl(_lib, "wait_dispatch_bwd", "CUDA")
def _wait_dispatch_bwd_op_impl(
    grad_recv_x: torch.Tensor,
    pending_id: torch.Tensor,
    num_tokens: int,
    num_topk: int,
    input_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wait for the gradient combine and run its reduce epilogue."""
    del grad_recv_x  # CUDA dispatch and the fake kernel need this argument.
    event = _pending_dispatch_bwd_cache.pop(pending_id.item())
    grad_x, grad_scores = event.current_stream_wait()
    return _dispatch_bwd_outputs(grad_x, grad_scores, num_tokens, num_topk, input_dtype)


@torch.library.register_fake("deepep::wait_dispatch_bwd")
def _wait_dispatch_bwd_op_fake(
    grad_recv_x: torch.Tensor,
    pending_id: torch.Tensor,
    num_tokens: int,
    num_topk: int,
    input_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fake_dispatch_bwd_outputs(grad_recv_x, num_tokens, num_topk, input_dtype)


def _dispatch_setup_context(ctx, inputs, output):
    x, topk_idx, *_ = inputs
    *_, handle_id = output
    # Keep the handle_id tensor object itself (not through save_for_backward, whose
    # saved-tensor hooks may replace it by a detached copy): the cache entry lives as
    # long as this object, and the backward op looks the handle up at run time, so
    # tracing the forward never touches the cache.
    ctx.handle_id = handle_id
    ctx.input_dtype = x.dtype
    ctx.num_tokens = x.shape[0]
    ctx.num_topk = topk_idx.shape[1]
    ctx.num_inputs = len(inputs)


def _dispatch_backward(
    ctx,
    grad_recv_x,
    grad_recv_topk_idx,
    grad_recv_scores,
    grad_num_recv,
    grad_handle_id,
):
    """Backward for ``dispatch`` and ``wait_dispatch``; only x and the scores get grads.

    Backward only runs on the compact (cuda_graph_compatible=False) path; the expand layout
    is inference-only ("must not be backward"). recv_topk_idx is non-differentiable.
    """
    if grad_recv_x is None:
        return (None,) * ctx.num_inputs
    grad_x, grad_topk_weights = torch.ops.deepep.dispatch_bwd(
        grad_recv_x,
        grad_recv_scores,
        ctx.handle_id,
        ctx.num_tokens,
        ctx.num_topk,
        ctx.input_dtype,
    )
    if grad_recv_scores is None:
        grad_topk_weights = None
    return (grad_x, None, grad_topk_weights) + (None,) * (ctx.num_inputs - 3)


@torch.library.impl(_lib, "combine", "CUDA")
def _combine_op_impl(
    x: torch.Tensor, handle_id: torch.Tensor, will_backward: bool, num_tokens: int
) -> torch.Tensor:
    """Execute DeepEP v2 combine (pure reduction; scores already applied upstream).

    The combine is synchronous: the current stream waits for the communication before
    the op returns, so the result is valid in eager and in a traced graph alike.
    """
    del num_tokens  # the output shape comes from the handle; the fake kernel needs it
    buffer = _buffer
    assert buffer is not None, "Buffer must be initialized before combine"

    # When no backward will run (generator forward under no_grad/inference_mode), nothing
    # else frees the handle, so pop it here. When a backward will run (training), keep
    # it for dispatch_bwd/combine_bwd; the handle_id finalizer frees it afterwards.
    # ``will_backward`` is the caller's OUTER grad state -- inside this forward impl
    # torch.is_grad_enabled() is always False (autograd disables grad during forward), so it
    # cannot tell training from inference here.
    if not will_backward:
        handle = _handle_cache.pop(handle_id.item(), None)
    else:
        handle = _handle_cache.get(handle_id.item())
    assert handle is not None, f"Handle not found for handle_id={handle_id.item()}"

    combined, _combined_weights, _event = buffer.combine(
        x,
        handle=handle,
        topk_weights=None,
    )
    return combined


@torch.library.register_fake("deepep::combine")
def _combine_op_fake(
    x: torch.Tensor, handle_id: torch.Tensor, will_backward: bool, num_tokens: int
) -> torch.Tensor:
    return x.new_empty((num_tokens, x.shape[1]))


@torch.library.impl(_lib, "combine_bwd", "CUDA")
def _combine_bwd_op_impl(
    grad_combined: torch.Tensor, handle_id: torch.Tensor, num_recv_tokens: int
) -> torch.Tensor:
    """Backward for combine: a dispatch of the gradient over the cached layout."""
    del num_recv_tokens  # the output shape comes from the handle; the fake kernel needs it
    return _dispatch_cached_grad(grad_combined, handle_id, async_op=False)[0]


def _dispatch_cached_grad(
    grad_combined: torch.Tensor, handle_id: torch.Tensor, *, async_op: bool
) -> tuple:
    buffer = _buffer
    assert buffer is not None, "Buffer must be initialized before dispatch"
    handle = _handle_cache.get(handle_id.item())
    assert handle is not None, "Handle not found in combine backward"
    # The automatic SM heuristic runs before num_experts is inferred from
    # the cached handle, so reuse the SM count selected by forward dispatch.
    return buffer.dispatch(
        grad_combined,
        handle=handle,
        num_sms=handle.num_sms,
        do_cpu_sync=False,
        async_with_compute_stream=async_op,
    )


def _drain_combine_bwd(key: int, stream: torch.cuda.Stream) -> None:
    pending = _pending_combine_bwd_cache.pop(key, None)
    if pending is not None:
        with torch.cuda.stream(stream):
            pending[-1].current_stream_wait()


@torch.library.impl(_lib, "launch_combine_bwd", "CUDA")
def _launch_combine_bwd_op_impl(
    grad_combined: torch.Tensor, handle_id: torch.Tensor
) -> torch.Tensor:
    """Dispatch over the cached layout on the DeepEP communication stream."""
    pending_id = _get_next_handle_id()
    key = int(pending_id.item())
    stream = torch.cuda.current_stream(grad_combined.device)
    # Keep both input and dispatch result alive until the deterministic
    # post-wait hook finishes, including when record_stream is disabled.
    result = _dispatch_cached_grad(grad_combined, handle_id, async_op=True)
    _pending_combine_bwd_cache[key] = (grad_combined, *result)
    weakref.finalize(pending_id, _drain_combine_bwd, key, stream)
    return pending_id


@torch.library.register_fake("deepep::launch_combine_bwd")
def _launch_combine_bwd_op_fake(
    grad_combined: torch.Tensor, handle_id: torch.Tensor
) -> torch.Tensor:
    return torch.empty(1, dtype=torch.int64, device="cpu")


@torch.library.impl(_lib, "wait_combine_bwd", "CUDA")
def _wait_combine_bwd_op_impl(
    grad_combined: torch.Tensor, pending_id: torch.Tensor, num_recv_tokens: int
) -> torch.Tensor:
    pending = _pending_combine_bwd_cache.pop(pending_id.item())
    pending[-1].current_stream_wait()
    return pending[1]


@torch.library.register_fake("deepep::wait_combine_bwd")
def _wait_combine_bwd_op_fake(
    grad_combined: torch.Tensor, pending_id: torch.Tensor, num_recv_tokens: int
) -> torch.Tensor:
    return grad_combined.new_empty((num_recv_tokens, grad_combined.shape[1]))


@torch.library.register_fake("deepep::combine_bwd")
def _combine_bwd_op_fake(
    grad_combined: torch.Tensor, handle_id: torch.Tensor, num_recv_tokens: int
) -> torch.Tensor:
    return grad_combined.new_empty((num_recv_tokens, grad_combined.shape[1]))


def _combine_setup_context(ctx, inputs, output):
    x, handle_id, _will_backward, _num_tokens = inputs
    # See _dispatch_setup_context for why the tensor object is kept directly.
    ctx.handle_id = handle_id
    ctx.num_recv_tokens = x.shape[0]


def _combine_backward(ctx, grad_combined):
    """Backward for combine; only x (the expert outputs) is differentiable."""
    grad_x = torch.ops.deepep.combine_bwd(
        grad_combined, ctx.handle_id, ctx.num_recv_tokens
    )
    return grad_x, None, None, None


torch.library.register_autograd(
    "deepep::dispatch", _dispatch_backward, setup_context=_dispatch_setup_context
)
torch.library.register_autograd(
    "deepep::wait_dispatch", _dispatch_backward, setup_context=_dispatch_setup_context
)
torch.library.register_autograd(
    "deepep::combine", _combine_backward, setup_context=_combine_setup_context
)


def get_hidden_bytes(x: torch.Tensor) -> int:
    """Bytes for one token's hidden vector (>= 2 so fp8 and bf16 share a buffer)."""
    return x.size(1) * max(x.element_size(), 2)


def get_buffer(
    group: ProcessGroup,
    *,
    hidden: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    use_fp8_dispatch: bool = False,
    deterministic: bool = False,
) -> EPBuffer:
    """Get or create the process-global DeepEP v2 ``EPBuffer``.

    A single buffer serves both training and inference (v2 unified the HT/LL buffers).
    It is recreated only if the group changes or a larger buffer is needed. The size
    is computed analytically by ``get_buffer_size_hint`` from the MoE settings; v2
    needs ``num_max_tokens_per_rank`` (the max tokens any rank may dispatch in one
    forward) up front because the buffer is sized statically.

    Created with ``explicitly_destroy=True`` so the C++ destructor does NOT auto-run
    ``destroy()`` (-> ``cudaDeviceSynchronize`` + host barrier) on GC: that barrier
    inside a CUDA-graph capture aborts the capture. We never call ``destroy()`` (the
    buffer lives for the process; leaking the comm buffer at exit is fine). Matches
    vLLM's DeepEP buffer usage and the validated v1 low-latency CUDA graph path.

    ``deterministic=True`` makes two identical dispatches receive rows in the same
    order, at the cost of a sort per dispatch (see ``dispatch_tokens``). A
    deterministic buffer also serves callers that do not need it, so the shared
    buffer is recreated as deterministic once any caller asks for it, and kept so.
    """
    global _buffer
    needed_bytes = EPBuffer.get_buffer_size_hint(
        group,
        num_max_tokens_per_rank,
        hidden,
        num_topk=num_topk,
        use_fp8_dispatch=use_fp8_dispatch,
    )
    if _buffer is not None and _buffer.group == group:
        deterministic = deterministic or _buffer.deterministic
        if _buffer.num_bytes >= needed_bytes and _buffer.deterministic == deterministic:
            return _buffer
    _buffer = EPBuffer(
        group,
        num_bytes=needed_bytes,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        hidden=hidden,
        num_topk=num_topk,
        use_fp8_dispatch=use_fp8_dispatch,
        deterministic=deterministic,
        explicitly_destroy=True,
    )
    return _buffer


def _permute_tokens(
    hidden_states: torch.Tensor,
    dispatched_indices: torch.Tensor,
    dispatched_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather the compact (deduplicated) dispatch output into expert-major order.

    v2 non-expand ``recv_x`` has one row per unique received token, but a token routed to
    several local experts must appear once per expert for the grouped GEMM. This expands and
    sorts by expert id (a token's valid count comes from ``dispatched_indices != -1``),
    matching the validated v1 high-throughput path so numerics are identical.

    Args:
        hidden_states: Received tokens ``[num_recv_tokens, hidden]`` (deduplicated).
        dispatched_indices: Local expert ids per received token ``[num_recv_tokens, topk]``
            (-1 means a pick not assigned to a local expert).
        dispatched_scores: Routing scores ``[num_recv_tokens, topk]``.

    Returns:
        permuted_hidden_states: ``[num_all_tokens, hidden]`` sorted by expert.
        permuted_scores: ``[num_all_tokens]`` scores in the same order.
        permuted_indices: ``[num_all_tokens]`` original token index for un-permute.
    """
    mask = dispatched_indices != -1
    valid_expert_ids = dispatched_indices[mask]  # 1d tensor
    valid_scores = dispatched_scores[mask]

    # Repeat each token by its valid count and select tokens in expert order.
    sort_order = torch.argsort(valid_expert_ids, stable=True)
    # shape[0] rather than len(): under fake tracing the received row count is an
    # unbacked size, which len() would have to concretize.
    permuted_indices = torch.arange(
        hidden_states.shape[0], device=hidden_states.device
    ).repeat_interleave(mask.sum(dim=1))[sort_order]
    permuted_hidden_states = hidden_states.index_select(0, permuted_indices)
    permuted_scores = valid_scores[sort_order]

    return permuted_hidden_states, permuted_scores, permuted_indices


def _unpermute_tokens(
    permuted_hidden_states: torch.Tensor,
    permuted_indices: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Reverse ``_permute_tokens``: scatter-add expert outputs back to unique tokens."""
    hidden_dim = permuted_hidden_states.shape[1]
    output_hidden_states = torch.zeros(
        (num_tokens, hidden_dim),
        dtype=permuted_hidden_states.dtype,
        device=permuted_hidden_states.device,
    )
    output_hidden_states.scatter_add_(
        0, permuted_indices.unsqueeze(1).expand(-1, hidden_dim), permuted_hidden_states
    )
    return output_hidden_states


@dataclass
class DispatchState:
    """State from dispatch needed for combine."""

    handle_id: torch.Tensor  # CPU tensor used to retrieve the cached EPHandle
    num_recv_tokens: int
    num_tokens: int  # dispatch input row count, i.e. the combine output row count
    cuda_graph_compatible: bool = False
    # Compact path (cuda_graph_compatible=False): gather/scatter mapping for the grouped GEMM.
    permuted_indices: torch.Tensor | None = None


def dispatch_tokens(
    hidden_states: torch.Tensor,
    selected_experts_indices: torch.Tensor,
    top_scores: torch.Tensor,
    num_local_experts: int,
    num_experts: int,
    *,
    num_tokens_per_rank: int,
    remat_region_name: str,
    recompute: bool,
    cuda_graph_compatible: bool = False,
    split_launch_wait: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, DispatchState]:
    """Dispatch tokens to experts via DeepEP v2 ``EPBuffer``.

    Returns tokens in expert-major order for the grouped-GEMM expert path. In compact mode
    (``cuda_graph_compatible=False``) the deduplicated dispatch output is gathered by ``_permute_tokens``
    (matching the v1 path for identical numerics); in expand mode (``cuda_graph_compatible=True``) the
    static layout is already expert-grouped. Per-row routing scores are returned separately.

    Args:
        hidden_states: Input tokens [num_tokens, hidden_dim]
        selected_experts_indices: Expert indices per token [num_tokens, top_k]
        top_scores: Routing scores per token [num_tokens, top_k]
        num_local_experts: Number of experts on this rank
        num_experts: Total number of experts across all ranks
        num_tokens_per_rank: Current number of local tokens. With uneven
            sharding, this must be the maximum local token count across EP
            ranks. DeepEP uses it as the per-rank layout stride and, in expand
            mode, to size the current ``recv_x``. This is distinct from the
            lifetime maximum used to initialize the communication buffer and
            must not exceed that maximum.
        remat_region_name: Name for the dispatch communication region.
        recompute: Whether activation remat replays the dispatch communication during
            backward. Requires a deterministic buffer.
        cuda_graph_compatible: If True, use the static, no-host-sync expand layout so the forward is
            CUDA-graph-capturable (inference only -- both prefill and decode -- no backward);
            note it is forced False whenever grad is enabled. If False, use the compact
            layout with a host sync and full autograd (training).
        split_launch_wait: Issue the compact dispatch as two ops, ``launch_dispatch``
            (asynchronous, DeepEP v2.5 ``defer_epilogue``) followed directly by
            ``wait_dispatch``. Eager execution gains nothing from the split; a traced
            graph can schedule independent work between the two ops. Ignored by the
            expand layout.

    Returns:
        (routed_tokens [num_recv, hidden], tokens_per_expert [num_local_experts],
        routed_scores [num_recv], state)
    """
    # The expand layout is inference-only ("must not be backward"), so gate it on a
    # no-grad context. With a single model_config shared by trainer and generator, this
    # auto-selects: the trainer (autograd enabled) takes the compact path, while the
    # generator -- which runs the forward under torch.no_grad()/inference_mode -- takes
    # the CUDA-graph-compatible expand path. A cuda_graph_compatible=True spec used in a grad context
    # safely falls back to compact rather than hitting the no-backward kernel error.
    cuda_graph_compatible = cuda_graph_compatible and not torch.is_grad_enabled()

    buffer = _buffer
    assert buffer is not None, "Buffer must be initialized before dispatch"
    # The dispatch autograd nodes keep the forward's handle, which records the receive
    # order. A replay must receive rows in that same order, or each token's gradient
    # meets another token's activations. DeepEP assigns receive slots with atomics, so
    # only a deterministic buffer guarantees this.
    if recompute and not buffer.deterministic:
        raise RuntimeError(
            "DeepEP dispatch is configured to be replayed by activation checkpointing "
            "(ep_communication not saved by the remat policy), but the DeepEP buffer "
            "is not deterministic, which would silently corrupt the MoE gradients. "
            "DeepEPTokenDispatcher.init_buffer() creates a deterministic buffer when "
            "it runs after activation checkpointing has been applied."
        )
    assert num_tokens_per_rank <= buffer.num_max_tokens_per_rank, (
        "DeepEP current token count "
        f"{num_tokens_per_rank} exceeds the "
        f"preallocated capacity of {buffer.num_max_tokens_per_rank}."
    )

    selected_experts_indices = selected_experts_indices.contiguous()
    top_scores = top_scores.contiguous()
    # Mask out zero-score selections (DeepEP uses -1 for "no selection").
    selected_experts_indices = selected_experts_indices.masked_fill(top_scores == 0, -1)
    if top_scores.dtype != torch.float32:
        top_scores = top_scores.float()

    if split_launch_wait and not cuda_graph_compatible:
        pending_id = remat.region(
            torch.ops.deepep.launch_dispatch,
            f"{remat_region_name}.launch",
            recompute=recompute,
        )(
            hidden_states,
            selected_experts_indices,
            top_scores,
            num_experts,
            num_tokens_per_rank,
        )
        dispatch_result = remat.region(
            torch.ops.deepep.wait_dispatch,
            f"{remat_region_name}.wait",
            recompute=recompute,
        )(
            hidden_states,
            selected_experts_indices,
            top_scores,
            pending_id,
            num_local_experts,
        )
    else:
        dispatch_result = remat.region(
            torch.ops.deepep.dispatch,
            remat_region_name,
            recompute=recompute,
        )(
            hidden_states,
            selected_experts_indices,
            top_scores,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            num_tokens_per_rank=num_tokens_per_rank,
            cuda_graph_compatible=cuda_graph_compatible,
        )
    (
        recv_x,
        recv_topk_idx,
        recv_scores,
        num_recv_per_expert,
        handle_id,
    ) = dispatch_result
    # The saved region is skipped during replay, while the postprocessing below
    # still runs and therefore needs its original outputs.
    remat.recompute_needs_tensor(
        recv_x,
        recv_topk_idx,
        recv_scores,
        num_recv_per_expert,
        handle_id,
    )

    num_tokens_per_expert = num_recv_per_expert.to(recv_x.device)

    if cuda_graph_compatible:
        # Expand layout is already expert-grouped; feed it straight to the grouped GEMM.
        state = DispatchState(
            handle_id=handle_id,
            num_recv_tokens=recv_x.shape[0],
            num_tokens=hidden_states.shape[0],
            cuda_graph_compatible=True,
        )
        # Expand scores can have a trailing top-k axis; reduce to one score per row.
        routed_scores = recv_scores.reshape(recv_x.shape[0], -1).sum(dim=-1)
        return recv_x, num_tokens_per_expert, routed_scores, state

    # Compact layout is deduplicated; gather into expert-major order (plain autograd, so the
    # gather's gradient flows back through the dispatch custom op's combine-backward).
    num_recv_tokens = recv_x.shape[0]
    routed_input, permuted_scores, permuted_indices = _permute_tokens(
        recv_x, recv_topk_idx, recv_scores
    )
    state = DispatchState(
        handle_id=handle_id,
        num_recv_tokens=num_recv_tokens,
        num_tokens=hidden_states.shape[0],
        cuda_graph_compatible=False,
        permuted_indices=permuted_indices,
    )
    return routed_input, num_tokens_per_expert, permuted_scores, state


def combine_tokens(
    hidden_states: torch.Tensor,
    state: DispatchState,
) -> torch.Tensor:
    """Reduce weighted expert outputs back to tokens via DeepEP v2.

    Compact (``cuda_graph_compatible=False``): scatter-add weighted
    expert-major rows back to the deduplicated tokens (``_unpermute_tokens``),
    then combine.
    Expand (``cuda_graph_compatible=True``): combine weighted received
    rows over the static layout (the handle drives the expand reduction).

    The combine op waits for communication before returning the result.

    Args:
        hidden_states: Weighted expert outputs [num_recv, hidden].
        state: Dispatch state from ``dispatch_tokens``.

    Returns:
        Combined tokens [num_tokens, hidden_dim].
    """
    # Outer grad state decides whether the combine op frees the handle itself (no
    # backward) or leaves it for combine-backward. Evaluated here, before the op.
    will_backward = torch.is_grad_enabled()
    if not state.cuda_graph_compatible:
        assert state.permuted_indices is not None
        hidden_states = _unpermute_tokens(
            hidden_states, state.permuted_indices, state.num_recv_tokens
        )
    return torch.ops.deepep.combine(
        hidden_states, state.handle_id, will_backward, state.num_tokens
    )
