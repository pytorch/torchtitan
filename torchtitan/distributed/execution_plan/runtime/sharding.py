# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native timeline-driven parameter sharding engine.

Purpose and Design Rationale
----------------------------
Provides a pure-OOP, timeline-driven parameter sharding engine backed by explicit
flat shard storage and non-blocking NCCL collectives:

- ``ShardingStreamContext``: Allocates one shared set of high-priority CUDA streams
  per device (``all_gather_stream``, ``reduce_scatter_stream``, ``all_reduce_stream``)
  and registers them once with ``UnifiedMemoryPool``. On CPU/Gloo devices, streams are
  ``None`` for clean zero-branch execution.
- ``ParamSliceMeta``: Immutable slice descriptor mapping one logical ``nn.Parameter``
  to its exact contiguous offset and shape inside a flat ``ParameterShardGroup`` buffer.
- ``ParameterShardGroup``: Owns one flat, dtype-uniform contiguous parameter group for
  a ``StateId`` (supporting 1D ZeRO-3, ZeRO-2 + ``defer_grad_sync``, 2D HSDP
  ``dp_replicate x dp_shard``, pure replicated DDP, and heterogeneous MoE groups
  uniformly with zero special cases). Persistent memory holds only ``local_shard``
  (one ``nn.Parameter`` handed directly to fused ``AdamW``). Original module
  ``nn.Parameter`` object identities are preserved in-place via ``param.data`` views,
  enabling native compatibility with Zero-Bubble ``F / B_x / B_w`` split execution,
  ``torch.compile``, full recomputation, and weight tying.
- ``ShardedParameterEngine``: Facade indexing ``ParameterShardGroup`` instances by
  ``StateId`` for timeline-driven prefetch, unshard, post-forward reshard, post-backward
  gradient synchronization, step finalization, and checkpoint state-dict roundtrips.

Public API Overview
-------------------
- ``ShardingStreamContext``: Shared high-priority collective CUDA stream bundle.
- ``ParamSliceMeta``: Frozen slice metadata for one parameter inside a shard group.
- ``ParameterShardGroup``: Flat contiguous dtype-uniform parameter shard group.
- ``ShardedParameterEngine``: Timeline-driven multi-state sharding facade.

Example
-------
>>> import torch
>>> from torchtitan.distributed.execution_plan.runtime.sharding import (
...     ShardedParameterEngine,
... )
>>> engine = ShardedParameterEngine(device=torch.device("cpu"))
>>> engine.has_state(0)
False
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from torchtitan.distributed.execution_plan.runtime.memory_pool import (
    register_unified_pool_stream,
)


def _resolve_param_owner(root: nn.Module, rel_param_name: str) -> tuple[nn.Module, str]:
    """Return ``(owner_submodule, attr_name)`` for a dotted ``named_parameters()`` key."""
    if "." not in rel_param_name:
        return root, rel_param_name
    sub_path, attr = rel_param_name.rsplit(".", 1)
    return root.get_submodule(sub_path), attr


def _all_gather_flat(
    out_buf: torch.Tensor,
    in_shard: torch.Tensor,
    *,
    group: dist.ProcessGroup,
    async_op: bool = False,
) -> Any:
    fn = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    return fn(out_buf, in_shard, group=group, async_op=async_op)


def _reduce_scatter_flat(
    out_shard: torch.Tensor,
    in_buf: torch.Tensor,
    *,
    op: Any,
    group: dist.ProcessGroup,
    async_op: bool = False,
) -> Any:
    fn = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)
    return fn(out_shard, in_buf, op=op, group=group, async_op=async_op)


class ShardingStreamContext:
    """Shared per-device high-priority CUDA stream bundle for sharding collectives."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        if self.is_cuda:
            self.all_gather_stream: torch.cuda.Stream | None = torch.cuda.Stream(
                device=device,
                priority=-1,
            )
            self.reduce_scatter_stream: torch.cuda.Stream | None = torch.cuda.Stream(
                device=device,
                priority=-1,
            )
            self.all_reduce_stream: torch.cuda.Stream | None = torch.cuda.Stream(
                device=device,
                priority=-1,
            )
            self.step_params_ready_ev: torch.cuda.Event | None = torch.cuda.Event(
                enable_timing=False
            )
            register_unified_pool_stream(device, self.all_gather_stream)
            register_unified_pool_stream(device, self.reduce_scatter_stream)
            register_unified_pool_stream(device, self.all_reduce_stream)
        else:
            self.all_gather_stream = None
            self.reduce_scatter_stream = None
            self.all_reduce_stream = None
            self.step_params_ready_ev = None
        self.step_started: bool = False

    def begin_step(self) -> None:
        """Order ``all_gather_stream`` once after the prior optimizer step on ``cur_stream``."""
        if self.is_cuda and self.all_gather_stream is not None and self.step_params_ready_ev is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            self.step_params_ready_ev.record(cur_stream)
            self.all_gather_stream.wait_event(self.step_params_ready_ev)
        self.step_started = True

    def end_step(self) -> None:
        """Mark the training step finished so standalone prefetches re-sync safely."""
        self.step_started = False

    def all_streams(self) -> tuple[torch.cuda.Stream | None, ...]:
        """Return ``(all_gather_stream, reduce_scatter_stream, all_reduce_stream)``."""
        return (self.all_gather_stream, self.reduce_scatter_stream, self.all_reduce_stream)


@dataclass(frozen=True, slots=True)
class ParamSliceMeta:
    """Immutable descriptor mapping one logical parameter into a flat shard buffer."""

    fqn: str
    owner_module: nn.Module
    attr_name: str
    param: nn.Parameter
    offset: int
    numel: int
    shape: tuple[int, ...]
    dtensor_mesh: Any | None = None
    dtensor_placements: tuple[Any, ...] | None = None


class ParameterShardGroup:
    """Flat contiguous dtype-uniform parameter shard group for one ``StateId``."""

    def __init__(
        self,
        *,
        state_id: int,
        param_specs: Sequence[tuple[str, nn.Module, str, nn.Parameter]],
        device: torch.device,
        stream_ctx: ShardingStreamContext,
        shard_group: dist.ProcessGroup | None = None,
        ag_group: dist.ProcessGroup | None = None,
        rs_group: dist.ProcessGroup | None = None,
        dp_replicate_group: dist.ProcessGroup | None = None,
        reshard_after_forward: bool = True,
        defer_grad_sync: bool = False,
        grad_scale: float = 1.0,
    ) -> None:
        if not param_specs:
            raise ValueError("ParameterShardGroup requires at least one parameter.")

        self.state_id = int(state_id)
        self.device = device
        self.stream_ctx = stream_ctx
        self.reshard_after_forward_enabled = bool(reshard_after_forward)
        self.defer_grad_sync = bool(defer_grad_sync)
        self.grad_scale = float(grad_scale)

        if shard_group is not None and dist.is_initialized():
            raw_shard_size = dist.get_world_size(shard_group)
            self.shard_size = max(1, int(raw_shard_size))
            self.shard_rank = int(dist.get_rank(shard_group)) if self.shard_size > 1 else 0
            self.shard_group: dist.ProcessGroup | None = (
                shard_group if self.shard_size > 1 else None
            )
            self.ag_group: dist.ProcessGroup | None = (
                (ag_group if ag_group is not None else shard_group)
                if self.shard_size > 1
                else None
            )
            self.rs_group: dist.ProcessGroup | None = (
                (rs_group if rs_group is not None else shard_group)
                if self.shard_size > 1
                else None
            )
        else:
            self.shard_size = 1
            self.shard_rank = 0
            self.shard_group = None
            self.ag_group = None
            self.rs_group = None

        if (
            dp_replicate_group is not None
            and dist.is_initialized()
            and dist.get_world_size(dp_replicate_group) > 1
        ):
            self.dp_replicate_group: dist.ProcessGroup | None = dp_replicate_group
        else:
            self.dp_replicate_group = None

        first_dtype = param_specs[0][3].dtype
        self.dtype = first_dtype
        elem_bytes = max(1, int(torch.empty(0, dtype=first_dtype).element_size()))
        # Align every logical parameter view and rank shard to 256 bytes so
        # cuBLAS, Hopper TMA, Triton/Inductor, and NCCL always receive aligned
        # base pointers regardless of preceding scalar or odd-sized parameters.
        align_elems = max(1, (256 + elem_bytes - 1) // elem_bytes)

        slices: list[ParamSliceMeta] = []
        padding_ranges: list[tuple[int, int]] = []
        seen_ids: set[int] = set()
        offset = 0
        for fqn, owner_module, attr_name, param in param_specs:
            if id(param) in seen_ids:
                continue
            if param.dtype != first_dtype:
                raise ValueError(
                    f"ParameterShardGroup requires uniform dtype {first_dtype}, "
                    f"got {param.dtype} for {fqn!r}."
                )
            seen_ids.add(id(param))
            aligned_offset = ((offset + align_elems - 1) // align_elems) * align_elems
            if aligned_offset > offset:
                padding_ranges.append((offset, aligned_offset))
            offset = aligned_offset
            if isinstance(param, DTensor):
                local_t = param.to_local()
                numel = int(local_t.numel())
                shape = tuple(int(dim) for dim in local_t.shape)
                dt_mesh = param.device_mesh
                dt_placements: tuple[Any, ...] | None = tuple(param.placements)
            else:
                numel = int(param.numel())
                shape = tuple(int(dim) for dim in param.shape)
                dt_mesh = None
                dt_placements = None
            slices.append(
                ParamSliceMeta(
                    fqn=fqn,
                    owner_module=owner_module,
                    attr_name=attr_name,
                    param=param,
                    offset=offset,
                    numel=numel,
                    shape=shape,
                    dtensor_mesh=dt_mesh,
                    dtensor_placements=dt_placements,
                )
            )
            offset += numel

        self.slices: tuple[ParamSliceMeta, ...] = tuple(slices)
        self.total_numel = offset
        shard_granularity = self.shard_size * align_elems
        self.padded_numel = (
            ((self.total_numel + shard_granularity - 1) // shard_granularity) * shard_granularity
            if self.total_numel > 0
            else shard_granularity
        )
        if self.padded_numel > self.total_numel:
            padding_ranges.append((self.total_numel, self.padded_numel))
        self._padding_ranges: tuple[tuple[int, int], ...] = tuple(padding_ranges)
        self.shard_numel = self.padded_numel // self.shard_size

        flat = torch.zeros(self.padded_numel, dtype=self.dtype, device=self.device)
        any_requires_grad = False
        with torch.no_grad():
            for s in self.slices:
                if s.param.requires_grad:
                    any_requires_grad = True
                if s.numel > 0:
                    raw_p = s.param.to_local() if isinstance(s.param, DTensor) else s.param
                    src = raw_p.detach().to(device=self.device, dtype=self.dtype)
                    flat[s.offset : s.offset + s.numel].copy_(src.reshape(-1))

        start = self.shard_rank * self.shard_numel
        end = start + self.shard_numel
        self.local_shard = nn.Parameter(
            flat[start:end].clone().contiguous(),
            requires_grad=any_requires_grad,
        )

        # Shared 0-element stub tensor so persistent memory holds only `local_shard`.
        self._empty_stub = torch.empty(0, dtype=self.dtype, device=self.device)
        self._unsharded_buf: torch.Tensor | None = None
        self._ag_done_event: torch.cuda.Event | None = None
        self._ag_work: Any | None = None
        self._grad_buf: torch.Tensor | None = None
        self._sharded_grad: torch.Tensor | None = None
        self._rs_done_event: torch.cuda.Event | None = None
        self._rs_work: Any | None = None
        self._pending_rs_out: torch.Tensor | None = None
        self._pending_rs_in: torch.Tensor | None = None
        self._ar_done_event: torch.cuda.Event | None = None
        self._ar_work: Any | None = None
        # Pre-allocate reusable non-timing CUDA events to avoid per-layer event alloc/GC overhead.
        if self.stream_ctx.is_cuda:
            self._ev_ready: torch.cuda.Event | None = torch.cuda.Event(enable_timing=False)
            self._ev_ag: torch.cuda.Event | None = torch.cuda.Event(enable_timing=False)
            self._ev_rs: torch.cuda.Event | None = torch.cuda.Event(enable_timing=False)
            self._ev_ar: torch.cuda.Event | None = torch.cuda.Event(enable_timing=False)
        else:
            self._ev_ready = None
            self._ev_ag = None
            self._ev_rs = None
            self._ev_ar = None
        if self.shard_size == 1:
            buf = self.local_shard.detach()
            self._unsharded_buf = buf
            self._bind_views(buf)
            self._is_unsharded = True
        else:
            self._unbind_to_stub()
            self._is_unsharded = False

    @classmethod
    def from_module(
        cls,
        *,
        state_id: int,
        module: nn.Module,
        device: torch.device,
        stream_ctx: ShardingStreamContext,
        fqn_prefix: str = "",
        include_params: set[nn.Parameter] | None = None,
        exclude_params: set[nn.Parameter] | None = None,
        shard_group: dist.ProcessGroup | None = None,
        ag_group: dist.ProcessGroup | None = None,
        rs_group: dist.ProcessGroup | None = None,
        dp_replicate_group: dist.ProcessGroup | None = None,
        reshard_after_forward: bool = True,
        defer_grad_sync: bool = False,
        only_trainable: bool = True,
        grad_scale: float = 1.0,
    ) -> list["ParameterShardGroup"]:
        """Build one dtype-uniform ``ParameterShardGroup`` per parameter dtype in ``module``."""
        specs_by_dtype: dict[torch.dtype, list[tuple[str, nn.Module, str, nn.Parameter]]] = {}
        for rel_name, param in module.named_parameters(remove_duplicate=True):
            if only_trainable and not param.requires_grad:
                continue
            if include_params is not None and param not in include_params:
                continue
            if exclude_params is not None and param in exclude_params:
                continue
            owner_mod, attr_name = _resolve_param_owner(module, rel_name)
            full_fqn = f"{fqn_prefix}.{rel_name}" if fqn_prefix else rel_name
            specs_by_dtype.setdefault(param.dtype, []).append(
                (full_fqn, owner_mod, attr_name, param)
            )

        return [
            cls(
                state_id=state_id,
                param_specs=specs,
                device=device,
                stream_ctx=stream_ctx,
                shard_group=shard_group,
                ag_group=ag_group,
                rs_group=rs_group,
                dp_replicate_group=dp_replicate_group,
                reshard_after_forward=reshard_after_forward,
                defer_grad_sync=defer_grad_sync,
                grad_scale=grad_scale,
            )
            for specs in specs_by_dtype.values()
        ]

    @property
    def is_unsharded(self) -> bool:
        """Return True if full parameter views are currently bound to module parameters."""
        return self._is_unsharded

    def _bind_views(self, buf: torch.Tensor) -> None:
        for s in self.slices:
            view = buf[s.offset : s.offset + s.numel].view(s.shape)
            if s.dtensor_mesh is not None and s.dtensor_placements is not None:
                s.param.data = DTensor.from_local(
                    view,
                    s.dtensor_mesh,
                    s.dtensor_placements,
                    run_check=False,
                )
            else:
                s.param.data = view

    def _unbind_to_stub(self) -> None:
        for s in self.slices:
            if s.dtensor_mesh is not None and s.dtensor_placements is not None:
                s.param.data = DTensor.from_local(
                    self._empty_stub,
                    s.dtensor_mesh,
                    s.dtensor_placements,
                    run_check=False,
                )
            else:
                s.param.data = self._empty_stub
        self._unsharded_buf = None
        self._is_unsharded = False

    def _drain_pending_rs(self) -> None:
        if self._rs_work is not None:
            self._rs_work.wait()
            self._rs_work = None
            self._pending_rs_in = None
            if self._pending_rs_out is not None:
                if self._sharded_grad is None:
                    self._sharded_grad = self._pending_rs_out
                else:
                    self._sharded_grad.add_(self._pending_rs_out)
                self._pending_rs_out = None
        if self._rs_done_event is not None:
            torch.cuda.current_stream(self.device).wait_event(self._rs_done_event)
            self._rs_done_event = None

    def _drain_pending_ar(self) -> None:
        if self._ar_work is not None:
            self._ar_work.wait()
            self._ar_work = None
        if self._ar_done_event is not None:
            torch.cuda.current_stream(self.device).wait_event(self._ar_done_event)
            self._ar_done_event = None

    def prefetch_unshard(self) -> None:
        """Launch asynchronous ``AllGather`` to materialize unsharded parameters."""
        if (
            self._is_unsharded
            or self._ag_done_event is not None
            or self._ag_work is not None
        ):
            return

        if self.shard_size == 1:
            buf = self.local_shard.detach()
            self._unsharded_buf = buf
            self._bind_views(buf)
            self._is_unsharded = True
            return

        assert self.ag_group is not None
        ag_stream = self.stream_ctx.all_gather_stream
        if ag_stream is not None:
            assert self._ev_ready is not None and self._ev_ag is not None
            # When `begin_step()` already ordered `ag_stream` after the prior optimizer step,
            # `local_shard` is strictly read-only throughout forward/backward, so `AllGather`
            # launches immediately on `ag_stream` without waiting for prior layer compute.
            if not self.stream_ctx.step_started:
                cur_stream = torch.cuda.current_stream(self.device)
                self._ev_ready.record(cur_stream)
            with torch.cuda.stream(ag_stream):
                if not self.stream_ctx.step_started:
                    ag_stream.wait_event(self._ev_ready)
                self._unsharded_buf = torch.empty(
                    self.padded_numel,
                    dtype=self.dtype,
                    device=self.device,
                )
                _all_gather_flat(
                    self._unsharded_buf,
                    self.local_shard.detach(),
                    group=self.ag_group,
                )
                self._ev_ag.record(ag_stream)
                self._ag_done_event = self._ev_ag
            self.local_shard.record_stream(ag_stream)
            self._unsharded_buf.record_stream(ag_stream)
        else:
            self._unsharded_buf = torch.empty(
                self.padded_numel,
                dtype=self.dtype,
                device=self.device,
            )
            self._ag_work = _all_gather_flat(
                self._unsharded_buf,
                self.local_shard.detach(),
                group=self.ag_group,
                async_op=True,
            )

    def wait_unshard_and_bind(self) -> None:
        """Ensure unsharded parameter views are ready and bound on the current stream."""
        if self._is_unsharded:
            if (
                self.shard_size == 1
                and self._unsharded_buf is not None
                and self._unsharded_buf.data_ptr() != self.local_shard.data_ptr()
            ):
                buf = self.local_shard.detach()
                self._unsharded_buf = buf
                self._bind_views(buf)
            return

        if self._ag_done_event is None and self._ag_work is None:
            self.prefetch_unshard()
            if self._is_unsharded:
                return

        if self._ag_done_event is not None:
            torch.cuda.current_stream(self.device).wait_event(self._ag_done_event)
            self._ag_done_event = None
        if self._ag_work is not None:
            self._ag_work.wait()
            self._ag_work = None

        assert self._unsharded_buf is not None
        self._bind_views(self._unsharded_buf)
        self._is_unsharded = True

    def reshard_after_forward(self) -> None:
        """Drop unsharded buffer after forward when ``reshard_after_forward`` is enabled."""
        if (
            self.reshard_after_forward_enabled
            and self.shard_size > 1
            and self._is_unsharded
        ):
            self._unbind_to_stub()

    def post_backward_grad_sync(
        self,
        *,
        is_last_mb: bool,
        reshard_now: bool,
    ) -> None:
        """Collect parameter gradients, launch async reduction/accumulation, and optionally reshard."""
        if not is_last_mb and (
            self.shard_size == 1 or (self.defer_grad_sync and not reshard_now)
        ):
            # Parameters remain resident in-place across microbatches `0..M-2`; let
            # autograd / `_accumulate_param_grad` accumulate directly onto `s.param.grad`
            # and pack into the flat shard buffer once on `is_last_mb`, saving `(M - 1)`
            # full-layer gradient copies/adds and temporary allocations per step.
            return

        with torch.no_grad():
            if self.shard_size == 1 and self._sharded_grad is not None:
                self._drain_pending_ar()
                target_acc: torch.Tensor | None = self._sharded_grad
            else:
                target_acc = self._grad_buf

            if target_acc is not None:
                flat_grad = target_acc
                dst_views: list[torch.Tensor] = []
                src_grads: list[torch.Tensor] = []
                for s in self.slices:
                    g = s.param.grad
                    if g is not None:
                        if isinstance(g, DTensor):
                            g = g.to_local()
                        if g.dtype != self.dtype or g.device != self.device:
                            g = g.to(device=self.device, dtype=self.dtype)
                        if s.numel > 0:
                            dst_views.append(flat_grad[s.offset : s.offset + s.numel])
                            src_grads.append(g.reshape(-1))
                        s.param.grad = None
                if len(dst_views) > 1:
                    torch._foreach_add_(dst_views, src_grads)
                elif len(dst_views) == 1:
                    dst_views[0].add_(src_grads[0])
            else:
                flat_grad = torch.empty(
                    self.padded_numel,
                    dtype=self.dtype,
                    device=self.device,
                )
                dst_views = []
                src_grads = []
                zero_views: list[torch.Tensor] = []
                for s in self.slices:
                    g = s.param.grad
                    if s.numel > 0:
                        view = flat_grad[s.offset : s.offset + s.numel]
                        if g is not None:
                            if isinstance(g, DTensor):
                                g = g.to_local()
                            if g.dtype != self.dtype or g.device != self.device:
                                g = g.to(device=self.device, dtype=self.dtype)
                            dst_views.append(view)
                            src_grads.append(g.reshape(-1))
                        else:
                            zero_views.append(view)
                    if g is not None:
                        s.param.grad = None
                for pad_start, pad_end in self._padding_ranges:
                    zero_views.append(flat_grad[pad_start:pad_end])
                if len(dst_views) > 1:
                    torch._foreach_copy_(dst_views, src_grads)
                elif len(dst_views) == 1:
                    dst_views[0].copy_(src_grads[0])
                if len(zero_views) > 1:
                    torch._foreach_zero_(zero_views)
                elif len(zero_views) == 1:
                    zero_views[0].zero_()

        if self.shard_size == 1:
            self._grad_buf = None
            if self._sharded_grad is None:
                self._sharded_grad = flat_grad
            elif self._sharded_grad is not flat_grad:
                self._sharded_grad.add_(flat_grad)
            if is_last_mb and self.dp_replicate_group is not None:
                ar_stream = self.stream_ctx.all_reduce_stream
                if ar_stream is not None:
                    assert self._ev_ready is not None and self._ev_ar is not None
                    cur_stream = torch.cuda.current_stream(self.device)
                    self._ev_ready.record(cur_stream)
                    with torch.cuda.stream(ar_stream):
                        ar_stream.wait_event(self._ev_ready)
                        dist.all_reduce(
                            self._sharded_grad,
                            op=dist.ReduceOp.AVG,
                            group=self.dp_replicate_group,
                        )
                        self._ev_ar.record(ar_stream)
                        self._ar_done_event = self._ev_ar
                    self._sharded_grad.record_stream(ar_stream)
                else:
                    self._ar_work = dist.all_reduce(
                        self._sharded_grad,
                        op=dist.ReduceOp.AVG,
                        group=self.dp_replicate_group,
                        async_op=True,
                    )
        else:
            if self.defer_grad_sync and not is_last_mb:
                self._grad_buf = flat_grad
            else:
                assert self.rs_group is not None
                rs_in = flat_grad
                self._grad_buf = None
                rs_stream = self.stream_ctx.reduce_scatter_stream
                if rs_stream is not None:
                    assert self._ev_ready is not None and self._ev_rs is not None
                    cur_stream = torch.cuda.current_stream(self.device)
                    self._ev_ready.record(cur_stream)
                    with torch.cuda.stream(rs_stream):
                        rs_stream.wait_event(self._ev_ready)
                        rs_out = torch.empty(
                            self.shard_numel,
                            dtype=self.dtype,
                            device=self.device,
                        )
                        _reduce_scatter_flat(
                            rs_out,
                            rs_in,
                            op=dist.ReduceOp.AVG,
                            group=self.rs_group,
                        )
                        if self._sharded_grad is None:
                            self._sharded_grad = rs_out
                        else:
                            self._sharded_grad.add_(rs_out)
                        self._ev_rs.record(rs_stream)
                        self._rs_done_event = self._ev_rs
                    rs_in.record_stream(rs_stream)
                    rs_out.record_stream(rs_stream)
                    self._sharded_grad.record_stream(rs_stream)
                else:
                    self._drain_pending_rs()
                    rs_out = torch.empty(
                        self.shard_numel,
                        dtype=self.dtype,
                        device=self.device,
                    )
                    self._pending_rs_in = rs_in
                    self._pending_rs_out = rs_out
                    self._rs_work = _reduce_scatter_flat(
                        rs_out,
                        rs_in,
                        op=dist.ReduceOp.AVG,
                        group=self.rs_group,
                        async_op=True,
                    )

        if reshard_now and self.shard_size > 1:
            self._unbind_to_stub()

    def finalize_step_grads(self) -> None:
        """Drain pending collectives, run outer HSDP AllReduce, publish ``local_shard.grad``, and reshard."""
        if any(s.param.grad is not None for s in self.slices):
            self.post_backward_grad_sync(
                is_last_mb=True,
                reshard_now=self.shard_size > 1,
            )

        if self._ag_done_event is not None:
            torch.cuda.current_stream(self.device).wait_event(self._ag_done_event)
            self._ag_done_event = None
        if self._ag_work is not None:
            self._ag_work.wait()
            self._ag_work = None

        self._drain_pending_rs()
        self._drain_pending_ar()

        if self._sharded_grad is not None:
            if self.dp_replicate_group is not None and self.shard_size > 1:
                ar_stream = self.stream_ctx.all_reduce_stream
                if ar_stream is not None:
                    assert self._ev_ready is not None and self._ev_ar is not None
                    cur_stream = torch.cuda.current_stream(self.device)
                    self._ev_ready.record(cur_stream)
                    with torch.cuda.stream(ar_stream):
                        ar_stream.wait_event(self._ev_ready)
                        dist.all_reduce(
                            self._sharded_grad,
                            op=dist.ReduceOp.AVG,
                            group=self.dp_replicate_group,
                        )
                        self._ev_ar.record(ar_stream)
                    self._sharded_grad.record_stream(ar_stream)
                    cur_stream.wait_event(self._ev_ar)
                else:
                    dist.all_reduce(
                        self._sharded_grad,
                        op=dist.ReduceOp.AVG,
                        group=self.dp_replicate_group,
                    )

            if self.grad_scale != 1.0:
                self._sharded_grad.mul_(self.grad_scale)

            if self.local_shard.grad is None:
                self.local_shard.grad = self._sharded_grad
            else:
                self.local_shard.grad.add_(self._sharded_grad)
            self._sharded_grad = None

        self._grad_buf = None
        if self.shard_size > 1:
            self._unbind_to_stub()

    def zero_grad(self) -> None:
        """Clear all local shard, deferred buffer, and parameter gradients."""
        self.local_shard.grad = None
        self._sharded_grad = None
        self._grad_buf = None
        for s in self.slices:
            s.param.grad = None

    def gather_full_state_dict(self) -> dict[str, torch.Tensor]:
        """Collectively gather logical unsharded parameter tensors keyed by FQN."""
        if self.shard_size == 1:
            full_flat = self.local_shard.detach()
        else:
            assert self.shard_group is not None
            full_flat = torch.empty(
                self.padded_numel,
                dtype=self.dtype,
                device=self.device,
            )
            _all_gather_flat(
                full_flat,
                self.local_shard.detach().contiguous(),
                group=self.shard_group,
            )

        out: dict[str, torch.Tensor] = {}
        for s in self.slices:
            out[s.fqn] = full_flat[s.offset : s.offset + s.numel].view(s.shape).clone()
        return out

    def load_full_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        strict: bool = True,
    ) -> None:
        """Load logical full parameter tensors into this rank's local shard."""
        self._drain_pending_rs()
        self._drain_pending_ar()

        flat = torch.zeros(self.padded_numel, dtype=self.dtype, device=self.device)
        missing: list[str] = []
        with torch.no_grad():
            for s in self.slices:
                if s.fqn not in state_dict:
                    missing.append(s.fqn)
                    continue
                src = state_dict[s.fqn]
                if tuple(int(dim) for dim in src.shape) != s.shape:
                    raise ValueError(
                        f"Shape mismatch loading {s.fqn!r}: expected {s.shape}, "
                        f"got {tuple(int(dim) for dim in src.shape)}."
                    )
                if s.numel > 0:
                    flat[s.offset : s.offset + s.numel].copy_(
                        src.detach().to(device=self.device, dtype=self.dtype).reshape(-1)
                    )
        if strict and missing:
            raise KeyError(f"Missing keys in full state dict: {missing}")

        start = self.shard_rank * self.shard_numel
        end = start + self.shard_numel
        with torch.no_grad():
            self.local_shard.copy_(flat[start:end])

        if self.shard_size > 1:
            self._unbind_to_stub()
        elif self._is_unsharded:
            buf = self.local_shard.detach()
            self._unsharded_buf = buf
            self._bind_views(buf)


class ShardedParameterEngine:
    """Timeline-driven multi-state parameter sharding facade."""

    def __init__(
        self,
        *,
        device: torch.device,
        stream_ctx: ShardingStreamContext | None = None,
    ) -> None:
        self.device = device
        self.stream_ctx = stream_ctx if stream_ctx is not None else ShardingStreamContext(device)
        self.groups_by_state: dict[int, list[ParameterShardGroup]] = {}

    def register_state_groups(
        self,
        state_id: int,
        groups: Sequence[ParameterShardGroup],
    ) -> None:
        """Register all ``ParameterShardGroup`` instances owned by ``state_id``."""
        sid = int(state_id)
        bucket = self.groups_by_state.setdefault(sid, [])
        bucket.extend(groups)

    def has_state(self, state_id: int) -> bool:
        """Return True if ``state_id`` has at least one registered shard group."""
        return bool(self.groups_by_state.get(int(state_id)))

    def prefetch_state(self, state_id: int) -> None:
        """Launch asynchronous ``AllGather`` prefetch for all groups in ``state_id``."""
        for group in self.groups_by_state.get(int(state_id), ()):
            group.prefetch_unshard()

    def ensure_state_unsharded(self, state_id: int) -> None:
        """Wait for unsharded weights and bind parameter views for ``state_id``."""
        for group in self.groups_by_state.get(int(state_id), ()):
            group.wait_unshard_and_bind()

    def after_forward(self, state_id: int) -> None:
        """Reshard ``state_id`` after forward when ``reshard_after_forward`` is enabled."""
        for group in self.groups_by_state.get(int(state_id), ()):
            group.reshard_after_forward()

    def after_backward(self, state_id: int, *, is_last_mb: bool) -> None:
        """Synchronize gradients for ``state_id`` after backward (or ``B_w``)."""
        for group in self.groups_by_state.get(int(state_id), ()):
            reshard_now = bool(is_last_mb) or group.reshard_after_forward_enabled
            group.post_backward_grad_sync(
                is_last_mb=bool(is_last_mb),
                reshard_now=reshard_now,
            )

    def begin_step(self) -> None:
        """Order read-only parameter prefetch streams once at the start of a training step."""
        self.stream_ctx.begin_step()

    def finalize_step(self) -> None:
        """Drain all pending gradient collectives and publish ``local_shard.grad``."""
        try:
            for sid in sorted(self.groups_by_state):
                for group in self.groups_by_state[sid]:
                    group.finalize_step_grads()
        finally:
            self.stream_ctx.end_step()

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return flat ``local_shard`` trainable parameters across all registered states."""
        params: list[nn.Parameter] = []
        for sid in sorted(self.groups_by_state):
            for group in self.groups_by_state[sid]:
                if group.local_shard.requires_grad:
                    params.append(group.local_shard)
        return params

    def zero_grad(self) -> None:
        """Zero gradients across all registered shard groups."""
        for sid in sorted(self.groups_by_state):
            for group in self.groups_by_state[sid]:
                group.zero_grad()

    def gather_full_state_dict(self) -> dict[str, torch.Tensor]:
        """Collectively gather logical unsharded parameter tensors across all states."""
        merged: dict[str, torch.Tensor] = {}
        for sid in sorted(self.groups_by_state):
            for group in self.groups_by_state[sid]:
                merged.update(group.gather_full_state_dict())
        return merged

    def load_full_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        strict: bool = True,
    ) -> None:
        """Load logical unsharded parameter tensors into all registered shard groups."""
        for sid in sorted(self.groups_by_state):
            for group in self.groups_by_state[sid]:
                group.load_full_state_dict(state_dict, strict=strict)
