# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Configurable linear modules.

``Linear`` uses diamond inheritance (``nn.Linear`` + ``Module``) so that:
- The module hierarchy stays flat (no extra wrapper layer).
- Standard ``nn.Linear`` parameter and state-dict behavior is retained.
- The ``Module`` protocol is satisfied and ``build()`` is inherited
  from ``Configurable.Config``.
"""

import math
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_dense_sp_enabled, spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear.collective_matmul import (
    AllGatherMatmul,
    MatmulReduceScatter,
    uses_symm_mem,
)
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    linear_weight_grad,
    uses_inplace_wgrad_accum,
)

# Shape suffix legend for grouped projections: R = routed rows, E = experts,
# I = input features, O = flattened output features, including stacked projections.


class Linear(nn.Linear, Module):
    """Configurable linear that can store multiple stacked projections.

    A single projection keeps the standard ``[out_features, in_features]``
    parameter shape. Multiple projections use
    ``[num_linears, out_features, in_features]``, keeping each projection
    contiguous for blockwise weight quantization, and return
    ``[..., num_linears, out_features]``.

    The local projection is the remat region ``<fqn>.linear``, so every
    subclass, including quantized and LoRA ones that override ``_linear``,
    declares the same region. Tensor-parallel subclasses declare their
    collectives as sibling regions. Callers must not wrap a ``Linear`` call in
    another region: a saved outer region cannot contain a recomputed one.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        in_features: int
        out_features: int
        num_linears: int = 1
        bias: bool = False
        inplace_wgrad_accum: bool = True
        """Whether a later WGRAD (a microbatch with gradient sync disabled, or a
        ``ChunkedLossWrapper`` chunk) is added into the existing ``weight.grad``
        in the GEMM epilogue instead of a separate AccumulateGrad add and its
        full-size temporary. Tracing cannot represent this, so torch.compile and
        GraphTrainer must set it to False; forward raises if it is traced with
        this on. Subclasses whose compute cannot do it reject True."""

    def __init__(self, config: Config):
        super().__init__(
            config.in_features,
            config.num_linears * config.out_features,
            bias=config.bias,
        )
        self.out_features = config.out_features
        self.num_linears = config.num_linears
        self.inplace_wgrad_accum = config.inplace_wgrad_accum
        # Whether a TP + SP collective runs inside this projection
        # (AllGatherMatmul / MatmulReduceScatter). Pipeline schedules that split
        # backward turn it off; see pipeline_parallel._disable_custom_linear_backward.
        self.collective_matmul = True
        if config.num_linears > 1:
            self.weight = nn.Parameter(
                self.weight.detach().unflatten(
                    0, (config.num_linears, config.out_features)
                ),
                requires_grad=self.weight.requires_grad,
            )
            if self.bias is not None:
                self.bias = nn.Parameter(
                    self.bias.detach().unflatten(
                        0, (config.num_linears, config.out_features)
                    ),
                    requires_grad=self.bias.requires_grad,
                )

    def reset_parameters(self) -> None:
        # Flattening handles both ordinary and stacked projections while
        # keeping fan-in equal to in_features.
        nn.init.kaiming_uniform_(self.weight.flatten(0, -2), a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    @staticmethod
    def _flatten_weight_and_bias(
        weight: torch.Tensor, bias: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Flatten stacked parameters for one linear operation."""
        return weight.flatten(0, -2), None if bias is None else bias.flatten()

    def _unflatten_output(
        self, output: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        """Restore the logical stacked output dimensions after a linear operation."""
        if self.num_linears == 1:
            return output
        return output.unflatten(-1, weight.shape[:-1])

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Read each parameter once: a data parallel parametrization (SimpleFSDP)
        # all-gathers on every read.
        weight, bias = self.weight, self.bias
        output = remat.region(
            self._linear,
            self.remat_region_name("linear"),
            recompute=self.remat_should_recompute("linear"),
        )(input, weight, bias)
        return self._unflatten_output(output, weight)

    def extra_repr(self) -> str:
        result = nn.Linear.extra_repr(self)
        if self.num_linears > 1:
            result += f", num_linears={self.num_linears}"
        return result

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply local projection compute without outer communication.

        ``weight`` and ``bias`` are the parameters as stored, ``[N, K]`` and
        ``[N]``, or ``[num_linears, N, K]`` and ``[num_linears, N]`` for a
        stacked projection; implementations flatten them. Passing the
        parameter itself lets a backward add into its ``.grad`` in place and
        return a gradient in its shape.

        LoRA and quantized subclasses override this method so column- and
        row-parallel ``forward`` methods continue to own their collectives
        (unless the subclass also overrides ``_all_gather_linear`` and
        ``_linear_reduce_scatter``, as MXFP8 does).
        Explicit operands let those boundaries adjust an operand's SPMD type
        before invoking the selected local compute implementation.
        """
        if self._uses_inplace_wgrad_accum(input, weight):
            return _LinearFunction.apply(input, weight, bias)
        return F.linear(input, *self._flatten_weight_and_bias(weight, bias))

    def _all_gather_linear(
        self,
        input: torch.Tensor,
        group: dist.ProcessGroup,
        use_symm_mem: bool,
        inplace_wgrad_accum: tuple[bool, ...],
        bias: torch.Tensor | None,
        *weights: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """All-gather a sequence-sharded input over TP and apply ``_linear``'s
        compute with each of ``weights`` (one flattened output each).

        ``bias`` belongs to the first weight. A subclass that overrides
        ``_linear`` keeps the separate collective unless it also overrides
        this and ``_linear_reduce_scatter`` (see ``_collective_matmul_group``).
        """
        return AllGatherMatmul.apply(
            input, group, use_symm_mem, inplace_wgrad_accum, bias, *weights
        )

    def _linear_reduce_scatter(
        self,
        input: torch.Tensor,
        group: dist.ProcessGroup,
        use_symm_mem: bool,
        inplace_wgrad_accum: bool,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ``_linear``'s compute to a feature-sharded input, then
        reduce-scatter the partial output over TP along the sequence."""
        return MatmulReduceScatter.apply(
            input, group, use_symm_mem, inplace_wgrad_accum, bias, weight
        )

    def _uses_inplace_wgrad_accum(
        self, input: torch.Tensor, weight: torch.Tensor
    ) -> bool:
        """Whether this forward's backward adds WGRAD into ``weight.grad`` in place."""
        if not uses_inplace_wgrad_accum(self.inplace_wgrad_accum, weight, self):
            return False
        # The in-place backward does not replicate autocast's casts, and its
        # addmm(out=) is not autocast-eligible.
        device_type = input.device.type
        if torch.amp.is_autocast_available(device_type) and torch.is_autocast_enabled(
            device_type
        ):
            raise RuntimeError(
                f"{type(self).__qualname__} has inplace_wgrad_accum=True but "
                "runs under autocast; set inplace_wgrad_accum=False."
            )
        return True


@spmd.register_autograd_function
class _LinearFunction(torch.autograd.Function):
    """``F.linear`` whose backward adds WGRAD into ``weight.grad`` in place.

    ``Linear._linear`` uses it only when in-place WGRAD accumulation is on.
    Without a running gradient it computes the same GEMMs as ``F.linear``'s
    autograd formula, so the gradients are bitwise identical, except that a
    WGRAD whose ``weight.grad_dtype`` is wider than the input (e.g. FSDP's
    fp32 reduce dtype) comes out of the GEMM in that dtype instead of being
    rounded to the input dtype and upcast by autograd. Later contributions use
    ``addmm(out=weight.grad)``, which adds the GEMM's fp32 accumulator into the
    running gradient instead of first rounding the WGRAD to the weight dtype.
    """

    @staticmethod
    def spmd_typecheck(
        *,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor | spmd.rules.NdimWithSpmdType:
        stack = "_" if weight.dim() == 3 else ""
        output = spmd.rules.einsum(
            f"...k,{stack}nk->...n", input, weight, linear_in=(0, 1)
        )
        if bias is None:
            return output
        return spmd.rules.einsum(
            f"...n,{stack}n->...n", output, bias, linear_in=((0, 1),)
        )

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        weight_NK, bias_N = Linear._flatten_weight_and_bias(weight, bias)
        ctx.save_for_backward(input, weight_NK)
        # Kept on ctx rather than saved: backward needs this exact parameter
        # object to read and clear its .grad, and saved-tensor hooks may unpack
        # a different one. A leaf parameter does not reference its graph, so
        # this forms no cycle.
        ctx.weight_param = weight
        ctx.bias_shape = None if bias is None else bias.shape
        return F.linear(input, weight_NK, bias_N)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(  # pyrefly: ignore[bad-override]
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        input, weight_NK = ctx.saved_tensors
        weight = ctx.weight_param
        grad_MN = grad_output.reshape(-1, grad_output.shape[-1])
        input_MK = input.reshape(-1, input.shape[-1])
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_input = grad_MN.mm(weight_NK).view(input.shape)
        if ctx.needs_input_grad[1]:
            grad_weight = linear_weight_grad(grad_MN, input_MK, weight.shape, weight)
        if ctx.needs_input_grad[2]:
            grad_bias = grad_MN.sum(0).view(ctx.bias_shape)
        return grad_input, grad_weight, grad_bias


def maybe_gather_tp_input(module: Module, x: torch.Tensor) -> torch.Tensor:
    """Redistribute a TP input to ``Replicate`` in the ``<fqn>.tp_gather`` region.

    ``<fqn>`` is ``module``'s remat name. This is an all-gather under sequence
    parallelism, and otherwise a forward no-op whose backward all-reduces.
    Modules whose projections share one input call this once at their common
    boundary. Returns ``x`` unchanged without TP.

    Under activation checkpointing the region is always recomputed, whatever
    the policy: saving the gathered input costs TP times its sequence shard
    and only skips one all-gather in backward, which ``AllGatherMatmul``
    always pays too. Without checkpointing, the projections that follow save
    the gathered input.
    """
    tp_group = spmd_mesh_group(MeshAxisName.TP)
    if tp_group is None:
        return x
    return remat.region(
        spmd.redistribute, module.remat_region_name("tp_gather"), recompute=True
    )(
        x,
        tp_group,
        src=spmd.S(0) if spmd_dense_sp_enabled() else spmd.I,
        dst=spmd.R,
        backward_options={"op_dtype": x.dtype},
    )


def _collective_matmul_group(*projections: Linear) -> dist.ProcessGroup | None:
    """The TP group to run inside the projections' matmul, or None.

    Under sequence parallelism the TP collective runs inside the matmul
    (``_all_gather_linear`` / ``_linear_reduce_scatter``) when every projection
    has ``collective_matmul`` on and its collective matmuls belong with its
    ``_linear`` (``Linear``'s own, or MXFP8's). Subclasses that override only
    ``_linear`` (LoRA, NVFP4) keep the collective as a separate op around their
    compute, as does TP without sequence parallelism (an all-reduce) and a
    pipeline schedule that splits backward.
    """
    tp_group = spmd_mesh_group(MeshAxisName.TP)
    if tp_group is None or not spmd_dense_sp_enabled():
        return None
    if not all(
        projection.collective_matmul and _owns_collective_matmul(type(projection))
        for projection in projections
    ):
        return None
    # TODO: quantized collective matmuls take one weight; several MXFP8
    # projections would need their DGRAD weight operands concatenated along the
    # contraction dim, whose swizzled scales do not concatenate.
    if len(projections) > 1 and any(
        type(projection)._all_gather_linear is not Linear._all_gather_linear
        for projection in projections
    ):
        return None
    return tp_group


def _owns_collective_matmul(cls: type[Linear]) -> bool:
    """Whether the class defining ``cls``'s ``_linear`` also defines its
    collective matmuls, so they compute what ``_linear`` would. A subclass that
    overrides only ``_linear`` (LoRA, NVFP4, or LoRA on MXFP8) does not."""

    def defining_class(name: str) -> type:
        return next(base for base in cls.__mro__ if name in vars(base))

    owner = defining_class("_linear")
    return all(
        defining_class(name) is owner
        for name in ("_all_gather_linear", "_linear_reduce_scatter")
    )


def gather_and_project(
    owner: Module, x: torch.Tensor, *projections: Linear
) -> tuple[torch.Tensor, ...]:
    """Gather a TP input once and apply the ``Linear`` projections that share it.

    For modules whose projections all consume one sequence-sharded input (e.g.
    KDA, MLA). Under sequence parallelism this is one ``AllGatherMatmul`` for
    all projections, the remat region ``<owner fqn>.input_projections``: it
    saves only this rank's sequence shard of ``x`` for the weight gradients.
    Otherwise (no sequence parallelism, a projection that overrides only
    ``_linear``, or several MXFP8 projections) it
    is ``maybe_gather_tp_input`` (recomputed under checkpointing) followed by each
    projection's ``<projection fqn>.linear`` region.

    The fused path applies the projections' weights directly, so each must be
    a ``Linear`` with ``Linear``'s own ``forward``, and only a single projection
    may have a bias.
    """
    for projection in projections:
        if type(projection).forward is not Linear.forward:
            raise ValueError(
                f"gather_and_project applies {type(projection).__qualname__}'s "
                "weights directly, which would skip its own forward."
            )
    biases = [projection.bias for projection in projections]
    if len(projections) > 1 and any(bias is not None for bias in biases):
        raise ValueError(
            "gather_and_project supports a bias on a single projection only."
        )
    tp_group = _collective_matmul_group(*projections)
    if tp_group is None:
        x = maybe_gather_tp_input(owner, x)
        return tuple(projection(x) for projection in projections)
    # Read each parameter once: a data parallel parametrization (SimpleFSDP)
    # all-gathers on every read.
    weights = [projection.weight for projection in projections]
    outputs = remat.region(
        projections[0]._all_gather_linear,
        owner.remat_region_name("input_projections"),
        recompute=owner.remat_should_recompute("input_projections"),
    )(
        x,
        tp_group,
        uses_symm_mem(tp_group),
        tuple(
            projection._uses_inplace_wgrad_accum(x, weight)
            for projection, weight in zip(projections, weights, strict=True)
        ),
        biases[0] if len(projections) == 1 else None,
        *weights,
    )
    return tuple(
        projection._unflatten_output(output, weight)
        for projection, output, weight in zip(
            projections, outputs, weights, strict=True
        )
    )


class ColumnParallelLinear(Linear):
    """A Linear whose input is gathered over TP.

    This is a ``Linear`` rather than a wrapper around one, so its parameter
    FQNs remain unchanged. With sequence parallelism the input is all-gathered
    inside the projection (``_all_gather_linear``: ``AllGatherMatmul``, or
    MXFP8's), one remat region
    ``<fqn>.linear`` that saves only this rank's sequence shard of the input
    for the weight gradient.

    Otherwise the gather is a separate redistribution before the projection
    (``maybe_gather_tp_input``): ``Invariant -> Replicate`` without sequence
    parallelism (a forward no-op whose backward all-reduces), or ``Shard(0) ->
    Replicate`` for a subclass that overrides only ``_linear`` (NVFP4, LoRA).
    Under activation checkpointing it is always recomputed, so a saved
    projection also keeps only the sequence shard and re-gathers the input in
    backward.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        tp_group = _collective_matmul_group(self)
        if tp_group is None:
            return super().forward(maybe_gather_tp_input(self, input))
        weight, bias = self.weight, self.bias
        (output,) = remat.region(
            self._all_gather_linear,
            self.remat_region_name("linear"),
            recompute=self.remat_should_recompute("linear"),
        )(
            input,
            tp_group,
            uses_symm_mem(tp_group),
            (self._uses_inplace_wgrad_accum(input, weight),),
            bias,
            weight,
        )
        return self._unflatten_output(output, weight)


class RowParallelLinear(Linear):
    """A Linear whose partial output is reduced over TP.

    This is a ``Linear`` rather than a wrapper around one, so its parameter
    FQNs remain unchanged. With sequence parallelism the output is
    reduce-scattered inside the projection (``_linear_reduce_scatter``:
    ``MatmulReduceScatter``, or MXFP8's), one remat
    region ``<fqn>.linear``.

    Otherwise the reduction is a separate redistribution: ``Partial ->
    Invariant`` (an all-reduce) without sequence parallelism, or ``Partial ->
    Shard(0)`` (a reduce-scatter) for a subclass with its own local compute
    (NVFP4, LoRA). An invariant bias is then converted to a partial
    contribution before local compute so the reduction adds it exactly once.
    The reduction is in the projection's ``<fqn>.linear`` region: saving the
    projection but recomputing the reduction would keep the TP-times larger
    partial output only to reduce it again in backward.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return super().forward(input)
        weight, bias = self.weight, self.bias
        if _collective_matmul_group(self) is not None:
            output = remat.region(
                self._linear_reduce_scatter,
                self.remat_region_name("linear"),
                recompute=self.remat_should_recompute("linear"),
            )(
                input,
                tp_group,
                uses_symm_mem(tp_group),
                self._uses_inplace_wgrad_accum(input, weight),
                bias,
                weight,
            )
            return self._unflatten_output(output, weight)
        return remat.region(
            self._linear_and_reduce,
            self.remat_region_name("linear"),
            recompute=self.remat_should_recompute("linear"),
        )(input, tp_group, weight, bias)

    def _linear_and_reduce(
        self,
        input: torch.Tensor,
        tp_group: dist.ProcessGroup,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Local compute (native, LoRA, or quantized), then the TP reduction."""
        if bias is not None:
            bias = spmd.convert(
                bias,
                tp_group,
                src=spmd.I,
                dst=spmd.P,
                expert_mode=True,
            )
            # Its row-sharded operands and bias jointly produce a partial output.
            # TODO: Remove this suppression once spmd_types recognizes the
            # rowwise F.linear type combination [V, V, P] -> P.
            with spmd.no_typecheck():
                output = self._unflatten_output(
                    self._linear(input, weight, bias), weight
                )
            if spmd.is_type_checking():
                spmd.assert_local_type_like(
                    output,
                    input,
                    {tp_group: spmd.P},  # pyrefly: ignore [bad-argument-type]
                )
        else:
            output = self._unflatten_output(self._linear(input, weight, bias), weight)
        return spmd.redistribute(
            output,
            tp_group,
            src=spmd.P,
            dst=spmd.S(0) if spmd_dense_sp_enabled() else spmd.I,
            backward_options={"op_dtype": output.dtype},
        )


class GroupedLinear(Module):
    """A collection of linears selected by cumulative group offsets.

    Like :class:`Linear`, ``num_linears`` retains a projection axis in parameter
    storage. For example, a fused gate/up projection stores ``[E, 2, F, D]``
    and returns ``[R, 2, F]`` while grouped GEMM consumes its zero-copy
    ``[E, 2F, D]`` view.

    The grouped matmul is the remat region ``<fqn>.grouped_mm``, so every
    subclass, including quantized and LoRA ones that override ``_grouped_mm``,
    declares the same region.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        """Configure a grouped linear.

        Attributes:
            group_size: Number of independently selected linear weights.
            in_features: Input features for each linear.
            out_features: Output features for each linear.
            num_linears: Number of stacked linears per element in the group.
                Values greater than one retain a projection axis before
                ``out_features``.
        """

        group_size: int
        in_features: int
        out_features: int
        num_linears: int = 1

    def __init__(self, config: Config):
        super().__init__()
        self.group_size = config.group_size
        self.in_features = config.in_features
        self.out_features = config.out_features
        self.num_linears = config.num_linears
        output_shape = (
            (config.out_features,)
            if config.num_linears == 1
            else (config.num_linears, config.out_features)
        )
        self.weight = nn.Parameter(
            torch.empty(config.group_size, *output_shape, config.in_features)
        )

    def forward(
        self,
        input_RI: torch.Tensor,
        offsets_E: torch.Tensor,
        *,
        scores_R: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply each grouped linear to rows selected by cumulative offsets.

        Args:
            input_RI: Input rows grouped by the selected linear.
            offsets_E: Exclusive cumulative row end for each group.
            scores_R: Optional per-row scores absorbed into the input before
                projection. MoE typically uses this on W2 to reduce activation
                retention by scoring the input instead of the routed output.

        Returns:
            Output rows with an optional ``num_linears`` axis before the output
            feature axis.
        """
        if scores_R is not None:
            # The bare multiply reads scores produced by the dispatch region.
            remat.recompute_needs_tensor(scores_R)
            # Type promotion computes the product in float32 without materializing
            # a float32 copy of the input, which the multiply would save for
            # backward (twice the bytes of the input itself).
            input_RI = (input_RI * scores_R.reshape(-1, 1).to(torch.float32)).to(
                input_RI.dtype
            )
        output_shape = self.weight.shape[1:-1]
        weight_EOI = self.weight.flatten(1, -2)
        output_RO = remat.region(
            self._grouped_mm,
            self.remat_region_name("grouped_mm"),
            recompute=self.remat_should_recompute("grouped_mm"),
        )(input_RI=input_RI, weight_EOI=weight_EOI, offsets_E=offsets_E)
        return output_RO.reshape(*output_RO.shape[:-1], *output_shape)

    def _grouped_mm(
        self,
        *,
        input_RI: torch.Tensor,
        weight_EOI: torch.Tensor,
        offsets_E: torch.Tensor,
    ) -> torch.Tensor:
        """Execute ``input_RI @ weight_EOI.transpose(-2, -1)`` by expert."""
        return torch._grouped_mm(
            input_RI,
            weight_EOI.bfloat16().transpose(-2, -1),
            offs=offsets_E,
        )


__all__ = [
    "ColumnParallelLinear",
    "GroupedLinear",
    "Linear",
    "RowParallelLinear",
    "gather_and_project",
    "maybe_gather_tp_input",
]
