# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Shape suffix legend
# (https://medium.com/@NoamShazeer/shape-suffixes-good-coding-style-f836e72e24fd):
#   B = batch, T = packed tokens, L = sequence length,
#   D = model dimension,
#   H = attention heads (H is used for both query and kv heads in GQA;
#       the variable name xq/xk/xv disambiguates),
#   K = query/key head dimension, V = value head dimension.

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Generic, Literal, TYPE_CHECKING, TypeAlias

import spmd_types as spmd
import torch
import torch_remat as remat
from torch.export import register_dataclass
from torch.nn.attention import current_flash_attention_impl, sdpa_kernel, SDPBackend
from torch.nn.attention.flex_attention import (
    _DEFAULT_SPARSE_BLOCK_SIZE,
    _mask_mod_signature,
    _score_mod_signature,
    and_masks,
    AuxRequest,
    BlockMask,
    create_block_mask,
    flex_attention,
)
from torch.nn.attention.varlen import (
    AuxRequest as VarlenAuxRequest,
    varlen_attn as _varlen_attn,
)
from typing_extensions import TypeVar

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import compile
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import RoPE
from torchtitan.ops.varlen_attn import deterministic_varlen_attn
from torchtitan.tools.utils import (
    activate_cuda_flash_attention_impl,
    flash_attention_accepts_num_splits,
    round_up,
)

if TYPE_CHECKING:
    from . import AttentionMetadata

__all__ = [
    "Attention",
    "DeterministicVarlenInnerAttention",
    "FlexAttentionMetadata",
    "FlexInnerAttention",
    "GQAttention",
    "InnerAttention",
    "QKVLinear",
    "SlidingWindowFlexInnerAttention",
    "SlidingWindowVarlenInnerAttention",
    "VarlenInnerAttention",
    "VarlenAttentionMetadata",
    "create_attention_mask",
    "create_varlen_metadata_for_document",
    "get_causal_mask_mod",
    "get_document_mask_mod",
    "get_efficient_causal_mask_mod_for_packed_document",
    "get_fixed_block_mask_mod",
    "get_shared_prefix_starts",
    "get_sliding_window_mask_mod",
    "local_head_split",
]


class InnerAttention(Module):
    """Base class for attention kernels used by outer attention modules."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        @property
        def is_full_attention(self) -> bool:
            """Whether queries attend to their full document (possibly causally)."""
            return False

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> "AttentionMetadata | None":
            """Build metadata consumed by this inner attention, if any.

            Inner attentions that do not require metadata inherit the default
            ``None`` result.
            """
            del positions, padding_mask, max_num_documents, max_context_length
            return None

        def build_shared_prefix_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> "AttentionMetadata | None":
            """Build metadata when ``share_prompt=True`` packs shared prompt prefixes."""
            del positions, padding_mask, max_num_documents, max_context_length
            raise ValueError(
                f"{type(self).__qualname__} does not support share_prompt=True "
                "(shared prefixes require VarlenInnerAttention or local InnerGDN)."
            )


class Attention(Module):
    inner_attention: InnerAttention

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        n_heads: int
        inner_attention: InnerAttention.Config

        @property
        def softmax_scale(self) -> float | None:
            """None selects the attention backend's default scale."""
            return None

        def __post_init__(self):
            assert self.n_heads > 0, "n_heads must be > 0"

        def flops(self, positions: torch.Tensor) -> int:
            """Training attention contractions, excluding parameter-based work.

            ``positions`` holds each non-padding query's position in its
            document, e.g. ``[0, 1, 2, 0, 1]`` for documents of lengths 3 and 2.
            """
            raise NotImplementedError(type(self).__qualname__)


class QKVLinear(Module):
    """Single fused linear projection, split along R dimension.

    Uses a single linear layer and splits the output along the R dimension,
    where R = n_heads // n_kv_heads + 2 (Q-heads-per-KV-group + K + V).
    Reduces kernel launch overhead compared to three separate projections.

    Compatible with ColwiseParallel on the ``wqkv`` linear layer.

    Native state dicts retain the physical ``wqkv`` parameter. Hugging Face
    state-dict adapters split and merge the logical Q/K/V projections at the
    external checkpoint boundary.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        head_dim: int
        n_heads: int
        n_kv_heads: int
        wqkv: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.head_dim = config.head_dim
        if config.n_heads % config.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({config.n_heads}) must be divisible by "
                f"n_kv_heads ({config.n_kv_heads}) for fused QKV"
            )
        self.wqkv = config.wqkv.build()
        self.heads_per_kv = config.n_heads // config.n_kv_heads
        self.r_dim = self.heads_per_kv + 2

    @spmd.local_map(
        out_types=(
            (
                {"dp": spmd.V, "cp": spmd.V, "tp": spmd.V},
                spmd.PartitionSpec(("dp", "cp"), "tp", None),
            ),
        )
        * 3
    )
    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Fused QKV: single matmul, then reshape and split along R dim.
        # [T, n_kv_heads * R * head_dim] -> [T, n_kv_heads, R, head_dim]
        # Use -1 for n_kv_heads so TP sharding is handled automatically.
        qkv = self.wqkv(x)
        # The split below copies the wqkv projection output with bare ops.
        remat.recompute_needs_tensor(qkv)
        num_tokens = qkv.shape[0]
        with spmd.local():  # TODO(pianpwk): same QKV:S(1) unflatten case handled by even sharding
            qkv = qkv.view(num_tokens, -1, self.r_dim, self.head_dim)
            if spmd.is_type_checking():
                spmd.assert_type(
                    qkv,
                    spmd.V,
                    spmd.PartitionSpec(("dp", "cp"), "tp", None, None),
                )

        local_num_tokens = qkv.shape[0]
        xq, xk, xv = torch.split(qkv, [self.heads_per_kv, 1, 1], dim=-2)
        # split leaves xk/xv as strided views into the fused buffer; vLLM
        # attention/KV-cache kernels read raw memory assuming a contiguous
        # head-major layout, so materialize all three contiguously here.
        return (
            xq.reshape(local_num_tokens, -1, self.head_dim).contiguous(),
            xk.reshape(local_num_tokens, -1, self.head_dim).contiguous(),
            xv.reshape(local_num_tokens, -1, self.head_dim).contiguous(),
        )


class GQAttention(Attention):
    """Grouped-Query Attention with a fused Q/K/V projection.

    ``rope=None`` selects NoPE (no positional encoding) for this layer: q/k go to
    the inner attention unrotated, and positional information reaches the layer
    only through the attention mask. Interleaved RoPE/NoPE models (iRoPE) set it
    per layer.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        dim: int
        qkv_linear: QKVLinear.Config
        wo: Linear.Config
        qk_norm: RMSNorm.Config | None = None
        n_kv_heads: int | None = None
        head_dim: int | None = None
        rope: RoPE.Config | None

        def __post_init__(self) -> None:
            Attention.Config.__post_init__(self)
            if self.head_dim is None and self.dim % self.n_heads != 0:
                raise ValueError(
                    f"dim ({self.dim}) must be divisible by n_heads "
                    f"({self.n_heads}) when head_dim is not specified"
                )

            n_kv_heads = self.n_heads if self.n_kv_heads is None else self.n_kv_heads
            if self.n_heads % n_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by "
                    f"n_kv_heads ({n_kv_heads})"
                )

        def flops(self, positions: torch.Tensor) -> int:
            from torchtitan.models.common.flops import quadratic_attention_flops

            head_dim = self.head_dim or self.dim // self.n_heads
            # A causal query at document position p attends to p + 1 keys.
            num_keys = positions + 1
            if isinstance(
                self.inner_attention,
                (
                    SlidingWindowFlexInnerAttention.Config,
                    SlidingWindowVarlenInnerAttention.Config,
                ),
            ):
                num_keys = num_keys.clamp(max=self.inner_attention.sliding_window_size)
            return quadratic_attention_flops(
                num_heads=self.n_heads,
                qk_head_dim=head_dim,
                v_head_dim=head_dim,
                num_keys=num_keys,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = (
            config.n_heads if config.n_kv_heads is None else config.n_kv_heads
        )
        self.head_dim = (
            config.head_dim
            if config.head_dim is not None
            else config.dim // config.n_heads
        )
        self.enable_gqa = self.n_heads > self.n_kv_heads
        self.rope: RoPE | None = None if config.rope is None else config.rope.build()

        # Pluggable QKV projection
        self.qkv_linear = config.qkv_linear.build()
        self.wo = config.wo.build()
        self.inner_attention = config.inner_attention.build()

        # Optional QK normalization (Qwen3-style)
        self.q_norm: RMSNorm | None = None
        self.k_norm: RMSNorm | None = None
        if config.qk_norm is not None:
            self.q_norm = config.qk_norm.build()
            self.k_norm = config.qk_norm.build()

        # Scaling factor (needed when head_dim differs from dim // n_heads)
        self.scaling = self.head_dim**-0.5 if config.head_dim is not None else None

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: "FlexAttentionMetadata | VarlenAttentionMetadata | None",
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The projection's linear declares its own remat regions.
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)

        # Optional QK normalization (before RoPE, per Qwen3)
        if self.q_norm is not None or self.k_norm is not None:
            assert self.q_norm is not None and self.k_norm is not None
            remat.recompute_needs_tensor(xq_THK)
            xq_THK = self.q_norm(xq_THK)
            remat.recompute_needs_tensor(xk_THK)
            xk_THK = self.k_norm(xk_THK)

        # Apply rotary embeddings
        if self.rope is not None:
            remat.recompute_needs_tensor(xq_THK, xk_THK)
            xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)

        out_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            xq_THK,
            xk_THK,
            xv_THV,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=self.enable_gqa,
        )
        remat.recompute_needs_tensor(out_THV)
        out_THV = out_THV.contiguous()
        out_TD = out_THV.view(out_THV.shape[0], -1)
        return self.wo(out_TD)


@dataclass(frozen=True, slots=True, kw_only=True)
class VarlenAttentionMetadata:
    """Packed document offsets and attention window limits."""

    cu_seq_q: torch.Tensor
    cu_seq_k: torch.Tensor
    max_q: int
    max_k: int
    window_size: tuple[int, int] = (-1, 0)
    """``window_size=(left, right)`` controls the attention window relative to
    each query position. ``left`` is how many tokens before the query to attend
    to, and ``right`` is how many tokens after. A value of -1 means unlimited.

    - ``(-1, 0)``: Causal attention. Each token attends to all previous tokens
      and itself, but no future tokens. Equivalent to ``is_causal=True``.
    - ``(-1, -1)``: Full bidirectional attention (no masking). Equivalent to
      ``is_causal=False``.
    - ``(W, 0)``: Sliding-window causal attention. Attend to at most W previous
      tokens and the current token.
    """
    kv_indices: torch.Tensor | None = None
    """``[num_keys]`` rows of K/V gathered into the key stream so one shared
    prefix serves several segments; ``None`` reads K/V as packed."""

    _OFFSETS_SPMD_TYPE = spmd.SpmdType(
        {
            MeshAxisName.DP: spmd.V,
            MeshAxisName.CP: spmd.R,
            MeshAxisName.TP: spmd.R,
        },
        partition_spec=spmd.PartitionSpec(MeshAxisName.DP),
    )

    def annotate_spmd_types(self) -> None:
        """Annotate offsets under the active dense model-parallel mesh."""
        spmd.assert_type(self.cu_seq_q, self._OFFSETS_SPMD_TYPE)
        if self.cu_seq_k is not self.cu_seq_q:
            spmd.assert_type(self.cu_seq_k, self._OFFSETS_SPMD_TYPE)
        if self.kv_indices is not None:
            spmd.assert_type(self.kv_indices, self._OFFSETS_SPMD_TYPE)


def _varlen_attn_dtype(value_dtype: torch.dtype) -> torch.dtype:
    """Return the dtype varlen attention runs in for a value of ``value_dtype``.

    FP16/BF16 values keep their dtype; full-precision values run in BF16.
    """
    if value_dtype in (torch.float16, torch.bfloat16):
        return value_dtype
    return torch.bfloat16


# Register as a pytree so CUDA Graph input updates can copy document offsets.
register_dataclass(VarlenAttentionMetadata)

_VarlenMetadataT = TypeVar(
    "_VarlenMetadataT", bound=VarlenAttentionMetadata, default=VarlenAttentionMetadata
)

# SDPBackend member names that varlen_attn selects between.
_VarlenSDPBackendName: TypeAlias = Literal["CUDNN_ATTENTION", "FLASH_ATTENTION"]


def _default_varlen_sdpa_backends() -> list[_VarlenSDPBackendName]:
    return ["CUDNN_ATTENTION", "FLASH_ATTENTION"]


class VarlenInnerAttention(InnerAttention, Generic[_VarlenMetadataT]):
    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        sdpa_backends: list[_VarlenSDPBackendName] = field(
            default_factory=_default_varlen_sdpa_backends
        )
        """ Backend priority order for varlen_attn, as ``SDPBackend`` member
            names, applied via ``sdpa_kernel(..., set_priority=True)``.
            Names keep the config plain data for ``to_dict()`` and JSON
            serialization, since ``SDPBackend`` is a pybind11 enum.
            Deterministic mode skips cuDNN, whose backward is not
            deterministic, and so does a backward through the lse that an
            ``out_transform`` consumes, which only Flash with FA4 supports.
        """

        @property
        def is_full_attention(self) -> bool:
            return True

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            """Build packed-sequence metadata consumed by Varlen attention."""
            return create_varlen_metadata_for_document(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )

        def build_shared_prefix_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            """Build packed-sequence Varlen metadata with shared-prefix K/V gather indices."""
            return create_varlen_metadata_for_document(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
                allow_shared_prefixes=True,
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.sdpa_backends = [
            getattr(SDPBackend, name) for name in config.sdpa_backends
        ]

        activate_cuda_flash_attention_impl()

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: _VarlenMetadataT,
        scale: float | None = None,
        out_transform: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run varlen attention with this module's metadata type.

        Args:
            q_THK: Q with shape ``[T, H, K]``.
            k_THK: K with shape ``[T, H, K]``.
            v_THV: V with shape ``[T, H, V]``.
            attention_metadata: Document offsets, length bounds, and window.
            scale: Softmax scale. ``None`` uses the kernel default.
            out_transform: Optional function applied to the output and LSE.
            **kwargs: Additional attention arguments, including ``enable_gqa``.

        Returns:
            Attention output, optionally processed by ``out_transform``.
        """
        assert isinstance(attention_metadata, VarlenAttentionMetadata), (
            "Varlen attention requires VarlenAttentionMetadata, "
            f"but got {type(attention_metadata).__name__}."
        )
        return self._forward_varlen(
            q_THK,
            k_THK,
            v_THV,
            attention_metadata=attention_metadata,
            scale=scale,
            out_transform=out_transform,
            **kwargs,
        )

    def _forward_varlen(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: VarlenAttentionMetadata,
        scale: float | None = None,
        out_transform: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run the varlen kernel with query and K/V document offsets."""
        cu_seq_q = attention_metadata.cu_seq_q
        cu_seq_k = attention_metadata.cu_seq_k
        max_q = attention_metadata.max_q
        max_k = attention_metadata.max_k

        varlen_kwargs: dict[str, Any] = {}

        # TODO(pytorch/pytorch#179760): FA2's auto num_splits heuristic
        # produces NaN intermittently with paged KV (block_table). Force
        # num_splits=1 as a workaround. current_flash_attention_impl()
        # returns None when FA2 is the implicit default (SM < 9.0).
        # For FA3, only force num_splits=1 in batch-invariant mode
        # to prevent non-deterministic split-k reductions.
        # ROCm's _flash_attention_forward rejects num_splits entirely, and XPU
        # has no FA2/FA3 kernel that accepts it either.
        fa_impl = current_flash_attention_impl()
        if (
            fa_impl in (None, "FA2") or is_in_batch_invariant_mode()
        ) and flash_attention_accepts_num_splits():
            varlen_kwargs["num_splits"] = 1

        # Forward enable_gqa from GQAttention when Q and KV head counts differ
        if kwargs.get("enable_gqa", False):
            varlen_kwargs["enable_gqa"] = True

        if attention_metadata.kv_indices is not None:
            k_THK = k_THK.index_select(0, attention_metadata.kv_indices)
            v_THV = v_THV.index_select(0, attention_metadata.kv_indices)

        varlen_attn_fn = varlen_attn if out_transform is None else varlen_attn_with_lse

        attn_dtype = _varlen_attn_dtype(v_THV.dtype)

        sdpa_backends = self.sdpa_backends
        # TODO: Remove the deterministic case once the cuDNN varlen backward
        # honors use_deterministic_algorithms (upstream issue not filed yet). It
        # neither raises nor runs deterministically, so repeated runs differ.
        # TODO: Relax the lse case once other kernels implement the backward
        # for the lse that out_transform consumes. Since pytorch/pytorch#206398
        # only Flash with FA4 does; cuDNN, FA2 and FA3 raise in backward, where
        # detaching the lse would silently drop part of the q/k gradient.
        lse_needs_grad = out_transform is not None and torch.is_grad_enabled()
        if lse_needs_grad and fa_impl != "FA4":
            raise ValueError(
                "Backpropagating through out_transform's lse with varlen attention "
                "needs the FA4 flash attention implementation (SM100). Use "
                "FlexInnerAttention (attn_backend='flex') on this hardware."
            )
        if torch.are_deterministic_algorithms_enabled() or lse_needs_grad:
            sdpa_backends = [
                backend
                for backend in sdpa_backends
                if backend != SDPBackend.CUDNN_ATTENTION
            ]
            if not sdpa_backends:
                raise ValueError(
                    "Deterministic mode and backpropagating through out_transform's "
                    "lse need a varlen backend other than cuDNN. "
                    'Add "FLASH_ATTENTION" to sdpa_backends.'
                )

        with sdpa_kernel(sdpa_backends, set_priority=True):
            result = varlen_attn_fn(
                q_THK.to(attn_dtype),
                k_THK.to(attn_dtype),
                v_THV.to(attn_dtype),
                cu_seq_q,
                cu_seq_k,
                max_q,
                max_k,
                scale=scale,
                window_size=attention_metadata.window_size,
                **varlen_kwargs,
            )

        # varlen_attn returns the packed output (T, H, V), plus the LSE when an
        # out_transform epilogue was requested.
        if out_transform is None:
            assert isinstance(result, torch.Tensor)
            return result.to(q_THK.dtype)

        out_THV, lse_HT = result
        # TODO: Remove once every torch torchtitan installs includes
        # pytorch/pytorch#206398; torch 2.15, which the release validation
        # installs, does not. Before it, varlen_attn returned a
        # non-differentiable lse, so q and k would silently miss the gradient
        # through out_transform.
        if q_THK.requires_grad and not lse_HT.requires_grad:
            raise ValueError(
                "This torch returns a non-differentiable lse from varlen_attn, so "
                "backpropagating through out_transform would drop part of the q/k "
                "gradient. Use a torch that includes pytorch/pytorch#206398 "
                "(nightly 2.16.0.dev20261125 or later), or FlexInnerAttention "
                "(attn_backend='flex')."
            )
        out_THV = out_THV.to(q_THK.dtype)
        lse_TH = lse_HT.transpose(0, 1)
        return out_transform(out_THV, lse_TH)


class SlidingWindowVarlenInnerAttention(VarlenInnerAttention[_VarlenMetadataT]):
    """Varlen attention with a causal sliding window."""

    @dataclass(kw_only=True, slots=True)
    class Config(VarlenInnerAttention.Config):
        sliding_window_size: int
        """Maximum visible tokens, including the current token.

        This matches SlidingWindowFlexInnerAttention. A value of 4 becomes
        ``(3, 0)`` in VarlenAttentionMetadata.
        """

        def build_shared_prefix_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            del positions, padding_mask, max_num_documents, max_context_length
            raise ValueError(
                "SlidingWindowVarlenInnerAttention does not support share_prompt=True."
            )

        def __post_init__(self) -> None:
            if (
                not isinstance(self.sliding_window_size, int)
                or self.sliding_window_size < 1
            ):
                raise ValueError("sliding_window_size must be an integer >= 1.")

        @property
        def is_full_attention(self) -> bool:
            return False

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            """Build packed document metadata with a causal sliding window."""
            metadata = VarlenInnerAttention.Config.build_attention_metadata(
                self,
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )
            return replace(metadata, window_size=(self.sliding_window_size - 1, 0))


class DeterministicVarlenInnerAttention(InnerAttention):
    """Flash varlen attention whose backward is deterministic in any mode.

    Runs ``torchtitan::deterministic_varlen_attn``, so it always uses Flash and
    has no ``sdpa_backends``. It has no metadata builder: the caller builds the
    ``VarlenAttentionMetadata``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__()
        activate_cuda_flash_attention_impl()

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: VarlenAttentionMetadata,
        scale: float | None = None,
    ) -> torch.Tensor:
        attn_dtype = _varlen_attn_dtype(v_THV.dtype)
        query_THK = q_THK.to(attn_dtype)
        key_THK = k_THK.to(attn_dtype)
        value_THV = v_THV.to(attn_dtype)
        # ROCm's _flash_attention_forward rejects num_splits entirely, and XPU
        # has no FA2/FA3 kernel that accepts it either.
        num_splits = (
            1
            if is_in_batch_invariant_mode() and flash_attention_accepts_num_splits()
            else None
        )
        with spmd.no_typecheck():
            out_THV = deterministic_varlen_attn(
                query_THK,
                key_THK,
                value_THV,
                attention_metadata.cu_seq_q,
                attention_metadata.cu_seq_k,
                attention_metadata.max_q,
                attention_metadata.max_k,
                scale,
                list(attention_metadata.window_size),
                num_splits,
            )[0]
        if spmd.is_type_checking():
            # The output keeps the query's token and head layout.
            spmd.assert_type(
                out_THV,
                spmd.get_local_type(query_THK),
                spmd.get_partition_spec(query_THK),
            )
        return out_THV.to(q_THK.dtype)


FlexAttentionMetadata: TypeAlias = BlockMask


def _needs_dq_write_order(kernel_options: dict) -> bool:
    """Whether the BlockMask needs dQ write-order metadata.

    Only the deterministic FLASH backward reads it, and it requires it. Call this
    when the mask is built: set_determinism runs after the config is built.
    """
    return (
        kernel_options.get("BACKEND") == "FLASH"
        and torch.are_deterministic_algorithms_enabled()
    )


class FlexInnerAttention(InnerAttention):
    """Inner attention using ``flex_attention`` with torch.compile.

    Query/key inputs use ``[T, H, K]`` and value inputs use ``[T, H, V]``.
    The FlexInnerAttention kernel requires a batch dimension, so inputs are adapted
    to ``[1, H, T, K]`` and ``[1, H, T, V]`` only at the kernel boundary.

    Note:
        The forward function must have q, k, v as the first three arguments
        to be compatible with _ContextParallel.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        block_size: int | tuple[int, int] = _DEFAULT_SPARSE_BLOCK_SIZE
        kernel_options: dict = field(default_factory=dict)

        @property
        def is_full_attention(self) -> bool:
            return True

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> FlexAttentionMetadata:
            """Build the standard document-causal FlexAttention BlockMask."""
            del padding_mask, max_num_documents, max_context_length
            seq_len = positions.shape[0]
            return create_attention_mask(
                and_masks(
                    get_causal_mask_mod(),
                    get_efficient_causal_mask_mod_for_packed_document(positions),
                ),
                1,
                None,
                seq_len,
                seq_len,
                device=positions.device,
                BLOCK_SIZE=self.block_size,
                # when separate_full_blocks = True, kernel iterates through
                # full blocks first (blocks where all elements are unmasked)
                # but which blocks are "full" vs "partial" changes depending
                # on the particular batch
                # for batch invariance, we disable this optimization
                separate_full_blocks=not is_in_batch_invariant_mode(),
                compute_dq_write_order=_needs_dq_write_order(self.kernel_options),
            )

    inductor_configs: ClassVar[dict[str, bool]] = {
        "wrap_inductor_compiled_regions": True,
        # Recommended workflow: run once with max_autotune=True to discover
        # good kernel_options, then set kernel_options explicitly in the config
        # and keep max_autotune disabled for faster compilation.
        "max_autotune": True,
        # When enabled, after max_autotune selects the best kernel config,
        # coordinate descent iteratively tunes individual parameters (block
        # sizes, num_warps, num_stages) one at a time -- doubling/halving each
        # and accepting changes that improve runtime by >0.1%. This can also
        # run without max_autotune but starts from a weaker baseline config.
        # See torch/_inductor/runtime/coordinate_descent_tuner.py.
        "coordinate_descent_tuning": True,
        "triton.cudagraphs": False,
    }

    # fullgraph=True: a graph break or a 17th graph raises, instead of silently running flex eagerly.
    # recompile_limit=16: one compile serves every layer; Muse Spark needs 10 graphs (default 8).
    _compiled_flex_attn: ClassVar[Callable] = compile(
        flex_attention,
        fullgraph=True,
        options=inductor_configs,
        recompile_limit=16,
    )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.kernel_options = config.kernel_options

    def _get_aux_request(self, *, return_lse: bool) -> AuxRequest:
        """Return the auxiliary outputs needed from this attention call."""
        return AuxRequest(lse=return_lse)

    def _process_aux(self, aux: Any) -> None:
        """Consume auxiliary outputs requested by ``_get_aux_request``.

        For example, a subclass may request ``max_scores`` and accumulate
        per-head attention maxima across forwards. The base implementation is
        a no-op.
        """
        pass

    @staticmethod
    def compiled_flex_attn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        score_mod: _score_mod_signature | None,
        block_mask: BlockMask | None,
        scale: float | None,
        enable_gqa: bool,
        return_aux: AuxRequest,
        kernel_options: dict,
    ):
        """Run compiled FlexInnerAttention outside SPMD typechecking.

        Compiled regions are not currently compatible with SPMD typechecking, so
        the opaque kernel output is re-typed at the boundary instead of
        typechecking into Flex. Attention preserves the query's sharding (output
        is (1, H, T, V) with the same kernel-batch/head/token layout as ``q``),
        so ``out``
        takes ``q``'s full SPMD type (local type + shard-dim PartitionSpec), and
        ``lse`` takes the same minus the trailing (unsharded) head dim.
        TODO(pianpwk): Move flex-typechecking into pytorch/spmd_types.
        """
        with spmd.no_typecheck():
            out, aux = FlexInnerAttention._compiled_flex_attn(
                q,
                k,
                v,
                score_mod=score_mod,
                block_mask=block_mask,
                scale=scale,
                enable_gqa=enable_gqa,
                return_aux=return_aux,
                kernel_options=kernel_options,
            )
        if spmd.is_type_checking():
            q_local = spmd.get_local_type(q)
            q_ps = spmd.get_partition_spec(q)
            spmd.assert_type(out, q_local, q_ps)
            # Aux outputs are (1, H, T) = q minus the trailing head dim.
            aux_ps = None if q_ps is None else spmd.PartitionSpec(*q_ps[:-1])
            if return_aux.lse:
                spmd.assert_type(aux.lse, q_local, aux_ps)
            if return_aux.max_scores:
                spmd.assert_type(aux.max_scores, q_local, aux_ps)
        return out, aux

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: FlexAttentionMetadata,
        score_mod: _score_mod_signature | None = None,
        scale: float | None = None,
        enable_gqa: bool = False,
        # TODO: make this into a config function and during fwd accept kwargs
        out_transform: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None,
        **kwargs,
    ) -> torch.Tensor:
        assert isinstance(
            attention_metadata, BlockMask
        ), f"attention_metadata must be instance of BlockMask, got {type(attention_metadata)}"

        q_1HTK = q_THK.transpose(0, 1).unsqueeze(0)
        k_1HTK = k_THK.transpose(0, 1).unsqueeze(0)
        v_1HTV = v_THV.transpose(0, 1).unsqueeze(0)
        aux_request = self._get_aux_request(return_lse=out_transform is not None)

        # 1. _compiled_flex_attn has to be a class variable, otherwise there will
        #    be multiple compiled flex_attention instances, which can be slow.
        # 2. `self._compiled_flex_attn` is not correct, `self` will be passed in
        #    as the first argument, which will cause an error.
        #    `FlexInnerAttention._compiled_flex_attn` is correct.
        out_1HTV, aux = FlexInnerAttention.compiled_flex_attn(
            q_1HTK,
            k_1HTK,
            v_1HTV,
            score_mod=score_mod,
            block_mask=attention_metadata,
            scale=scale,
            enable_gqa=enable_gqa,
            return_aux=aux_request,
            kernel_options=self.kernel_options,
        )
        self._process_aux(aux)
        out_THV = out_1HTV.squeeze(0).transpose(0, 1)
        if out_transform is None:
            return out_THV
        lse_TH = aux.lse.squeeze(0).transpose(0, 1)
        return out_transform(out_THV, lse_TH)


class SlidingWindowFlexInnerAttention(FlexInnerAttention):
    """FlexAttention backend with a causal sliding-window mask."""

    @dataclass(kw_only=True, slots=True)
    class Config(FlexInnerAttention.Config):
        sliding_window_size: int
        """Maximum visible tokens, including the current token."""

        @property
        def is_full_attention(self) -> bool:
            return False

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> FlexAttentionMetadata:
            """Build the document-causal sliding-window FlexAttention BlockMask."""
            del padding_mask, max_num_documents, max_context_length
            seq_len = positions.shape[0]
            return create_attention_mask(
                and_masks(
                    get_causal_mask_mod(),
                    get_efficient_causal_mask_mod_for_packed_document(positions),
                    get_sliding_window_mask_mod(self.sliding_window_size),
                ),
                1,
                None,
                seq_len,
                seq_len,
                device=positions.device,
                BLOCK_SIZE=self.block_size,
                # when separate_full_blocks = True, kernel iterates through
                # full blocks first (blocks where all elements are unmasked)
                # but which blocks are "full" vs "partial" changes depending
                # on the particular batch
                # for batch invariance, we disable this optimization
                separate_full_blocks=not is_in_batch_invariant_mode(),
                compute_dq_write_order=_needs_dq_write_order(self.kernel_options),
            )


@spmd.no_typecheck(out_types=spmd.PartitionSpec(("dp", "cp"), "tp", None))
def varlen_attn(*args, **kwargs):
    return _varlen_attn(*args, **kwargs)


@spmd.no_typecheck(
    out_types=(
        spmd.PartitionSpec(("dp", "cp"), "tp", None),
        spmd.PartitionSpec("tp", ("dp", "cp")),
    )
)
def varlen_attn_with_lse(*args, **kwargs):
    return _varlen_attn(*args, return_aux=VarlenAuxRequest(lse=True), **kwargs)


def local_head_split(
    t: torch.Tensor,
    head_dim: int,
    *,
    dp_shard_dim: int = 0,
    cp_shard_dim: int | None = None,
) -> torch.Tensor:
    # TODO(pianpwk): Remove once spmd_types tracks sharding evenness.
    input_type = {"dp": spmd.S(dp_shard_dim), "tp": spmd.S(t.ndim - 1)}
    output_type = {"dp": spmd.S(dp_shard_dim), "tp": spmd.S(t.ndim - 1)}
    if cp_shard_dim is not None:
        input_type["cp"] = spmd.S(cp_shard_dim)
        output_type["cp"] = spmd.S(cp_shard_dim)
    with spmd.local():
        if spmd.is_type_checking():
            spmd.assert_type(t, input_type)
        out = t.view(*t.shape[:-1], -1, head_dim)
        if spmd.is_type_checking():
            spmd.assert_type(out, output_type)
    return out


def get_causal_mask_mod() -> _mask_mod_signature:
    """Returns a causal mask modifier for flex attention.

    Returns:
        A mask modifier function that implements causal masking.
    """

    def _causal_mask(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        """Causal mask that prevents attention to future tokens."""
        return q_idx >= kv_idx

    return _causal_mask


def get_document_mask_mod(positions: torch.Tensor) -> _mask_mod_signature:
    """Creates a document mask that prevents attention across document boundaries.

    Document boundaries are detected where ``positions`` resets to 0, which
    marks the start of a new packed document.

    Args:
        positions: Per-token position tensor with shape ``[T]``. Positions
            reset to 0 at each document start.

    Returns:
        A mask modifier function that implements document-level masking.
    """
    doc_ids = torch.cumsum((positions == 0).int(), dim=0) - 1

    def document_mask(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        return doc_ids[q_idx] == doc_ids[kv_idx]

    return document_mask


def get_efficient_causal_mask_mod_for_packed_document(
    positions: torch.Tensor,
) -> _mask_mod_signature:
    """Creates an efficient document mask to compose with a causal mask.

    This uses the same convention as get_document_mask_mod: per-token positions
    reset to 0 at each packed document boundary and then increase by 1 within the
    document. It is a manually tuned FlexAttention/FlexFlash fast path for
    causal packed-document masking, which is why it coexists with the generic
    document-id mask.

    The causal mask supplies the upper bound, ``kv_idx <= q_idx``, and this
    mask supplies the lower bound, ``doc_start[q_idx] <= kv_idx``.

    The result is same-document causal masking. This mask is not intended for
    non-causal use.
    """
    seq_len = positions.shape[0]
    document_starts = positions == 0
    document_id = torch.cumsum(document_starts.int(), dim=0).to(torch.int32) - 1
    token_idx = torch.arange(seq_len, device=positions.device, dtype=torch.int32)
    offsets = torch.full(
        (round_up(seq_len + 1, 128),),
        seq_len,
        device=positions.device,
        dtype=torch.int32,
    )
    offsets.scatter_(
        0,
        torch.where(
            document_starts, document_id, torch.full_like(document_id, seq_len)
        ).to(torch.int64),
        torch.where(document_starts, token_idx, torch.full_like(token_idx, seq_len)),
    )

    def packed_document_mask(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        return kv_idx >= offsets[document_id[q_idx]]

    return packed_document_mask


def get_fixed_block_mask_mod(fixed_block_size: int) -> _mask_mod_signature:
    """
    Divide the input sequence into blocks and only allow attention within the same block.

    Args:
        fixed_block_size: The number of tokens in each block.

    Returns:
        A mask modifier function that implements block-wise attention masking.
    """

    # Credit to @drisspg.
    def blocked_mask_mod(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        # Get the block index of the query and key
        q_block = q_idx // fixed_block_size
        kv_block = kv_idx // fixed_block_size
        # Only allow attention within the same block
        return q_block == kv_block

    blocked_mask_mod.__name__ = f"blocked_mask_mod_fixed_block_size_{fixed_block_size}"

    return blocked_mask_mod


def get_sliding_window_mask_mod(window_size: int) -> _mask_mod_signature:
    """Creates a sliding window mask that only attends to tokens within a fixed window size.

    This implements causal sliding window attention where each token can only attend to:
    - Itself (current token)
    - Up to `window_size - 1` previous tokens
    Args:
        window_size: The maximum number of tokens to attend to (including current token).
                    Must be >= 1. A window_size of 1 means attend only to self.

    Returns:
        A mask modifier function that implements causal sliding window masking.
    """

    if window_size < 1:
        raise ValueError(
            f"window_size must be >= 1 for sliding window attention mask, got {window_size}"
        )

    def sliding_window_mod(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        # Window mask: can only attend within the window
        # q_idx - kv_idx < window_size ensures we look at most window_size-1 tokens back
        return (kv_idx <= q_idx) & (q_idx - kv_idx < window_size)

    sliding_window_mod.__name__ = f"sliding_window_mod_window_size_{window_size}"

    return sliding_window_mod


_compiled_create_block_mask = compile(create_block_mask)


def create_attention_mask(*args, **kwargs):
    """Create an attention mask using compiled create_block_mask."""
    return _compiled_create_block_mask(*args, **kwargs)


def get_shared_prefix_starts(positions: torch.Tensor) -> torch.Tensor:
    """Mark segments that also attend to their document's first ``p`` tokens.

    Positions normally reset to 0 per document and grow by 1; a drop to ``p > 0``
    marks a segment that shares the document's first ``p`` tokens.

    Example:
        # Prompt [P0, P1] shared by completions [A0, A1] and [B0, B1], then [D0].
        get_shared_prefix_starts(torch.tensor([0, 1, 2, 3, 2, 3, 0]))
        # -> [False, False, False, False, True, False, False]
    """
    starts = torch.zeros_like(positions, dtype=torch.bool)
    starts[1:] = (positions[1:] > 0) & (positions[1:] != positions[:-1] + 1)
    return starts


def _create_varlen_metadata_with_shared_prefixes(
    positions: torch.Tensor,
    *,
    is_doc_start: torch.Tensor,
    reuses_prefix: torch.Tensor,
) -> VarlenAttentionMetadata:
    """Varlen metadata where a segment starting at ``p`` also attends to its document's first ``p`` tokens."""
    num_tokens = positions.shape[0]
    device = positions.device
    token_index = torch.arange(num_tokens, device=device)
    segment_starts = (is_doc_start | reuses_prefix).nonzero(as_tuple=True)[0]
    segment_ends = torch.cat([segment_starts[1:], token_index.new_tensor([num_tokens])])
    token_doc_starts = torch.cummax(
        torch.where(is_doc_start, token_index, 0), dim=0
    ).values
    segment_doc_starts = token_doc_starts[segment_starts]
    prefix_lengths = torch.where(
        reuses_prefix[segment_starts], positions[segment_starts], 0
    )
    query_lengths = segment_ends - segment_starts
    key_lengths = prefix_lengths + query_lengths
    cu_seq_q = torch.cat([segment_starts, segment_ends[-1:]]).to(torch.int32)
    cu_seq_k = torch.nn.functional.pad(key_lengths.cumsum(0), (1, 0)).to(torch.int32)
    # One host sync per microbatch rather than per layer.
    num_keys, max_q, max_k = torch.stack(
        [key_lengths.sum(), query_lengths.max(), key_lengths.max()]
    ).tolist()

    key_segment = torch.repeat_interleave(
        torch.arange(segment_starts.numel(), device=device),
        key_lengths,
        output_size=num_keys,
    )
    key_offset = torch.arange(num_keys, device=device) - cu_seq_k[key_segment]
    key_prefix_length = prefix_lengths[key_segment]
    kv_indices = torch.where(
        key_offset < key_prefix_length,
        segment_doc_starts[key_segment] + key_offset,
        segment_starts[key_segment] + key_offset - key_prefix_length,
    )

    if spmd.is_type_checking():
        for metadata in (cu_seq_q, cu_seq_k, kv_indices):
            spmd.mutate_type(metadata, "dp", src=spmd.R, dst=spmd.V)
    return VarlenAttentionMetadata(
        cu_seq_q=cu_seq_q,
        cu_seq_k=cu_seq_k,
        max_q=max_q,
        max_k=max_k,
        kv_indices=kv_indices,
    )


def create_varlen_metadata_for_document(
    positions: torch.Tensor,
    *,
    padding_mask: torch.Tensor | None = None,
    max_num_documents: int | None = None,
    max_context_length: int | None = None,
    allow_shared_prefixes: bool = False,
) -> VarlenAttentionMetadata:
    """Creates cumulative sequence length indices needed for variable length attention.

    Document boundaries are detected where ``positions`` resets to 0 (same
    convention as :func:`get_document_mask_mod`).

    Args:
        positions: Per-token position tensor with shape ``[T]``. Positions
            reset to 0 at each document start.
        padding_mask: Per-token boolean tensor that is true for padding. This
            distinguishes padding position resets from real document starts so
            their fixed metadata capacity can be reserved separately.
        max_num_documents: Upper bound on non-padding document segments in the
            local token batch. When set, the device offsets have a fixed shape
            as required for CUDA graph capture. Padding segments are reserved
            separately when ``padding_mask`` is provided.
        max_context_length: Maximum length of one document segment. Required
            with ``max_num_documents`` so the fixed-shape metadata can avoid a
            device-to-host synchronization.

    Returns:
        VarlenAttentionMetadata containing cumulative sequence length indices for q, k,
        and max_seq_len.
    """
    num_tokens = positions.shape[0]
    device = positions.device

    real_doc_starts = positions == 0
    padding_doc_starts = None
    if padding_mask is None:
        is_doc_start = real_doc_starts
    else:
        padding_mask = padding_mask.to(torch.bool)
        real_doc_starts = real_doc_starts & ~padding_mask
        padding_doc_starts = (positions == 0) & padding_mask
        is_doc_start = real_doc_starts | padding_doc_starts

    reuses_prefix = (
        get_shared_prefix_starts(positions) if allow_shared_prefixes else None
    )

    if max_num_documents is not None:
        if max_context_length is None:
            raise ValueError(
                "max_context_length is required when max_num_documents is set"
            )

        max_num_padding_segments = (
            (num_tokens + max_context_length - 1) // max_context_length
            if padding_mask is not None
            else 0
        )
        max_num_segments = max_num_documents + max_num_padding_segments
        num_slots = max_num_segments + 1
        slot = torch.cumsum(is_doc_start, 0) - 1
        scatter_index = torch.where(
            is_doc_start & (slot < max_num_segments),
            slot,
            torch.full_like(slot, num_slots),
        )
        packed_cu_seqlens = torch.full(
            (num_slots + 1,), num_tokens, dtype=torch.int32, device=device
        )
        packed_cu_seqlens.scatter_(
            0,
            scatter_index,
            torch.arange(num_tokens, dtype=torch.int32, device=device),
        )
        torch._assert_async(real_doc_starts.sum() <= max_num_documents)
        if padding_doc_starts is not None:
            torch._assert_async(padding_doc_starts.sum() <= max_num_padding_segments)
        if reuses_prefix is not None:
            torch._assert_async(~reuses_prefix.any())
        packed_cu_seqlens = packed_cu_seqlens[:num_slots]
        max_seqlen = max_context_length
    else:
        if reuses_prefix is not None and reuses_prefix.any():
            return _create_varlen_metadata_with_shared_prefixes(
                positions, is_doc_start=is_doc_start, reuses_prefix=reuses_prefix
            )
        doc_starts = is_doc_start.nonzero(as_tuple=True)[0].to(torch.int32)
        packed_cu_seqlens = torch.cat(
            [
                doc_starts,
                torch.tensor([num_tokens], dtype=torch.int32, device=device),
            ]
        )
        seq_lengths = torch.diff(packed_cu_seqlens)

        if seq_lengths.numel() > 0:
            # device to host sync but only done once per model forward
            max_seqlen = int(seq_lengths.max().item())
        else:
            max_seqlen = 0

    if spmd.is_type_checking():
        # Packed document boundaries are rank-local ragged metadata, so they
        # vary across DP ranks even when construction initially infers R.
        spmd.mutate_type(packed_cu_seqlens, "dp", src=spmd.R, dst=spmd.V)
    return VarlenAttentionMetadata(
        cu_seq_q=packed_cu_seqlens,
        cu_seq_k=packed_cu_seqlens,
        max_q=max_seqlen,
        max_k=max_seqlen,
    )
