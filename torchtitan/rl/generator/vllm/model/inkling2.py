# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""vLLM generation for Inkling 2.

Each visit of a decoder layer (Mini runs its recurrent core several times) owns
one paged K/V cache and one short-convolution state slot per request:

    attention    FA4 over the paged cache, with the relative bias gathered in a
                 CuTe ``score_mod`` and the per-query sink applied from the LSE
    convolution  the last ``kernel_size - 1`` inputs of the layer's four causal
                 convolutions (K, V, attention output, MoE output), one vLLM
                 short-convolution state per visit; fixed filters run Attention
                 Gym's paged convolution on it, as the trainer runs its packed one
"""

import dataclasses
import math
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    is_conv_state_dim_first,
    MambaStateCopyFuncCalculator,
    MambaStateShapeCalculator,
)
from vllm.v1.attention.backend import AttentionBackend, MultipleOf
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpec

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import InnerAttention
from torchtitan.models.common.attn_gym import (
    causal_conv1d_decode,
    paged_causal_conv1d,
    require_attn_gym,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.inkling2.attention import (
    apply_sink,
    dynamic_convolution,
    Inkling2ShortConvolution,
)
from torchtitan.models.inkling2.model import Inkling2, Inkling2Block, Inkling2Mini
from torchtitan.rl.generator.attention.attention import kv_page_size
from torchtitan.rl.generator.local_compile import inference_local_compile
from torchtitan.rl.generator.vllm.attention.linear_attention import (
    configure_hybrid_state,
    get_linear_attention_metadata,
    LinearAttentionExecutionPath,
    TorchTitanLinearAttentionBackend,
)
from torchtitan.rl.generator.vllm.attention.paged_cache import PagedBackend, PagedCache
from torchtitan.rl.generator.vllm.attention.query_positions import (
    split_leading_single_token_queries,
    vllm_query_requests,
)

# T = packed tokens, S = requests, B = state slots, P = pages, G = tokens per page,
# H = query heads, J = KV heads, N = head width, R = relative-state width,
# O = relative-bias extent, C = convolution channels, K = convolution taps,
# D = a convolution's input width (C), W = state history rows (K - 1),
# X = a slot's state width (all four convolutions' channels).


def _visits(config: Inkling2.Config) -> list[list[int]]:
    """``visits[layer][loop_pass]``: each layer visit's index in forward order.

    Mini 24 layers, core [6, 18) x 3 passes:
        layers 0-5   -> visits 0-5
        layer 6      -> visits 6, 18, 30
        layer 17     -> visits 17, 29, 41
        layers 18-23 -> visits 42-47
    """
    num_layers = len(config.layers)
    if not isinstance(config, Inkling2Mini.Config):
        return [[i] for i in range(num_layers)]
    loop = config.loop
    core = loop.end - loop.start
    visits = [[i] for i in range(loop.start)]
    visits += [
        [loop.start + p * core + i for p in range(loop.passes)] for i in range(core)
    ]
    first_after = loop.start + loop.passes * core
    visits += [[first_after + i] for i in range(num_layers - loop.end)]
    return visits


# vLLM orders and groups cache layers by the one integer in their names; a visit index
# is not a layer index in Mini.
def _kv_cache_prefix(visit: int) -> str:
    return f"model.layer_visits.{visit}.kv_cache"


def _conv_state_prefix(visit: int) -> str:
    return f"model.layer_visits.{visit}.conv_state"


def _conv_columns(config: Inkling2.Config) -> tuple[dict[str, int], int]:
    """Each convolution's first channel in a visit's state, and the state's width:
    K | V | attention output | MoE output."""
    attention = config.layers[0].attention
    kv_width = attention.n_kv_heads * attention.head_dim
    offsets = {
        "k": 0,
        "v": kv_width,
        "attention": 2 * kv_width,
        "ffn": 2 * kv_width + config.dim,
    }
    return offsets, 2 * kv_width + 2 * config.dim


def _validate_vllm_config(vllm_config) -> None:
    """Reject engine settings Inkling 2 generation does not support. ``PagedCache``
    checks the cache dtype, speculative decoding and decode CP."""
    if is_in_batch_invariant_mode():
        # TODO: bitwise parity needs the trainer and generator on one kernel, e.g.
        # FA4 with this score_mod in the trainer (FlexAttention BACKEND="FLASH"),
        # which needs FA4 backward through aux_tensors.
        raise ValueError(
            "Inkling 2 generation runs FA4 and the trainer FlexAttention, so their "
            "logprobs cannot match bitwise; turn off debug.batch_invariant."
        )
    if torch.version.hip is not None or torch.cuda.get_device_capability()[0] != 10:
        raise ValueError(
            "Inkling 2 generation's paged FA4 attention with a score_mod is verified "
            "only on SM100 GPUs."
        )
    try:
        import flash_attn.cute.interface  # noqa: F401
    except ImportError as error:
        raise ValueError(
            "Inkling 2 generation needs FA4: scripts/install_rl_env.sh --flash-attn 4."
        ) from error
    if vllm_config.cache_config.enable_prefix_caching:
        raise ValueError(
            "Inkling 2 generation keeps one short-convolution state per request and "
            "does not restore it from cached prefixes; set enable_prefix_caching=False."
        )
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        raise ValueError("Inkling 2 does not support tensor parallelism.")
    if vllm_config.model_config.dtype != torch.bfloat16:
        raise ValueError(
            "Inkling 2 generation's FA4 score_mod reads a bf16 bias table."
        )
    if vllm_config.cache_config.mamba_cache_dtype not in {"auto", "float32"}:
        raise ValueError(
            "Inkling 2 generation keeps FP32 convolution state, as the trainer "
            "convolves in FP32; leave mamba_cache_dtype='auto'."
        )
    if is_conv_state_dim_first():
        raise ValueError(
            "Inkling 2 short-convolution state requires VLLM_SSM_CONV_STATE_LAYOUT=SD."
        )


class _Inkling2ConvState(Module, MambaBase):
    """One layer visit's short-convolution inputs: the last ``kernel_size - 1`` rows
    of each request, ``[B, K - 1, C]``."""

    supports_dcp = False

    def __init__(self, *, prefix: str, num_channels: int, kernel_size: int):
        super().__init__()
        vllm_config = get_current_vllm_config()
        self.prefix = prefix
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.kv_cache = (torch.tensor([]),)
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate Inkling 2 convolution state name: {prefix}")
        context[prefix] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return TorchTitanLinearAttentionBackend

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            1, self.num_channels, self.kernel_size
        )

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return (torch.float32,)


def _state_block(state_BWX: torch.Tensor, channel_offset: int, num_channels: int):
    """One convolution's ``[B, K - 1, C]`` history in a visit's state.

    A slot stores its convolutions' histories one after another, so each is compact
    within the slot, as Attention Gym's paged kernels require:

        slot b: [ K: (K-1) x C_k | V: (K-1) x C_v | attention: ... | MoE: ... ]
    """
    num_slots, history, width = state_BWX.shape
    assert state_BWX.stride(1) == width and state_BWX.stride(2) == 1
    return state_BWX.as_strided(
        (num_slots, history, num_channels),
        (state_BWX.stride(0), num_channels, 1),
        state_BWX.storage_offset() + history * channel_offset,
    )


class VLLMInkling2ShortConvolution(Inkling2ShortConvolution):
    """Continues each request's short convolution from its state slot.

    Fixed filters run Attention Gym's paged convolution, which reads and advances
    the slot in place; dynamic taps gather windows from the slot.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Inkling2ShortConvolution.Config):
        state_prefixes: tuple[str, ...]
        """One convolution state per loop pass."""
        channel_offset: int

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        require_attn_gym(paged_causal_conv1d, causal_conv1d_decode)
        self.state_prefixes = config.state_prefixes
        self.channel_offset = config.channel_offset
        self._static_forward_context = (
            get_current_vllm_config().compilation_config.static_forward_context
        )

    def forward(
        self,
        x_TD: torch.Tensor,
        weight: torch.Tensor,
        positions_T: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        loop_pass: int,
        taps_TJK: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert cu_seqlens is None
        prefix = self.state_prefixes[loop_pass]
        metadata = get_linear_attention_metadata(prefix)
        if metadata is None or metadata.num_actual_tokens == 0:
            # Profiling and warmup runs: no request state.
            return x_TD
        query_start_loc = metadata.non_spec_query_start_loc
        state_indices = metadata.non_spec_state_indices_tensor
        has_initial_state = metadata.has_initial_state
        assert (
            query_start_loc is not None
            and state_indices is not None
            and has_initial_state is not None
        )
        (state,) = self._static_forward_context[prefix].kv_cache
        state_BWC = _state_block(state, self.channel_offset, x_TD.shape[-1])
        if taps_TJK is not None:
            # Every padded slot, so CUDA graphs see fixed shapes: padding requests
            # have no rows and the null slot.
            windows_TDK, new_state_SWC = _cached_causal_windows(
                x_TD,
                positions_T,
                state_BWC,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                kernel_size=taps_TJK.size(-1),
            )
            state_BWC[state_indices.long()] = new_state_SWC
            return dynamic_convolution(x_TD, weight, taps_TJK, windows_TDK)
        # FP32 like the trainer's packed convolution.
        x_TC = x_TD[: metadata.num_actual_tokens].float()
        weight_CK = weight[:, 0].float()
        if metadata.execution_path is LinearAttentionExecutionPath.SINGLE_TOKEN:
            conv_TC = causal_conv1d_decode(
                x_TC[: state_indices.numel()],
                weight_CK,
                state_BWC,
                state_indices=state_indices,
                has_initial_state=has_initial_state,
            )
        else:
            conv_TC = paged_causal_conv1d(
                x_TC.unsqueeze(0),
                weight_CK,
                state_BWC,
                state_indices,
                cu_seqlens=query_start_loc,
                has_initial_state=has_initial_state,
            ).squeeze(0)
        return _conv_residual(conv_TC, x_TD, weight.size(-1))


@inference_local_compile(
    is_batch_invariant=True, is_bitwise=False, dynamic=True, recompile_limit=32
)
def _conv_residual(
    conv_TC: torch.Tensor, x_TD: torch.Tensor, kernel_size: int
) -> torch.Tensor:
    conv_TD = F.pad(conv_TC, (0, 0, 0, x_TD.shape[0] - conv_TC.shape[0]))
    return ((conv_TD + x_TD.float()) / math.sqrt(kernel_size + 1)).to(x_TD.dtype)


@inference_local_compile(
    is_batch_invariant=True, is_bitwise=False, dynamic=True, recompile_limit=32
)
def _cached_causal_windows(
    x_TC: torch.Tensor,
    positions_T: torch.Tensor,
    state_BWC: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    kernel_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The trainer's causal windows (``_causal_windows``) for one step of vLLM requests.

    Taps before the step come from each request's slot in ``state_BWC``, whose row
    ``w`` holds the input ``kernel_size - 1 - w`` tokens before the step. Also returns
    each request's new state, the step's last ``kernel_size - 1`` inputs.

    Args:
        x_TC: The step's packed inputs; rows past ``query_start_loc[-1]`` are padding.
        positions_T: Each row's position in its request.
        state_BWC: ``[slots, kernel_size - 1, C]`` state, a view that may be strided.
        query_start_loc: ``[S + 1]`` row offsets of the step's requests.
        state_indices: ``[S]`` state slot of each request.
    """
    state_indices = state_indices.long()
    history = kernel_size - 1
    rows_T, request_T, valid_T = vllm_query_requests(
        query_start_loc, state_indices.numel(), x_TC.shape[0]
    )
    local_T = rows_T - query_start_loc[request_T]
    slots_T = state_indices[request_T]
    taps = []
    for lag in range(history, -1, -1):
        from_step_TC = x_TC[(rows_T - lag).clamp(min=0)]
        from_state_TC = state_BWC[
            slots_T, (history - (lag - local_T)).clamp(0, history - 1)
        ]
        tap_TC = torch.where((lag <= local_T)[:, None], from_step_TC, from_state_TC)
        visible_T = valid_T & (lag <= positions_T)
        taps.append(tap_TC.float().masked_fill(~visible_T[:, None], 0))

    # Row w of the new state: the step's row ``length - history + w``, or the old
    # state's row ``length + w`` when the step is shorter than the history.
    lengths_S = query_start_loc.diff()
    sources_SW = (
        lengths_S[:, None] - history + torch.arange(history, device=x_TC.device)
    )
    from_step_SWC = x_TC[
        (query_start_loc[:-1, None] + sources_SW).clamp(0, x_TC.shape[0] - 1)
    ]
    from_state_SWC = state_BWC[
        state_indices[:, None], (sources_SW + history).clamp(0, history - 1)
    ]
    new_state_SWC = torch.where(
        (sources_SW >= 0)[..., None], from_step_SWC, from_state_SWC
    ).to(state_BWC.dtype)
    return torch.stack(taps, dim=-1), new_state_SWC


@cache
def _relative_bias_score_mod(extent: int):
    """FA4 ``score_mod`` adding ``bias[q, h, lag]`` for ``0 <= lag < extent``.

    ``aux_tensors[0]`` is the step's ``[T, H, O]`` bias table. FA4 passes ``q_idx`` and
    ``kv_idx`` within the request, with queries at the end of its keys.
    """
    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def _fragment(ssa, dtype):
        fragment = cute.make_rmem_tensor(ssa.shape, dtype)
        fragment.store(ssa)
        return fragment

    @cute.jit
    def score_mod(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        bias_THO = aux_tensors[0]
        query_position = q_idx + (seqlen_info.seqlen_k - seqlen_info.seqlen_q)
        lag = query_position - kv_idx
        in_range = (lag >= cute.full_like(lag, 0)) & (lag < cute.full_like(lag, extent))
        safe_lag = cute.where(in_range, lag, cute.full_like(lag, 0))
        row = _fragment(q_idx + seqlen_info.offset_q, cutlass.Int32)
        head = _fragment(h_idx, cutlass.Int32)
        column = _fragment(safe_lag, cutlass.Int32)
        loaded = cute.make_rmem_tensor(cute.size(row.shape), cutlass.BFloat16)
        loaded[0] = bias_THO[row[0], head[0], column[0]]
        bias = loaded.load().to(cutlass.Float32)
        return score + cute.where(in_range, bias, cute.full_like(bias, 0.0))

    score_mod.__vec_size__ = 1
    score_mod.__cute_hash__ = f"torchtitan_inkling2_relative_bias_{extent}"
    return score_mod


class _Inkling2PagedBackend(PagedBackend):
    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        page_size = kv_page_size("FA4", batch_invariant=False)
        assert page_size is not None
        return [page_size]


class _Inkling2PagedCache(PagedCache):
    """Pages sized for FA4's single-token decode kernel."""

    def get_attn_backend(self):
        return _Inkling2PagedBackend


class VLLMInkling2InnerAttention(InnerAttention):
    """Paged FA4 attention for each visit of one Inkling 2 layer.

    The enclosing ``Inkling2Attention`` owns every parameter; this module owns the
    per-visit caches and the kernel call.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        visits: tuple[int, ...]
        """This layer's visit index for each loop pass."""
        num_kv_heads: int
        head_dim: int
        sliding_window_size: int | None
        conv_channels: int
        conv_kernel_size: int

        @property
        def is_full_attention(self) -> bool:
            return self.sliding_window_size is None

    def __init__(self, config: Config) -> None:
        super().__init__()
        _validate_vllm_config(get_current_vllm_config())
        self.sliding_window_size = config.sliding_window_size
        self.caches = [
            _Inkling2PagedCache(
                prefix=_kv_cache_prefix(visit),
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
                sliding_window_size=config.sliding_window_size,
            )
            for visit in config.visits
        ]
        # Owned here (one per visit) and read by the layer's four short convolutions.
        self.conv_states = [
            _Inkling2ConvState(
                prefix=_conv_state_prefix(visit),
                num_channels=config.conv_channels,
                kernel_size=config.conv_kernel_size,
            )
            for visit in config.visits
        ]

    def forward(
        self,
        q_THN: torch.Tensor,
        k_TJN: torch.Tensor,
        v_TJN: torch.Tensor,
        r_THR: torch.Tensor,
        rel_proj_RO: torch.Tensor,
        sinks_TH: torch.Tensor,
        *,
        attention_metadata: None,
        loop_pass: int,
    ) -> torch.Tensor:
        assert attention_metadata is None
        # The trainer's table: a bf16 matmul of the clipped state and projection.
        # Built before the metadata check so vLLM's memory profile run, which has no
        # metadata, allocates it.
        bias_THO = torch.matmul(r_THR, rel_proj_RO)
        cache = self.caches[loop_pass]
        metadata = cache.metadata()
        if metadata is None or metadata.num_actual_tokens == 0:
            return torch.zeros_like(q_THN)
        num_tokens = metadata.num_actual_tokens
        cache.write(k_TJN, v_TJN, metadata)
        key_PGJN, value_PGJN = cache.views()
        out_THN, lse_TH = _paged_relative_attention(
            q_THN[:num_tokens],
            key_PGJN,
            value_PGJN,
            bias_THO[:num_tokens],
            query_start_loc=metadata.query_start_loc,
            seq_lens=metadata.seq_lens,
            block_table=metadata.block_table,
            max_query_len=metadata.max_query_len,
            max_seq_len=metadata.max_seq_len,
            sliding_window_size=self.sliding_window_size,
        )
        return _sink_and_pad(
            out_THN, lse_TH, sinks_TH, metadata.query_start_loc, q_THN.shape[0]
        )


@inference_local_compile(
    is_batch_invariant=True, is_bitwise=False, dynamic=True, recompile_limit=32
)
def _sink_and_pad(
    out_THN: torch.Tensor,
    lse_TH: torch.Tensor,
    sinks_TH: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_rows: int,
) -> torch.Tensor:
    """``apply_sink``, then zero the CUDA graph padding rows past the step's last
    query, which are undefined in FA4's output."""
    out_THN = apply_sink(out_THN, lse_TH, sinks_TH[: out_THN.shape[0]])
    out_THN = F.pad(out_THN, (0, 0, 0, 0, 0, num_rows - out_THN.shape[0]))
    valid_T = torch.arange(num_rows, device=out_THN.device) < query_start_loc[-1]
    return torch.where(valid_T[:, None, None], out_THN, 0)


def _paged_relative_attention(
    q_THN: torch.Tensor,
    key_PGJN: torch.Tensor,
    value_PGJN: torch.Tensor,
    bias_THO: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    sliding_window_size: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``relative_attention`` of each request's new queries over its paged keys,
    before the sink: returns the output and its log-sum-exp.

    A request's queries are the last of its ``seq_lens`` keys. ``bias_THO[t, h, lag]``
    is added to the score of the key ``lag`` positions before query ``t``.
    """
    from flash_attn.cute.interface import flash_attn_varlen_func

    window = sliding_window_size
    bias_THO = bias_THO.contiguous()

    def attend(cu_seqlens_q, max_seqlen_q, seqused_k):
        out_THN, lse_HT = flash_attn_varlen_func(
            q_THN,
            key_PGJN,
            value_PGJN,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seq_len,
            page_table=block_table,
            softmax_scale=q_THN.shape[-1] ** -0.5,
            causal=True,
            window_size=(None, None) if window is None else (window - 1, 0),
            score_mod=_relative_bias_score_mod(bias_THO.shape[-1]),
            aux_tensors=[bias_THO],
            return_lse=True,
        )
        return out_THN, lse_HT.transpose(0, 1)

    if max_query_len == 1:
        return attend(query_start_loc, max_query_len, seq_lens)
    (decode, prefill), num_decode_rows = split_leading_single_token_queries(
        query_start_loc, max_query_len, seq_lens
    )
    decode_out_THN, decode_lse_TH = attend(*decode)
    out_THN, lse_TH = attend(*prefill)
    is_decode_T = torch.arange(q_THN.shape[0], device=q_THN.device) < num_decode_rows
    return (
        torch.where(is_decode_T[:, None, None], decode_out_THN, out_THN),
        torch.where(is_decode_T[:, None], decode_lse_TH, lse_TH),
    )


def replace_inkling2_block_config(
    model_config: Decoder.Config, layer_idx: int
) -> Inkling2Block.Config:
    """Swap a layer's attention kernel and short convolutions for the cached ones."""
    assert isinstance(model_config, Inkling2.Config)
    layer = model_config.layers[layer_idx]
    visits = _visits(model_config)[layer_idx]
    offsets, num_channels = _conv_columns(model_config)
    state_prefixes = tuple(_conv_state_prefix(visit) for visit in visits)

    def short_conv(stream: str) -> VLLMInkling2ShortConvolution.Config:
        return VLLMInkling2ShortConvolution.Config(
            state_prefixes=state_prefixes, channel_offset=offsets[stream]
        )

    attention = layer.attention
    inner = attention.inner_attention
    attention = dataclasses.replace(
        attention,
        inner_attention=VLLMInkling2InnerAttention.Config(
            visits=tuple(visits),
            num_kv_heads=attention.n_kv_heads,
            head_dim=attention.head_dim,
            sliding_window_size=(
                None if inner.is_full_attention else inner.sliding_window_size
            ),
            conv_channels=num_channels,
            conv_kernel_size=attention.conv_kernel_size,
        ),
        k_short_conv=short_conv("k"),
        v_short_conv=short_conv("v"),
    )
    return dataclasses.replace(
        layer,
        attention=attention,
        attention_short_conv=short_conv("attention"),
        ffn_short_conv=short_conv("ffn"),
    )


def configure_inkling2_hybrid_model(model_cls: type, config: Decoder.Config) -> None:
    """Attach vLLM's hybrid-state interface: one short-convolution state per visit."""
    assert isinstance(config, Inkling2.Config)
    kernel_sizes = {layer.attention.conv_kernel_size for layer in config.layers}
    kernel_sizes |= {layer.conv_kernel_size for layer in config.layers}
    if len(kernel_sizes) != 1:
        raise ValueError(
            f"Inkling 2 generation needs one convolution kernel size, got {kernel_sizes}"
        )
    (kernel_size,) = kernel_sizes
    kv_widths = {
        layer.attention.n_kv_heads * layer.attention.head_dim for layer in config.layers
    }
    if len(kv_widths) != 1:
        raise ValueError(
            f"Inkling 2 generation needs one K/V width in every layer, got {kv_widths}"
        )
    _, num_channels = _conv_columns(config)

    def get_state_shape(vllm_config):
        return MambaStateShapeCalculator.short_conv_state_shape(
            1, num_channels, kernel_size
        )

    def get_state_dtype(vllm_config):
        return (torch.float32,)

    configure_hybrid_state(
        model_cls,
        get_state_shape=get_state_shape,
        get_state_dtype=get_state_dtype,
        get_state_copy_func=MambaStateCopyFuncCalculator.short_conv_state_copy_func,
    )
