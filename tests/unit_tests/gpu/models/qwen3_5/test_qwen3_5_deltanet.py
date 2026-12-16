# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace
from typing import cast
from unittest import mock

import torch
import torch.nn.functional as F
from attn_gym.linear import l2norm, recurrent_gdn
from attn_gym.linear.context_parallel import ContextParallelRouting
from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import (
    create_varlen_metadata_for_document,
    LinearAttentionMetadata,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.attention.cp_gdn import ContextParallelInnerGDN
from torchtitan.models.common.attention.cp_linear_attention import (
    ContextParallelLinearAttentionMetadata,
)
from torchtitan.models.common.attention.gdn import GDN, GDNKernel, InnerGDN

# Tensor shape suffixes: B batch, L seq len, H heads, K key head dim,
# V value head dim.


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Match Attention Gym's rsqrt-based L2 normalization."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _torch_native_gated_delta(
    q_BLHK: torch.Tensor,
    k_BLHK: torch.Tensor,
    v_BLHV: torch.Tensor,
    g_BLH: torch.Tensor,
    beta_BLH: torch.Tensor,
) -> torch.Tensor:
    """Standalone math reference for the gated delta rule recurrence.

    Sequential O(seqlen) loop -- far too slow for training; kept here as the
    numerical baseline for the fused kernels.

    Args:
        q_BLHK, k_BLHK: (batch, seq, num_heads, key_head_dim)
        v_BLHV: (batch, seq, num_heads, value_head_dim)
        g_BLH: (batch, seq, num_heads) -- log-space decay, always negative
        beta_BLH: (batch, seq, num_heads) -- update gate in (0, 1)

    Returns:
        output: (batch, seq, num_heads, value_head_dim)
    """
    B, L, H, K = q_BLHK.shape
    V = v_BLHV.shape[-1]
    dtype = q_BLHK.dtype

    # Upcast to float32 -- recurrence accumulates over seqlen steps
    q_BLHK = _l2norm(q_BLHK.float(), dim=-1) * (K**-0.5)
    k_BLHK = _l2norm(k_BLHK.float(), dim=-1)
    v_BLHV, g_BLH, beta_BLH = v_BLHV.float(), g_BLH.float(), beta_BLH.float()

    out_BLHV = torch.zeros(B, L, H, V, dtype=torch.float32, device=q_BLHK.device)
    state_BHKV = torch.zeros(B, H, K, V, dtype=torch.float32, device=q_BLHK.device)

    for t in range(L):
        q_BHK = q_BLHK[:, t]
        k_BHK = k_BLHK[:, t]
        v_BHV = v_BLHV[:, t]
        g_BH11 = g_BLH[:, t].exp().unsqueeze(-1).unsqueeze(-1)
        beta_BH1 = beta_BLH[:, t].unsqueeze(-1)

        state_BHKV = state_BHKV * g_BH11
        kv_mem_BHV = torch.einsum("bhkv,bhk->bhv", state_BHKV, k_BHK)
        delta_BHV = (v_BHV - kv_mem_BHV) * beta_BH1
        state_BHKV = state_BHKV + torch.einsum("bhk,bhv->bhkv", k_BHK, delta_BHV)
        out_BLHV[:, t] = torch.einsum("bhkv,bhk->bhv", state_BHKV, q_BHK)

    return out_BLHV.to(dtype)


def _torch_native_gated_delta_varlen(
    q_BLHK: torch.Tensor,
    k_BLHK: torch.Tensor,
    v_BLHV: torch.Tensor,
    g_BLH: torch.Tensor,
    beta_BLH: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
) -> torch.Tensor:
    """Varlen reference: run each packed document through the batched reference."""
    out_segments_BLHV: list[torch.Tensor] = []
    cu_seqlens_list = cu_seqlens_cpu.tolist()
    for start, end in zip(cu_seqlens_list[:-1], cu_seqlens_list[1:], strict=False):
        out_segments_BLHV.append(
            _torch_native_gated_delta(
                q_BLHK[:, start:end],
                k_BLHK[:, start:end],
                v_BLHV[:, start:end],
                g_BLH[:, start:end],
                beta_BLH[:, start:end],
            )
        )
    return torch.cat(out_segments_BLHV, dim=1)


def _reference_causal_conv1d_varlen(
    x_TD: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Per-document depthwise causal conv + silu, matching the model's Attention
    Gym varlen conv (which is CUDA-only). Patched over
    ``gdn._causal_conv1d_varlen`` for CPU runs.
    """
    conv_kernel_size = weight.shape[-1]
    out_segments_BTD: list[torch.Tensor] = []
    cu_seqlens_list = cu_seqlens.tolist()
    for start, end in zip(cu_seqlens_list[:-1], cu_seqlens_list[1:], strict=False):
        x_segment_BDT = F.pad(
            x_TD[start:end].transpose(0, 1).unsqueeze(0),
            [conv_kernel_size - 1, 0],
        )
        out_segment_BTD = F.conv1d(
            x_segment_BDT,
            weight,
            None,
            groups=weight.size(0),
        ).transpose(1, 2)
        out_segments_BTD.append(out_segment_BTD)
    return F.silu(torch.cat(out_segments_BTD, dim=1)).squeeze(0)


class ReferenceGatedDeltaKernel(nn.Module):
    """Drop-in replacement for GDNKernel backed by the reference math.

    Mirrors GDNKernel.forward's interface, including the grouped-query
    Q/K head expansion, so tests can swap it onto a built GDN and
    exercise the full varlen plumbing (flattening, conv resets, host-offset
    contract) on CPU.
    """

    def forward(
        self,
        xq_THK: torch.Tensor,
        xk_THK: torch.Tensor,
        xv_THV: torch.Tensor,
        g_TH: torch.Tensor,
        beta_TH: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if xq_THK.shape[1] != xv_THV.shape[1]:
            assert xv_THV.shape[1] % xq_THK.shape[1] == 0
            repeat = xv_THV.shape[1] // xq_THK.shape[1]
            xq_THK = xq_THK.repeat_interleave(repeat, dim=1)
            xk_THK = xk_THK.repeat_interleave(repeat, dim=1)

        xq_BLHK = xq_THK.unsqueeze(0)
        xk_BLHK = xk_THK.unsqueeze(0)
        xv_BLHV = xv_THV.unsqueeze(0)
        g_BLH = g_TH.unsqueeze(0)
        beta_BLH = beta_TH.unsqueeze(0)

        if cu_seqlens is None:
            return _torch_native_gated_delta(
                xq_BLHK, xk_BLHK, xv_BLHV, g_BLH, beta_BLH
            ).squeeze(0)
        return _torch_native_gated_delta_varlen(
            xq_BLHK, xk_BLHK, xv_BLHV, g_BLH, beta_BLH, cu_seqlens.cpu()
        ).squeeze(0)


class TestGatedDeltaNetContextParallel(unittest.TestCase):
    def test_backend_builds_routing_from_varlen_metadata(self):
        varlen = create_varlen_metadata_for_document(
            torch.tensor([0, 1, 0, 1], dtype=torch.int32)
        )
        attention_metadata = LinearAttentionMetadata(
            varlen=varlen,
            num_conv_history_tokens=3,
        )
        cp_group = SimpleNamespace(size=lambda: 2)
        routing = cast(ContextParallelRouting, object())

        with (
            mock.patch.object(
                ContextParallelRouting,
                "from_fragments",
                return_value=routing,
            ) as build_routing,
            mock.patch(
                "torchtitan.models.common.attention.cp_linear_attention.dist.get_rank",
                return_value=0,
            ),
            mock.patch(
                "torchtitan.models.common.attention.cp_linear_attention.spmd_mesh_group",
                return_value=cp_group,
            ),
        ):
            metadata = ContextParallelInnerGDN.prepare_cp_metadata(
                attention_metadata,
                permutation=None,
            )

        self.assertIs(metadata.cp_routing, routing)
        build_routing.assert_called_once_with(
            cu_seqlens_global=[0, 2, 4],
            fragments=[[(0, 2)], [(2, 4)]],
            cp_rank=0,
            device=varlen.cu_seq_q.device,
            slots=1,
            max_subsequences=2,
            conv_history=3,
        )

    def test_inner_gdn_uses_cp_convolution_history_and_routing(self):
        num_tokens = 4
        num_heads = 2
        head_dim = 128
        channels = num_heads * head_dim
        local_offsets = torch.tensor([0, 2, 4], dtype=torch.int32)
        routing = cast(
            ContextParallelRouting,
            SimpleNamespace(
                cu_seqlens=local_offsets,
                tail_sources=torch.zeros(1, 3, dtype=torch.int64),
            ),
        )
        metadata = ContextParallelLinearAttentionMetadata(
            varlen=None,
            num_conv_history_tokens=3,
            cp_routing=routing,
        )
        initial_state = torch.randn(2, 3, channels)
        output_1THV = torch.randn(1, num_tokens, num_heads, head_dim)
        cp_group = object()
        inner_gdn = ContextParallelInnerGDN.Config(
            conv_kernel_size=4,
            kernel=mock.MagicMock(),
        ).build()

        with (
            mock.patch(
                "torchtitan.models.common.attention.cp_gdn.context_parallel_conv_history",
                return_value=initial_state,
            ) as conv_history,
            mock.patch(
                "torchtitan.models.common.attention.gdn.causal_conv1d",
                side_effect=lambda x, _weight, **_kwargs: x,
            ),
            mock.patch(
                "torchtitan.models.common.attention.cp_gdn.l2norm",
                side_effect=lambda x, **_kwargs: x,
            ),
            mock.patch(
                "torchtitan.models.common.attention.cp_gdn.context_parallel_gdn",
                return_value=(output_1THV, None),
            ) as cp_gdn,
            mock.patch(
                "torchtitan.models.common.attention.cp_gdn.spmd_mesh_group",
                return_value=cp_group,
            ),
        ):
            output_THV = inner_gdn(
                torch.randn(num_tokens, 3 * channels),
                torch.randn(num_tokens, num_heads),
                torch.randn(num_tokens, num_heads),
                torch.randn(channels, 1, 4),
                torch.randn(channels, 1, 4),
                torch.randn(channels, 1, 4),
                torch.randn(num_heads),
                torch.randn(num_heads),
                key_head_dim=head_dim,
                value_head_dim=head_dim,
                attention_metadata=metadata,
            )

        self.assertEqual(output_THV.shape, (num_tokens, num_heads, head_dim))
        self.assertEqual(conv_history.call_count, 3)
        self.assertIs(cp_gdn.call_args.kwargs["routing"], routing)
        self.assertIs(cp_gdn.call_args.kwargs["group"], cp_group)


class TestQwen35DeltaNetVarlen(unittest.TestCase):
    def test_padding_mask_separates_padding_segment(self):
        try:
            from torchtitan.config.parallelism import ParallelismConfig
            from torchtitan.models.qwen3_5 import MODEL_FLAVORS
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(
                f"Qwen3.5 optional dependency unavailable: {exc.name}"
            ) from exc

        with torch.device("meta"):
            build_config, max_context_length = MODEL_FLAVORS["debugmodel_mm"]
            model = build_config(
                "flex",
                seq_len=max_context_length,
                parallelism=ParallelismConfig(),
            ).build()
        positions = torch.tensor([0, 1, 2, 0, 1], dtype=torch.int32)
        padding_mask = torch.tensor([False, False, False, True, True])

        attention_metadata = model._get_attention_metadata(
            positions, padding_mask=padding_mask
        )

        torch.testing.assert_close(
            attention_metadata[InnerGDN].varlen.cu_seq_q,
            torch.tensor([0, 3, 5], dtype=torch.int32),
        )

    def test_flex_masks_include_delta_net_varlen_metadata(self):
        try:
            from torchtitan.config.parallelism import ParallelismConfig
            from torchtitan.models.qwen3_5 import MODEL_FLAVORS
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(
                f"Qwen3.5 optional dependency unavailable: {exc.name}"
            ) from exc

        with torch.device("meta"):
            build_config, max_context_length = MODEL_FLAVORS["debugmodel_mm"]
            model = build_config(
                "flex",
                seq_len=max_context_length,
                parallelism=ParallelismConfig(),
            ).build()
        positions = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int32)
        full_attention_mask = mock.sentinel.full_attention_mask
        full_attention_backend = next(
            type(layer.attention.inner_attention)
            for layer in model.layers.values()
            if layer.full_attn
        )
        full_attention_config = model.config.first_full_attention.inner_attention

        with mock.patch.object(
            type(full_attention_config),
            "build_attention_metadata",
            return_value=full_attention_mask,
        ):
            attention_metadata = model._get_attention_metadata(positions)

        self.assertIs(attention_metadata[full_attention_backend], full_attention_mask)
        torch.testing.assert_close(
            attention_metadata[InnerGDN].varlen.cu_seq_q,
            torch.tensor([0, 2, 5], dtype=torch.int32),
        )

    def _make_deltanet(
        self,
        *,
        use_fused: bool = False,
        dim: int = 4,
        key_head_dim: int = 2,
        value_head_dim: int = 2,
        num_key_heads: int = 1,
        num_value_heads: int = 1,
        conv_kernel_size: int = 3,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        try:
            from torchtitan.models.common import Conv1d, GatedRMSNorm, Linear, SiLU
            from torchtitan.models.common.attention.gdn import GDN, GDNKernel, InnerGDN
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(
                f"Qwen3.5 optional dependency unavailable: {exc.name}"
            ) from exc

        key_dim = num_key_heads * key_head_dim
        value_dim = num_value_heads * value_head_dim
        in_proj_dim = 2 * key_dim + 2 * value_dim + 2 * num_value_heads

        def linear(out_features: int) -> Linear.Config:
            return Linear.Config(
                in_features=dim,
                out_features=out_features,
                bias=False,
            )

        def conv(channels: int) -> Conv1d.Config:
            return Conv1d.Config(
                in_channels=channels,
                out_channels=channels,
                kernel_size=conv_kernel_size,
                groups=channels,
                bias=False,
            )

        model = GDN.Config(
            n_heads=num_value_heads,
            key_head_dim=key_head_dim,
            value_head_dim=value_head_dim,
            n_key_heads=num_key_heads,
            conv_kernel_size=conv_kernel_size,
            in_proj=linear(in_proj_dim),
            conv_q=conv(key_dim),
            conv_k=conv(key_dim),
            conv_v=conv(value_dim),
            inner_attention=InnerGDN.Config(
                conv_kernel_size=conv_kernel_size,
                kernel=GDNKernel.Config(),
            ),
            norm=GatedRMSNorm.Config(
                dim=value_head_dim,
                eps=1e-6,
                activation_fn=SiLU.Config(),
            ),
            out_proj=Linear.Config(
                in_features=value_dim,
                out_features=dim,
                bias=False,
            ),
        ).build()
        if not use_fused:
            model.inner_attention.kernel = ReferenceGatedDeltaKernel()

        model = model.to(device=device, dtype=dtype)
        with torch.no_grad():
            for param in model.parameters():
                values = torch.linspace(
                    -0.2,
                    0.2,
                    param.numel(),
                    dtype=param.dtype,
                    device=param.device,
                )
                param.copy_(values.reshape_as(param))
            model.A_log.fill_(0.0)
            model.dt_bias.zero_()
            model.norm.weight.fill_(1.0)
        return model

    def _main_forward_reference(self, model, x_TD, attention_metadata=None):
        """Run the current main-branch GatedDeltaNet forward structure."""
        num_tokens = x_TD.shape[0]
        cu_seqlens = None
        if attention_metadata is not None:
            cu_seqlens = attention_metadata.cu_seq_q.clone()

        def causal_conv(tensor, conv):
            if cu_seqlens is not None:
                return _reference_causal_conv1d_varlen(
                    tensor,
                    conv.weight,
                    cu_seqlens,
                )
            tensor = F.pad(
                tensor.transpose(0, 1).unsqueeze(0),
                [conv.weight.shape[-1] - 1, 0],
            )
            return (
                F.silu(
                    F.conv1d(
                        tensor,
                        conv.weight,
                        None,
                        groups=conv.weight.size(0),
                    )
                )
                .squeeze(0)
                .transpose(0, 1)
            )

        # The six projections' weights, taken from in_proj's rows (grouped by key head).
        split_sizes = model.in_proj_split_sizes
        w_q, w_k, w_v, w_z, w_a, w_b = (
            weight.flatten(0, 1)
            for weight in model.in_proj.weight.unflatten(
                0, (-1, sum(split_sizes))
            ).split(split_sizes, dim=1)
        )
        query_THK = causal_conv(F.linear(x_TD, w_q), model.conv_q).reshape(
            num_tokens, -1, model.key_head_dim
        )
        key_THK = causal_conv(F.linear(x_TD, w_k), model.conv_k).reshape(
            num_tokens, -1, model.key_head_dim
        )
        value_THV = causal_conv(F.linear(x_TD, w_v), model.conv_v).reshape(
            num_tokens, -1, model.value_head_dim
        )
        gate_THV = F.linear(x_TD, w_z).reshape(num_tokens, -1, model.value_head_dim)
        a_TH = F.linear(x_TD, w_a)
        b_TH = F.linear(x_TD, w_b)
        decay_TH = -torch.exp(model.A_log.float()) * F.softplus(
            a_TH.float() + model.dt_bias
        )
        update_gate_TH = torch.sigmoid(b_TH)
        output_THV = model.inner_attention.kernel(
            query_THK,
            key_THK,
            value_THV,
            decay_TH,
            update_gate_TH,
            cu_seqlens=cu_seqlens,
        )
        output_THV = model.norm(output_THV, gate_THV)
        return model.out_proj(output_THV.reshape(num_tokens, -1))

    def test_extracted_forward_matches_main(self):
        torch.manual_seed(42)
        # Two key heads with two value heads each, so in_proj has two row groups.
        model = self._make_deltanet(num_key_heads=2, num_value_heads=4)
        x_TD = torch.randn(10, 4)
        positions = torch.tensor(
            [0, 1, 0, 1, 2, 0, 1, 2, 0, 1],
            dtype=torch.int32,
        )
        attention_metadata = create_varlen_metadata_for_document(positions)

        for masks in (None, attention_metadata):
            with mock.patch(
                "torchtitan.models.common.attention.gdn._causal_conv1d_varlen",
                _reference_causal_conv1d_varlen,
            ):
                metadata = (
                    LinearAttentionMetadata(
                        varlen=masks,
                        num_conv_history_tokens=model.conv_q.weight.shape[-1] - 1,
                    )
                    if masks is not None
                    else None
                )
                actual = model(x_TD, metadata)
            expected = self._main_forward_reference(model, x_TD, masks)
            # One in_proj GEMM vs six: cuBLAS may pick other kernels (A10G does), so
            # compare at fp32 tolerance rather than bitwise.
            torch.testing.assert_close(actual, expected)

    def _assert_packed_run_matches_per_document(self, model, x, positions, masks):
        """Packed forward under ``masks`` must equal stitched per-doc forwards.

        The model's varlen conv is Attention Gym (CUDA-only); substitute the
        per-document torch reference for these CPU runs. The per-document
        forwards below take the non-varlen conv path, which runs on CPU.
        """
        with mock.patch(
            "torchtitan.models.common.attention.gdn._causal_conv1d_varlen",
            _reference_causal_conv1d_varlen,
        ):
            actual = model(
                x,
                LinearAttentionMetadata(
                    varlen=masks,
                    num_conv_history_tokens=model.conv_q.weight.shape[-1] - 1,
                ),
            )

        expected = torch.empty_like(actual)
        starts = (positions == 0).nonzero(as_tuple=True)[0].tolist()
        ends = starts[1:] + [positions.shape[0]]
        for start, end in zip(starts, ends, strict=False):
            expected[start:end] = model(x[start:end])

        self.assertTrue(torch.allclose(actual, expected, rtol=0.0, atol=1e-6))

    def test_varlen_matches_independent_document_forwards(self):
        torch.manual_seed(42)
        model = self._make_deltanet()
        x_TD = torch.randn(10, 4)
        positions = torch.tensor(
            [0, 1, 0, 1, 2, 0, 1, 2, 0, 1],
            dtype=torch.int32,
        )

        attention_metadata = create_varlen_metadata_for_document(positions)
        self._assert_packed_run_matches_per_document(
            model, x_TD, positions, attention_metadata
        )

    def test_get_attention_metadata_pairs_flex_mask_with_deltanet_offsets(self):
        """Qwen35Model groups each metadata value by its attention backend."""
        from torch.nn.attention.flex_attention import BlockMask

        try:
            from torchtitan.models.qwen3_5 import build_model_config
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(
                f"Qwen3.5 optional dependency unavailable: {exc.name}"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        positions = torch.tensor(
            [0, 1, 2, 0, 1, 0, 1, 2, 3, 4],
            dtype=torch.int32,
            device=device,
        )

        flex_model = build_model_config(
            "debugmodel_mm", attn_backend="flex", parallelism=ParallelismConfig()
        ).build()
        masks = flex_model._get_attention_metadata(positions)
        flex_backend = next(
            type(layer.attention.inner_attention)
            for layer in flex_model.layers.values()
            if layer.full_attn
        )
        self.assertIsInstance(masks, dict)
        self.assertEqual(set(masks.keys()), {flex_backend, InnerGDN})
        self.assertIsInstance(masks[flex_backend], BlockMask)
        self.assertIsInstance(masks[InnerGDN], LinearAttentionMetadata)
        self.assertIsInstance(masks[InnerGDN].varlen, VarlenAttentionMetadata)
        # Three packed documents have lengths 3, 2, and 5.
        torch.testing.assert_close(
            masks[InnerGDN].varlen.cu_seq_q,
            torch.tensor([0, 3, 5, 10], dtype=torch.int32, device=device),
        )

        # Each block picks the entry matching its layer type.
        metadata_keys = {
            type(layer.attention.inner_attention)
            for layer in flex_model.layers.values()
        }
        self.assertEqual(metadata_keys, {flex_backend, InnerGDN})
        for layer in flex_model.layers.values():
            self.assertEqual(
                type(layer.attention.inner_attention),
                flex_backend if layer.full_attn else InnerGDN,
            )

        varlen_model = build_model_config(
            "debugmodel_mm", attn_backend="varlen", parallelism=ParallelismConfig()
        ).build()
        varlen_masks = varlen_model._get_attention_metadata(positions)
        varlen_backend = next(
            type(layer.attention.inner_attention)
            for layer in varlen_model.layers.values()
            if layer.full_attn
        )
        self.assertIsInstance(varlen_masks, dict)
        self.assertIsInstance(varlen_masks[varlen_backend], VarlenAttentionMetadata)
        torch.testing.assert_close(
            varlen_masks[varlen_backend].cu_seq_q,
            varlen_masks[InnerGDN].varlen.cu_seq_q,
        )
        self.assertIsInstance(varlen_masks[InnerGDN], LinearAttentionMetadata)
        torch.testing.assert_close(
            varlen_masks[InnerGDN].varlen.cu_seq_q,
            torch.tensor([0, 3, 5, 10], dtype=torch.int32, device=device),
        )

        deltanet_only_config = build_model_config(
            "debugmodel_mm", parallelism=ParallelismConfig()
        )
        deltanet_only_config.layers = [
            layer
            for layer in deltanet_only_config.layers
            if isinstance(layer.attention, GDN.Config)
        ]
        deltanet_only_model = deltanet_only_config.build()
        deltanet_only_masks = deltanet_only_model._get_attention_metadata(positions)
        self.assertEqual(set(deltanet_only_masks.keys()), {InnerGDN})
        self.assertIsInstance(deltanet_only_masks[InnerGDN], LinearAttentionMetadata)
        torch.testing.assert_close(
            deltanet_only_masks[InnerGDN].varlen.cu_seq_q,
            torch.tensor([0, 3, 5, 10], dtype=torch.int32, device=device),
        )

    def _assert_fused_varlen_matches_per_document(
        self, *, atol: float, rtol: float
    ) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is unavailable")

        device = "cuda"
        dtype = torch.bfloat16
        torch.manual_seed(42)
        # The fused chunk kernel requires 128-wide heads. Unequal key and value
        # head counts also exercise grouped-head execution.
        model = self._make_deltanet(
            use_fused=True,
            dim=256,
            key_head_dim=128,
            value_head_dim=128,
            num_key_heads=1,
            num_value_heads=2,
            conv_kernel_size=4,
            device=device,
            dtype=dtype,
        )

        # Positions reset at every document boundary, so the packed cu_seqlens
        # is [0, 5, 12, 20, 24].
        positions = torch.tensor(
            [
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                0,
                1,
                2,
                3,
            ],
            dtype=torch.int32,
            device=device,
        )
        x_TD = torch.randn(
            positions.shape[0],
            256,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )

        attention_metadata = create_varlen_metadata_for_document(positions)
        actual = model(
            x_TD,
            LinearAttentionMetadata(
                varlen=attention_metadata,
                num_conv_history_tokens=model.conv_q.weight.shape[-1] - 1,
            ),
        )

        # Reference: run each document on its own and stitch the outputs back.
        # Matching proves packed execution resets state at document boundaries.
        expected = torch.empty_like(actual)
        doc_starts = (positions == 0).nonzero(as_tuple=True)[0].tolist()
        ends = doc_starts[1:] + [positions.shape[0]]
        for start, end in zip(doc_starts, ends, strict=False):
            expected[start:end] = model(x_TD[start:end])

        max_diff = (actual.float() - expected.float()).abs().max().item()
        self.assertTrue(
            torch.allclose(actual, expected, rtol=rtol, atol=atol),
            msg=(
                "varlen output diverged from per-document forwards "
                f"(max abs diff {max_diff:.3e}, atol {atol}, rtol {rtol}). "
                "Cross-document state bleed produces diffs on the order of the "
                "output magnitude, far larger than bf16 kernel noise."
            ),
        )

        actual.float().square().mean().backward()
        self.assertIsNotNone(x_TD.grad)
        self.assertTrue(torch.isfinite(x_TD.grad).all())
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_deterministic_backward_bypasses_normalization_autotuner(self):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is unavailable")

        from attn_gym._backends.triton import tune as triton_tune

        torch.manual_seed(42)
        kernel = GDNKernel.Config().build()
        cu_seqlens = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
        was_deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for batch_invariant in (False, True):
                with self.subTest(batch_invariant=batch_invariant):
                    q_LHK = torch.randn(
                        128,
                        1,
                        128,
                        device="cuda",
                        dtype=torch.bfloat16,
                        requires_grad=True,
                    )
                    k_LHK = torch.randn_like(q_LHK, requires_grad=True)
                    v_LHV = torch.randn_like(q_LHK, requires_grad=True)
                    decay_LH = torch.full(
                        (128, 1), -0.1, device="cuda", requires_grad=True
                    )
                    update_gate_LH = torch.full(
                        (128, 1),
                        0.5,
                        device="cuda",
                        dtype=torch.bfloat16,
                        requires_grad=True,
                    )
                    with (
                        mock.patch(
                            "torchtitan.models.common.attention.gdn."
                            "is_in_batch_invariant_mode",
                            return_value=batch_invariant,
                        ),
                        # Deterministic mode pins every tuned Attention Gym kernel. A
                        # tuned Triton launch calls run_tunable before any winner-cache
                        # lookup, so a warm cache cannot hide one.
                        mock.patch.object(
                            triton_tune,
                            "run_tunable",
                            side_effect=RuntimeError("An autotuner ran"),
                        ) as autotuner,
                    ):
                        output_LHV = kernel(
                            q_LHK,
                            k_LHK,
                            v_LHV,
                            decay_LH,
                            update_gate_LH,
                            cu_seqlens=cu_seqlens,
                        )
                        loss = output_LHV.float().square().mean()
                        loss.backward()
                        autotuner.assert_not_called()
                        for input_tensor in (
                            q_LHK,
                            k_LHK,
                            v_LHV,
                            decay_LH,
                            update_gate_LH,
                        ):
                            self.assertIsNotNone(input_tensor.grad)
                            self.assertTrue(torch.isfinite(input_tensor.grad).all())
                            self.assertGreater(input_tensor.grad.abs().max().item(), 0)
        finally:
            torch.use_deterministic_algorithms(was_deterministic)

    def test_fused_varlen_matches_independent_document_forwards(self):
        # BF16 tolerance absorbs differing packed and per-document chunk boundaries.
        self._assert_fused_varlen_matches_per_document(atol=2e-2, rtol=2e-2)

    def test_batch_invariant_recurrent_matches_paged_attention_gym(self):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is unavailable")

        from torchtitan.models.common.attention.gdn import (
            _batch_invariant_recurrent_gdn_fwd,
        )

        torch.manual_seed(42)
        num_tokens, num_key_heads, num_value_heads, key_dim, value_dim = (
            12,
            1,
            2,
            128,
            128,
        )
        q = torch.randn(
            1,
            num_tokens,
            num_key_heads,
            key_dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        k = torch.randn_like(q)
        v = torch.randn(
            1,
            num_tokens,
            num_value_heads,
            value_dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        decay = -torch.rand(
            1,
            num_tokens,
            num_value_heads,
            device="cuda",
            dtype=torch.float32,
        )
        update_gate = torch.rand(
            1,
            num_tokens,
            num_value_heads,
            device="cuda",
            dtype=torch.float32,
        )
        for tensor in (q, k, v, decay, update_gate):
            tensor.requires_grad_()
        cu_seqlens = torch.tensor([0, 5, 12], device="cuda", dtype=torch.int32)

        actual = torch.compile(_batch_invariant_recurrent_gdn_fwd, fullgraph=True)(
            q,
            k,
            v,
            decay,
            update_gate,
            cu_seqlens,
        )

        normalized_q = l2norm(q, cu_seqlens=cu_seqlens)
        normalized_k = l2norm(k, cu_seqlens=cu_seqlens)
        state_cache = torch.randn(
            5,
            num_value_heads,
            value_dim,
            key_dim,
            device="cuda",
            dtype=torch.float32,
        )
        prefix_end = 2
        prefix_cu_seqlens = torch.tensor(
            [0, prefix_end], device="cuda", dtype=torch.int32
        )
        with torch.no_grad():
            prefix_output, _ = recurrent_gdn(
                normalized_q[:, :prefix_end],
                normalized_k[:, :prefix_end],
                v[:, :prefix_end],
                decay[:, :prefix_end],
                update_gate[:, :prefix_end],
                state_cache,
                cu_seqlens=prefix_cu_seqlens,
                scale=key_dim**-0.5,
                state_indices=torch.tensor([3], device="cuda", dtype=torch.int32),
                has_initial_state=torch.tensor([False], device="cuda"),
                kernel_options={"batch_invariant": True, "autotune": False},
            )

        state_indices = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
        has_initial_state = torch.tensor([True, False], device="cuda")
        remaining_cu_seqlens = torch.tensor(
            [0, 5 - prefix_end, num_tokens - prefix_end],
            device="cuda",
            dtype=torch.int32,
        )
        with torch.no_grad():
            remaining_output, _ = recurrent_gdn(
                normalized_q[:, prefix_end:],
                normalized_k[:, prefix_end:],
                v[:, prefix_end:],
                decay[:, prefix_end:],
                update_gate[:, prefix_end:],
                state_cache,
                cu_seqlens=remaining_cu_seqlens,
                scale=key_dim**-0.5,
                state_indices=state_indices,
                has_initial_state=has_initial_state,
                kernel_options={"batch_invariant": True, "autotune": False},
            )
        expected = torch.cat(
            (prefix_output, remaining_output),
            dim=1,
        )

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        actual.float().square().mean().backward()
        self.assertIsNotNone(decay.grad)
        self.assertTrue(torch.isfinite(decay.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_shared_prefix_parity_gdn_and_varlen_attention(self) -> None:
        from torchtitan.models.common.attention.attention import VarlenInnerAttention
        from torchtitan.models.common.attention.gdn import GDNKernel, InnerGDN

        torch.manual_seed(0)
        device = torch.device("cuda")
        dtype = torch.bfloat16
        P, C = 12, 6
        pos_unshared = torch.cat([torch.arange(P + C), torch.arange(P + C)]).to(device)
        pos_shared = torch.cat([torch.arange(P + C), torch.arange(P, P + C)]).to(device)

        # 1. VarlenInnerAttention forward + backward parity
        attn = VarlenInnerAttention.Config().build().to(device=device)
        H, D = 4, 64
        q_p = torch.randn(P, H, D, device=device, dtype=dtype)
        q_a = torch.randn(C, H, D, device=device, dtype=dtype)
        q_b = torch.randn(C, H, D, device=device, dtype=dtype)
        k_p, k_a, k_b = [torch.randn_like(x) for x in (q_p, q_a, q_b)]
        v_p, v_a, v_b = [torch.randn_like(x) for x in (q_p, q_a, q_b)]

        q_u = torch.cat([q_p, q_a, q_p, q_b], dim=0).detach().requires_grad_(True)
        k_u = torch.cat([k_p, k_a, k_p, k_b], dim=0).detach().requires_grad_(True)
        v_u = torch.cat([v_p, v_a, v_p, v_b], dim=0).detach().requires_grad_(True)
        q_s = torch.cat([q_p, q_a, q_b], dim=0).detach().requires_grad_(True)
        k_s = torch.cat([k_p, k_a, k_b], dim=0).detach().requires_grad_(True)
        v_s = torch.cat([v_p, v_a, v_b], dim=0).detach().requires_grad_(True)

        meta_u = VarlenInnerAttention.Config().build_attention_metadata(pos_unshared)
        meta_s = VarlenInnerAttention.Config().build_shared_prefix_attention_metadata(
            pos_shared
        )
        self.assertIsNone(meta_u.kv_indices)
        self.assertIsNotNone(meta_s.kv_indices)

        out_u = attn(q_u, k_u, v_u, attention_metadata=meta_u)
        out_s = attn(q_s, k_s, v_s, attention_metadata=meta_s)
        torch.testing.assert_close(
            out_s,
            torch.cat([out_u[: P + C], out_u[2 * P + C :]], dim=0),
            atol=1e-2,
            rtol=1e-2,
        )
        g_out = torch.randn_like(out_s)
        g_s = torch.zeros_like(out_s)
        g_s[P:] = g_out[P:]
        g_u = torch.zeros_like(out_u)
        g_u[P : P + C] = g_out[P : P + C]
        g_u[2 * P + C :] = g_out[P + C :]
        out_u.backward(g_u)
        out_s.backward(g_s)
        torch.testing.assert_close(
            k_s.grad[:P],
            k_u.grad[:P] + k_u.grad[P + C : 2 * P + C],
            atol=2e-2,
            rtol=2e-2,
        )
        torch.testing.assert_close(
            q_s.grad[P + C :], q_u.grad[2 * P + C :], atol=1e-2, rtol=1e-2
        )

        # 2. InnerGDN forward + backward parity (conv + recurrent state handoff)
        gdn_cfg = InnerGDN.Config(conv_kernel_size=4, kernel=GDNKernel.Config())
        gdn = gdn_cfg.build().to(device=device, dtype=dtype)
        K, V, H_k, H_v = 64, 64, 4, 8
        C_q, C_k, C_v = H_k * K, H_k * K, H_v * V
        C_qkv = C_q + C_k + C_v
        x_p = torch.randn(P, C_qkv, device=device, dtype=dtype)
        x_a = torch.randn(C, C_qkv, device=device, dtype=dtype)
        x_b = torch.randn(C, C_qkv, device=device, dtype=dtype)
        a_p = torch.randn(P, H_v, device=device, dtype=dtype)
        a_a = torch.randn(C, H_v, device=device, dtype=dtype)
        a_b = torch.randn(C, H_v, device=device, dtype=dtype)
        b_p = torch.randn(P, H_v, device=device, dtype=dtype)
        b_a = torch.randn(C, H_v, device=device, dtype=dtype)
        b_b = torch.randn(C, H_v, device=device, dtype=dtype)
        conv_q_w = torch.randn(C_q, 1, 4, device=device, dtype=dtype) * 0.1
        conv_k_w = torch.randn(C_k, 1, 4, device=device, dtype=dtype) * 0.1
        conv_v_w = torch.randn(C_v, 1, 4, device=device, dtype=dtype) * 0.1
        A_log = torch.zeros(H_v, device=device, dtype=torch.float32)
        dt_bias = torch.zeros(H_v, device=device, dtype=dtype)

        xu = torch.cat([x_p, x_a, x_p, x_b], dim=0).detach().requires_grad_(True)
        xs = torch.cat([x_p, x_a, x_b], dim=0).detach().requires_grad_(True)
        au = torch.cat([a_p, a_a, a_p, a_b], dim=0)
        as_ = torch.cat([a_p, a_a, a_b], dim=0)
        b_unshared = torch.cat([b_p, b_a, b_p, b_b], dim=0)
        bs = torch.cat([b_p, b_a, b_b], dim=0)

        meta_gu = gdn_cfg.build_attention_metadata(pos_unshared)
        meta_gs = gdn_cfg.build_shared_prefix_attention_metadata(pos_shared)
        self.assertIsNone(meta_gu.shared_prefix)
        self.assertIsNotNone(meta_gs.shared_prefix)

        yo_u = gdn(
            xu,
            au,
            b_unshared,
            conv_q_w,
            conv_k_w,
            conv_v_w,
            A_log,
            dt_bias,
            key_head_dim=K,
            value_head_dim=V,
            attention_metadata=meta_gu,
        )
        yo_s = gdn(
            xs,
            as_,
            bs,
            conv_q_w,
            conv_k_w,
            conv_v_w,
            A_log,
            dt_bias,
            key_head_dim=K,
            value_head_dim=V,
            attention_metadata=meta_gs,
        )
        torch.testing.assert_close(
            yo_s,
            torch.cat([yo_u[: P + C], yo_u[2 * P + C :]], dim=0),
            atol=1e-2,
            rtol=1e-2,
        )
        go = torch.randn_like(yo_s)
        go_s = torch.zeros_like(yo_s)
        go_s[P:] = go[P:]
        go_u = torch.zeros_like(yo_u)
        go_u[P : P + C] = go[P : P + C]
        go_u[2 * P + C :] = go[P + C :]
        yo_s.backward(go_s)
        yo_u.backward(go_u)
        torch.testing.assert_close(
            xs.grad[:P],
            xu.grad[:P] + xu.grad[P + C : 2 * P + C],
            atol=3e-2,
            rtol=3e-2,
        )
        torch.testing.assert_close(
            xs.grad[P + C :], xu.grad[2 * P + C :], atol=2e-2, rtol=2e-2
        )


if __name__ == "__main__":
    unittest.main()
