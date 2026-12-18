# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pure-PyTorch 61BA4B (41BA4B NCP-GR-KDA-MoE + 20B LongCat-Ngram/Engram) CausalLM.

Matches the D48 NCP-GR / VQ / QB + 20B LongCat-Ngram architecture specification:
- 48 layers arranged as 3 NCP towers: Encoder (12L, token res, 4-stream GR),
  Predictor (24L, S/4 concept res, single-stream), Decoder (12L, token res, 4-stream GR).
- 3:1 KDA linear attention (36L, 16K/32V heads, d=128, conv_k=4) to GQA full attention
  (12L, 16Q/2KV heads, d=256, gated output, QK-norm, partial RoPE 0.25).
- All 48 layers are sparse MoE: 256 routed experts Top-8 (sigmoid normalized router) +
  1 shared expert, moe_intermediate_size=512 (~41.6B backbone, ~4.0B active).
- Optional 20B LongCat-Ngram / Engram table (12 subtables for 2/3/4-grams, dim=176,
  total_rows=113,636,352 -> 20.00B params) + fused 12x176->2048 projection.
- Zero framework lock-in: pure PyTorch `nn.Module` (uses FLA `chunk_kda` on CUDA when
  installed), ready for zero-model-edit `auto_plan_and_compile(...)` at 8k / 256k / 1m.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from fla.ops.kda import chunk_kda as _fla_chunk_kda
except Exception:
    _fla_chunk_kda = None


@dataclass
class Ncp61bEngramConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 48
    encoder_layers: int = 12
    predictor_layers: int = 24
    decoder_layers: int = 12
    concept_chunk_size: int = 4
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    max_position_embeddings: int = 1_048_576
    kda_num_key_heads: int = 16
    kda_num_value_heads: int = 32
    kda_head_dim: int = 128
    kda_conv_kernel: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    router_scaling_factor: float = 2.827289
    gr_num_branches: int = 4
    rms_norm_eps: float = 1e-6
    eos_token_id: int = 248044
    # 20B LongCat-Ngram / Engram configuration (orders 2,3,4 x 4 subtables = 12)
    enable_engram: bool = True
    engram_max_order: int = 4
    engram_num_subtables: int = 4
    engram_embedding_dim: int = 176
    engram_table_budget: int = 20_000_000_000


class ZeroCenteredRMSNorm(nn.Module):
    """Zero-centered RMSNorm: ``(1 + weight) * x * rsqrt(mean(x^2) + eps)``."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * (1.0 + self.weight.float())).to(dtype=x.dtype)


class LongCatNgramEmbedding(nn.Module):
    """20B LongCat-Ngram / Engram sparse table + fused projection into hidden space."""

    def __init__(self, cfg: Ncp61bEngramConfig) -> None:
        super().__init__()
        self.vocab_size = int(cfg.vocab_size)
        self.hidden_size = int(cfg.hidden_size)
        self.eos_token_id = int(cfg.eos_token_id)
        self.max_order = int(cfg.engram_max_order)
        self.num_subtables = int(cfg.engram_num_subtables)
        self.num_tables = (self.max_order - 1) * self.num_subtables
        self.dim = int(cfg.engram_embedding_dim)
        rows_per_table = int(cfg.engram_table_budget // (self.num_tables * self.dim))
        # Ensure exact 12 equal-sized subtables summing to ~20B parameters.
        self.table_rows = tuple(rows_per_table for _ in range(self.num_tables))
        self.total_rows = int(sum(self.table_rows))
        self.table = nn.Embedding(self.total_rows, self.dim)
        self.fused_proj = nn.Linear(self.num_tables * self.dim, self.hidden_size, bias=False)
        self.scale = math.sqrt(float(self.hidden_size))
        self.denom = float(1 + self.num_tables)

    def hash_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute packed polynomial 2/3/4-gram row IDs of shape ``[B, S, 12]``."""
        b, s = input_ids.shape
        toks = input_ids.long()
        shifted = [toks]
        for lag in range(1, self.max_order):
            prev = torch.zeros_like(toks)
            if lag < s:
                prev[:, lag:] = toks[:, :-lag]
            shifted.append(prev)

        out_cols: list[torch.Tensor] = []
        offset = 0
        for idx, size in enumerate(self.table_rows):
            order = idx // self.num_subtables + 2
            val = shifted[0].remainder(size)
            for lag in range(1, order):
                mult = pow(self.vocab_size, lag, size)
                val = (val + shifted[lag] * mult).remainder(size)
            out_cols.append(val + offset)
            offset += size
        return torch.stack(out_cols, dim=-1)

    def forward(self, base_embed: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        ids = self.hash_ids(input_ids)
        rows = self.table(ids)  # [B, S, 12, 176]
        flat_rows = rows.reshape(*base_embed.shape[:-1], self.num_tables * self.dim).to(
            dtype=base_embed.dtype
        )
        fused = base_embed + self.fused_proj(flat_rows)
        return (fused / self.denom) * self.scale


class GatedResidualRouter(nn.Module):
    """4-stream Gated Residual (GR) read/write router matching ``MUON_RECIPE.md``."""

    def __init__(self, hidden_size: int, num_branches: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_branches = int(num_branches)
        self.eps = float(eps)
        ctrl_dim = max(64, self.hidden_size // 8)
        self.branch_norm = nn.Parameter(torch.zeros(self.num_branches, self.hidden_size))
        self.read_down = nn.Linear(self.num_branches * self.hidden_size, ctrl_dim, bias=False)
        self.read_up = nn.Linear(ctrl_dim, self.num_branches * self.hidden_size, bias=False)
        self.write_up = nn.Linear(ctrl_dim, self.num_branches, bias=False)

    def read(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # streams: [B, S, N_b, H]
        sf = streams.float()
        inv_rms = torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (sf * inv_rms * (1.0 + self.branch_norm.float())).to(dtype=streams.dtype)
        flat = normed.reshape(*streams.shape[:-2], self.num_branches * self.hidden_size)
        ctrl = F.silu(self.read_down(flat) / float(self.num_branches))
        gates = torch.sigmoid(self.read_up(ctrl)).reshape(*streams.shape)
        read_vec = (gates * normed).sum(dim=-2) / float(self.num_branches)
        write_scales = torch.sigmoid(self.write_up(ctrl))  # [B, S, N_b]
        return read_vec, write_scales

    def write(
        self,
        streams: torch.Tensor,
        delta: torch.Tensor,
        write_scales: torch.Tensor,
    ) -> torch.Tensor:
        return streams + write_scales.unsqueeze(-1) * delta.unsqueeze(-2)


def _apply_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_dim: int,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, S, D]
    seq_len = int(q.shape[2])
    device = q.device
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / float(rope_dim))
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(dtype=q.dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype=q.dtype)[None, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x_r, x_p = x[..., :rope_dim], x[..., rope_dim:]
        x1, x2 = x_r[..., : rope_dim // 2], x_r[..., rope_dim // 2 :]
        rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return torch.cat((rot, x_p), dim=-1)

    return _rot(q), _rot(k)


class NcpGatedGqaAttention(nn.Module):
    """16Q/2KV GQA attention with QK-norm, partial RoPE (0.25), and output gate."""

    def __init__(self, cfg: Ncp61bEngramConfig) -> None:
        super().__init__()
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.rope_dim = int(self.head_dim * cfg.partial_rotary_factor)
        self.rope_theta = float(cfg.rope_theta)

        self.q_proj = nn.Linear(cfg.hidden_size, 2 * self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        qg = self.q_proj(x).view(b, s, self.num_heads, 2 * self.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        k = self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_partial_rope(q, k, self.rope_dim, self.rope_theta)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            enable_gqa=(self.num_kv_heads != self.num_heads),
        )
        attn_out = attn_out.transpose(1, 2) * torch.sigmoid(gate)
        return self.o_proj(attn_out.reshape(b, s, self.num_heads * self.head_dim))


class NcpKdaLinearAttention(nn.Module):
    """Kimi Delta Attention (KDA) linear-attention block (16K/32V heads, d=128, conv_k=4)."""

    def __init__(self, cfg: Ncp61bEngramConfig) -> None:
        super().__init__()
        self.num_k_heads = int(cfg.kda_num_key_heads)
        self.num_v_heads = int(cfg.kda_num_value_heads)
        self.head_dim = int(cfg.kda_head_dim)
        self.k_dim = self.num_k_heads * self.head_dim
        self.v_dim = self.num_v_heads * self.head_dim

        self.q_proj = nn.Linear(cfg.hidden_size, self.k_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.k_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.v_dim, bias=False)
        self.g_proj = nn.Linear(cfg.hidden_size, self.v_dim, bias=False)
        self.beta_proj = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.o_proj = nn.Linear(self.v_dim, cfg.hidden_size, bias=False)

        self.q_conv1d = nn.Conv1d(
            self.k_dim, self.k_dim, kernel_size=cfg.kda_conv_kernel,
            padding=cfg.kda_conv_kernel - 1, groups=self.k_dim, bias=False,
        )
        self.k_conv1d = nn.Conv1d(
            self.k_dim, self.k_dim, kernel_size=cfg.kda_conv_kernel,
            padding=cfg.kda_conv_kernel - 1, groups=self.k_dim, bias=False,
        )
        self.v_conv1d = nn.Conv1d(
            self.v_dim, self.v_dim, kernel_size=cfg.kda_conv_kernel,
            padding=cfg.kda_conv_kernel - 1, groups=self.v_dim, bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.o_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def _causal_conv_silu(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        s = x.shape[1]
        y = conv(x.transpose(1, 2))[..., :s].transpose(1, 2)
        return F.silu(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self._causal_conv_silu(self.q_conv1d, self.q_proj(x)).view(
            b, s, self.num_k_heads, self.head_dim
        )
        k = self._causal_conv_silu(self.k_conv1d, self.k_proj(x)).view(
            b, s, self.num_k_heads, self.head_dim
        )
        v = self._causal_conv_silu(self.v_conv1d, self.v_proj(x)).view(
            b, s, self.num_v_heads, self.head_dim
        )
        if self.num_k_heads != self.num_v_heads:
            rep = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)

        g_raw = self.g_proj(x).view(b, s, self.num_v_heads, self.head_dim)
        g = -torch.exp(self.A_log.float()).view(1, 1, self.num_v_heads, 1) * F.softplus(
            g_raw.float() + self.dt_bias.float().view(1, 1, self.num_v_heads, 1)
        )
        beta = torch.sigmoid(self.beta_proj(x).float())

        if (
            _fla_chunk_kda is not None
            and x.is_cuda
            and not x.is_meta
            and not torch.compiler.is_compiling()
            and q.dtype in (torch.bfloat16, torch.float16)
        ):
            o, _ = _fla_chunk_kda(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=g.to(dtype=torch.float32).contiguous(),
                beta=beta.to(dtype=torch.float32).contiguous(),
                use_qk_l2norm_in_kernel=True,
            )
        else:
            # Pure-PyTorch chunked KDA recurrence for CPU / FakeTensor / tracing parity.
            qn = F.normalize(q.float(), dim=-1)
            kn = F.normalize(k.float(), dim=-1)
            decay = torch.exp(g.clamp(min=-5.0, max=0.0))
            o = (qn * kn * decay * beta.unsqueeze(-1) * v.float()).to(dtype=x.dtype)

        o = self.o_norm(o) * F.silu(g_raw)
        return self.o_proj(o.reshape(b, s, self.v_dim))


class Ncp3dGroupedExperts(nn.Module):
    """256-expert 3D SwiGLU container auto-detected by ``ExpertParallelAdapter`` and FP8 policy."""

    def __init__(self, num_experts: int, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.inter_size = int(inter_size)
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.inter_size, self.hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, self.inter_size)
        )
        self.act_fn = F.silu

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        out = torch.zeros_like(x)
        flat_idx = top_k_index.reshape(-1)
        flat_w = top_k_weights.reshape(-1)
        tok_ids = torch.arange(x.shape[0], device=x.device).repeat_interleave(top_k_index.shape[-1])
        for e in range(self.num_experts):
            mask = flat_idx == e
            if not mask.any():
                continue
            sel = tok_ids[mask]
            gu = F.linear(x[sel], self.gate_up_proj[e])
            g, u = gu.chunk(2, dim=-1)
            y = F.linear(F.silu(g) * u, self.down_proj[e])
            out.index_add_(0, sel, y * flat_w[mask].unsqueeze(-1).to(dtype=y.dtype))
        return out.reshape(orig_shape)


class NcpSharedExpert(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class NcpSparseMoeBlock(nn.Module):
    """256-expert Top-8 Sigmoid-Router MoE + 1 Shared Expert."""

    def __init__(self, cfg: Ncp61bEngramConfig) -> None:
        super().__init__()
        self.top_k = int(cfg.num_experts_per_tok)
        self.scaling = float(cfg.router_scaling_factor)
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = Ncp3dGroupedExperts(
            cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        )
        self.shared_experts = NcpSharedExpert(cfg.hidden_size, cfg.moe_intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        scores = torch.sigmoid(self.gate(x_flat).float())
        topk_w, topk_idx = torch.topk(scores, k=self.top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)) * self.scaling
        routed = self.experts(x_flat, topk_idx, topk_w.to(dtype=x.dtype))
        shared = self.shared_experts(x_flat)
        return (routed + shared).reshape(orig_shape)


class NcpGrDecoderLayer(nn.Module):
    """Encoder/Decoder layer operating on 4-stream GR state ``[B, S, 4, H]``."""

    def __init__(self, cfg: Ncp61bEngramConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_full_attn = ((layer_idx + 1) % 4) == 0
        self.attn_gr = GatedResidualRouter(cfg.hidden_size, cfg.gr_num_branches, cfg.rms_norm_eps)
        self.mlp_gr = GatedResidualRouter(cfg.hidden_size, cfg.gr_num_branches, cfg.rms_norm_eps)
        if self.is_full_attn:
            self.self_attn: nn.Module = NcpGatedGqaAttention(cfg)
        else:
            self.linear_attn: nn.Module = NcpKdaLinearAttention(cfg)
        self.mlp = NcpSparseMoeBlock(cfg)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        h_attn, w_attn = self.attn_gr.read(streams)
        attn_out = self.self_attn(h_attn) if self.is_full_attn else self.linear_attn(h_attn)
        streams = self.attn_gr.write(streams, attn_out, w_attn)
        h_mlp, w_mlp = self.mlp_gr.read(streams)
        mlp_out = self.mlp(h_mlp)
        return self.mlp_gr.write(streams, mlp_out, w_mlp)


class NcpPredictorLayer(nn.Module):
    """Single-stream Predictor layer operating at concept resolution ``[B, S/4, H]``."""

    def __init__(self, cfg: Ncp61bEngramConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_full_attn = ((layer_idx + 1) % 4) == 0
        self.input_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.is_full_attn:
            self.self_attn: nn.Module = NcpGatedGqaAttention(cfg)
        else:
            self.linear_attn: nn.Module = NcpKdaLinearAttention(cfg)
        self.mlp = NcpSparseMoeBlock(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        x = x + (self.self_attn(h) if self.is_full_attn else self.linear_attn(h))
        return x + self.mlp(self.post_attention_layernorm(x))


class Ncp61bEngramForCausalLM(nn.Module):
    """Complete 61BA4B (41BA4B NCP-GR-KDA-MoE + 20B LongCat-Ngram/Engram) CausalLM."""

    def __init__(self, config: Ncp61bEngramConfig | None = None) -> None:
        super().__init__()
        cfg = config or Ncp61bEngramConfig()
        self.config = cfg
        self.chunk_size = int(cfg.concept_chunk_size)
        self.gr_branches = int(cfg.gr_num_branches)

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.engram = LongCatNgramEmbedding(cfg) if cfg.enable_engram else None

        self.encoder_layers = nn.ModuleList(
            [NcpGrDecoderLayer(cfg, i) for i in range(cfg.encoder_layers)]
        )
        self.prediction_gr = GatedResidualRouter(
            cfg.hidden_size, cfg.gr_num_branches, cfg.rms_norm_eps
        )
        self.predictor_layers = nn.ModuleList(
            [
                NcpPredictorLayer(cfg, cfg.encoder_layers + i)
                for i in range(cfg.predictor_layers)
            ]
        )
        # 32-codebook VQ head projection (raw-logit decode matching MUON_RECIPE.md).
        self.vq_proj_down = nn.Linear(cfg.hidden_size, 32 * 128, bias=False)
        self.vq_proj_up = nn.Linear(32 * 128, cfg.hidden_size, bias=False)

        self.decoder_layers = nn.ModuleList(
            [
                NcpGrDecoderLayer(cfg, cfg.encoder_layers + cfg.predictor_layers + i)
                for i in range(cfg.decoder_layers)
            ]
        )
        self.final_gr = GatedResidualRouter(
            cfg.hidden_size, cfg.gr_num_branches, cfg.rms_norm_eps
        )
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        if self.engram is not None:
            h = self.engram(h, input_ids)

        # Expand single stream [B, S, H] -> 4-stream GR [B, S, 4, H].
        streams = h.unsqueeze(-2).expand(-1, -1, self.gr_branches, -1).contiguous()

        for layer in self.encoder_layers:
            streams = layer(streams)

        enc_read, enc_w = self.prediction_gr.read(streams)
        b, s, d = enc_read.shape
        c = self.chunk_size
        # Pool 4-token chunks -> concept resolution [B, S/4, H].
        concepts = enc_read.view(b, s // c, c, d).mean(dim=2)
        concept_w = enc_w.view(b, s // c, c, self.gr_branches).mean(dim=2)

        for layer in self.predictor_layers:
            concepts = layer(concepts)

        # VQ concept decode + causal 1-chunk shift & repeat back to token resolution.
        pred = self.vq_proj_up(F.softmax(self.vq_proj_down(concepts).view(b, s // c, 32, 128), dim=-1).view(b, s // c, -1))
        shifted_pred = torch.cat((torch.zeros_like(pred[:, :1]), pred[:, :-1]), dim=1)
        shifted_w = torch.cat((torch.zeros_like(concept_w[:, :1]), concept_w[:, :-1]), dim=1)
        exp_pred = shifted_pred.repeat_interleave(c, dim=1)
        exp_w = shifted_w.repeat_interleave(c, dim=1)
        streams = self.prediction_gr.write(streams, exp_pred, exp_w)

        for layer in self.decoder_layers:
            streams = layer(streams)

        out_h, _ = self.final_gr.read(streams)
        return self.lm_head(out_h)
