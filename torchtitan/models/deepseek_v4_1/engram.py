# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Token normalization, document-local n-gram hashing, and gated Engram reads.

T: tokens, L: Engram layers, Q: hash columns, C: HC branches, D: hidden width,
E: embedding features.
"""

from dataclasses import dataclass
from math import isqrt

import numpy as np

import torch
import torch_remat as remat

from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.row_sharded_embedding import (
    RowShardedEmbedding,
    RowShardedEmbeddingMetadata,
)

from .quantization import fp8_activation


def compressed_token_map(tokenizer) -> tuple[tuple[int, ...], int]:
    """Map tokens that normalize to the same text onto one compressed ID.

    Byte tokens keep their own ID. Port of ``build_compressed_token_map`` in
    DeepSeek's reference inference code:
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L17
    """
    from tokenizers import normalizers, Regex

    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), "\ue000"),
            normalizers.Strip(),
            normalizers.Replace("\ue000", " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    normalized_ids = {}
    lookup = []
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            key = normalizer.normalize_str(text) or text
        lookup.append(normalized_ids.setdefault(key, len(normalized_ids)))
    return tuple(lookup), len(normalized_ids)


def hash_primes(
    *, num_layers: int, max_ngram_size: int, num_heads: int, bucket_size: int
):
    """Draw the globally unique prime bucket size of each (layer, n-gram, head).

    Port of ``find_next_prime`` and ``EngramLayout.from_args`` in DeepSeek's
    reference inference code, with trial division instead of ``sympy.isprime``:
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L9
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L103
    """
    seen = set()
    layers = []
    for _ in range(num_layers):
        orders = []
        for _ in range(max_ngram_size - 1):
            current = bucket_size - 1
            heads = []
            for _ in range(num_heads):
                current += 1
                while (
                    current in seen
                    or current < 2
                    or any(
                        current % divisor == 0
                        for divisor in range(2, isqrt(current) + 1)
                    )
                ):
                    current += 1
                heads.append(current)
                seen.add(current)
            orders.append(tuple(heads))
        layers.append(tuple(orders))
    return tuple(layers)


class EngramHash(Module):
    """Stateless hashing; history never crosses a document or a masked token.

    Port of ``NgramHashState`` and ``compute_hash_multipliers`` in DeepSeek's
    reference inference code, for packed training input: look-back stops at each
    document start instead of the sequence start, and needs no decode cache.
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L129
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L64

    Full checkpoints require their tokenizer's normalized map. A metadata-only
    configuration may omit the map, but cannot hash tokens until one is supplied."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer_ids: tuple[int, ...]
        primes: tuple[tuple[tuple[int, ...], ...], ...]
        max_ngram_size: int
        compressed_vocab_size: int
        pad_id: int
        token_map: tuple[int, ...] = ()

        def __post_init__(self):
            if (
                self.token_map
                and len(set(self.token_map)) != self.compressed_vocab_size
            ):
                raise ValueError(
                    "Engram token map does not match compressed_vocab_size."
                )

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.register_buffer(
            "token_map",
            torch.empty(len(config.token_map), dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "primes",
            torch.empty(
                len(config.layer_ids),
                config.max_ngram_size - 1,
                len(config.primes[0][0]),
                dtype=torch.int64,
            ),
            persistent=False,
        )
        self.register_buffer(
            "multipliers",
            torch.empty(
                len(config.layer_ids), config.max_ngram_size, dtype=torch.int64
            ),
            persistent=False,
        )
        self.register_buffer(
            "offsets",
            torch.empty(
                len(config.layer_ids),
                (config.max_ngram_size - 1) * len(config.primes[0][0]),
                dtype=torch.int64,
            ),
            persistent=False,
        )

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None):
        config = self.config
        device = buffer_device or self.token_map.device
        self.token_map = torch.tensor(
            config.token_map, dtype=torch.int64, device=device
        )
        self.primes = torch.tensor(config.primes, dtype=torch.int64, device=device)
        # Odd per-layer multipliers bounded so that ``token * multiplier`` cannot
        # overflow int64, as in ``compute_hash_multipliers``:
        # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L64
        bound = max(1, (np.iinfo(np.int64).max // config.compressed_vocab_size) // 2)
        self.multipliers = torch.tensor(
            np.stack(
                [
                    np.random.default_rng(10007 * layer_id).integers(
                        0, bound, config.max_ngram_size, dtype=np.int64
                    )
                    * 2
                    + 1
                    for layer_id in config.layer_ids
                ]
            ),
            device=device,
        )
        sizes_LQ = self.primes.flatten(-2)
        self.offsets = sizes_LQ.cumsum(-1) - sizes_LQ

    @torch.no_grad()
    def forward(self, tokens_T, positions_T, *, token_mask_T=None):
        if not self.config.token_map:
            raise ValueError(
                "Engram hashing requires the checkpoint tokenizer. Pass "
                "tokenizer_path to the model flavor, or supply engram_hashes_TLQ to forward."
            )
        compressed_T = self.token_map[tokens_T]
        alive_T = (
            torch.ones_like(tokens_T, dtype=torch.bool)
            if token_mask_T is None
            else token_mask_T
        )
        pad = self.token_map[self.config.pad_id]
        slots_T = torch.arange(tokens_T.numel(), device=tokens_T.device)
        blocked_T = torch.zeros_like(alive_T)
        history = []
        for shift in range(self.config.max_ngram_size):
            source_T = (slots_T - shift).clamp_min(0)
            # Document positions restart at 0, so packed documents never share an
            # n-gram; the reference stops only at the sequence start:
            # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L173
            blocked_T = blocked_T | (positions_T < shift) | ~alive_T[source_T]
            history.append(torch.where(blocked_T, pad, compressed_T[source_T]))
        tokens_TN = torch.stack(history, -1)
        products_TLN = tokens_TN.unsqueeze(1) * self.multipliers
        rolling_TL = products_TLN[..., 0]
        hashes = []
        for shift in range(1, self.config.max_ngram_size):
            rolling_TL = torch.bitwise_xor(rolling_TL, products_TLN[..., shift])
            hashes.append(rolling_TL.unsqueeze(-1) % self.primes[:, shift - 1])
        return torch.cat(hashes, -1) + self.offsets


class EngramGate(Module):
    """Gate each HC branch by its context-key match and add the shared value.

    ``q_weight`` and ``k_weight`` are the gains of the residual and key RMSNorms.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hc_mult: int
        norm_eps: float

    def __init__(self, config: Config):
        super().__init__()
        self.dim, self.eps = config.dim, config.norm_eps
        self.q_weight = torch.nn.Parameter(torch.empty(config.hc_mult, config.dim))
        self.k_weight = torch.nn.Parameter(torch.empty(config.hc_mult, config.dim))

    def forward(self, x_TCD, key_TCD, value_TD, *, token_mask_T=None):
        h_TCD, key_TCD = x_TCD.float(), key_TCD.float()
        weight_CD = self.q_weight.float() * self.k_weight.float()
        rstd_TC = torch.rsqrt(h_TCD.square().mean(-1) + self.eps) * torch.rsqrt(
            key_TCD.square().mean(-1) + self.eps
        )
        dot_TC = (h_TCD * weight_CD * key_TCD).sum(-1) * rstd_TC * self.dim**-0.5
        gate_TC = torch.sigmoid(
            torch.copysign(dot_TC.abs().clamp_min(1e-6).sqrt(), dot_TC)
        )
        if token_mask_T is not None:
            gate_TC = gate_TC.masked_fill(~token_mask_T.unsqueeze(-1), 0)
        return (h_TCD + gate_TC.unsqueeze(-1) * value_TD.float().unsqueeze(-2)).to(
            x_TCD.dtype
        )


class Engram(Module):
    """Retrieve n-gram features and write a context-gated value to each HC branch."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hc_mult: int
        num_hash_rows: int
        """Rows the hashes address, as in the HF checkpoint. ``embed`` pads its
        rows so every DP degree in use divides them; padding rows are never read."""
        embed: RowShardedEmbedding.Config
        wkv: Linear.Config
        gate: EngramGate.Config

        def __post_init__(self):
            if not 0 < self.num_hash_rows <= self.embed.num_embeddings:
                raise ValueError(
                    "Engram num_hash_rows must be positive and fit in the table."
                )

    def __init__(self, config: Config):
        super().__init__()
        self.dim, self.hc_mult = config.dim, config.hc_mult
        self.embed = config.embed.build()
        self.wkv = config.wkv.build()
        self.gate = config.gate.build()

    def forward(
        self,
        x_TCD,
        hashes_TQ,
        *,
        token_mask_T=None,
        routing: RowShardedEmbeddingMetadata | None = None,
    ):
        # The residual's dtype matches FSDP's BF16 cast of an ordinary table.
        features_TQE = self.embed(hashes_TQ, routing=routing, dtype=x_TCD.dtype)
        # NOTE: V4.1 stores and trains the Engram tables in FP8 (report sections
        # 2.4.3 and 3.1.3) but does not publish how updates reach the FP8 values.
        # This port keeps an FP32 master table (outside FSDP, so never cast)
        # and rounds each looked-up row to
        # the serving format (E4M3, one power-of-two scale per 32 values) with a
        # straight-through gradient. The forward values and the gradient match
        # FP8 storage; only the update differs, and the master copy applies it
        # without the rounding an FP8-only table would add.
        features_TQE = fp8_activation(features_TQE)
        kv_TD = self.wkv(features_TQE.flatten(-2))
        remat.recompute_needs_tensor(kv_TD)
        key_TC_D, value_TD = kv_TD.split([self.hc_mult * self.dim, self.dim], -1)
        key_TCD = key_TC_D.unflatten(-1, (self.hc_mult, self.dim))
        return self.gate(x_TCD, key_TCD, value_TD, token_mask_T=token_mask_T)
