# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Looped depth for any dense decoder that keeps `Decoder`'s layer loop: run a middle block of frozen layers several times.

    tokens -> prelude: layers [0, core_start)                          -> anchor
           -> core pass 0: layers [core_start, core_end), LoRA off     -> previous pass
           -> core pass p = 1 .. num_passes-1: WorkspaceEntry(anchor, previous pass),
              then each core layer after its CrossPassMixer, LoRA on   -> previous pass
           -> coda: layers [core_end, n_layers) -> norm -> lm_head

The base model is frozen. The trained parts are the entry, the mixers and LoRA on core and coda
projections (`LoopedLoRATransform`). The gates and LoRA B start at zero, so an untrained adapter
returns the base model's output at any pass count.

`get_looped_decoder(parent_cls)` makes the looped class of a decoder, as `get_lora_linear(parent_cls)`
makes the LoRA class of a projection. `looped_config_from(base, ...)` builds its config from the
base model's config.

The math and parameter names follow the Looped Qwen3.8-27B release
(https://github.com/jasontitus/loopedqwen, `looped_qwen38.py`), so `export.py` can hand a trained
Qwen3.8 adapter to the release's vLLM plugin.
"""

# Shape suffixes: T = tokens (packed), D = model dim, E = 2 * D (two inputs side by side),
# R = adapter rank.

from __future__ import annotations

import functools
import random
from dataclasses import dataclass, fields
from functools import partial

import spmd_types as spmd
import torch
import torch.nn as nn

from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.nn_modules import RMSNorm

from .lora import SwitchableLoRA

# The release's eps values: 1e-5 in its RMSNorms, 1e-6 in its RMS match.
_NORM_EPS = 1e-5
_RMS_MATCH_EPS = 1e-6
# The release's gate tables have 7 rows (up to 8 passes), so its checkpoint loads.
_GATE_TABLE_ROWS = 7


class _LoopedDecoderMixin:
    """Runs a decoder's layers `[core_start, core_end)` several times; see the module docstring.

    `get_looped_decoder` mixes it into a decoder class, and `looped_config_from` builds the config.

    Example:

        config = looped_config_from(build_model_config("27B", ...), core_start=24, core_end=40)
        config = LoopedLoRATransform(rank=16, alpha=32, target_modules=[...]).transform(config)
        logits = config.build()(tokens, positions, attention_metadata)   # [num_tokens, vocab]
    """

    def __init__(self, config):
        super().__init__(config)
        self.core_start = config.core_start
        self.core_end = config.core_end
        self.train_num_passes = config.train_num_passes
        self.train_num_passes_weights = config.train_num_passes_weights
        self.eval_num_passes = config.eval_num_passes
        self._num_training_forwards = 0
        self.workspace_entry = config.workspace_entry.build()
        self.cross_pass_mixers = ModuleList(
            [mixer.build() for mixer in config.cross_pass_mixers]
        )

        # The prelude runs without gradient, so a LoRA there would never train.
        for layer_id, layer in list(self.layers.items())[: self.core_start]:
            for fqn, module in layer.named_modules():
                if hasattr(module, "lora_a"):
                    raise ValueError(
                        f"Prelude layer {layer_id} projection {fqn} has a LoRA, which never trains: "
                        f"the prelude (layers 0-{self.core_start - 1}) runs without gradient"
                    )

        # Pass 0 turns these off. A plain LoRA here would train pass 0 with its adapter, while
        # the release's plugin serves pass 0 without it.
        self._core_loras: list[SwitchableLoRA] = []
        for layer in list(self.layers.values())[self.core_start : self.core_end]:
            for fqn, module in layer.named_modules():
                if isinstance(module, SwitchableLoRA):
                    self._core_loras.append(module)
                elif hasattr(module, "lora_a"):
                    raise ValueError(
                        f"Core layer projection {fqn} has a LoRA that pass 0 can't switch off; "
                        "apply LoopedLoRATransform instead of LoRATransform"
                    )

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        activation_remat: ActivationRematConfig | None,
        **kwargs,
    ):
        # TODO: support activation remat. A core block runs once per pass, so each call's
        # remat region must replay with its own pass inputs; untested, so it raises for now.
        if activation_remat is not None:
            raise ValueError(
                f"{type(self).__name__} does not support activation remat, got {activation_remat}"
            )

        # TODO: verify more than one GPU. With FSDP each core layer runs 2-3 times per forward
        # (once under no_grad); with TP the replicated entry and mixers see sharded inputs.
        if parallelism_context.world_size > 1:
            raise ValueError(
                f"{type(self).__name__} is verified on one GPU only, got world size "
                f"{parallelism_context.world_size}"
            )
        return super().parallelize(
            parallelism_context=parallelism_context,
            activation_remat=activation_remat,
            **kwargs,
        )

    def pipeline(self, **kwargs):
        # TODO: support pipeline parallel. A stage keeps only its own layers, while the forward
        # finds the prelude, core and coda by position in `self.layers`.
        raise ValueError(f"{type(self).__name__} does not support pipeline parallel")

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        with spmd.no_typecheck():
            aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )

        def run(layers: list[nn.Module], x_TD: torch.Tensor) -> torch.Tensor:
            for layer in layers:
                layer_attention_metadata = (
                    None
                    if attention_metadata is None
                    else attention_metadata.get(type(layer.attention.inner_attention))
                )
                x_TD = layer(
                    x_TD,
                    layer_attention_metadata,
                    positions,
                    padding_mask=padding_mask,
                    aux_loss_denominator=aux_loss_denominator,
                )
            return x_TD

        layers = list(self.layers.values())
        prelude = layers[: self.core_start]
        core = layers[self.core_start : self.core_end]
        coda = layers[self.core_end :]

        # The prelude and pass 0 are the base model's own computation: no gradient, no LoRA.
        with torch.no_grad():
            anchor_TD = run(prelude, h)

            for lora in self._core_loras:
                lora.lora_enabled = False
            previous_pass_TD = run(core, anchor_TD)
            for lora in self._core_loras:
                lora.lora_enabled = True

        num_passes = self._num_passes()
        for pass_number in range(1, num_passes):
            # Gate table rows: this pass among the extra passes, and the passes left after it.
            pass_rows = dict(
                pass_index=pass_number - 1,
                passes_remaining=num_passes - 1 - pass_number,
            )
            x_TD = self.workspace_entry(anchor_TD, previous_pass_TD, **pass_rows)
            for layer, mixer in zip(core, self.cross_pass_mixers):
                x_TD = run([layer], mixer(x_TD, previous_pass_TD, **pass_rows))
            previous_pass_TD = x_TD

        h = self._pre_lm_head_norm_and_gather(run(coda, previous_pass_TD))
        if self._skip_lm_head:
            return h
        return self.lm_head(h)

    def _num_passes(self) -> int:
        """Passes for this forward: a draw per training forward, `eval_num_passes` in eval mode.

        The draw is seeded by the count of training forwards, so a run is reproducible. A resumed
        run starts that count at 0 again.
        """
        if not self.training:
            return self.eval_num_passes
        rng = random.Random(self._num_training_forwards)
        self._num_training_forwards += 1
        return rng.choices(
            self.train_num_passes, weights=self.train_num_passes_weights
        )[0]


@functools.cache
def get_looped_decoder(parent_cls: type[Decoder]) -> type[Decoder]:
    """Get a cached looped version of a decoder class, named `Looped<parent>`.

    Example:

        get_looped_decoder(Qwen35Model)   # -> LoopedQwen35Model, a Qwen35Model subclass
        get_looped_decoder(Llama3Model)   # -> LoopedLlama3Model
        get_looped_decoder(KimiK3Model)   # raises: Kimi K3 runs its own layer loop
    """
    # The looped forward copies Decoder's layer loop: a decoder with its own loop or forward
    # would lose its extra steps.
    keeps_decoder_loop = (
        issubclass(parent_cls, Decoder)
        and parent_cls.forward is Decoder.forward
        and parent_cls.forward_embeddings is Decoder.forward_embeddings
    )
    if not keeps_decoder_loop:
        raise ValueError(
            f"Can't loop {parent_cls.__name__}: it must be a Decoder that keeps "
            "Decoder.forward and Decoder.forward_embeddings"
        )

    parent_config_cls = parent_cls.Config

    class LoopedDecoder(_LoopedDecoderMixin, parent_cls):  # type: ignore[misc, valid-type]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[misc, name-defined]
            core_start: int
            """First looped layer. Layers before it (the prelude) run once."""
            core_end: int
            """One past the last looped layer."""
            workspace_entry: WorkspaceEntry.Config
            cross_pass_mixers: list[CrossPassMixer.Config]
            """One per core layer."""
            train_num_passes: tuple[int, ...]
            """Pass counts for a training forward, drawn with `train_num_passes_weights`."""
            train_num_passes_weights: tuple[float, ...]
            eval_num_passes: int = 2

            def __post_init__(self) -> None:
                parent_config_cls.__post_init__(self)
                if not 0 < self.core_start < self.core_end < len(self.layers):
                    raise ValueError(
                        f"Need 0 < core_start ({self.core_start}) < core_end ({self.core_end}) "
                        f"< n_layers ({len(self.layers)})"
                    )

                # TODO: support MoE in the core. Each pass adds to the router's `tokens_per_expert_E`
                # and to the aux-loss metric, so both would count a core layer once per pass.
                for layer_id in range(self.core_start, self.core_end):
                    if any(self.layers[layer_id].traverse(MoE.Config)):
                        raise ValueError(
                            f"Core layer {layer_id} has an MoE feed-forward, which the loop doesn't "
                            "support yet: each pass would add to its expert token counts and aux-loss metric"
                        )

                num_core_layers = self.core_end - self.core_start
                if len(self.cross_pass_mixers) != num_core_layers:
                    raise ValueError(
                        f"Need one mixer per core layer: {len(self.cross_pass_mixers)} mixers for "
                        f"{num_core_layers} core layers"
                    )

                if (
                    not self.train_num_passes
                    or len(self.train_num_passes) != len(self.train_num_passes_weights)
                    or min(self.train_num_passes_weights) <= 0
                ):
                    raise ValueError(
                        f"Need one positive weight per entry of train_num_passes "
                        f"{self.train_num_passes}, got {self.train_num_passes_weights}"
                    )

                max_passes = self.workspace_entry.max_extra_passes + 1
                num_passes = (*self.train_num_passes, self.eval_num_passes)
                if not all(2 <= t <= max_passes for t in num_passes):
                    raise ValueError(
                        f"Passes {num_passes} must be in [2, {max_passes}]"
                    )

    LoopedDecoder.__name__ = f"Looped{parent_cls.__name__}"
    LoopedDecoder.__qualname__ = f"Looped{parent_cls.__qualname__}"
    return LoopedDecoder


def looped_config_from(
    base: Decoder.Config,
    *,
    core_start: int,
    core_end: int,
    rank: int = 128,
    train_num_passes: tuple[int, ...] = (2, 3),
    train_num_passes_weights: tuple[float, ...] = (0.65, 0.35),
) -> Decoder.Config:
    """Wrap a decoder config in its looped one, with the release's adapter init.

    Example:

        looped_config_from(build_model_config("27B", ...), core_start=24, core_end=40)
        # -> LoopedQwen35Model.Config: layers 24-39 run 2 (65%) or 3 (35%) times in training,
        #    one entry and 16 mixers of rank 128
    """
    dim = base.dim

    def projection(in_features: int, out_features: int, std: float) -> Linear.Config:
        return Linear.Config(
            in_features=in_features,
            out_features=out_features,
            param_init={"weight": partial(nn.init.normal_, std=std)},
            preserve_dtype_params=("weight",),
            sharding_config=replicated_state_sharding_config("weight"),
        )

    def norm() -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=dim,
            eps=_NORM_EPS,
            param_init={"weight": nn.init.ones_},
            preserve_dtype_params=("weight",),
            sharding_config=replicated_state_sharding_config("weight"),
        )

    def gates(names: tuple[str, ...]) -> dict:
        """Every gate starts at zero and stays fp32."""
        return dict(
            param_init={name: nn.init.zeros_ for name in names},
            preserve_dtype_params=names,
            sharding_config=replicated_state_sharding_config(*names),
        )

    # The release's init: A with std 1 / sqrt(in_features), B with std 1e-3, gates 0.
    workspace_entry = WorkspaceEntry.Config(
        dim=dim,
        max_extra_passes=_GATE_TABLE_ROWS,
        norm_s=norm(),
        norm_a=norm(),
        entry_a=projection(2 * dim, rank, std=(2 * dim) ** -0.5),
        entry_b=projection(rank, dim, std=1e-3),
        **gates(WorkspaceEntry.GATES),
    )
    cross_pass_mixers = [
        CrossPassMixer.Config(
            dim=dim,
            max_extra_passes=_GATE_TABLE_ROWS,
            norm=norm(),
            mix_a=projection(dim, rank, std=dim**-0.5),
            mix_b=projection(rank, dim, std=1e-3),
            **gates(CrossPassMixer.GATES),
        )
        for _ in range(core_end - core_start)
    ]
    base_fields = {f.name: getattr(base, f.name) for f in fields(base) if f.init}
    return get_looped_decoder(base._owner).Config(
        **base_fields,
        core_start=core_start,
        core_end=core_end,
        workspace_entry=workspace_entry,
        cross_pass_mixers=cross_pass_mixers,
        train_num_passes=train_num_passes,
        train_num_passes_weights=train_num_passes_weights,
    )


class WorkspaceEntry(Module):
    """Input of core pass p >= 1: the anchor, pulled toward the previous pass's output.

        state   = norm_s(previous pass)
        matched = state scaled to the anchor's per-token RMS
        delta   = entry_b(entry_a([state, norm_a(anchor)]))
        output  = anchor + tanh(g_state) * (matched - anchor) + g_mix * delta

    Each gate is its base vector + row `pass_index` of its `_pass` table + row
    `passes_remaining` of its `_rem` table. All start at zero, so `output == anchor`.
    Computes in fp32 and returns the anchor's dtype.
    """

    GATES = (
        "g_state_base",
        "g_mix_base",
        "g_state_pass",
        "g_state_rem",
        "g_mix_pass",
        "g_mix_rem",
    )

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        max_extra_passes: int
        """Rows of each gate table."""
        norm_s: RMSNorm.Config
        norm_a: RMSNorm.Config
        entry_a: Linear.Config
        """Weight [R, E]."""
        entry_b: Linear.Config
        """Weight [D, R]."""

    def __init__(self, config: Config):
        super().__init__()
        self.norm_s = config.norm_s.build()
        self.norm_a = config.norm_a.build()
        self.entry_a = config.entry_a.build()
        self.entry_b = config.entry_b.build()
        self.g_state_base = nn.Parameter(torch.empty(config.dim))
        self.g_mix_base = nn.Parameter(torch.empty(config.dim))
        self.g_state_pass = nn.Parameter(
            torch.empty(config.max_extra_passes, config.dim)
        )
        self.g_state_rem = nn.Parameter(
            torch.empty(config.max_extra_passes, config.dim)
        )
        self.g_mix_pass = nn.Parameter(torch.empty(config.max_extra_passes, config.dim))
        self.g_mix_rem = nn.Parameter(torch.empty(config.max_extra_passes, config.dim))

    def forward(
        self,
        anchor_TD: torch.Tensor,
        previous_pass_TD: torch.Tensor,
        *,
        pass_index: int,
        passes_remaining: int,
    ) -> torch.Tensor:
        anchor_fp32_TD = anchor_TD.float()
        state_TD = self.norm_s(previous_pass_TD.float())
        matched_TD = _rms_match(state_TD, anchor_fp32_TD)
        both_TE = torch.cat([state_TD, self.norm_a(anchor_fp32_TD)], dim=-1)
        delta_TD = self.entry_b(self.entry_a(both_TE))

        g_state_D = (
            self.g_state_base
            + self.g_state_pass[pass_index]
            + self.g_state_rem[passes_remaining]
        )
        g_mix_D = (
            self.g_mix_base
            + self.g_mix_pass[pass_index]
            + self.g_mix_rem[passes_remaining]
        )
        output_TD = (
            anchor_fp32_TD
            + torch.tanh(g_state_D) * (matched_TD - anchor_fp32_TD)
            + g_mix_D * delta_TD
        )
        return output_TD.to(anchor_TD.dtype)


class CrossPassMixer(Module):
    """Before a core layer in pass p >= 1: add a low-rank message from the previous pass's output.

        output = x + delta_kappa * x + gamma * mix_b(mix_a(norm(previous pass)))

    `gamma` and `delta_kappa` are per-pass sums as in `WorkspaceEntry` and start at zero, so
    `output == x`. Computes in fp32 and returns x's dtype.
    """

    GATES = (
        "gamma",
        "delta_kappa",
        "gamma_pass",
        "gamma_rem",
        "dkappa_pass",
        "dkappa_rem",
    )

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        max_extra_passes: int
        norm: RMSNorm.Config
        mix_a: Linear.Config
        """Weight [R, D]."""
        mix_b: Linear.Config
        """Weight [D, R]."""

    def __init__(self, config: Config):
        super().__init__()
        self.norm = config.norm.build()
        self.mix_a = config.mix_a.build()
        self.mix_b = config.mix_b.build()
        self.gamma = nn.Parameter(torch.empty(config.dim))
        self.delta_kappa = nn.Parameter(torch.empty(config.dim))
        self.gamma_pass = nn.Parameter(torch.empty(config.max_extra_passes, config.dim))
        self.gamma_rem = nn.Parameter(torch.empty(config.max_extra_passes, config.dim))
        self.dkappa_pass = nn.Parameter(
            torch.empty(config.max_extra_passes, config.dim)
        )
        self.dkappa_rem = nn.Parameter(torch.empty(config.max_extra_passes, config.dim))

    def forward(
        self,
        x_TD: torch.Tensor,
        previous_pass_TD: torch.Tensor,
        *,
        pass_index: int,
        passes_remaining: int,
    ) -> torch.Tensor:
        delta_TD = self.mix_b(self.mix_a(self.norm(previous_pass_TD.float())))
        gamma_D = (
            self.gamma + self.gamma_pass[pass_index] + self.gamma_rem[passes_remaining]
        )
        delta_kappa_D = (
            self.delta_kappa
            + self.dkappa_pass[pass_index]
            + self.dkappa_rem[passes_remaining]
        )
        x_fp32_TD = x_TD.float()
        return (x_fp32_TD + delta_kappa_D * x_fp32_TD + gamma_D * delta_TD).to(
            x_TD.dtype
        )


def _rms_match(source_TD: torch.Tensor, reference_TD: torch.Tensor) -> torch.Tensor:
    """Scale each token of `source_TD` to the RMS of the same token of `reference_TD`."""
    source_rms_T = torch.sqrt(source_TD.square().mean(dim=-1) + _RMS_MATCH_EPS)
    reference_rms_T = torch.sqrt(reference_TD.square().mean(dim=-1) + _RMS_MATCH_EPS)
    return source_TD * (reference_rms_T / source_rms_T).unsqueeze(-1)
