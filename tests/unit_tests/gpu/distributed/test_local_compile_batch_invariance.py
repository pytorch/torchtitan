# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import pkgutil
import unittest
from collections.abc import Callable
from dataclasses import dataclass

import torch

import torchtitan.components as components_pkg
import torchtitan.distributed as distributed_pkg
import torchtitan.models as models_pkg
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import (
    batch_invariant_targets,
    LocalCompileConfig,
)
from torchtitan.models.common.activation import ClampedSwiGLU, SiLU, SiTUGLU, SwiGLU
from torchtitan.models.common.attention.gdn import (
    _split_in_proj_no_grad,
    _split_in_proj_with_grad,
    InnerGDN,
)
from torchtitan.models.common.attention.mla import materialize_mla_kv
from torchtitan.models.common.linear.hi_mid_lo_linear import _split_into_bf16_pieces
from torchtitan.models.common.norm import GatedRMSNorm
from torchtitan.models.common.rope import ComplexRoPE, CosSinRoPE
from torchtitan.models.deepseek_v3 import build_model_config as build_dsv3_config
from torchtitan.models.muse_glimmer.model import SoftCappedLinear
from torchtitan.models.muse_spark import build_model_config as build_muse_spark_config
from torchtitan.models.muse_spark.model import (
    MuseSparkNormPreservingResidualConnection,
    MuseSparkRMSNorm,
    MuseSparkRMSNormWithInputScale,
)
from torchtitan.models.qwen3_5 import build_model_config as build_qwen35_config
from torchtitan.models.qwen3_5.model import OffsetRMSNorm, Qwen35Attention
from torchtitan.models.qwen3_5.moe import sigmoid_gate
from torchtitan.models.qwen3_8_flash_next import (
    build_model_config as build_flash_next_config,
)
from torchtitan.models.qwen3_8_flash_next.attention import _selected_block_scores
from torchtitan.models.qwen3_8_flash_next.gdn import SplitInProjGDN
from torchtitan.models.qwen3_8_flash_next.model import (
    GatedResidual,
    Qwen38FlashNextBlock,
)
from torchtitan.models.qwen3_8_flash_next.norm import (
    GroupedOffsetRMSNorm,
    InputDtypeGatedRMSNorm,
)

# Small token counts keep the full sweep fast while covering T=1 specialization,
# a non-power-of-two batch (T=17), and a multi-CTA dynamic batch (T=128).
_WARMUP_TOKENS = (48, 96)
_BIG_TOKENS = 128
_SMALL_TOKENS = (17, 1)


@dataclass(frozen=True)
class BatchInvarianceCase:
    """One registered ``batch_invariant=True`` target and its small-tensor runner."""

    region: str
    target: str
    make_call: Callable[[int, bool], Callable[[], tuple[torch.Tensor, ...]]]
    take_leaves: Callable[[], list[torch.Tensor]]
    has_backward: bool = True


def _as_tuple(
    out: torch.Tensor | tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    if isinstance(out, torch.Tensor):
        return (out,)
    return tuple(t for t in out if isinstance(t, torch.Tensor))


def _import_model_packages() -> None:
    """Import all non-RL model/component modules so every @local_compile registers."""
    for root_pkg in (models_pkg, components_pkg, distributed_pkg):
        for mod in pkgutil.walk_packages(root_pkg.__path__, root_pkg.__name__ + "."):
            if ".tests." in mod.name or ".test_" in mod.name:
                continue
            importlib.import_module(mod.name)


def assert_cases_batch_invariant(cases: list[BatchInvarianceCase]) -> None:
    """Assert bitwise batch invariance across dynamic/static T, grad/no_grad, and bwd.

    Uses one shared dynamic session and one static session per token count to avoid
    re-initializing Dynamo 4x per target while verifying all five invariants:
      1. dynamic no_grad: T_big[:T_small] == T_small for T_small in (17, 1)
      2. grad vs no_grad: dynamic grad fwd == dynamic no_grad fwd at T_big
      3. dynamic grad fwd + bwd: fwd and input grads match for T_small in (17, 1)
      4. static no_grad (CUDA graph path): T_big[:T_small] == T_small
      5. static no_grad vs dynamic no_grad: exact bitwise match
    """
    all_regions = sorted({case.region for case in cases})

    try:
        # Pass 1: Dynamic no_grad + grad across every target (one Dynamo session).
        torch._dynamo.reset()
        LocalCompileConfig(regions=all_regions).apply()
        dyn_big_ng_map: dict[tuple[str, str], tuple[torch.Tensor, ...]] = {}
        for case in cases:
            key = (case.region, case.target)
            with torch.no_grad():
                for num_tokens in _WARMUP_TOKENS:
                    case.make_call(num_tokens, False)()
                dyn_big_ng = tuple(
                    t.detach() for t in case.make_call(_BIG_TOKENS, False)()
                )
                dyn_big_ng_map[key] = dyn_big_ng
                for small_t in _SMALL_TOKENS:
                    dyn_small_ng = tuple(
                        t.detach() for t in case.make_call(small_t, False)()
                    )
                    for idx, (actual, expected) in enumerate(
                        zip(dyn_small_ng, dyn_big_ng, strict=True)
                    ):
                        torch.testing.assert_close(
                            actual,
                            expected[:small_t],
                            rtol=0,
                            atol=0,
                            msg=f"{case.target} dynamic no_grad T={small_t} out[{idx}]",
                        )

            if case.has_backward:
                for num_tokens in _WARMUP_TOKENS:
                    outs = case.make_call(num_tokens, True)()
                    case.take_leaves()
                    grad_tensors = [t for t in outs if t.requires_grad]
                    if grad_tensors:
                        sum(t.float().sum() for t in grad_tensors).backward()

                dyn_big_g = case.make_call(_BIG_TOKENS, True)()
                case.take_leaves()
                for idx, (actual, expected) in enumerate(
                    zip(dyn_big_g, dyn_big_ng, strict=True)
                ):
                    torch.testing.assert_close(
                        actual.detach(),
                        expected,
                        rtol=0,
                        atol=0,
                        msg=f"{case.target} grad vs no_grad T={_BIG_TOKENS} out[{idx}]",
                    )

                big_grad_outs = [
                    torch.randn_like(t) for t in dyn_big_g if t.requires_grad
                ]
                for small_t in _SMALL_TOKENS:
                    case.take_leaves()
                    big_call = case.make_call(_BIG_TOKENS, True)
                    big_bwd_leaves = case.take_leaves()
                    dyn_big_g_bwd = big_call()

                    small_call = case.make_call(small_t, True)
                    small_leaves = case.take_leaves()
                    dyn_small_g = small_call()
                    for idx, (actual, expected) in enumerate(
                        zip(dyn_small_g, dyn_big_g, strict=True)
                    ):
                        torch.testing.assert_close(
                            actual.detach(),
                            expected.detach()[:small_t],
                            rtol=0,
                            atol=0,
                            msg=f"{case.target} dynamic grad fwd T={small_t} out[{idx}]",
                        )

                    big_req = [t for t in dyn_big_g_bwd if t.requires_grad]
                    small_req = [t for t in dyn_small_g if t.requires_grad]
                    if big_req and big_bwd_leaves:
                        masked_grads = []
                        small_grads = []
                        for go in big_grad_outs:
                            mg = torch.zeros_like(go)
                            mg[:small_t] = go[:small_t]
                            masked_grads.append(mg)
                            small_grads.append(go[:small_t].clone())
                        grads_big = torch.autograd.grad(
                            big_req,
                            big_bwd_leaves,
                            masked_grads,
                            allow_unused=True,
                        )
                        grads_small = torch.autograd.grad(
                            small_req,
                            small_leaves,
                            small_grads,
                            allow_unused=True,
                        )
                        for idx, (gb, gs) in enumerate(
                            zip(grads_big, grads_small, strict=True)
                        ):
                            if gb is None and gs is None:
                                continue
                            expected_grad = (
                                gb[:small_t]
                                if gb.shape[0] == _BIG_TOKENS and gs.shape[0] == small_t
                                else gb
                            )
                            torch.testing.assert_close(
                                gs,
                                expected_grad,
                                rtol=0,
                                atol=0,
                                msg=(
                                    f"{case.target} dynamic grad bwd "
                                    f"T={small_t} input[{idx}]"
                                ),
                            )

        # Pass 2: Static no_grad for each token count (3 Dynamo resets total).
        static_outs: dict[int, dict[tuple[str, str], tuple[torch.Tensor, ...]]] = {}
        for num_tokens in (_BIG_TOKENS, *_SMALL_TOKENS):
            torch._dynamo.reset()
            LocalCompileConfig(regions=all_regions).apply()
            per_t: dict[tuple[str, str], tuple[torch.Tensor, ...]] = {}
            with torch.no_grad():
                for case in cases:
                    per_t[(case.region, case.target)] = tuple(
                        t.detach() for t in case.make_call(num_tokens, False)()
                    )
            static_outs[num_tokens] = per_t

        for case in cases:
            key = (case.region, case.target)
            dyn_big_ng = dyn_big_ng_map[key]
            stat_big = static_outs[_BIG_TOKENS][key]
            for small_t in _SMALL_TOKENS:
                stat_small = static_outs[small_t][key]
                for idx, (actual, expected) in enumerate(
                    zip(stat_small, stat_big, strict=True)
                ):
                    torch.testing.assert_close(
                        actual,
                        expected[:small_t],
                        rtol=0,
                        atol=0,
                        msg=f"{case.target} static no_grad T={small_t} out[{idx}]",
                    )
                for idx, (actual, expected) in enumerate(
                    zip(stat_small, dyn_big_ng, strict=True)
                ):
                    torch.testing.assert_close(
                        actual,
                        expected[:small_t],
                        rtol=0,
                        atol=0,
                        msg=f"{case.target} static vs dynamic T={small_t} out[{idx}]",
                    )
    finally:
        LocalCompileConfig(regions=[]).apply()
        torch._dynamo.reset()


def build_model_batch_invariance_cases(
    device: torch.device | None = None,
) -> list[BatchInvarianceCase]:
    """Build small-tensor cases covering every non-RL ``batch_invariant=True`` target."""
    if device is None:
        device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(0)

    max_t = _BIG_TOKENS
    x_td_64 = torch.randn(max_t, 64, device=device, dtype=dtype)
    gate_up_t2f = torch.randn(max_t, 2, 64, device=device, dtype=dtype)
    y_td_64 = torch.randn(max_t, 64, device=device, dtype=dtype)
    x_th_4_32 = torch.randn(max_t, 4, 32, device=device, dtype=dtype)
    gate_th_4_32 = torch.randn(max_t, 4, 32, device=device, dtype=dtype)
    x_fp32_64 = torch.randn(max_t, 64, device=device, dtype=torch.float32)

    # Norms and residuals (initialize weights cleanly — nn.Parameter(torch.empty) is uninitialized)
    gated_rmsnorm = (
        GatedRMSNorm.Config(dim=64, eps=1e-6, activation_fn=SiLU.Config())
        .build()
        .to(device, dtype)
    )
    in_dtype_gated_norm = (
        InputDtypeGatedRMSNorm.Config(dim=64, eps=1e-6, activation_fn=SiLU.Config())
        .build()
        .to(device, dtype)
    )
    offset_rmsnorm = OffsetRMSNorm.Config(dim=64, eps=1e-6).build().to(device, dtype)
    grouped_offset_norm = (
        GroupedOffsetRMSNorm.Config(dim=64, group_size=16, eps=1e-6)
        .build()
        .to(device, dtype)
    )
    ms_rmsnorm = (
        MuseSparkRMSNorm.Config(normalized_shape=64, eps=1e-6).build().to(device, dtype)
    )
    ms_in_scaled_norm = (
        MuseSparkRMSNormWithInputScale.Config(normalized_shape=64, eps=1e-6)
        .build()
        .to(device, dtype)
    )
    ms_residual = (
        MuseSparkNormPreservingResidualConnection.Config(dim=64, eps=1e-6)
        .build()
        .to(device, dtype)
    )
    with torch.no_grad():
        for mod in (
            gated_rmsnorm,
            in_dtype_gated_norm,
            offset_rmsnorm,
            grouped_offset_norm,
            ms_rmsnorm,
            ms_in_scaled_norm,
        ):
            torch.nn.init.normal_(mod.weight, mean=1.0, std=0.1)
        torch.nn.init.normal_(ms_residual.gate, std=0.2)

    # Activations and RoPE
    swiglu = SwiGLU.Config().build()
    clamped_swiglu = ClampedSwiGLU.Config(alpha=1.702, limit=7.0).build()
    situglu = SiTUGLU.Config().build()

    complex_rope = ComplexRoPE.Config(dim=32, max_context_length=max_t).build()
    complex_rope.init_states(buffer_device=device)
    cossin_rope = CosSinRoPE.Config(dim=32, max_context_length=max_t).build()
    cossin_rope.init_states(buffer_device=device)
    positions_t = torch.arange(max_t, device=device, dtype=torch.long)

    # GatedResidual (4 static methods; S=4 streams, D=16, C=64, R=8)
    gr_down = torch.randn(max_t, 8, device=device, dtype=dtype)
    gr_read_logits = torch.randn(max_t, 64, device=device, dtype=dtype)
    gr_x_norm = torch.randn(max_t, 64, device=device, dtype=dtype)
    gr_inject = torch.randn(max_t, 4, device=device, dtype=dtype)
    gr_update = torch.randn(max_t, 16, device=device, dtype=dtype)
    gr_residual = torch.randn(max_t, 64, device=device, dtype=dtype)
    gr_write = torch.randn(max_t, 4, device=device, dtype=dtype)

    # GDN helpers (6 split sizes: q, k, v, z, b, a)
    gdn_a = torch.randn(max_t, 4, device=device, dtype=dtype)
    gdn_b = torch.randn(max_t, 4, device=device, dtype=dtype)
    gdn_a_log = torch.randn(4, device=device, dtype=torch.float32)
    gdn_dt_bias = torch.randn(4, device=device, dtype=torch.float32)
    gdn_split_sizes = [64, 64, 64, 64, 4, 4]
    gdn_proj = torch.randn(max_t, sum(gdn_split_sizes), device=device, dtype=dtype)
    gdn_split_sizes_fn = [16, 16, 16, 16, 1, 1]
    gdn_proj_fn = torch.randn(max_t, 4 * (16 + 16 + 16), device=device, dtype=dtype)
    gdn_gates_proj = torch.randn(max_t, 4 * (16 + 1 + 1), device=device, dtype=dtype)

    # Indexer scores
    idx_q = torch.randn(max_t, 4, 32, device=device, dtype=dtype)
    idx_k = torch.randn(32, 32, device=device, dtype=dtype)
    idx_blocks = torch.stack(
        [torch.randperm(32, device=device)[:8] for _ in range(max_t)]
    )
    idx_blocks[:, -1] = -1

    # MLA KV & QK (debugmodel DeepSeek-V3 attention)
    parallelism = ParallelismConfig()
    dsv3_attn = (
        build_dsv3_config("debugmodel", parallelism=parallelism)
        .layers[0]
        .attention.build()
        .to(device)
    )
    dsv3_attn.init_states(buffer_device=device)
    n_heads = dsv3_attn.n_heads
    nope_dim = dsv3_attn.qk_nope_head_dim
    rope_dim = dsv3_attn.qk_rope_head_dim
    v_dim = dsv3_attn.v_head_dim
    mla_q = torch.randn(max_t, n_heads, nope_dim + rope_dim, device=device, dtype=dtype)
    mla_kv = torch.randn(max_t, n_heads, nope_dim + v_dim, device=device, dtype=dtype)
    mla_k_pe = torch.randn(max_t, rope_dim, device=device, dtype=dtype)

    # SoftCappedLinear (Muse Glimmer) & MuseSparkAttention / MuseSparkLMHead
    soft_capped = (
        SoftCappedLinear.Config(
            in_features=64,
            out_features=64,
            output_multiplier=0.5,
            output_soft_cap_temp=30.0,
        )
        .build()
        .to(device, dtype)
    )
    ms_cfg = build_muse_spark_config("debugmodel", parallelism=parallelism)
    ms_attn = ms_cfg.layers[0].attention.build().to(device)
    ms_attn.init_states(buffer_device=device)
    ms_attn_out = torch.randn(
        max_t, ms_attn.n_heads, ms_attn.head_dim, device=device, dtype=dtype
    )
    ms_attn_gate = torch.randn(
        max_t, ms_attn.n_heads * ms_attn.head_dim, device=device, dtype=dtype
    )
    ms_lm_head = ms_cfg.lm_head.build().to(device, dtype)
    ms_logits = torch.randn(max_t, 64, device=device, dtype=dtype)

    # Qwen3.5 full-attention partial RoPE
    q35_cfg = build_qwen35_config("debugmodel", parallelism=parallelism)
    q35_attn = next(
        layer.attention.build().to(device)
        for layer in q35_cfg.layers
        if isinstance(layer.attention, Qwen35Attention.Config)
    )
    q35_attn.init_states(buffer_device=device)
    q35_q = torch.randn(
        max_t, q35_attn.n_heads, q35_attn.head_dim, device=device, dtype=dtype
    )
    q35_k = torch.randn(
        max_t, q35_attn.n_kv_heads, q35_attn.head_dim, device=device, dtype=dtype
    )

    # Flash-Next PLE conv & NGramEmbedding hash_ids
    fn_cfg = build_flash_next_config("debugmodel", parallelism=parallelism)
    ple_cfg = next(layer.ple for layer in fn_cfg.layers if layer.ple is not None)
    ple_layer = ple_cfg.build().to(device)
    ple_layer.init_states(buffer_device=device)
    ple_dim = ple_layer.dim * ple_layer.num_streams
    ple_gated = torch.randn(max_t, ple_dim, device=device, dtype=dtype)
    ple_normed = torch.randn(max_t, ple_dim, device=device, dtype=dtype)
    ple_tokens = torch.randint(0, 1024, (max_t,), device=device, dtype=torch.long)
    doc_pos = torch.arange(max_t, device=device, dtype=torch.long) % 32

    # Initialize any nn.Parameter buffers on built model submodules cleanly.
    with torch.no_grad():
        for mod in (
            dsv3_attn,
            soft_capped,
            ms_attn,
            ms_lm_head,
            q35_attn,
            ple_layer,
        ):
            for param in mod.parameters():
                param.data = param.data.to(dtype)
                torch.nn.init.normal_(param, std=0.02)

    captured_leaves: list[torch.Tensor] = []

    def _leaf(t: torch.Tensor, grad: bool) -> torch.Tensor:
        out = t.clone()
        if grad and out.is_floating_point():
            out.requires_grad_(True)
            captured_leaves.append(out)
        return out

    def _take_leaves() -> list[torch.Tensor]:
        leaves = list(captured_leaves)
        captured_leaves.clear()
        return leaves

    def _case(
        region: str,
        target: str,
        make_call: Callable[[int, bool], Callable[[], tuple[torch.Tensor, ...]]],
        *,
        has_backward: bool = True,
    ) -> BatchInvarianceCase:
        return BatchInvarianceCase(
            region=region,
            target=target,
            make_call=make_call,
            take_leaves=_take_leaves,
            has_backward=has_backward,
        )

    return [
        _case(
            region="attn_output_gate",
            target="torchtitan.models.qwen3_5.model.Qwen35Attention._apply_output_gate",
            make_call=lambda T, g: (
                lambda o=_leaf(x_th_4_32[:T], g), gt=_leaf(
                    gate_th_4_32[:T], g
                ): _as_tuple(Qwen35Attention._apply_output_gate(o, gt))
            ),
        ),
        _case(
            region="fp32_to_bf16_split",
            target="torchtitan.models.common.linear.hi_mid_lo_linear._split_into_bf16_pieces",
            make_call=lambda T, g: (
                lambda x=_leaf(x_fp32_64[:T], g): _as_tuple(
                    _split_into_bf16_pieces(x, 3, dim=-1)
                )
            ),
        ),
        _case(
            region="fused_binary_activation",
            target="torchtitan.models.common.activation.BinaryActivationFn.__call__",
            make_call=lambda T, g: (
                lambda x=_leaf(gate_up_t2f[:T], g): (
                    swiglu(x),
                    clamped_swiglu(x),
                    situglu(x),
                )
            ),
        ),
        _case(
            region="gated_residual",
            target="torchtitan.models.qwen3_8_flash_next.model.GatedResidual.mix_activation",
            make_call=lambda T, g: (
                lambda d=_leaf(gr_down[:T], g): _as_tuple(
                    GatedResidual.mix_activation(d, 4)
                )
            ),
        ),
        _case(
            region="gated_residual",
            target="torchtitan.models.qwen3_8_flash_next.model.GatedResidual.read_streams",
            make_call=lambda T, g: (
                lambda rl=_leaf(gr_read_logits[:T], g), xn=_leaf(
                    gr_x_norm[:T], g
                ): _as_tuple(GatedResidual.read_streams(rl, xn, 4))
            ),
        ),
        _case(
            region="gated_residual",
            target="torchtitan.models.qwen3_8_flash_next.model.GatedResidual.write_gates",
            make_call=lambda T, g: (
                lambda inj=_leaf(gr_inject[:T], g): _as_tuple(
                    GatedResidual.write_gates(inj, 4)
                )
            ),
        ),
        _case(
            region="gated_residual",
            target="torchtitan.models.qwen3_8_flash_next.model.Qwen38FlashNextBlock.add_residuals",
            make_call=lambda T, g: (
                lambda u=_leaf(gr_update[:T], g), r=_leaf(gr_residual[:T], g), w=_leaf(
                    gr_write[:T], g
                ): _as_tuple(Qwen38FlashNextBlock.add_residuals(u, r, w))
            ),
        ),
        _case(
            region="gated_rmsnorm",
            target="torchtitan.models.common.norm.GatedRMSNorm.forward",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g), z=_leaf(y_td_64[:T], g): _as_tuple(
                    gated_rmsnorm(x, z)
                )
            ),
        ),
        _case(
            region="gated_rmsnorm",
            target="torchtitan.models.qwen3_8_flash_next.norm.InputDtypeGatedRMSNorm.forward",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g), z=_leaf(y_td_64[:T], g): _as_tuple(
                    in_dtype_gated_norm(x, z)
                )
            ),
        ),
        _case(
            region="gdn_gate",
            target="torchtitan.models.common.attention.gdn.InnerGDN._compute_gdn_gates",
            make_call=lambda T, g: (
                lambda a=_leaf(gdn_a[:T], g), b=_leaf(gdn_b[:T], g), al=_leaf(
                    gdn_a_log, g
                ), db=_leaf(gdn_dt_bias, g): _as_tuple(
                    InnerGDN._compute_gdn_gates(a, b, al, db)
                )
            ),
        ),
        _case(
            region="gdn_split_in_proj",
            target="torchtitan.models.common.attention.gdn._split_in_proj_no_grad",
            make_call=lambda T, g: (
                lambda p=_leaf(gdn_proj[:T], False): _as_tuple(
                    _split_in_proj_no_grad(p, gdn_split_sizes, 16)
                )
            ),
            has_backward=False,
        ),
        _case(
            region="gdn_split_in_proj",
            target="torchtitan.models.common.attention.gdn._split_in_proj_with_grad",
            make_call=lambda T, g: (
                lambda p=_leaf(gdn_proj[:T], g): _as_tuple(
                    _split_in_proj_with_grad(p, gdn_split_sizes, 16)
                )
            ),
        ),
        _case(
            region="gdn_split_in_proj",
            target="torchtitan.models.qwen3_8_flash_next.gdn.SplitInProjGDN._split_projections_no_grad",
            make_call=lambda T, g: (
                lambda p=_leaf(gdn_proj_fn[:T], False), gt=_leaf(
                    gdn_gates_proj[:T], False
                ): _as_tuple(
                    SplitInProjGDN._split_projections_no_grad(
                        p, gt, gdn_split_sizes_fn, 16
                    )
                )
            ),
            has_backward=False,
        ),
        _case(
            region="gdn_split_in_proj",
            target="torchtitan.models.qwen3_8_flash_next.gdn.SplitInProjGDN._split_projections_with_grad",
            make_call=lambda T, g: (
                lambda p=_leaf(gdn_proj_fn[:T], g), gt=_leaf(
                    gdn_gates_proj[:T], g
                ): _as_tuple(
                    SplitInProjGDN._split_projections_with_grad(
                        p, gt, gdn_split_sizes_fn, 16
                    )
                )
            ),
        ),
        _case(
            region="indexer_scores",
            target="torchtitan.models.qwen3_8_flash_next.attention._selected_block_scores",
            make_call=lambda T, g: (
                lambda q=_leaf(idx_q[:T], g), k=_leaf(idx_k, g), b=idx_blocks[
                    :T
                ]: _as_tuple(_selected_block_scores(q, k, b, scale=0.125))
            ),
        ),
        _case(
            region="mla_kv",
            target="torchtitan.models.common.attention.mla.materialize_mla_kv",
            make_call=lambda T, g: (
                lambda q=_leaf(mla_q[:T], g), kv=_leaf(mla_kv[:T], g), ks=_leaf(
                    mla_k_pe[:T], g
                ): _as_tuple(materialize_mla_kv(q, kv, ks))
            ),
        ),
        _case(
            region="mla_qk",
            target="torchtitan.models.deepseek_v3.attention.DeepSeekMLAAttention._apply_rope_to_q_and_k_pe",
            make_call=lambda T, g: (
                lambda q=_leaf(mla_q[:T], g), kp=_leaf(
                    mla_k_pe[:T], g
                ), pos=positions_t[:T]: _as_tuple(
                    dsv3_attn._apply_rope_to_q_and_k_pe(q, kp, pos)
                )
            ),
        ),
        _case(
            region="muse_glimmer_logit_postprocess",
            target="torchtitan.models.muse_glimmer.model.SoftCappedLinear.postprocess_logits",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g): _as_tuple(
                    soft_capped.postprocess_logits(x)
                )
            ),
        ),
        _case(
            region="muse_spark_attention_output",
            target="torchtitan.models.muse_spark.model.MuseSparkAttention._flatten_attention_output",
            make_call=lambda T, g: (
                lambda o=_leaf(ms_attn_out[:T], g), gt=_leaf(
                    ms_attn_gate[:T], g
                ): _as_tuple(ms_attn._flatten_attention_output(o, gt))
            ),
        ),
        _case(
            region="muse_spark_input_scaled_rmsnorm",
            target="torchtitan.models.muse_spark.model.MuseSparkRMSNormWithInputScale.forward",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g): _as_tuple(ms_in_scaled_norm(x))
            ),
        ),
        _case(
            region="muse_spark_logit_postprocess",
            target="torchtitan.models.muse_spark.model.MuseSparkLMHead.postprocess_logits",
            make_call=lambda T, g: (
                lambda x=_leaf(ms_logits[:T], g): _as_tuple(
                    ms_lm_head.postprocess_logits(x)
                )
            ),
        ),
        _case(
            region="muse_spark_residual",
            target="torchtitan.models.muse_spark.model.MuseSparkNormPreservingResidualConnection.forward",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g), y=_leaf(y_td_64[:T], g): _as_tuple(
                    ms_residual(x, y)
                )
            ),
        ),
        _case(
            region="muse_spark_rmsnorm",
            target="torchtitan.models.muse_spark.model.MuseSparkRMSNorm.forward",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g): _as_tuple(ms_rmsnorm(x))
            ),
        ),
        _case(
            region="offset_rmsnorm",
            target="torchtitan.models.qwen3_5.model.OffsetRMSNorm.forward",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g): _as_tuple(offset_rmsnorm(x))
            ),
        ),
        _case(
            region="offset_rmsnorm",
            target="torchtitan.models.qwen3_8_flash_next.norm.GroupedOffsetRMSNorm.forward",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g): _as_tuple(grouped_offset_norm(x))
            ),
        ),
        _case(
            region="partial_rope",
            target="torchtitan.models.qwen3_5.model.Qwen35Attention._partial_rope",
            make_call=lambda T, g: (
                lambda q=_leaf(q35_q[:T], g), k=_leaf(q35_k[:T], g), pos=positions_t[
                    :T
                ]: _as_tuple(q35_attn._partial_rope(q, k, pos))
            ),
        ),
        _case(
            region="ple_conv",
            target="torchtitan.models.qwen3_8_flash_next.embedding.PLELayer._conv",
            make_call=lambda T, g: (
                lambda gt=_leaf(ple_gated[:T], g), nm=_leaf(
                    ple_normed[:T], g
                ), dp=doc_pos[:T]: _as_tuple(ple_layer._conv(gt, nm, dp))
            ),
        ),
        _case(
            region="ple_hash_ids",
            target="torchtitan.models.qwen3_8_flash_next.embedding.NGramEmbedding.hash_ids",
            make_call=lambda T, g: (
                lambda ids=ple_tokens[:T], dp=doc_pos[:T]: _as_tuple(
                    ple_layer.ple_embedding.hash_ids(ids, document_positions_T=dp)
                )
            ),
            has_backward=False,
        ),
        _case(
            region="rope",
            target="torchtitan.models.common.rope.ComplexRoPE.forward",
            make_call=lambda T, g: (
                lambda q=_leaf(x_th_4_32[:T], g), k=_leaf(
                    gate_th_4_32[:T], g
                ), pos=positions_t[:T]: _as_tuple(complex_rope(q, k, positions=pos))
            ),
        ),
        _case(
            region="rope",
            target="torchtitan.models.common.rope.CosSinRoPE.forward",
            make_call=lambda T, g: (
                lambda q=_leaf(x_th_4_32[:T], g), k=_leaf(
                    gate_th_4_32[:T], g
                ), pos=positions_t[:T]: _as_tuple(cossin_rope(q, k, positions=pos))
            ),
        ),
        _case(
            region="shared_expert_gate",
            target="torchtitan.models.qwen3_5.moe.sigmoid_gate",
            make_call=lambda T, g: (
                lambda x=_leaf(x_td_64[:T], g), gt=_leaf(y_td_64[:T], g): _as_tuple(
                    sigmoid_gate(x, gt)
                )
            ),
        ),
    ]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestAllModelLocalCompileBatchInvariance(unittest.TestCase):
    def setUp(self) -> None:
        # Mirror the Inductor flags wired by set_batch_invariance(True) without
        # requiring batch_invariant_ops / vLLM in plain GPU unit-test CI.
        self._prev_det = torch._inductor.config.deterministic
        self._prev_emu = torch._inductor.config.emulate_precision_casts
        self._prev_bf16 = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )
        self._prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch._inductor.config.deterministic = True
        torch._inductor.config.emulate_precision_casts = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self) -> None:
        LocalCompileConfig(regions=[]).apply()
        torch._dynamo.reset()
        torch._inductor.config.deterministic = self._prev_det
        torch._inductor.config.emulate_precision_casts = self._prev_emu
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
            self._prev_bf16
        )
        torch.backends.cuda.matmul.allow_tf32 = self._prev_tf32

    def test_every_model_batch_invariant_target_is_covered_and_bitwise(self) -> None:
        """Fail CI if any non-RL ``batch_invariant=True`` target lacks a BI test or drifts."""
        _import_model_packages()
        cases = build_model_batch_invariance_cases()
        registered = {
            entry
            for entry in batch_invariant_targets()
            if not entry[1].startswith("torchtitan.rl.")
        }
        covered = {(case.region, case.target) for case in cases}
        self.assertEqual(
            covered,
            registered,
            "Every @local_compile(..., batch_invariant=True) target must have a case "
            "in build_model_batch_invariance_cases()",
        )
        assert_cases_batch_invariant(cases)


if __name__ == "__main__":
    unittest.main()
