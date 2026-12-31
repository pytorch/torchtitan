# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fuzz every ``local_compile`` function declared ``is_bitwise=True``.

Each case builds random inputs at the rank-local shapes the function sees under
different parallelisms (TP-sharded heads, CP-halved and odd token counts). The
compiled function's outputs and input gradients must equal the eager function's
bit for bit under ``torch.use_deterministic_algorithms(True)``, both when every
shape gets its own first compile (a run with one fixed parallelism config) and
when one compile serves all shapes (Dynamo's automatic-dynamic recompile).
"""

import ast
import dataclasses
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torchtitan
from torch.utils._pytree import tree_flatten
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.attention.gdn import (
    _split_in_proj_no_grad,
    _split_in_proj_with_grad,
)
from torchtitan.models.common.dist_moe.routed_experts import _mask_padded_routes
from torchtitan.models.common.linear.hi_mid_lo_linear import _split_into_bf16_pieces
from torchtitan.models.qwen3_8_flash_next import (
    build_model_config as build_flash_next_config,
)
from torchtitan.models.qwen3_8_flash_next.embedding import NGramEmbedding
from torchtitan.models.qwen3_8_flash_next.gdn import SplitInProjGDN
from torchtitan.tools.utils import device_type


@dataclasses.dataclass
class _Call:
    """One call of a region at one shape; ``fn`` is bound for methods."""

    fn: Callable[..., Any]
    args: tuple
    kwargs: dict = dataclasses.field(default_factory=dict)
    label: str = ""


@dataclasses.dataclass(frozen=True)
class _Case:
    function: Callable[..., Any]
    """The decorated function as defined (``Class.method`` for methods)."""
    region: str
    make_calls: Callable[[torch.Generator], list[_Call]]
    """Builds the calls from a seeded generator once per run so every run
    sees bit-identical inputs."""


def _randn(generator, *shape, dtype=torch.bfloat16, requires_grad=True):
    values = torch.randn(*shape, device=device_type, generator=generator)
    return values.to(dtype).requires_grad_(requires_grad)


def _randint(generator, low: int, high: int, *shape: int) -> torch.Tensor:
    return torch.randint(low, high, shape, device=device_type, generator=generator)


# Qwen3.5-397B GDN: 16 key heads, and per key head the projection packs
# q | k | v | z | a | b. TP shards whole key heads; CP shards T.
_QWEN3_5_GDN_SPLIT = [128, 128, 512, 512, 4, 4]


def _gdn_split_calls(function, generator, *, requires_grad: bool) -> list[_Call]:
    return [
        _Call(
            function,
            (
                _randn(
                    generator,
                    num_tokens,
                    16 // tp * sum(_QWEN3_5_GDN_SPLIT),
                    requires_grad=requires_grad,
                ),
                _QWEN3_5_GDN_SPLIT,
                128,
            ),
            label=f"{label} T={num_tokens}",
        )
        for label, tp, num_tokens in (
            ("tp1", 1, 8192),
            ("tp1", 1, 4093),
            ("tp2", 2, 8192),
            ("tp8", 8, 8192),
            ("tp8", 8, 61),
            ("tp4 cp2", 4, 4096),
        )
    ]


def _flash_next_config():
    return build_flash_next_config(
        "125B-A6B-text", parallelism=ParallelismConfig(), seq_len=4096
    )


def _flash_next_gdn_split_calls(
    function, generator, *, requires_grad: bool
) -> list[_Call]:
    attention = _flash_next_config().layers[0].attention
    q, k, v, z, a, b = attention.in_proj_split_sizes
    calls = []
    # Flash-Next supports TP in {1, 2}, which shards key heads; the attention
    # gathers the sequence-parallel input back to the full T.
    for tp, num_tokens in ((1, 16384), (1, 4093), (2, 8192), (2, 8)):
        num_key_heads = attention.n_key_heads // tp
        calls.append(
            _Call(
                function,
                (
                    _randn(
                        generator,
                        num_tokens,
                        num_key_heads * (q + k + v),
                        requires_grad=requires_grad,
                    ),
                    _randn(
                        generator,
                        num_tokens,
                        num_key_heads * (z + a + b),
                        requires_grad=requires_grad,
                    ),
                    list(attention.in_proj_split_sizes),
                    attention.value_head_dim,
                ),
                label=f"tp{tp} T={num_tokens}",
            )
        )
    return calls


def _gradient_like(generator, num_rows: int, num_cols: int) -> torch.Tensor:
    """fp32 values over 60 decades, with signed zeros and bf16 rounding ties."""
    exponents = torch.rand(num_rows, num_cols, device=device_type, generator=generator)
    values = torch.randn(num_rows, num_cols, device=device_type, generator=generator)
    values *= torch.pow(10.0, 60 * exponents - 30)
    # 1 + 2^-8 sits halfway between two bf16 values.
    values[:, :4] = torch.tensor([0.0, -0.0, 1 + 2**-8, -(1 + 2**-8)])
    return values


def _make_split_into_bf16_pieces(generator) -> list[_Call]:
    # HiMidLoLinear backward: the LM head splits grad_output [T, V / tp] along
    # dim 0 and a router splits [T / (tp * cp), E] along dim 1, into 2 (hi | mid)
    # or 3 (hi | mid | lo) pieces.
    return [
        _Call(
            _split_into_bf16_pieces,
            (_gradient_like(generator, num_tokens, num_cols), num_pieces, dim),
            label=f"T={num_tokens} cols={num_cols} pieces={num_pieces} dim={dim}",
        )
        for num_tokens, num_cols, num_pieces, dim in (
            (2048, 151936, 2, 0),
            (1021, 151936 // 8, 3, 0),
            (8192, 256, 3, 1),
            (4093, 256, 2, 1),
            (512, 896, 3, 1),
            # Every pieces x dim combination at one small shape.
            (64, 1024, 2, 0),
            (64, 1024, 3, 0),
            (64, 1024, 2, 1),
            (64, 1024, 3, 1),
        )
    ]


def _make_mask_padded_routes(generator) -> list[_Call]:
    # Router outputs [T, K] of the local tokens (T / (tp * cp)), with fp32 or
    # bf16 scores.
    calls = []
    for num_tokens, num_experts, top_k, dtype in (
        (8192, 256, 8, torch.float32),
        (4093, 256, 8, torch.bfloat16),
        (512, 256, 8, torch.float32),
        (1, 256, 8, torch.bfloat16),
        (8192, 896, 16, torch.float32),
        # Small token counts, both score dtypes.
        (64, 64, 8, torch.float32),
        (64, 64, 8, torch.bfloat16),
        (37, 64, 8, torch.float32),
        (37, 64, 8, torch.bfloat16),
        (1, 64, 8, torch.float32),
    ):
        padding_mask = (
            torch.rand(num_tokens, device=device_type, generator=generator) < 0.3
        )
        padding_mask[-1] = True
        calls.append(
            _Call(
                _mask_padded_routes,
                (
                    _randint(generator, 0, num_experts, num_tokens, top_k),
                    _randn(generator, num_tokens, top_k, dtype=dtype),
                    padding_mask,
                ),
                label=f"T={num_tokens} E={num_experts} K={top_k} {dtype}",
            )
        )
    return calls


def _make_ple_hash_ids(generator) -> list[_Call]:
    config = _flash_next_config().layers[1].ple.ple_embedding
    # hash_ids never reads the n-gram table; shrink it from 320M rows.
    config = dataclasses.replace(
        config,
        ngram_embedding=dataclasses.replace(config.ngram_embedding, num_embeddings=128),
    )
    with torch.device(device_type):
        embedding = config.build()
    calls = []
    # TP-replicated: a training microbatch, an odd one, and a decode step.
    for num_tokens in (16384, 4093, 8):
        input_ids = _randint(generator, 0, 248320, num_tokens)
        input_ids[::997] = embedding.eos_token_id
        # Packed documents: positions restart at 0 at each document start.
        document_ends = _randint(generator, 1, 4097, num_tokens).cumsum(0)
        starts = torch.zeros(num_tokens, dtype=torch.bool, device=device_type)
        starts[document_ends[document_ends < num_tokens]] = True
        starts[0] = True
        indices = torch.arange(num_tokens, device=device_type)
        positions = indices - torch.where(starts, indices, 0).cummax(0).values
        calls.append(
            _Call(
                embedding.hash_ids,
                (input_ids,),
                {"document_positions_T": positions},
                label=f"T={num_tokens}",
            )
        )
    return calls


_CASES = [
    _Case(
        _split_in_proj_with_grad,
        "gdn_split_in_proj",
        lambda g: _gdn_split_calls(_split_in_proj_with_grad, g, requires_grad=True),
    ),
    _Case(
        _split_in_proj_no_grad,
        "gdn_split_in_proj",
        lambda g: _gdn_split_calls(_split_in_proj_no_grad, g, requires_grad=False),
    ),
    _Case(
        SplitInProjGDN._split_projections_with_grad,
        "gdn_split_in_proj",
        lambda g: _flash_next_gdn_split_calls(
            SplitInProjGDN._split_projections_with_grad, g, requires_grad=True
        ),
    ),
    _Case(
        SplitInProjGDN._split_projections_no_grad,
        "gdn_split_in_proj",
        lambda g: _flash_next_gdn_split_calls(
            SplitInProjGDN._split_projections_no_grad, g, requires_grad=False
        ),
    ),
    _Case(_split_into_bf16_pieces, "fp32_to_bf16_split", _make_split_into_bf16_pieces),
    _Case(_mask_padded_routes, "dist_moe_padded_route_mask", _make_mask_padded_routes),
    _Case(NGramEmbedding.hash_ids, "ple_hash_ids", _make_ple_hash_ids),
]


_DECORATORS = {"local_compile", "inference_local_compile"}


def _declares_bitwise(decorator: ast.expr) -> bool:
    if not isinstance(decorator, ast.Call):
        return False
    func = decorator.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    return name in _DECORATORS and any(
        keyword.arg == "is_bitwise"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in decorator.keywords
    )


def _declared_bitwise_functions() -> set[str]:
    """``module.qualname`` of every torchtitan function decorated ``is_bitwise=True``.

    Read from source, so modules that cannot be imported here (e.g. the ones
    that need vLLM) are covered too.
    """
    package = Path(torchtitan.__file__).parent
    declared = set()
    for path in package.rglob("*.py"):
        source = path.read_text()
        if "is_bitwise=True" not in source:
            continue
        parts = path.relative_to(package.parent).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)

        def visit(node: ast.AST, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, f"{prefix}{child.name}.")
                elif isinstance(child, ast.FunctionDef):
                    if any(_declares_bitwise(d) for d in child.decorator_list):
                        declared.add(f"{module}.{prefix}{child.name}")
                    visit(child, f"{prefix}{child.name}.<locals>.")

        visit(ast.parse(source), "")
    return declared


def test_every_bitwise_declaration_has_a_case() -> None:
    """An ``is_bitwise=True`` declaration without a case here would go unverified."""
    covered = {
        f"{case.function.__module__}.{case.function.__qualname__}" for case in _CASES
    }
    assert _declared_bitwise_functions() == covered


def _eager(fn: Callable[..., Any]) -> Callable[..., Any]:
    if isinstance(fn, types.MethodType):
        return types.MethodType(fn.__func__.__wrapped__, fn.__self__)
    return fn.__wrapped__


def _run(fn: Callable[..., Any], call: _Call, seed: int):
    outputs = [
        output
        for output in tree_flatten(fn(*call.args, **call.kwargs))[0]
        if isinstance(output, torch.Tensor)
    ]
    differentiable = [output for output in outputs if output.requires_grad]
    grads = []
    if differentiable:
        inputs = [
            value
            for value in tree_flatten((call.args, call.kwargs))[0]
            if isinstance(value, torch.Tensor) and value.requires_grad
        ]
        generator = torch.Generator(device=device_type).manual_seed(seed)
        grad_outputs = [
            torch.randn(o.shape, dtype=o.dtype, device=device_type, generator=generator)
            for o in differentiable
        ]
        grads = torch.autograd.grad(differentiable, inputs, grad_outputs)
    return [output.detach() for output in outputs], list(grads)


_INT_DTYPE_OF_SIZE = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _assert_bitwise_equal(actual, expected, what: str) -> None:
    assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape), what
    if actual.is_floating_point():
        # Compare bit patterns, so -0.0 and +0.0 differ and equal NaNs match.
        int_dtype = _INT_DTYPE_OF_SIZE[actual.element_size()]
        actual = actual.contiguous().view(int_dtype)
        expected = expected.contiguous().view(int_dtype)
    num_different = int((actual != expected).sum())
    assert num_different == 0, f"{what}: {num_different}/{actual.numel()} differ"


@pytest.fixture
def deterministic(monkeypatch):
    """Match ``debug.deterministic=True`` (see ``set_determinism``)."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    deterministic_algorithms = torch.are_deterministic_algorithms_enabled()
    fill_uninitialized_memory = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    yield
    torch.use_deterministic_algorithms(deterministic_algorithms)
    torch.utils.deterministic.fill_uninitialized_memory = fill_uninitialized_memory
    LocalCompileConfig().apply()
    torch._dynamo.reset()


def _compile(region: str) -> None:
    torch._dynamo.reset()
    LocalCompileConfig(regions=[region], bitwise_only=True).apply()


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="accelerator required")
@pytest.mark.parametrize("compile_per_shape", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    "case", _CASES, ids=[case.function.__qualname__ for case in _CASES]
)
def test_compiled_matches_eager_bitwise(case, compile_per_shape, deterministic):
    _compile(case.region)
    # A compile per shape dominates the cost, so that mode runs one seed.
    for seed in (0,) if compile_per_shape else (0, 1):
        eager_calls = case.make_calls(torch.Generator(device_type).manual_seed(seed))
        compiled_calls = case.make_calls(torch.Generator(device_type).manual_seed(seed))
        for index, (eager_call, compiled_call) in enumerate(
            zip(eager_calls, compiled_calls, strict=True)
        ):
            if compile_per_shape:
                _compile(case.region)
            expected_outputs, expected_grads = _run(
                _eager(eager_call.fn), eager_call, seed + index
            )
            actual_outputs, actual_grads = _run(
                compiled_call.fn, compiled_call, seed + index
            )
            where = f"seed {seed}, {compiled_call.label}"
            for kind, actual_tensors, expected_tensors in (
                ("output", actual_outputs, expected_outputs),
                ("grad", actual_grads, expected_grads),
            ):
                assert len(actual_tensors) == len(expected_tensors), where
                for i, (a, e) in enumerate(zip(actual_tensors, expected_tensors)):
                    _assert_bitwise_equal(a, e, f"{kind} {i} ({where})")
