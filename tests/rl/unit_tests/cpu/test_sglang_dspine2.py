# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU unit tests for SGLangEngine DSpine2 config, routing guard, and static verifier."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from torchtitan.config import DebugConfig
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.sglang import dspine2 as dspine2_mod
from torchtitan.rl.generator.sglang.dspine2 import (
    build_static_layout,
    DSPINE2_DEEPSEEK_V4_ARCH_ID,
    DSPINE2_DEEPSEEK_V4_ARCHITECTURE,
    DSPINE2_SGLANG_SERVER_ARG_KEYS,
    DSpine2Config,
    DSpine2StaticVerifier,
    StaticDraftLayout,
    validate_dspine2_draft_config,
    validate_dspine2_draft_dir,
    VerificationResult,
    verify_static,
)


def _verify_dynamic_oracle(
    layout: StaticDraftLayout, target_logits_BWV: torch.Tensor
) -> VerificationResult:
    """Host-side tree-traversal oracle used only to verify verify_static parity."""
    batch, width = layout.token_ids.shape
    parent_logits_BWV = torch.gather(
        target_logits_BWV,
        1,
        layout.parent_ids.unsqueeze(-1).expand(
            batch, width, target_logits_BWV.shape[-1]
        ),
    )
    predicted_BW = torch.argmax(parent_logits_BWV, dim=-1)
    match_BW = predicted_BW.eq(layout.token_ids) & layout.valid_mask
    accepted_BW = torch.zeros_like(match_BW)
    accepted_BW[:, 0] = True
    path_nodes_BW = torch.zeros((batch, width), dtype=torch.int64)
    path_mask_BW = torch.zeros((batch, width), dtype=torch.bool)
    committed_BW = layout.token_ids[:, :1].expand(-1, width).clone()
    commit_lengths_B = torch.zeros((batch,), dtype=torch.int64)
    next_tokens_B = torch.zeros((batch,), dtype=torch.int64)
    next_preds_BW = torch.argmax(target_logits_BWV, dim=-1)
    for b in range(batch):
        best_node, best_depth = 0, 0
        for slot in range(1, width):
            parent = int(layout.parent_ids[b, slot].detach().cpu())
            ok = (
                bool(match_BW[b, slot])
                and bool(accepted_BW[b, parent])
                and bool(layout.valid_mask[b, slot])
            )
            accepted_BW[b, slot] = ok
            depth = int(layout.depth[b, slot].detach().cpu())
            if ok and depth >= best_depth:
                best_node, best_depth = slot, depth
        chain = []
        cur = best_node
        for _ in range(best_depth + 1):
            chain.append(cur)
            cur = int(layout.parent_ids[b, cur].detach().cpu())
        chain.reverse()
        for idx, node in enumerate(chain):
            path_nodes_BW[b, idx] = node
            path_mask_BW[b, idx] = True
            committed_BW[b, idx] = layout.token_ids[b, node]
        commit_lengths_B[b] = best_depth
        next_tokens_B[b] = next_preds_BW[b, best_node]
    return VerificationResult(
        predicted_tokens=predicted_BW,
        match_mask=match_BW,
        accepted_mask=accepted_BW,
        selected_path_nodes=path_nodes_BW,
        selected_path_mask=path_mask_BW,
        committed_tokens=committed_BW,
        commit_lengths=commit_lengths_B,
        next_tokens=next_tokens_B,
    )


def _assert_results_equal(static_res, dynamic_res) -> None:
    assert torch.equal(static_res.predicted_tokens, dynamic_res.predicted_tokens)
    assert torch.equal(static_res.match_mask, dynamic_res.match_mask)
    assert torch.equal(static_res.accepted_mask, dynamic_res.accepted_mask)
    assert torch.equal(static_res.selected_path_nodes, dynamic_res.selected_path_nodes)
    assert torch.equal(static_res.selected_path_mask, dynamic_res.selected_path_mask)
    assert torch.equal(static_res.committed_tokens, dynamic_res.committed_tokens)
    assert torch.equal(static_res.commit_lengths, dynamic_res.commit_lengths)
    assert torch.equal(static_res.next_tokens, dynamic_res.next_tokens)


def _chain_logits_for_match_count(
    token_ids_BW: torch.Tensor,
    match_counts_B: list[int],
    vocab_size: int,
) -> torch.Tensor:
    """Build [B, W, V] logits where request b accepts exactly match_counts_B[b] proposals."""
    batch, width = token_ids_BW.shape
    logits_BWV = torch.full((batch, width, vocab_size), -10.0, dtype=torch.float32)
    for b, num_matches in enumerate(match_counts_B):
        for slot in range(width):
            if slot < num_matches:
                # Target at slot predicts candidate token at slot + 1.
                target_tok = int(token_ids_BW[b, slot + 1])
            elif slot + 1 < width:
                # Force a mismatch against candidate token at slot + 1.
                target_tok = (int(token_ids_BW[b, slot + 1]) + 1) % vocab_size
            else:
                # Bonus token after accepting the entire chain.
                target_tok = (int(token_ids_BW[b, slot]) + 3) % vocab_size
            logits_BWV[b, slot, target_tok] = 5.0
    return logits_BWV


def test_dspine2_config_defaults_and_server_kwargs() -> None:
    cfg = DSpine2Config(draft_model_path="org/DeepSeek-V4.1-Flash-DSpine2-b8")
    assert cfg.num_proposals == 8
    assert cfg.verify_width == 9
    kwargs = cfg.to_sglang_server_kwargs()
    assert set(kwargs) == DSPINE2_SGLANG_SERVER_ARG_KEYS
    assert kwargs == {
        "speculative_algorithm": "DSPINE",
        "speculative_draft_model_path": "org/DeepSeek-V4.1-Flash-DSpine2-b8",
        "speculative_num_steps": 1,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": 9,
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"draft_model_path": ""}, "non-empty"),
        ({"draft_model_path": "   "}, "non-empty"),
        ({"draft_model_path": "org/draft", "num_proposals": 0}, "positive"),
        ({"draft_model_path": "org/draft", "pad_token_id": -1}, "non-negative"),
        (
            {"draft_model_path": "org/draft", "speculative_algorithm": "NEXTN"},
            "DSPINE",
        ),
    ],
)
def test_dspine2_config_rejects_invalid_fields(kwargs, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        DSpine2Config(**kwargs)


def test_routing_guard_accepts_deepseek_v4_and_rejects_other_families(
    tmp_path: Path,
) -> None:
    valid_cfg = {
        "architectures": [DSPINE2_DEEPSEEK_V4_ARCHITECTURE],
        "text_config": {"vocab_size": 129280},
        "dspine2_config": {
            "arch": DSPINE2_DEEPSEEK_V4_ARCH_ID,
            "num_proposals": 8,
            "verify_width": 9,
        },
    }
    validate_dspine2_draft_config(
        valid_cfg, expected_num_proposals=8, expected_vocab_size=129280
    )

    draft_dir = tmp_path / "dsv4_dspine2"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps(valid_cfg), encoding="utf-8")
    loaded = validate_dspine2_draft_dir(
        str(draft_dir), expected_num_proposals=8, expected_vocab_size=129280
    )
    assert loaded == valid_cfg

    # Non-local HuggingFace repo id defers config loading to SGLang.
    assert (
        validate_dspine2_draft_dir(
            "org/remote-dspine2-checkpoint",
            expected_num_proposals=8,
            expected_vocab_size=129280,
        )
        is None
    )

    # Qwen4 / GLM-5.3 checkpoints carrying a dspine2_config block must fail closed.
    for bad_cfg, match in [
        (
            {
                "architectures": ["Qwen4ForCausalLM"],
                "dspine2_config": {"arch": "qwen4_dspine2", "num_proposals": 7},
            },
            "DeepseekV4DSpine2DraftModel",
        ),
        (
            {
                "architectures": ["Glm53ForCausalLM"],
                "dspine2_config": {"arch": "glm53_dspine2"},
            },
            "DeepseekV4DSpine2DraftModel",
        ),
        (
            {
                "architectures": [DSPINE2_DEEPSEEK_V4_ARCHITECTURE],
                "dspine2_config": {"arch": "qwen4_dspine2"},
            },
            "dspine2_config.arch",
        ),
        (
            {
                "architectures": [DSPINE2_DEEPSEEK_V4_ARCHITECTURE],
                "dspine2_config": {
                    "arch": DSPINE2_DEEPSEEK_V4_ARCH_ID,
                    "num_proposals": 7,
                },
            },
            "num_proposals mismatch",
        ),
        (
            {
                "architectures": [DSPINE2_DEEPSEEK_V4_ARCHITECTURE],
                "dspine2_config": {
                    "arch": DSPINE2_DEEPSEEK_V4_ARCH_ID,
                    "verify_width": 8,
                },
            },
            "verify_width mismatch",
        ),
        (
            {
                "architectures": [DSPINE2_DEEPSEEK_V4_ARCHITECTURE],
                "text_config": {"vocab_size": 151936},
                "dspine2_config": {"arch": DSPINE2_DEEPSEEK_V4_ARCH_ID},
            },
            "vocab_size mismatch",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            validate_dspine2_draft_config(
                bad_cfg, expected_num_proposals=8, expected_vocab_size=129280
            )

    empty_dir = tmp_path / "missing_config"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="missing config.json"):
        validate_dspine2_draft_dir(
            str(empty_dir), expected_num_proposals=8, expected_vocab_size=129280
        )


def test_static_verifier_w9_exact_parity_for_all_match_counts() -> None:
    vocab_size = 64
    num_proposals = 8
    match_counts = list(range(num_proposals + 1))  # m = 0..8
    batch = len(match_counts)
    anchor_B = torch.arange(1, batch + 1, dtype=torch.int64)
    proposals_BK = (
        torch.arange(num_proposals, dtype=torch.int64).unsqueeze(0).expand(batch, -1)
        + 10
    )
    parents_BK = (
        torch.arange(num_proposals, dtype=torch.int64).unsqueeze(0).expand(batch, -1)
    )
    layout = build_static_layout(anchor_B, proposals_BK, parents_BK)
    logits_BWV = _chain_logits_for_match_count(
        layout.token_ids, match_counts, vocab_size
    )

    static_res = verify_static(layout, logits_BWV)
    dynamic_res = _verify_dynamic_oracle(layout, logits_BWV)
    _assert_results_equal(static_res, dynamic_res)
    assert static_res.commit_lengths.tolist() == match_counts


def test_static_verifier_branching_tree_and_padded_slots() -> None:
    vocab_size = 32
    # Width W=6 (anchor 0, two branches from anchor: 0->1->3 and 0->2->4, slot 5 padded).
    anchor_B = torch.tensor([5, 7], dtype=torch.int64)
    proposals_BK = torch.tensor(
        [
            [10, 11, 12, 13, 0],
            [20, 21, 22, 23, 0],
        ],
        dtype=torch.int64,
    )
    parents_BK = torch.tensor(
        [
            [0, 0, 1, 2, 0],
            [0, 0, 1, 2, 0],
        ],
        dtype=torch.int64,
    )
    valid_BK = torch.tensor(
        [
            [True, True, True, True, False],
            [True, True, True, False, False],
        ],
        dtype=torch.bool,
    )
    layout = build_static_layout(anchor_B, proposals_BK, parents_BK, valid_BK)

    logits_BWV = torch.full((2, 6, vocab_size), -10.0, dtype=torch.float32)
    # Request 0: slot 0 predicts 11 (matches slot 2), slot 2 predicts 13 (matches slot 4).
    logits_BWV[0, 0, 11] = 6.0
    logits_BWV[0, 2, 13] = 6.0
    logits_BWV[0, 4, 29] = 6.0
    # Request 1: slot 0 predicts 20 (matches slot 1), slot 1 predicts 22 (matches slot 3).
    logits_BWV[1, 0, 20] = 6.0
    logits_BWV[1, 1, 22] = 6.0
    logits_BWV[1, 3, 30] = 6.0

    static_res = verify_static(layout, logits_BWV)
    dynamic_res = _verify_dynamic_oracle(layout, logits_BWV)
    _assert_results_equal(static_res, dynamic_res)
    assert static_res.commit_lengths.tolist() == [2, 2]
    assert static_res.committed_tokens[0, :3].tolist() == [5, 11, 13]
    assert static_res.committed_tokens[1, :3].tolist() == [7, 20, 22]
    assert static_res.next_tokens.tolist() == [29, 30]
    assert not bool(static_res.accepted_mask[0, 5])
    assert not bool(static_res.accepted_mask[1, 4])


def test_multistep_speculative_stream_matches_serial_greedy() -> None:
    vocab_size = 97
    num_proposals = 8
    width = num_proposals + 1
    output_budget = 25
    initial_anchor = 11

    def next_tok(tok: int) -> int:
        return (tok + 1) % vocab_size

    serial = []
    cur = initial_anchor
    for _ in range(output_budget):
        cur = next_tok(cur)
        serial.append(cur)

    verifier = DSpine2StaticVerifier(
        DSpine2Config(draft_model_path="org/dspine2", num_proposals=num_proposals)
    )
    # Preallocate fixed-shape buffers and mutate in-place across rounds (graph replay).
    token_ids_BW = torch.zeros((1, width), dtype=torch.int64)
    parent_ids_BW = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64)
    valid_mask_BW = torch.ones((1, width), dtype=torch.bool)
    logits_BWV = torch.full((1, width, vocab_size), -10.0, dtype=torch.float32)

    speculative: list[int] = []
    anchor = initial_anchor
    round_idx = 0
    while len(speculative) < output_budget:
        token_ids_BW[0, 0] = anchor
        for slot in range(1, width):
            proposed = next_tok(int(token_ids_BW[0, slot - 1]))
            # Inject deterministic rejections on early rounds to exercise m < K.
            if round_idx == 0 and slot == 4:
                proposed = (proposed + 5) % vocab_size
            elif round_idx == 1 and slot == 1:
                proposed = (proposed + 2) % vocab_size
            token_ids_BW[0, slot] = proposed

        logits_BWV.fill_(-10.0)
        for slot in range(width):
            logits_BWV[0, slot, next_tok(int(token_ids_BW[0, slot]))] = 8.0

        res = verifier(token_ids_BW, parent_ids_BW, valid_mask_BW, logits_BWV)
        accepted_len = int(res.commit_lengths[0])
        emitted = res.committed_tokens[0, 1 : accepted_len + 1].tolist()
        emitted.append(int(res.next_tokens[0]))
        remaining = output_budget - len(speculative)
        speculative.extend(emitted[:remaining])
        anchor = int(res.next_tokens[0])
        round_idx += 1

    assert speculative == serial


def test_static_verifier_has_no_host_sync_calls() -> None:
    forbidden = {"item", "tolist", "nonzero"}
    tree = ast.parse(inspect.getsource(dspine2_mod))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                assert (
                    node.func.attr not in forbidden
                ), f"dspine2.py calls forbidden host-sync method {node.func.attr!r}"
            elif isinstance(node.func, ast.Name):
                assert (
                    node.func.id not in forbidden
                ), f"dspine2.py calls forbidden host-sync function {node.func.id!r}"


def test_layout_and_verifier_reject_invalid_inputs() -> None:
    anchor_B = torch.tensor([1], dtype=torch.int64)
    proposals_BK = torch.tensor([[2, 3]], dtype=torch.int64)
    # Non-topological parent (slot 1 references slot 2).
    bad_parent_BK = torch.tensor([[2, 1]], dtype=torch.int64)
    with pytest.raises(ValueError, match="earlier slot"):
        build_static_layout(anchor_B, proposals_BK, bad_parent_BK)

    verifier = DSpine2StaticVerifier(
        DSpine2Config(draft_model_path="org/dspine2", num_proposals=2)
    )
    with pytest.raises(ValueError, match="expected verify width 3"):
        verifier(
            torch.zeros((1, 4), dtype=torch.int64),
            torch.zeros((1, 4), dtype=torch.int64),
            torch.ones((1, 4), dtype=torch.bool),
            torch.zeros((1, 4, 16), dtype=torch.float32),
        )


def test_sglang_engine_config_and_server_args_integration() -> None:
    """Exercise SGLangEngine.Config and _build_server_args without installing sglang."""

    class _FakeServerArgs:
        __slots__ = ("kwargs",)

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _Dummy:
        pass

    stub_modules: dict[str, types.ModuleType] = {}

    def _make_mod(name: str, attrs: dict | None = None) -> types.ModuleType:
        mod = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(mod, k, v)
        stub_modules[name] = mod
        return mod

    _make_mod("sglang")
    _make_mod("sglang.srt")
    _make_mod("sglang.srt.layers")
    _make_mod("sglang.srt.layers.sampler", {"SGLANG_RETURN_ORIGINAL_LOGPROB": False})
    _make_mod("sglang.srt.layers.dp_attention", {"attn_tp_all_reduce": _Dummy})
    _make_mod(
        "sglang.srt.layers.logits_processor",
        {"LogitsProcessor": _Dummy, "LogitsProcessorOutput": _Dummy},
    )
    _make_mod("sglang.srt.managers")
    _make_mod(
        "sglang.srt.managers.io_struct",
        {
            "AbortReq": _Dummy,
            "BatchTokenIDOutput": _Dummy,
            "ContinueGenerationReqInput": _Dummy,
            "PauseGenerationReqInput": _Dummy,
            "TokenizedGenerateReqInput": _Dummy,
        },
    )
    _make_mod("sglang.srt.managers.req_types", {"FINISH_ABORT": 0})
    _make_mod("sglang.srt.managers.schedule_batch", {"Req": _Dummy})
    _make_mod(
        "sglang.srt.managers.scheduler",
        {
            "allocate_distinct_stream": _Dummy,
            "is_war_barrier_enabled": _Dummy,
            "Scheduler": _Dummy,
        },
    )
    _make_mod("sglang.srt.managers.scheduler_components")
    _make_mod(
        "sglang.srt.managers.scheduler_components.inflight_steps",
        {"InflightStep": _Dummy},
    )
    _make_mod(
        "sglang.srt.managers.scheduler_components.request_list",
        {"IndexedReqList": _Dummy, "ListKind": _Dummy, "move": _Dummy},
    )
    _make_mod("sglang.srt.model_executor")
    _make_mod("sglang.srt.model_executor.model_runner", {"ModelRunner": _Dummy})
    _make_mod("sglang.srt.model_executor.forward_batch_info", {"ForwardBatch": _Dummy})
    _make_mod("sglang.srt.model_executor.runner_utils")
    _make_mod(
        "sglang.srt.model_executor.runner_utils.forward_batch",
        {"set_forward_batch": _Dummy},
    )
    _make_mod(
        "sglang.srt.runtime_context",
        {
            "get_parallel": _Dummy,
            "get_schedule": _Dummy,
            "publish": _Dummy,
            "SpawnRanks": _Dummy,
        },
    )
    _make_mod("sglang.srt.sampling")
    _make_mod("sglang.srt.sampling.sampling_mask", {"SamplingMaskChunk": _Dummy})
    _make_mod("sglang.srt.sampling.sampling_params", {"SamplingParams": _Dummy})
    _make_mod(
        "sglang.srt.server_args",
        {"PortArgs": _Dummy, "ServerArgs": _FakeServerArgs},
    )
    _make_mod(
        "torchtitan.rl.generator.sglang.attention",
        {},
    )
    _make_mod(
        "torchtitan.rl.generator.sglang.attention.attention",
        {"TORCHTITAN_VARLEN_ATTENTION_BACKEND": "torchtitan_varlen"},
    )
    _make_mod(
        "torchtitan.rl.generator.sglang.batch_invariance",
        {"force_trainer_logprobs_for_batch_invariance": _Dummy},
    )
    _make_mod(
        "torchtitan.rl.generator.sglang.registry",
        {
            "CONTEXT_LENGTH_MARGIN": 5,
            "register_to_sglang": _Dummy,
            "TORCHTITAN_CONFIG_PARSER": "torchtitan",
        },
    )

    engine_mod_name = "torchtitan.rl.generator.sglang.engine"
    with patch.dict(sys.modules, stub_modules):
        sys.modules.pop(engine_mod_name, None)
        try:
            engine_mod = importlib.import_module(engine_mod_name)
            SGLangEngine = engine_mod.SGLangEngine

            # Owned speculative keys cannot be set via extra_server_args.
            for key in sorted(DSPINE2_SGLANG_SERVER_ARG_KEYS):
                with pytest.raises(ValueError, match="extra_server_args"):
                    SGLangEngine.Config(extra_server_args={key: "x"})

            dspine_cfg = DSpine2Config(
                draft_model_path="org/DeepSeek-V4.1-Flash-DSpine2-b8",
                num_proposals=8,
            )
            cfg = SGLangEngine.Config(dspine2=dspine_cfg)
            engine = SGLangEngine.__new__(SGLangEngine)
            engine.config = cfg
            engine._dspine2_verifier = DSpine2StaticVerifier(dspine_cfg)

            fake_model = types.SimpleNamespace(
                layers=[types.SimpleNamespace(attention=_Dummy())],
                max_context_length=4096,
            )
            with patch.object(
                engine_mod, "get_cuda_flash_attention_impl", return_value="fa3"
            ), patch.object(engine_mod, "kv_page_size", return_value=16):
                server_args = engine._build_server_args(
                    fake_model,
                    parallelism=InferenceParallelismConfig(
                        tensor_parallel_degree=1, data_parallel_degree=1
                    ),
                    model_path="org/target",
                    max_num_seqs=8,
                    param_dtype="bfloat16",
                    gpu_memory_limit=0.8,
                    max_num_batched_tokens=None,
                    debug=DebugConfig(),
                    mooncake_master_address=None,
                )

            assert server_args.kwargs["speculative_algorithm"] == "DSPINE"
            assert (
                server_args.kwargs["speculative_draft_model_path"]
                == "org/DeepSeek-V4.1-Flash-DSpine2-b8"
            )
            assert server_args.kwargs["speculative_num_steps"] == 1
            assert server_args.kwargs["speculative_eagle_topk"] == 1
            assert server_args.kwargs["speculative_num_draft_tokens"] == 9

            # Engine static verifier entrypoint matches verify_static directly.
            token_ids_BW = torch.tensor(
                [[1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.int64
            )
            parent_ids_BW = torch.tensor(
                [[0, 0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64
            )
            valid_mask_BW = torch.ones((1, 9), dtype=torch.bool)
            logits_BWV = _chain_logits_for_match_count(token_ids_BW, [4], 32)
            res = engine.verify_dspine2_static(
                token_ids_BW, parent_ids_BW, valid_mask_BW, logits_BWV
            )
            assert res.commit_lengths.tolist() == [4]

            engine._dspine2_verifier = None
            with pytest.raises(RuntimeError, match="dspine2"):
                engine.verify_dspine2_static(
                    token_ids_BW, parent_ids_BW, valid_mask_BW, logits_BWV
                )
        finally:
            sys.modules.pop(engine_mod_name, None)
