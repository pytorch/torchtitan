# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from batch_invariant_ops import enable_batch_invariant_mode
from torchtitan.components.checkpointer import CheckpointManager

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.batch_invariant import (
    is_in_batch_invariant_mode,
    set_batch_invariance,
)
from torchtitan.models.qwen3_5 import build_model_config
from torchtitan.rl.generator.attention import gdn as paged_gdn
from torchtitan.rl.generator.vllm import registry
from torchtitan.rl.generator.vllm.attention import gdn
from torchtitan.rl.generator.vllm.attention.linear_attention import (
    LinearAttentionExecutionPath,
    TorchTitanLinearAttentionMetadata,
)
from torchtitan.rl.generator.vllm.batch_invariance import (
    force_trainer_logprobs_for_batch_invariance,
)
from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)

MODEL_ENV = "TORCHTITAN_QWEN3_5_0_8B_HF_PATH"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize(
    "batch_invariant, num_speculative_tokens",
    [(False, 0), (True, 0), (False, 3)],
    ids=["regular", "batch-invariant", "drafts"],
)
def test_gdn_full_runner_matches_eager(
    tmp_path: Path, batch_invariant: bool, num_speculative_tokens: int
) -> None:
    model = os.environ.get(MODEL_ENV)
    if not model:
        pytest.skip(f"set {MODEL_ENV} to a local Qwen3.5-0.8B checkpoint")
    assert Path(model).is_dir(), model
    root = Path(__file__).resolve().parents[4]
    # Set import-time options before the child interpreter starts.
    env = {
        **os.environ,
        "PYTHONPATH": str(root),
        MODEL_ENV: str(Path(model).resolve()),
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1",
        "HF_HUB_OFFLINE": "1",
    }
    results = []
    for mode in ("eager", "full", "decode_only"):
        output = tmp_path / f"{mode}.json"
        command = [sys.executable]
        command += "-m torch.distributed.run --standalone --nproc-per-node=1".split()
        command += [
            str(Path(__file__).resolve()),
            mode,
            str(output),
            str(int(batch_invariant)),
            str(num_speculative_tokens),
        ]
        log_path = output.with_suffix(".log")
        with log_path.open("w") as log:
            completed = subprocess.run(
                command,
                check=False,
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if completed.returncode:
            pytest.fail(
                f"{mode} subprocess exited with {completed.returncode}:\n"
                + "\n".join(log_path.read_text(errors="replace").splitlines()[-120:]),
                pytrace=False,
            )
        results.append(json.loads(output.read_text()))
    eager, full, decode_only = results
    # Real packed recurrence ran eagerly and was captured for FULL replay.
    assert [False, "PACKED"] in eager["recurrent_calls"]
    assert [True, "PACKED"] in full["recurrent_calls"]
    assert eager["outputs"].keys() == full["outputs"].keys()
    # Bitwise, drafts included: M-invariant GEMMs (run_engine) keep FULL's padding from changing
    # real rows, so the target and the drafter match eager, and so do the accepted drafts.
    mismatches = {}
    for request_id, eager_output in eager["outputs"].items():
        full_output = full["outputs"][request_id]
        if eager_output != full_output:
            mismatches[request_id] = {
                "token_ids": (eager_output["token_ids"], full_output["token_ids"]),
                "cumulative_logprob": (
                    eager_output["cumulative_logprob"],
                    full_output["cumulative_logprob"],
                ),
                "first_logprobs_difference": next(
                    (
                        index
                        for index, (eager_step, full_step) in enumerate(
                            zip(
                                eager_output["logprobs"],
                                full_output["logprobs"],
                                strict=True,
                            )
                        )
                        if eager_step != full_step
                    ),
                    None,
                ),
            }
    if mismatches:
        pytest.fail(f"eager/FULL completion mismatches: {mismatches}", pytrace=False)
    assert eager["states"] == full["states"]
    # FULL_DECODE_ONLY replays decode graphs on the single-token path and runs every
    # other step eagerly.
    assert decode_only["outputs"] == eager["outputs"]
    assert decode_only["states"] == eager["states"]
    decode_replays = [
        step for step in decode_only["dispatch"] if step["mode"] == "FULL"
    ]
    assert decode_replays
    decode_path = "VERIFY" if num_speculative_tokens else "SINGLE_TOKEN"
    assert all(
        step["uniform"] and step["path"] == decode_path for step in decode_replays
    )
    assert any(
        step["kind"] == "mixed" and step["mode"] == "NONE"
        for step in decode_only["dispatch"]
    )
    assert all(step["mode"] == "NONE" for step in eager["dispatch"])
    replayed = [step for step in full["dispatch"] if step["mode"] == "FULL"]
    if num_speculative_tokens:
        # With drafts the path follows the rows: any step with a prefill row is packed.
        assert all(
            (step["path"] == "PACKED") == (step["kind"] != "verify")
            for step in replayed
        )
        assert all(step["path"] == "VERIFY" for step in replayed if step["uniform"])
    else:
        # The builder follows the replayed graph: packed for a mixed graph wider than 1 token.
        assert all(
            (step["path"] == "PACKED")
            == (not step["uniform"] and step["num_tokens"] > 1)
            for step in replayed
        )
    kinds = {step["kind"] for step in replayed}
    if kinds != {"prefill", "mixed", "verify" if num_speculative_tokens else "decode"}:
        dispatch_summary = [
            (step["kind"], step["mode"], step["actual"], step["num_tokens"])
            for step in full["dispatch"]
        ]
        pytest.fail(
            f"FULL replay kinds {kinds}; dispatch: {dispatch_summary}", pytrace=False
        )
    assert {
        step["uniform"] for step in replayed if step["num_tokens"] > step["actual"]
    } == {False, True}
    assert any(
        step["mode"] == "NONE" and step["actual"] > 128 for step in full["dispatch"]
    )
    assert len({tuple(step["slots"]) for step in replayed}) > 1
    if num_speculative_tokens:
        # A verify row resumed after accepting drafts, so it read its state past slot 0.
        assert any(
            max(step["accepted"]) > 1 for step in replayed if step["path"] == "VERIFY"
        )
        # Start-up captured the drafter's graphs, so draft steps replay them.
        assert full["num_drafter_graphs"] > 0
        return
    single_token = [step for step in replayed if step["path"] == "SINGLE_TOKEN"]
    # A fresh 1-token prompt alone replays the 1-token mixed graph.
    assert any(step["initial"] == [False] for step in single_token)
    # A fresh 1-token prompt beside a decode is no decode batch to vLLM: the 2-token
    # mixed graph, packed path.
    assert any(
        step["kind"] == "decode"
        and step["path"] == "PACKED"
        and set(step["initial"]) == {False, True}
        for step in replayed
    )


@pytest.mark.parametrize(
    "batch_invariant", [False, True], ids=["regular", "batch-invariant"]
)
def test_single_token_reused_state_capture(monkeypatch, batch_invariant: bool) -> None:
    monkeypatch.setattr(gdn, "is_in_batch_invariant_mode", lambda: batch_invariant)
    monkeypatch.setattr(
        paged_gdn, "is_in_batch_invariant_mode", lambda: batch_invariant
    )
    torch.manual_seed(42)
    device = torch.device("cuda")
    # Qwen3.5-0.8B's local TP=1 shapes, with padding between physical slots.
    shapes = ((3, 6144), (16, 128, 128))
    state_indices = torch.zeros(4, device=device, dtype=torch.int32)
    has_initial_state = torch.zeros(4, device=device, dtype=torch.bool)
    metadata = TorchTitanLinearAttentionMetadata(
        execution_path=LinearAttentionExecutionPath.SINGLE_TOKEN,
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=4,
        num_decode_tokens=4,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=4,
        non_spec_query_start_loc=torch.arange(5, device=device, dtype=torch.int32),
        non_spec_state_indices_tensor=state_indices,
        has_initial_state=has_initial_state,
        state_block_column=torch.zeros(4, 1, device=device, dtype=torch.long),
    )
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={"gdn": metadata}, slot_mapping={}
    )
    layer = gdn.VLLMInnerGDN.__new__(gdn.VLLMInnerGDN)
    torch.nn.Module.__init__(layer)
    layer.prefix = "gdn"
    layer.num_speculative_tokens = 0
    layer.local_num_k_heads = layer.local_num_v_heads = 16
    layer.head_k_dim = layer.head_v_dim = 128
    pools = [
        torch.randn(6, torch.Size(shape).numel() + 128, device=device, dtype=dtype)
        for shape, dtype in zip(shapes, (torch.bfloat16, torch.float32))
    ]

    def cache_views(storage):
        return tuple(
            pool[:, : torch.Size(shape).numel()].view(6, *shape)
            for pool, shape in zip(storage, shapes)
        )

    layer.kv_cache = cache_views(pools)
    inputs = torch.randn(4, 6144, device=device, dtype=torch.bfloat16)
    weight = torch.randn(6144, 4, device=device, dtype=torch.bfloat16)
    a, b = torch.randn(2, 4, 16, device=device)
    A_log, bias = torch.randn(2, 16, device=device)

    def forward():
        return layer._forward(inputs, a, b, weight, None, A_log, bias)

    def without_mask(kernel):
        def resumed(*args, has_initial_state=None, **kwargs):
            return kernel(*args, **kwargs)

        return resumed

    with torch.inference_mode(), override_forward_context(context):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = forward()
        # The first replay occupies both slots. Later requests reuse dirty slots,
        # alone and beside a continuing request, without changing the graph key.
        for slots, initial in (
            ([1, 2], [True, True]),
            ([2], [False]),
            ([1, 2], [True, False]),
            ([1, 2], [False, True]),
        ):
            before = [pool.clone() for pool in pools]
            reference = [pool.clone() for pool in pools]
            for slot, has_state in zip(slots, initial):
                if not has_state:
                    for state, clean in zip(layer.kv_cache, cache_views(reference)):
                        state[slot].fill_(float("nan"))
                        clean[slot].zero_()
            layer.kv_cache = cache_views(reference)
            # Explicitly clean history is the initialization oracle, independent
            # of both the mask implementation and eager-vs-graph agreement.
            state_indices.copy_(
                torch.tensor(slots + [0] * (4 - len(slots)), device=device)
            )
            # Bypass mask handling in the already-clean reference, so an
            # accidental reset of continuing slots cannot affect both sides.
            with monkeypatch.context() as unmasked:
                for module, name in (
                    (gdn, "causal_conv1d_decode"),
                    (gdn, "recurrent_gdn_decode"),
                    (paged_gdn, "recurrent_gdn"),
                ):
                    unmasked.setattr(module, name, without_mask(getattr(module, name)))
                expected = forward()
            layer.kv_cache = cache_views(pools)
            has_initial_state.copy_(
                torch.tensor(initial + [False] * (4 - len(slots)), device=device)
            )
            # Both repeated null slots and a negative sentinel must skip writes.
            state_indices[3] = -1
            # NaN catches a null row the decode kernel leaves unwritten.
            output.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            assert not output[len(slots) :].count_nonzero()
            for actual, clean, untouched in zip(pools, reference, before):
                assert torch.equal(actual.view(torch.uint8), clean.view(torch.uint8))
                unused = [slot for slot in range(6) if slot not in slots]
                assert torch.equal(actual[unused], untouched[unused])
                assert torch.equal(actual[:, -128:], untouched[:, -128:])


def run_engine(
    mode: str, output: Path, batch_invariant: bool, num_speculative_tokens: int
) -> None:
    assert int(os.environ["WORLD_SIZE"]) == 1
    # Eager runs the real token count, while FULL replay pads it up to a capture
    # size (e.g. 88 -> 128). cuBLAS may choose a different GEMM kernel for the
    # padded M and change the real rows bitwise, so both parametrizations need
    # M-invariant ATen GEMMs for exact eager/FULL parity. This only overrides the
    # ATen ops; the regular case still runs the regular GDN kernels.
    enable_batch_invariant_mode()
    set_batch_invariance(batch_invariant)
    if batch_invariant:
        force_trainer_logprobs_for_batch_invariance()
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(42)
    drafts = num_speculative_tokens > 0
    recurrent_calls = []
    kernel_name = "recurrent_gdn" if batch_invariant else "paged_chunk_gdn"
    original_recurrent = getattr(paged_gdn, kernel_name)

    def recurrent(*args, **kwargs):
        metadata = next(
            metadata
            for metadata in get_forward_context().attn_metadata.values()
            if isinstance(metadata, TorchTitanLinearAttentionMetadata)
        )
        recurrent_calls.append(
            [torch.cuda.is_current_stream_capturing(), metadata.execution_path.name]
        )
        return original_recurrent(*args, **kwargs)

    setattr(paged_gdn, kernel_name, recurrent)
    model = os.environ[MODEL_ENV]
    model_config = build_model_config(
        "0.8B", seq_len=256, attn_backend="varlen", parallelism=ParallelismConfig()
    )
    model_config.local_compile.regions = []
    registry.register_to_vllm(
        model_config,
        parallelism=registry.InferenceParallelismConfig(tensor_parallel_degree=1),
        precision=PrecisionConfig(),
        checkpointer_config=CheckpointManager.Config(
            initial_load_in_hf=True, initial_load_path=model
        ),
        model_state_dict_load_mode="cpu_prefetch",
    )
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=model,
            config_format=registry.TORCHTITAN_CONFIG_FORMAT,
            dtype="bfloat16",
            worker_cls=registry.TORCHTITAN_WORKER_CLS,
            distributed_executor_backend="external_launcher",
            tensor_parallel_size=1,
            enforce_eager=mode == "eager",
            attention_config={"backend": "CUSTOM"},
            # Qwen3.5-0.8B's checkpoint has one MTP layer.
            speculative_config=(
                {
                    "method": registry.TORCHTITAN_MTP_METHOD,
                    "num_speculative_tokens": num_speculative_tokens,
                    "attention_backend": "CUSTOM",
                }
                if drafts
                else None
            ),
            compilation_config={
                "mode": 0,
                "cudagraph_mode": {
                    "eager": "NONE",
                    "full": "FULL",
                    "decode_only": "FULL_DECODE_ONLY",
                }[mode],
                "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 64, 128],
                "decode_cudagraph_capture_request_sizes": [1, 2, 4],
                "cudagraph_num_of_warmups": 1,
            },
            max_model_len=256,
            max_num_seqs=4,
            max_num_batched_tokens=256,
            # PyTorch's FA2 paged-KV kernel on A10G requires 256-token pages.
            # Room for all four sequences at once. Without drafts: 1 KV block + 1 state block in each
            # of the 3 GDN groups, 4 x 4 = 16 of 32. With 3 drafts, 1 + 3 state blocks per group:
            # 4 x 13 = 52, plus the null block, of 64.
            block_size=256,
            num_gpu_blocks_override=64 if drafts else 32,
            gpu_memory_utilization=0.25,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            async_scheduling=False,
            seed=42,
            disable_log_stats=True,
        )
    )
    result = {
        "outputs": {},
        "states": [],
        "dispatch": [],
        "recurrent_calls": recurrent_calls,
        "num_drafter_graphs": 0,
    }

    def instrument(worker):
        runner = worker.model_runner
        assert is_in_batch_invariant_mode() == batch_invariant
        layers = {
            name: layer
            for name, layer in runner.compilation_config.static_forward_context.items()
            if isinstance(layer, gdn.VLLMInnerGDN)
        }
        assert layers
        with torch.inference_mode():
            for layer in layers.values():
                for state in layer.kv_cache:
                    state.zero_()
        if drafts:
            result["num_drafter_graphs"] = len(
                runner.speculator.decode_cudagraph_manager.graphs
            )
            draft, target = runner.speculator.model, runner.model.model
            assert (
                draft.model.embed_tokens.weight.data_ptr()
                == target.tok_embeddings.weight.data_ptr()
            )
            assert draft.lm_head.weight.data_ptr() == target.lm_head.weight.data_ptr()
        # A step calls prepare_attn, then runs eagerly or replays one FULL graph.
        step = {}
        prepare_attn = runner.model_state.prepare_attn

        def record_prepare_attn(input_batch, cudagraph_mode, *args, **kwargs):
            metadata = prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)
            step.update(
                offsets=input_batch.query_start_loc_np.tolist(),
                requests=list(input_batch.req_ids),
                mode=cudagraph_mode.name,
                metadata=metadata,
                num_tokens=input_batch.num_tokens_after_padding,
                replays=[],
            )
            return metadata

        runner.model_state.prepare_attn = record_prepare_attn
        run_fullgraph = runner.cudagraph_manager.run_fullgraph

        def record_replay(descriptor):
            step["replays"].append(descriptor)
            return run_fullgraph(descriptor)

        runner.cudagraph_manager.run_fullgraph = record_replay
        execute_model = runner.execute_model

        def record_step(*args, **kwargs):
            step.clear()
            value = execute_model(*args, **kwargs)
            if not step:
                return value
            requests, metadata = step["requests"], step["metadata"]
            first = metadata[next(iter(layers))]
            offsets = step["offsets"][: len(requests) + 1]
            if drafts:
                prefills = (first.prefill_state_indices[: len(requests)] > 0).tolist()
            else:
                prefills = [end - start > 1 for start, end in zip(offsets, offsets[1:])]
            kind = "prefill" if all(prefills) else ("verify" if drafts else "decode")
            if any(prefills) and not all(prefills):
                kind = "mixed"
            assert step["mode"] in ("NONE", "FULL")
            assert len(step["replays"]) == int(step["mode"] == "FULL")
            uniform, num_tokens = None, step["num_tokens"]
            if step["replays"]:
                (graph,) = step["replays"]
                uniform = graph.uniform_token_count is not None
                num_tokens = graph.num_tokens
            hashes = {}
            for name, layer in layers.items():
                if drafts:
                    # Verify-kernel rows hold 1 + k slots, prefill-kernel rows one.
                    row_slots = torch.cat(
                        [
                            metadata[name].spec_state_indices_tensor[: len(requests)],
                            metadata[name].prefill_state_indices[: len(requests), None],
                        ],
                        dim=1,
                    ).cpu()
                    assert (row_slots > 0).any(dim=1).all()
                    slots = row_slots[row_slots > 0].tolist()
                else:
                    slots = (
                        metadata[name]
                        .non_spec_state_indices_tensor.cpu()
                        .tolist()[: len(requests)]
                    )
                    assert all(slot > 0 for slot in slots)
                hashes[name] = []
                for state in layer.kv_cache:
                    raw = state[slots].view(torch.uint8).cpu().numpy().tobytes()
                    hashes[name].append(hashlib.sha256(raw).hexdigest())
            result["states"].append([requests, offsets, hashes])
            result["dispatch"].append(
                dict(
                    num_tokens=num_tokens,
                    uniform=uniform,
                    mode=step["mode"],
                    slots=slots,
                    kind=kind,
                    actual=offsets[-1],
                    path=first.execution_path.name,
                    initial=first.has_initial_state.cpu().tolist()[: len(requests)],
                    accepted=(
                        first.num_accepted_tokens.cpu().tolist()[: len(requests)]
                        if drafts
                        else []
                    ),
                )
            )
            return value

        runner.execute_model = record_step

    engine.collective_rpc(instrument)
    sampling = SamplingParams(
        temperature=0.0, max_tokens=8, ignore_eos=True, seed=42, logprobs=5
    )
    base = engine.renderer.tokenizer.encode(
        "Explain physics.", add_special_tokens=False
    )
    # Then fresh 1-token prompts: one alone, then one that arrives while another runs. With drafts,
    # vLLM pads that second one with placeholder drafts, which GDN can't run (VLLMEngine.add_requests
    # rejects 1-token prompts with drafts; this test drives vLLM's LLMEngine directly).
    waves = [([11, 17, 23, 37], 4), ([129], 1), ([9, 13, 29, 41], 3), ([1], 1)]
    if not drafts:
        waves.append(([1, 1], 1))
    for wave, (lengths, initial_count) in enumerate(waves):
        prompts = engine.renderer.render_cmpl(
            [{"prompt_token_ids": (base * length)[:length]} for length in lengths]
        )
        for index, prompt in enumerate(prompts[:initial_count]):
            engine.add_request(f"{wave}-{index}", prompt, sampling)
        step = 0
        while engine.has_unfinished_requests():
            if step == 2:
                for index in range(initial_count, len(prompts)):
                    engine.add_request(f"{wave}-{index}", prompts[index], sampling)
            for request in engine.step():
                if request.finished:
                    completion = request.outputs[0]
                    assert len(completion.token_ids) == 8
                    assert completion.logprobs is not None
                    result["outputs"][request.request_id] = asdict(completion)
            step += 1
    assert len(result["outputs"]) == sum(len(lengths) for lengths, _ in waves)
    output.write_text(json.dumps(result, allow_nan=False))
    engine.model_executor.shutdown()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    run_engine(sys.argv[1], Path(sys.argv[2]), bool(int(sys.argv[3])), int(sys.argv[4]))
