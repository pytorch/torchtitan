# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU KV offload with real model execution and transfers (up to eight GPUs)."""

import multiprocessing
import os
import time
import traceback
import uuid
from unittest.mock import patch

import pytest
import torch


# GPU KV cache blocks per generator; filler requests cycle through all of them.
_NUM_GPU_BLOCKS = 32


def _generator_worker(
    device_id,
    port,
    hold_sessions,
    block_size,
    commands,
    results,
    rank,
    tp,
    dp,
    ep,
    async_scheduling,
    prefix_match_unit,
):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=device_id,
        MASTER_ADDR="127.0.0.1",
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(tp * dp),
        VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="0",
    )
    if port is not None:
        os.environ["MASTER_PORT"] = str(port)
    try:
        import torch.distributed as dist

        if rank == 0:
            # Bind an OS-picked port and keep the store alive so no other
            # socket can claim MASTER_PORT before init_process_group reuses
            # this server through multi-tenant TCPStore (matches torch_elastic).
            rendezvous_store = dist.TCPStore(
                host_name="127.0.0.1",
                port=0,
                is_master=True,
                multi_tenant=True,
                wait_for_workers=False,
            )
            os.environ["MASTER_PORT"] = str(rendezvous_store.port)
            results.put(("port", rendezvous_store.port))

        from torchtitan.config import DebugConfig, PrecisionConfig

        if prefix_match_unit is None:
            from torchtitan.models.qwen3 import build_model_config
        else:
            from torchtitan.models.qwen3_5 import build_model_config
        from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
        from torchtitan.rl.generator.types import EngineRequest, RequestSampling
        from torchtitan.rl.generator.vllm.config import (
            SimpleCPUKVOffloadConfig,
            VLLMCudaGraphConfig,
        )
        from torchtitan.rl.generator.vllm.engine import VLLMEngine
        from torchtitan.rl.generator.vllm.session_kv_holder import VLLMSessionKVHolder
        from torchtitan.rl.rollout.types import Prompt
        from torchtitan.tools.utils import has_cuda_capability
        from vllm.distributed import cleanup_dist_env_and_memory, get_tp_group
        from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
        parallelism = InferenceParallelismConfig(
            tensor_parallel_degree=tp,
            data_parallel_degree=dp,
            expert_parallel_degree=ep,
        )
        model = build_model_config(
            "debugmodel_moe" if ep > 1 else "debugmodel",
            parallelism=parallelism.to_training(),
            seq_len=2048,
        )
        model.local_compile.regions = []
        engine = VLLMEngine.Config(
            cuda_graph=VLLMCudaGraphConfig(mode="NONE"),
            kv_offload=SimpleCPUKVOffloadConfig(cpu_bytes_per_rank=1 << 30),
            session_kv_holder=(VLLMSessionKVHolder.Config() if hold_sessions else None),
            # Pre-SM90 engines already select 256-token blocks. Exercise that
            # granularity on newer GPUs too, without overriding an owned arg.
            extra_engine_args={
                "async_scheduling": async_scheduling,
                # A small GPU cache, so filler requests can evict a prompt from it:
                # lazy offload saves a block only when it nears eviction.
                "num_gpu_blocks_override": _NUM_GPU_BLOCKS,
                **(
                    {"prefix_match_unit": prefix_match_unit}
                    if prefix_match_unit is not None
                    else {}
                ),
                **(
                    {"block_size": block_size}
                    if block_size is not None and has_cuda_capability(9, 0)
                    else {}
                ),
            },
        ).build(
            model=model,
            parallelism=parallelism,
            model_path="tests/assets/tokenizer",
            max_num_seqs=4,
            max_num_topk_logprobs=0,
            precision=PrecisionConfig(dtype="bfloat16"),
            gpu_memory_limit=0.15,
            max_num_batched_tokens=1024,
            checkpointer=None,
            dist_moe_runtime=None,
            debug=DebugConfig(seed=42),
            reset_kv_cache_on_model_state_dict_load=False,
            model_state_dict_load_mode="cpu_prefetch",
            vision_processor=None,
            mooncake_master_address=None,
            rank=rank,
            generator_name=f"generator-{device_id}",
            output_dir="/tmp",
        )
        assert engine.holds_session_kv == hold_sessions
        # Use real model weights in the normal pinned receive buffers.
        torch.manual_seed(42)
        for tensor in engine.prefetched_model_state_dict.values():
            if tensor.ndim == 1:
                tensor.fill_(1.0)
            else:
                tensor.normal_(mean=0.0, std=0.02)

        def fetch(state_dict):
            with torch.no_grad():
                for name, tensor in state_dict.items():
                    tensor.copy_(engine.prefetched_model_state_dict[name])

        engine.load_model_state_dict(fetch)
        loaded_version = 0

        def load_new_weights(version):
            nonlocal loaded_version
            # Change real weights, not just the version label.
            for tensor in engine.prefetched_model_state_dict.values():
                tensor.mul_(0.75)
            engine.load_model_state_dict(fetch)
            loaded_version = version

        scheduler = engine._engine.engine_core.engine_core.scheduler
        block_size = scheduler.block_size
        if prefix_match_unit is not None:
            assert scheduler.mamba_partial_cache_hit
        results.put(
            ("ready", (block_size, str(torch.cuda.get_device_properties(rank).uuid)))
        )
        num_fillers = 0

        def evict_gpu_prefix_cache():
            """Run filler requests through the whole GPU cache, so every cached
            block is evicted and lazily saved to CPU first."""
            nonlocal num_fillers
            filler_len = min(1024, max_model_len - 2)
            num_requests = _NUM_GPU_BLOCKS * block_size // filler_len + 2
            for _ in range(num_requests):
                num_fillers += 1
                filler = EngineRequest(
                    request_id=f"filler-{num_fillers}-dp{rank // tp}",
                    # A distinct first token per filler, so fillers share no cache
                    # blocks with each other or with the test prompts.
                    prompt=Prompt(
                        token_ids=[1000 + num_fillers % 900] + [1999] * (filler_len - 1)
                    ),
                    sampling=SamplingConfig(temperature=0.0, max_tokens=1, seed=42),
                    group_id=1,
                    routing_session_id="filler",
                    arrival_time=time.time(),
                )
                filler.min_policy_version = loaded_version
                assert engine.add_requests([filler]) == []
                deadline = time.monotonic() + 60
                while engine.has_unfinished_requests():
                    assert time.monotonic() < deadline, "filler failed to drain"
                    engine.step()
                if engine._session_kv_holder is not None:
                    # Fillers must not stay pinned on GPU as a held session.
                    engine._session_kv_holder._release("filler")

        max_model_len = engine._engine.vllm_config.model_config.max_model_len
        while (command := commands.get()) is not None:
            if command == "release":
                pool = scheduler.connector.scheduler_manager.cpu_block_pool
                cached = {
                    b.block_id
                    for b in pool.free_block_queue.get_all_free_blocks()
                    if b.block_hash is not None
                }
                before = len(cached)
                engine.release_sessions(["session-0"], [])
                deadline = time.monotonic() + 60
                while engine.has_unfinished_requests():
                    assert (
                        time.monotonic() < deadline
                    ), "session eviction failed to drain"
                    engine.step()
                assert not engine._session_kv_holder.has_pending_work
                first_blocks = pool.free_block_queue.get_all_free_blocks()[:before]
                assert {b.block_id for b in first_blocks} == cached
                after = len(first_blocks)
                results.put(("released", (before, after)))
                continue
            (
                version,
                prompt,
                clear_local,
                request_id,
                max_tokens,
                force_cold,
                hot_swap_version,
            ) = command
            if version != loaded_version:
                load_new_weights(version)
            if clear_local:
                # Evict the session's prefix from GPU between turns, not session
                # completion.
                if engine._session_kv_holder is not None:
                    engine._session_kv_holder._release("session-0")
                evict_gpu_prefix_cache()
            if force_cold:
                # A cold reference bypasses both cache tiers without changing weights.
                if engine._session_kv_holder is not None:
                    engine._session_kv_holder._release("session-0")
                assert engine._engine.reset_prefix_cache(reset_connector=False)
            request = EngineRequest(
                request_id=request_id,
                prompt=Prompt(token_ids=prompt),
                # Leave room for the uncomputed final token and async scheduling
                # lag beyond a complete block, so reuse proves decode offloading.
                sampling=RequestSampling(
                    temperature=0.0,
                    max_tokens=max_tokens,
                    stop_token_ids=[],
                    num_topk_logprobs=0,
                    seed=42,
                ),
                group_id=0,
                routing_session_id="session-0",
                arrival_time=time.time(),
            )
            # The group starts under the loaded weights; a hot swap keeps its pin.
            request.min_policy_version = version
            # Idle DP replicas still participate in EP forwards and global progress.
            assert engine.add_requests([request] if prompt is not None else []) == []
            scheduler = engine._engine.engine_core.engine_core.scheduler
            if force_cold:
                for active in scheduler.requests.values():
                    active.prefix_cache_hit_limit = 0
            if tp > 1 and prompt is not None:
                local_id = scheduler.shared_to_local_request_ids[request_id]
                ids = [None] * tp
                dist.all_gather_object(ids, local_id, group=get_tp_group().cpu_group)
                assert len(set(ids)) == tp and request_id not in ids
            finished = []
            num_tail_saves = 0
            no_forward = ActiveKVConnector.no_forward

            def track_no_forward(connector, scheduler_output):
                nonlocal num_tail_saves
                assert scheduler_output.total_num_scheduled_tokens == 0
                metadata = scheduler_output.kv_connector_metadata
                num_tail_saves += int(metadata.store_event >= 0)
                return no_forward(connector, scheduler_output)

            deadline = time.monotonic() + 60
            # Keep stepping background transfers through the same engine contract
            # used by EngineLoop, including after the last request output finishes.
            with patch.object(
                ActiveKVConnector,
                "no_forward",
                autospec=True,
                side_effect=track_no_forward,
            ):
                while engine.has_unfinished_requests():
                    assert time.monotonic() < deadline, "KV transfer failed to drain"
                    finished.extend(engine.step())
                    if hot_swap_version is not None:
                        # Every rank loads after the same step, while the request
                        # is still running and its saves may be in flight.
                        load_new_weights(hot_swap_version)
                        hot_swap_version = None
            if prefix_match_unit is not None:
                assert not scheduler.connector.has_pending_push_work()
                assert all(
                    block.ref_cnt == 0
                    for block in scheduler.kv_cache_manager.block_pool.blocks
                    if not block.is_null
                )
            if engine._coordinate_kv_offload:
                assert not scheduler.shared_to_local_request_ids
            if prompt is None:
                results.put(("idle", None))
                continue
            assert len(finished) == 1
            if hold_sessions:
                assert engine._session_kv_holder.num_sessions == 1
                held = engine._session_kv_holder._held["session-0"]
                assert held and all(block.ref_cnt > 0 for block in held)
            output = finished[0]
            results.put(
                (
                    "output",
                    (
                        output.token_ids,
                        output.token_logprobs,
                        output.metrics_inputs.num_cached_tokens,
                        num_tail_saves,
                    ),
                )
            )
        engine.shutdown()
        engine._engine.engine_core.shutdown()
        cleanup_dist_env_and_memory()
    except BaseException:
        results.put(("error", traceback.format_exc()))
        raise


@pytest.mark.multi_gpu
@pytest.mark.parametrize(
    "save_decode_cache, hold_sessions, block_size, tp, dp, ep, async_scheduling, prefix_match_unit",
    [
        pytest.param(
            True,
            False,
            256,
            1,
            1,
            1,
            True,
            32,
            id="cpu-hybrid-tail",
        ),
        pytest.param(
            True,
            True,
            256,
            2,
            1,
            1,
            True,
            None,
            id="cpu-tp2-session",
        ),
        pytest.param(
            True,
            False,
            256,
            2,
            1,
            1,
            False,
            32,
            id="cpu-hybrid-tail-tp2",
        ),
        pytest.param(
            True,
            False,
            None,
            2,
            2,
            4,
            True,
            None,
            id="cpu-tp2-dp2-ep4",
        ),
    ],
)
def test_cpu_kv_and_weight_version_isolation(
    tmp_path,
    monkeypatch,
    save_decode_cache,
    hold_sessions,
    block_size,
    tp,
    dp,
    ep,
    async_scheduling,
    prefix_match_unit,
):
    # Spawned workers import PyTorch with a connector-compatible allocator.
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    world_size = tp * dp
    assert torch.cuda.device_count() >= 2 * world_size
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    device_ids = (
        [device.strip() for device in visible_devices.split(",")]
        if visible_devices is not None
        else [str(i) for i in range(2 * world_size)]
    )
    context = multiprocessing.get_context("spawn")
    processes = []
    try:
        queues = []
        block_sizes = []
        for gpu in range(2):
            rank_queues = []
            instance_port = None
            for rank in range(world_size):
                commands, results = context.Queue(), context.Queue()
                process = context.Process(
                    target=_generator_worker,
                    args=(
                        ",".join(device_ids[gpu * world_size : (gpu + 1) * world_size]),
                        instance_port,
                        hold_sessions,
                        block_size,
                        commands,
                        results,
                        rank,
                        tp,
                        dp,
                        ep,
                        async_scheduling,
                        prefix_match_unit,
                    ),
                )
                process.start()
                processes.append(process)
                rank_queues.append((commands, results))
                if rank == 0:
                    kind, instance_port = results.get(timeout=300)
                    assert kind == "port", instance_port
            queues.append(rank_queues)
            for rank, (_, results) in enumerate(rank_queues):
                kind, payload = results.get(timeout=300)
                assert kind == "ready", payload
                resolved_block_size, device_uuid = payload
                assert device_uuid == str(
                    torch.cuda.get_device_properties(gpu * world_size + rank).uuid
                )
                if block_size is not None and prefix_match_unit is None:
                    assert resolved_block_size == block_size
                block_sizes.append(resolved_block_size)

        assert block_sizes[0] == block_sizes[1]
        cache_block_size = block_sizes[0]

        tail_saves_without_forward = []

        def generate(
            gpu,
            version,
            prompt,
            clear_local=False,
            target_dp=0,
            background_prompt=None,
            force_cold=False,
            hot_swap_version=None,
        ):
            request_id = uuid.uuid4().hex
            prompts = {target_dp: prompt}
            if background_prompt is not None:
                prompts[1 - target_dp] = background_prompt
            for rank, (commands, _) in enumerate(queues[gpu]):
                dp_rank = rank // tp
                commands.put(
                    (
                        version,
                        prompts.get(dp_rank),
                        clear_local,
                        f"{request_id}-dp{dp_rank}",
                        (
                            1
                            if prefix_match_unit is not None
                            else max(48, cache_block_size + 2)
                        )
                        + (64 if dp_rank != target_dp else 0),
                        force_cold,
                        hot_swap_version,
                    )
                )
            outputs = {}
            for rank, (_, results) in enumerate(queues[gpu]):
                dp_rank = rank // tp
                kind, payload = results.get(timeout=90)
                assert kind == ("output" if dp_rank in prompts else "idle"), payload
                if kind == "output":
                    if dp_rank in outputs:
                        assert payload == outputs[dp_rank]
                    outputs[dp_rank] = payload
            tail_saves_without_forward.append(outputs[target_dp][3])
            return outputs[target_dp]

        prompt = list(range(100, 100 + max(512, 2 * cache_block_size)))
        if prefix_match_unit is not None:
            # End prefill at a hash boundary inside a physical block, then
            # finish after one sample, so a tail can save on an idle step.
            prompt += [42] * prefix_match_unit
        # Recomputing the last prompt token limits a repeated prompt's hit
        # to the preceding full block.
        cached_prompt_tokens = (len(prompt) - 1) // cache_block_size * cache_block_size
        first = generate(0, 0, prompt)
        assert first[2] == 0

        # Local offload must reload on the same DP replica.
        consumer = 0
        consumer_dp = 0
        assert generate(1, 0, prompt)[2] == 0
        next_turn = prompt + first[0] + [42, 43]
        continued = generate(
            consumer, 0, next_turn, clear_local=True, target_dp=consumer_dp
        )
        if prefix_match_unit is not None:
            # SimpleCPU saves confirmed GPU cache blocks; a hybrid tail
            # need not be present in every cache group.
            minimum = cached_prompt_tokens
            assert continued[2] >= minimum
        elif save_decode_cache:
            assert continued[2] >= len(prompt) + cache_block_size
        else:
            assert cached_prompt_tokens <= continued[2] <= len(prompt)

        # Compare the cached continuation against an uncached reference.
        cold = generate(consumer, 0, next_turn, target_dp=consumer_dp, force_cold=True)
        assert cold[2] == 0
        assert continued[0] == cold[0]
        torch.testing.assert_close(
            torch.tensor(continued[1]), torch.tensor(cold[1]), atol=0.02, rtol=0
        )
        shared = generate(consumer, 0, prompt, clear_local=True, target_dp=consumer_dp)
        assert shared[2] >= cached_prompt_tokens
        assert shared[0] == first[0]
        torch.testing.assert_close(
            torch.tensor(shared[1]), torch.tensor(first[1]), atol=0.02, rtol=0
        )

        updated = generate(consumer, 1, prompt, target_dp=consumer_dp)
        assert updated[2] == 0, "old policy KV must not match after a weight update"
        assert updated[1] != first[1], "the test must actually change model weights"
        # Updating one generator must not invalidate another's old-policy KV.
        old = generate(1, 0, prompt, clear_local=True)
        assert old[2] >= cached_prompt_tokens
        assert old[0] == first[0]
        # Hot swap: load weights while a request runs and its saves may be in
        # flight. Its group keeps the pinned salt, so after GPU eviction the
        # group's next request still reloads the prefix from CPU.
        swap_prompt = [token + 1 for token in prompt]
        generate(consumer, 1, swap_prompt, target_dp=consumer_dp, hot_swap_version=2)
        reused = generate(
            consumer, 1, swap_prompt, clear_local=True, target_dp=consumer_dp
        )
        assert reused[2] >= cached_prompt_tokens
        if prefix_match_unit is not None:
            assert (
                sum(tail_saves_without_forward) > 0
            ), "must exercise a finish-time save without forward"
        print(
            f"SimpleCPU cached tokens: cold={first[2]}, shared={shared[2]}, "
            f"next_turn={continued[2]}, new_policy={updated[2]}, old_policy={old[2]}"
        )
        if dp > 1:
            # Both DP replicas work concurrently, then DP0 drains outputs and
            # saves while DP1 is still decoding through EP collectives.
            generate(0, 1, [51] + prompt, background_prompt=[52] + prompt)
        if hold_sessions:
            for rank_queues in queues:
                for commands, _ in rank_queues:
                    commands.put("release")
            released = []
            for rank_queues in queues:
                for _, results in rank_queues:
                    kind, payload = results.get(timeout=90)
                    assert kind == "released", payload
                    released.append(payload)
            before = sum(item[0] for item in released)
            after = sum(item[1] for item in released)
            assert before > 0
            print(f"Session release: SimpleCPU, cached before={before}, after={after}")
        for rank_queues in queues:
            for commands, _ in rank_queues:
                commands.put(None)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
