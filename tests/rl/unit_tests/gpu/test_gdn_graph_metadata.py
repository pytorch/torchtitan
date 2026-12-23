# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import fields, replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from torchtitan.rl.generator.attention import gdn as paged_gdn
from torchtitan.rl.generator.vllm.attention import gdn, kda, linear_attention
from torchtitan.rl.generator.vllm.attention.linear_attention import (
    LinearAttentionExecutionPath,
    TorchTitanLinearAttentionMetadata,
    TorchTitanLinearAttentionMetadataBuilder,
)
from torchtitan.rl.generator.vllm.worker import TorchTitanCudaGraphManager
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
    SchedulerConfig,
    VllmConfig,
)
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu import cudagraph_utils


def _graph_manager(
    monkeypatch, config: VllmConfig, graph_mode: CUDAGraphMode
) -> TorchTitanCudaGraphManager:
    """A manager on CPU, marked captured so ``dispatch`` returns graphs."""
    # vLLM's manager reads its pipeline stage; these tests set up no process groups.
    monkeypatch.setattr(
        cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    max_num_seqs = config.scheduler_config.max_num_seqs
    # vLLM's manager drops capture sizes above max_num_seqs * max_model_len.
    config.model_config = SimpleNamespace(max_model_len=16)
    manager = TorchTitanCudaGraphManager(
        config, torch.device("cpu"), graph_mode, decode_query_lens={1: max_num_seqs}
    )
    manager._graphs_captured = True
    return manager


@pytest.mark.parametrize(
    "graph_mode",
    [CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY],
)
def test_gdn_supports_eager_and_full_decode_only_modes(monkeypatch, graph_mode):
    config = VllmConfig()
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=graph_mode,
        prefill_cudagraph_capture_token_sizes=[1, 2],
        decode_cudagraph_capture_request_sizes=[1, 2],
        max_cudagraph_capture_size=2,
        cudagraph_num_of_warmups=1,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=16,
        max_num_seqs=2,
        max_num_batched_tokens=2,
        is_encoder_decoder=False,
    )
    spec = MambaSpec(
        block_size=8,
        shapes=((3, 512), (2, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )

    _linear_builder(config, spec)

    manager = _graph_manager(monkeypatch, config, graph_mode)
    decode_mode = manager.dispatch(1, 1, 1, num_active_loras=0).cg_mode
    prefill_mode = manager.dispatch(1, 2, None, num_active_loras=0).cg_mode
    expected_decode = (
        CUDAGraphMode.FULL
        if graph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        else CUDAGraphMode.NONE
    )
    assert (decode_mode, prefill_mode) == (expected_decode, CUDAGraphMode.NONE)


@pytest.mark.parametrize(
    "data_parallel_size,batch_invariant,expected",
    [
        (2, False, AttentionCGSupport.ALWAYS),
        (2, True, AttentionCGSupport.UNIFORM_BATCH),
        (1, True, AttentionCGSupport.ALWAYS),
    ],
)
def test_dp_support_level(monkeypatch, data_parallel_size, batch_invariant, expected):
    config = VllmConfig()
    config.parallel_config.data_parallel_size = data_parallel_size
    monkeypatch.setattr(
        linear_attention, "is_in_batch_invariant_mode", lambda: batch_invariant
    )
    support = TorchTitanLinearAttentionMetadataBuilder.get_cudagraph_support(
        config, None
    )
    assert support == expected


def test_full_metadata_and_native_dispatch_variants(monkeypatch):
    config = VllmConfig()
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL,
        prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8],
        decode_cudagraph_capture_request_sizes=[1, 2],
        max_cudagraph_capture_size=8,
        cudagraph_num_of_warmups=1,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=16,
        max_num_seqs=2,
        max_num_batched_tokens=8,
        is_encoder_decoder=False,
    )
    config.cache_config.enable_prefix_caching = True
    manager = _graph_manager(monkeypatch, config, CUDAGraphMode.FULL)
    decode = manager.dispatch(2, 2, 1, num_active_loras=0)
    packed = manager.dispatch(2, 2, None, num_active_loras=0)
    assert decode.cg_mode == packed.cg_mode == CUDAGraphMode.FULL
    assert decode.uniform_token_count == 1 and packed.uniform_token_count is None
    # Every captured graph is reachable: decode graphs for decodes, mixed for the rest.
    for descriptor in manager._capture_descs[CUDAGraphMode.FULL]:
        assert (
            manager.dispatch(
                descriptor.num_reqs,
                descriptor.num_tokens,
                descriptor.uniform_token_count,
                num_active_loras=0,
            )
            == descriptor
        )
    assert manager.dispatch(2, 9, None, num_active_loras=0).cg_mode == (
        CUDAGraphMode.NONE
    )

    spec = MambaSpec(
        block_size=8,
        shapes=((3, 512), (2, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    builder = _linear_builder(config, spec)
    offsets = torch.tensor([0, 1, 2], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=offsets,
        query_start_loc_cpu=offsets,
        seq_lens=torch.tensor([1, 3], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=4,
        max_seq_len=3,
        block_table_tensor=torch.tensor([[1], [2]], dtype=torch.int32),
        slot_mapping=torch.zeros(4, dtype=torch.int64),
    )
    captured = builder.build_for_cudagraph_capture(common)
    assert isinstance(captured, GDNAttentionMetadata)
    # Native splits stay truthful; the graph key keeps this general dummy packed.
    assert captured.execution_path is LinearAttentionExecutionPath.PACKED
    assert captured.num_prefills == 0 and captured.num_decodes == 2
    assert captured.num_decode_tokens == 4 and captured.num_prefill_tokens == 0
    assert captured.has_initial_state is not None
    assert not captured.non_spec_state_indices_tensor.any()
    assert not captured.decode_state_indices.any()
    assert not captured.prefill_state_indices.any()
    assert captured.spec_sequence_masks is None and captured.chunk_indices is None
    assert common.block_table_tensor.tolist() == [[1], [2]]
    actual = builder.build(0, common)
    for name in (
        "non_spec_query_start_loc",
        "non_spec_state_indices_tensor",
        "has_initial_state",
    ):
        assert getattr(captured, name).data_ptr() == getattr(actual, name).data_ptr()
    assert actual.non_spec_query_start_loc.tolist() == [0, 1, 2, 4]
    assert actual.non_spec_state_indices_tensor.tolist() == [1, 2, 0]
    assert actual.has_initial_state.tolist() == [False, True, False]
    assert actual.num_actual_tokens == 4
    padded_offsets = torch.tensor([0, 1, 1], dtype=torch.int32)
    decode_metadata = builder.build(
        0,
        replace(
            common,
            max_query_len=1,
            num_actual_tokens=2,
            query_start_loc=padded_offsets,
            query_start_loc_cpu=padded_offsets,
            seq_lens=torch.tensor([3, 0], dtype=torch.int32),
            block_table_tensor=torch.tensor([[1], [0]], dtype=torch.int32),
            _num_computed_tokens_cache=None,
        ),
    )
    assert decode_metadata.execution_path is LinearAttentionExecutionPath.SINGLE_TOKEN
    assert decode_metadata.has_initial_state.tolist() == [True, False]
    assert decode_metadata.num_actual_tokens == 2
    assert decode_metadata.non_spec_query_start_loc.tolist() == [0, 1, 2]
    assert decode_metadata.non_spec_state_indices_tensor.tolist() == [1, 0]
    single_token = replace(common, max_query_len=1, num_actual_tokens=2)
    decode_capture = builder.build_for_cudagraph_capture(single_token)
    # A one-token FULL dummy (2 <= max_num_seqs) can replay the mixed-batch graph,
    # so capture restages the decode split: 2, not the stale 4 from above.
    assert builder.prefill_query_start_loc.tolist() == [0, 2, 2, 2]
    assert not decode_capture.has_initial_state.any()
    actual = builder.build(0, single_token)
    assert actual.execution_path is LinearAttentionExecutionPath.SINGLE_TOKEN
    assert actual.has_initial_state.tolist() == [False, True]
    for name in (
        "non_spec_query_start_loc",
        "non_spec_state_indices_tensor",
        "has_initial_state",
    ):
        assert getattr(decode_capture, name).shape == getattr(actual, name).shape
        assert (
            getattr(decode_capture, name).data_ptr() == getattr(actual, name).data_ptr()
        )
    assert actual.num_prefills == 0 and actual.num_decodes == 2

    # vLLM can synthesize one sequence as large as the FULL capture token
    # bucket. Reject a bucket larger than the GDN model context before its state
    # block table reaches an out-of-bounds gather.
    oversized_offsets = torch.tensor([0, 32], dtype=torch.int32)
    oversized_common = replace(
        common,
        query_start_loc=oversized_offsets,
        query_start_loc_cpu=oversized_offsets,
        seq_lens=torch.tensor([32], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=32,
        max_query_len=32,
        max_seq_len=32,
        block_table_tensor=torch.tensor([[1]], dtype=torch.int32),
        slot_mapping=torch.zeros(32, dtype=torch.int64),
        _num_computed_tokens_cache=None,
    )
    with pytest.raises(ValueError, match="block-table capacity"):
        builder.build(0, oversized_common)
    with pytest.raises(ValueError, match="block-table capacity"):
        builder.build_for_cudagraph_capture(oversized_common)


@pytest.mark.parametrize("enable_prefix_caching", [True, False])
@pytest.mark.parametrize(
    "step",
    ["packed", "single_token", "padded_single_token", "packed_graph_single_token"],
)
def test_update_block_table_matches_build(step, enable_prefix_caching):
    """vLLM reuses one GDN group's metadata for the next; only the state slots differ."""
    config = VllmConfig()
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL,
        prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8],
        decode_cudagraph_capture_request_sizes=[1, 2],
        max_cudagraph_capture_size=8,
        cudagraph_num_of_warmups=1,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=16,
        max_num_seqs=2,
        max_num_batched_tokens=8,
        is_encoder_decoder=False,
    )
    config.cache_config.enable_prefix_caching = enable_prefix_caching
    spec = MambaSpec(
        block_size=8,
        shapes=((3, 512), (2, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    first, other, reference = (_linear_builder(config, spec) for _ in range(3))
    replays_mixed_graph = step in ("padded_single_token", "packed_graph_single_token")
    offsets = torch.tensor(
        [0, 1, 3] if step == "packed" else [0, 1, 2], dtype=torch.int32
    )
    # Padded past max_num_seqs (2), a one-token step replays the mixed-batch graph.
    num_tokens = 4 if step == "padded_single_token" else int(offsets[-1])
    common = CommonAttentionMetadata(
        query_start_loc=offsets,
        query_start_loc_cpu=offsets,
        # Prefix caching: running states in block-table columns 1 and 0; without it: column 0.
        seq_lens=torch.tensor([16, 2], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=num_tokens,
        # A FULL mixed-graph replay builds with the graph's size as max_query_len
        # (TorchTitanGPUModelRunner.prepare_inputs).
        max_query_len=num_tokens
        if replays_mixed_graph
        else (2 if step == "packed" else 1),
        max_seq_len=16,
        block_table_tensor=torch.tensor([[1, 5], [2, 6]], dtype=torch.int32),
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64),
    )
    other_table = torch.tensor([[3, 7], [4, 8]], dtype=torch.int32)
    captured = other.build_for_cudagraph_capture(common)
    # Stale values from an earlier step, so every copy and zeroing is checked.
    for buffer in (
        other.query_start_loc,
        other.state_indices,
        other.has_initial_state,
        other.decode_state_indices,
        other.prefill_query_start_loc,
        other.prefill_state_indices,
    ):
        buffer.fill_(True if buffer.dtype == torch.bool else -1)

    updated = other.update_block_table(
        first.build(0, common), other_table, common.slot_mapping
    )

    expected = reference.build(0, replace(common, block_table_tensor=other_table))
    assert expected.non_spec_state_indices_tensor.tolist()[:2] == (
        [7, 4] if enable_prefix_caching else [3, 4]
    )
    for field in fields(expected):
        want, got = getattr(expected, field.name), getattr(updated, field.name)
        if not isinstance(want, torch.Tensor):
            assert got == want, field.name
            continue
        assert torch.equal(got, want), field.name
        # The graph captured this builder's buffers, not the first group's.
        if field.name != "state_block_column":
            assert (
                got.data_ptr() == getattr(captured, field.name).data_ptr()
            ), field.name
    if replays_mixed_graph:
        # The mixed-batch graph reads this builder's offsets.
        assert other.query_start_loc.tolist() == [0, 1, 2, num_tokens]


def test_update_block_table_stages_packed_buffers_of_a_dummy_run():
    """At DP>1 a FULL dummy run can replay a mixed graph with one-token requests.

    vLLM pads the 2-token mixed graph's dummy to 2 requests of one token, so the
    builders see max_query_len 1 and build single-token metadata. The graph was
    captured on the packed path and reads every group's packed buffers.
    """
    config = VllmConfig()
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL,
        prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8],
        decode_cudagraph_capture_request_sizes=[1, 2],
        max_cudagraph_capture_size=8,
        cudagraph_num_of_warmups=1,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=16,
        max_num_seqs=2,
        max_num_batched_tokens=8,
        is_encoder_decoder=False,
    )
    spec = MambaSpec(
        block_size=8,
        shapes=((3, 512), (2, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    first, other = (_linear_builder(config, spec) for _ in range(2))
    offsets = torch.tensor([0, 1, 2], dtype=torch.int32)
    # vLLM's dummy runs read zeroed block tables.
    dummy_table = torch.zeros(2, 2, dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=offsets,
        query_start_loc_cpu=offsets,
        seq_lens=torch.tensor([1, 1], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=2,
        max_query_len=1,
        max_seq_len=1,
        block_table_tensor=dummy_table,
        slot_mapping=torch.zeros(2, dtype=torch.int64),
    )
    other.build_for_cudagraph_capture(common)
    # Stale offsets from an earlier step.
    other.query_start_loc.fill_(-1)
    other.prefill_query_start_loc.fill_(-1)

    dummy = first.build_for_cudagraph_capture(common)
    updated = other.update_block_table(dummy, dummy_table, common.slot_mapping)

    assert dummy.execution_path is LinearAttentionExecutionPath.SINGLE_TOKEN
    assert updated.execution_path is LinearAttentionExecutionPath.SINGLE_TOKEN
    # The 2-token packed graph reads 2 requests' offsets plus the null interval.
    assert other.query_start_loc[:4].tolist() == [0, 1, 2, 2]
    assert torch.equal(other.prefill_query_start_loc, first.prefill_query_start_loc)


@pytest.mark.parametrize("decode", [False, True])
def test_forward_respects_prepared_extent_and_decode_padding(monkeypatch, decode):
    layer = gdn.VLLMInnerGDN.__new__(gdn.VLLMInnerGDN)
    torch.nn.Module.__init__(layer)
    layer.prefix, layer.kv_cache = "gdn", (torch.empty(0), torch.empty(0))
    layer.num_speculative_tokens = 0
    layer.local_num_v_heads = layer.head_v_dim = 1
    extent = 4 if decode else 3
    metadata = TorchTitanLinearAttentionMetadata(
        execution_path=(
            LinearAttentionExecutionPath.SINGLE_TOKEN
            if decode
            else LinearAttentionExecutionPath.PACKED
        ),
        # General capture dummies can have zero native prefills as well.
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=extent,
        num_decode_tokens=extent,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=3,
        non_spec_query_start_loc=(
            torch.arange(5) if decode else torch.tensor([0, 1, 2, 3, 3])
        ),
        non_spec_state_indices_tensor=(
            torch.tensor([1, 2, 0, 0]) if decode else torch.tensor([1, 2, 3, 0])
        ),
        has_initial_state=torch.tensor([False, True, False, False]),
        state_block_column=torch.zeros(extent, 1, dtype=torch.long),
    )
    monkeypatch.setattr(gdn, "is_in_batch_invariant_mode", lambda: True)

    def convolution(x, *args, has_initial_state=None, **kwargs):
        assert has_initial_state is metadata.has_initial_state
        return x

    monkeypatch.setattr(gdn, "causal_conv1d_decode", convolution)
    monkeypatch.setattr(gdn, "paged_causal_conv1d", convolution)

    def recurrent(conv, a, b, A_log, bias, offsets, slots, initial):
        assert conv.shape[0] == extent
        assert offsets[-1] == extent
        assert initial is metadata.has_initial_state
        return torch.ones(extent, 1, 1)

    monkeypatch.setattr(layer, "_forward_gdn", recurrent)
    # NaN catches a row that is neither written nor zeroed.
    monkeypatch.setattr(
        torch.Tensor, "new_empty", lambda self, size: self.new_full(size, float("nan"))
    )
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={"gdn": metadata}, slot_mapping={}
    )
    value = torch.ones(6, 1)
    with override_forward_context(context):
        output = layer._forward(value, value, value, value, None, value, value)
        # Warmup (no metadata), profiling (none for this layer) and empty-batch early
        # returns reject bias and return zeros.
        for attn_metadata in (
            None,
            {},
            {"gdn": replace(metadata, num_actual_tokens=0)},
        ):
            context.attn_metadata = attn_metadata
            with pytest.raises(
                AssertionError,
                match="Attention Gym convolution kernels do not support bias",
            ):
                layer._forward(value, value, value, value, value, value, value)
            early = layer._forward(value, value, value, value, None, value, value)
            assert torch.equal(early, torch.zeros(6, 1, 1))
        # On a real step, a layer missing from metadata that other layers have is a bug.
        context.attn_metadata = {"other_gdn": metadata}
        with pytest.raises(RuntimeError, match="No attention metadata for gdn"):
            layer._forward(value, value, value, value, None, value, value)
    assert metadata.num_actual_tokens == 3
    assert torch.equal(output.flatten(), (torch.arange(6) < extent).float())


def test_kda_forward_skips_a_layer_without_metadata():
    # vLLM's kernel-autotune runs build no metadata for any linear-attention layer.
    layer = kda.VLLMInnerKDA.__new__(kda.VLLMInnerKDA)
    torch.nn.Module.__init__(layer)
    layer.prefix = "kda"
    output = torch.zeros(2, 1, 1)
    context = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    with override_forward_context(context):
        layer._forward(*[torch.ones(2, 1)] * 6, output)
        assert not output.any()
        # On a real step, a layer missing from metadata that other layers have is a bug.
        context.attn_metadata = {
            "other_kda": Mock(spec=TorchTitanLinearAttentionMetadata)
        }
        with pytest.raises(RuntimeError, match="No attention metadata for kda"):
            layer._forward(*[torch.ones(2, 1)] * 6, output)


def _packed_metadata(
    offsets: list[int],
    seq_lens: list[int],
    slots: list[int],
    max_num_seqs: int,
    device: str = "cpu",
) -> TorchTitanLinearAttentionMetadata:
    """Real builder metadata without prefix caching for a packed batch, one state slot per request."""
    config = VllmConfig()
    config.scheduler_config = SchedulerConfig(
        max_model_len=128,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=128,
        is_encoder_decoder=False,
    )
    config.cache_config.enable_prefix_caching = False
    spec = MambaSpec(
        block_size=8,
        shapes=((3, 512), (2, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    builder = _linear_builder(config, spec, device)
    query_start_loc = torch.tensor(offsets, dtype=torch.int32)
    block_table = torch.tensor(slots, device=device, dtype=torch.int32).unsqueeze(1)
    return builder.build(
        0,
        CommonAttentionMetadata(
            query_start_loc=query_start_loc.to(device),
            query_start_loc_cpu=query_start_loc,
            seq_lens=torch.tensor(seq_lens, device=device, dtype=torch.int32),
            num_reqs=len(seq_lens),
            num_actual_tokens=offsets[-1],
            max_query_len=int(query_start_loc.diff().max()),
            max_seq_len=max(seq_lens),
            block_table_tensor=block_table,
            slot_mapping=torch.zeros(offsets[-1], device=device, dtype=torch.int64),
        ),
    )


@pytest.mark.parametrize("capturing", [False, True])
def test_packed_forward_routes_decode_rows(monkeypatch, capturing):
    """Decode rows take the decode kernel, prefill rows the chunk kernel; the add keeps both.

    Graph capture runs the decode kernel on every request row; eager, on the decode requests.
    """
    # `_stage_decode_split`'s example: 2 decode requests, then a 3-token prefill; 6 rows.
    metadata = _packed_metadata([0, 1, 2, 5], [6, 4, 3], [5, 7, 9], max_num_seqs=4)
    assert metadata.decode_state_indices.tolist() == [5, 7, 0, 0]
    assert metadata.prefill_query_start_loc.tolist() == [0, 2, 2, 5, 5, 5]
    assert metadata.prefill_state_indices.tolist() == [0, 0, 9, 0, 0]
    layer = gdn.VLLMInnerGDN.__new__(gdn.VLLMInnerGDN)
    torch.nn.Module.__init__(layer)
    layer.prefix, layer.kv_cache = "gdn", (torch.empty(0), torch.empty(0))
    layer.num_speculative_tokens = 0
    layer.local_num_k_heads = layer.local_num_v_heads = 1
    layer.head_k_dim = layer.head_v_dim = 1
    monkeypatch.setattr(gdn, "is_in_batch_invariant_mode", lambda: False)
    monkeypatch.setattr(paged_gdn, "is_in_batch_invariant_mode", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(gdn, "paged_causal_conv1d", lambda x, *args, **kwargs: x)
    monkeypatch.setattr(paged_gdn, "gate_transform", lambda a, *args, **kwargs: a)
    monkeypatch.setattr(paged_gdn, "l2norm", lambda x, **kwargs: x)

    def decode(conv, a, b, A_log, dt_bias, ssm, slots, *, out, **kwargs):
        rows = 4 if capturing else 2
        assert conv.shape[0] == rows
        assert slots.tolist() == metadata.decode_state_indices[:rows].tolist()
        out.copy_((slots > 0).float()[None, :, None, None])  # inactive rows are zero

    def chunk(q, k, v, decay, beta, ssm, slots, *, cu_seqlens, **kwargs):
        assert cu_seqlens is metadata.prefill_query_start_loc
        assert slots is metadata.prefill_state_indices
        tokens = torch.arange(q.shape[1])
        # The null-slot sequence (the decode tokens, [0, 2)) is zero.
        return torch.where(tokens >= 2, 2.0, 0.0)[None, :, None, None]

    monkeypatch.setattr(gdn, "recurrent_gdn_decode", decode)
    monkeypatch.setattr(paged_gdn, "paged_chunk_gdn", chunk)
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={"gdn": metadata}, slot_mapping={}
    )
    mixed, ab = torch.ones(6, 3), torch.ones(6, 1)
    with override_forward_context(context):
        output = layer._forward(mixed, ab, ab, torch.ones(3, 4), None, ab[0], ab[0])
    assert output.flatten().tolist() == [1, 1, 2, 2, 2, 0]
    if not capturing:
        # No decode requests: eager skips the decode kernel, which rejects 0 rows.
        context.attn_metadata = {"gdn": replace(metadata, num_decodes=0)}
        monkeypatch.setattr(gdn, "recurrent_gdn_decode", lambda *a, **k: pytest.fail())
        with override_forward_context(context):
            output = layer._forward(mixed, ab, ab, torch.ones(3, 4), None, ab[0], ab[0])
        assert output.flatten().tolist() == [0, 0, 2, 2, 2, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_decode_routing_matches_recurrence(monkeypatch) -> None:
    """A mixed step's decode rows (decode kernel) and prefill rows (chunk kernel) match the
    batch-invariant path, which runs the plain recurrence over the same packed batch."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    # Qwen3.5-0.8B's local TP=1 shapes: 3 resumed decode requests, then a fresh 61-token prefill.
    num_decodes, prefill = 3, 61
    num_tokens = num_decodes + prefill
    metadata = _packed_metadata(
        [0, 1, 2, 3, num_tokens],
        [40, 40, 40, prefill],
        [1, 2, 3, 4],
        max_num_seqs=8,
        device="cuda",
    )
    assert metadata.num_decodes == num_decodes
    layer = gdn.VLLMInnerGDN.__new__(gdn.VLLMInnerGDN)
    torch.nn.Module.__init__(layer)
    layer.prefix = "gdn"
    layer.num_speculative_tokens = 0
    layer.local_num_k_heads = layer.local_num_v_heads = 16
    layer.head_k_dim = layer.head_v_dim = 128
    pools = (
        (torch.randn(5, 3, 6144, device=device) * 0.5).bfloat16(),
        torch.randn(5, 16, 128, 128, device=device) * 0.05,
    )
    inputs = torch.randn(num_tokens, 6144, device=device, dtype=torch.bfloat16)
    weight = (torch.randn(6144, 4, device=device) / 2).bfloat16()
    a, b = torch.randn(2, num_tokens, 16, device=device, dtype=torch.bfloat16)
    A_log = torch.log1p(torch.rand(16, device=device) * 15)
    dt_bias = torch.full((16,), -3.0, device=device)
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={"gdn": metadata}, slot_mapping={}
    )

    def run(batch_invariant: bool) -> tuple[torch.Tensor, torch.Tensor]:
        monkeypatch.setattr(gdn, "is_in_batch_invariant_mode", lambda: batch_invariant)
        monkeypatch.setattr(
            paged_gdn, "is_in_batch_invariant_mode", lambda: batch_invariant
        )
        layer.kv_cache = tuple(pool.clone() for pool in pools)
        with torch.inference_mode(), override_forward_context(context):
            output = layer._forward(inputs, a, b, weight, None, A_log, dt_bias)
        return output.float(), layer.kv_cache[1][1:]

    (routed, routed_state), (reference, reference_state) = run(False), run(True)
    for got, want in ((routed, reference), (routed_state, reference_state)):
        assert ((got - want).norm() / want.norm()).item() < 1e-2


# Qwen3.5-0.8B's local TP=1 GDN shapes: 16 heads of 128, q | k | v channels, width-4 conv.
_HEADS, _HEAD_DIM = 16, 128
_CHANNELS = 3 * _HEADS * _HEAD_DIM


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kinds",
    [
        ("trimmed", "verify", "prefill"),
        ("decode", "verify"),
        ("verify", "prefill_with_context"),
    ],
    ids="+".join,
)
def test_speculative_step_matches_step_without_drafts(kinds) -> None:
    """Each row of a step with drafts on matches the same request in a step without drafts.

        trimmed, verify, prefill:  packed; the scheduler trimmed the 1-token row's drafts and
                                   its last verify accepted 3, so it reads its state from slot 3
        decode, verify:            no prefill row, so the step runs only the verify kernels
        verify, prefill_with_context:  the prefill row reads its history, as a new turn after
                                       a prefix-cache hit does

    vLLM marks 1-token rows after context as decode rows with 0 drafts. Requests come in
    vLLM's order: up to 1 + k tokens first, then prefills. The reference step runs the
    verify row's 4 tokens as one chunk. Outputs, SSM states and conv states must match.
    """
    torch.manual_seed(0)
    device = torch.device("cuda")
    # (conv_weight, A_log, dt_bias)
    weights = (
        (torch.randn(_CHANNELS, 4, device=device) / 2).bfloat16(),
        torch.log1p(torch.rand(_HEADS, device=device) * 15),
        torch.full((_HEADS,), -3.0, device=device),
    )
    # kind: (query_len, context_len, num_draft_tokens, num_accepted_tokens)
    shapes = {
        "decode": (1, 40, 0, 1),
        "trimmed": (1, 40, 0, 3),
        "verify": (4, 40, 3, 2),
        "prefill": (13, 0, -1, 1),
        "prefill_with_context": (13, 40, -1, 1),
    }
    query_lens, context_lens, num_draft_tokens, num_accepted_tokens = zip(
        *(shapes[kind] for kind in kinds)
    )
    # Request i owns slots 4i + 1 to 4i + 4 with drafts, slot i + 1 without.
    slots = [
        [4 * index + column for column in range(1, 5)] for index in range(len(kinds))
    ]
    drafts_layer = _qwen3_5_gdn_layer(
        num_speculative_tokens=3, num_slots=4 * len(kinds) + 1
    )
    plain_layer = _qwen3_5_gdn_layer(num_speculative_tokens=0, num_slots=len(kinds) + 1)
    for index, accepted in enumerate(num_accepted_tokens):
        history = (torch.randn(3, _CHANNELS, device=device) * 0.5).bfloat16()
        state = torch.randn(_HEADS, _HEAD_DIM, _HEAD_DIM, device=device) * 0.05
        # A row starts from what its last step kept after `accepted` tokens (1 without drafts).
        drafts_layer.kv_cache[0][slots[index][0], accepted - 1 : accepted + 2] = history
        drafts_layer.kv_cache[1][slots[index][accepted - 1]] = state
        plain_layer.kv_cache[0][index + 1] = history
        plain_layer.kv_cache[1][index + 1] = state
    num_tokens = sum(query_lens)
    # (mixed_qkv, a, b)
    tokens = (
        torch.randn(num_tokens, _CHANNELS, device=device, dtype=torch.bfloat16),
        *torch.randn(2, num_tokens, _HEADS, device=device, dtype=torch.bfloat16),
    )

    drafts_metadata = _draft_step(
        _draft_builder(conv_pool=drafts_layer.kv_cache[0]),
        query_lens=list(query_lens),
        context_lens=list(context_lens),
        slots=slots,
        num_draft_tokens=list(num_draft_tokens),
        num_accepted_tokens=list(num_accepted_tokens),
    )
    offsets = torch.tensor([0, *query_lens]).cumsum(0).tolist()
    plain_metadata = _packed_metadata(
        offsets,
        [context + query for context, query in zip(context_lens, query_lens)],
        list(range(1, len(kinds) + 1)),
        max_num_seqs=4,
        device="cuda",
    )
    drafts_output = _run(drafts_layer, drafts_metadata, tokens, weights)
    plain_output = _run(plain_layer, plain_metadata, tokens, weights)
    for index, kind in enumerate(kinds):
        rows = slice(offsets[index], offsets[index + 1])
        _assert_close(drafts_output[rows], plain_output[rows])
        # A verify row keeps the state after its 4th token in its 4th slot, and its last 3
        # inputs in conv rows 3-5, where the next step reads them if all 4 are accepted.
        last_column = 3 if kind == "verify" else 0
        _assert_close(
            drafts_layer.kv_cache[1][slots[index][last_column]],
            plain_layer.kv_cache[1][index + 1],
        )
        assert torch.equal(
            drafts_layer.kv_cache[0][slots[index][0], last_column : last_column + 3],
            plain_layer.kv_cache[0][index + 1],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "enable_prefix_caching, path", [(True, "packed"), (False, "verify")]
)
def test_update_block_table_matches_build_with_drafts(
    enable_prefix_caching, path
) -> None:
    """With drafts, vLLM reuses one GDN group's metadata for the next; only slots differ."""
    first, other, reference = (_draft_builder(enable_prefix_caching) for _ in range(3))
    if path == "packed":
        # verify, 1-token row that resumes a state, prefill; state columns 4, 3, 1.
        step = dict(
            query_lens=[4, 1, 9],
            context_lens=[32, 24, 0],
            num_draft_tokens=[3, 0, -1],
            num_accepted_tokens=[2, 3, 1],
        )
    else:
        step = dict(
            query_lens=[4, 4],
            context_lens=[32, 24],
            num_draft_tokens=[3, 3],
            num_accepted_tokens=[2, 3],
        )
    num_reqs = len(step["query_lens"])
    first_table = [
        [8 * row + column for column in range(1, 9)] for row in range(num_reqs)
    ]
    other_table = [[100 + slot for slot in row] for row in first_table]
    num_tokens = 32 if path == "packed" else 8
    captured = _draft_step(
        other, **step, slots=first_table, num_tokens=num_tokens, capture=True
    )
    # Stale values from an earlier step, so every copy and zeroing is checked.
    for buffer in (
        other.query_start_loc,
        other.has_initial_state,
        other.spec_query_start_loc,
        other.spec_state_indices_tensor,
        other.num_accepted_tokens,
        other.prefill_query_start_loc,
        other.prefill_state_indices,
    ):
        buffer.fill_(True if buffer.dtype == torch.bool else -1)

    first_metadata = _draft_step(
        first, **step, slots=first_table, num_tokens=num_tokens
    )
    assert first_metadata.execution_path.name == path.upper()
    updated = other.update_block_table(
        first_metadata,
        torch.tensor(other_table, device="cuda", dtype=torch.int32),
        torch.zeros(num_tokens, device="cuda", dtype=torch.int64),
    )

    expected = _draft_step(reference, **step, slots=other_table, num_tokens=num_tokens)
    assert expected.spec_state_indices_tensor.max() > 100
    for field in fields(expected):
        want, got = getattr(expected, field.name), getattr(updated, field.name)
        if not isinstance(want, torch.Tensor):
            assert got == want, field.name
            continue
        assert torch.equal(got, want), field.name
        # The graph captured this builder's buffers, not the first group's.
        if field.name != "state_block_column":
            assert (
                got.data_ptr() == getattr(captured, field.name).data_ptr()
            ), field.name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "num_reqs, query_len, path",
    [
        # A uniform decode graph: 4 requests of 1 + k tokens, captured with max_query_len 1 + k.
        (4, 4, LinearAttentionExecutionPath.VERIFY),
        # A mixed graph of 4 tokens: 4 one-token requests, captured with max_query_len 4.
        (4, 1, LinearAttentionExecutionPath.PACKED),
    ],
)
def test_capture_path_follows_the_graph_shape(num_reqs, query_len, path) -> None:
    """A capture build picks VERIFY only for a uniform decode graph's requests of 1 + k tokens.

    The real steps a graph replays stage the same buffers on either path, so only the
    captured kernels depend on the path.
    """
    builder = _draft_builder()
    slots = [[4 * row + column for column in range(1, 5)] for row in range(num_reqs)]
    metadata = _draft_step(
        builder,
        query_lens=[query_len] * num_reqs,
        context_lens=[0] * num_reqs,
        slots=slots,
        num_draft_tokens=[-1] * num_reqs,
        num_accepted_tokens=[1] * num_reqs,
        max_query_len=4,
        capture=True,
    )
    assert metadata.execution_path is path
    assert not metadata.spec_state_indices_tensor.any()
    assert not metadata.prefill_state_indices.any()


def _qwen3_5_gdn_layer(num_speculative_tokens: int, num_slots: int) -> gdn.VLLMInnerGDN:
    """A `VLLMInnerGDN` with random conv and SSM pools; slot 0 is vLLM's null slot.

    The conv pool keeps 3 + k inputs per slot (width - 1 + k), as vLLM allocates it; with
    drafts, its slots are pages apart (`_draft_conv_pool`).
    """
    layer = gdn.VLLMInnerGDN.__new__(gdn.VLLMInnerGDN)
    torch.nn.Module.__init__(layer)
    layer.prefix = "gdn"
    layer.num_speculative_tokens = num_speculative_tokens
    layer.local_num_k_heads = layer.local_num_v_heads = _HEADS
    layer.head_k_dim = layer.head_v_dim = _HEAD_DIM
    layer.conv_kernel_size = 4
    conv_rows = 3 + num_speculative_tokens
    layer.kv_cache = (
        (
            _draft_conv_pool(num_slots, num_speculative_tokens)
            if num_speculative_tokens
            else (
                torch.randn(num_slots, conv_rows, _CHANNELS, device="cuda") * 0.5
            ).bfloat16()
        ),
        torch.randn(num_slots, _HEADS, _HEAD_DIM, _HEAD_DIM, device="cuda") * 0.05,
    )
    return layer


def _run(layer, metadata, tokens, weights) -> torch.Tensor:
    conv_weight, A_log, dt_bias = weights
    mixed_qkv, a, b = tokens
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={"gdn": metadata}, slot_mapping={}
    )
    with torch.inference_mode(), override_forward_context(context):
        output = layer._forward(mixed_qkv, a, b, conv_weight, None, A_log, dt_bias)
    return output.float()


def _assert_close(got: torch.Tensor, want: torch.Tensor) -> None:
    error = ((got.float() - want.float()).norm() / want.float().norm()).item()
    assert error < 1e-2, error


def _linear_builder(
    config: VllmConfig,
    spec: MambaSpec,
    device: str = "cpu",
    layer_names: list[str] | None = None,
) -> TorchTitanLinearAttentionMetadataBuilder:
    # vLLM's GDN builder, the parent class, reads the model's HF config.
    config.model_config = cast(Any, SimpleNamespace(hf_text_config=SimpleNamespace()))
    return TorchTitanLinearAttentionMetadataBuilder(
        spec, layer_names or [], config, torch.device(device)
    )


def _draft_conv_pool(num_slots: int, num_speculative_tokens: int) -> torch.Tensor:
    """A conv pool whose slots sit in larger pages that are not whole rows, as vLLM pads a
    hybrid model's state page to its attention page."""
    rows = 3 + num_speculative_tokens
    page = (rows + 5) * _CHANNELS + _CHANNELS // 2
    pages = torch.randn(num_slots, page, device="cuda") * 0.5
    return pages.bfloat16()[:, : rows * _CHANNELS].unflatten(1, (rows, _CHANNELS))


def _draft_builder(
    enable_prefix_caching: bool = False, conv_pool: torch.Tensor | None = None
) -> TorchTitanLinearAttentionMetadataBuilder:
    """Builder for Qwen3.5 GDN layers with k = 3 drafts, FULL graphs up to 64 tokens.

    The builder reads the conv pool's page stride from a layer named "gdn".
    """
    config = VllmConfig()
    config.speculative_config = cast(
        Any,
        SimpleNamespace(
            num_speculative_tokens=3,
            parallel_drafting=False,
            enable_adaptive_verification=False,
            use_eagle_block_drop=lambda: False,
            max_num_new_slots_for_drafting=0,
        ),
    )
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL,
        cudagraph_capture_sizes=[4, 8, 16, 32, 64],
        max_cudagraph_capture_size=64,
        cudagraph_num_of_warmups=1,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=128,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        is_encoder_decoder=False,
    )
    config.cache_config.enable_prefix_caching = enable_prefix_caching
    config.compilation_config.static_forward_context["gdn"] = SimpleNamespace(
        kv_cache=(_draft_conv_pool(1, 3) if conv_pool is None else conv_pool,)
    )
    spec = MambaSpec(
        block_size=8,
        shapes=((6, _CHANNELS), (_HEADS, _HEAD_DIM, _HEAD_DIM)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    return _linear_builder(config, spec, "cuda", ["gdn"])


def _draft_step(
    builder: TorchTitanLinearAttentionMetadataBuilder,
    *,
    query_lens: list[int],
    context_lens: list[int],
    slots: list[list[int]],
    num_draft_tokens: list[int],
    num_accepted_tokens: list[int],
    num_tokens: int | None = None,
    max_query_len: int | None = None,
    capture: bool = False,
) -> TorchTitanLinearAttentionMetadata:
    """Build one step, as vLLM's V2 runner does, one row per request.

    slots                 each request's 1 + k state slots; rows that run the verify kernels use all
    num_draft_tokens      vLLM's decode rows' draft counts (0 for a 1-token row that resumes a
                          state), -1 for the other rows
    num_accepted_tokens   what each request's last step accepted
    num_tokens            the padded token count
    max_query_len         the max vLLM passes (a mixed graph is captured with its token count)
    """
    query_start_loc = torch.tensor([0, *query_lens], dtype=torch.int32).cumsum(0).int()
    seq_lens = [context + query for context, query in zip(context_lens, query_lens)]
    num_tokens = num_tokens or sum(query_lens)
    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc.cuda(),
        query_start_loc_cpu=query_start_loc,
        seq_lens=torch.tensor(seq_lens, device="cuda", dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        num_reqs=len(query_lens),
        num_actual_tokens=num_tokens,
        max_query_len=max_query_len or max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=torch.tensor(slots, device="cuda", dtype=torch.int32),
        slot_mapping=torch.zeros(num_tokens, device="cuda", dtype=torch.int64),
    )
    if capture:
        return builder.build_for_cudagraph_capture(common)
    return builder.build(
        0,
        common,
        num_accepted_tokens=torch.tensor(
            num_accepted_tokens, device="cuda", dtype=torch.int32
        ),
        num_decode_draft_tokens_cpu=torch.tensor(num_draft_tokens, dtype=torch.int32),
    )
