# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for K/V all-gather varlen context parallelism."""

from bisect import bisect_right
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import spmd_types as spmd
import torch
import torch.distributed as dist
from spmd_types.checker import typecheck
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental._attention import _HeadTailLoadBalancer
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.distributed.accelerator_graph import AcceleratorGraphInputSpec
from torchtitan.distributed.spmd_types import set_current_spmd_mesh
from torchtitan.models.common.attention import (
    cp_attention,
    VarlenAttentionMetadata,
    VarlenInnerAttention,
)
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVSlidingWindowVarlenInnerAttention,
    AllGatherKVVarlen,
    AllGatherKVVarlenInnerAttention,
    SelectiveGatherKVSlidingWindowVarlenInnerAttention,
)


def _metadata(offsets: list[int]) -> VarlenAttentionMetadata:
    cu_seq = torch.tensor(offsets, dtype=torch.int32)
    max_seq = int(torch.diff(cu_seq).max().item())
    return VarlenAttentionMetadata(
        cu_seq_q=cu_seq, cu_seq_k=cu_seq, max_q=max_seq, max_k=max_seq
    )


def _attended_tokens(
    metadata: VarlenAttentionMetadata,
    q_tokens: list[int],
    k_tokens: list[int],
) -> list[list[int]]:
    """Return the global K tokens each local query attends in one varlen call."""
    left = metadata.window_size[0]
    cu_seq_q, cu_seq_k = metadata.cu_seq_q.tolist(), metadata.cu_seq_k.tolist()
    attended = [[] for _ in q_tokens]
    for q_start, q_end, k_start, k_end in zip(
        cu_seq_q[:-1], cu_seq_q[1:], cu_seq_k[:-1], cu_seq_k[1:]
    ):
        for row in range(q_start, q_end):
            # Varlen aligns the last query of a segment with its last key.
            last = k_end - (q_end - row)
            first = k_start if left == -1 else max(k_start, last - left)
            attended[row] = k_tokens[first : last + 1]
    return attended


class TestAllGatherKVVarlenPreparation(TestCase):
    def test_head_tail_metadata_runs_one_compact_call(self) -> None:
        seq_len = 16
        for cp_size, offsets, window in product(
            (2, 4),
            ([0, 3, 10, 16], [0, 3, 13, 16], [0, 16, 16, 16]),
            ((-1, 0), (2, 0)),
        ):
            global_metadata = replace(_metadata(offsets), window_size=window)
            permutation = _HeadTailLoadBalancer(
                seq_len, cp_size, torch.device("cpu")
            )._generate_indices()
            local_tokens = seq_len // cp_size
            for rank in range(cp_size):
                with self.subTest(
                    cp_size=cp_size, offsets=offsets, window=window, rank=rank
                ), mock.patch.object(
                    cp_attention,
                    "spmd_mesh_group",
                    return_value=SimpleNamespace(size=lambda: cp_size),
                ), mock.patch.object(
                    cp_attention.dist, "get_rank", return_value=rank
                ):
                    metadata = AllGatherKVVarlen.prepare_cp_metadata(
                        global_metadata, permutation=permutation
                    )
                    q_tokens = permutation[
                        0, rank * local_tokens : (rank + 1) * local_tokens
                    ].tolist()
                    k_tokens = permutation[0, metadata.kv_index].tolist()
                    # The last rank's head and tail are adjacent: one Q run.
                    num_runs = 1 if rank == cp_size - 1 else 2
                    num_entries = len(offsets) + 3 * num_runs - 2
                    for cu_seq, num_rows in (
                        (metadata.cu_seq_q, local_tokens),
                        (metadata.cu_seq_k, len(k_tokens)),
                    ):
                        # Static size, and every row is in exactly one segment.
                        self.assertEqual(cu_seq.shape, (num_entries,))
                        self.assertEqual(cu_seq[0], 0)
                        self.assertEqual(cu_seq[-1], num_rows)
                        self.assertTrue((cu_seq.diff() >= 0).all())
                    expected = [
                        [
                            k
                            for k in range(token + 1)
                            if bisect_right(offsets, k) == bisect_right(offsets, token)
                            and (window[0] == -1 or token - k <= window[0])
                        ]
                        for token in q_tokens
                    ]
                    self.assertEqual(
                        _attended_tokens(metadata, q_tokens, k_tokens), expected
                    )
                    if window == (-1, 0):
                        continue
                    sg_metadata = (
                        SelectiveGatherKVSlidingWindowVarlenInnerAttention
                    ).prepare_cp_metadata(global_metadata, permutation=permutation)
                    self.assertEqual(sg_metadata.cu_seq_k, metadata.cu_seq_k)
                    tail_k_mask = sg_metadata.tail_k_mask
                    assert tail_k_mask is not None
                    # Rows between the runs join the tail's first segment.
                    gap = 3
                    head_rows = int(metadata.cu_seq_k[tail_k_mask == 0].max())
                    gapped_metadata = replace(
                        sg_metadata, cu_seq_k=sg_metadata.cu_seq_k + gap * tail_k_mask
                    )
                    gapped_k_tokens = (
                        k_tokens[:head_rows] + [-1] * gap + k_tokens[head_rows:]
                    )
                    self.assertEqual(
                        _attended_tokens(gapped_metadata, q_tokens, gapped_k_tokens),
                        expected,
                    )

    def test_builds_chunk_metadata(self) -> None:
        metadata = AllGatherKVVarlen.prepare_cp_metadata(
            _metadata([0, 3, 7, 8]), permutation=None
        )
        self.assertIsNone(metadata.kv_index)
        for kv_start, expected_k in ((0, [0, 3, 6, 6]), (2, [0, 1, 4, 4])):
            with self.subTest(kv_start=kv_start):
                chunk = cp_attention._chunk_varlen_metadata(
                    metadata, q_start=4, end=6, kv_start=kv_start
                )
                self.assertEqual(
                    chunk.cu_seq_q, torch.tensor([0, 0, 2, 2], dtype=torch.int32)
                )
                self.assertEqual(
                    chunk.cu_seq_k, torch.tensor(expected_k, dtype=torch.int32)
                )
                self.assertEqual(chunk.max_q, 2)
                self.assertEqual(chunk.max_k, 4)

    def test_chunk_metadata_spmd_types(self) -> None:
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)
        self.addCleanup(dist.destroy_process_group)
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("dp", "cp", "tp"))
        global_metadata = _metadata([0, 3, 7, 8])
        metadata = AllGatherKVVarlen.prepare_cp_metadata(
            global_metadata, permutation=None
        )
        with set_current_spmd_mesh(mesh), typecheck():
            chunk = cp_attention._chunk_varlen_metadata(
                metadata, q_start=4, end=6, kv_start=2
            )
            spmd.assert_type(
                global_metadata.cu_seq_q,
                {"dp": spmd.V, "cp": spmd.R, "tp": spmd.R},
                partition_spec=spmd.PartitionSpec("dp"),
            )
            spmd.assert_type(
                (chunk.cu_seq_q, chunk.cu_seq_k),
                {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R},
                partition_spec=spmd.PartitionSpec("dp"),
            )

    def test_rejects_invalid_permutation(self) -> None:
        for permutation in (torch.arange(8), torch.arange(8).repeat(2, 1)):
            with self.subTest(shape=permutation.shape):
                with self.assertRaisesRegex(ValueError, "requires a permutation"):
                    AllGatherKVVarlen.prepare_cp_metadata(
                        _metadata([0, 8]), permutation=permutation
                    )

    def test_rejects_cross_attention(self) -> None:
        metadata = VarlenAttentionMetadata(
            cu_seq_q=torch.tensor([0, 4, 8], dtype=torch.int32),
            cu_seq_k=torch.tensor([0, 3, 8], dtype=torch.int32),
            max_q=4,
            max_k=5,
        )
        with self.assertRaisesRegex(ValueError, "self-attention"):
            AllGatherKVVarlen.prepare_cp_metadata(metadata, permutation=None)

    def test_rejects_noncausal_windows(self) -> None:
        for window_size in ((-1, -1), (2, 1), (-2, 0)):
            with self.subTest(window_size=window_size):
                metadata = replace(_metadata([0, 8]), window_size=window_size)
                with self.assertRaisesRegex(ValueError, "requires a causal window"):
                    AllGatherKVVarlen.prepare_cp_metadata(metadata, permutation=None)


class TestVarlenMetadataCudaGraphInputs(TestCase):
    def test_metadata_inputs_are_stable(self) -> None:
        for use_cp, head_tail in ((False, False), (True, False), (True, True)):
            with self.subTest(use_cp=use_cp, head_tail=head_tail):
                captured_metadata = _metadata([0, 4])
                rebuilt_metadata = _metadata([0, 4])
                if use_cp:
                    permutation = (
                        torch.arange(4, dtype=torch.int32).unsqueeze(0)
                        if head_tail
                        else None
                    )
                    with mock.patch.object(
                        cp_attention,
                        "spmd_mesh_group",
                        return_value=SimpleNamespace(size=lambda: 2),
                    ), mock.patch.object(cp_attention.dist, "get_rank", return_value=0):
                        captured_metadata = AllGatherKVVarlen.prepare_cp_metadata(
                            captured_metadata, permutation=permutation
                        )
                        rebuilt_metadata = AllGatherKVVarlen.prepare_cp_metadata(
                            rebuilt_metadata, permutation=permutation
                        )
                spec = AcceleratorGraphInputSpec({"metadata": captured_metadata})
                captured = spec.flatten({"metadata": captured_metadata})
                rebuilt = spec.flatten({"metadata": rebuilt_metadata})
                self.assertEqual(
                    spec.unflatten(rebuilt), {"metadata": rebuilt_metadata}
                )
                tensors = [leaf for leaf in captured if isinstance(leaf, torch.Tensor)]
                self.assertEqual(len(tensors), 3 if head_tail else 2)
                for first, second in zip(captured, rebuilt, strict=True):
                    if not isinstance(first, torch.Tensor):
                        self.assertEqual(first, second)


class _ForwardCase(NamedTuple):
    head_tail: bool
    window: tuple[int, int]
    kv_ranges: tuple[tuple[int, int], ...]
    rank: int = 0


class TestKVAllGatherVarlenInnerAttention(TestCase):
    def test_forward_runs_one_call_on_selected_kv(self) -> None:
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)
        self.addCleanup(dist.destroy_process_group)
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("dp", "cp", "tp"))
        seq_len = 8
        cases = (
            _ForwardCase(head_tail=True, window=(-1, 0), kv_ranges=((0, 2), (2, 8))),
            _ForwardCase(head_tail=True, window=(10, 0), kv_ranges=((0, 2), (2, 8))),
            _ForwardCase(head_tail=True, window=(2, 0), kv_ranges=((0, 2), (4, 8))),
            # The last rank's head and tail merge into one run.
            _ForwardCase(head_tail=True, window=(-1, 0), kv_ranges=((0, 6),), rank=1),
            _ForwardCase(head_tail=False, window=(-1, 0), kv_ranges=((0, 8),), rank=1),
            _ForwardCase(head_tail=False, window=(2, 0), kv_ranges=((2, 8),), rank=1),
        )
        with set_current_spmd_mesh(mesh):
            for case in cases:
                with self.subTest(case=case), mock.patch.object(
                    cp_attention,
                    "spmd_mesh_group",
                    return_value=SimpleNamespace(size=lambda: 2),
                ), mock.patch.object(
                    cp_attention.dist,
                    "get_rank",
                    return_value=case.rank,
                ):
                    config = (
                        AllGatherKVVarlenInnerAttention.Config()
                        if case.window == (-1, 0)
                        else AllGatherKVSlidingWindowVarlenInnerAttention.Config(
                            sliding_window_size=case.window[0] + 1
                        )
                    )
                    attention = config.build()
                    permutation = (
                        _HeadTailLoadBalancer(
                            seq_len, 2, torch.device("cpu")
                        )._generate_indices()
                        if case.head_tail
                        else None
                    )
                    metadata = AllGatherKVVarlen.prepare_cp_metadata(
                        replace(_metadata([0, 3, 7, 8]), window_size=case.window),
                        permutation=permutation,
                    )
                    q_THK = torch.randn(seq_len // 2, 1, 4)
                    k_THK = torch.arange(seq_len * 4).view(seq_len, 1, 4).float()
                    v_THV = k_THK + 100
                    gathered_k_THK, gathered_v_THV = k_THK, v_THV
                    if permutation is not None:
                        gathered_k_THK = k_THK.index_select(0, permutation[0])
                        gathered_v_THV = v_THV.index_select(0, permutation[0])
                    output_THV = torch.randn_like(q_THK)
                    spmd.assert_type(
                        (q_THK, output_THV),
                        spmd.PartitionSpec(("dp", "cp"), "tp", None),
                        spmd.V,
                    )
                    spmd.assert_type(
                        (gathered_k_THK, gathered_v_THV),
                        spmd.R,
                        {"dp": spmd.V, "tp": spmd.V},
                        partition_spec=spmd.PartitionSpec("dp", "tp", None),
                    )
                    with typecheck(), mock.patch.object(
                        cp_attention,
                        "cp_all_gather_tensors",
                        return_value=(gathered_k_THK, gathered_v_THV),
                    ), mock.patch.object(
                        VarlenInnerAttention,
                        "_forward_varlen",
                        autospec=True,
                        return_value=output_THV,
                    ) as inner_forward:
                        actual = attention(
                            q_THK,
                            torch.empty(0),
                            torch.empty(0),
                            attention_metadata=metadata,
                        )
                    self.assertEqual(actual, output_THV)
                    (call,) = inner_forward.call_args_list
                    q_call, k_call, v_call = call.args[1:4]
                    self.assertEqual(q_call, q_THK)
                    for actual_kv, kv in ((k_call, k_THK), (v_call, v_THV)):
                        self.assertEqual(
                            actual_kv,
                            torch.cat([kv[start:end] for start, end in case.kv_ranges]),
                        )
                    call_metadata = call.kwargs["attention_metadata"]
                    self.assertEqual(call_metadata.window_size, case.window)
                    if case.head_tail:
                        self.assertIs(call_metadata, metadata)
                    else:
                        # Without a load balancer, K/V is a view of the gather.
                        self.assertEqual(
                            k_call.untyped_storage().data_ptr(),
                            k_THK.untyped_storage().data_ptr(),
                        )


if __name__ == "__main__":
    run_tests()
