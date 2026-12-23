# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The block routing tables, on CPU: uneven splits, the store, the deltas."""

import unittest

from torchtitan.models.kimi_k3.pipeline_parallel import _require_loop_style
from torchtitan.models.kimi_k3.pipeline_parallel.layout import (
    BlockLayoutTables,
    infer_block_layout_tables,
    layer_to_stage_from_split,
    validate_layer_to_stage,
)


def _uneven_map() -> dict[int, int]:
    # 24 layers over 4 stages as 5 / 7 / 6 / 6.
    ranges = [(0, 5), (5, 12), (12, 18), (18, 24)]
    return {
        layer: stage for stage, (lo, hi) in enumerate(ranges) for layer in range(lo, hi)
    }


# Two ranks, two stages each, interleaved: stage s runs on rank s % 2.
_STAGE_TO_RANK = {0: 0, 1: 1, 2: 0, 3: 1}


class TestLayerOwnership(unittest.TestCase):
    def test_uneven_split(self):
        split = [["layers.0"], ["layers.1", "layers.2"]]
        validate_layer_to_stage(layer_to_stage_from_split(split), 3, 2)

    def test_duplicate_across_stages(self):
        with self.assertRaisesRegex(ValueError, "Layer 1.*both stage"):
            layer_to_stage_from_split([["layers.0", "layers.1"], ["layers.1"]])

    def test_missing_layer(self):
        with self.assertRaisesRegex(ValueError, "exactly once"):
            validate_layer_to_stage(layer_to_stage_from_split([["layers.0"]]), 2, 1)

    def test_non_contiguous_split(self):
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            validate_layer_to_stage({0: 0, 1: 1, 2: 0}, 3, 2)

    def test_head_only_and_embedding_only_stages(self):
        split = [["tok_embeddings"], ["layers.0"], ["norm", "lm_head"]]
        validate_layer_to_stage(layer_to_stage_from_split(split), 1, 3)

    def test_multiple_block_openings_on_one_stage(self):
        layout = infer_block_layout_tables(
            stage_to_rank={0: 0, 1: 1},
            n_layers=5,
            layers_per_block=2,
            layer_to_stage={0: 0, 1: 0, 2: 0, 3: 1, 4: 1},
        )
        self.assertEqual(
            [layout.producer_stage_of_block(i) for i in range(3)], [0, 0, 1]
        )


def _tables(cache: bool = True) -> BlockLayoutTables:
    return BlockLayoutTables(
        stage_to_rank=_STAGE_TO_RANK,
        n_layers=24,
        layers_per_block=12,
        layer_to_stage=_uneven_map(),
        cache=cache,
    )


class TestRouting(unittest.TestCase):
    def test_tables_follow_the_map_not_an_equal_split(self):
        tables = _tables()
        self.assertEqual(tables.producer_stage_of_block(0), 0)
        self.assertEqual(tables.producer_stage_of_block(1), 2)
        self.assertEqual(tables.commits_at(1), [])
        self.assertEqual(tables.delta_to_send(0), [0])
        self.assertEqual(tables.delta_to_send(1), [])
        self.assertEqual(tables.delta_to_send(2), [1])
        self.assertEqual(tables.delta_to_send(3), [])
        self.assertEqual(tables.cache_at_entry(2), frozenset({0}))
        self.assertEqual(tables.cache_at_entry(3), frozenset({0}))
        self.assertEqual(tables.cache_readers_of_block(0), [2, 3])
        self.assertEqual(tables.deposits_expected(0, 0), 1)
        self.assertEqual(tables.deposits_expected(0, 1), 1)
        self.assertEqual(tables.deposits_expected(1, 2), 0)

    def test_without_the_cache_every_hop_carries_everything(self):
        tables = _tables(cache=False)
        self.assertEqual(tables.delta_to_send(0), [0])
        self.assertEqual(tables.delta_to_send(1), [0])
        self.assertEqual(tables.delta_to_send(2), [0, 1])
        for stage in range(4):
            self.assertEqual(tables.cache_at_entry(stage), frozenset())
        self.assertEqual(tables.deposits_expected(0, 0), 0)

    def test_infer_accepts_the_map_and_rejects_a_broken_one(self):
        common = dict(
            stage_to_rank=_STAGE_TO_RANK,
            n_layers=24,
            layers_per_block=12,
        )
        tables = infer_block_layout_tables(layer_to_stage=_uneven_map(), **common)
        self.assertEqual(tables.producer_stage_of_block(1), 2)
        incomplete = _uneven_map()
        del incomplete[7]
        with self.assertRaisesRegex(ValueError, "exactly once"):
            infer_block_layout_tables(layer_to_stage=incomplete, **common)
        scrambled = _uneven_map()
        scrambled[7], scrambled[20] = scrambled[20], scrambled[7]
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            infer_block_layout_tables(layer_to_stage=scrambled, **common)

    def test_the_map_is_read_off_the_split(self):
        split = [
            ["tok_embeddings", "vision_encoder", "layers.0", "layers.1"],
            ["layers.2"],
            ["layers.3", "norm", "lm_head", "output_res_proj"],
        ]
        self.assertEqual(layer_to_stage_from_split(split), {0: 0, 1: 0, 2: 1, 3: 2})


class TestSplit(unittest.TestCase):
    def _tables(self, split, pp):
        layer_to_stage = layer_to_stage_from_split(split)
        self.assertEqual(sorted(layer_to_stage), list(range(17)))
        return BlockLayoutTables(
            stage_to_rank={s: s % pp for s in range(len(split))},
            n_layers=17,
            layers_per_block=4,
            layer_to_stage=layer_to_stage,
            cache=True,
        )

    def test_the_default_pp2_vpp2_split_has_every_transport_path(self):
        from torchtitan.distributed.pipeline_parallel import (
            _generate_llm_fqn_per_model_part,
        )

        split = _generate_llm_fqn_per_model_part(4, 17)
        self.assertEqual([len(stage) for stage in split], [5, 5, 5, 5])
        tables = self._tables(split, pp=2)
        self.assertEqual(
            [tables.producer_stage_of_block(b) for b in range(5)], [0, 1, 1, 2, 3]
        )
        self.assertEqual(
            [tables.delta_to_send(s) for s in range(3)], [[0], [1, 2], [3]]
        )
        self.assertEqual(tables.cache_at_entry(2), frozenset({0}))
        self.assertEqual(tables.cache_at_entry(3), frozenset({0, 1, 2}))

    def test_the_pp2_vpp4_cell_collects_three_deposits_per_block(self):
        from tests.integration_tests.b200 import (
            kimi_k3_debugmodel_fsdp2_tp2_ep2_pp2_vpp4,
        )

        parallelism = kimi_k3_debugmodel_fsdp2_tp2_ep2_pp2_vpp4().parallelism
        split = parallelism.pipeline_parallel_module_fqns_per_model_part
        self.assertEqual(len(split), 8)
        self.assertEqual(split[0][:2], ["vision_encoder", "tok_embeddings"])
        self.assertEqual(split[-1][-2:], ["output_res_proj", "output_res_norm"])
        tables = self._tables(split, pp=2)
        self.assertEqual(
            [tables.producer_stage_of_block(b) for b in range(5)], [0, 1, 3, 5, 7]
        )
        self.assertEqual(
            [tables.delta_to_send(s) for s in range(7)],
            [[0], [1], [], [2], [], [3], []],
        )
        self.assertEqual(tables.cache_at_entry(7), frozenset({0, 1, 2, 3}))
        self.assertEqual(tables.deposits_expected(0, 0), 3)
        self.assertEqual(tables.deposits_expected(0, 1), 3)

    def test_pp4_vpp4_runs_one_layer_per_stage(self):
        from torchtitan.distributed.pipeline_parallel import (
            _generate_llm_fqn_per_model_part,
        )

        # Core's split for 16 stages: one layer per stage from layer 5 on, the head
        # alone on the last stage.
        split = _generate_llm_fqn_per_model_part(16, 17)
        self.assertEqual(sum(n.startswith("layers.") for s in split for n in s), 17)
        self.assertEqual(split[-1], ["norm", "lm_head"])
        tables = self._tables(split, pp=4)
        self.assertEqual(
            [tables.producer_stage_of_block(b) for b in range(5)], [0, 2, 6, 10, 14]
        )
        self.assertEqual(tables.delta_to_send(2), [0, 1])
        self.assertEqual(tables.delta_to_send(5), [])
        self.assertEqual(tables.delta_to_send(14), [4])
        self.assertEqual(tables.cache_at_entry(15), frozenset({0, 1, 2, 3}))
        self.assertEqual(tables.deposits_expected(0, 0), 3)


class TestLoopStyleGuard(unittest.TestCase):
    def test_a_loop_style_assignment_passes(self):
        _require_loop_style(object(), {0: 0, 1: 1, 2: 0, 3: 1}, pp=2)

    def test_any_other_assignment_is_refused(self):
        # Stages 0..3 on ranks 0, 1, 1, 0, the v shape: stage 2 revisits rank 1
        # out of index order, so the rank store would be asked for blocks it
        # never saw. The map is what is checked, whatever schedule produced it.
        with self.assertRaisesRegex(ValueError, "unsupported with attn_res_cache"):
            _require_loop_style(object(), {0: 0, 1: 1, 2: 1, 3: 0}, pp=2)


if __name__ == "__main__":
    unittest.main()
