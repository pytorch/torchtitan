# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace

import spmd_types as spmd
import torch
import torch.nn as nn
from spmd_types.checker import typecheck
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.vision_processor import (
    PixelBudgetResize,
    VisionProcessor,
)

from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.multimodal import (
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    gather_vision_embeds,
    scatter_vision_embeds,
)
from torchtitan.models.common.nn_modules import LayerNorm
from torchtitan.models.kimi_k2_7.model import KimiK25Model
from torchtitan.models.kimi_k2_7.vision_encoder import (
    _compute_2d_positions as _compute_kimi_2d_positions,
    _compute_learned_pos_embeds as _compute_kimi_learned_pos_embeds,
    _tpool_patch_merger,
)
from torchtitan.models.kimi_k3.model import KimiK3MultimodalModel
from torchtitan.models.qwen3_5.vision_encoder import (
    _compute_2d_positions,
    _compute_learned_pos_embeds,
    PatchMerger,
)


class TestPackedVision(unittest.TestCase):
    def test_dummy_vision_inputs_have_encoder_input_type(self) -> None:
        dp_axis = spmd.MeshAxis.of(2, 4)
        cp_axis = spmd.MeshAxis.of(2, 2)
        tp_axis = spmd.MeshAxis.of(2, 1)

        with spmd.set_current_mesh(
            {"dp": dp_axis, "cp": cp_axis, "tp": tp_axis},
            local_axes=(dp_axis,),
        ):
            with typecheck(strict_mode="strict", local=False):
                pixel_values_TP, grid_thw_N3 = build_dummy_vision_inputs(
                    patch_dim=5,
                    grid_thw=(1, 2, 3),
                    device=torch.device("cpu"),
                )

        expected_type = {dp_axis: spmd.V, cp_axis: spmd.I, tp_axis: spmd.I}
        self.assertEqual(spmd.get_local_type(pixel_values_TP), expected_type)
        self.assertEqual(spmd.get_local_type(grid_thw_N3), expected_type)

    def test_add_zero_vision_dependency(self) -> None:
        inputs_TD = torch.randn(4, 3, requires_grad=True)
        vision_output_VD = torch.randn(2, 3, requires_grad=True)
        vision_gradient_is_contiguous = []
        vision_output_VD.register_hook(
            lambda grad: vision_gradient_is_contiguous.append(grad.is_contiguous())
        )

        result_TD = add_zero_vision_dependency(inputs_TD, vision_output_VD)
        result_TD.sum().backward()

        torch.testing.assert_close(result_TD, inputs_TD, rtol=0, atol=0)
        torch.testing.assert_close(
            vision_output_VD.grad, torch.zeros_like(vision_output_VD)
        )
        self.assertEqual(vision_gradient_is_contiguous, [True])

    def test_zero_vision_dependency_preserves_token_type(self) -> None:
        dp_axis = spmd.MeshAxis.of(2, 2)
        tp_axis = spmd.MeshAxis.of(2, 1)
        inputs_TD = torch.randn(4, 3, requires_grad=True)
        vision_output_VD = torch.randn(2, 3, requires_grad=True)
        input_type = {dp_axis: spmd.V, tp_axis: spmd.R}
        input_spec = spmd.PartitionSpec(dp_axis, None)

        with spmd.set_current_mesh(
            {"dp": dp_axis, "tp": tp_axis},
            local_axes=(dp_axis,),
        ):
            spmd.assert_type(inputs_TD, input_type, input_spec)
            spmd.assert_type(
                vision_output_VD,
                {dp_axis: spmd.V, tp_axis: spmd.R},
            )
            with typecheck(strict_mode="strict", local=False):
                result_TD = add_zero_vision_dependency(
                    inputs_TD,
                    vision_output_VD,
                )
                result_TD.backward(torch.ones(1, 3).expand_as(result_TD))

        self.assertEqual(spmd.get_local_type(result_TD), input_type)
        self.assertEqual(spmd.get_partition_spec(result_TD), input_spec)

    def test_kimi_text_only_paths_run_dummy_vision_encoder(self) -> None:
        class RecordingVisionEncoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_embed = nn.Linear(4, 4, bias=False)
                self.merge_kernel_size = (1, 1)
                self.num_calls = 0

            def forward(
                self, pixel_values: torch.Tensor, *, grid_thw: torch.Tensor
            ) -> torch.Tensor:
                self.num_calls += 1
                return self.patch_embed(pixel_values)

        for model_type in (KimiK25Model, KimiK3MultimodalModel):
            with self.subTest(model_type=model_type.__name__):
                model = model_type.__new__(model_type)
                nn.Module.__init__(model)
                model.tok_embeddings = nn.Embedding(8, 4)
                encoder = RecordingVisionEncoder()
                model.vision_encoder = encoder
                tokens = torch.tensor([3, 4])
                expected_TD = model.tok_embeddings(tokens)

                result_TD = model._prepare_multimodal_embeds(
                    tokens,
                    pixel_values=None,
                    grid_thw=None,
                    special_tokens=None,
                )
                result_TD.sum().backward()

                torch.testing.assert_close(result_TD, expected_TD, rtol=0, atol=0)
                self.assertEqual(encoder.num_calls, 1)
                self.assertIsNotNone(encoder.patch_embed.weight.grad)
                torch.testing.assert_close(
                    encoder.patch_embed.weight.grad,
                    torch.zeros_like(encoder.patch_embed.weight),
                )

    def test_collator_flattens_text_segments(self) -> None:
        tokenizer = type("Tokenizer", (), {"pad_id": 99})()
        context = SimpleNamespace(
            tokenizer=tokenizer,
            num_tokens_per_microbatch=8,
            max_context_length=4,
            num_mtp_layers=0,
            vision_processor=None,
            build_mrope_positions=False,
        )
        collator = MultiModalCollator.Config().build(context=context)
        batch = [
            {
                "input_ids": torch.tensor([1, 2, 3, 4, 5]),
                "labels": torch.tensor([1, 2, 3, 4, 5]),
                "positions": torch.tensor([0, 1, 2, 3, 4]),
            },
            {
                "input_ids": torch.tensor([6, 7, 8]),
                "labels": torch.tensor([6, 7, 8]),
                "positions": torch.tensor([0, 1, 2]),
            },
        ]

        inputs_T, labels_T, positions_T, padding_mask_T = collator.collate_text(batch)

        torch.testing.assert_close(inputs_T, torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]))
        torch.testing.assert_close(labels_T, torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]))
        torch.testing.assert_close(positions_T, torch.tensor([0, 1, 2, 3, 4, 0, 1, 2]))
        self.assertFalse(padding_mask_T.any())

    def test_collator_resets_long_padding_positions(self) -> None:
        tokenizer = type("Tokenizer", (), {"pad_id": 99})()
        context = SimpleNamespace(
            tokenizer=tokenizer,
            num_tokens_per_microbatch=10,
            max_context_length=4,
            num_mtp_layers=0,
            vision_processor=None,
            build_mrope_positions=False,
        )
        collator = MultiModalCollator.Config().build(context=context)
        batch = [
            {
                "input_ids": torch.tensor([1, 2, 3]),
                "labels": torch.tensor([1, 2, 3]),
                "positions": torch.tensor([0, 1, 2]),
            }
        ]

        _, labels, positions, padding_mask = collator.collate_text(batch)

        torch.testing.assert_close(labels[3:], torch.full((7,), IGNORE_INDEX))
        torch.testing.assert_close(
            positions, torch.tensor([0, 1, 2, 0, 1, 2, 3, 0, 1, 2])
        )
        # The tail is padding regardless of how its positions were filled in.
        torch.testing.assert_close(padding_mask, torch.tensor([False] * 3 + [True] * 7))

    def test_collator_counts_partial_temporal_patch(self) -> None:
        resize = PixelBudgetResize.Config(min_pixels=65_536, max_pixels=16_777_216)
        vision_processor = VisionProcessor.Config(
            patch_size=1,
            temporal_patch_size=2,
            spatial_merge_size=1,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
            resize=resize,
            patch_order="block",
            video_resize=resize,
        ).build()
        collator = MultiModalCollator.Config(max_images_per_microbatch=1).build(
            context=SimpleNamespace(
                tokenizer=None,
                num_tokens_per_microbatch=0,
                max_context_length=0,
                num_mtp_layers=0,
                vision_processor=vision_processor,
                build_mrope_positions=False,
            )
        )
        # Three frames at two frames per temporal patch are two vision entries.
        batch = [{"pixel_values_videos": [torch.empty(3, 1, 1, 1)]}]

        with self.assertRaisesRegex(ValueError, "2 vision entries"):
            collator(batch)

    def test_qwen_position_embeddings_are_packed(self) -> None:
        grids = [[1, 2, 2], [2, 2, 2]]
        learned_pos = _compute_learned_pos_embeds(
            torch.randn(16, 4),
            grids,
            num_grid_per_side=4,
            spatial_merge_size=1,
            dim=4,
        )
        positions = _compute_2d_positions(
            grids,
            spatial_merge_size=1,
            device=torch.device("cpu"),
        )

        self.assertEqual(learned_pos.shape, (12, 4))
        torch.testing.assert_close(
            positions, torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).repeat(3, 1)
        )

    def test_qwen_patch_merger_keeps_packed_order(self) -> None:
        merger = PatchMerger(
            PatchMerger.Config(
                spatial_merge_size=2,
                merged_hidden_size=8,
                norm=LayerNorm.Config(normalized_shape=2),
                fc1=Linear.Config(in_features=8, out_features=8),
                fc2=Linear.Config(in_features=8, out_features=8),
            )
        )
        merger.norm = nn.Identity()
        merger.linear_fc1 = nn.Identity()
        merger.act_fn = nn.Identity()
        merger.linear_fc2 = nn.Identity()
        x_TD = torch.arange(24).view(12, 2)

        merged_MK = merger(x_TD)

        torch.testing.assert_close(merged_MK, x_TD.view(3, 8))

    def test_kimi_position_embeddings_are_packed(self) -> None:
        grids = [[1, 2, 2], [2, 2, 2]]
        learned_pos = _compute_kimi_learned_pos_embeds(
            torch.randn(2, 2, 4), grids, interpolation_mode="bicubic"
        )
        positions = _compute_kimi_2d_positions(grids, device=torch.device("cpu"))

        self.assertEqual(learned_pos.shape, (12, 4))
        torch.testing.assert_close(
            positions, torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).repeat(3, 1)
        )

    def test_kimi_temporal_pool_and_spatial_merge_are_packed(self) -> None:
        hidden_TD = torch.arange(12, dtype=torch.float32).view(12, 1).requires_grad_()

        merged_MK = _tpool_patch_merger(
            hidden_TD,
            grids=[[1, 2, 2], [2, 2, 2]],
            merge_kernel_size=(2, 2),
        )

        expected_MK = torch.tensor([[0.0, 1.0, 2.0, 3.0], [6.0, 7.0, 8.0, 9.0]])
        torch.testing.assert_close(merged_MK, expected_MK, rtol=0, atol=0)

        grad_MK = torch.tensor([[1.0, 2.0, 3.0, 4.0], [6.0, 8.0, 10.0, 12.0]])
        merged_MK.backward(grad_MK)
        expected_grad_TD = torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0, 3.0, 4.0, 5.0, 6.0]
        ).view_as(hidden_TD)
        torch.testing.assert_close(hidden_TD.grad, expected_grad_TD, rtol=0, atol=0)

    def test_kimi_single_frame_merge_order_and_gradients(self) -> None:
        hidden_TD = torch.arange(32, dtype=torch.float32).view(16, 2).requires_grad_()

        merged_MK = _tpool_patch_merger(
            hidden_TD,
            grids=[[1, 2, 4], [1, 2, 4]],
            merge_kernel_size=(2, 2),
        )

        patch_order = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
        expected_MK = hidden_TD.detach()[patch_order].reshape(4, 8)
        torch.testing.assert_close(merged_MK, expected_MK, rtol=0, atol=0)

        grad_MK = torch.arange(1, 33, dtype=torch.float32).view(4, 8)
        merged_MK.backward(grad_MK)
        expected_grad_TD = torch.empty_like(hidden_TD)
        expected_grad_TD[patch_order] = grad_MK.view_as(hidden_TD)
        torch.testing.assert_close(hidden_TD.grad, expected_grad_TD, rtol=0, atol=0)

    def test_scatter_vision_embeds_uses_packed_layout(self) -> None:
        inputs_TD = torch.zeros(5, 2, requires_grad=True)
        vision_TD = torch.arange(8, dtype=torch.float64).view(4, 2).requires_grad_()

        result_TD = scatter_vision_embeds(
            inputs_TD,
            vision_embeds=vision_TD,
            vision_positions=[(0, 0, 2), (1, 3, 2)],
        )

        torch.testing.assert_close(result_TD[:2], vision_TD[:2].float())
        torch.testing.assert_close(result_TD[3:], vision_TD[2:].float())
        torch.testing.assert_close(result_TD[2], torch.zeros(2))
        # The input can alias a no-op TP gather's input, so it is not written.
        torch.testing.assert_close(inputs_TD, torch.zeros(5, 2))

        grad_TD = torch.arange(10, dtype=inputs_TD.dtype).view(5, 2)
        result_TD.backward(grad_TD)
        expected_text_grad = torch.zeros_like(grad_TD)
        expected_text_grad[2] = grad_TD[2]
        torch.testing.assert_close(inputs_TD.grad, expected_text_grad)
        torch.testing.assert_close(vision_TD.grad, grad_TD[[0, 1, 3, 4]].double())

    def test_gather_vision_embeds_uses_packed_bank_indices(self) -> None:
        inputs_TD = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            requires_grad=True,
        )
        vision_bank_VD = torch.tensor(
            [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        vision_bank_indices_T = torch.tensor([-1, 2, 0, 2])

        result_TD = gather_vision_embeds(
            inputs_TD,
            vision_bank_VD=vision_bank_VD,
            vision_bank_indices_T=vision_bank_indices_T,
        )

        expected_TD = torch.tensor(
            [[1.0, 2.0], [30.0, 31.0], [10.0, 11.0], [30.0, 31.0]]
        )
        self.assertEqual(result_TD.dtype, inputs_TD.dtype)
        torch.testing.assert_close(result_TD, expected_TD)
        result_TD.sum().backward()
        torch.testing.assert_close(
            inputs_TD.grad,
            torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        )
        torch.testing.assert_close(
            vision_bank_VD.grad,
            torch.tensor([[1.0, 1.0], [0.0, 0.0], [2.0, 2.0]], dtype=torch.float64),
        )

    def test_gather_vision_embeds_accepts_empty_bank(self) -> None:
        inputs_TD = torch.randn(4, 3)

        result_TD = gather_vision_embeds(
            inputs_TD,
            vision_bank_VD=torch.empty(0, 3),
            vision_bank_indices_T=torch.full((4,), -1),
        )

        torch.testing.assert_close(result_TD, inputs_TD)

    def test_vision_fusion_preserves_token_sharding(self) -> None:
        dp_axis = spmd.MeshAxis.of(2, 4)
        cp_axis = spmd.MeshAxis.of(2, 2)
        tp_axis = spmd.MeshAxis.of(2, 1)
        inputs_TD = torch.zeros(3, 2)
        vision_bank_VD = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        vision_bank_indices_T = torch.tensor([0, -1, 1])
        token_type = {dp_axis: spmd.V, cp_axis: spmd.V, tp_axis: spmd.V}
        token_spec = spmd.PartitionSpec((dp_axis, cp_axis, tp_axis), None)
        index_spec = spmd.PartitionSpec((dp_axis, cp_axis, tp_axis))

        with spmd.set_current_mesh(
            {"dp": dp_axis, "cp": cp_axis, "tp": tp_axis},
            local_axes=(dp_axis,),
        ):
            spmd.assert_type(inputs_TD, token_type, token_spec)
            spmd.assert_type(
                vision_bank_VD,
                {dp_axis: spmd.V, cp_axis: spmd.R, tp_axis: spmd.R},
            )
            spmd.assert_type(
                vision_bank_indices_T,
                token_type,
                index_spec,
            )
            with typecheck(strict_mode="strict", local=False):
                gathered_TD = gather_vision_embeds(
                    inputs_TD,
                    vision_bank_VD=vision_bank_VD,
                    vision_bank_indices_T=vision_bank_indices_T,
                )

                scattered_TD = scatter_vision_embeds(
                    inputs_TD,
                    vision_embeds=vision_bank_VD,
                    vision_positions=[(0, 0, 1), (1, 2, 1)],
                )

        for result_TD in (gathered_TD, scattered_TD):
            self.assertEqual(spmd.get_local_type(result_TD), token_type)
            self.assertEqual(spmd.get_partition_spec(result_TD), token_spec)


if __name__ == "__main__":
    unittest.main()
