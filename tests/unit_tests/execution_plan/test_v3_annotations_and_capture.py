# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for V3 declarative component annotations, OCP ComponentMatcherRegistry, and sub-block capture."""

import torch
import torch.nn as nn

from torchtitan.distributed.execution_plan import (
    ComponentMatcher,
    ComponentRole,
    ComponentSpec,
    annotate_model,
    build_default_component_registry,
    component,
    get_component_spec,
    mark_component,
)
from torchtitan.distributed.execution_plan.capture import (
    OptimizerSpec,
    build_task_graph,
    capture_model_graph,
)


@component(
    role=ComponentRole.MOE_EXPERTS,
    parallel_axes=("ep", "dp_shard"),
    micro_chunkable=True,
    expert_dim=0,
)
class WeirdCustomExpertBank(nn.Module):
    """Non-HuggingFace expert container with completely custom attribute names."""

    def __init__(self, num_e: int = 8, dim: int = 32) -> None:
        super().__init__()
        self.top_k = 2
        self.bank_a = nn.Parameter(torch.randn(num_e, dim, dim))
        self.bank_b = nn.Parameter(torch.randn(num_e, dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.bank_a[0] @ self.bank_b[0]


class WeirdHybridLayer(nn.Module):
    """Layer mixing an attention branch and a custom-named MoE branch."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.branch_attn = nn.Linear(dim, dim)
        self.branch_weird_moe = WeirdCustomExpertBank(num_e=8, dim=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.branch_attn(x)
        return h + self.branch_weird_moe(h)


class WeirdModel(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.layers = nn.ModuleList([WeirdHybridLayer(dim), WeirdHybridLayer(dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_declarative_annotations_and_capture_exact_expert_bytes() -> None:
    model = WeirdModel(dim=32)
    sample = torch.randn(2, 8, 32)
    spec = get_component_spec(model.layers[0].branch_weird_moe)
    assert spec is not None
    assert spec.role == ComponentRole.MOE_EXPERTS
    assert spec.micro_chunkable is True

    captured = capture_model_graph(
        model,
        (sample,),
        atomic_type_names=("WeirdHybridLayer",),
        optimizer_spec=OptimizerSpec(kind="AdamW", bytes_per_param=8),
    )
    graph = build_task_graph(captured, num_microbatches=2, split_bw=False)
    assert any(a.is_moe and a.num_experts == 8 and a.top_k == 2 for a in graph.archetypes)

    expected_expert_bytes = sum(
        p.numel() * p.element_size() for p in model.layers[0].branch_weird_moe.parameters()
    )
    assert expected_expert_bytes > 0
    assert any(s.expert_param_bytes == expected_expert_bytes for s in graph.states)


def test_annotate_model_enables_fine_grained_sub_block_capture() -> None:
    model = WeirdModel(dim=32)
    count = annotate_model(
        model,
        {
            "layers.*.branch_attn": ComponentSpec(
                role=ComponentRole.ATTENTION,
                parallel_axes=("tp", "cp"),
                atomic_boundary=True,
                remat_group="attn",
            ),
            "layers.*.branch_weird_moe": ComponentSpec(
                role=ComponentRole.MOE_EXPERTS,
                parallel_axes=("ep", "dp_shard"),
                micro_chunkable=True,
                atomic_boundary=True,
                remat_group="ffn",
            ),
        },
    )
    assert count == 4

    sample = torch.randn(2, 8, 32)
    captured = capture_model_graph(
        model,
        (sample,),
        atomic_type_names=("WeirdHybridLayer",),
    )
    # Because inner sub-components declared `atomic_boundary=True`, capture descends past
    # `WeirdHybridLayer` and exposes `branch_attn` and `branch_weird_moe` as separate units!
    fqns = [s.fqn for s in captured.steps]
    assert "layers.0.branch_attn" in fqns
    assert "layers.0.branch_weird_moe" in fqns
    assert "layers.1.branch_attn" in fqns
    assert "layers.1.branch_weird_moe" in fqns


def test_open_closed_custom_component_matcher_plugin() -> None:
    class VisionPatchMatcher(ComponentMatcher):
        priority = 75

        def match(self, fqn: str, module: nn.Module, root_model: nn.Module | None = None) -> ComponentSpec | None:
            del root_model
            if isinstance(module, nn.Conv2d) and "patch" in fqn:
                return ComponentSpec(
                    role=ComponentRole.VISION_ENCODER,
                    parallel_axes=("dp_shard",),
                    atomic_boundary=True,
                )
            return None

    reg = build_default_component_registry()
    reg.register(VisionPatchMatcher())
    conv = nn.Conv2d(3, 16, kernel_size=4)
    resolved = reg.resolve("vision.patch_embed", conv)
    assert resolved is not None
    assert resolved.role == ComponentRole.VISION_ENCODER

    # Explicit `mark_component` (priority 100) always overrides lower-priority matchers.
    mark_component(conv, role=ComponentRole.CUSTOM, parallel_axes=("dp_replicate",))
    overridden = reg.resolve("vision.patch_embed", conv)
    assert overridden is not None
    assert overridden.role == ComponentRole.CUSTOM
