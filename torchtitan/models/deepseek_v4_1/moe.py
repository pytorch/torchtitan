# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V4.1's FP32 expert activation and its MoE with a second, image-token expert bias.

E: experts, R: routed tokens, F: expert features.
"""

from dataclasses import dataclass

import torch

from torchtitan.models.common.activation import LimitedSwiGLU
from torchtitan.models.common.moe import MoE


class Float32LimitedSwiGLU(LimitedSwiGLU):
    """Clamp and activate in FP32, then round once, as DeepSeek's ``Expert`` does:
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L843

    BF16 ops would round after both the SiLU and the product.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(LimitedSwiGLU.Config):
        pass

    def _activation_fn(  # pyrefly: ignore [bad-param-name-override]
        self, gate_RF, up_RF
    ):
        return super()._activation_fn(gate_RF.float(), up_RF.float()).to(gate_RF.dtype)


class ModalityMoE(MoE):
    """Shared MoE plus ``expert_bias_vl_E``, the bias DeepSeek's gate uses for
    image tokens; the text model keeps it so checkpoints round-trip:
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L809
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        def __post_init__(self):
            super(ModalityMoE.Config, self).__post_init__()
            if self.load_balance_coeff is None:
                raise ValueError(
                    "V4.1 modality routing requires expert biases; use freeze_expert_bias to freeze updates."
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self.register_buffer(
            "expert_bias_vl_E",
            torch.zeros(config.num_experts, dtype=torch.float32),
            persistent=True,
        )

    def _init_self_buffers(self, *, buffer_device=None):
        super()._init_self_buffers(buffer_device=buffer_device)
        assert self.expert_bias_E is not None
        self.expert_bias_vl_E = torch.zeros_like(self.expert_bias_E)
