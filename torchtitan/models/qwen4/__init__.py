# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.models.qwen3_8_flash_next.model import (
    Qwen38FlashNextModel,
    Qwen38FlashNextMultimodalModel,
)

from .flavors import (
    build_model_config,
    MODEL_FLAVORS,
    QWEN4_SPECIAL_TOKENS,
    QWEN4_VISION_PROCESSOR_KWARGS,
)

Qwen4MoeModel = Qwen38FlashNextModel
Qwen4MoeMultimodalModel = Qwen38FlashNextMultimodalModel

__all__ = [
    "MODEL_FLAVORS",
    "QWEN4_SPECIAL_TOKENS",
    "QWEN4_VISION_PROCESSOR_KWARGS",
    "build_model_config",
    "Qwen4MoeModel",
    "Qwen4MoeMultimodalModel",
]
