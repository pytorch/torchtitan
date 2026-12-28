# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer 1.5 RL configurations.

The 1.5 text decoder is the 1.0 one, so the 30B text recipes are the released 1.0 RL
recipes (``torchtitan_recipes/rl/``) with public muse_glimmer's 30B text model, this
package's 1.5 renderer and the 1.5 checkpoint; data, loss, optimizer and sampling are
unchanged. The search_r1 recipe also drafts with the released DFlash 2 assistant
(``./assets/hf/Muse-Glimmer-1.5-30B-assistant``) on two one-GPU generators. The image
recipe trains this package's ``30B_mm`` flavor on Geometry3K diagrams.

Run with, e.g.::

    python -m torchtitan.rl.train --module torchtitan_recipes.rl.muse_glimmer1_5 \\
        --config rl_grpo_muse_glimmer1_5_30b_search_r1
"""

from __future__ import annotations

import dataclasses

from renderers import CustomRendererConfig

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.renderer import from_renderers
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.muse_glimmer1_5 import (
    build_model_config,
    MUSE_GLIMMER1_5_30B_VISION_PROCESSOR_KWARGS,
)
from torchtitan.observability.metrics import WandBLogger
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.generator.vllm.config import VLLMCudaGraphConfig
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan.rl.generator.vllm.speculative import DFlash2Drafter
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.data import IterableRolloutDataLoader
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker, Rollouter
from torchtitan.rl.rollout.rubric import Rubric
from torchtitan.rl.rollout.token_env import TokenEnv
from torchtitan.rl.trainer.losses import GRPOLoss
from torchtitan.rl.trainer.trainer import Trainer

from torchtitan_recipes.rl.model_configs import build_rl_model_configs
from torchtitan_recipes.rl.search_r1 import rl_grpo_muse_glimmer_30b_search_r1

MUSE_GLIMMER1_5_HF_ASSETS_PATH = "./assets/hf/Muse-Glimmer-1.5-30B"
MUSE_GLIMMER1_5_DRAFT_HF_ASSETS_PATH = "./assets/hf/Muse-Glimmer-1.5-30B-assistant"
_RENDERER = "torchtitan.models.muse_glimmer1_5.renderer.MuseGlimmerRenderer"


def _with_glimmer_1_5(
    config: Controller.Config,
    *,
    dump_folder: str,
    seq_len: int,
    hf_assets_path: str,
    renderer: CustomRendererConfig,
    drafter: DFlash2Drafter.Config | None,
) -> Controller.Config:
    """``config`` with the 1.5 model, renderer and checkpoint, FULL vLLM CUDA graphs
    (the 1.0 recipes run without), the generator's ``drafter`` and its own dump folder,
    so 1.0 and 1.5 runs side by side don't share checkpoints; the rest unchanged."""
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        "30B",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=config.trainer.parallelism,
        generator_parallelism=config.generator.parallelism,
        # TODO: bf16 logits. LMHeadFP32OutputTransform can't convert Muse Glimmer's
        # SoftCappedLinear head; it needs a HiMidLoLinear-based variant with the soft cap.
        fp32_lm_head=False,
    )
    return dataclasses.replace(
        config,
        dump_folder=dump_folder,
        hf_assets_path=hf_assets_path,
        renderer=from_renderers(renderer),
        trainer=dataclasses.replace(config.trainer, model=trainer_model),
        generator=dataclasses.replace(
            config.generator,
            model=generator_model,
            engine=VLLMEngine.Config(
                cuda_graph=VLLMCudaGraphConfig(mode="FULL"), drafter=drafter
            ),
        ),
    )


def rl_grpo_muse_glimmer1_5_30b_search_r1(
    *,
    hf_assets_path: str = MUSE_GLIMMER1_5_HF_ASSETS_PATH,
    draft_hf_assets_path: str = MUSE_GLIMMER1_5_DRAFT_HF_ASSETS_PATH,
) -> Controller.Config:
    """``rl_grpo_muse_glimmer_30b_search_r1`` for Muse Glimmer 1.5, drafting with the
    released DFlash 2 assistant.

    8 GPUs: 6 trainer (FSDP=3 x TP=2) + 2 one-GPU generators (drafts need generator
    TP 1), each holding the whole 30B target, so the generators need B200/GB300-class
    memory. Each step drafts 7 tokens, not the checkpoint's 15: with up to 128
    rollouts per generator, verifying more costs more than the extra accepted tokens
    save (a larger block also needs a larger ``generator.max_num_batched_tokens``).
    Reasoning effort "high" (strength 256) is the 1.5 counterpart of 1.0's
    default "high"; the 1.5 template's own default, "xhigh", spends more of the 4K
    response budget on reasoning.
    """
    config = rl_grpo_muse_glimmer_30b_search_r1()
    config = dataclasses.replace(
        config,
        num_generators=2,
        generator=dataclasses.replace(
            config.generator,
            parallelism=dataclasses.replace(
                config.generator.parallelism, tensor_parallel_degree=1
            ),
        ),
    )
    return _with_glimmer_1_5(
        config,
        dump_folder="outputs/rl/muse_glimmer1_5_30b_search_r1",
        seq_len=4096,
        hf_assets_path=hf_assets_path,
        renderer=CustomRendererConfig(import_path=_RENDERER, reasoning_effort="high"),
        drafter=DFlash2Drafter.Config(
            hf_assets_path=draft_hf_assets_path, block_size=8
        ),
    )


def rl_grpo_muse_glimmer1_5_30b_terminal_bench(
    *, hf_assets_path: str = MUSE_GLIMMER1_5_HF_ASSETS_PATH
) -> Controller.Config:
    """``rl_grpo_muse_glimmer_30b_terminal_bench`` for Muse Glimmer 1.5.

    16 GPUs: 8 trainer (FSDP=4 x TP=2) and 4 generators (TP=2 each), 16K context, low
    reasoning effort. Needs ``verifiers``, imported here so the other recipes do not.
    """
    from torchtitan_recipes.rl.verifiers_terminal_bench import (
        rl_grpo_muse_glimmer_30b_terminal_bench,
    )

    return _with_glimmer_1_5(
        rl_grpo_muse_glimmer_30b_terminal_bench(),
        dump_folder="outputs/rl/muse_glimmer1_5_30b_terminal_bench",
        seq_len=16384,
        hf_assets_path=hf_assets_path,
        renderer=CustomRendererConfig(import_path=_RENDERER, reasoning_effort="low"),
        drafter=None,
    )


def _geometry3k_rollouter(*, max_rollout_tokens: int) -> Rollouter.Config:
    """Geometry3K rollouts graded by Math-Verify; imported here because Math-Verify
    (``torchtitan/rl/examples/dapo_math/requirements.txt``) is an example dependency."""
    from torchtitan.rl.examples.dapo_math import RewardMathVerify
    from torchtitan.rl.examples.geometry3k import Geometry3kDataset, Geometry3kEnv

    from torchtitan_recipes.rl.geometry3k import GEOMETRY3K_IMAGE_DIR

    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=Geometry3kDataset.Config(
                split="train", image_dir=GEOMETRY3K_IMAGE_DIR, seed=42
            )
        ),
        validation_dataset=Geometry3kDataset.Config(
            split="test", image_dir=GEOMETRY3K_IMAGE_DIR, seed=99
        ),
        worker=MessageEnvRolloutWorker.Config(
            rubric=Rubric.Config(reward_fns=[RewardMathVerify.Config(weight=1.0)]),
            message_env=Geometry3kEnv.Config(),
            token_env=TokenEnv.Config(max_rollout_tokens=max_rollout_tokens),
        ),
    )


def rl_grpo_muse_glimmer1_5_30b_mm_geometry3k(
    *, hf_assets_path: str = MUSE_GLIMMER1_5_HF_ASSETS_PATH
) -> Controller.Config:
    """Muse Glimmer 1.5 30B on Geometry3K with the diagram (8 GPUs).

    6 trainer (FSDP=3 x TP=2) + 2 generator (TP=2, <= the 2 KV heads); the vision tower
    trains with the rest of the model. Diagrams resize to the released processor's grid
    (the closest-aspect-ratio multiple of the merged patch size, each side rounded up or
    down, at most 4096 tokens; Geometry3K's are a few hundred), plus a short problem and
    up to 3072 response tokens at medium reasoning effort. Validation runs all 601 test
    problems at the start and the end.
    """
    seq_len = 4096
    trainer_parallelism = ParallelismConfig(
        data_parallel_shard_degree=3,
        tensor_parallel_degree=2,
    )
    generator_parallelism = InferenceParallelismConfig(tensor_parallel_degree=2)
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        "30B_mm",
        seq_len=seq_len,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
        fp32_lm_head=False,
    )
    return Controller.Config(
        hf_assets_path=hf_assets_path,
        dump_folder="outputs/rl/muse_glimmer1_5_30b_mm_geometry3k",
        async_loop=AsyncLoopConfig(
            num_training_steps=100,
            num_prompts_per_train_step=16,
            num_samples_per_prompt=8,
            validation=ValidationConfig(steps=601),
        ),
        rollouter=_geometry3k_rollouter(max_rollout_tokens=seq_len),
        vision_processor=VisionProcessor.Config(
            **MUSE_GLIMMER1_5_30B_VISION_PROCESSOR_KWARGS
        ),
        renderer=from_renderers(
            CustomRendererConfig(import_path=_RENDERER, reasoning_effort="medium")
        ),
        metrics=MetricsProcessor.Config(loggers=[WandBLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(
                    optimizers=[AdamW.Config(pattern=r".*", lr=1e-6)]
                ),
                lr_scheduler=LRSchedulersContainer.Config(
                    warmup_steps=0, min_lr_factor=1.0
                ),
            ),
            training=TrainingConfig(
                disable_accelerator_graphs=True,
                preprocess_microbatch_groups_lazily=True,
                num_tokens_per_microbatch_per_dp_rank=seq_len,
            ),
            activation_remat=FullActivationRematConfig(),
            parallelism=trainer_parallelism,
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True,
                interval=50,
                last_save_model_only=False,
                keep_latest_k=3,
            ),
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=GRPOLoss.Config(
                    global_vocab_size=decoder_vocab_size(trainer_model)
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            parallelism=generator_parallelism,
            engine=VLLMEngine.Config(cuda_graph=VLLMCudaGraphConfig(mode="FULL")),
            checkpointer=None,
            sampling=SamplingConfig(temperature=1.0, top_p=1.0, max_tokens=3072),
        ),
    )
