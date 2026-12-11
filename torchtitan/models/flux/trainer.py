# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard, MixedPrecisionPolicy

from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    enable_fsdp_reduce_scatter_native_copy,
    enable_fsdp_symm_mem,
    resolve_fsdp_mesh,
)
from torchtitan.distributed.spmd_types import annotate_replicated_parameters
from torchtitan.models.flux.autoencoder import load_ae
from torchtitan.models.flux.model import FluxModel
from torchtitan.models.flux.tokenizer import FluxTokenizerContainer
from torchtitan.models.flux.validator import FluxValidator, SamplingConfig
from torchtitan.trainer import Trainer


@dataclass(kw_only=True, slots=True)
class FluxEncoderConfig:
    """Configuration for Flux encoders (T5 text encoder, CLIP text encoder, and autoencoder)."""

    t5_encoder: str = ""
    """Override for the T5 text encoder version/path. Empty uses the flavor default."""
    clip_encoder: str = ""
    """Override for the CLIP encoder version/path. Empty uses the flavor default."""
    autoencoder_path: str = "assets/hf/FLUX.1-dev/ae.safetensors"
    """Autoencoder checkpoint path to load. This should be a local path referring to a safetensors file."""
    random_init: bool = False
    """If True, initialize encoders with random weights instead of loading pretrained weights (for testing only)."""


@dataclass(kw_only=True, slots=True)
class Inference:
    """Inference configuration"""

    save_img_folder: str = "inference_results"
    """Path to save the inference results"""
    prompts_path: str = "./torchtitan/models/flux/inference/prompts.txt"
    """Path to file with newline separated prompts to generate images for"""
    local_batch_size: int = 2
    """Batch size for inference"""
    img_size: int = 256
    """Image size for inference"""
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    """Sampling configuration for image generation"""


class FluxTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        # Overwrite parent class tokenizer
        tokenizer: FluxTokenizerContainer.Config = (  # pyrefly: ignore [bad-override]
            field(default_factory=FluxTokenizerContainer.Config)
        )
        validator: FluxValidator.Config | None = None  # pyrefly: ignore [bad-override]
        encoder: FluxEncoderConfig = field(default_factory=FluxEncoderConfig)
        """Configuration for Flux encoders (T5 text encoder, CLIP text encoder, and autoencoder)."""
        inference: Inference = field(default_factory=Inference)

        def __post_init__(self) -> None:
            Trainer.Config.__post_init__(self)
            if self.parallelism.pipeline_parallel_degree > 1:
                raise ValueError(
                    "Flux does not support pipeline parallelism. Set "
                    "parallelism.pipeline_parallel_degree to 1."
                )
            if (
                self.parallelism.context_parallel_degree > 1
                and self.parallelism.context_parallel_load_balancer is not None
            ):
                raise ValueError(
                    "Flux context parallelism only supports contiguous sharding "
                    "because image and text inputs may have different sequence "
                    "lengths. Set context_parallel_load_balancer to None."
                )

    def __init__(self, config: Config):
        super().__init__(config)

        # Flux samples diffusion noise and timesteps during each model step, so
        # data-parallel ranks need distinct model RNG streams. Dataset
        # transformations such as prompt dropout use Grain's separate RNG.
        distinct_seed_mesh_axes = ["cp", "dp_shard", "dp_replicate"]
        dist_utils.set_determinism(
            self.engine.parallelism_context,
            self.engine.device,
            config.debug,
            distinct_seed_mesh_axes=distinct_seed_mesh_axes,
        )

        # NOTE: self._dtype is the data type used for encoders (image encoder, T5 text encoder, CLIP text encoder).
        # We cast the encoders and it's input/output to this dtype.  If FSDP with mixed precision training is not used,
        # the dtype for encoders is torch.float32 (default dtype for Flux Model).
        # Otherwise, we use the same dtype as mixed precision training process.
        self._dtype = (
            TORCH_DTYPE_MAP[config.precision.param_dtype]
            if self.engine.parallelism_context.dp_shard_enabled
            else torch.float32
        )

        # load components
        model_args = config.model
        assert isinstance(model_args, FluxModel.Config)

        self.autoencoder = load_ae(
            config.encoder.autoencoder_path,
            model_args.autoencoder,
            device=self.engine.device,
            dtype=self._dtype,
            random_init=config.encoder.random_init,
        )

        # Use the encoder configs from the model flavor, overriding version
        # and random_init from the trainer encoder config if set.
        clip_encoder_config = model_args.clip_encoder
        t5_encoder_config = model_args.t5_encoder
        self.clip_encoder = (
            replace(
                clip_encoder_config,
                version=config.encoder.clip_encoder or clip_encoder_config.version,
                random_init=config.encoder.random_init,
            )
            .build()
            .to(device=self.engine.device, dtype=self._dtype)
        )

        self.t5_encoder = (
            replace(
                t5_encoder_config,
                version=config.encoder.t5_encoder or t5_encoder_config.version,
                random_init=config.encoder.random_init,
            )
            .build()
            .to(device=self.engine.device, dtype=self._dtype)
        )

        # Apply FSDP to the T5 model / CLIP model
        self.t5_encoder, self.clip_encoder = self._parallelize_encoders(
            t5_model=self.t5_encoder,
            clip_model=self.clip_encoder,
            parallelism_context=self.engine.parallelism_context,
            precision=config.precision,
            cpu_offload=config.parallelism.storage_sharding.enable_cpu_offloading,
            symm_mem_scope=config.parallelism.storage_sharding.symm_mem_scope,
            reduce_scatter_native_copy=config.parallelism.storage_sharding.reduce_scatter_native_copy,
        )
        self.engine.preprocess_inputs_kwargs = {
            "autoencoder": self.autoencoder,
            "clip_encoder": self.clip_encoder,
            "t5_encoder": self.t5_encoder,
            "dtype": self._dtype,
        }

        if config.validator is not None:
            # pyrefly: ignore [missing-attribute]
            self.validator.flux_init(
                device=self.engine.device,
                _dtype=self._dtype,
                autoencoder=self.autoencoder,
                t5_encoder=self.t5_encoder,
                clip_encoder=self.clip_encoder,
                dump_folder=config.dump_folder,
            )

    def _parallelize_encoders(
        self,
        *,
        t5_model,
        clip_model,
        parallelism_context,
        precision,
        cpu_offload,
        symm_mem_scope,
        reduce_scatter_native_copy,
    ):
        mp_policy = MixedPrecisionPolicy(
            param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
            reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
        )
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        fsdp_config: dict[str, Any] = {"mesh": dp_mesh, "mp_policy": mp_policy}
        if dp_mesh_dims is not None:
            fsdp_config["dp_mesh_dims"] = dp_mesh_dims
        if cpu_offload:
            fsdp_config["offload_policy"] = CPUOffloadPolicy()

        hf_module = t5_model.hf_module
        assert isinstance(hf_module, nn.Module)
        annotate_replicated_parameters(hf_module, parallelism_context)
        for block in hf_module.encoder.block:  # pyrefly: ignore [missing-attribute]
            fully_shard(block, **fsdp_config)
        fully_shard(hf_module, **fsdp_config)
        enable_fsdp_symm_mem(hf_module, symm_mem_scope)
        enable_fsdp_reduce_scatter_native_copy(hf_module, reduce_scatter_native_copy)
        disable_fsdp_gradient_division(hf_module)
        return t5_model, clip_model
