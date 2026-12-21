# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The frozen teacher of on-policy distillation and the training engine that runs it.

The teacher scores the student's preprocessed microbatches, so it must share the
student's tokenizer, vocab size and attention backends. It is built on the trainer's
meshes and parallelism (no PP) and is never checkpointed, optimized or pushed to the
generators.
"""

from dataclasses import dataclass
from typing import Any, cast

import spmd_types as spmd
import torch
import torch.distributed.checkpoint as dcp

from torchtitan.components.loss import ChunkedLossWrapper, compute_logprobs
from torchtitan.config import (
    Configurable,
    PrecisionConfig,
    TORCH_DTYPE_MAP,
    TrainingConfig,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.fsdp import (
    maybe_store_frozen_params_in_param_dtype_,
    post_validate_fsdp_for_accelerator_graph,
)
from torchtitan.distributed.fsdp_lifecycle import fsdp_partial_backwards
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.model import BaseModel
from torchtitan.models.common.attention import Attention
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.dist_moe.routed_experts import DistMoeRoutedExperts
from torchtitan.models.common.mtp import MTPDecoder
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.tools.utils import set_default_dtype
from torchtitan.training_engine import TrainingEngine

# Shape suffixes: T = tokens of the microbatch on this rank, D = model dim,
# V = vocabulary (this rank's shard under TP).


class Teacher(Configurable):
    """A frozen model that scores the student's packed microbatches."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        model: Decoder.Config
        """Built for the trainer's ``parallelism``, with the student's model transforms."""

        hf_assets_path: str
        """HF checkpoint and tokenizer of the teacher."""

        def validate_student(
            self,
            model: BaseModel.Config,
            *,
            loss: Configurable.Config,
            parallelism: ParallelismConfig,
            training: TrainingConfig,
        ) -> None:
            """Raise ``ValueError`` for a student setup this teacher can't run with."""
            if not isinstance(loss, ChunkedLossWrapper.Config):
                raise ValueError(
                    "trainer.teacher needs a ChunkedLossWrapper loss: the teacher computes "
                    "its logits in the same chunks."
                )
            if not isinstance(model, Decoder.Config):
                raise ValueError(
                    "trainer.teacher needs a Decoder student, got "
                    f"{type(model).__qualname__}."
                )
            models = (model, self.model)
            unsupported = {
                "pipeline parallelism": parallelism.pipeline_parallel_degree > 1,
                "CPU offloading": parallelism.storage_sharding.enable_cpu_offloading,
                "accelerator graphs": not training.disable_accelerator_graphs,
                "multimodal models": any(
                    isinstance(m, MultimodalModel.Config) for m in models
                ),
                "MTP": any(
                    isinstance(m, MTPDecoder.Config) and m.mtp_layers for m in models
                ),
                "Dist-MoE experts": any(
                    True for _ in self.model.traverse(DistMoeRoutedExperts.Config)
                ),
                # parallelize() rebinds the process-global local_compile regions.
                "a different local_compile": self.model.local_compile
                != model.local_compile,
                "a different vocab size": self.model.vocab_size != model.vocab_size,
                # The teacher reads the student's positions (RoPE cache index).
                "a shorter max_context_length": self.model.max_context_length
                < model.max_context_length,
            }
            if any(unsupported.values()):
                raise ValueError(
                    "trainer.teacher does not support "
                    f"{', '.join(k for k, v in unsupported.items() if v)}."
                )
            # The teacher runs on the student's attention metadata, which holds one entry
            # per inner-attention class (and one sliding window per class).
            student_attention, teacher_attention = (
                {
                    (
                        type(attention.inner_attention),
                        getattr(attention.inner_attention, "sliding_window_size", None),
                    )
                    for layer in m.layers
                    for _, attention, _, _ in layer.traverse(Attention.Config)
                }
                for m in models
            )
            if not teacher_attention <= student_attention:
                raise ValueError(
                    "trainer.teacher must use the student's attention backends: the teacher "
                    f"has {sorted(t.__qualname__ for t, _ in teacher_attention - student_attention)}"
                    ", which the student's attention metadata doesn't cover."
                )

    def __init__(
        self,
        config: Config,
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        precision: PrecisionConfig,
        device: torch.device,
    ) -> None:
        self.vocab_size = config.model.vocab_size
        with (
            parallelism_context.activate_spmd(),
            torch.device("meta"),
            set_default_dtype(TORCH_DTYPE_MAP[precision.dtype]),
        ):
            model = config.model.build()
        model.requires_grad_(False)
        maybe_store_frozen_params_in_param_dtype_(model, precision)
        model._skip_lm_head = True
        model = model.parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=config.model.local_compile,
            activation_remat=None,
            dump_folder="",
        )
        with parallelism_context.activate_spmd():
            model.to_empty(device=device)
            with torch.no_grad():
                model.init_weights(buffer_device=None)
        # eval: MoE layers skip their load-balancing statistics.
        model.eval()

        # Read the HF checkpoint directly: CheckpointManager.load() would resume from any
        # step-N folder it finds first, and the teacher is never checkpointed.
        adapter_cls = type(model).state_dict_adapter_cls
        if adapter_cls is None:
            raise ValueError(f"{type(model).__qualname__} can't load an HF checkpoint.")
        sd_adapter = adapter_cls(config.model, config.hf_assets_path)
        hf_state_dict = sd_adapter.to_hf(model.state_dict())
        dcp.load(
            hf_state_dict,
            storage_reader=sd_adapter.get_hf_storage_reader(config.hf_assets_path),
        )
        # strict=False like the checkpointer: HF checkpoints need not hold every buffer.
        model.load_state_dict(sd_adapter.from_hf(hf_state_dict), strict=False)
        torch.accelerator.empty_cache()
        self.model = model

    @torch.no_grad()
    def label_logprobs(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        *,
        model_kwargs: dict[str, Any],
        temperature: torch.Tensor,
        num_chunks: int,
    ) -> torch.Tensor:
        """[T] teacher logprobs of ``labels`` at ``temperature``, laid out like ``labels``.

        Logits are computed in ``num_chunks`` chunks under ``spmd.local()``, like the
        student's ``ChunkedLossWrapper``, so both logprobs carry the same SPMD types and
        no [T, V] fp32 tensor exists.
        """
        model = self.model
        hidden_TD = model(inputs, **model_kwargs)
        lm_head = cast(torch.nn.Module, model.lm_head)
        with (
            spmd.local(),
            fsdp_partial_backwards(
                lm_head, run_backward=False, outer_backward_follows=False
            ),
        ):
            logprobs_T = torch.cat(
                [
                    compute_logprobs(
                        lm_head(hidden_chunk_TD),
                        labels_chunk_T,
                        vocab_parallel_group=spmd_mesh_group("tp"),
                        global_vocab_size=self.vocab_size,
                        temperature=temperature_chunk_T,
                    )
                    for hidden_chunk_TD, labels_chunk_T, temperature_chunk_T in zip(
                        hidden_TD.chunk(num_chunks),
                        labels.chunk(num_chunks),
                        temperature.chunk(num_chunks),
                        strict=True,
                    )
                ]
            )
        # lm_head runs outside the root forward, which leaves its FSDP group mid-forward.
        with spmd.no_typecheck():
            post_validate_fsdp_for_accelerator_graph([model])
        return logprobs_T


class DistillationTrainingEngine(TrainingEngine):
    """``TrainingEngine`` that passes each microbatch's ``teacher_logprobs`` to the loss.
    ``config`` is the RL ``Trainer.Config``, whose ``teacher`` it builds."""

    def _initialize_model(self, **kwargs) -> None:
        super()._initialize_model(**kwargs)
        self.teacher = self.config.teacher.build(  # pyrefly: ignore [missing-attribute]
            parallelism_context=self.parallelism_context,
            parallelism=self.config.parallelism,
            precision=self.precision,
            device=self.device,
        )

    def _non_pp_forward_backward_microbatch(
        self,
        *,
        inputs: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        model_kwargs: dict[str, Any],
        loss_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        assert isinstance(inputs, torch.Tensor) and isinstance(labels, torch.Tensor)
        assert isinstance(self.loss_fn, ChunkedLossWrapper)
        with self.parallelism_context.activate_spmd(
            typechecking=self.config.debug.spmd_typechecking,
        ):
            teacher_logprobs = self.teacher.label_logprobs(
                inputs,
                labels,
                model_kwargs=model_kwargs,
                temperature=loss_kwargs["temperature"],
                num_chunks=self.loss_fn.num_chunks,
            )
        return super()._non_pp_forward_backward_microbatch(
            inputs=inputs,
            labels=labels,
            model_kwargs=model_kwargs,
            loss_kwargs={**loss_kwargs, "teacher_logprobs": teacher_logprobs},
        )
