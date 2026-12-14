# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The frozen teacher of on-policy distillation and the training engine that runs it."""

from dataclasses import dataclass
from typing import Any, cast

import spmd_types as spmd
import torch
import torch.distributed.checkpoint as dcp

from torchtitan.components.loss import ChunkedLossWrapper, compute_logprobs
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import Configurable, PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.fsdp import (
    maybe_store_frozen_params_in_param_dtype_,
    post_validate_fsdp_for_accelerator_graph,
)
from torchtitan.distributed.fsdp_lifecycle import fsdp_partial_backwards
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.decoder import Decoder
from torchtitan.tools.utils import set_default_dtype
from torchtitan.training_engine import TrainingEngine

# Shape suffixes: T = tokens of the microbatch on this rank, D = model dim,
# V = vocabulary (this rank's shard under TP).


class Teacher(Configurable):
    """A frozen model that scores the student's packed microbatches.

    Built on the trainer's meshes and parallelism (no PP); never checkpointed, optimized
    or pushed to the generators. It reads the student's preprocessed microbatch, so it
    must share the student's tokenizer and attention backend.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        model: Decoder.Config
        """Built for the trainer's ``parallelism``, with the student's model transforms."""

        hf_assets_path: str

    def __init__(
        self,
        config: Config,
        *,
        student_hf_assets_path: str,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        precision: PrecisionConfig,
        device: torch.device,
    ) -> None:
        # The teacher scores the student's token ids, so each id must name the same token
        # for both. Equal vocab sizes don't imply that (e.g. Qwen2.5 vs Qwen3 differ only in
        # added special tokens), so compare the full token -> id maps before loading weights.
        student_vocab, teacher_vocab = (
            HuggingFaceTokenizer(tokenizer_path=path).tokenizer.get_vocab(
                with_added_tokens=True
            )
            for path in (student_hf_assets_path, config.hf_assets_path)
        )
        if student_vocab != teacher_vocab:
            mismatched = sorted(
                token
                for token in student_vocab.keys() | teacher_vocab.keys()
                if student_vocab.get(token) != teacher_vocab.get(token)
            )
            raise ValueError(
                f"The teacher's tokenizer ({config.hf_assets_path}) maps "
                f"{len(mismatched)} tokens to different ids than the student's "
                f"({student_hf_assets_path}), e.g. {mismatched[:5]}; on-policy "
                "distillation needs identical tokenizers."
            )
        self.parallelism_context = parallelism_context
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

        adapter_cls = type(model).state_dict_adapter_cls
        if adapter_cls is None:
            raise ValueError(
                f"Teacher model {type(model).__qualname__} has no state dict adapter "
                "to load its HF checkpoint."
            )
        sd_adapter = adapter_cls(config.model, config.hf_assets_path)
        hf_state_dict = sd_adapter.to_hf(model.state_dict())
        dcp.load(
            hf_state_dict,
            storage_reader=sd_adapter.get_hf_storage_reader(config.hf_assets_path),
        )
        # strict=False like the trainer's checkpointer: HF checkpoints need not hold every
        # torchtitan buffer (e.g. MoE expert_bias_E).
        model.load_state_dict(sd_adapter.from_hf(hf_state_dict), strict=False)
        self.model = model

    @torch.no_grad()
    def compute_logprobs(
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
    No PP; the loss must be a ``ChunkedLossWrapper`` (checked by ``rl.Trainer.Config``)."""

    def __init__(
        self, config: TrainingEngine.Config, *, teacher: Teacher.Config, **kwargs
    ):
        super().__init__(config, **kwargs)
        self.teacher_config = teacher

    def _initialize_model(self, *, hf_assets_path: str, **kwargs) -> None:
        super()._initialize_model(hf_assets_path=hf_assets_path, **kwargs)
        self.teacher = self.teacher_config.build(
            student_hf_assets_path=hf_assets_path,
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
            teacher_logprobs = self.teacher.compute_logprobs(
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
