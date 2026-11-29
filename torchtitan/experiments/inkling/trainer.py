# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from torchtitan.components.data import (
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.experiments.inkling.data import (
    InklingContextCollator,
    InklingContextPackingConfig,
)
from torchtitan.experiments.inkling.state_dict_adapter import export_merged_checkpoint
from torchtitan.tools import filesystem
from torchtitan.trainer import Trainer

logger = logging.getLogger(__name__)


def _corpus_path(dataloader: GrainDataLoader.Config) -> Path:
    if (
        dataloader.shuffle
        or dataloader.balancer is not None
        or dataloader.max_num_documents != 1
    ):
        raise ValueError("Inkling requires one document per row in corpus order")
    packing = dataloader.dataset
    if (
        type(packing) is not InklingContextPackingConfig
        or type(dataloader.collator) is not InklingContextCollator.Config
    ):
        raise ValueError(
            "Inkling requires matching packing and collation for its context rows"
        )
    if isinstance(packing.dataset, SingleDatasetConfig):
        dataset = packing.dataset
        if (
            dataset.pre_filters
            or dataset.post_filters
            or dataset.processor != TextProcessor.Config()
        ):
            raise ValueError(
                "Inkling requires unfiltered documents with the default text processor"
            )
        source = dataset.source
        if (
            isinstance(source, HuggingFaceRandomAccessSource.Config)
            and source.path == "text"
            and source.split == "train"
            and source.load_dataset_kwargs.keys() == {"data_files"}
        ):
            path = source.load_dataset_kwargs["data_files"]
            if isinstance(path, str):
                if "::" in path or any(char in path for char in "*?["):
                    raise ValueError(
                        f"Corpus path must not contain glob or chained path syntax: {path}"
                    )
                return Path(path)
    raise ValueError("Inkling requires one local text corpus for checked resume")


def _sha256(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class InklingTrainer(Trainer):
    """Check the run inputs before native resume and export the merged HF model."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        @property
        def contexts_per_microbatch(self) -> int:
            return (
                self.training.num_tokens_per_microbatch_per_dp_rank
                // self.model.max_context_length
            )

        def __post_init__(self) -> None:
            parallelism = self.parallelism
            if (
                parallelism.fsdp_enable_cpu_offloading
                or parallelism.fsdp_defer_gradient_reduction
                or parallelism.fsdp_unshard_in_current_stream
                or parallelism.fsdp_reshard_after_forward != "default"
                or parallelism.fsdp_symm_mem_scope is not None
            ):
                raise ValueError(
                    "Inkling does not support FSDP on the single-Spark recipe"
                )
            Trainer.Config.__post_init__(self)
            if self.create_seed_checkpoint:
                raise ValueError("Inkling does not support seed checkpoints")
            if self.override.imports:
                raise ValueError(
                    "Inkling requires checked resume inputs to be set in the recipe, not --override"
                )
            if self.training.steps < 1:
                raise ValueError("training.steps must be positive")
            num_tokens = self.training.num_tokens_per_microbatch_per_dp_rank
            seq_len = self.model.max_context_length
            if (
                type(seq_len) is not int
                or seq_len < 1
                or type(num_tokens) is not int
                or num_tokens < seq_len
                or num_tokens % seq_len
            ):
                raise ValueError(
                    "Inkling requires a positive whole number of contexts per microbatch"
                )
            source = Path(self.hf_assets_path).resolve()
            if (
                self.checkpointer is None
                or not self.checkpointer.initial_load_in_hf
                or self.checkpointer.initial_load_path is None
                or Path(self.checkpointer.initial_load_path).resolve() != source
            ):
                raise ValueError(
                    "Inkling requires the same HF source for weights and tokenizer"
                )
            if self.checkpointer.exclude_from_loading:
                raise ValueError(
                    "Inkling resume requires restoring all checkpoint states"
                )
            if filesystem.is_remote(self.dump_folder) or filesystem.is_remote(
                self.checkpointer.folder
            ):
                raise ValueError(
                    "Inkling requires local training and checkpoint output"
                )
            run = Path(self.dump_folder).resolve()
            if run.is_relative_to(source):
                raise ValueError(
                    "The training output must be outside the source checkpoint"
                )
            native_checkpoint = (run / self.checkpointer.folder).resolve()
            if native_checkpoint.is_relative_to(source) or source.is_relative_to(
                native_checkpoint
            ):
                raise ValueError(
                    "The native and source checkpoint trees must be disjoint"
                )
            if self.checkpointer.folder != "checkpoint" or native_checkpoint != (
                run / "checkpoint"
            ):
                raise ValueError("Inkling requires the run's checkpoint directory")

    def __init__(self, config: Config) -> None:
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else int(os.environ.get("WORLD_SIZE", "1"))
        )
        if world_size != 1:
            raise ValueError("Inkling supports single-device training only")
        self._source = Path(config.hf_assets_path).resolve()
        self._run = Path(config.dump_folder).resolve()
        self._destination = self._run / f"merged-step-{config.training.steps}"
        if self._destination.exists():
            raise ValueError(f"Merged checkpoint already exists: {self._destination}")
        assert config.checkpointer is not None
        self._verify_inputs(
            config, allow_create=not (self._run / config.checkpointer.folder).exists()
        )
        super().__init__(config)

    def _verify_inputs(self, config: Trainer.Config, *, allow_create: bool) -> None:
        assert isinstance(config, self.Config)
        manifest_path = self._run / "run-manifest.json"
        exists = manifest_path.exists()
        if not exists and not allow_create:
            raise ValueError(
                f"Cannot resume or export: missing run manifest in {self._run}"
            )
        if not isinstance(config.dataloader, GrainDataLoader.Config):
            raise ValueError("Inkling requires a Grain dataloader for checked resume")
        corpus = _corpus_path(config.dataloader)
        native_checkpoint = self._run / "checkpoint"
        for step in native_checkpoint.glob("step-[0-9]*"):
            if step.is_symlink():
                raise ValueError(f"Cannot verify linked checkpoint step: {step}")
        if corpus.resolve().is_relative_to(native_checkpoint):
            raise ValueError(
                "Keep the training corpus outside the native checkpoint directory"
            )
        if not corpus.is_file():
            raise ValueError(f"Corpus must be a local text file: {corpus}")
        source_contents = {}
        for file in self._source.rglob("*"):
            if file.is_symlink() and file.resolve().is_relative_to(native_checkpoint):
                raise ValueError(
                    f"Keep source snapshot link {file} outside native checkpoint retention"
                )
            if file.is_file():
                source_contents[str(file.relative_to(self._source))] = _sha256(file)
        if not source_contents:
            raise ValueError(f"Empty or missing source checkpoint: {self._source}")
        contents = {
            "checkpoint": source_contents,
            "corpus": _sha256(corpus),
            "seq_len": config.model.max_context_length,
            "contexts_per_microbatch": config.contexts_per_microbatch,
            "repeat": config.dataloader.repeat,
        }
        if exists:
            saved = json.loads(manifest_path.read_bytes())
            for key, label in (
                ("checkpoint", "checkpoint contents"),
                ("corpus", "corpus contents"),
                ("seq_len", "seq_len"),
                ("contexts_per_microbatch", "contexts_per_microbatch"),
                ("repeat", "repeat policy"),
            ):
                if saved.get(key) != contents[key]:
                    raise ValueError(f"Run {self._run} is bound to different {label}")
        else:
            self._run.mkdir(parents=True, exist_ok=True)
            with manifest_path.open("x") as stream:
                json.dump(contents, stream, indent=2, sort_keys=True)
                stream.write("\n")

    def train(self) -> None:
        # Match the published reference: BF16 inputs, no reduced-precision
        # intermediate reductions. Leave the caller's split-K policy intact.
        matmul = torch.backends.cuda.matmul
        previous = matmul.allow_bf16_reduced_precision_reduction
        split_k = matmul.allow_bf16_reduced_precision_reduction_split_k
        try:
            matmul.allow_bf16_reduced_precision_reduction = (False, split_k)
            super().train()
        finally:
            matmul.allow_bf16_reduced_precision_reduction = (previous, split_k)
        steps = self.config.training.steps
        if self.engine.num_completed_steps != steps:
            raise ValueError(
                f"Requested step {steps}, but the trainer finished at "
                f"step {self.engine.num_completed_steps}"
            )
        (model,) = self.engine.model_parts
        # LoRA B starts at zero. Report the learned projections, not just a loss.
        b_norms = {
            name: param.detach().float().norm().item()
            for name, param in model.named_parameters()
            if param.requires_grad and name.endswith(".lora_b.weight")
        }
        if not all(map(math.isfinite, b_norms.values())):
            raise RuntimeError("Non-finite internal attention LoRA weights")
        if not any(b_norms.values()):
            raise RuntimeError("No internal attention adapter was updated")
        logger.info("Trained internal LoRA B norms: %s", b_norms)
        self._verify_inputs(self.config, allow_create=False)
        export_merged_checkpoint(model, self._source, self._destination)
        logger.info(
            "Merged pretrained checkpoint with trained adapters: %s", self._destination
        )
