# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from torchtitan.components.data import (
    GrainDataLoader,
    SingleDatasetConfig,
    TextCollator,
)
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config import ConfigLoader
from torchtitan.experiments.inkling import (
    build_model_config,
    trainer as inkling_trainer,
)
from torchtitan.experiments.inkling.data import InklingContextPackingConfig
from torchtitan.trainer import Trainer
from torchtitan_recipes.inkling import inkling_2_mini_lora


_SOURCE_FILES = (
    "model.safetensors",
    "tokenizer.json",
    "mtp.safetensors",
    "hf_quant_config.json",
)


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "source"
    source.mkdir()
    for name in _SOURCE_FILES:
        (source / name).write_bytes(b"aaa")
    corpus = tmp_path / "train.txt"
    corpus.write_text("one two three\n", encoding="utf-8")
    return source, corpus, tmp_path / "run"


def _launch_config(
    monkeypatch: pytest.MonkeyPatch,
    source: Path,
    corpus: Path,
    run: Path,
    *,
    steps: int = 10,
    seq_len: int = 8,
    **recipe_options,
) -> inkling_trainer.InklingTrainer.Config:
    def spark():
        return inkling_2_mini_lora(
            checkpoint=source,
            text=corpus,
            seq_len=seq_len,
            steps=steps,
            **recipe_options,
        )

    monkeypatch.setattr(sys.modules[__name__], "spark", spark, raising=False)
    config = ConfigLoader().load(
        ["--module", __name__, "--config", "spark", "--output-dir", str(run)]
    )
    assert isinstance(config, inkling_trainer.InklingTrainer.Config)
    return config


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("fsdp_enable_cpu_offloading", True),
        ("fsdp_defer_gradient_reduction", True),
        ("fsdp_unshard_in_current_stream", True),
        ("fsdp_reshard_after_forward", "always"),
        ("fsdp_symm_mem_scope", "dense"),
    ],
)
def test_single_device_recipe_rejects_fsdp_options(monkeypatch, inputs, option, value):
    config = _launch_config(monkeypatch, *inputs)
    setattr(config.parallelism, option, value)
    with pytest.raises(ValueError, match="Inkling does not support FSDP"):
        config.build()


@pytest.mark.parametrize("changed", _SOURCE_FILES)
def test_resume_requires_original_checkpoint_contents(monkeypatch, inputs, changed):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    source, corpus, run = inputs
    _launch_config(monkeypatch, *inputs).build()
    (run / "checkpoint" / "step-10").mkdir(parents=True)

    relocated = source.with_name("relocated")
    shutil.copytree(source, relocated)
    _launch_config(monkeypatch, relocated, corpus, run, steps=20).build()
    (relocated / changed).write_bytes(b"bbb")
    with pytest.raises(ValueError, match="different checkpoint contents"):
        _launch_config(monkeypatch, relocated, corpus, run, steps=20).build()
    _launch_config(monkeypatch, *inputs, steps=20).build()


def test_resume_binds_the_data_cursor_to_contexts_per_microbatch(monkeypatch, inputs):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    source, corpus, run = inputs
    _launch_config(monkeypatch, *inputs, contexts_per_microbatch=2).build()
    (run / "checkpoint" / "step-10").mkdir(parents=True)
    _launch_config(monkeypatch, *inputs, steps=20, contexts_per_microbatch=2).build()
    with pytest.raises(ValueError, match="different contexts_per_microbatch"):
        _launch_config(monkeypatch, source, corpus, run, steps=20).build()


@pytest.mark.parametrize("repeat", [True, False])
def test_resume_requires_recorded_repeat_policy(monkeypatch, inputs, repeat):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    config = _launch_config(monkeypatch, *inputs)
    config.dataloader.repeat = repeat
    config.build()
    manifest = inputs[2] / "run-manifest.json"
    saved = json.loads(manifest.read_bytes())
    del saved["repeat"]
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="repeat policy"):
        config.build()


@pytest.mark.parametrize("repeat", [True, False])
def test_resume_rejects_changed_repeat_policy(monkeypatch, inputs, repeat):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    config = _launch_config(monkeypatch, *inputs, contexts_per_microbatch=2)
    config.dataloader.repeat = repeat
    config.build()
    config.dataloader.repeat = not repeat
    with pytest.raises(ValueError, match="different repeat"):
        config.build()


@pytest.mark.parametrize("changed", ["corpus contents", "seq_len"])
def test_resume_binds_the_data_cursor_to_corpus_and_context(
    monkeypatch, inputs, changed
):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    source, corpus, run = inputs
    _launch_config(monkeypatch, *inputs).build()
    (run / "checkpoint" / "step-10").mkdir(parents=True)

    relocated = corpus.with_name("relocated.txt")
    shutil.copyfile(corpus, relocated)
    _launch_config(monkeypatch, source, relocated, run, steps=20).build()
    seq_len = 8
    if changed == "corpus contents":
        relocated.write_text("one two seven\n", encoding="utf-8")
    else:
        seq_len = 16
    with pytest.raises(ValueError, match=f"different {changed}"):
        _launch_config(
            monkeypatch, source, relocated, run, seq_len=seq_len, steps=20
        ).build()


@pytest.mark.parametrize(
    ("literal", "alternate"),
    [("train[1].txt", "train1.txt"), ("train.txt::alt.txt", "train.txt")],
)
def test_rejects_ambiguous_corpus_path(monkeypatch, inputs, literal, alternate):
    source, corpus, run = inputs
    corpus = corpus.rename(corpus.with_name(literal))
    corpus.with_name(alternate).write_text("wrong document\n", encoding="utf-8")

    def init(trainer, config):
        dataset = config.dataloader.dataset.dataset.source.build()
        pytest.fail(f"Unexpectedly loaded {dataset[0]['text']!r}")

    monkeypatch.setattr(Trainer, "__init__", init)
    with pytest.raises(ValueError, match="glob|chained"):
        _launch_config(monkeypatch, source, corpus, run).build()
    assert not (run / "run-manifest.json").exists()


@pytest.mark.parametrize("change", ["shuffle", "packing", "filter", "row count"])
def test_resume_rejects_changed_document_order_or_packing(monkeypatch, inputs, change):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    _launch_config(monkeypatch, *inputs).build()
    config = _launch_config(monkeypatch, *inputs, steps=20, contexts_per_microbatch=2)
    dataloader = config.dataloader
    assert isinstance(dataloader, GrainDataLoader.Config)
    error = "document"
    if change == "shuffle":
        dataloader.shuffle = True
    elif change == "filter":
        packing = dataloader.dataset
        assert isinstance(packing, InklingContextPackingConfig)
        assert isinstance(packing.dataset, SingleDatasetConfig)
        dataloader.dataset = replace(
            packing, dataset=replace(packing.dataset, pre_filters=(lambda row: False,))
        )
    elif change == "packing":
        dataloader.max_num_documents = 2
    else:
        dataloader.collator = TextCollator.Config()
        error = "matching packing and collation"
    with pytest.raises(ValueError, match=error):
        config.build()


@pytest.mark.parametrize(
    "folder",
    ["source/native", "source", "source-link/native"],
    ids=["nested", "same-directory", "via-symlink"],
)
def test_native_checkpoint_must_be_outside_source(monkeypatch, inputs, folder):
    source, corpus, _ = inputs
    run = source.parent
    (run / "source-link").symlink_to(source, target_is_directory=True)
    config = _launch_config(monkeypatch, source, corpus, run)
    assert config.checkpointer is not None

    with pytest.raises(ValueError, match="checkpoint trees must be disjoint"):
        replace(config, checkpointer=replace(config.checkpointer, folder=folder))


def test_resume_rejects_corpus_inside_retained_steps(monkeypatch, inputs):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    source, corpus, run = inputs
    _launch_config(monkeypatch, *inputs).build()
    retained = run / "checkpoint" / "step-10" / "train.txt"
    retained.parent.mkdir(parents=True)
    shutil.copyfile(corpus, retained)
    alias = run / "training.txt"
    alias.symlink_to(retained)
    with pytest.raises(ValueError, match="corpus outside the native checkpoint"):
        _launch_config(monkeypatch, source, alias, run, steps=20).build()


def test_resume_allows_cache_links_but_not_retained_shards(monkeypatch, inputs):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    source, _, run = inputs
    shard = source / "model.safetensors"
    blob = shard.rename(source.parent / "cache-blob")
    shard.symlink_to(blob)
    _launch_config(monkeypatch, *inputs).build()
    retained = run / "checkpoint" / "step-1" / "shard"
    retained.parent.mkdir(parents=True)
    blob.rename(retained)
    blob.symlink_to(retained)
    with pytest.raises(ValueError, match="source snapshot.*native checkpoint"):
        _launch_config(monkeypatch, *inputs, steps=20).build()


def test_resume_rejects_source_inside_retained_steps(monkeypatch, inputs):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    source, corpus, run = inputs
    _launch_config(monkeypatch, *inputs).build()
    relocated = run / "checkpoint" / "step-9" / "hf"
    shutil.copytree(source, relocated)
    with pytest.raises(ValueError, match="source checkpoint"):
        _launch_config(monkeypatch, relocated, corpus, run).build()


@pytest.mark.parametrize("folder", ["other-run/checkpoint", "missing/../checkpoint"])
def test_resume_rejects_noncanonical_checkpoint_folder(monkeypatch, inputs, folder):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    _launch_config(monkeypatch, *inputs).build()
    config = _launch_config(monkeypatch, *inputs, steps=20)
    assert config.checkpointer is not None
    config.checkpointer.folder = folder
    with pytest.raises(ValueError, match="run's checkpoint directory"):
        config.build()


def test_resume_cannot_skip_the_data_cursor(monkeypatch, inputs):
    config = _launch_config(monkeypatch, *inputs)
    assert config.checkpointer is not None
    with pytest.raises(ValueError, match="all checkpoint states"):
        replace(
            config,
            checkpointer=replace(
                config.checkpointer, exclude_from_loading=["dataloader"]
            ),
        )


def test_multi_rank_launch_cannot_create_run_manifest(monkeypatch, inputs):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    with pytest.raises(ValueError, match="single-device"):
        _launch_config(monkeypatch, *inputs).build()
    assert not inputs[2].exists()


@pytest.mark.parametrize("load_step", [-1, 10])
def test_resume_rejects_linked_checkpoint_step(monkeypatch, inputs, load_step):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    _launch_config(monkeypatch, *inputs).build()
    run = inputs[2]
    foreign = run.parent / "other-run" / "checkpoint" / "step-10"
    foreign.mkdir(parents=True)
    (foreign / ".metadata").touch()
    (run / "checkpoint").mkdir()
    (run / "checkpoint" / "step-10").symlink_to(foreign, target_is_directory=True)
    config = _launch_config(monkeypatch, *inputs, steps=20)
    assert config.checkpointer is not None
    config.checkpointer.load_step = load_step
    with pytest.raises(ValueError, match="linked checkpoint step"):
        config.build()


def test_refuses_to_adopt_unverified_native_checkpoint(monkeypatch, inputs):
    monkeypatch.setattr(Trainer, "__init__", lambda self, config: None)
    _, _, run = inputs
    (run / "checkpoint" / "step-1").mkdir(parents=True)
    with pytest.raises(ValueError, match="missing run manifest"):
        _launch_config(monkeypatch, *inputs).build()
    assert not (run / "run-manifest.json").exists()


@pytest.mark.parametrize("change_source", [False, True], ids=["unchanged", "changed"])
def test_native_training_exports_only_from_verified_source(
    monkeypatch, inputs, change_source
):
    source, _, run = inputs

    def init(trainer, config):
        model = torch.nn.Module()
        attn = torch.nn.Module()
        attn.lora_b = torch.nn.Linear(1, 1, bias=False)
        model.attn = attn
        trainer.config = config
        trainer.engine = SimpleNamespace(num_completed_steps=0, model_parts=[model])

    def train(trainer):
        assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        trainer.engine.num_completed_steps = trainer.config.training.steps
        with torch.no_grad():
            trainer.engine.model_parts[0].attn.lora_b.weight.fill_(1)
        if change_source:
            (source / "model.safetensors").write_bytes(b"changed during training")

    monkeypatch.setattr(Trainer, "__init__", init)
    monkeypatch.setattr(Trainer, "train", train)
    monkeypatch.setattr(
        inkling_trainer,
        "export_merged_checkpoint",
        lambda model, src, dest: dest.mkdir(),
    )
    trainer = _launch_config(monkeypatch, *inputs).build()
    export = run / "merged-step-10"
    if change_source:
        with pytest.raises(ValueError, match="different checkpoint contents"):
            trainer.train()
        assert not export.exists()
    else:
        trainer.train()
        assert export.is_dir()
        with pytest.raises(ValueError, match="Merged checkpoint already exists"):
            _launch_config(monkeypatch, *inputs).build()


@pytest.mark.parametrize("contexts_per_microbatch", [0, -1, True, 1.5])
def test_recipe_requires_positive_integer_contexts(inputs, contexts_per_microbatch):
    source, corpus, _ = inputs
    with pytest.raises(ValueError, match="contexts_per_microbatch.*positive integer"):
        inkling_2_mini_lora(
            checkpoint=source,
            text=corpus,
            contexts_per_microbatch=contexts_per_microbatch,
        )


def test_native_microbatch_preserves_context_rows_and_labels(monkeypatch, inputs):
    source, corpus, _ = inputs
    words = "one two three four five six seven eight nine ten eleven twelve".split()
    # The first line crosses a microbatch boundary; subsequent lines have padding.
    corpus.write_text(" ".join(words[:10]) + "\neleven\ntwelve\n", encoding="utf-8")
    eos = len(words) + 1
    tokenizer = Tokenizer(
        WordLevel({"<PAD>": 0, **dict(zip(words, range(1, eos))), "<EOS>": eos})
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<EOS>"}), encoding="utf-8"
    )

    def build_loader(config: inkling_trainer.InklingTrainer.Config) -> GrainDataLoader:
        assert isinstance(config.dataloader, GrainDataLoader.Config)
        config.dataloader.repeat = False
        return config.dataloader.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=config.tokenizer.build(tokenizer_path=config.hf_assets_path),
            max_context_length=config.model.max_context_length,
            num_tokens_per_microbatch=config.training.num_tokens_per_microbatch_per_dp_rank,
        )

    single = _launch_config(monkeypatch, *inputs, seq_len=4)
    batched = _launch_config(monkeypatch, *inputs, seq_len=4, contexts_per_microbatch=2)
    # Use pageable memory to exercise the CPU loader without needing an accelerator.
    monkeypatch.setattr("torchtitan.components.data.collators.HAS_PIN_MEMORY", False)
    single_loader, batched_loader = build_loader(single), build_loader(batched)
    resumed_loader = build_loader(batched)
    try:
        singles, batches = iter(single_loader), iter(batched_loader)
        first = next(batches)
        resumed_loader.load_state_dict(batched_loader.state_dict())
        second = next(batches)
        resumed_batch = next(iter(resumed_loader))
        torch.testing.assert_close(
            resumed_batch.as_input_dict(), second.as_input_dict()
        )
        for batch, expected_labels in (
            (first, [[2, 3, 4, 5], [6, 7, 8, 9]]),
            (
                second,
                [
                    [10, eos, IGNORE_INDEX, IGNORE_INDEX],
                    [eos, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
                ],
            ),
        ):
            rows = [next(singles).as_input_dict(), next(singles).as_input_dict()]
            for key, val in batch.as_input_dict().items():
                torch.testing.assert_close(val, torch.cat([row[key] for row in rows]))
            expected = torch.tensor(expected_labels).flatten()
            torch.testing.assert_close(batch.labels, expected)
            torch.testing.assert_close(
                batch.loss_token_counts, (expected != IGNORE_INDEX).sum()
            )
            torch.testing.assert_close(
                batch.routing_token_counts,
                (~batch.as_input_dict()["padding_mask"]).sum().unsqueeze(0),
            )

        tail = next(batches)
        final_row = next(singles)
        for key, val in tail.as_input_dict().items():
            torch.testing.assert_close(val[:4], final_row.as_input_dict()[key])
        assert tail.labels[0] == eos
        assert (tail.labels[4:] == IGNORE_INDEX).all()
        assert tail.as_input_dict()["padding_mask"][4:].all()
        assert tail.loss_token_counts.item() == tail.routing_token_counts.item() == 1
        with pytest.raises(StopIteration):
            next(batches)
        with pytest.raises(StopIteration):
            next(singles)
    finally:
        for loader in (single_loader, batched_loader, resumed_loader):
            loader.close()

    model = replace(build_model_config("debugmodel"), max_context_length=4).build()
    model.init_states()
    tokens, labels, model_kwargs, loss_kwargs = model.preprocess_inputs(
        tail.to_input_dict("cpu")
    )
    logits = model(tokens, **model_kwargs)
    assert logits.shape == (8, model.config.shape.vocab_size)
    loss, _ = batched.loss.build()(
        logits, labels, global_loss_token_counts=tail.loss_token_counts, **loss_kwargs
    )
    expected_loss = torch.nn.functional.cross_entropy(logits[:1], labels[:1])
    torch.testing.assert_close(loss, expected_loss)
    loss.backward()


def test_recipe_tokenizer_preserves_hf_tokens_and_loads_generation_tags(
    monkeypatch, inputs
):
    source, _, _ = inputs
    tokenizer = Tokenizer(WordLevel({"hello": 0, "world": 1, "<EOS>": 2}))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<EOS>"}), encoding="utf-8"
    )
    (source / "chat_template.jinja").write_text(
        "{% for message in messages %}  "
        "{%- generation -%}{{ message.content }} {{ eos_token }}{%- endgeneration -%}"
        "{% endfor %}",
        encoding="utf-8",
    )
    config = _launch_config(monkeypatch, *inputs)
    tokenizer = config.tokenizer.build(tokenizer_path=config.hf_assets_path)
    assert tokenizer.encode("hello world", add_bos=True, add_eos=True) == [0, 1, 2]
    messages = [{"role": "assistant", "content": "hello world"}]
    assert tokenizer.apply_chat_template(messages) == "hello world <EOS>"
