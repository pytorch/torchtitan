# Datasets

TorchTitan uses one Grain-based data pipeline for text pretraining, SFT, and image training. Mental model:

```text
1. Define a source (e.g. jsonl):
    class: SourceConfig
    output: RandomAccessDataSource | IterDataset

2. Define a dataset (filter/process applied to the source):
    class: SingleDatasetConfig
    does:   pre-filter -> process -> post-filter
    output: MapDataset | IterDataset

3. Compose datasets (optional):
    class: e.g. FirstFitPackingConfig(dataset=DatasetMixConfig(...))
    input:  one or more child DatasetConfig values
    does:   mix, concatenate, and/or pack
    output: MapDataset | IterDataset

4. Dataloader:
    runtime: GrainDataLoader
    config:  GrainDataLoader.Config
    input:  MapDataset | IterDataset
    does:   convert to iterable if needed -> batch -> collate -> prefetch
    output: TrainingMicrobatch

5. Trainer:
    input: TrainingMicrobatch
    does:  model forward and backward
```

# Text Pretraining

## Local JSONL

Each non-empty line must contain one JSON object:

```json
{"title": "First", "body": "The first document."}
{"title": "Second", "body": "The second document."}
```

```python
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    IndexedJsonlSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import TextProcessor


def article_text(row):
    return row["title"] + "\n\n" + row["body"]


books_ds = SingleDatasetConfig(
    source=IndexedJsonlSource.Config(
        patterns=(
            "/datasets/books/*.jsonl",
        ),
    ),
    processor=TextProcessor.Config(text_fn=article_text),
    post_filters=(lambda sample: sample is not None,),
)

books_packed_ds = ConcatThenSplitPackingConfig(dataset=books_ds)

config.dataloader = GrainDataLoader.Config(
    dataset=books_packed_ds,
)
```

## Hugging Face sources

Use random access for a materialized dataset:

```python
from torchtitan.components.data import HuggingFaceRandomAccessSource

source = HuggingFaceRandomAccessSource.Config(
    path="openai/gsm8k",
    name="main",
    split="train",
)
```

Use streaming when the corpus should not be materialized:

```python
from torchtitan.components.data import HuggingFaceStreamingSource

source = HuggingFaceStreamingSource.Config(
    path="allenai/c4",
    name="en",
    split="train",
)
```

### Hub rate limits on multi-node jobs

Streaming `allenai/c4` from the Hub happens at trainer init: every rank calls
`datasets.load_dataset`. A large job (for example 48 nodes) can hit Hugging Face
HTTP 429.

Download the dataset once onto shared storage, then point `path` at that
directory. `HuggingFaceStreamingSource.Config.path` and
`HuggingFaceRandomAccessSource.Config.path` accept a Hub id or a local directory
that `datasets.load_dataset` accepts.

Recipes use the `en` config. Download that subset (plus `README.md`, which
declares the config) rather than the full multilingual dump.

```bash
huggingface-cli download allenai/c4 --repo-type dataset --include "en/*" --include "README.md" --local-dir /datasets/c4
```

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="allenai/c4",
    repo_type="dataset",
    allow_patterns=["en/*", "README.md"],
    local_dir="/datasets/c4",
)
```

Recipes such as `llama3_8b` use `ConcatThenSplitPackingConfig(dataset=DATASETS["c4"])`.
Replace the source path, or construct the source directly:

```python
from dataclasses import replace

from torchtitan.components.data import HuggingFaceStreamingSource
from torchtitan.components.data.text_datasets import DATASETS

c4 = DATASETS["c4"]
c4 = replace(c4, source=replace(c4.source, path="/datasets/c4"))

source = HuggingFaceStreamingSource.Config(
    path="/datasets/c4",
    name="en",
    split="train",
)
```

If the corpus is fully materialized, use `HuggingFaceRandomAccessSource` with the
same `path`, `name`, and `split`.

Optionally export `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` for authenticated Hub
quota. A token does not remove the need to pre-download on large clusters.

Debug recipes already use `DATASETS["c4_test"]` (local JSON under
`tests/assets/c4_test/`) and do not hit the Hub.

## Pretokenized data

Tokenize a corpus once, then train from the token files. This skips the tokenizer during training, and it changes what the shuffle moves. On-the-fly datasets shuffle documents, so the sequences of a document longer than the context are packed back to back. Pretokenized files are read one sequence per index, so the shuffle spreads them over the epoch:

```text
on the fly:    [doc 7][book, sequence 1][book, sequence 2] ... [book, sequence 11][doc 3]
pretokenized:  [book, sequence 4][doc 7][doc 3] ... [book, sequence 9][doc 12] ...

A 90,000-token book, context of 8,192, 524,288 tokens per training step:
on the fly it is 17% of one step; pretokenized, each of its 11 sequences is 1.6% of some step.
```

Write the files with `scripts/pretokenize.py`. It runs the dataset's own filters and processor, so the files hold the tokens that training would see on the fly. Run one process per shard to tokenize in parallel:

```bash
python scripts/pretokenize.py --dataset c4 --hf-assets-path ./assets/hf/Llama-3.1-8B \
    --output-prefix /datasets/c4_llama3/c4 --num-shards 64 --shard-index 0
```

`--dataset` is a key of `DATASETS` in `text_datasets.py`, or `module:attribute` of your own `SingleDatasetConfig`. To mix or concatenate datasets, pretokenize each one on its own and combine the `PretokenizedDatasetConfig`s. For a Hugging Face stream, pick a shard count that divides the dataset's file count (1,024 for C4 `en`): otherwise each process reads every file and keeps one document in `--num-shards`. Each shard is two files:

```text
c4-00000-of-00064.tokens.bin             uint32 tokens of every document, back to back
c4-00000-of-00064.document_offsets.npy   int64 index of each document's first token, then the token count
```

For tokens from another pipeline, call `write_pretokenized` with one array of token ids per document:

```python
import numpy as np

from torchtitan.components.data import write_pretokenized

write_pretokenized(
    [np.array([1, 5, 6, 7, 2]), np.array([1, 8, 9, 2])],
    output_prefix="/datasets/books/part0",
)
```

Train on all shards:

```python
from torchtitan.components.data import (
    FirstFitPackingConfig,
    GrainDataLoader,
    PretokenizedDatasetConfig,
)

config.dataloader = GrainDataLoader.Config(
    dataset=FirstFitPackingConfig(
        dataset=PretokenizedDatasetConfig(
            patterns=("/datasets/c4_llama3/*.tokens.bin",),
        ),
    ),
)
```

A sequence is at most `max_context_length` inputs of one document, cut when the files are read, so the same files serve any context length. `FirstFitPackingConfig` keeps each sequence whole and pads the end of each row: about 3.6% of the tokens with rows of one context and 0.3% with rows of eight, for documents of about 660 tokens. `ConcatThenSplitPackingConfig` cuts a sequence in two wherever a row ends. It pads nothing when `max_num_documents` is unset; with it set, it pads as well (3.4% and 0.2% in the same measurement).

The files hold plain text: every label is the next token. The script rejects a dataset that masks labels, such as chat data.

Limitations:

- Nothing checks which tokenizer wrote the files. Keep one output folder per tokenizer.
- The reader takes every shard the glob matches. A shard that was never written is not noticed: check that all of them exist before training.
- Each shard keeps two files open in every rank. Raise the open-file limit (`ulimit -n`) for more than a few hundred shards.
- In `DatasetMixConfig`, a pretokenized child is weighted by sequence, where an on-the-fly child is weighted by document.

## Adding your own source

A random-access source is a class with `__len__` and `__getitem__`. This one serves one line of a text file per index and reuses the normal processing and packing configs:

```python
from dataclasses import dataclass

from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    RandomAccessDataSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.config import Configurable


class TextLinesSource(Configurable, RandomAccessDataSource):
    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        path: str

    def __init__(self, config: Config):
        with open(config.path) as text_file:
            self.lines = text_file.read().splitlines()

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, index):
        return {"text": self.lines[index]}


lines_ds = SingleDatasetConfig(
    source=TextLinesSource.Config(path="corpus.txt"),
    processor=TextProcessor.Config(),
    post_filters=(lambda sample: sample is not None,),
)

packed_lines_ds = ConcatThenSplitPackingConfig(dataset=lines_ds)
```

# SFT

SFT changes the processor and packing policy, not the loader:

```python
from torchtitan.components.data import (
    FirstFitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import ChatProcessor


def gsm8k_messages(row):
    return [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": row["answer"]},
    ]


gsm8k_ds = SingleDatasetConfig(
    source=HuggingFaceRandomAccessSource.Config(
        path="openai/gsm8k",
        name="main",
        split="train",
    ),
    processor=ChatProcessor.Config(messages_fn=gsm8k_messages),
    post_filters=(lambda sample: sample is not None,),
)

gsm8k_packed_ds = FirstFitPackingConfig(dataset=gsm8k_ds)

config.dataloader = GrainDataLoader.Config(
    dataset=gsm8k_packed_ds,
)
```

Without a renderer, `ChatProcessor` applies the tokenizer's chat template to a single-turn
`[user, assistant]` pair, creates next-token input and label pairs, and sets
prompt labels to `IGNORE_INDEX`. It locates the prompt/response boundary by
rendering the prompt with `add_generation_prompt=True` and requiring that to be
an exact token prefix of the full render, raising a `ValueError` when it is not.
Templates that rewrite earlier turns, or turn separators that only merge in
context, break that assumption.

For multi-turn conversations, select the model's renderer explicitly:

```python
from renderers import Qwen3RendererConfig

from torchtitan.components.renderer import from_renderers

processor = ChatProcessor.Config(
    messages_fn=lambda row: row["messages"],
    renderer=from_renderers(Qwen3RendererConfig()),
)
```

The renderer uses TorchTitan's loaded tokenizer and returns tokens with a loss
mask in one pass. The mask supervises model-generated tokens, including turn
terminators, and excludes prompt tokens and template scaffolding. Conversations
must end with an assistant message. Each conversation is one sample; packing
resets positions between conversations, not between turns. Samples exceeding
`max_context_length` are dropped whole.

Formatting and reasoning retention follow the selected renderer. For example,
Qwen3 omits reasoning from assistant turns before the last user query. Those
omitted tokens receive no loss. To train on each turn's reasoning, prepare
separate conversation prefixes in the source dataset. `thinking_retention`
controls the renderer's rollout bridging, not the full renders used here.

# Mixing datasets

Keep each weight next to its dataset:

```python
from torchtitan.components.data import DatasetMixConfig, WeightedDataset

# `books_ds` and `code_ds` are SingleDatasetConfig values.
pretraining_mix_ds = DatasetMixConfig(
    datasets=(
        WeightedDataset(dataset=books_ds, weight=0.75),
        WeightedDataset(dataset=code_ds, weight=0.25),
    ),
)
```

Examples use probabilities that sum to `1.0`, but any positive relative weights are accepted and normalized internally. `weight=0.75` next to `weight=0.25` means the first dataset is drawn three times as often.

### Mix documents before packing when weights should count documents

```python
packed_pretraining_ds = ConcatThenSplitPackingConfig(
    dataset=pretraining_mix_ds,
)
```

### Pack each child before mixing when weights should count fixed-length rows

```python
books_packed_ds = ConcatThenSplitPackingConfig(dataset=books_ds)
code_packed_ds = ConcatThenSplitPackingConfig(dataset=code_ds)

token_ratio_mix_ds = DatasetMixConfig(
    datasets=(
        WeightedDataset(dataset=books_packed_ds, weight=0.67),
        WeightedDataset(dataset=code_packed_ds, weight=0.33),
    ),
)
```

Automatic adjustment from observed document or supervised-token counts is not implemented. A custom mix can maintain per-dataset moving averages and rebalance its weights.

### Concatenate datasets

Use concatenation to treat finite datasets as one corpus. Every row appears once; dataset sizes determine their proportions. Use mixing instead for explicit weights or streaming datasets.

```python
from torchtitan.components.data import DatasetConcatConfig

pretraining_corpus_ds = DatasetConcatConfig(
    datasets=(books_ds, code_ds, math_ds),
)
```

To include every row from one finite dataset multiple times per epoch, repeat that child in the concatenation:

```python
pretraining_corpus_ds = DatasetConcatConfig(
    datasets=(books_ds,) * 3 + (code_ds, math_ds),
)
```

Every `books_ds` row now appears three times in the combined finite index space. With `shuffle=True`, TorchTitan shuffles that combined index space before DP sharding.

Each child is built with seed `seed + index`, the same as mixed children, so repeated copies make independent draws in random processors (for example augmentation or random cropping). Inserting or reordering a child therefore changes the draws of every later child.

Use mixing instead when the desired behavior is relative source-selection frequency rather than exact finite duplication:

```python
pretraining_mix_ds = DatasetMixConfig(
    datasets=(
        WeightedDataset(dataset=books_ds, weight=0.6),
        WeightedDataset(dataset=code_ds, weight=0.2),
        WeightedDataset(dataset=math_ds, weight=0.2),
    ),
)
```

`GrainDataLoader.Config(repeat=True)` repeats the complete concatenated or mixed dataset; it does not change one child's relative contribution.

# Images and multimodal data

Images use the same source, dataset, loader, sharding, and checkpoint contracts. Their processors preserve modality-specific sample dictionaries, and their collators create model-specific batches.

Image and video preprocessing is fixed by the model, like the tokenizer: set `Trainer.Config.vision_processor` from the model's settings next to its special tokens, e.g. `VisionProcessor.Config(**QWEN3_5_VISION_PROCESSOR_KWARGS)`. Its `resize` rule sizes images and its `video_resize` rule sizes video frames (None: the model takes no video). The trainer builds it once and hands it to the dataloader. The dataset's sample processor decodes, resizes and normalizes each image with it (`resize_and_normalize`, or `resize_and_normalize_video` for decoded frames); the collator cuts the microbatch's images and videos into patches with it (`patchify`).

Example for Qwen multimodal:

```python
from torchtitan.components.data import (
    GrainDataLoader,
    HuggingFaceStreamingSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MMSamplePackingConfig,
    VisionSampleProcessor,
    _process_cc12_wd_sample,
)
from torchtitan.models.qwen3_5 import QWEN3_5_VISION_PROCESSOR_KWARGS

mm_processor = VisionSampleProcessor.Config(
    sample_processor=_process_cc12_wd_sample,
)

mm_ds = SingleDatasetConfig(
    source=HuggingFaceStreamingSource.Config(
        path="pixparse/cc12m-wds",
        split="train",
    ),
    processor=mm_processor,
    post_filters=(lambda sample: sample is not None,),
)

packed_mm_ds = MMSamplePackingConfig(
    dataset=mm_ds,
    num_packing_bins=8,
)

config.vision_processor = VisionProcessor.Config(**QWEN3_5_VISION_PROCESSOR_KWARGS)
config.dataloader = GrainDataLoader.Config(
    dataset=packed_mm_ds,
    collator=MultiModalCollator.Config(),
    streaming_shuffle_buffer_size=128,
)
```

The collator builds 3D M-RoPE positions (`mrope_positions`) when the model's image tokens take
them, as Qwen3.5's do (`MultimodalModel.Config.uses_mrope_positions`); the trainer passes that
to the dataloader.

`num_packing_bins` is the number of candidate packed rows kept open, not an input sample buffer.

Custom image augmentation belongs in a `SampleProcessor`.

# Loader policy

Configure run-wide behavior once:

```python
import grain.python as grain

config.dataloader = GrainDataLoader.Config(
    dataset=packed_pretraining_ds,
    seed=42,
    shuffle=True,
    repeat=True,
    streaming_shuffle_buffer_size=1_000,
    read_options=grain.ReadOptions(
        num_threads=16,
        prefetch_buffer_size=500,
    ),
    num_prefetch_microbatches=2,
)
```

`shuffle` moves documents. The sequences of a document longer than the context stay back to back, unless the data is [pretokenized](#pretokenized-data).

### Reading indexed datasets

A random-access source becomes a `MapDataset`, which supports `dataset[index]`. It becomes an `IterDataset` when a later stage needs to consume samples sequentially:

```text
all children are MapDataset: DatasetMixConfig remains a MapDataset
any child is IterDataset:    DatasetMixConfig converts each MapDataset child
packing:                     converts its child if needed and returns IterDataset
GrainDataLoader:             converts a MapDataset if no earlier stage did
```

`read_options` controls each `MapDataset`-to-`IterDataset` conversion:

```python
grain.ReadOptions(
    num_threads=16,            # indexed samples read concurrently
    prefetch_buffer_size=500,  # samples waiting for the consumer
)
```

Each conversion has its own threads and buffer. An all-map mix converts once; a mix containing a stream converts each map child separately.

### Streaming shuffle and ready batches

`streaming_shuffle_buffer_size` is the number of raw rows retained for approximate shuffling. A larger buffer improves mixing but uses more memory.

`num_prefetch_microbatches` is the number of complete, collated microbatches allowed to wait for the trainer:

```text
trainer computes batch 10
background thread prepares batches 11 and 12
```

### Balancing microbatches across data-parallel ranks

Data-parallel ranks synchronize every microbatch, so a step runs at the speed of its slowest rank. With document masking, attention cost grows with the sum of squared document lengths, and packers emit rows in arbitrary order, so one rank's full-length document often shares a step with other ranks' short documents. `balancer` buffers each window of `window_size` collated microbatches and decides which microbatch each rank trains at each step. `LocalBalancer` yields each rank's own window heaviest first. All ranks open a window at the same step, so each step pairs microbatches of similar cost, without communication:

```python
from torchtitan.components.data import LocalBalancer

config.dataloader = GrainDataLoader.Config(
    dataset=packed_pretraining_ds,
    balancer=LocalBalancer.Config(window_size=8),
)
```

The default cost, `document_attention_cost`, is the sum of squared attention segment lengths, read from `positions` as the varlen attention metadata does: documents plus the padding tail, which attention computes as segments of `max_context_length`. RL's training batch builder uses the same model (`packed_attention_cost`).

Only the order within a window changes: every microbatch is still trained once, and each moves by at most `window_size - 1` steps. Local balancing works the same for `dp_replicate`, `dp_shard`, CP, and gradient accumulation when FSDP synchronizes every microbatch (the default). It does not help when ranks synchronize once per several microbatches (pipeline parallelism, `defer_fsdp_gradient_reduction`): there each rank's sum over the step matters, and reordering within a window does not balance it.

Costs: each rank holds `window_size` collated microbatches in host memory, and a checkpoint resumes mid-window by re-reading the window from the parent iterator.

The gain depends on how much row costs vary. Long-context datasets that mix many short documents with some full-length ones (for example ProLong, OBELICS, or long-context code corpora) gain the most. Datasets whose rows already cost about the same (C4, short chat SFT) gain little, and so do datasets where most rows are a single full-length document, since no order can split a document.

`LocalBalancer` cannot fix a window in which one rank holds several heavy microbatches. `GlobalBalancer` plans the window across all data-parallel ranks and moves microbatches between them:

1. each rank buffers its window and computes the costs;
2. the ranks all-gather the costs over gloo;
3. every rank computes the same plan: sort all microbatches by cost, step `k` gets the `k`-th group of one per rank, and within a step each stays on its own rank when possible;
4. moved microbatches are pickled and sent point to point over gloo.

```python
from torchtitan.components.data import GlobalBalancer

config.dataloader = GrainDataLoader.Config(
    dataset=packed_pretraining_ds,
    balancer=GlobalBalancer.Config(window_size=8),
)
```

It runs on the loader's prefetch thread, so the exchange overlaps training. Any picklable microbatch moves, including `model_kwargs` with image tensors; received tensors are pinned like the collators' output. Ranks that share a data-parallel rank (CP, TP, PP stages) read the same microbatches and compute the same plan; each exchanges over a gloo group of its data-parallel group's global ranks, which the trainer passes to the loader (`dp_ranks`).

If a peer stops producing microbatches (it crashed or hung), the exchange waits up to 30 minutes and then the loader raises. It does not fall back to training the rank's own microbatches: CP and TP peers must train the same microbatch at every step, and each balances in its own gloo group, so a rank that fell back while its peers did not would silently train different data than them.

Limitations:

- Pipeline parallelism is not balanced per step. Ranks synchronize once per step of several microbatches, so what matters is each rank's sum over the step; `GlobalBalancer` balances each microbatch slot instead, which can add pipeline bubbles.
- A row that is one full-length document stays as heavy as it is: no plan can split a document.

Measured with a prototype of this design that sent int32 tensors instead of pickled microbatches (4 GB300 nodes, Qwen3.5-9B, 1M-token rows of up to 4 documents, DP 8 x CP 2, Ulysses, window 8): 82.0 s per step against 87.1 s for `LocalBalancer` (1.06x); planning took 0.1 ms and the exchange about 50 ms per window, overlapped with training. Pickling keeps the original dtypes, so this implementation sends about twice the bytes.

# Distributed and checkpoint behavior

Only the effective data-parallel coordinate selects data:

```text
effective DP = data_parallel_replicate_degree * data_parallel_shard_degree

different effective-DP ranks -> disjoint source rows
TP/PP/CP peers               -> same rows for their effective-DP coordinate
```

Data ownership is decided before batching:

```text
random-access source -> global shuffle -> contiguous balanced DP shard
Hugging Face stream -> source-level DP shard
DatasetMixConfig    -> combines children already owned by this DP rank
DatasetConcatConfig -> concatenates, globally shuffles, then DP-shards
packing             -> packs samples locally on each DP rank
GrainDataLoader     -> batches and collates that rank's samples
```

For random-access training, each rank receives a contiguous slice of the globally shuffled index space, not a contiguous region of the original corpus.

With effective DP greater than one, `repeat=False` is rejected because ranks can exhaust at different steps and hang training collectives. Use `repeat=True` and let the trainer's step count stop training.

`GrainDataLoader.state_dict()` records:

- source cursors and shuffle/repeat progress
- mix-child and packing-buffer state
- batching and prefetch state
- effective DP degree

Resume requires unchanged code, config, source contents, tokenizer, and effective DP degree.
