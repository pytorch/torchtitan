# DeepSeek V4.1 Flash

The text model implements teacher-forced training through the complete causal
encoder and decoder. It reuses TorchTitan's shared MoE, RoPE, normalization,
expert dispatch, activation rematerialization, and FSDP lifecycle.

## Architecture

The released model has 40 blocks and an encoder boundary after block 20.
All block indices below are zero based.

- Blocks 0 and 1 use sliding-window attention only.
- Blocks 2 through 39 combine a 128-token local window with indexed global keys.
- Blocks 2, 8, 14, and 20 project a new global KV pool. Encoder pools compress
  two tokens per entry; the decoder pool retains one entry per token.
- Reindex blocks update selections; Reuse blocks keep the previous selections.
- Each block computes two sets of single-pass mHC coefficients over four
  residual streams. The incoming read-in coefficients feed the current sublayer.
- Engram uses causal 2-, 3-, and 4-gram hashes with gated phrase embeddings.

```text
tokens -> embeddings -> four residual streams -> 40 blocks -> norm -> logits
                            |                       ^
                            +-> Engram hashes        |
Full producer -> global KV/index keys -> Reindex/Reuse consumers
```

The debug flavor retains all attention modes, the encoder boundary, three KV
producers, a decoder Reindex block, two Engram layers, and MoE routing.

## Configuration

```python
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.deepseek_v4_1 import build_model_config

config = build_model_config(
    "debugmodel", parallelism=ParallelismConfig(), seq_len=128,
)
```

Supported parallelisms are FSDP, EP, TP with or without sequence parallelism,
and PP; TP requires `expert_parallel_degree >= tensor_parallel_degree`. Pipeline
stages exchange the residual branches, the mHC mix, and the shared KV/index
state, so PP needs a real process group and `dataloader.max_num_documents`
(fixed stage shapes). PP supports the text model only. CP is not
supported yet. The standard CUDA recipe
uses the public attention-gym fused kernels. The explicit `reference` backend
uses eager PyTorch attention for independent CPU comparisons. Training runs the
full graph; optimized serving prefill is not implemented here.

The text model can run forward and backward in one accelerator graph with the
fused attention backend. With EP > 1 the stock all-to-all dispatcher syncs with
the CPU, so graphs need the HybridEP dispatcher
(`torchtitan/distributed/deepep/hybridep.py`) with
`non_blocking_capacity_factor` set. That factor sizes fixed receive buffers, and
a dispatch beyond them drops tokens without raising; read
`check_hybridep_over_budget()` after each step when choosing it. The vision
encoder and the `reference` attention backend sync with the CPU and are not
capturable.

The adapter maps released HF text checkpoint keys and reads block-scaled FP8
and packed FP4 tensors through slice-aware DCP loading. The manifest check does
not download the released parameter values.

## Optimizer

`deepseek_v4_1_optimizer` (in `torchtitan_recipes/tests/models/deepseek_v4_1.py`)
follows the V4.1 report (Sections 2.5 and 4.2.2):

| Parameters | Optimizer |
| --- | --- |
| Linear weights, including the ViT and its projector; query projections (and ViT key projections) split by head | DistMuon, update RMS 0.18 |
| Norm weights | AdamW, weight decay 0.1 |
| Biases and scaling factors | AdamW, no weight decay |
| Token and image marker embeddings, Engram tables (5x learning rate), LM head | SinkhornMomentum: Nesterov momentum with Sinkhorn balancing |

SinkhornMomentum all-reduces its row and column norms over the mesh axes that
shard them, so no rank gathers a table. DistMuon requires
`tensor_parallel_degree=1` and `pipeline_parallel_degree=1`, so the TP and PP
recipes use AdamW.

## Images

The `debugmodel_mm` and `deepseek_v4_1_flash_mm` flavors build
`DeepSeekV41MultimodalModel`: the backbone plus DeepSeek ViT, its padded 3x3
unshuffle aligner, and three image marker embeddings. `deepseek_v4_1_flash`
stays text-only.

```text
flattened patches -> ViT with two-axis RoPE -> 3x3 unshuffle -> aligner
                                                                |
packed tokens -> token embeddings + image markers + visual tokens -> backbone
```

Inputs are `pixel_values`, `grid_thw` with time=1, and `token_types`: -1 text,
0 image start, 1 aligned visual token, 2 row newline, 3 image end. Image
positions get no Engram update and route with their own expert biases, which
an optimizer hook balances from image-token counts. A rank without images runs
the encoder on a dummy image so FSDP still reduces the encoder's gradients.

## DSpark drafter

The `debugmodel_dspark` and `deepseek_v4_1_flash_dspark` flavors add DSpark,
V4.1's speculative-decoding drafter (HF `mtp.0`-`mtp.2`), as the model's
`mtp_layers`. They train the drafter on a frozen backbone, the dedicated
stage of the V4.1 tech report (Sec. 2.4.3).

Every token p anchors one draft block: token p + 1, then four noise tokens, at
positions p + 1..p + 5. Position i predicts token p + 2 + i, so it is MTP depth
i + 1, and `MTPDecoder.preprocess_inputs` supplies its rolled labels.

```text
backbone layers 37-39 inputs -> main_proj -> drafter KV of the last 128 tokens
token p + 1, noise x 4 -> 3 DSpark blocks (sliding window + own block) -> frozen head
previous token -> Markov head -> logit bias          confidence head -> c_k
```

`DSparkLoss` is the DSpark paper's objective (arXiv:2607.05147, Eq. 8-12):
position-weighted cross entropy, L1 distance to the backbone's distribution,
and a confidence BCE against `1 - L1 / 2`. Train with
`LoRATransform(target_modules=[], trainable_modules=["mtp_layers"])`, which
freezes everything else, and `dataloader.num_mtp_layers=5`. The recipe
`deepseek_v4_1_debugmodel_dspark_fsdp2_ep2` is the example.

Not supported yet: training the drafter alongside the backbone (post-training),
TP, and PP.

## Validation

```bash
pytest tests/unit_tests/cpu/models/deepseek_v4_1
python -m scripts.checkpoint_conversion.numerical_tests_deepseek_v4_1 \
  --reference-dir=/path/to/pinned/inference \
  --output-json=/tmp/deepseek-v4-1-reference.json
```

The parity script pins the author's inference code to HF revision `314113f8`.
Engram tables are row-owned by DP ranks
([ROW_SHARDED_EMBEDDING.md](../common/ROW_SHARDED_EMBEDDING.md)) and padded to
multiples of 1024 rows; the adapter trims the padding for HF checkpoints.

Verified: FSDP+EP, TP+SP+EP and FSDP+TP+SP+PP+EP with interleaved stages on the
debug model (CI `deepseek_v4_1_fsdp+ep` and
`deepseek_v4_1_fsdp+tp+sp+pp+ep`), DSpark drafter training on the debug model
(CI `deepseek_v4_1_dspark_fsdp+ep`), accelerator graphs with FSDP on the debug
model (CI `deepseek_v4_1_fsdp_accelerator_graph`), and
the released Flash checkpoint trained for 100 steps on 64 GB300 GPUs with
FSDP64+EP64, both eagerly and with accelerator graphs through HybridEP.
