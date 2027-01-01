# DeepSeek V4.1 Flash

The text model implements teacher-forced training through the complete causal
encoder and decoder. It reuses TorchTitan's shared MoE, RoPE, normalization,
expert dispatch, activation rematerialization, and FSDP lifecycle.

## Architecture

The released model has 40 blocks and an encoder boundary before block 20.
All block indices below are zero based.

- Blocks 0 and 1 use sliding-window attention only.
- Blocks 2 through 39 combine a 128-token local window with indexed global keys.
- Blocks 2, 8, 14, and 20 project a new global KV pool. Encoder pools compress
  two tokens per entry; the decoder pool retains one entry per token.
- Reindex blocks update selections; Reuse blocks keep the previous selections.
  The indexer loss also applies at Reuse blocks, through the carried scores, so
  each indexer learns from the blocks that reuse its selection.
- Each block computes two sets of single-pass mHC coefficients over four
  residual streams. The incoming read-in coefficients feed the current sublayer.
- Engram uses causal 2-, 3-, and 4-gram hashes with gated phrase embeddings.

![DeepSeek V4.1 Flash architecture](../../../assets/images/deepseek_v4_1_flash.svg)

The debug flavor retains all attention modes, the encoder boundary, three KV
producers, a decoder Reindex block, two Engram layers, and MoE routing.

## Parallelisms

| Parallelism | Status |
| --- | --- |
| FSDP | supported |
| EP | supported; Engram tables are also row-sharded over the DP ranks |
| TP, PP | not supported yet: `build_model_config` raises |
| CP | not supported yet: the shared KV pool spans the whole sequence; `build_model_config` raises |

Verified: FSDP+EP on the debug model (CI `deepseek_v4_1_fsdp+ep`, FSDP2+EP2),
and the released Flash checkpoint for 10 steps on 64 GB300 GPUs with
FSDP64+EP64, blocking HybridEP and one 16K-token microbatch per GPU.

## Mixed-Precision Training

FSDP keeps FP32 parameters and casts them to BF16 for compute. These parameters
stay FP32 (`preserve_dtype_params`), and these computations run in FP32:

| Component | Parameters | Compute |
| --- | --- | --- |
| mHC (`hc_fn`, `hc_base`, `hc_scale`) | FP32 | coefficients, Sinkhorn, and the stream read in FP32 |
| Ratio-two compressor (`wkv`, `wgate`) | FP32 | FP32 GEMM |
| MoE router gate | FP32 | `HiMidLoLinear`: BF16 GEMM, FP32 output and near-FP32 gradients |
| Attention sink | FP32 | |
| Expert and shared-expert SwiGLU | BF16 | activation in FP32 |
| Engram gate (`q_weight`, `k_weight`) | BF16 | gate and residual update in FP32 |

Activations are also rounded to V4.1's inference formats, with a
straight-through gradient (`quantization.py`):

| Tensor | Format | Enabled |
| --- | --- | --- |
| Indexer queries and keys | FP4 E2M1, power-of-two scale per 32 (MXFP4) | always |
| Engram rows | FP8 E4M3, power-of-two scale per 32 | always |
| Main KV pool | FP4 E2M1, E4M3 scale per 16 | `post_training_qat` |
| Sliding-window keys | FP8 E4M3, power-of-two scale per 32 | `post_training_qat` |
| Attention output, before `wo_a` | FP8 E4M3, power-of-two scale per 32 | `post_training_qat` |

`post_training_qat` is off by default, matching V4.1 pre-training, which keeps
only the always-on rows; turn it on to match V4.1 post-training.
`candidate_restriction` is also off by default; turn it on for V4.1's
hierarchical candidate restriction, which V4.1 adds in post-training: Reindex
layers score only the 2048 blocks of 8 keys that layer 20 keeps. With it off,
Reindex layers score the whole pool. V4.1 stores the
Engram tables in FP8; this port keeps an FP32 master table and rounds each lookup
(see the note in `engram.py`).

## Optimizer

`deepseek_v4_1_optimizer` (in `torchtitan_recipes/tests/models/deepseek_v4_1.py`)
follows the V4.1 report (Sections 2.5 and 4.2.2):

| Parameters | Optimizer |
| --- | --- |
| Linear weights; query projections split by head | DistMuon, update RMS 0.18 |
| Norm weights | AdamW, weight decay 0.1 |
| Biases and scaling factors | AdamW, no weight decay |
| Token embedding, Engram tables (5x learning rate), LM head | AdamW, no weight decay |

The report updates the token embedding, Engram tables and LM head with
Sinkhorn-balanced momentum, which TorchTitan does not implement. DistMuon
requires `tensor_parallel_degree=1` and `pipeline_parallel_degree=1`.

## Validation

The parity script (`scripts/checkpoint_conversion/numerical_tests_deepseek_v4_1.py`)
pins DeepSeek's reference inference code
([`inference/`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6/inference))
to HF revision `314113f8`. It runs the debug flavor (12 blocks, random weights
loaded into the reference through the adapter) on CPU in FP32 with activation
quantization on, for 64 tokens:

| Check | Result |
| --- | --- |
| Logits | max abs error 4.2e-7; top-1 and top-5 agreement 100% |
| Per-block outputs | max abs error at most 1.1e-6 |
| Shared KV, index keys, selected indices | exact |
| Cross-entropy loss | 7.675328 on both sides |
| Parameter gradients | max abs error 4.9e-7; gradient-norm ratio 1 - 1.4e-9 |
| Released checkpoint index | all 47,006 HF text keys map |

Engram tables are row-owned by DP ranks
([ROW_SHARDED_EMBEDDING.md](../common/ROW_SHARDED_EMBEDDING.md)) and padded to
multiples of 1024 rows; the adapter trims the padding for HF checkpoints.

Attention uses attention-gym's fused kernels on CUDA and its eager PyTorch
reference elsewhere, as V4 does. The adapter maps the released HF
text checkpoint keys and reads block-scaled FP8 and packed FP4 tensors through
slice-aware DCP loading.
