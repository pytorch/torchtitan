# Kimi K3

Kimi K3 combines a hybrid Kimi Delta Attention (KDA) and Multi-head Latent
Attention (MLA) decoder with LatentMoE and a MoonViT-V2 vision encoder.

## Prerequisites

Install the additional dependencies:

```bash
pip install -r .ci/docker/requirements-vlm.txt
```

KDA uses Attention Gym kernels, which need an NVIDIA GPU with CUDA capability
9.0 or newer. Attention Gym runs its warpdrive CuTe kernels on GPUs where its
auto backend selects them, and its Triton kernels on other GPUs.

## Architecture

Kimi K3 is built on Kimi Delta Attention (KDA) and Attention Residuals
(AttnRes), with 69 KDA layers and 24 Gated MLA layers. Stable LatentMoE selects
16 of 896 experts per token, and MoonViT-V2 provides native vision input.

The `Kimi-K3` and `debugmodel` flavors are text-only: they build `KimiK3Model`,
the decoder without the vision encoder, and read the language model from the
multimodal checkpoint. The `_mm` flavors build `KimiK3MultimodalModel`, which
adds MoonViT-V2.

## Released Model Configuration

The values below follow the
[official Kimi K3 model card](https://huggingface.co/moonshotai/Kimi-K3) and
describe the released model.

| Component | Configuration |
|-----------|---------------|
| Architecture | Mixture-of-Experts (MoE) |
| Parameters | 2.8T total, 104B activated |
| Decoder | 93 layers, 1 dense layer, hidden size 7168, 96 attention heads |
| Attention | 69 KDA layers and 24 Gated MLA layers, context length 1048576 |
| LatentMoE | Dimension 3584, hidden size 3072 per expert, 896 experts, top-16 routing, 2 shared experts |
| Vocabulary | 160K |
| Activation | SiTU-GLU |
| Vision encoder | MoonViT-V2, 401M parameters |
| Quantization | MXFP4 weights and MXFP8 activations with quantization-aware training |
| Modality | Text and image |

## Supported Parallelisms

| Feature | Notes |
|---------|-------|
| FSDP2 / HSDP | Decoder sharded per layer; vision encoder sharded as a separate unit |
| Context parallel | Attention Gym native CP for KDA; MLA supports all-gather K/V with contiguous or head-tail partitions and Ulysses with contiguous partitions |
| Tensor / sequence parallelism | Supported |
| Expert parallelism | Supported |
| Pipeline parallelism | Supported |

## Full-Scale Recipes

`torchtitan_recipes.models.kimi_k3` provides text-only throughput recipes for
the full 93-layer model on GB300. They run the routed experts through Dist-MoE
in MXFP8, run the attention, shared-expert, dense FFN, latent MoE and LM head
projections in MXFP8, keep parameters, gradients and optimizer state in FP32,
use DistMuon, run the fused Triton attention residual, and capture CUDA graphs
(except the 1M recipe, which runs eagerly). Expert routing is forced round-robin, so the recipes measure
throughput, not learned-router training. Every recipe trains on 65,536 tokens
per GPU per update. Recipes with context parallelism (CP) use Ulysses for MLA
and pass KDA state across CP ranks; FSDP then shards over FSDP x CP ranks.
Recipes longer than 4K train on C4 joined into one full-length document per
row.

| Recipe | GPUs | Layout | Tokens / update | Tokens/s/GPU | Model TFLOP/s/GPU |
| --- | --- | --- | ---: | ---: | ---: |
| `kimi_k3_dist_moe_mxfp8_gb300_512_4k` | 512 GB300 | PP4 / VPP2 / FSDP128 / EP64 | 33.55M | 1,850 | 1,164.8 |
| `kimi_k3_dist_moe_mxfp8_gb300_512_16k` | 512 GB300 | FSDP512 / EP64 | 33.55M | 1,664 | 1,103.9 |
| `kimi_k3_dist_moe_mxfp8_gb300_512_64k` | 512 GB300 | PP8 / VPP2 / CP8 / FSDP8 / EP64 | 33.55M | 1,394 | 1,076.4 |
| `kimi_k3_dist_moe_mxfp8_gb300_512_256k` | 512 GB300 | CP16 / FSDP32 / EP64 | 33.55M | 892 | 1,076.0 |
| `kimi_k3_dist_moe_mxfp8_gb300_512_1m` | 512 GB300 | CP32 / FSDP16 / EP64 | 33.55M | 378 | 1,113.2 |
| `kimi_k3_dist_moe_mxfp8_gb300_256_4k` | 256 GB300 | PP4 / VPP2 / FSDP64 / EP64 | 16.78M | 1,753 | 1,103.5 |
| `kimi_k3_dist_moe_mxfp8_gb300_256_16k` | 256 GB300 | PP8 / VPP2 / CP4 / FSDP8 / EP32 | 16.78M | 1,509 | 1,000.2 |
| `kimi_k3_dist_moe_mxfp8_gb300_256_64k` | 256 GB300 | PP4 / VPP2 / CP16 / FSDP4 / EP64 | 16.78M | 1,244 | 960.4 |
| `kimi_k3_dist_moe_mxfp8_gb300_256_256k` | 256 GB300 | CP16 / FSDP16 / EP64 | 16.78M | 899 | 1,085.1 |

Throughput is the median of updates 8-12 of a 12-update run, with
`CUDA_DEVICE_MAX_CONNECTIONS=32` set in the launch environment.

## Numerical Parity

The parity script reduces the released Hugging Face configuration to match
TorchTitan's local `debugmodel_mm` configuration before initializing both models.

End-to-end KL divergence against the Hugging Face implementation (multimodal
inputs): **1.0212e-5**, with **100% top-1 and top-5 match**.

Vision parity: pixel preprocessing max difference **1.192e-7**; projected vision
features cosine similarity **0.999987** and max difference **3.125e-2**.

Test scripts:

- `scripts/checkpoint_conversion/numerical_tests_kimi_k3.py` -- Hugging Face vs.
  TorchTitan comparison
- `tests/unit_tests/gpu/models/kimi_k3/test_kimi_k3.py` -- KDA and FSDP2 correctness
