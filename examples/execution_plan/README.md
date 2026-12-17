# Execution Plan Real-World HuggingFace Examples

This directory pairs **unmodified upstream HuggingFace Transformers model definitions**
(`hf_models/`) directly beside minimal (~30-line) distributed training scripts powered by
`torchtitan.distributed.execution_plan.auto_plan_and_compile`.

Zero manual `DeviceMesh`, `fully_shard`, `PipelineSchedule`, `TensorParallel`, activation
checkpointing, or CPU offload boilerplate is required in any script. Models that exceed
single-GPU or per-rank host RAM (such as Llama-3-70B and DeepSeek-V4-Flash 284B) are
instantiated on `torch.device("meta")`, captured with zero GPU memory under
`FakeTensorMode`, probed one layer at a time, and materialized lazily onto each rank's
selected residency (GPU sharded, pipeline-stage resident, or CPU-offloaded).

## Models Included

### 2H 2026 Frontier Architectures (Primary Benchmarks)

| Script | Upstream HF Model File | Published Scale | Architecture Highlights |
| --- | --- | --- | --- |
| `train_olmo_hybrid_7b.py` | `hf_models/modeling_olmo_hybrid.py` | 7.4B (32L) | Hybrid 24 Gated DeltaNet + 8 Full Attention |
| `train_gemma4_26b_a4b.py` | `hf_models/modeling_gemma4.py` | 25.2B (30L, 128E, top-8) | Dual-Branch Dense MLP + Sparse MoE, Cross-Layer KV-Sharing, Tied Embeddings |
| `train_qwen4_35b_a3b.py` | `hf_models/modeling_qwen4_exp.py` | 35.1B (40L, 256E, top-8) | Hybrid 30 Gated DeltaNet + 10 QSA Indexed Sparse + 4-Stream mHC + MoE |
| `train_kimi_linear_49b_a3b.py` | `hf_models/modeling_kimi_linear.py` | 49.1B (27L, 256E, top-8) | Hybrid 21 Kimi Delta Attention (KDA) + 6 MLA + Sparse MoE |
| `train_mistral4_119b.py` | `hf_models/modeling_mistral4.py` | 119.0B (36L, 128E, top-4) | MLA + YaRN + Fine-Grained Sparse MoE |
| `train_deepseek_v4_flash_284b.py` | `hf_models/modeling_deepseek_v4.py` | 284.3B (43L, 256E, top-6) | Hybrid CSA/HCA + mHC Hyper-Connections + Sparse MoE |
| `train_glm5_next_313b.py` | `hf_models/modeling_glm5_next.py` | 312.7B (45L, 288E, top-8) | Hybrid Linear + Indexed DSA + IndexShare + mHC + Sparse MoE |
| `train_glm_moe_dsa_744b.py` | `hf_models/modeling_glm_moe_dsa.py` | 743.9B (78L, 256E, top-8) | DeepSeek Sparse Attention (DSA + IndexShare) + Sparse MoE |

### Additional Reference Architectures

| Script | Upstream HF Model File | Published Scale | Architecture Highlights |
| --- | --- | --- | --- |
| `train_qwen3_8b.py` | `hf_models/modeling_qwen3.py` | 8.19B (36L) | Dense GQA Transformer |
| `train_llama3_8b.py` | `hf_models/modeling_llama.py` | 8.03B (32L) | Dense GQA Transformer |
| `train_qwen3_32b.py` | `hf_models/modeling_qwen3.py` | 32.76B (64L) | Deep Dense GQA Transformer |
| `train_qwen3_moe_30b_a3b.py` | `hf_models/modeling_qwen3_moe.py` | 30.08B (48L, 128E, top-8) | Fine-Grained Sparse MoE (`grouped_mm`) |
| `train_mixtral_8x7b.py` | `hf_models/modeling_mixtral.py` | 46.70B (32L, 8E, top-2) | Sparse MoE (`grouped_mm`) |
| `train_jamba_52b.py` | `hf_models/modeling_jamba.py` | 51.57B (32L, 16E) | Hybrid Mamba SSM + Attention + MoE |
| `train_llama3_70b.py` | `hf_models/modeling_llama.py` | 70.55B (80L) | Dense GQA Transformer |
| `train_qwen3_235b_a22b.py` | `hf_models/modeling_qwen3_moe.py` | 231.74B (94L, 128E, top-8) | Sparse MoE |
| `train_deepseek_v3_671b.py` | `hf_models/modeling_deepseek_v3.py` | 671.03B (61L, 256E, top-8) | MLA + Sparse MoE |

## Running Any Example

```bash
torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_qwen4_35b_a3b.py
```

For multi-node runs (e.g., 2x8 = 16 GPUs), launch with standard `torchrun` `--nnodes`
flags without changing a single line of the training script.
