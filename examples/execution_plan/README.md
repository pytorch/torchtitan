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

| Script | Upstream HF Model File | Published Scale | Architecture Highlights |
| --- | --- | --- | --- |
| `train_qwen3_8b.py` | `hf_models/modeling_qwen3.py` | 8.19B (36L) | Dense GQA Transformer |
| `train_llama3_8b.py` | `hf_models/modeling_llama.py` | 8.03B (32L) | Dense GQA Transformer |
| `train_qwen3_32b.py` | `hf_models/modeling_qwen3.py` | 32.76B (64L) | Deep Dense GQA Transformer |
| `train_qwen3_moe_30b_a3b.py` | `hf_models/modeling_qwen3_moe.py` | 30.08B (48L, 128E, top-8) | Fine-Grained Sparse MoE (`grouped_mm`) |
| `train_mixtral_8x7b.py` | `hf_models/modeling_mixtral.py` | 46.70B (32L, 8E, top-2) | Sparse MoE (`grouped_mm`) |
| `train_jamba_52b.py` | `hf_models/modeling_jamba.py` | 51.57B (32L, 16E) | Hybrid Mamba SSM + Attention + MoE |
| `train_llama3_70b.py` | `hf_models/modeling_llama.py` | 70.55B (80L) | Extreme 8xH200 Full-Param Dense |
| `train_qwen3_235b_a22b.py` | `hf_models/modeling_qwen3_moe.py` | 231.74B (94L, 128E, top-8) | Extreme 8xH200 Pure-HBM Full-Param MoE |
| `train_deepseek_v4_flash_284b.py` | `hf_models/modeling_deepseek_v4.py` | 284.33B (43L, 256E, top-6) | Extreme 8xH200 Full-Param mHC + CSA/HCA + Hash-MoE |
| `train_deepseek_v3_671b.py` | `hf_models/modeling_deepseek_v3.py` | 671.03B (61L, 256E, top-8) | Extreme 16x/32xH200 Full-Param MLA + Sparse MoE |

## Running Any Example

```bash
torchrun --standalone --nproc_per_node=8 examples/execution_plan/train_qwen3_8b.py
```

For multi-node runs (e.g., 2x8 = 16 GPUs), launch with standard `torchrun` `--nnodes`
flags without changing a single line of the training script.
