# Reproducing flint-40b on Terminal-Bench 2.1

**Not runnable on this stack yet.** vLLM 0.33 implements Flint's learned attention sinks only through FlashInfer, which is CUDA-only. SGLang v1.0.0 (image lmsysorg/sglang:v1.0.0-rocm10-mi35x) has native Flint support and picks Triton attention + Triton MoE on AMD, but nobody has validated it on AMD; it needs an SGLang serve path here, an accuracy gate and a decode-speed check first.

`model.env` keeps the model's identity and serving notes; `run.sh` refuses to run while it is marked blocked.
