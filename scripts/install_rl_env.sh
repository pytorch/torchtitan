#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Install the TorchTitan RL environment into the active Python environment.
#
# Pinned PyPI and git dependencies live in requirements.txt and
# torchtitan/rl/requirements.txt. This script adds what those files cannot
# express: torch/torchvision CUDA nightlies, a vLLM release on top of them,
# git-main packages installed without dependencies (so they cannot replace the
# nightly torch), and the Flash Attention build for the local GPU.
#
# Usage (from anywhere; requires uv):
#   scripts/install_rl_env.sh [--cuda cu132] [--skip-base]
#       [--flash-attn auto|none|3|4|3,4] [--nvcc] [--constraint FILE]... [--sglang]
#
#   --cuda         PyTorch nightly CUDA 13 tag (default: cu132). The vLLM
#                  release wheel links libcudart.so.13.
#   --skip-base    Skip requirements.txt and the RL requirements, e.g. in the
#                  CI image that already contains them.
#   --flash-attn   Comma-separated versions to install, or auto (default):
#                  FA4 on SM100+, FA3 on SM90, none elsewhere or without a GPU.
#   --nvcc         Install nvidia-cuda-nvcc so FlashInfer can JIT-compile its
#                  kernels when no CUDA toolkit is installed.
#   --constraint   Extra constraint file for the torch and vLLM installs
#                  (repeatable).
#   --sglang       Also install SGLang for torchtitan/rl/generator/sglang, keeping
#                  this environment's PyTorch.

set -euo pipefail

cuda="cu132"
# Also set VLLM_VERSION in .github/workflows/validate_release_gpu.yml (2 places).
vllm_version="0.34.0"
skip_base=0
flash_attn="auto"
install_nvcc=0
install_sglang=0
constraints=(--constraint requirements.txt)
# nvidia-cuda-nvcc 13.5.79 adds an nvcc console script to the venv's bin/, which
# the activated venv puts ahead of the CUDA toolkit's nvcc. FlashInfer's JIT then
# compiles with nvcc 13.5 against the CUDA 13.2 headers ("CUDA compiler and CUDA
# toolkit headers are incompatible"), and SGLang's JIT takes the venv as its CUDA
# home and fails to link -lcudart.
# TODO: lift the cap once FlashInfer and SGLang JIT work with the pip nvcc.
nvcc_constraint="$(mktemp)"
trap 'rm -f "$nvcc_constraint"' EXIT
echo "nvidia-cuda-nvcc<13.5.79" > "$nvcc_constraint"
constraints+=(--constraint "$nvcc_constraint")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda) cuda="$2"; shift 2 ;;
    --skip-base) skip_base=1; shift ;;
    --flash-attn) flash_attn="$2"; shift 2 ;;
    --nvcc) install_nvcc=1; shift ;;
    --constraint) constraints+=(--constraint "$(realpath "$2")"); shift 2 ;;
    --sglang) install_sglang=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done
if [[ "$cuda" != cu13* ]]; then
  echo "--cuda must be a CUDA 13 tag (the vLLM wheel links libcudart.so.13), got $cuda" >&2
  exit 1
fi

cd "$(dirname "$0")/.."
set -x

if [[ "$skip_base" == "0" ]]; then
  uv pip install -r requirements.txt -r torchtitan/rl/requirements.txt \
    --constraint "$nvcc_constraint"
fi

# torchvision nightlies use torch's stable ABI and need only torch>=2.14, so
# their date can differ from torch's. If a new torch nightly breaks vLLM's Python
# code, pin the last good one with --constraint (torch==<version>).
uv pip install --upgrade torch torchvision --pre \
  --extra-index-url "https://download.pytorch.org/whl/nightly/${cuda}" \
  --index-strategy unsafe-best-match \
  "${constraints[@]}"

# The vLLM release pins an older torch. Its compiled kernels use only torch's
# stable ABI, so they load on the nightly; RL CI tests vLLM's Python code on it.
# The override keeps the installed torch and torchvision over vLLM's pins.
overrides="$(mktemp)"
uv pip freeze | grep -E '^(torch|torchvision)==' > "$overrides"
# vLLM needs torchaudio and torchcodec only for audio and video inputs: drop them
# (a uv override whose marker is never true removes the package).
printf '%s\n' 'torchaudio; sys_platform == "never"' \
  'torchcodec; sys_platform == "never"' >> "$overrides"
uv pip install "vllm==${vllm_version}" --override "$overrides" \
  --extra-index-url "https://download.pytorch.org/whl/nightly/${cuda}" \
  --index-strategy unsafe-best-match \
  "${constraints[@]}"
rm "$overrides"

# Fail if the vLLM install replaced the torch or torchvision nightly.
python - "$cuda" <<'PY'
import sys
from importlib.metadata import version

wheels = {name: version(name) for name in ("torch", "torchvision", "vllm")}
print(wheels)
if not all(
    ".dev" in wheels[name] and f"+{sys.argv[1]}" in wheels[name]
    for name in ("torch", "torchvision")
):
    sys.exit(f"Expected {sys.argv[1]} nightlies of torch and torchvision, got {wheels}")
PY

# Not on PyPI; --no-deps keeps them from replacing the nightly torch.
uv pip install --no-deps \
  "git+https://github.com/meta-pytorch/torchstore.git@main" \
  "git+https://github.com/thinking-machines-lab/batch_invariant_ops.git@main"

# Mooncake and NIXL backends of torch.distributed._transport, for
# ModelStateDictTransport (torchtitan/rl/transport/MODEL_STATE_DICT_TRANSPORT.md);
# NIXL also for RDMA microbatches (torchtitan/rl/transport/rdma_microbatch.py). The
# CUDA 13 builds match cu132. --no-deps: nixl-cu13 requires torch, and the nixl
# package also requires nixl-cu12; mooncake's deps (aiohttp, requests, msgpack)
# come with vllm.
uv pip install --no-deps "mooncake-transfer-engine-cuda13==0.3.14" \
  "nixl==1.5.0" "nixl-cu13==1.5.0"

if [[ "$flash_attn" == "auto" ]]; then
  flash_attn=$(python - <<'PY'
import torch

if not torch.cuda.is_available():
    print("none")
else:
    major, _ = torch.cuda.get_device_capability()
    print("4" if major >= 10 else "3" if major == 9 else "none")
PY
)
fi
IFS=, read -r -a flash_attn_versions <<< "$flash_attn"
for version in "${flash_attn_versions[@]}"; do
  case "$version" in
    4) uv pip install "flash-attn-4[cu13]>=4.0.0b38" --constraint "$nvcc_constraint" ;;
    # FA3 ships one CUDA 13.0 wheel on the torch stable ABI; every CUDA 13
    # PyTorch index, including the nightly one used above, serves it.
    3) uv pip install flash-attn-3 \
         --extra-index-url "https://download.pytorch.org/whl/nightly/${cuda}" \
         --index-strategy unsafe-best-match --constraint "$nvcc_constraint" ;;
    none) ;;
    *) echo "Unknown --flash-attn value: $version" >&2; exit 1 ;;
  esac
done

# vLLM pulls in tilelang; TorchTitan's linear-attention paths use Attention
# Gym kernels, and CI runs without tilelang since the Kimi K3 RL support.
uv pip uninstall tilelang || true

if [[ "$install_nvcc" == "1" ]]; then
  uv pip install nvidia-cuda-nvcc --constraint "$nvcc_constraint"
fi

if [[ "$install_sglang" == "1" ]]; then
  # The SGLang engine uses private SGLang APIs and is verified only at this
  # commit, which no SGLang release contains yet.
  # TODO(https://github.com/sgl-project/sglang/issues/48473): the pinned commit
  # plus the output_sink API, from a fork; pin the upstream commit once it lands.
  sglang_repo="https://github.com/acisseJZhong/sglang.git"
  sglang_commit="e3bd24b53c2759a693bf34891ee6e23174c63f8b"
  overrides="$(mktemp)"
  # Keep this environment's PyTorch, Monarch and openai (vLLM needs a newer one
  # than SGLang pins).
  uv pip freeze | grep -E "^(torch|torchvision|torchmonarch|openai)==" > "$overrides"
  # SGLang depends on torchaudio, which the engine never imports: drop it (a uv
  # override whose marker is never true removes the dependency).
  echo "torchaudio ; sys_platform == 'never'" >> "$overrides"
  # The engine does not use SGLang's Rust extensions: the radix tree falls back
  # to its Python implementation.
  SGLANG_BUILD_RUST_EXTS=none uv pip install \
    "sglang @ git+${sglang_repo}@${sglang_commit}#subdirectory=python" \
    --override "$overrides" --constraint "$nvcc_constraint" --prerelease allow
  rm "$overrides"
fi
